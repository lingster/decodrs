//! The prefix tree: a radix tree over token ids whose nodes are checkpoints.
//!
//! A checkpoint is a token prefix, the page table covering it and (with
//! recurrent state) a state slot holding the state after it. Every node
//! either holds a checkpoint or is a branch point with at least two children,
//! so every leaf holds one; a node keeps its id while it holds a checkpoint,
//! which is therefore also the checkpoint's id ([`NodeId`]).
//!
//! * **Lookup** ([`PrefixTree::lookup`]): the deepest checkpoint whose tokens
//!   are a prefix of the prompt. Without recurrent state any prefix of a
//!   checkpoint can be resumed (its pages hold every position), so the
//!   deepest matched position counts, inside an edge too.
//! * **Placement** ([`placement`]): `Session::plan` of `decodrs-engine`,
//!   unchanged (System / Chunk / Tail / End), plus [`CkptKind::Branch`] points
//!   the scheduler adds where two live requests diverge.
//! * **Eviction** ([`PrefixTree::evict_order`], in `tree/evict.rs`): the
//!   checkpoint that saves the fewest prompt tokens goes first, aged by the
//!   evictions since its last use.

mod evict;

use crate::alloc::PageTable;
use crate::forward::SlotId;

/// Why a checkpoint was placed. Order = rank when two coincide (higher wins).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum CkptKind {
    /// Every `snapshot_interval` absolute positions.
    Chunk,
    /// The state a request left behind when it finished (Session's live state).
    Finish,
    /// Just after the last message boundary near the prompt end.
    Tail,
    /// Where two live requests' prompts diverge (the new rule).
    Branch,
    /// Just after the first message boundary (system prompt + tools).
    System,
    /// The prompt end.
    End,
}

impl CkptKind {
    /// Which kind wins when several plan points coincide: End > System >
    /// Branch > Tail > Chunk (Session's End > System > Tail > Chunk).
    pub fn rank(self) -> u8 {
        match self {
            CkptKind::End => 5,
            CkptKind::System => 4,
            CkptKind::Branch => 3,
            CkptKind::Tail => 2,
            CkptKind::Finish => 1,
            CkptKind::Chunk => 0,
        }
    }
}

/// A saved state.
#[derive(Debug)]
pub struct Ckpt {
    /// `None` without recurrent state.
    pub slot: Option<SlotId>,
    pub pages: PageTable,
    pub kind: CkptKind,
    /// Request that created (or last re-took) it.
    pub req: u64,
    pub last_used: u64,
}

pub type NodeId = usize;

#[derive(Debug)]
struct Node {
    parent: Option<NodeId>,
    /// Tokens from the parent's end to this node's end.
    edge: Vec<u32>,
    depth: usize,
    children: Vec<NodeId>,
    ckpt: Option<Ckpt>,
    /// The eviction floor when the checkpoint was last used (`tree/evict.rs`).
    credit: u64,
}

#[derive(Debug)]
pub struct PrefixTree {
    nodes: Vec<Option<Node>>,
    free: Vec<NodeId>,
    n_ckpt: usize,
    /// The highest worth evicted so far (`tree/evict.rs`).
    floor: u64,
}

impl Default for PrefixTree {
    fn default() -> Self {
        Self::new()
    }
}

fn lcp(a: &[u32], b: &[u32]) -> usize {
    a.iter().zip(b).take_while(|(x, y)| x == y).count()
}

/// Where a lookup says to resume.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Hit {
    /// The checkpoint to fork from.
    pub node: NodeId,
    /// Position to resume at: the checkpoint's depth with recurrent state,
    /// anything up to it without.
    pub pos: usize,
}

const ROOT: NodeId = 0;

impl PrefixTree {
    pub fn new() -> Self {
        Self {
            nodes: vec![Some(Node { parent: None, edge: Vec::new(), depth: 0, children: Vec::new(), ckpt: None, credit: 0 })],
            free: Vec::new(),
            n_ckpt: 0,
            floor: 0,
        }
    }

    fn n(&self, id: NodeId) -> &Node {
        self.nodes[id].as_ref().expect("live node")
    }
    fn nm(&mut self, id: NodeId) -> &mut Node {
        self.nodes[id].as_mut().expect("live node")
    }

    fn new_node(&mut self, node: Node) -> NodeId {
        match self.free.pop() {
            Some(i) => {
                self.nodes[i] = Some(node);
                i
            }
            None => {
                self.nodes.push(Some(node));
                self.nodes.len() - 1
            }
        }
    }

    /// Number of checkpoints.
    pub fn len(&self) -> usize {
        self.n_ckpt
    }
    pub fn is_empty(&self) -> bool {
        self.n_ckpt == 0
    }

    pub fn get(&self, id: NodeId) -> &Ckpt {
        self.n(id).ckpt.as_ref().expect("node holds a checkpoint")
    }
    pub fn get_mut(&mut self, id: NodeId) -> &mut Ckpt {
        self.nm(id).ckpt.as_mut().expect("node holds a checkpoint")
    }
    pub fn depth(&self, id: NodeId) -> usize {
        self.n(id).depth
    }

    /// Ids of all checkpoints.
    pub fn ids(&self) -> Vec<NodeId> {
        (0..self.nodes.len()).filter(|&i| matches!(&self.nodes[i], Some(n) if n.ckpt.is_some())).collect()
    }

    /// The token prefix of a node.
    pub fn tokens(&self, mut id: NodeId) -> Vec<u32> {
        let mut parts = Vec::new();
        while let Some(p) = self.n(id).parent {
            parts.push(id);
            id = p;
        }
        let mut v = Vec::new();
        for &i in parts.iter().rev() {
            v.extend_from_slice(&self.n(i).edge);
        }
        v
    }

    /// Walk `tokens` down the tree. Calls `f(node, full)` for each node on
    /// the way: `full` when all of the node's tokens match. Returns the
    /// deepest matched position and the node whose edge holds it (the node
    /// at it, or the child partly matched).
    fn walk(&self, tokens: &[u32], mut f: impl FnMut(NodeId)) -> (usize, NodeId) {
        let mut cur = ROOT;
        let mut pos = 0;
        loop {
            if pos == tokens.len() {
                return (pos, cur);
            }
            let next = self.n(cur).children.iter().copied().find(|&c| self.n(c).edge[0] == tokens[pos]);
            let Some(c) = next else { return (pos, cur) };
            let e = &self.n(c).edge;
            let m = lcp(e, &tokens[pos..]);
            if m < e.len() {
                return (pos + m, c);
            }
            pos += m;
            cur = c;
            f(cur);
        }
    }

    /// Checkpoints whose tokens are a prefix of `tokens`, shallowest first.
    pub fn path(&self, tokens: &[u32]) -> Vec<NodeId> {
        let mut v = Vec::new();
        self.walk(tokens, |n| {
            if self.n(n).ckpt.is_some() {
                v.push(n)
            }
        });
        v
    }

    /// The checkpoint at exactly `tokens`, if any.
    pub fn find(&self, tokens: &[u32]) -> Option<NodeId> {
        let (pos, node) = self.walk(tokens, |_| {});
        (pos == tokens.len() && self.n(node).depth == pos && self.n(node).ckpt.is_some()).then_some(node)
    }

    /// A checkpoint in the subtree of `id` (every leaf holds one).
    fn any_ckpt_below(&self, mut id: NodeId) -> Option<NodeId> {
        loop {
            let n = self.n(id);
            if n.ckpt.is_some() {
                return Some(id);
            }
            id = *n.children.first()?;
        }
    }

    /// Where to resume `prompt`, at a position `<= max_pos`. With
    /// `any_pos` (no recurrent state) any prefix of a checkpoint counts.
    pub fn lookup(&self, prompt: &[u32], max_pos: usize, any_pos: bool) -> Option<Hit> {
        let prompt = &prompt[..max_pos.min(prompt.len())];
        let mut best = None;
        let (pos, node) = self.walk(prompt, |n| {
            if self.n(n).ckpt.is_some() {
                best = Some(Hit { node: n, pos: self.n(n).depth });
            }
        });
        if any_pos && pos > best.map_or(0, |h| h.pos) {
            if let Some(c) = self.any_ckpt_below(node) {
                return Some(Hit { node: c, pos });
            }
        }
        best
    }

    /// Mark a checkpoint as used at `now`.
    pub fn touch(&mut self, id: NodeId, now: u64) {
        self.get_mut(id).last_used = now;
        self.nm(id).credit = self.floor;
    }

    /// Mark the checkpoints on `prompt`'s path as used at `now`.
    pub fn touch_path(&mut self, prompt: &[u32], now: u64) {
        for n in self.path(prompt) {
            self.touch(n, now);
        }
    }

    /// Add a checkpoint at `tokens`. `Err(ckpt)` hands it back when one
    /// already exists there.
    pub fn insert(&mut self, tokens: &[u32], ckpt: Ckpt) -> Result<NodeId, Ckpt> {
        assert!(!tokens.is_empty(), "a checkpoint needs at least one token");
        let mut cur = ROOT;
        let mut pos = 0;
        let target = loop {
            if pos == tokens.len() {
                break cur;
            }
            let next = self.n(cur).children.iter().copied().find(|&c| self.n(c).edge[0] == tokens[pos]);
            let Some(c) = next else {
                let leaf = self.new_node(Node { parent: Some(cur), edge: tokens[pos..].to_vec(), depth: tokens.len(), children: Vec::new(), ckpt: None, credit: 0 });
                self.nm(cur).children.push(leaf);
                break leaf;
            };
            let m = lcp(&self.n(c).edge, &tokens[pos..]);
            if m == self.n(c).edge.len() {
                pos += m;
                cur = c;
                continue;
            }
            // split c's edge at m
            let head = self.n(c).edge[..m].to_vec();
            let mid = self.new_node(Node { parent: Some(cur), edge: head, depth: pos + m, children: vec![c], ckpt: None, credit: 0 });
            {
                let cn = self.nm(c);
                cn.edge.drain(..m);
                cn.parent = Some(mid);
            }
            let ch = &mut self.nm(cur).children;
            let i = ch.iter().position(|&x| x == c).expect("child");
            ch[i] = mid;
            pos += m;
            if pos == tokens.len() {
                break mid;
            }
            let leaf = self.new_node(Node { parent: Some(mid), edge: tokens[pos..].to_vec(), depth: tokens.len(), children: Vec::new(), ckpt: None, credit: 0 });
            self.nm(mid).children.push(leaf);
            break leaf;
        };
        let n = self.nm(target);
        if n.ckpt.is_some() {
            return Err(ckpt);
        }
        n.ckpt = Some(ckpt);
        self.n_ckpt += 1;
        self.nm(target).credit = self.floor;
        Ok(target)
    }

    /// Take a checkpoint out of the tree (the caller releases its memory).
    /// The eviction floor rises to its worth.
    pub fn remove(&mut self, id: NodeId) -> Ckpt {
        self.floor = self.floor.max(self.worth(id));
        let c = self.nm(id).ckpt.take().expect("node holds a checkpoint");
        self.n_ckpt -= 1;
        self.compact(id);
        c
    }

    /// Restore the shape invariant at `id` after its checkpoint went.
    fn compact(&mut self, id: NodeId) {
        if id == ROOT || self.n(id).ckpt.is_some() {
            return;
        }
        let parent = self.n(id).parent.expect("non-root");
        match self.n(id).children.len() {
            0 => {
                let ch = &mut self.nm(parent).children;
                ch.retain(|&x| x != id);
                self.nodes[id] = None;
                self.free.push(id);
                self.compact(parent);
            }
            1 => {
                let child = self.n(id).children[0];
                let mut edge = std::mem::take(&mut self.nm(id).edge);
                {
                    let cn = self.nm(child);
                    edge.extend_from_slice(&cn.edge);
                    cn.edge = edge;
                    cn.parent = Some(parent);
                }
                let ch = &mut self.nm(parent).children;
                let i = ch.iter().position(|&x| x == id).expect("child");
                ch[i] = child;
                self.nodes[id] = None;
                self.free.push(id);
            }
            _ => {}
        }
    }

    /// Structural self-check (tests): every non-root node without a
    /// checkpoint has two or more children, depths add up, children are
    /// keyed by distinct first tokens.
    pub fn check(&self) -> Result<(), String> {
        let mut n_ckpt = 0;
        for (i, n) in self.nodes.iter().enumerate() {
            let Some(n) = n else { continue };
            if n.ckpt.is_some() {
                n_ckpt += 1;
            }
            if i != ROOT {
                let p = self.n(n.parent.ok_or("orphan")?);
                if n.edge.is_empty() || p.depth + n.edge.len() != n.depth {
                    return Err(format!("node {i}: bad edge/depth"));
                }
                if n.ckpt.is_none() && n.children.len() < 2 {
                    return Err(format!("node {i}: uncompacted"));
                }
            }
            let mut firsts: Vec<u32> = n.children.iter().map(|&c| self.n(c).edge[0]).collect();
            firsts.sort_unstable();
            firsts.dedup();
            if firsts.len() != n.children.len() {
                return Err(format!("node {i}: children share a first token"));
            }
            for &c in &n.children {
                if self.n(c).parent != Some(i) {
                    return Err(format!("node {c}: parent link"));
                }
            }
        }
        if n_ckpt != self.n_ckpt {
            return Err("checkpoint count".into());
        }
        Ok(())
    }
}

/// Checkpoint placement for evaluating `prompt` from `start`: exactly
/// `decodrs_engine::Session::plan` (positions in `(start, |prompt|]`,
/// sorted, one kind per position).
///
/// * Chunk every `interval` absolute positions (0 = off),
/// * System just after the first message boundary,
/// * Tail just after the last boundary within `tail_window` of the end
///   (else `|prompt| - 1`),
/// * End at the prompt end.
pub fn placement(prompt: &[u32], start: usize, interval: usize, tail_window: usize, boundary: &[u32]) -> Vec<(usize, CkptKind)> {
    let is_b = |t: u32| boundary.contains(&t);
    let e = prompt.len();
    let mut v: Vec<(usize, CkptKind)> = Vec::new();
    if e == 0 {
        return v;
    }
    if let Some(q) = start.checked_div(interval) {
        let mut p = (q + 1) * interval;
        while p < e {
            v.push((p, CkptKind::Chunk));
            p += interval;
        }
    }
    if let Some(i) = prompt.iter().position(|&t| is_b(t)) {
        v.push((i + 1, CkptKind::System));
    }
    let lo = e.saturating_sub(tail_window + 1);
    let tail = (lo..e - 1).rev().find(|&i| is_b(prompt[i])).map(|i| i + 1).unwrap_or(e - 1);
    v.push((tail, CkptKind::Tail));
    v.push((e, CkptKind::End));
    normalize_plan(&mut v, start, e);
    v
}

/// Keep points in `(start, end]`, sorted, one per position (highest rank).
pub fn normalize_plan(v: &mut Vec<(usize, CkptKind)>, start: usize, end: usize) {
    v.retain(|&(p, _)| p > start && p <= end && p > 0);
    v.sort_by_key(|&(p, k)| (p, std::cmp::Reverse(k.rank())));
    v.dedup_by_key(|x| x.0);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ck(req: u64, kind: CkptKind) -> Ckpt {
        Ckpt { slot: None, pages: PageTable::default(), kind, req, last_used: req }
    }

    #[test]
    fn insert_split_lookup_remove() {
        let mut t = PrefixTree::new();
        let a = t.insert(&[1, 2, 3, 4, 5], ck(1, CkptKind::End)).unwrap();
        let b = t.insert(&[1, 2, 3, 9, 9], ck(2, CkptKind::End)).unwrap();
        t.check().unwrap();
        // branch node at 3 has no checkpoint
        assert_eq!(t.len(), 2);
        assert_eq!(t.lookup(&[1, 2, 3, 4, 5, 6], 6, false), Some(Hit { node: a, pos: 5 }));
        assert_eq!(t.lookup(&[1, 2, 3, 4, 5, 6], 4, false), None);
        // without recurrent state, any prefix resumes
        let h = t.lookup(&[1, 2, 3, 4, 7], 5, true).unwrap();
        assert_eq!(h.pos, 4);
        assert_eq!(h.node, a);
        let h = t.lookup(&[1, 2, 3, 7], 4, true).unwrap();
        assert_eq!(h.pos, 3);
        assert!(h.node == a || h.node == b);
        // a checkpoint at the branch point
        let m = t.insert(&[1, 2, 3], ck(3, CkptKind::Branch)).unwrap();
        t.check().unwrap();
        assert_eq!(t.lookup(&[1, 2, 3, 7], 4, false), Some(Hit { node: m, pos: 3 }));
        assert_eq!(t.path(&[1, 2, 3, 9, 9, 1]), vec![m, b]);
        assert!(t.insert(&[1, 2, 3], ck(4, CkptKind::Chunk)).is_err());
        assert_eq!(t.find(&[1, 2, 3, 9, 9]), Some(b));
        assert_eq!(t.find(&[1, 2, 3, 9]), None);
        assert_eq!(t.tokens(b), vec![1, 2, 3, 9, 9]);
        // remove the middle: the node stays as a branch point
        t.remove(m);
        t.check().unwrap();
        t.remove(a);
        t.check().unwrap();
        // b's node keeps its id and now carries the whole prefix
        assert_eq!(t.tokens(b), vec![1, 2, 3, 9, 9]);
        assert_eq!(t.lookup(&[1, 2, 3, 9, 9, 9], 6, false), Some(Hit { node: b, pos: 5 }));
        t.remove(b);
        t.check().unwrap();
        assert!(t.is_empty());
        assert_eq!(t.nodes.iter().filter(|n| n.is_some()).count(), 1);
    }

    #[test]
    fn random_insert_remove_against_a_list() {
        let mut x: u64 = 12345;
        let mut rnd = |n: u64| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x % n
        };
        let mut t = PrefixTree::new();
        let mut list: Vec<(Vec<u32>, NodeId)> = Vec::new();
        for step in 0..4000 {
            if rnd(3) > 0 || list.is_empty() {
                let len = 1 + rnd(12) as usize;
                let toks: Vec<u32> = (0..len).map(|_| rnd(3) as u32).collect();
                match t.insert(&toks, ck(step, CkptKind::Chunk)) {
                    Ok(id) => list.push((toks, id)),
                    Err(_) => assert!(list.iter().any(|(v, _)| *v == toks)),
                }
            } else {
                let i = rnd(list.len() as u64) as usize;
                let (_, id) = list.swap_remove(i);
                t.remove(id);
            }
            t.check().unwrap();
            for (v, id) in &list {
                assert_eq!(t.tokens(*id), *v);
            }
            let q: Vec<u32> = (0..rnd(14)).map(|_| rnd(3) as u32).collect();
            let max = rnd(q.len() as u64 + 1) as usize;
            let want = list.iter().filter(|(v, _)| v.len() <= max && q.starts_with(v)).map(|(v, _)| v.len()).max();
            assert_eq!(t.lookup(&q, max, false).map(|h| h.pos), want);
            // any position: the longest common prefix with any checkpoint
            let lcp_any = list.iter().map(|(v, _)| lcp(v, &q[..max])).max();
            let got = t.lookup(&q, max, true);
            match lcp_any {
                Some(l) if l > 0 => {
                    let h = got.unwrap();
                    assert_eq!(h.pos, l);
                    assert!(lcp(&t.tokens(h.node), &q) >= l);
                }
                _ => assert!(got.is_none()),
            }
        }
    }

    #[test]
    fn placement_points() {
        // boundary = 1; prompt: 10 system tokens, BND, 20 user tokens, BND, 3 gen-prefix
        let mut p: Vec<u32> = vec![5; 10];
        p.push(1);
        p.extend(vec![6; 20]);
        p.push(1);
        p.extend([7, 8, 9]);
        let v = placement(&p, 0, 8, 32, &[1]);
        assert_eq!(
            v,
            vec![
                (8, CkptKind::Chunk),
                (11, CkptKind::System),
                (16, CkptKind::Chunk),
                (24, CkptKind::Chunk),
                (32, CkptKind::Tail),
                (35, CkptKind::End)
            ]
        );
        assert_eq!(placement(&p, 30, 8, 32, &[1]), vec![(32, CkptKind::Tail), (35, CkptKind::End)]);
    }
}

//! Eviction order: GreedyDual over the prompt tokens a checkpoint saves.
//!
//! A checkpoint *saves* the tokens between the nearest checkpoint above it
//! and itself: what a request resuming from it evaluates again once it is
//! gone. Its *worth* is that saving on top of the eviction floor at its last
//! use. The checkpoint of the lowest worth goes first, and the floor rises
//! to the worth of whatever goes.
//!
//! So an eviction costs a later request at most the victim's saving: the
//! prompt end one token past a Tail checkpoint goes before the trunk of a
//! shared prefix, whatever their kinds. And every checkpoint ages: one that
//! is not used again is overtaken by the floor, hence by the checkpoints
//! made and used since, once the pool has given up as many tokens as it
//! saves. Nothing else marks a conversation or a client that is gone.

use super::{NodeId, PrefixTree};

impl PrefixTree {
    /// Prompt tokens to evaluate again if this checkpoint went: its depth
    /// past the nearest checkpoint above it.
    pub fn saves(&self, id: NodeId) -> usize {
        let depth = self.n(id).depth;
        let mut up = self.n(id).parent;
        while let Some(p) = up {
            if self.n(p).ckpt.is_some() {
                return depth - self.n(p).depth;
            }
            up = self.n(p).parent;
        }
        depth
    }

    /// Eviction priority (lowest goes first): the saving on top of the
    /// floor at the last use.
    pub fn worth(&self, id: NodeId) -> u64 {
        self.n(id).credit + self.saves(id) as u64
    }

    /// The highest worth removed so far: where a checkpoint made or used
    /// now starts from.
    pub fn floor(&self) -> u64 {
        self.floor
    }

    /// Checkpoints in eviction order (first = first to go), leaving out
    /// `pinned`: by worth, then least recently used.
    pub fn evict_order(&self, pinned: &[NodeId]) -> Vec<NodeId> {
        let mut v: Vec<(u64, u64, NodeId)> = self.ids().into_iter().filter(|id| !pinned.contains(id)).map(|id| (self.worth(id), self.get(id).last_used, id)).collect();
        v.sort_unstable();
        v.into_iter().map(|x| x.2).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::super::{Ckpt, CkptKind};
    use super::*;
    use crate::alloc::PageTable;

    fn put(t: &mut PrefixTree, depth: usize, branch: u32, kind: CkptKind, now: u64) -> NodeId {
        // one trunk of 10 tokens, then a branch of its own
        let tokens: Vec<u32> = (0..depth).map(|i| if i < 10 { 1 } else { branch }).collect();
        t.insert(&tokens, Ckpt { slot: None, pages: PageTable::default(), kind, req: now, last_used: now }).unwrap()
    }

    #[test]
    fn the_smallest_saving_goes_first_whatever_the_kind() {
        let mut t = PrefixTree::new();
        let trunk = put(&mut t, 10, 0, CkptKind::Chunk, 1);
        let tail = put(&mut t, 19, 2, CkptKind::Tail, 2);
        let end = put(&mut t, 20, 2, CkptKind::End, 3);
        let finish = put(&mut t, 24, 2, CkptKind::Finish, 4);
        let system = put(&mut t, 13, 3, CkptKind::System, 5);
        assert_eq!([trunk, tail, end, finish, system].map(|c| t.saves(c)), [10, 9, 1, 4, 3]);
        assert_eq!(t.evict_order(&[]), vec![end, system, finish, tail, trunk]);
        assert_eq!(t.evict_order(&[end, tail]), vec![system, finish, trunk]);
        // what hung below a checkpoint that went takes over its saving
        t.remove(end);
        assert_eq!(t.saves(finish), 5);
        t.remove(tail);
        assert_eq!(t.saves(finish), 14);
        assert_eq!(t.evict_order(&[]), vec![system, trunk, finish]);
        // equal worth: least recently used first
        let other = put(&mut t, 13, 4, CkptKind::End, 0);
        assert_eq!(t.worth(other), t.worth(system) + t.floor());
    }

    #[test]
    fn an_unused_checkpoint_is_overtaken_by_newer_ones() {
        let mut t = PrefixTree::new();
        // a finished conversation: 40 tokens, saving 40
        let old = put(&mut t, 40, 2, CkptKind::End, 1);
        // newer conversations of 30 tokens each, the pool holding two checkpoints
        let mut gone = Vec::new();
        for (now, branch) in (2..8).zip(3..) {
            let new = put(&mut t, 30, branch, CkptKind::End, now);
            if t.len() > 2 {
                let first = t.evict_order(&[new])[0];
                gone.push(first == old);
                t.remove(first);
            }
        }
        // it outlasts the two newcomers made before the floor moved (they
        // save less), not the third, which starts from the floor
        assert_eq!(gone, vec![false, false, true, false, false]);
        assert_eq!(t.floor(), 60);
        // using a checkpoint lifts it to the floor again
        let ids = t.evict_order(&[]);
        t.touch(ids[0], 9);
        assert_eq!(t.evict_order(&[]), vec![ids[1], ids[0]]);
        t.check().unwrap();
    }
}

//! Attention through a page table (`Backend::attention_paged`): bit-identical
//! to the same kernels over a contiguous cache, on pages scattered through a
//! pool; and the prefill kernel gives a query the same bits at any row count.

mod common;

use decodrs_gpu::{AttnArgs, Backend, PagedKv, View};
use common::backends;

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn normals(&mut self, n: usize, scale: f32) -> Vec<f32> {
        (0..n)
            .map(|_| {
                let s: f32 = (0..6).map(|_| (self.next() % 2001) as f32 / 1000.0 - 1.0).sum();
                s * scale * 0.7
            })
            .collect()
    }
}

/// A contiguous cache and the same rows in pages scattered through a pool.
struct Caches {
    k: View,
    v: View,
    pg: PagedKv,
}

fn build(be: &mut dyn Backend, rng: &mut Rng, n_kv: usize, nkv: usize, hd: usize, page_rows: usize) -> Caches {
    let row = nkv * hd * 2;
    let kf = be.alloc_f32(&rng.normals(n_kv * nkv * hd, 1.0)).unwrap();
    let vf = be.alloc_f32(&rng.normals(n_kv * nkv * hd, 2.0)).unwrap();
    let (k, v) = (be.alloc(n_kv * row).unwrap(), be.alloc(n_kv * row).unwrap());
    be.store_f16(kf.into(), k.into(), n_kv * nkv * hd).unwrap();
    be.store_f16(vf.into(), v.into(), n_kv * nkv * hd).unwrap();
    // a page: [other layers: 3 rows' worth][K block][one row of padding][V block]
    let (k_off, v_off) = (3 * row, 3 * row + page_rows * row + row);
    let page_bytes = v_off + page_rows * row;
    let n_pages = n_kv.div_ceil(page_rows);
    let slots = 2 * n_pages + 1;
    let pool = be.alloc(64 + slots * page_bytes).unwrap();
    // everything outside the valid rows is f16 NaN: reading it must not matter
    be.upload(pool.into(), &vec![0x7eu8; 64 + slots * page_bytes]).unwrap();
    // pages in a scrambled order, never adjacent
    let mut order: Vec<usize> = (0..n_pages).map(|i| (i * 7 + 3) % n_pages).collect();
    if n_pages % 7 == 0 {
        order = (0..n_pages).rev().collect();
    }
    let mut table = Vec::new();
    for (i, slot) in order.iter().enumerate() {
        let off = (2 * slot + 1) * page_bytes;
        let rows = (n_kv - i * page_rows).min(page_rows);
        be.copy(View { buf: k, off: i * page_rows * row }, pool.at(64 + off + k_off), rows * row).unwrap();
        be.copy(View { buf: v, off: i * page_rows * row }, pool.at(64 + off + v_off), rows * row).unwrap();
        table.extend_from_slice(&(off as u64).to_le_bytes());
    }
    let tbl = be.alloc(table.len().max(16)).unwrap();
    be.upload(tbl.into(), &table).unwrap();
    Caches { k: k.into(), v: v.into(), pg: PagedKv { table: tbl.into(), pool: pool.at(64), k_off, v_off, page_rows } }
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

#[test]
fn paged_decode_attention_equals_contiguous_bitwise() {
    let Some((_, mut nv)) = backends() else { return };
    let mut rng = Rng(0x51ed);
    for (n_tok, n_kv, nh, nkv, hd, page_rows) in [
        (1usize, 1usize, 24usize, 4usize, 256usize, 256usize),
        (1, 255, 24, 4, 256, 256),
        (1, 257, 24, 4, 256, 256),
        (2, 257, 24, 4, 256, 256),
        (2, 512, 24, 4, 256, 256),
        (1, 3001, 24, 4, 256, 256),
        (2, 2200, 24, 4, 256, 256),
        (2, 2177, 24, 4, 256, 256),
        (1, 700, 6, 2, 64, 64),
        (2, 131, 6, 3, 96, 16),
    ] {
        let c = build(&mut nv, &mut rng, n_kv, nkv, hd, page_rows);
        let q = nv.alloc_f32(&rng.normals(n_tok * nh * hd, 3.0)).unwrap();
        let (o0, o1) = (nv.alloc(n_tok * nh * hd * 4).unwrap(), nv.alloc(n_tok * nh * hd * 4).unwrap());
        let a = AttnArgs { q: q.into(), k_cache: c.k, v_cache: c.v, out: o0.into(), n_tok, n_kv, n_head: nh, n_head_kv: nkv, hd, scale: 1.0 / (hd as f32).sqrt() };
        nv.attention_pair(&a).unwrap();
        nv.attention_paged(&AttnArgs { out: o1.into(), ..a }, &c.pg, true).unwrap();
        let (want, got) = (nv.download_f32(o0.into(), n_tok * nh * hd).unwrap(), nv.download_f32(o1.into(), n_tok * nh * hd).unwrap());
        assert!(want.iter().any(|x| *x != 0.0));
        assert_eq!(bits(&got), bits(&want), "decode n_tok={n_tok} n_kv={n_kv} {nh}/{nkv}/{hd} page {page_rows}");
    }
}

#[test]
fn paged_prefill_attention_equals_contiguous_bitwise_at_any_row_count() {
    let Some((_, mut nv)) = backends() else { return };
    // the contiguous reference takes the tensor-core kernel at every row count too
    nv.options_mut().attn_mma_min_tokens = 1;
    let mut rng = Rng(0xabcde);
    for (n_tok, n_kv, nh, nkv, page_rows) in [(1usize, 1usize, 24usize, 4usize, 256usize), (5, 261, 24, 4, 256), (16, 16, 24, 4, 256), (100, 777, 24, 4, 256), (256, 1300, 24, 4, 256), (37, 2500, 6, 1, 64), (3, 40, 8, 8, 16)] {
        let hd = 256;
        let w = nh * hd;
        let c = build(&mut nv, &mut rng, n_kv, nkv, hd, page_rows);
        let q = nv.alloc_f32(&rng.normals(n_tok * w, 3.0)).unwrap();
        let (o0, o1, o2) = (nv.alloc(n_tok * w * 4).unwrap(), nv.alloc(n_tok * w * 4).unwrap(), nv.alloc(n_tok * w * 4).unwrap());
        let a = AttnArgs { q: q.into(), k_cache: c.k, v_cache: c.v, out: o0.into(), n_tok, n_kv, n_head: nh, n_head_kv: nkv, hd, scale: 1.0 / (hd as f32).sqrt() };
        nv.attention(&a).unwrap();
        nv.attention_paged(&AttnArgs { out: o1.into(), ..a }, &c.pg, false).unwrap();
        let (want, got) = (nv.download_f32(o0.into(), n_tok * w).unwrap(), nv.download_f32(o1.into(), n_tok * w).unwrap());
        assert!(want.iter().any(|x| *x != 0.0));
        assert_eq!(bits(&got), bits(&want), "prefill n_tok={n_tok} n_kv={n_kv} {nh}/{nkv} page {page_rows}");
        // every query alone, and the queries in uneven pieces: the same bits
        let mut t = 0;
        for piece in [1usize, 3, 1, 17, 2, 64, 1000] {
            let n = piece.min(n_tok - t);
            if n == 0 {
                break;
            }
            let one = AttnArgs { q: View { buf: q, off: t * w * 4 }, out: View { buf: o2, off: t * w * 4 }, n_tok: n, n_kv: n_kv - n_tok + t + n, ..a };
            nv.attention_paged(&one, &c.pg, false).unwrap();
            t += n;
        }
        let pieces = nv.download_f32(o2.into(), t * w).unwrap();
        assert_eq!(bits(&pieces), bits(&want[..t * w]), "prefill in pieces n_tok={n_tok} n_kv={n_kv} {nh}/{nkv}");
    }
}

/// The fallback every backend has (pages gathered into a contiguous cache).
#[test]
fn paged_attention_gather_matches_contiguous() {
    let Some((mut cpu, _)) = backends() else { return };
    let mut rng = Rng(77);
    let (n_tok, n_kv, nh, nkv, hd, page_rows) = (3usize, 70usize, 4usize, 2usize, 32usize, 16usize);
    let c = build(&mut cpu, &mut rng, n_kv, nkv, hd, page_rows);
    let q = cpu.alloc_f32(&rng.normals(n_tok * nh * hd, 3.0)).unwrap();
    let (o0, o1) = (cpu.alloc(n_tok * nh * hd * 4).unwrap(), cpu.alloc(n_tok * nh * hd * 4).unwrap());
    let a = AttnArgs { q: q.into(), k_cache: c.k, v_cache: c.v, out: o0.into(), n_tok, n_kv, n_head: nh, n_head_kv: nkv, hd, scale: 1.0 / (hd as f32).sqrt() };
    cpu.attention(&a).unwrap();
    cpu.attention_paged(&AttnArgs { out: o1.into(), ..a }, &c.pg, false).unwrap();
    assert_eq!(bits(&cpu.download_f32(o1.into(), n_tok * nh * hd).unwrap()), bits(&cpu.download_f32(o0.into(), n_tok * nh * hd).unwrap()));
}

/// Launches of several sequences queued back to back do not disturb each other.
#[test]
fn paged_decode_attention_back_to_back() {
    let Some((_, mut nv)) = backends() else { return };
    let mut rng = Rng(0x77aa);
    for (nh, nkv, hd, page_rows, kvs) in [(4usize, 2usize, 64usize, 16usize, [8usize, 4, 40]), (24, 4, 256, 256, [8, 300, 700]), (4, 2, 64, 16, [1, 2, 3])] {
        let w = nh * hd;
        let caches: Vec<Caches> = kvs.iter().map(|n| build(&mut nv, &mut rng, *n, nkv, hd, page_rows)).collect();
        let q = nv.alloc_f32(&rng.normals(3 * w, 3.0)).unwrap();
        let (alone, together) = (nv.alloc(3 * w * 4).unwrap(), nv.alloc(3 * w * 4).unwrap());
        let args = |i: usize, out: decodrs_gpu::Buf| AttnArgs { q: View { buf: q, off: i * w * 4 }, k_cache: caches[i].k, v_cache: caches[i].v, out: View { buf: out, off: i * w * 4 }, n_tok: 1, n_kv: kvs[i], n_head: nh, n_head_kv: nkv, hd, scale: 1.0 / (hd as f32).sqrt() };
        for i in 0..3 {
            nv.attention_paged(&args(i, alone), &caches[i].pg, true).unwrap();
            nv.sync().unwrap();
        }
        for i in 0..3 {
            nv.attention_paged(&args(i, together), &caches[i].pg, true).unwrap();
        }
        let (a, t) = (nv.download_f32(alone.into(), 3 * w).unwrap(), nv.download_f32(together.into(), 3 * w).unwrap());
        for i in 0..3 {
            assert_eq!(bits(&t[i * w..(i + 1) * w]), bits(&a[i * w..(i + 1) * w]), "{nh}/{nkv}/{hd}: sequence {i} of three back to back");
        }
        // the contiguous kernel, the same way
        let (alone, together) = (nv.alloc(3 * w * 4).unwrap(), nv.alloc(3 * w * 4).unwrap());
        for i in 0..3 {
            nv.attention_pair(&args(i, alone)).unwrap();
            nv.sync().unwrap();
        }
        for i in 0..3 {
            nv.attention_pair(&args(i, together)).unwrap();
        }
        let (a2, t2) = (nv.download_f32(alone.into(), 3 * w).unwrap(), nv.download_f32(together.into(), 3 * w).unwrap());
        assert_eq!(bits(&a2), bits(&a), "{nh}/{nkv}/{hd}: contiguous = paged");
        assert_eq!(bits(&t2), bits(&a2), "{nh}/{nkv}/{hd}: contiguous back to back");
    }
}

/// `attention_shared`: rows of sequences sharing a prefix equal the same
/// rows alone, bit for bit, and agree with the reference attention.
#[test]
fn shared_attention_equals_sequences_alone_bitwise() {
    use decodrs_gpu::{SeqKv, ATTN_CHUNK_KEYS};
    let Some((mut cpu, mut nv)) = backends() else { return };
    let (nh, nkv, hd, pr) = (24usize, 4usize, 256usize, 256usize);
    let (row, w) = (nkv * hd * 2, nh * hd);
    let mut rng = Rng(0xc0ffee);
    // (shared positions, private lengths): one chunk shared; three chunks and a ragged tail; nothing shared
    for (shared, lens) in [(1024usize, vec![1usize, 300, 1024, 1500]), (3 * 1024 + 256, vec![17, 1, 2049, 700, 5, 90, 1300]), (0, vec![40, 2000]), (2048, vec![3]), (1024, (1..=16).map(|i| 37 * i).collect())] {
        let n = lens.len();
        let n_max = shared + lens.iter().max().unwrap();
        // one page layout for all: [K block][V block]
        let (k_off, v_off) = (0usize, pr * row);
        let page_bytes = 2 * pr * row;
        let sp = shared / pr; // shared pages (whole)
        let own_pages: Vec<usize> = lens.iter().map(|l| (shared + l).div_ceil(pr) - sp).collect();
        let total_pages = sp + own_pages.iter().sum::<usize>();
        let pool = nv.alloc(total_pages * page_bytes).unwrap();
        nv.upload(pool.into(), &vec![0x7eu8; total_pages * page_bytes]).unwrap();
        let fill = |nv: &mut decodrs_gpu::nv::NvBackend, rng: &mut Rng, page: usize, rows: usize| -> (Vec<f32>, Vec<f32>) {
            let (k, v) = (rng.normals(rows * nkv * hd, 1.0), rng.normals(rows * nkv * hd, 2.0));
            let (kb, vb) = (nv.alloc_f32(&k).unwrap(), nv.alloc_f32(&v).unwrap());
            nv.store_f16(kb.into(), pool.at(page * page_bytes + k_off), rows * nkv * hd).unwrap();
            nv.store_f16(vb.into(), pool.at(page * page_bytes + v_off), rows * nkv * hd).unwrap();
            (k, v)
        };
        // shared pages sit at the end of the pool, private ones scattered before them
        let (mut ks, mut vs): (Vec<f32>, Vec<f32>) = (Vec::new(), Vec::new());
        for p in 0..sp {
            let (k, v) = fill(&mut nv, &mut rng, total_pages - 1 - p, pr);
            ks.extend(k);
            vs.extend(v);
        }
        let mut next = 0usize;
        let mut tables = Vec::new();
        let mut flat: Vec<(Vec<f32>, Vec<f32>)> = Vec::new();
        for (i, l) in lens.iter().enumerate() {
            let mut raw: Vec<u8> = (0..sp).flat_map(|p| (((total_pages - 1 - p) * page_bytes) as u64).to_le_bytes()).collect();
            let (mut k, mut v) = (ks.clone(), vs.clone());
            let mut left = shared + l - sp * pr;
            for _ in 0..own_pages[i] {
                let rows = left.min(pr);
                let (kk, vv) = fill(&mut nv, &mut rng, next, rows);
                k.extend(kk);
                v.extend(vv);
                raw.extend(((next * page_bytes) as u64).to_le_bytes());
                next += 1;
                left -= rows;
            }
            let t = nv.alloc(raw.len().max(16)).unwrap();
            nv.upload(t.into(), &raw).unwrap();
            tables.push(SeqKv { table: t.into(), n_kv: shared + l });
            flat.push((k, v));
        }
        let shared_keys = shared / ATTN_CHUNK_KEYS * ATTN_CHUNK_KEYS;
        let qh = rng.normals(n * w, 3.0);
        let q = nv.alloc_f32(&qh).unwrap();
        let (together, alone) = (nv.alloc(n * w * 4).unwrap(), nv.alloc(n * w * 4).unwrap());
        let pg = PagedKv { table: tables[0].table, pool: pool.into(), k_off, v_off, page_rows: pr };
        let a = AttnArgs { q: q.into(), k_cache: pool.into(), v_cache: pool.into(), out: together.into(), n_tok: n, n_kv: n_max, n_head: nh, n_head_kv: nkv, hd, scale: 1.0 / (hd as f32).sqrt() };
        nv.attention_shared(&a, &pg, &tables, shared_keys).unwrap();
        for i in 0..n {
            let one = AttnArgs { q: View { buf: q, off: i * w * 4 }, out: View { buf: alone, off: i * w * 4 }, ..a };
            nv.attention_shared(&one, &pg, &tables[i..i + 1], 0).unwrap();
        }
        let (t, al) = (nv.download_f32(together.into(), n * w).unwrap(), nv.download_f32(alone.into(), n * w).unwrap());
        assert!(t.iter().all(|x| x.is_finite()) && t.iter().any(|x| *x != 0.0));
        for i in 0..n {
            assert_eq!(bits(&t[i * w..(i + 1) * w]), bits(&al[i * w..(i + 1) * w]), "shared {shared}: sequence {i} ({} keys) of {n}", shared + lens[i]);
        }
        // against the reference on contiguous caches
        for i in 0..n {
            let n_kv = shared + lens[i];
            let (kb, vb) = (cpu.alloc_f32(&flat[i].0).unwrap(), cpu.alloc_f32(&flat[i].1).unwrap());
            let (kc, vc) = (cpu.alloc(n_kv * row).unwrap(), cpu.alloc(n_kv * row).unwrap());
            cpu.store_f16(kb.into(), kc.into(), n_kv * nkv * hd).unwrap();
            cpu.store_f16(vb.into(), vc.into(), n_kv * nkv * hd).unwrap();
            let (cq, co) = (cpu.alloc_f32(&qh[i * w..(i + 1) * w]).unwrap(), cpu.alloc(w * 4).unwrap());
            cpu.attention(&AttnArgs { q: cq.into(), k_cache: kc.into(), v_cache: vc.into(), out: co.into(), n_tok: 1, n_kv, n_head: nh, n_head_kv: nkv, hd, scale: 1.0 / (hd as f32).sqrt() }).unwrap();
            let want = cpu.download_f32(co.into(), w).unwrap();
            common::assert_close(&format!("shared {shared}: sequence {i} against the reference"), &t[i * w..(i + 1) * w], &want, 0.0, 6.4e-3);
        }
    }
}

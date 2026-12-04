//! Decode rows on the tensor cores (`q3_attn_dm`, `NvBackend::set_q3_attn_dec`)
//! against the CPU definition, and the claim that grouping rows on shared key
//! chunks is about loads only: a decode row's bits are the same alone, in a
//! group of 8, in a group beside other rows and prompt rows, in another slot
//! of its group, and with `shared_keys` 0 or > 0.
//!
//! The same for key chunks of 256 and 128 positions (`set_q3_dm_chunk`:
//! another arithmetic, the same for every row): a row's bits do not depend
//! on which CTA computes its chunks (one per chunk, one per 512 keys of
//! chunks, the few-row variant) or on its company.
//!
//! Tolerance: the f32 kernels' bound, |d| <= 2e-5 + 2e-4 |cpu| (q and the
//! probabilities are carried as two f16 parts each, ~2^-22 relative; the
//! rest is f32 summation order and ex2.approx).

mod common;
#[path = "q3_common/mod.rs"]
mod q3_common;

use common::{assert_close, backends, worst};
use decodrs_gpu::cpu::CpuBackend;
use decodrs_gpu::nv::NvBackend;
use decodrs_gpu::q3::{Q3Attn, Qwen3Ops};
use decodrs_gpu::Backend;
use q3_common::*;

fn backends_dm() -> Option<(CpuBackend, NvBackend)> {
    let (cpu, mut nv) = backends()?;
    nv.set_q3_attn_dec(Some(true));
    Some((cpu, nv))
}

fn attention<B: Qwen3Ops>(be: &mut B, h: &Host, shared_keys: usize, decode_rows: usize) -> Vec<f32> {
    let d = upload(be, h);
    let out = be.alloc(h.n_rows * QW * 4).unwrap();
    let a = Q3Attn { rows: &d.rows, q: d.x, kv: d.kv, out: out.into(), n_head: NH, n_head_kv: NKV, hd: HD, scale: 1.0 / (HD as f32).sqrt(), shared_keys, decode_rows, carry: None };
    be.q3_attention(&a).unwrap();
    let v = be.download_f32(out.into(), h.n_rows * QW).unwrap();
    be.free(out).unwrap();
    release(be, d);
    v
}

/// The table row of sequence `i` of `h`.
fn table(h: &Host, i: usize) -> Vec<u32> {
    h.words[2 * h.n_rows + 2 * h.seqs.len()..][i * h.stride..(i + 1) * h.stride].to_vec()
}

/// The first row of sequence `i` of `h` in its x / outputs.
fn first_row(h: &Host, i: usize) -> usize {
    h.seqs[..i].iter().map(|s| s.1).sum()
}

/// A call of sequences `idx` of `h`, in that order, over the same pool.
fn subset(h: &Host, idx: &[usize]) -> Host {
    let seqs: Vec<(usize, usize)> = idx.iter().map(|&i| h.seqs[i]).collect();
    let n_rows: usize = seqs.iter().map(|s| s.1).sum();
    let mut words: Vec<u32> = seqs.iter().flat_map(|&(p, n)| (p..p + n).map(|x| x as u32)).collect();
    for (k, &(_, n)) in seqs.iter().enumerate() {
        words.extend(std::iter::repeat_n(k as u32, n));
    }
    let mut first = 0;
    for &(_, n) in &seqs {
        words.extend([first as u32, n as u32]);
        first += n;
    }
    for &i in idx {
        words.extend(table(h, i));
    }
    let x = idx.iter().flat_map(|&i| h.x[first_row(h, i) * QW..(first_row(h, i) + h.seqs[i].1) * QW].to_vec()).collect();
    Host { seqs, page_rows: h.page_rows, stride: h.stride, n_blocks: h.n_blocks, n_rows, words, pool: h.pool.clone(), x }
}

/// Make the first `n` positions of every sequence the same pages (a shared prefix).
fn share_prefix(h: &mut Host, n: usize) {
    let t0 = 2 * h.n_rows + 2 * h.seqs.len();
    for s in 1..h.seqs.len() {
        for e in 0..n / h.page_rows {
            h.words[t0 + s * h.stride + e] = h.words[t0 + e];
        }
    }
}

#[test]
fn decode_rows_match_cpu_at_chunk_edges() {
    let Some((mut cpu, mut nv)) = backends_dm() else { return };
    let seqs = [(0, 1), (63, 1), (64, 1), (254, 1), (255, 1), (256, 1), (511, 1), (512, 1), (1023, 1), (1024, 1), (2000, 1), (300, 9)];
    let h = Host::new(&seqs, 16, QW, 31);
    let nd = seqs.len() - 1;
    let want = attention(&mut cpu, &h, 0, nd);
    let got = attention(&mut nv, &h, 0, nd);
    let (w, i) = worst(&got[..nd * QW], &want[..nd * QW], 2e-4, 2e-5);
    eprintln!("decode rows: worst {w:.3} of tolerance at {i}");
    assert_close("q3_attn_dm decode rows", &got[..nd * QW], &want[..nd * QW], 2e-4, 2e-5);
}

#[test]
fn decode_rows_do_not_depend_on_their_group() {
    let Some((mut cpu, mut nv)) = backends_dm() else { return };
    // 12 decode rows past a shared prefix of 1024 positions (2 chunks of 512),
    // then two prompt sequences
    let mut seqs: Vec<(usize, usize)> = (0..12).map(|i| (1100 + 77 * i, 1)).collect();
    seqs.extend([(1500, 5), (1030, 3)]);
    let mut h = Host::new(&seqs, 16, QW, 32);
    share_prefix(&mut h, 1024);
    let nd = 12;
    let full = attention(&mut nv, &h, 1024, nd);
    let want = attention(&mut cpu, &h, 1024, nd);
    let (w, _) = worst(&full[..nd * QW], &want[..nd * QW], 2e-4, 2e-5);
    eprintln!("decode rows with a shared prefix: worst {w:.3} of tolerance");
    assert_close("q3_attn_dm shared prefix", &full[..nd * QW], &want[..nd * QW], 2e-4, 2e-5);
    let row = |v: &[f32], k: usize| v[k * QW..(k + 1) * QW].to_vec();
    // no grouping at all
    let ungrouped = attention(&mut nv, &h, 0, nd);
    assert!(ungrouped[..nd * QW] == full[..nd * QW], "shared_keys 0 vs 1024 changed decode rows");
    // each row alone
    for k in 0..nd {
        let alone = attention(&mut nv, &subset(&h, &[k]), 1024, 1);
        assert!(alone == row(&full, k), "decode row {k} alone differs from its row in the group");
    }
    // reversed order (other slots, other groups), with the prompt rows
    let mut idx: Vec<usize> = (0..nd).rev().collect();
    idx.extend([12, 13]);
    let rev = attention(&mut nv, &subset(&h, &idx), 1024, nd);
    for (slot, &k) in idx[..nd].iter().enumerate() {
        assert!(row(&rev, slot) == row(&full, k), "decode row {k} in slot {slot} of the reversed call differs");
    }
    // a group of 8 exactly, and a call of 3
    for sel in [vec![3usize, 1, 4, 0, 5, 9, 2, 6], vec![7, 11, 8]] {
        let got = attention(&mut nv, &subset(&h, &sel), 1024, sel.len());
        for (slot, &k) in sel.iter().enumerate() {
            assert!(row(&got, slot) == row(&full, k), "decode row {k} in a call of {} differs", sel.len());
        }
    }
}

/// Every load choice of one chunk size gives the same bits, and those are
/// within the f32 bound of the CPU definition.
#[test]
fn chunk_sizes_are_pass_independent() {
    use decodrs_gpu::nv::q3_attn_dm::DmChunk;
    let Some((mut cpu, mut nv)) = backends_dm() else { return };
    // decode rows around every block and chunk edge of 128, 256 and 512, past a
    // shared prefix or not, then prompt rows
    let pos = [1100usize, 1151, 1152, 1215, 1216, 1279, 1280, 1407, 1408, 1535, 1536, 2047];
    let mut seqs: Vec<(usize, usize)> = pos.iter().map(|&p| (p, 1)).collect();
    seqs.extend([(1500, 5), (1030, 3)]);
    let nd = pos.len();
    let mut shared = Host::new(&seqs, 16, QW, 71);
    share_prefix(&mut shared, 1024);
    let short: Vec<(usize, usize)> = [0usize, 63, 64, 127, 128, 255, 256, 300, 383, 384, 511, 512].iter().map(|&p| (p, 1)).collect();
    let plain = Host::new(&short, 16, QW, 72);
    for chunk in [DmChunk::K512, DmChunk::K256, DmChunk::K128] {
        nv.set_q3_dm_chunk(Some(chunk));
        for (h, sk) in [(&shared, 1024usize), (&shared, 0), (&plain, 0)] {
            // the definition: each row alone, one CTA per chunk, the normal kernel
            nv.set_q3_dm_span1(Some(usize::MAX));
            nv.set_q3_attn_few(Some(false));
            let alone: Vec<Vec<f32>> = (0..nd).map(|k| attention(&mut nv, &subset(h, &[k]), sk, 1)).collect();
            let want = attention(&mut cpu, h, sk, nd);
            for (k, a) in alone.iter().enumerate() {
                assert_close(&format!("{chunk:?} row {k}"), a, &want[k * QW..(k + 1) * QW], 2e-4, 2e-5);
            }
            for (what, span1, few) in [("a CTA per chunk", usize::MAX, false), ("CTAs of 512 keys", 0, false), ("the few-row variant", usize::MAX, true)] {
                nv.set_q3_dm_span1(Some(span1));
                nv.set_q3_attn_few(Some(few));
                let got = attention(&mut nv, h, sk, nd);
                for (k, a) in alone.iter().enumerate() {
                    assert!(got[k * QW..(k + 1) * QW] == a[..], "{chunk:?}, shared {sk}, {what}: decode row {k} differs from the row alone");
                }
                // in other slots and groups
                let idx: Vec<usize> = (0..nd).rev().collect();
                let rev = attention(&mut nv, &subset(h, &idx), sk, nd);
                for (slot, &k) in idx.iter().enumerate() {
                    assert!(rev[slot * QW..(slot + 1) * QW] == alone[k][..], "{chunk:?}, shared {sk}, {what}: decode row {k} in slot {slot} differs");
                }
            }
        }
    }
}

/// Decode attention handing its output on rounded (`Q3Attn::carry`) and the
/// linear reading it (`Q3Linear::x_carried`) give the bits of the two calls
/// without the carry: rows of one and of several chunks (the merge kernel's
/// store), the few-row variant, other chunk sizes, bf16 and f16; a call with
/// prompt rows does not carry and is unchanged too.
#[test]
fn carried_attention_output_gives_the_bits_of_two_plain_calls() {
    use decodrs_gpu::host::{f32_to_bf16, f32_to_f16, Rng};
    use decodrs_gpu::nv::q3_attn_dm::DmChunk;
    use decodrs_gpu::q3::{Q3Linear, Q3Mat};
    use decodrs_gpu::DType;
    let Some((_, mut nv)) = backends_dm() else { return };
    let pos = [0usize, 63, 64, 300, 511, 512, 700, 1500, 2047];
    let decode: Vec<(usize, usize)> = pos.iter().map(|&p| (p, 1)).collect();
    let mut mixed = decode.clone();
    mixed.push((900, 4));
    for dt in [DType::BF16, DType::F16] {
        let mut rng = Rng(81);
        let w: Vec<u8> = rng.normals(1024 * QW, 0.05).iter().flat_map(|&v| if dt == DType::BF16 { f32_to_bf16(v) } else { f32_to_f16(v) }.to_le_bytes()).collect();
        let wo = Q3Mat::Half(nv.q3_load_half(dt, &[&w], QW, false).unwrap());
        for (seqs, nd) in [(&decode, pos.len()), (&mixed, pos.len())] {
            let h = Host::new(seqs, 16, QW, 82);
            let res = rng.normals(h.n_rows * 1024, 1.0);
            let mut run = |nv: &mut NvBackend, carry: bool| {
                let d = upload(nv, &h);
                let out = nv.alloc_f32(&vec![f32::NAN; h.n_rows * QW]).unwrap();
                let y = nv.alloc_f32(&res).unwrap();
                let tmp = nv.alloc(wo.tmp_floats(h.n_rows, false, true).max(4) * 4).unwrap();
                let a = Q3Attn { rows: &d.rows, q: d.x, kv: d.kv, out: out.into(), n_head: NH, n_head_kv: NKV, hd: HD, scale: 1.0 / (HD as f32).sqrt(), shared_keys: 0, decode_rows: nd, carry: carry.then_some(dt) };
                nv.q3_attention(&a).unwrap();
                let l = Q3Linear { w: &wo, x: out.into(), n_rows: h.n_rows, norm: None, eps: 1e-6, add: true, y: y.into(), tmp: tmp.into(), y_carried: false, x_carried: carry };
                nv.q3_linear(&l).unwrap();
                let v = nv.download_f32(y.into(), h.n_rows * 1024).unwrap();
                for b in [out, y, tmp] {
                    nv.free(b).unwrap();
                }
                release(nv, d);
                v
            };
            for chunk in [DmChunk::K512, DmChunk::K256] {
                // (a CTA per chunk; the few-row variant; CTAs of 512 keys, which merge two-chunk rows themselves)
                for (few, span1) in [(false, usize::MAX), (true, usize::MAX), (false, 0)] {
                    nv.set_q3_dm_chunk(Some(chunk));
                    nv.set_q3_attn_few(Some(few));
                    nv.set_q3_dm_span1(Some(span1));
                    let plain = run(&mut nv, false);
                    assert!(plain.iter().all(|v| v.is_finite()), "{dt:?} {chunk:?}: non-finite output");
                    assert!(run(&mut nv, true) == plain, "{dt:?} {chunk:?} few {few} span1 {span1}, {} rows of which {nd} decode: the carried pair differs", h.n_rows);
                }
            }
        }
    }
}

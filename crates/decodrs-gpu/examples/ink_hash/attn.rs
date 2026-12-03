//! `ink_attn_prep` then `ink_attention` for `ink_hash`: sliding slots
//! (ring), full slots (dynamic taps, tau past the 8,192 floor) and full
//! slots with `shared_keys` > 0; hashes q, r, the K/V rows written, the conv
//! histories and the attention output.
use super::glue::spans;
use super::ink_attn_common::{attention, prep, upload, Cfg, Host, HD, NH, NKV, NREL};
use super::{Out, ROWS};
use decodrs_gpu::nv::NvBackend;
use decodrs_gpu::{Backend, View};

/// The K and V rows at the call's positions, in row order.
fn written_rows(nv: &mut NvBackend, h: &Host, pool: View) -> Vec<u8> {
    let (row, pr) = (NKV * HD * 2, h.cfg.page_rows);
    let mut all = Vec::new();
    for (s, &(p0, n)) in h.seqs.iter().enumerate() {
        for p in p0..p0 + n {
            let e = if h.wrap > 0 { (p / pr) % h.wrap } else { p / pr };
            let base = h.table[s * h.stride + e] as usize * h.block_bytes + (p % pr) * row;
            for off in [h.k_off, h.v_off] {
                let mut b = vec![0u8; row];
                nv.download(View { buf: pool.buf, off: pool.off + base + off }, &mut b).unwrap();
                all.extend(b);
            }
        }
    }
    all
}

pub fn run(nv: &mut NvBackend, out: &Out) {
    for r in ROWS {
        for kind in ["slide", "full", "full_shared"] {
            let name = format!("attn/{kind}/r{r}");
            if !out.wanted(&name) {
                continue;
            }
            let mut seqs = spans(r);
            let cfg = match kind {
                "slide" => Cfg { prefill_rows: false, page_rows: 64, ..Cfg::sliding() },
                _ => {
                    // full slots: positions past the tau floor (8,192)
                    for s in seqs.iter_mut() {
                        s.0 += 8200;
                    }
                    Cfg { prefill_rows: false, shared: if kind == "full_shared" { 4096 } else { 0 }, ..Cfg::full() }
                }
            };
            let h = Host::new(Cfg { seed: super::fnv(name.as_bytes()), ..cfg }, &seqs);
            let d = upload(nv, &h);
            prep(nv, &h, &d).unwrap();
            out.put(nv, &format!("{name}/q"), d.q, h.n_rows * NH * HD * 4);
            out.put(nv, &format!("{name}/r"), d.r, h.n_rows * NH * NREL * 4);
            let kv = written_rows(nv, &h, d.pool);
            out.put_host(&format!("{name}/kv_rows"), &kv);
            out.put(nv, &format!("{name}/conv"), d.conv, h.conv.len() * 4);
            attention(nv, &h, &d).unwrap();
            out.put(nv, &format!("{name}/out"), d.out, h.n_rows * NH * HD * 4);
            for b in [d.q, d.r, d.k, d.v, d.kdyn, d.vdyn, d.qs, d.rs, d.ktaps, d.vtaps, d.sink, d.relb, d.gate, d.out, d.pool, d.table, d.conv, d.kblk, d.vblk, d.rows.pos, d.rows.seq, d.rows.span] {
                nv.free(b.buf).unwrap();
            }
        }
    }
}

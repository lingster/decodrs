//! `q4_attention`'s launch choices change no bits: the heads per CTA (12 or 6
//! of a KV head's 12, `DECODRS_Q4_HEADS`) and the records per CTA
//! (`DECODRS_Q4_SPAN`) give the same output, bit for bit, as the default.
//! A test binary of its own: it sets process environment variables.

#[path = "q4_attn_common/mod.rs"]
mod q4;

use decodrs_gpu::nv::NvBackend;
use q4::ops::{attention, get, select, upload};
use q4::{Cfg, Host, HD, NH};

fn set(k: &str, v: Option<&str>) {
    // single-threaded: the only test of this binary
    unsafe {
        match v {
            Some(v) => std::env::set_var(k, v),
            None => std::env::remove_var(k),
        }
    }
}

#[test]
fn heads_and_span_change_no_bits() {
    let Some(mut nv) = NvBackend::try_new() else { return };
    for (cfg, seqs) in [(Cfg { page_rows: 16, ..Cfg::new(8) }, vec![(60, 6), (40, 1), (700, 2)]), (Cfg::new(512), vec![(2100, 3), (900, 1)])] {
        let h = Host::new(cfg, &seqs);
        let d = upload(&mut nv, &h);
        select(&mut nv, &h, &d, None).unwrap();
        let n = h.n_rows * NH * HD;
        let mut base: Option<Vec<f32>> = None;
        for heads in [None, Some("12"), Some("6")] {
            for span in [None, Some("2"), Some("3")] {
                set("DECODRS_Q4_HEADS", heads);
                set("DECODRS_Q4_SPAN", span);
                attention(&mut nv, &h, &d, None, true).unwrap();
                let out = get(&mut nv, d.out, n);
                match &base {
                    None => base = Some(out),
                    Some(b) => assert!(b.iter().zip(&out).all(|(x, y)| x.to_bits() == y.to_bits()), "{seqs:?}: heads {heads:?} span {span:?} differ"),
                }
            }
        }
    }
    set("DECODRS_Q4_HEADS", None);
    set("DECODRS_Q4_SPAN", None);
}

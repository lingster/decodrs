//! Draft-head acceptance of the CPU reference on a recorded generation.
//!
//! ```text
//! cargo run --release -p decodrs-model --example mtp_accept -- MODEL.gguf RUN.json
//! ```
//!
//! `RUN.json` is `{"prompt": [ids], "gen": [ids]}` (e.g. recorded from the
//! original server with `tools/record_run.py`). The trunk is teacher-forced
//! over `prompt ++ gen`; the draft head then replays the draft/verify cycle
//! of `--spec-draft-n-max 1`: draft one token after each sampled token, skip
//! the position an accepted draft covered. Prints drafts made / accepted in
//! the format of the original's log line, the acceptance over *all*
//! positions, and the drafts themselves (`"drafts": [[position, id]]`) for
//! comparing another implementation.

use decodrs_model::{mtp::argmax, CpuModel, CpuMtp, MtpState};

fn ids(v: &str, key: &str) -> Vec<u32> {
    let at = v.find(&format!("\"{key}\"")).unwrap_or_else(|| panic!("no key {key}"));
    let open = v[at..].find('[').unwrap() + at;
    let close = v[open..].find(']').unwrap() + open;
    v[open + 1..close].split(',').filter(|s| !s.trim().is_empty()).map(|s| s.trim().parse().expect("token id")).collect()
}

fn main() {
    let mut args = std::env::args().skip(1);
    let (Some(path), Some(run)) = (args.next(), args.next()) else {
        eprintln!("usage: mtp_accept MODEL.gguf RUN.json");
        std::process::exit(2);
    };
    let text = std::fs::read_to_string(&run).expect("read run file");
    let (prompt, gen) = (ids(&text, "prompt"), ids(&text, "gen"));
    let model = CpuModel::load(&path).expect("load model");
    let mtp = CpuMtp::load(&model).expect("load mtp").expect("model has no MTP block");
    let hp = model.hparams().clone();
    let e = hp.n_embd;
    let all: Vec<u32> = prompt.iter().chain(&gen).copied().collect();

    // trunk hidden states of every position (teacher forced)
    let mut state = model.new_state();
    let mut h = Vec::with_capacity(all.len() * e);
    for chunk in all.chunks(64) {
        h.extend(model.eval_hidden(&mut state, chunk));
        eprint!("\rtrunk {}/{}", h.len() / e, all.len());
    }
    eprintln!();
    // h_prev row for MTP position p
    let h_prev = |p: usize| -> Vec<f32> {
        if p == 0 {
            vec![0.0; e]
        } else {
            h[(p - 1) * e..p * e].to_vec()
        }
    };

    // the head over the prompt (KV rows only)
    let mut st = MtpState::default();
    let np = prompt.len();
    let hp_rows: Vec<f32> = (0..np).flat_map(h_prev).collect();
    mtp.eval(&model, &mut st, &prompt, &hp_rows, false);

    // draft for every generated position i (token gen[i] at position np + i
    // is "just sampled"; the draft guesses gen[i + 1])
    let mut draft = Vec::with_capacity(gen.len());
    for (i, &tok) in gen.iter().enumerate() {
        let p = np + i;
        let logits = mtp.eval(&model, &mut st, &[tok], &h_prev(p), true).unwrap();
        draft.push(argmax(&logits));
    }
    let hits_all = (0..gen.len() - 1).filter(|&i| draft[i] == gen[i + 1]).count();

    // the n_max = 1 cycle
    let (mut i, mut made, mut accepted) = (0usize, 0usize, 0usize);
    let mut used = Vec::new();
    while i + 1 < gen.len() {
        made += 1;
        used.push((np + i, draft[i]));
        if draft[i] == gen[i + 1] {
            accepted += 1;
            i += 2;
        } else {
            i += 1;
        }
    }
    println!(
        "draft acceptance = {:.5} ({:5} accepted / {:5} generated), mean len = {:5.2}",
        accepted as f64 / made.max(1) as f64,
        accepted,
        made,
        1.0 + accepted as f64 / made.max(1) as f64
    );
    println!("all positions: {hits_all} of {} drafts equal the next token ({:.4})", gen.len() - 1, hits_all as f64 / (gen.len() - 1) as f64);
    let d: Vec<String> = draft.iter().enumerate().map(|(i, d)| format!("[{}, {d}]", np + i)).collect();
    println!("{{\"n_prompt\": {np}, \"made\": {made}, \"accepted\": {accepted}, \"drafts\": [{}]}}", d.join(", "));
    let _ = used;
}

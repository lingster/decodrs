//! Exact CPU reference forward pass for `nemochonk`, mirroring `nemochonk.cpp`.

use std::collections::BTreeMap;

use super::hparams::{NemoChonkHparams, GDN_L2_EPS};
use super::weights::{FfnWeights, GdpWeights, MixerWeights, MoeWeights, MqaWeights, NemoChonkWeights};
use crate::ops::{dot, rms_norm, sigmoid, silu};

#[derive(Clone)]
pub struct GdpState {
    /// Conv1d carry `[channels][d_conv - 1]` (last 3 inputs per channel).
    pub conv: Vec<f32>,
    /// Transposed DeltaNet state `[n_group][v_head][d_state]` (`M[h, j, i] = S[h, i, j]`).
    pub ssm: Vec<f32>,
}

#[derive(Clone)]
pub struct MqaState {
    /// Cached K `[n_past][head_dim]` (n_head_kv == 1).
    pub k: Vec<f32>,
    /// Cached V `[n_past][head_dim]`.
    pub v: Vec<f32>,
    /// Cached indexer K `[n_past][indexer_head_size]`.
    pub idx_k: Vec<f32>,
}

#[derive(Clone)]
pub enum LayerState {
    Gdp(GdpState),
    Mqa(MqaState),
}

#[derive(Clone)]
pub struct NemoChonkState {
    pub layers: Vec<LayerState>,
    pub n_past: usize,
}

impl NemoChonkState {
    pub fn new(hp: &NemoChonkHparams) -> Self {
        let mut layers = Vec::with_capacity(hp.n_layer);
        let ch = hp.ssm_conv_channels();
        let d_carry = hp.ssm_d_conv - 1;
        let ssm_elems = hp.ssm_n_group * hp.ssm_v_head() * hp.ssm_d_state;
        for il in 0..hp.n_layer {
            if hp.is_recr(il) {
                layers.push(LayerState::Gdp(GdpState {
                    conv: vec![0.0; ch * d_carry],
                    ssm: vec![0.0; ssm_elems],
                }));
            } else {
                layers.push(LayerState::Mqa(MqaState {
                    k: Vec::new(),
                    v: Vec::new(),
                    idx_k: Vec::new(),
                }));
            }
        }
        NemoChonkState { layers, n_past: 0 }
    }

    pub fn reset(&mut self) {
        for l in &mut self.layers {
            match l {
                LayerState::Gdp(g) => {
                    g.conv.fill(0.0);
                    g.ssm.fill(0.0);
                }
                LayerState::Mqa(m) => {
                    m.k.clear();
                    m.v.clear();
                    m.idx_k.clear();
                }
            }
        }
        self.n_past = 0;
    }
}

/// `relu(limit * tanh(x / limit))^2` when `limit > 0`, else `relu(x)^2`.
#[inline]
fn relu_clamp_sqr(x: f32, limit: f32) -> f32 {
    let v = if limit > 0.0 { limit * (x / limit).tanh() } else { x };
    let r = v.max(0.0);
    r * r
}

#[inline]
fn softplus(x: f32) -> f32 {
    if x > 20.0 {
        x
    } else {
        (1.0 + x.exp()).ln()
    }
}

/// LayerNorm (mean-subtracted) with weight and bias (`LLM_NORM`).
fn layer_norm(x: &[f32], w: &[f32], b: &[f32], eps: f32) -> Vec<f32> {
    let d = w.len();
    let mut out = vec![0.0f32; x.len()];
    for (xi, oi) in x.chunks_exact(d).zip(out.chunks_exact_mut(d)) {
        let mean = xi.iter().copied().sum::<f32>() / d as f32;
        let var = xi.iter().map(|&v| (v - mean) * (v - mean)).sum::<f32>() / d as f32;
        let inv = 1.0 / (var + eps).sqrt();
        for i in 0..d {
            oi[i] = (xi[i] - mean) * inv * w[i] + b[i];
        }
    }
    out
}

/// `build_gdn_l2_norm`: `x / sqrt(sum(x^2) + eps)`.
fn l2_norm_inplace(x: &mut [f32], eps: f32) {
    let ss: f32 = x.iter().map(|&v| v * v).sum();
    let inv = 1.0 / (ss + eps).sqrt();
    for v in x.iter_mut() {
        *v *= inv;
    }
}

/// Read `streams` (`[n_tok][n_embd][n_stream]`) with `hc_read` (`[n_stream]`),
/// then apply RMSNorm(`norm`, `eps`).
fn hc_read_norm(streams: &[f32], hc_read: &[f32], norm: &[f32], ne: usize, ns: usize, eps: f32) -> Vec<f32> {
    let nt = streams.len() / (ne * ns);
    let mut sum = vec![0.0f32; nt * ne];
    for (idx, dst) in sum.iter_mut().enumerate() {
        let base = idx * ns;
        let mut s = 0.0f32;
        for k in 0..ns {
            s += hc_read[k] * streams[base + k];
        }
        *dst = s;
    }
    rms_norm(&sum, norm, eps)
}

/// Update `streams` in place: `s_new[j] = sum_i mix[j * ns + i] * s[i] + write[j] * u`.
fn hc_write(streams: &mut [f32], mix: &[f32], write: &[f32], update: &[f32], ns: usize) {
    let mut tmp = [0.0f32; 4];
    for (s, &u) in streams.chunks_exact_mut(ns).zip(update.iter()) {
        for j in 0..ns {
            let mut v = write[j] * u;
            for i in 0..ns {
                v += mix[j * ns + i] * s[i];
            }
            tmp[j] = v;
        }
        s.copy_from_slice(&tmp[..ns]);
    }
}

fn forward_gdp(
    hp: &NemoChonkHparams,
    w: &GdpWeights,
    st: &mut GdpState,
    x: &[f32],
    nt: usize,
) -> Vec<f32> {
    let h = hp.ssm_n_group;
    let d = hp.ssm_d_state;
    let v = hp.ssm_v_head();
    let r = hp.ssm_householder_count;
    let k_sz = hp.ssm_d_conv;
    let d_carry = k_sz - 1;
    let ch = hp.ssm_conv_channels();
    let hd_tot = h * d;
    let hv_tot = h * v;

    let q_raw = w.wq.matmul(x, nt);
    let k_raw = w.wk.matmul(x, nt);
    let v_raw = w.wv.matmul(x, nt);
    let alpha_raw = w.ssm_alpha.matmul(x, nt);
    let beta_raw = w.ssm_beta.matmul(x, nt);
    let gate_raw = w.wg.matmul(x, nt);

    // Causal depthwise conv1d + SiLU per token, updating st.conv
    let mut mixed = vec![0.0f32; nt * ch];
    for t in 0..nt {
        let mut cur = vec![0.0f32; ch];
        cur[..hd_tot].copy_from_slice(&q_raw[t * hd_tot..(t + 1) * hd_tot]);
        cur[hd_tot..hd_tot * (1 + r)].copy_from_slice(&k_raw[t * hd_tot * r..(t + 1) * hd_tot * r]);
        cur[hd_tot * (1 + r)..].copy_from_slice(&v_raw[t * hv_tot * r..(t + 1) * hv_tot * r]);
        let dst = &mut mixed[t * ch..(t + 1) * ch];
        for c in 0..ch {
            let cw = &w.ssm_conv1d[c * k_sz..(c + 1) * k_sz];
            let cs = &mut st.conv[c * d_carry..(c + 1) * d_carry];
            let mut acc = 0.0f32;
            for j in 0..d_carry {
                acc += cs[j] * cw[j];
            }
            acc += cur[c] * cw[d_carry];
            dst[c] = silu(acc);
            // shift conv carry left
            for j in 0..d_carry - 1 {
                cs[j] = cs[j + 1];
            }
            cs[d_carry - 1] = cur[c];
        }
    }

    let q_scale = 1.0 / (d as f32).sqrt();
    let mut out = vec![0.0f32; nt * hv_tot];
    let mut q_buf = vec![0.0f32; d];
    let mut k_buf = vec![0.0f32; d];
    let mut delta = vec![0.0f32; v];

    for t in 0..nt {
        let mt = &mixed[t * ch..(t + 1) * ch];
        let at = &alpha_raw[t * h..(t + 1) * h];
        let bt = &beta_raw[t * h * r..(t + 1) * h * r];
        let gt = &gate_raw[t * hv_tot..(t + 1) * hv_tot];
        let ot = &mut out[t * hv_tot..(t + 1) * hv_tot];

        for head in 0..h {
            let mut g = softplus(at[head] + w.ssm_dt_b[head]) * w.ssm_a[head];
            if hp.ssm_decay_min < 0.0 {
                g = g.clamp(hp.ssm_decay_min, 0.0);
            }
            let decay = g.exp();
            let s_head = &mut st.ssm[head * v * d..(head + 1) * v * d];
            // Step 0 decay (steps 1..r-1 have g == 0 -> exp(0) == 1)
            for s in s_head.iter_mut() {
                *s *= decay;
            }
            // Householder-r sequential rank-1 Delta updates
            for step in 0..r {
                let k_off = hd_tot + (step * h + head) * d;
                k_buf.copy_from_slice(&mt[k_off..k_off + d]);
                l2_norm_inplace(&mut k_buf, GDN_L2_EPS);
                let v_off = hd_tot * (1 + r) + (step * h + head) * v;
                let v_sl = &mt[v_off..v_off + v];
                let beta = sigmoid(bt[step * h + head]);
                for j in 0..v {
                    let row = &s_head[j * d..(j + 1) * d];
                    let pred = dot(row, &k_buf);
                    delta[j] = (v_sl[j] - pred) * beta;
                }
                for j in 0..v {
                    let row = &mut s_head[j * d..(j + 1) * d];
                    let dj = delta[j];
                    for i in 0..d {
                        row[i] += dj * k_buf[i];
                    }
                }
            }
            // Read once at the end of the r steps
            let q_off = head * d;
            q_buf.copy_from_slice(&mt[q_off..q_off + d]);
            l2_norm_inplace(&mut q_buf, GDN_L2_EPS);
            let out_h = &mut ot[head * v..(head + 1) * v];
            let g_h = &gt[head * v..(head + 1) * v];
            for j in 0..v {
                let row = &s_head[j * d..(j + 1) * d];
                out_h[j] = dot(row, &q_buf) * q_scale * silu(g_h[j]);
            }
            // Per-head RMSNorm + ssm_norm weight
            let ss: f32 = out_h.iter().map(|&val| val * val).sum();
            let inv = 1.0 / (ss / v as f32 + hp.f_norm_rms_eps).sqrt();
            let nw = &w.ssm_norm[head * v..(head + 1) * v];
            for j in 0..v {
                out_h[j] = out_h[j] * inv * nw[j];
            }
        }
    }

    w.wo.matmul(&out, nt)
}

fn forward_mqa(
    hp: &NemoChonkHparams,
    w: &MqaWeights,
    st: &mut MqaState,
    x: &[f32],
    nt: usize,
) -> Vec<f32> {
    let nh = hp.n_head;
    let hd = hp.head_dim;
    let id = hp.indexer_head_size;
    let ih = hp.indexer_n_head;
    let top_k = hp.indexer_top_k;
    let n_past = st.k.len() / hd;

    let q = w.wq.matmul(x, nt);
    let k = w.wk.matmul(x, nt);
    let v = w.wv.matmul(x, nt);
    st.k.extend_from_slice(&k);
    st.v.extend_from_slice(&v);

    // Always append indexer keys to cache
    let k_idx_raw = w.indexer_attn_k.matmul(x, nt);
    let k_idx = layer_norm(&k_idx_raw, &w.indexer_k_norm, &w.indexer_k_norm_b, hp.f_norm_eps);
    st.idx_k.extend_from_slice(&k_idx);

    let new_n_kv = n_past + nt;
    let use_indexer = new_n_kv > top_k;
    let (idx_q, idx_w) = if use_indexer {
        let qn = layer_norm(x, &w.indexer_q_norm, &w.indexer_q_norm_b, hp.f_norm_eps);
        let iq = w.indexer_attn_q_b.matmul(&qn, nt);
        let mut iw = w.indexer_proj.matmul(x, nt);
        let wscale = 1.0 / ((id * ih) as f32).sqrt();
        for val in &mut iw {
            *val *= wscale;
        }
        (iq, iw)
    } else {
        (Vec::new(), Vec::new())
    };

    let scale = 1.0 / (hd as f32).sqrt();
    let mut attn_out = vec![0.0f32; nt * nh * hd];
    let mut sel_pos = Vec::new();
    let mut scores = Vec::new();

    for t in 0..nt {
        let pos = n_past + t;
        let vis = pos + 1;
        sel_pos.clear();
        if !use_indexer || vis <= top_k {
            sel_pos.extend(0..vis);
        } else {
            let iq_t = &idx_q[t * ih * id..(t + 1) * ih * id];
            let iw_t = &idx_w[t * ih..(t + 1) * ih];
            let mut idx_scores: Vec<(usize, f32)> = (0..vis)
                .map(|ik| {
                    let ki = &st.idx_k[ik * id..(ik + 1) * id];
                    let mut sc = 0.0f32;
                    for h in 0..ih {
                        let qh = &iq_t[h * id..(h + 1) * id];
                        sc += dot(qh, ki).max(0.0) * iw_t[h];
                    }
                    (ik, sc)
                })
                .collect();
            idx_scores.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
            idx_scores.truncate(top_k);
            idx_scores.sort_unstable_by_key(|&(ik, _)| ik);
            sel_pos.extend(idx_scores.into_iter().map(|(ik, _)| ik));
        }

        scores.resize(sel_pos.len(), 0.0);
        for h in 0..nh {
            let qh = &q[(t * nh + h) * hd..(t * nh + h + 1) * hd];
            let mut mx = f32::NEG_INFINITY;
            for (j, &ik) in sel_pos.iter().enumerate() {
                let sc = dot(qh, &st.k[ik * hd..(ik + 1) * hd]) * scale;
                scores[j] = sc;
                if sc > mx {
                    mx = sc;
                }
            }
            let mut den = 0.0f32;
            for s in &mut scores {
                *s = (*s - mx).exp();
                den += *s;
            }
            let inv = 1.0 / den;
            let dst = &mut attn_out[(t * nh + h) * hd..(t * nh + h + 1) * hd];
            dst.fill(0.0);
            for (&w_s, &ik) in scores.iter().zip(&sel_pos) {
                let p = w_s * inv;
                let vk = &st.v[ik * hd..(ik + 1) * hd];
                for i in 0..hd {
                    dst[i] += p * vk[i];
                }
            }
        }
    }

    w.wo.matmul(&attn_out, nt)
}

fn forward_moe(
    hp: &NemoChonkHparams,
    w: &MoeWeights,
    x: &[f32],
    routed: &[f32],
    nt: usize,
    il: usize,
) -> Vec<f32> {
    let d = hp.moe_latent_size;
    let nexp = hp.n_expert;
    let k = hp.n_expert_used[il];
    let clamp = hp.relu_clamp;

    let logits = w.ffn_gate_inp.matmul(routed, nt);
    let latent_in = w.ffn_latent_down.matmul(routed, nt);

    // Route per token: sigmoid probs, optional bias on score/logit, top-k, optional norm * scale
    let mut routes: Vec<Vec<(usize, f32)>> = Vec::with_capacity(nt);
    for t in 0..nt {
        let lt = &logits[t * nexp..(t + 1) * nexp];
        let probs: Vec<f32> = lt.iter().map(|&z| sigmoid(z)).collect();
        let mut sel: Vec<(usize, f32)> = (0..nexp)
            .map(|e| {
                let base = if hp.router_bias_on_logits { lt[e] } else { probs[e] };
                (e, base + w.ffn_exp_probs_b[e])
            })
            .collect();
        sel.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        sel.truncate(k);
        let mut wsum = 0.0f32;
        if hp.expert_weights_norm {
            for &(e, _) in &sel {
                wsum += probs[e];
            }
            wsum = wsum.max(6.103_515_6e-5);
        } else {
            wsum = 1.0;
        }
        let sc = hp.expert_weights_scale;
        routes.push(sel.into_iter().map(|(e, _)| (e, probs[e] / wsum * sc)).collect());
    }

    // Group tokens by expert
    let mut by_expert: BTreeMap<usize, Vec<(usize, f32)>> = BTreeMap::new();
    for (t, rt) in routes.iter().enumerate() {
        for &(e, wt) in rt {
            by_expert.entry(e).or_default().push((t, wt));
        }
    }

    let mut latent_out = vec![0.0f32; nt * d];
    for (&e, users) in &by_expert {
        let mut xs = Vec::with_capacity(users.len() * d);
        for &(t, _) in users {
            xs.extend_from_slice(&latent_in[t * d..(t + 1) * d]);
        }
        let mut h = w.ffn_up_exps.expert(e, 1.0).matmul(&xs, users.len());
        for val in &mut h {
            *val = relu_clamp_sqr(*val, clamp);
        }
        let y = w.ffn_down_exps.expert(e, 1.0).matmul(&h, users.len());
        for (idx, &(t, wt)) in users.iter().enumerate() {
            let dst = &mut latent_out[t * d..(t + 1) * d];
            let src = &y[idx * d..(idx + 1) * d];
            for i in 0..d {
                dst[i] += wt * src[i];
            }
        }
    }

    let latent_normed = rms_norm(&latent_out, &w.ffn_routed_norm, hp.f_norm_rms_eps);
    let routed_up = w.ffn_latent_up.matmul(&latent_normed, nt);

    // Shared expert on post-attention x
    let mut sh_h = w.ffn_up_shexp.matmul(x, nt);
    for val in &mut sh_h {
        *val = relu_clamp_sqr(*val, clamp);
    }
    let mut out = w.ffn_down_shexp.matmul(&sh_h, nt);
    for (o, &r_u) in out.iter_mut().zip(&routed_up) {
        *o += r_u;
    }
    out
}

/// Evaluate `tokens` on the CPU reference model, updating `st` and returning
/// logits `[n_vocab]` for the last token.
pub fn forward_cpu(
    hp: &NemoChonkHparams,
    w: &NemoChonkWeights,
    st: &mut NemoChonkState,
    tokens: &[u32],
) -> Vec<f32> {
    let nt = tokens.len();
    let ne = hp.n_embd;
    let ns = hp.hc_mult;

    // Decode token embeddings and broadcast to n_stream streams: [nt][ne][ns]
    let mut emb = vec![0.0f32; nt * ne];
    for (row, &tok) in emb.chunks_exact_mut(ne).zip(tokens) {
        w.tok_embd.decode_row(tok as usize, row);
    }
    let mut streams = vec![0.0f32; nt * ne * ns];
    for (s, &e) in streams.chunks_exact_mut(ns).zip(&emb) {
        s.fill(e);
    }

    for il in 0..hp.n_layer {
        let lw = &w.layers[il];
        let cur = hc_read_norm(&streams, &lw.hc_attn_read, &lw.attn_norm, ne, ns, hp.f_norm_rms_eps);
        // MoE shortcut is read from PRE-attention streams!
        let shortcut = match &lw.ffn {
            FfnWeights::Moe(m) => {
                Some(hc_read_norm(&streams, &m.hc_moe_read, &m.ffn_pre_exp_norm, ne, ns, hp.f_norm_rms_eps))
            }
            _ => None,
        };
        let mixed = match (&lw.mixer, &mut st.layers[il]) {
            (MixerWeights::Gdp(gw), LayerState::Gdp(gs)) => forward_gdp(hp, gw, gs, &cur, nt),
            (MixerWeights::Mqa(mw), LayerState::Mqa(ms)) => forward_mqa(hp, mw, ms, &cur, nt),
            _ => unreachable!(),
        };
        hc_write(&mut streams, &lw.hc_attn_mix, &lw.hc_attn_write, &mixed, ns);

        if let (Some(fn_w), Some(hr), Some(hw), Some(hm)) = (
            &lw.ffn_norm,
            &lw.hc_ffn_read,
            &lw.hc_ffn_write,
            &lw.hc_ffn_mix,
        ) {
            let x_ffn = hc_read_norm(&streams, hr, fn_w, ne, ns, hp.f_norm_rms_eps);
            let ffn_out = match &lw.ffn {
                FfnWeights::Dense(df) => {
                    let mut h = df.ffn_up.matmul(&x_ffn, nt);
                    for val in &mut h {
                        *val = relu_clamp_sqr(*val, hp.relu_clamp);
                    }
                    df.ffn_down.matmul(&h, nt)
                }
                FfnWeights::Moe(mw) => {
                    forward_moe(hp, mw, &x_ffn, shortcut.as_deref().unwrap(), nt, il)
                }
                FfnWeights::None => unreachable!(),
            };
            hc_write(&mut streams, hm, hw, &ffn_out, ns);
        }
    }

    st.n_past += nt;

    // Final head read + output norm on the last token only
    let last_streams = &streams[(nt - 1) * ne * ns..];
    let last_h = hc_read_norm(last_streams, &w.hc_head_read, &w.output_norm, ne, ns, hp.f_norm_rms_eps);
    w.output.matmul(&last_h, 1)
}

#!/usr/bin/env python3
"""Convert RadixArk/Qwen4-35B-A3B-NVFP4 (HuggingFace ModelOpt safetensors) to a
2-shard qwen4exp GGUF with lossless GGML_TYPE_NVFP4 (type 40) routed experts,
per-expert f32 .scale tensors (weight_scale_2), Q8_0 dense trunk/output, and
BF16/F32 small tensors.

Shard 1 (~19.2 GiB) fits on a single 24 GiB GPU; shard 2 holds the host-resident
per_layer_token_embd.weight n-gram table (either symlinked from an existing
Qwen4-35B-A3B shard 2 or built directly as Q8_0 with --build-ple-q8).
"""

import argparse
import json
import os
import struct
import sys
import time
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open

GGML_TYPE_F32 = 0
GGML_TYPE_Q8_0 = 8
GGML_TYPE_BF16 = 30
GGML_TYPE_NVFP4 = 40

ALIGN = 32


def align_up(n: int, a: int = ALIGN) -> int:
    return ((n + a - 1) // a) * a


def repack_nvfp4_matrix(w_u8: np.ndarray, ws_u8: np.ndarray) -> np.ndarray:
    """Losslessly repack ModelOpt NVFP4 (adjacent nibbles (2j, 2j+1) +
    float8_e4m3fn scales) into ggml block_nvfp4 (64 weights = 4 ue4m3 bytes +
    32 bytes with split-half nibbles (j, j+8) per 16-weight sub-block).

    Note: ggml ue4m3_scale(x) = 0.5 * e4m3(x) and NVFP4_VALUES = 2 * E2M1, so
    the raw float8_e4m3fn scale bytes transfer bit-for-bit identically.
    """
    rows, half_cols = w_u8.shape
    cols = half_cols * 2
    assert cols % 64 == 0, f"cols {cols} not multiple of 64"
    nb = cols // 64
    assert ws_u8.shape == (rows, nb * 4), f"ws shape {ws_u8.shape}"
    w16 = w_u8.reshape(rows, nb, 4, 8)
    q = np.empty((rows, nb, 4, 16), dtype=np.uint8)
    q[..., 0::2] = w16 & 0x0F
    q[..., 1::2] = w16 >> 4
    packed = (q[..., :8] | (q[..., 8:] << 4)).reshape(rows, nb, 32)
    sc = ws_u8.reshape(rows, nb, 4)
    out = np.empty((rows, nb, 36), dtype=np.uint8)
    out[..., :4] = sc
    out[..., 4:] = packed
    return out


def quantize_q8_0(x_f32: np.ndarray) -> bytes:
    """Quantize a contiguous f32 array (last dim multiple of 32) to GGML Q8_0."""
    flat = np.ascontiguousarray(x_f32, dtype=np.float32).reshape(-1, 32)
    amax = np.max(np.abs(flat), axis=1)
    d = (amax / 127.0).astype(np.float16)
    d_f32 = d.astype(np.float32)
    inv_d = np.where(d_f32 != 0.0, 1.0 / d_f32, 0.0)
    q = np.clip(np.rint(flat * inv_d[:, None]), -127, 127).astype(np.int8)
    out = np.empty((flat.shape[0], 34), dtype=np.uint8)
    out[:, :2] = d.view(np.uint8).reshape(-1, 2)
    out[:, 2:] = q.view(np.uint8)
    return out.tobytes()


def to_bf16_bytes(t: torch.Tensor) -> bytes:
    return t.to(torch.bfloat16).contiguous().view(torch.uint16).numpy().tobytes()


def to_f32_bytes(arr: np.ndarray) -> bytes:
    return np.ascontiguousarray(arr, dtype=np.float32).tobytes()


# --- GGUF KV reader/writer (copies exact metadata from reference shard 1) ---

def _rd_str(f) -> str:
    n = struct.unpack("<Q", f.read(8))[0]
    return f.read(n).decode("utf-8")


def _wr_str(buf: bytearray, s: str):
    b = s.encode("utf-8")
    buf += struct.pack("<Q", len(b))
    buf += b


def _rd_val(f, ty: int):
    if ty == 0: return struct.unpack("<B", f.read(1))[0]
    if ty == 1: return struct.unpack("<b", f.read(1))[0]
    if ty == 2: return struct.unpack("<H", f.read(2))[0]
    if ty == 3: return struct.unpack("<h", f.read(2))[0]
    if ty == 4: return struct.unpack("<I", f.read(4))[0]
    if ty == 5: return struct.unpack("<i", f.read(4))[0]
    if ty == 6: return struct.unpack("<f", f.read(4))[0]
    if ty == 7: return struct.unpack("<B", f.read(1))[0] != 0
    if ty == 8: return _rd_str(f)
    if ty == 9:
        et, cnt = struct.unpack("<IQ", f.read(12))
        return (et, [_rd_val(f, et) for _ in range(cnt)])
    if ty == 10: return struct.unpack("<Q", f.read(8))[0]
    if ty == 11: return struct.unpack("<q", f.read(8))[0]
    if ty == 12: return struct.unpack("<d", f.read(8))[0]
    raise ValueError(f"unknown gguf kv type {ty}")


def _wr_val(buf: bytearray, ty: int, val):
    if ty == 0: buf += struct.pack("<B", val)
    elif ty == 1: buf += struct.pack("<b", val)
    elif ty == 2: buf += struct.pack("<H", val)
    elif ty == 3: buf += struct.pack("<h", val)
    elif ty == 4: buf += struct.pack("<I", val)
    elif ty == 5: buf += struct.pack("<i", val)
    elif ty == 6: buf += struct.pack("<f", val)
    elif ty == 7: buf += struct.pack("<B", 1 if val else 0)
    elif ty == 8: _wr_str(buf, val)
    elif ty == 9:
        et, items = val
        buf += struct.pack("<IQ", et, len(items))
        for it in items:
            _wr_val(buf, et, it)
    elif ty == 10: buf += struct.pack("<Q", val)
    elif ty == 11: buf += struct.pack("<q", val)
    elif ty == 12: buf += struct.pack("<d", val)
    else: raise ValueError(f"unknown gguf kv type {ty}")


def read_gguf_kv(path: str):
    with open(path, "rb") as f:
        assert f.read(4) == b"GGUF"
        ver, _nt, n_kv = struct.unpack("<IQQ", f.read(20))
        kvs = []
        for _ in range(n_kv):
            k = _rd_str(f)
            ty = struct.unpack("<I", f.read(4))[0]
            v = _rd_val(f, ty)
            kvs.append((k, ty, v))
        return ver, kvs


class SafetensorsPool:
    def __init__(self, hf_dir: Path):
        self.hf_dir = hf_dir
        idx = json.loads((hf_dir / "model.safetensors.index.json").read_text())
        self.wmap = idx["weight_map"]
        self._open = {}

    def get(self, name: str) -> torch.Tensor:
        shard = self.wmap[name]
        f = self._open.get(shard)
        if f is None:
            f = safe_open(self.hf_dir / shard, framework="pt")
            self._open[shard] = f
        return f.get_tensor(name)

    def has(self, name: str) -> bool:
        return name in self.wmap


def perm_v_heads(arr: np.ndarray, nk: int = 16, r: int = 2, axis: int = 0) -> np.ndarray:
    """Convert HF repeat_interleave (nk, r) value-head order to GGUF tiled (r, nk) order."""
    shape = list(arr.shape)
    assert shape[axis] % (nk * r) == 0
    hd = shape[axis] // (nk * r)
    new_shape = shape[:axis] + [nk, r, hd] + shape[axis + 1:]
    perm = list(range(len(new_shape)))
    perm[axis], perm[axis + 1] = perm[axis + 1], perm[axis]
    return np.ascontiguousarray(arr.reshape(new_shape).transpose(perm).reshape(shape))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hf-dir", required=True, help="RadixArk/Qwen4-35B-A3B-NVFP4 snapshot directory")
    ap.add_argument("--meta-gguf", required=True, help="Reference Qwen4-35B-A3B shard-1 GGUF to copy KV/tokenizer metadata from")
    ap.add_argument("--out-dir", required=True, help="Output directory")
    ap.add_argument("--prefix", default="Qwen4-35B-A3B-NVFP4", help="Output filename prefix")
    ap.add_argument("--ple-shard2", default=None, help="Existing shard-2 GGUF to symlink as -00002-of-00002.gguf")
    args = ap.parse_args()

    t0 = time.time()
    hf_dir = Path(args.hf_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pool = SafetensorsPool(hf_dir)

    cfg = json.loads((hf_dir / "config.json").read_text())
    tc = cfg.get("text_config", cfg)
    n_layer = tc["num_hidden_layers"]
    n_embd = tc["hidden_size"]
    n_vocab = tc["vocab_size"]
    n_expert = tc["num_experts"]
    n_ff_exp = tc["moe_intermediate_size"]
    n_ff_sh = tc["shared_expert_intermediate_size"]
    n_k_heads = tc["linear_num_key_heads"]
    n_v_heads = tc["linear_num_value_heads"]
    v_ratio = n_v_heads // n_k_heads
    hc_dim = n_embd * 4
    hc_rank = 256
    layer_types = tc["layer_types"]
    print(f"Model: {n_layer} layers, n_embd={n_embd}, n_expert={n_expert}, n_ff={n_ff_exp}, v_heads={n_v_heads}/{n_k_heads}")

    # Build tensor plan: list of (gguf_name, gguf_dims, ggml_type, nbytes, producer_fn)
    plan = []

    def add(name, dims, ty, nbytes, fn):
        plan.append((name, dims, ty, nbytes, fn))

    def q8_bytes(rows, cols):
        assert cols % 32 == 0
        return rows * (cols // 32) * 34

    def nvfp4_bytes(rows, cols, n_mat):
        assert cols % 64 == 0
        return n_mat * rows * (cols // 64) * 36

    # Top-level tensors
    add("token_embd.weight", (n_embd, n_vocab), GGML_TYPE_BF16, n_vocab * n_embd * 2,
        lambda: to_bf16_bytes(pool.get("model.language_model.embed_tokens.weight")))
    add("output.weight", (n_embd, n_vocab), GGML_TYPE_Q8_0, q8_bytes(n_vocab, n_embd),
        lambda: quantize_q8_0(pool.get("lm_head.weight").float().numpy()))
    add("output_hc_norm.weight", (hc_dim,), GGML_TYPE_F32, hc_dim * 4,
        lambda: to_f32_bytes(pool.get("model.language_model.hyper_connection_mixer.hc_norm.weight").float().numpy() + 1.0))
    add("output_hc_down.weight", (hc_dim, hc_rank), GGML_TYPE_Q8_0, q8_bytes(hc_rank, hc_dim),
        lambda: quantize_q8_0(pool.get("model.language_model.hyper_connection_mixer.input_mix_weight_down.weight").float().numpy()))
    add("output_hc_up.weight", (hc_rank, hc_dim), GGML_TYPE_Q8_0, q8_bytes(hc_dim, hc_rank),
        lambda: quantize_q8_0(pool.get("model.language_model.hyper_connection_mixer.input_mix_weight_up.weight").float().numpy()))

    for il in range(n_layer):
        lp = f"model.language_model.layers.{il}"
        bp = f"blk.{il}"

        # Hyper-connections (attn & ffn)
        for h_hf, h_gg in [("attn_hyper_connection", "hc_attn"), ("mlp_hyper_connection", "hc_ffn")]:
            add(f"{bp}.{h_gg}_norm.weight", (hc_dim,), GGML_TYPE_F32, hc_dim * 4,
                lambda k=f"{lp}.{h_hf}.hc_norm.weight": to_f32_bytes(pool.get(k).float().numpy() + 1.0))
            add(f"{bp}.{h_gg}_down_inject.weight", (hc_dim, hc_rank + 4), GGML_TYPE_Q8_0, q8_bytes(hc_rank + 4, hc_dim),
                lambda kd=f"{lp}.{h_hf}.input_mix_weight_down.weight", ki=f"{lp}.{h_hf}.block_inject_weight.weight":
                    quantize_q8_0(np.concatenate([pool.get(kd).float().numpy(), pool.get(ki).float().numpy()], axis=0)))
            add(f"{bp}.{h_gg}_up.weight", (hc_rank, hc_dim), GGML_TYPE_Q8_0, q8_bytes(hc_dim, hc_rank),
                lambda k=f"{lp}.{h_hf}.input_mix_weight_up.weight": quantize_q8_0(pool.get(k).float().numpy()))

        # PLE (layer 1)
        if pool.has(f"{lp}.ple.key_proj.weight"):
            add(f"{bp}.ple_key.weight", (n_embd, hc_dim), GGML_TYPE_BF16, hc_dim * n_embd * 2,
                lambda k=f"{lp}.ple.key_proj.weight": to_bf16_bytes(pool.get(k)))
            add(f"{bp}.ple_value.weight", (n_embd, n_embd), GGML_TYPE_BF16, n_embd * n_embd * 2,
                lambda k=f"{lp}.ple.value_proj.weight": to_bf16_bytes(pool.get(k)))
            for pn in ["norm_key", "norm_query", "norm_conv"]:
                add(f"{bp}.ple_{pn}.weight", (hc_dim,), GGML_TYPE_F32, hc_dim * 4,
                    lambda k=f"{lp}.ple.{pn}.weight": to_f32_bytes(pool.get(k).float().numpy() + 1.0))
            add(f"{bp}.ple_conv1d.weight", (4, hc_dim), GGML_TYPE_F32, hc_dim * 4 * 4,
                lambda k=f"{lp}.ple.conv1d.weight": to_f32_bytes(pool.get(k).float().numpy().reshape(hc_dim, 4)))

        # Mixer: GDN vs Attention
        if layer_types[il] == "linear_attention":
            def make_qkv_gate(lp=lp):
                qkv = pool.get(f"{lp}.linear_attn.in_proj_qkv.weight").float().numpy()  # [8192, 2048]
                z = pool.get(f"{lp}.linear_attn.in_proj_z.weight").float().numpy()      # [4096, 2048]
                qkv_v = perm_v_heads(qkv[4096:], n_k_heads, v_ratio, axis=0)
                z_p = perm_v_heads(z, n_k_heads, v_ratio, axis=0)
                cat = np.concatenate([qkv[:4096], qkv_v, z_p], axis=0)
                return quantize_q8_0(cat)
            add(f"{bp}.attn_qkv_gate.weight", (n_embd, 12288), GGML_TYPE_Q8_0, q8_bytes(12288, n_embd), make_qkv_gate)

            def make_beta_alpha(lp=lp):
                b = perm_v_heads(pool.get(f"{lp}.linear_attn.in_proj_b.weight").float().numpy(), n_k_heads, v_ratio, axis=0)
                a = perm_v_heads(pool.get(f"{lp}.linear_attn.in_proj_a.weight").float().numpy(), n_k_heads, v_ratio, axis=0)
                cat = np.concatenate([b, a], axis=0)
                return to_bf16_bytes(torch.from_numpy(cat))
            add(f"{bp}.ssm_beta_alpha.weight", (n_embd, 64), GGML_TYPE_BF16, 64 * n_embd * 2, make_beta_alpha)

            def make_conv1d(lp=lp):
                c = pool.get(f"{lp}.linear_attn.conv1d.weight").float().numpy().reshape(8192, 4)
                cv = perm_v_heads(c[4096:], n_k_heads, v_ratio, axis=0)
                return to_f32_bytes(np.concatenate([c[:4096], cv], axis=0))
            add(f"{bp}.ssm_conv1d.weight", (4, 8192), GGML_TYPE_F32, 8192 * 4 * 4, make_conv1d)

            add(f"{bp}.ssm_dt.bias", (32,), GGML_TYPE_F32, 32 * 4,
                lambda k=f"{lp}.linear_attn.dt_bias": to_f32_bytes(perm_v_heads(pool.get(k).float().numpy(), n_k_heads, v_ratio, axis=0)))
            add(f"{bp}.ssm_a", (32,), GGML_TYPE_F32, 32 * 4,
                lambda k=f"{lp}.linear_attn.A_log": to_f32_bytes(perm_v_heads(-np.exp(pool.get(k).float().numpy()), n_k_heads, v_ratio, axis=0)))
            # Note: ssm_norm has NO +1 offset!
            add(f"{bp}.ssm_norm.weight", (128,), GGML_TYPE_F32, 128 * 4,
                lambda k=f"{lp}.linear_attn.norm.weight": to_f32_bytes(pool.get(k).float().numpy()))
            add(f"{bp}.ssm_out.weight", (4096, n_embd), GGML_TYPE_Q8_0, q8_bytes(n_embd, 4096),
                lambda k=f"{lp}.linear_attn.out_proj.weight": quantize_q8_0(perm_v_heads(pool.get(k).float().numpy(), n_k_heads, v_ratio, axis=1)))
        else:
            add(f"{bp}.attn_q.weight", (n_embd, 8192), GGML_TYPE_Q8_0, q8_bytes(8192, n_embd),
                lambda k=f"{lp}.self_attn.q_proj.weight": quantize_q8_0(pool.get(k).float().numpy()))
            add(f"{bp}.attn_k.weight", (n_embd, 512), GGML_TYPE_Q8_0, q8_bytes(512, n_embd),
                lambda k=f"{lp}.self_attn.k_proj.weight": quantize_q8_0(pool.get(k).float().numpy()))
            add(f"{bp}.attn_v.weight", (n_embd, 512), GGML_TYPE_Q8_0, q8_bytes(512, n_embd),
                lambda k=f"{lp}.self_attn.v_proj.weight": quantize_q8_0(pool.get(k).float().numpy()))
            add(f"{bp}.attn_output.weight", (4096, n_embd), GGML_TYPE_Q8_0, q8_bytes(n_embd, 4096),
                lambda k=f"{lp}.self_attn.o_proj.weight": quantize_q8_0(pool.get(k).float().numpy()))
            add(f"{bp}.attn_q_norm.weight", (256,), GGML_TYPE_F32, 256 * 4,
                lambda k=f"{lp}.self_attn.q_norm.weight": to_f32_bytes(pool.get(k).float().numpy() + 1.0))
            add(f"{bp}.attn_k_norm.weight", (256,), GGML_TYPE_F32, 256 * 4,
                lambda k=f"{lp}.self_attn.k_norm.weight": to_f32_bytes(pool.get(k).float().numpy() + 1.0))
            if pool.has(f"{lp}.self_attn.indexer.index_qk_proj.weight"):
                add(f"{bp}.indexer.q_proj.weight", (n_embd, 512), GGML_TYPE_BF16, 512 * n_embd * 2,
                    lambda k=f"{lp}.self_attn.indexer.index_qk_proj.weight": to_bf16_bytes(pool.get(k)[:512]))
                add(f"{bp}.indexer.k_proj.weight", (n_embd, 128), GGML_TYPE_BF16, 128 * n_embd * 2,
                    lambda k=f"{lp}.self_attn.indexer.index_qk_proj.weight": to_bf16_bytes(pool.get(k)[512:640]))
                add(f"{bp}.indexer.q_norm.weight", (128,), GGML_TYPE_F32, 128 * 4,
                    lambda k=f"{lp}.self_attn.indexer.q_layernorm.weight": to_f32_bytes(pool.get(k).float().numpy() + 1.0))
                add(f"{bp}.indexer.k_norm.weight", (128,), GGML_TYPE_F32, 128 * 4,
                    lambda k=f"{lp}.self_attn.indexer.k_layernorm.weight": to_f32_bytes(pool.get(k).float().numpy() + 1.0))

        # MoE router + shared expert
        add(f"{bp}.ffn_gate_inp.weight", (n_embd, n_expert), GGML_TYPE_BF16, n_expert * n_embd * 2,
            lambda k=f"{lp}.mlp.gate.weight": to_bf16_bytes(pool.get(k)))
        add(f"{bp}.ffn_gate_inp_shexp.weight", (n_embd,), GGML_TYPE_F32, n_embd * 4,
            lambda k=f"{lp}.mlp.shared_expert_gate.weight": to_f32_bytes(pool.get(k).float().numpy().reshape(-1)))
        add(f"{bp}.ffn_gate_shexp.weight", (n_embd, n_ff_sh), GGML_TYPE_Q8_0, q8_bytes(n_ff_sh, n_embd),
            lambda k=f"{lp}.mlp.shared_expert.gate_proj.weight": quantize_q8_0(pool.get(k).float().numpy()))
        add(f"{bp}.ffn_up_shexp.weight", (n_embd, n_ff_sh), GGML_TYPE_Q8_0, q8_bytes(n_ff_sh, n_embd),
            lambda k=f"{lp}.mlp.shared_expert.up_proj.weight": quantize_q8_0(pool.get(k).float().numpy()))
        add(f"{bp}.ffn_down_shexp.weight", (n_ff_sh, n_embd), GGML_TYPE_Q8_0, q8_bytes(n_embd, n_ff_sh),
            lambda k=f"{lp}.mlp.shared_expert.down_proj.weight": quantize_q8_0(pool.get(k).float().numpy()))

        # Routed experts: NVFP4 + per-expert f32 scale
        def make_nvfp4_stack(proj: str, rows: int, cols: int, lp=lp):
            nb = cols // 64
            out = np.empty((n_expert, rows, nb, 36), dtype=np.uint8)
            for e in range(n_expert):
                ek = f"{lp}.mlp.experts.{e}.{proj}"
                w = pool.get(f"{ek}.weight").numpy()
                ws = pool.get(f"{ek}.weight_scale").view(torch.uint8).numpy()
                out[e] = repack_nvfp4_matrix(w, ws)
            return out.tobytes()

        def make_scale_vec(proj: str, lp=lp):
            sc = np.empty((n_expert,), dtype=np.float32)
            for e in range(n_expert):
                sc[e] = float(pool.get(f"{lp}.mlp.experts.{e}.{proj}.weight_scale_2").item())
            return sc.tobytes()

        add(f"{bp}.ffn_gate_exps.weight", (n_embd, n_ff_exp, n_expert), GGML_TYPE_NVFP4, nvfp4_bytes(n_ff_exp, n_embd, n_expert),
            lambda lp=lp: make_nvfp4_stack("gate_proj", n_ff_exp, n_embd, lp))
        add(f"{bp}.ffn_up_exps.weight", (n_embd, n_ff_exp, n_expert), GGML_TYPE_NVFP4, nvfp4_bytes(n_ff_exp, n_embd, n_expert),
            lambda lp=lp: make_nvfp4_stack("up_proj", n_ff_exp, n_embd, lp))
        add(f"{bp}.ffn_gate_up_exps.scale", (n_expert,), GGML_TYPE_F32, n_expert * 4,
            lambda lp=lp: make_scale_vec("gate_proj", lp))
        add(f"{bp}.ffn_down_exps.weight", (n_ff_exp, n_embd, n_expert), GGML_TYPE_NVFP4, nvfp4_bytes(n_embd, n_ff_exp, n_expert),
            lambda lp=lp: make_nvfp4_stack("down_proj", n_embd, n_ff_exp, lp))
        add(f"{bp}.ffn_down_exps.scale", (n_expert,), GGML_TYPE_F32, n_expert * 4,
            lambda lp=lp: make_scale_vec("down_proj", lp))

    # Metadata from reference shard 1
    ver, kvs = read_gguf_kv(args.meta_gguf)
    new_kvs = []
    has_split_tensors = False
    for k, ty, v in kvs:
        if k == "general.name":
            v = args.prefix
        elif k == "split.tensors.count":
            v = len(plan) + 1  # +1 for per_layer_token_embd.weight in shard 2
            has_split_tensors = True
        new_kvs.append((k, ty, v))
    if not has_split_tensors:
        new_kvs.append(("split.tensors.count", 4, len(plan) + 1))

    # Compute tensor offsets
    offsets = []
    cur = 0
    for _name, _dims, _ty, nb, _fn in plan:
        offsets.append(cur)
        cur = align_up(cur + nb)

    # Serialize header + KV + tensor directory
    hdr = bytearray()
    hdr += b"GGUF"
    hdr += struct.pack("<IQQ", ver, len(plan), len(new_kvs))
    for k, ty, v in new_kvs:
        _wr_str(hdr, k)
        hdr += struct.pack("<I", ty)
        _wr_val(hdr, ty, v)
    for (name, dims, ty, _nb, _fn), off in zip(plan, offsets):
        _wr_str(hdr, name)
        hdr += struct.pack("<I", len(dims))
        for d in dims:
            hdr += struct.pack("<Q", d)
        hdr += struct.pack("<IQ", ty, off)
    pad0 = align_up(len(hdr)) - len(hdr)
    hdr += b"\x00" * pad0

    shard1_path = out_dir / f"{args.prefix}-00001-of-00002.gguf"
    shard2_path = out_dir / f"{args.prefix}-00002-of-00002.gguf"
    total_gib = (len(hdr) + cur) / (1 << 30)
    print(f"Writing {shard1_path} ({len(plan)} tensors, {total_gib:.2f} GiB)...")

    with open(shard1_path, "wb") as f:
        f.write(hdr)
        for i, (name, dims, ty, nb, fn) in enumerate(plan):
            data = fn()
            assert len(data) == nb, f"{name}: produced {len(data)} bytes, expected {nb}"
            f.write(data)
            rem = align_up(nb) - nb
            if rem:
                f.write(b"\x00" * rem)
            if (i + 1) % 50 == 0 or i + 1 == len(plan):
                print(f"  [{i + 1}/{len(plan)}] {name} ({time.time() - t0:.1f}s)", flush=True)

    if args.ple_shard2:
        src = Path(args.ple_shard2).resolve()
        if shard2_path.exists() or shard2_path.is_symlink():
            shard2_path.unlink()
        os.symlink(src, shard2_path)
        print(f"Symlinked {shard2_path} -> {src}")

    print(f"Done in {time.time() - t0:.1f}s!")


if __name__ == "__main__":
    main()

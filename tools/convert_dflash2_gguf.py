#!/usr/bin/env python3
"""Convert RadixArk/Qwen4-35B-A3B-Dflash2 (HF safetensors + config.json) into a
compact single-file GGUF for decodrs:
  - Large 2-D projections (fc, qkv, kv, o, gate, up, down, conv kernel_projection,
    selector hidden_projection): Q8_0 (~272 MiB total on GPU)
  - Norms & conv base_kernel: F32
  - CandidateSelector predecessor/successor codebooks: BF16 (kept on host RAM)
"""

import argparse
import json
import struct
import time
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open

GGML_TYPE_F32 = 0
GGML_TYPE_Q8_0 = 8
GGML_TYPE_BF16 = 30
ALIGN = 32


def align_up(n: int, a: int = ALIGN) -> int:
    return ((n + a - 1) // a) * a


def quantize_q8_0(x_f32: np.ndarray) -> bytes:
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


def to_f32_bytes(t: torch.Tensor) -> bytes:
    return np.ascontiguousarray(t.float().numpy(), dtype=np.float32).tobytes()


def to_bf16_bytes(t: torch.Tensor) -> bytes:
    return t.to(torch.bfloat16).contiguous().view(torch.uint16).numpy().tobytes()


def wr_str(buf: bytearray, s: str):
    b = s.encode("utf-8")
    buf += struct.pack("<Q", len(b))
    buf += b


def wr_kv_str(buf: bytearray, k: str, v: str):
    wr_str(buf, k)
    buf += struct.pack("<I", 8)
    wr_str(buf, v)


def wr_kv_u32(buf: bytearray, k: str, v: int):
    wr_str(buf, k)
    buf += struct.pack("<II", 4, v)


def wr_kv_f32(buf: bytearray, k: str, v: float):
    wr_str(buf, k)
    buf += struct.pack("<If", 6, v)


def wr_kv_u32_arr(buf: bytearray, k: str, vals):
    wr_str(buf, k)
    buf += struct.pack("<IIQ", 9, 4, len(vals))
    for v in vals:
        buf += struct.pack("<I", v)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hf-dir", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    t0 = time.time()
    hf_dir = Path(args.hf_dir)
    cfg = json.loads((hf_dir / "config.json").read_text())
    dc = cfg["dflash_config"]

    n_layer = int(cfg["num_hidden_layers"])
    h = int(cfg["hidden_size"])
    inter = int(cfg["intermediate_size"])
    n_head = int(cfg["num_attention_heads"])
    n_kv = int(cfg["num_key_value_heads"])
    hd = int(cfg["head_dim"])
    vocab = int(cfg["vocab_size"])
    block_size = int(dc["block_size"])
    mask_id = int(dc["mask_token_id"])
    swa = int(cfg["sliding_window"])
    rope_theta = float(cfg["rope_theta"])
    eps = float(cfg["rms_norm_eps"])
    conv_k = int(dc["conv_kernel_size"])
    conv_g = int(dc["conv_group_size"])
    sel_rank = int(dc["selector_rank"])
    sel_topk = int(dc["selector_top_k"])
    target_layers = [int(x) for x in dc["target_layer_ids"]]
    n_ctx_feat = len(target_layers)

    sf = safe_open(hf_dir / "model.safetensors", framework="pt")
    tensors = []

    def add_q8(name, arr):
        assert arr.ndim == 2 and arr.shape[1] % 32 == 0
        rows, cols = arr.shape
        tensors.append((name, (cols, rows), GGML_TYPE_Q8_0, quantize_q8_0(arr)))

    def add_f32(name, t, dims=None):
        arr = np.ascontiguousarray(t.float().numpy(), dtype=np.float32)
        if dims is None:
            dims = tuple(reversed(arr.shape))
        tensors.append((name, dims, GGML_TYPE_F32, arr.tobytes()))

    def add_bf16(name, t):
        dims = tuple(reversed(t.shape))
        tensors.append((name, dims, GGML_TYPE_BF16, to_bf16_bytes(t)))

    add_q8("fc.weight", sf.get_tensor("fc.weight").float().numpy())
    add_f32("hidden_norm.weight", sf.get_tensor("hidden_norm.weight"))
    add_f32("norm.weight", sf.get_tensor("norm.weight"))

    for i in range(n_layer):
        p = f"layers.{i}"
        bp = f"blk.{i}"
        add_f32(f"{bp}.attn_norm.weight", sf.get_tensor(f"{p}.input_layernorm.weight"))
        add_f32(f"{bp}.ffn_norm.weight", sf.get_tensor(f"{p}.post_attention_layernorm.weight"))
        add_f32(f"{bp}.attn_q_norm.weight", sf.get_tensor(f"{p}.self_attn.q_norm.weight"))
        add_f32(f"{bp}.attn_k_norm.weight", sf.get_tensor(f"{p}.self_attn.k_norm.weight"))

        wq = sf.get_tensor(f"{p}.self_attn.q_proj.weight").float().numpy()
        wk = sf.get_tensor(f"{p}.self_attn.k_proj.weight").float().numpy()
        wv = sf.get_tensor(f"{p}.self_attn.v_proj.weight").float().numpy()
        add_q8(f"{bp}.attn_qkv.weight", np.concatenate([wq, wk, wv], axis=0))
        add_q8(f"{bp}.attn_kv.weight", np.concatenate([wk, wv], axis=0))
        add_q8(f"{bp}.attn_out.weight", sf.get_tensor(f"{p}.self_attn.o_proj.weight").float().numpy())

        add_q8(f"{bp}.ffn_gate.weight", sf.get_tensor(f"{p}.mlp.gate_proj.weight").float().numpy())
        add_q8(f"{bp}.ffn_up.weight", sf.get_tensor(f"{p}.mlp.up_proj.weight").float().numpy())
        add_q8(f"{bp}.ffn_down.weight", sf.get_tensor(f"{p}.mlp.down_proj.weight").float().numpy())

        add_f32(f"{bp}.attn_conv_base.weight", sf.get_tensor(f"{p}.attention_conv.base_kernel"))
        add_q8(f"{bp}.attn_conv_proj.weight", sf.get_tensor(f"{p}.attention_conv.kernel_projection.weight").float().numpy())
        add_f32(f"{bp}.mlp_conv_base.weight", sf.get_tensor(f"{p}.mlp_conv.base_kernel"))
        add_q8(f"{bp}.mlp_conv_proj.weight", sf.get_tensor(f"{p}.mlp_conv.kernel_projection.weight").float().numpy())

    add_q8("selector.hidden_proj.weight", sf.get_tensor("candidate_selector.hidden_projection.weight").float().numpy())
    add_bf16("selector.pred_codebook", sf.get_tensor("candidate_selector.predecessor_codebook"))
    add_bf16("selector.succ_codebook", sf.get_tensor("candidate_selector.successor_codebook"))

    kv = bytearray()
    n_kv_entries = 17
    wr_kv_str(kv, "general.architecture", "dflash2")
    wr_kv_str(kv, "general.name", "Qwen4-35B-A3B-Dflash2")
    wr_kv_u32(kv, "dflash2.num_layers", n_layer)
    wr_kv_u32(kv, "dflash2.hidden_size", h)
    wr_kv_u32(kv, "dflash2.intermediate_size", inter)
    wr_kv_u32(kv, "dflash2.num_heads", n_head)
    wr_kv_u32(kv, "dflash2.num_kv_heads", n_kv)
    wr_kv_u32(kv, "dflash2.head_dim", hd)
    wr_kv_u32(kv, "dflash2.vocab_size", vocab)
    wr_kv_u32(kv, "dflash2.block_size", block_size)
    wr_kv_u32(kv, "dflash2.mask_token_id", mask_id)
    wr_kv_u32(kv, "dflash2.sliding_window", swa)
    wr_kv_f32(kv, "dflash2.rope_theta", rope_theta)
    wr_kv_f32(kv, "dflash2.rms_norm_eps", eps)
    wr_kv_u32(kv, "dflash2.conv_kernel_size", conv_k)
    wr_kv_u32(kv, "dflash2.conv_group_size", conv_g)
    wr_kv_u32(kv, "dflash2.selector_rank", sel_rank)
    wr_kv_u32(kv, "dflash2.selector_top_k", sel_topk)
    wr_kv_u32_arr(kv, "dflash2.target_layer_ids", target_layers)
    n_kv_entries = 19

    offsets = []
    cur = 0
    for _name, _dims, _ty, data in tensors:
        offsets.append(cur)
        cur = align_up(cur + len(data))

    hdr = bytearray()
    hdr += b"GGUF"
    hdr += struct.pack("<IQQ", 3, len(tensors), n_kv_entries)
    hdr += kv
    for (name, dims, ty, _data), off in zip(tensors, offsets):
        wr_str(hdr, name)
        hdr += struct.pack("<I", len(dims))
        for d in dims:
            hdr += struct.pack("<Q", d)
        hdr += struct.pack("<IQ", ty, off)
    hdr += b"\x00" * (align_up(len(hdr)) - len(hdr))

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "wb") as f:
        f.write(hdr)
        for _name, _dims, _ty, data in tensors:
            f.write(data)
            rem = align_up(len(data)) - len(data)
            if rem:
                f.write(b"\x00" * rem)

    total_mib = out_path.stat().st_size / (1 << 20)
    gpu_mib = sum(len(d) for n, _, _, d in tensors if "codebook" not in n) / (1 << 20)
    print(f"Wrote {out_path} ({len(tensors)} tensors, {total_mib:.1f} MiB total, {gpu_mib:.1f} MiB GPU weights) in {time.time() - t0:.2f}s")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Report what this machine has for a decodrs port: GPUs, build tools, reference servers.

usage: env_check.py [--json OUT.json] [--llama-server PATH] [--vllm PATH]

Standard library only. Installs nothing and starts nothing on the GPU. Prints
one line per item and ends with a MISSING list. Exit status 0 when the build
tools and at least one reference server were found, 1 otherwise.

A reference server that is not on PATH can be named with --llama-server /
--vllm, or with the LLAMA_SERVER / VLLM environment variables.
"""
import glob, json, os, shutil, subprocess, sys

GPU_FIELDS = "index,name,compute_cap,memory.total,memory.free,driver_version"
# Where a self-built llama.cpp usually ends up, besides PATH.
LLAMA_GLOBS = ["~/llama.cpp/build/bin/llama-server", "~/src/llama.cpp/build/bin/llama-server",
               "/opt/llama.cpp/build/bin/llama-server", "/usr/local/bin/llama-server"]
VLLM_GLOBS = ["~/.venvs/*/bin/vllm", "~/venv*/bin/vllm", "./.venv/bin/vllm"]


def run(cmd):
    """Output of a command, or None when it is absent or fails."""
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
        return r.stdout.strip() if r.returncode == 0 else None
    except (OSError, subprocess.TimeoutExpired):
        return None


def kernel_support(cap):
    """How the sm_86 kernels relate to a card of this compute capability."""
    major, minor = (int(x) for x in cap.split("."))
    if (major, minor) == (8, 6):
        return "native", "sm_86: the kernels and launch geometries are built for this card"
    if major == 8 and minor > 6:
        return "untuned", "sm_86 cubins should load on this sm_8x card; launch geometries are untuned and untested"
    if major > 8:
        return "jit", "sm_86 cubins do not load here: build with PTXAS=none so the driver JIT-compiles the PTX; untested"
    return "unsupported", "older than sm_86: the PTX targets sm_86 and will not compile for this card"


def gpus():
    out = run(["nvidia-smi", f"--query-gpu={GPU_FIELDS}", "--format=csv,noheader,nounits"])
    cards = []
    for line in (out or "").splitlines():
        idx, name, cap, total, free, driver = (x.strip() for x in line.split(","))
        level, note = kernel_support(cap)
        cards.append({"index": int(idx), "name": name, "compute_cap": cap, "vram_mib": int(total),
                      "free_mib": int(free), "driver": driver, "kernels": level, "note": note})
    busy = run(["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory",
                "--format=csv,noheader,nounits"])
    return cards, [b for b in (busy or "").splitlines() if b.strip()]


def find(name, explicit, env, patterns=()):
    """First existing candidate: explicit flag, environment variable, PATH, usual places."""
    for cand in [explicit, os.environ.get(env), shutil.which(name)]:
        if cand and os.path.exists(cand):
            return cand
    for pat in patterns:
        hits = sorted(glob.glob(os.path.expanduser(pat)))
        if hits:
            return hits[0]
    return None


def find_ptxas():
    """Same search order as crates/decodrs-gpu/build.rs."""
    env = os.environ.get("PTXAS")
    if env:
        return env if env != "none" and os.path.exists(env) else None
    return "/opt/cuda/bin/ptxas" if os.path.exists("/opt/cuda/bin/ptxas") else shutil.which("ptxas")


def opt(flag):
    return sys.argv[sys.argv.index(flag) + 1] if flag in sys.argv else None


def main():
    cards, busy = gpus()
    llama = find("llama-server", opt("--llama-server"), "LLAMA_SERVER", LLAMA_GLOBS)
    vllm = find("vllm", opt("--vllm"), "VLLM", VLLM_GLOBS)
    tools = {
        "cargo": shutil.which("cargo") or find("cargo", None, "CARGO", ["~/.cargo/bin/cargo"]),
        "ptxas": find_ptxas(),
        "libcuda": next(iter(glob.glob("/usr/lib*/**/libcuda.so.1", recursive=True)), None),
        "hf": shutil.which("hf") or shutil.which("huggingface-cli"),
    }
    refs = {"llama.cpp": llama, "vllm": vllm}

    print("GPUs")
    for c in cards:
        print(f"  {c['index']}: {c['name']}  sm_{c['compute_cap'].replace('.', '')}  "
              f"{c['vram_mib']} MiB ({c['free_mib']} free)  driver {c['driver']}")
        print(f"     kernels: {c['kernels']} - {c['note']}")
    if not cards:
        print("  none found (nvidia-smi missing or no NVIDIA card)")
    if busy:
        print("  in use by: " + "; ".join(busy) + "  (ask before stopping anything; do not time beside it)")
    print("Build tools")
    for k, v in tools.items():
        print(f"  {k}: {v or 'NOT FOUND'}")
    print("Reference servers")
    for k, v in refs.items():
        print(f"  {k}: {v or 'NOT FOUND'}")

    missing = [k for k, v in tools.items() if not v and k not in ("ptxas", "hf")]
    optional = [k for k in ("ptxas", "hf") if not tools[k]]
    if llama or vllm:
        optional += [k for k, v in refs.items() if not v]
    if not cards or all(c["kernels"] == "unsupported" for c in cards):
        missing.append("a supported NVIDIA GPU")
    if not llama and not vllm:
        missing.append("a reference server (llama.cpp or vLLM)")
    print("MISSING (blocks the port): " + (", ".join(missing) or "nothing"))
    print("MISSING (optional): " + (", ".join(optional) or "nothing"))

    if opt("--json"):
        with open(opt("--json"), "w") as f:
            json.dump({"gpus": cards, "busy": busy, "tools": tools, "references": refs,
                       "missing": missing, "optional": optional}, f, indent=1)
    sys.exit(1 if missing else 0)


if __name__ == "__main__":
    main()

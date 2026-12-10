"""Nanbeige model family: a small 3B model for the llama.cpp engine.

This family is designed for the existing llama.cpp component in mini_strata.
It does not require a native engine build.
"""
from __future__ import annotations

from strata_control import user_args

ARCH = "nanbeige"
FAMILY = "nanbeige"
BINARY = "llama-server"  # The llama.cpp server binary
VERSION = "4.3"  # Not applicable for llama.cpp, but kept for consistency

# All arguments here take one value. Model identity, device mapping and the
# requested context/drafter are setup choices, not inherited tuning switches.
IDENTITY_FLAGS = frozenset({"--model", "--backend", "--ctx", "--max-context",
                            "--gpu-device", "--draft", "--draft-model", "--kv"})
DRAFT_FLAGS = frozenset({"--draft", "--draft-model", "--draft-max", "--draft-p-min"})
TUNING_FLAGS = frozenset({"--threads", "--prefill-batch", "--expert-cache-mib", "--vram-headroom-mib",
                          "--expert-workers", "--cpu-fast", "--mmvq", "--perf", "--warp-gemv", "--kquant-gemv",
                          "--stage4", "--stage5", "--cpu-x4", "--stage7-tc-min-rows", "--stage7-gpu-greedy",
                          "--stage7-cache-frequency", "--stage8-attn-tile", "--draft-max", "--draft-p-min"})


def is_native(cfg: dict) -> bool:
    """Nanbeige is always run on the llama.cpp engine, never native."""
    return False


def defaults(gpu: dict, logical: int, cores: list[int]) -> dict:
    """Conservative starting values for the llama.cpp engine."""
    total = max(0, int(float(gpu["vram_gb"]) * 1024))
    threads = max(1, min(256, logical, sum(cores) if cores else logical))
    return dict(threads=threads, workers=0, expert_cache_mib=total,
                vram_headroom_mib=max(256, (total + 19) // 20),
                tc_min_rows=4 if int(gpu["arch"]) >= 75 else 0)


def make_args(model, *, draft=None, ctx=8192, threads=8, workers=0, prefill_batch=8,
              expert_cache_mib=2000, vram_headroom_mib=256, kv="q4_0", backend="cuda",
              graph=1, cpu_x4=-1, tc_min_rows=4, gpu_greedy=1, cache_policy="first",
              attn_tile=256, draft_max=1, draft_p_min=0.0, verify_mode="batch", prefix_reuse=1) -> list[str]:
    args = ["--model", str(model), "--backend", backend, "--max-context", str(ctx),
            "--threads", str(threads), "--prefill-batch", str(prefill_batch),
            "--stage9-verify", verify_mode, "--stage9-prefix-reuse", str(prefix_reuse)]
    if draft is not None:
        args += ["--draft", str(draft), "--draft-max", str(draft_max), "--draft-p-min", str(draft_p_min)]
    if backend == "cuda":
        args += ["--gpu-device", "0", "--kv", kv, "--vram-headroom-mib", str(vram_headroom_mib),
                 "--cpu-fast", "1", "--perf", "1", "--stage4", "1", "--stage5", "1",
                 "--cpu-x4", str(cpu_x4), "--expert-workers", str(workers), "--warp-gemv", "0",
                 "--kquant-gemv", "0", "--mmvq", "1", "--native-experts", "1", "--stage5-graph", str(graph),
                 "--stage7-tc-min-rows", str(tc_min_rows), "--stage7-gpu-greedy", str(gpu_greedy),
                 "--stage7-cache-frequency", str(int(cache_policy == "frequency")),
                 "--stage8-attn-tile", str(attn_tile)]
    return args


def clean_setup_args(cfg: dict, generated: list[str]) -> list[str]:
    """Nanbeige is always run on the llama.cpp engine, so no special handling."""
    return generated


def launch_args(cfg: dict) -> list[str]:
    """Return the launch arguments as configured."""
    return list(cfg["args"])
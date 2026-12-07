"""Native MiniCPM5 b2 launch contract, shared by source setup and the developer CLI.

The existing run-config and user_args formats remain the only configuration
formats. GPU selection uses the server's CUDA_VISIBLE_DEVICES mapping: device
0 here is the selected physical GPU, not necessarily nvidia-smi GPU 0.
"""
from __future__ import annotations

from strata_control import user_args

ARCH = "minicpm5_moe"
FAMILY = "minicpm5"
BINARY = "strata-minicpm"
VERSION = "b2"

# All arguments here take one value. Model identity, device mapping and the
# requested context/drafter are setup choices, not inherited tuning switches.
IDENTITY_FLAGS = frozenset({"--native", "--model", "--backend", "--ctx", "--max-context",
                            "--gpu-device", "--draft", "--draft-model", "--kv"})
DRAFT_FLAGS = frozenset({"--draft", "--draft-model", "--draft-max", "--draft-p-min", "--trace-draft"})
TUNING_FLAGS = frozenset({"--threads", "--prefill-batch", "--expert-cache-mib", "--vram-headroom-mib",
                          "--expert-workers", "--cpu-fast", "--mmvq", "--perf", "--warp-gemv", "--kquant-gemv",
                          "--stage4", "--stage5", "--native-experts", "--stage5-graph", "--cpu-x4",
                          "--stage7-tc-min-rows", "--stage7-gpu-greedy", "--stage7-cache-frequency",
                          "--stage8-attn-tile", "--stage9-verify", "--stage9-prefix-reuse",
                          "--draft-max", "--draft-p-min", "--trace-draft"})


def is_native(cfg: dict) -> bool:
    return cfg.get("arch") == ARCH and "--native" in (cfg.get("args") or [])


def defaults(gpu: dict, logical: int, cores: list[int]) -> dict:
    """Conservative starting values, not a measured tuning profile.

    Ask for up to the device's total VRAM in experts: the native allocator
    clamps this to free memory *after* mandatory weights, KV and workspaces.
    No GPU names, hostnames or model-specific hardware tiers are necessary.
    """
    total = max(0, int(float(gpu["vram_gb"]) * 1024))
    threads = max(1, min(256, logical, sum(cores) if cores else logical))
    return dict(threads=threads, workers=0, expert_cache_mib=total,
                vram_headroom_mib=max(256, (total + 19) // 20),
                tc_min_rows=4 if int(gpu["arch"]) >= 80 else 0)


def make_args(model, *, draft=None, ctx=8192, threads=8, workers=0, prefill_batch=8,
              expert_cache_mib=2000, vram_headroom_mib=256, kv="q4_0", backend="cuda",
              graph=1, cpu_x4=-1, tc_min_rows=4, gpu_greedy=1, cache_policy="first",
              attn_tile=256, draft_max=1, draft_p_min=0.0, verify_mode="batch", prefix_reuse=1) -> list[str]:
    args = ["--native", str(model), "--backend", backend, "--max-context", str(ctx),
            "--threads", str(threads), "--prefill-batch", str(prefill_batch),
            "--stage9-verify", verify_mode, "--stage9-prefix-reuse", str(prefix_reuse)]
    if draft is not None:
        args += ["--draft", str(draft), "--draft-max", str(draft_max), "--draft-p-min", str(draft_p_min)]
    if backend == "cuda":
        args += ["--gpu-device", "0", "--kv", kv, "--expert-cache-mib", str(expert_cache_mib),
                 "--vram-headroom-mib", str(vram_headroom_mib), "--cpu-fast", "1", "--perf", "1",
                 "--stage4", "1", "--stage5", "1", "--cpu-x4", str(cpu_x4),
                 "--expert-workers", str(workers), "--warp-gemv", "0", "--kquant-gemv", "0",
                 "--mmvq", "1", "--native-experts", "1", "--stage5-graph", str(graph),
                 "--stage7-tc-min-rows", str(tc_min_rows), "--stage7-gpu-greedy", str(gpu_greedy),
                 "--stage7-cache-frequency", str(int(cache_policy == "frequency")),
                 "--stage8-attn-tile", str(attn_tile)]
    return args


def clean_setup_args(cfg: dict, generated: list[str]) -> list[str]:
    """Keep native tuning overrides across setup, never old llama/Qwen flags.

    The generic setup preserves user_args when changing engines. That is
    correct for the same engine, but not for the merged llama.cpp wrapper.
    Preserve the old run config through setup's existing .bak mechanism.
    """
    mine = user_args.capture(cfg)
    kept, dropped = [], []
    has_draft = "--draft" in generated
    for group in user_args.groups(mine):
        flag = user_args.flag_of(group)
        if flag in TUNING_FLAGS and len(group) == 2 and (has_draft or flag not in DRAFT_FLAGS):
            kept.extend(group)
        else:
            dropped.append(flag or str(group))
    cfg["args"] = user_args.merge(generated, kept)
    user_args.stamp(cfg, kept)
    return dropped


def launch_args(cfg: dict) -> list[str]:
    """Honor native user overrides without moving the leading model argument.

    The native program parses --serve --native MODEL before the remaining
    options, so applying a generic override to --native must not reorder it.
    """
    args = list(cfg["args"])
    if not is_native(cfg):  # legacy llama.cpp wrapper configs are unchanged
        return args
    if len(args) < 2 or args[0] != "--native":
        raise ValueError("MiniCPM5 native arguments must begin with --native MODEL.gguf")
    mine = user_args.capture(cfg, IDENTITY_FLAGS)
    for group in user_args.groups(mine):
        flag = user_args.flag_of(group)
        if flag not in TUNING_FLAGS or len(group) != 2:
            raise ValueError(f"unsupported MiniCPM5 native user argument: {flag or group}")
    return user_args.merge(args, mine)

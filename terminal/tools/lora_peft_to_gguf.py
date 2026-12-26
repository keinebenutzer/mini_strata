# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy"]
# ///
"""lora_peft_to_gguf.py: HF PEFT adapter (safetensors) -> Strata GGUF LoRA adapter.

The engine folds only GGUF adapters (`general.type=adapter`, `adapter.type=lora`,
tensor pairs `<target>.lora_a` / `<target>.lora_b`, always F32).  This tool turns a
Hugging Face PEFT adapter into that shape: it reads `adapter_model.safetensors` plus
`adapter_config.json`, maps each PEFT module onto the fused STRATA tensor name of the
target architecture, and writes a GGUF v3 file (alignment 32).

    ./terminal/tools/lora_peft_to_gguf.py <hf_adapter_dir> <out.gguf> [--arch qwen35moe]

Mapping is deliberately narrow.  A module the map does not cover is NOT guessed: the
tool lists every unmapped module and stops.  `--skip-unmapped` makes the same list a
deliberate, printed decision instead of an error - it never folds a half-verified
module on its own.  Frozen targets (embeddings, output, routed experts) are refused,
because the engine refuses them at fold time anyway (lora_fold.hpp::validate_adapter).

Byte layout (verified against the real qwen36 GGUF header and both fold doors):
HF `lora_A` is [rank, n_in] row-major, `lora_B` is [n_out, rank]; the GGUF tensor
carries the SAME bytes with the dimensions written as `lora_a ne={n_in, rank}` and
`lora_b ne={rank, n_out}`.  No transpose, only the dimension order differs.
"""
from __future__ import annotations

import argparse
import json
import re
import struct
import sys
from pathlib import Path

import numpy as np

# TWO different id spaces - mixing them is the classic adapter-conversion trap:
#   * KV metadata uses STRATA's MetaType (engine/include/strata/artifact/gguf_reader.hpp:550):
#     U8=0 I8 U16 I16 U32 I32 F32=6 BOOL STRING=8 ...   (llama.cpp's gguf.h numbers BOOL/STRING
#     differently - STRING=9 there - so a llama.cpp-style header is NOT what this engine reads)
#   * tensor data types use ggml types (engine/include/strata/artifact/lora_fold.hpp:35,
#     kFoldF32 = 0): an adapter tensor declared 6 would be read as INT16 and refused.
META_STRING, META_F32 = 8, 6
TENSOR_F32 = 0
ALIGN = 32

# PEFT module path (between 'layers.<N>.' and '.lora_[AB].weight') -> fused STRATA name.
# Only modules whose target geometry was verified against a real GGUF header are listed.
MODULE_MAPS: dict[str, dict[str, str]] = {
    "qwen35moe": {
        "linear_attn.in_proj_z": "attn_gate",
        "linear_attn.out_proj": "ssm_out",
        "linear_attn.in_proj_a": "ssm_alpha",
        "linear_attn.in_proj_b": "ssm_beta",
    },
    # qwen4exp (verified 26.12. against the pinned Qwen4-MINI GGUF header, tools/data/qwen4exp_geometry.json):
    # every target below exists there AND its stored type has a fold dequantizer (attn_* Q8_0, ssm_out and
    # ffn_*_shexp Q4_K).  Deliberately NOT mapped (printed as left out, never guessed): the GDN fused input
    # (attn_qkv / attn_qkv_gate is not on the fold whitelist), ssm_beta_alpha, every hc_* hyper-connection,
    # indexer.*, ple_*, ssm_conv1d, the attention norms, and all routed *_exps (frozen).
    "qwen4exp": {
        "self_attn.q_proj": "attn_q",
        "self_attn.k_proj": "attn_k",
        "self_attn.v_proj": "attn_v",
        "self_attn.o_proj": "attn_output",
        "linear_attn.out_proj": "ssm_out",
        "mlp.shared_expert.gate_proj": "ffn_gate_shexp",
        "mlp.shared_expert.up_proj": "ffn_up_shexp",
        "mlp.shared_expert.down_proj": "ffn_down_shexp",
    },
}

# The engine never folds these (transposed embeddings, lm head, routed experts).
FROZEN_MARKERS = ("token_embd", "per_layer_token_embd", "output", "_exps")

TENSOR_RE = re.compile(r"layers\.(\d+)\.(.+)\.lora_([AB])\.weight$")


class AdapterError(Exception):
    """A loud stop: the adapter cannot be converted as asked."""


def read_safetensors(path: Path) -> tuple[dict, bytes, int]:
    """Return (header, raw file bytes, offset of the data blob)."""
    with open(path, "rb") as f:
        (hlen,) = struct.unpack("<Q", f.read(8))
        # the safetensors header is JSON padded to an 8-byte boundary (spaces per spec,
        # NUL in some exports) - strip the padding, never the JSON itself
        header = json.loads(f.read(hlen).rstrip(b" \0"))
        blob_off = 8 + hlen
        f.seek(0)
        raw = f.read()
    return header, raw, blob_off


def parse_peft_key(key: str) -> tuple[int, str, str] | None:
    """'base_model.model.model.language_model.layers.7.linear_attn.out_proj.lora_A.weight'
    -> (7, 'linear_attn.out_proj', 'A'); None when the key carries no layer marker."""
    m = TENSOR_RE.search(key)
    if not m:
        return None
    return int(m.group(1)), m.group(2), m.group(3)


def collect(header: dict, arch: str) -> tuple[list, set, set]:
    """Split the adapter's tensors into mapped pairs, unmapped modules and frozen hits."""
    try:
        module_map = MODULE_MAPS[arch]
    except KeyError:
        raise AdapterError(
            f"no verified module map for --arch {arch!r}; known: {', '.join(sorted(MODULE_MAPS))}"
        )
    mapped: dict[tuple[int, str], dict[str, tuple]] = {}
    unmapped: set[str] = set()
    frozen: set[str] = set()
    for key in header:
        if key == "__metadata__":
            continue
        # freeze first, on the raw key: an embedding/lm-head/expert adapter is refused whether
        # or not it carries a layer marker (the engine refuses it at fold time anyway)
        if any(marker in key for marker in FROZEN_MARKERS):
            frozen.add(key)
            continue
        parsed = parse_peft_key(key)
        if parsed is None:
            unmapped.add(key)
            continue
        lay, module, ab = parsed
        target = module_map.get(module)
        if target is None:
            unmapped.add(f"layer {lay}: {module}")
            continue
        mapped.setdefault((lay, target), {})[ab] = key
    return mapped, unmapped, frozen


def gguf_write(out: Path, kvs: list[tuple[str, int, object]], tensors: list[tuple[str, list[int], bytes]]) -> None:
    """GGUF v3: KV section, tensor info section, 32-aligned data blob."""
    head = bytearray(b"GGUF" + struct.pack("<IQ", 3, len(tensors)) + struct.pack("<Q", len(kvs)))
    for key, gg_type, val in kvs:
        head += struct.pack("<Q", len(key)) + key.encode() + struct.pack("<I", gg_type)
        if gg_type == META_STRING:
            head += struct.pack("<Q", len(val.encode())) + val.encode()
        else:
            head += struct.pack("<f", float(val))
    info = bytearray()
    off = 0
    for name, dims, data in tensors:
        info += struct.pack("<Q", len(name)) + name.encode()
        info += struct.pack("<I", len(dims))
        for d in dims:
            info += struct.pack("<Q", d)
        info += struct.pack("<I", TENSOR_F32) + struct.pack("<Q", off)
        off += len(data)
        off = (off + ALIGN - 1) // ALIGN * ALIGN
    file = bytearray(head) + bytes(info)
    file += b"\0" * ((-(len(head) + len(info))) % ALIGN)
    for _name, _dims, data in tensors:
        file += data
        file += b"\0" * ((-len(data)) % ALIGN)
    out.write_bytes(bytes(file))


def convert(src_dir: Path, out: Path, arch: str, alpha: float | None,
            name: str | None, skip_unmapped: bool) -> dict:
    """Build the GGUF adapter.  Raises AdapterError on anything ambiguous."""
    st_path = src_dir / "adapter_model.safetensors"
    cfg_path = src_dir / "adapter_config.json"
    if not st_path.is_file():
        raise AdapterError(f"{st_path}: no such file (point at the HF adapter directory)")
    header, raw, blob_off = read_safetensors(st_path)

    if alpha is None:
        if not cfg_path.is_file():
            raise AdapterError(f"{cfg_path}: no such file - pass --alpha explicitly")
        cfg_alpha = json.loads(cfg_path.read_text()).get("lora_alpha")
        if cfg_alpha is None:
            raise AdapterError(f"{cfg_path}: no lora_alpha - pass --alpha explicitly")
        alpha = float(cfg_alpha)
    if not (alpha > 0):
        raise AdapterError(f"alpha {alpha} must be > 0")

    mapped, unmapped, frozen = collect(header, arch)
    if frozen:
        raise AdapterError("frozen targets (the engine refuses them): " + "; ".join(sorted(frozen)))
    if unmapped:
        detail = "; ".join(sorted(unmapped))
        if not skip_unmapped:
            raise AdapterError(
                f"{len(unmapped)} module(s) have no verified mapping for {arch}: {detail} "
                f"- add them to MODULE_MAPS after verifying the target geometry, "
                f"or re-run with --skip-unmapped to convert the verified subset only"
            )
    if not mapped:
        raise AdapterError("nothing to convert - no module matched the map")

    def tensor(key: str) -> tuple[np.ndarray, list[int]]:
        meta = header[key]
        if meta["dtype"] != "F32":
            raise AdapterError(
                f"{key}: dtype {meta['dtype']} - the GGUF adapter needs F32 "
                f"(re-export the PEFT adapter in float32)"
            )
        s, e = meta["data_offsets"]
        return np.frombuffer(raw[blob_off + s: blob_off + e], dtype=np.float32), meta["shape"]

    out_tensors: list[tuple[str, list[int], bytes]] = []
    ranks: set[int] = set()
    for (lay, target), halves in mapped.items():   # first-seen order = the adapter's own order
        if "A" not in halves or "B" not in halves:
            only = "lora_A" if "A" not in halves else "lora_b"
            raise AdapterError(f"layer {lay} {target}: adapter has no {only} half - a lone half folds nothing")
        a_vec, a_shape = tensor(halves["A"])          # HF lora_A: [rank, n_in]
        b_vec, b_shape = tensor(halves["B"])          # HF lora_B: [n_out, rank]
        rank_a, n_in = a_shape
        n_out, rank_b = b_shape
        if rank_a != rank_b:
            raise AdapterError(f"layer {lay} {target}: rank mismatch A={rank_a} B={rank_b}")
        ranks.add(rank_a)
        out_tensors.append((f"blk.{lay}.{target}.weight.lora_a", [n_in, rank_a], a_vec.tobytes()))
        out_tensors.append((f"blk.{lay}.{target}.weight.lora_b", [rank_b, n_out], b_vec.tobytes()))

    if len(ranks) > 1:
        raise AdapterError(f"adapter mixes ranks {sorted(ranks)} - one rank per adapter is expected")

    kvs = [
        ("general.architecture", META_STRING, arch),
        ("general.type", META_STRING, "adapter"),
        ("general.name", META_STRING, name or f"{src_dir.name} ({arch} LoRA)"),
        ("adapter.type", META_STRING, "lora"),
        ("adapter.lora.alpha", META_F32, alpha),
    ]
    out.parent.mkdir(parents=True, exist_ok=True)
    gguf_write(out, kvs, out_tensors)
    return {
        "out": str(out),
        "bytes": out.stat().st_size,
        "tensors": len(out_tensors),
        "pairs": len(out_tensors) // 2,
        "layers": len({lay for lay, _ in mapped}),
        "rank": ranks.pop(),
        "alpha": alpha,
        "skipped_unmapped": sorted(unmapped) if skip_unmapped else [],
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="HF PEFT adapter -> STRATA GGUF LoRA adapter")
    ap.add_argument("src_dir", help="HF adapter directory (adapter_model.safetensors + adapter_config.json)")
    ap.add_argument("out", help="output .gguf adapter path")
    ap.add_argument("--arch", default="qwen35moe", help="target architecture (default qwen35moe = qwen36)")
    ap.add_argument("--alpha", type=float, default=None, help="override lora_alpha from adapter_config.json")
    ap.add_argument("--name", default=None, help="general.name written into the adapter")
    ap.add_argument("--skip-unmapped", action="store_true",
                    help="convert the verified subset and PRINT what was left out (never silent)")
    a = ap.parse_args(argv)
    try:
        report = convert(Path(a.src_dir), Path(a.out), a.arch, a.alpha, a.name, a.skip_unmapped)
    except AdapterError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1
    print(f"wrote {report['out']}: {report['tensors']} tensors ({report['pairs']} pairs, "
          f"{report['layers']} layers, rank {report['rank']}, alpha {report['alpha']}, {report['bytes']} bytes)")
    if report["skipped_unmapped"]:
        print(f"left out on purpose ({len(report['skipped_unmapped'])}): "
              + "; ".join(report["skipped_unmapped"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())

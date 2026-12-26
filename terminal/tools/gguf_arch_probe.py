# /// script
# requires-python = ">=3.12"
# ///
"""gguf_arch_probe.py: read a GGUF file's header - KV section plus tensor info - and print it.

Only the header is touched: KV entries, then the tensor info records (name, dims, ggml
type, data offset).  The data blob is never read, so probing a 30 GB shard costs
kilobytes, not gigabytes.

    uv run terminal/tools/gguf_arch_probe.py <model.gguf> [--json] [--summarize]

--summarize groups the tensors by module name with the block index folded to '*'
(blk.7.attn_q.weight -> blk.*.attn_q.weight) and collects the distinct shapes and
ggml type ids per module.  That is the shape a geometry fixture takes: the LoRA module
map is verified against it, so every mapped target must exist in a real GGUF and its
type must be one the fold can dequantize.

Type ids are printed as numbers plus a name from the table below.  The table is the
SET THE FOLD KNOWS (engine/include/strata/artifact/gguf_reader.hpp::lora_dequantize_source);
an id outside it prints as 'type<N>' and the fold would refuse it with
'no dequantizer for ggml type N' - that is deliberate, names are only asserted for
types this repo has verified.
"""
from __future__ import annotations

import argparse
import json
import re
import struct
import sys

# ids as the engine's reader numbers them (lora_dequantize_source cases)
DEQUANT_TYPES = {0: "F32", 1: "F16", 30: "BF16", 8: "Q8_0", 2: "Q4_0", 42: "Q2_0",
                 20: "IQ4_NL", 23: "IQ4_XS", 12: "Q4_K", 13: "Q5_K", 14: "Q6_K"}

SCALAR = {0: ("<B", 1), 1: ("<b", 1), 2: ("<H", 2), 3: ("<h", 2), 4: ("<I", 4),
          5: ("<i", 4), 6: ("<f", 4), 7: ("<?", 1), 10: ("<Q", 8), 11: ("<q", 8), 12: ("<d", 12)}

BLK_RE = re.compile(r"^blk\.\d+\.")


class ProbeError(Exception):
    pass


def _rd_str(f) -> str:
    (n,) = struct.unpack("<Q", f.read(8))
    return f.read(n).decode("utf-8", "replace")


def read_header(path: str) -> dict:
    """KV section + tensor info records; the data blob is never read."""
    with open(path, "rb") as f:
        if f.read(4) != b"GGUF":
            raise ProbeError(f"{path}: not a GGUF file")
        (ver,) = struct.unpack("<I", f.read(4))
        (n_tensors, n_kv) = struct.unpack("<QQ", f.read(16))
        kv: dict = {}
        for _ in range(n_kv):
            key = _rd_str(f)
            (vt,) = struct.unpack("<I", f.read(4))
            if vt == 8:                      # STRING
                kv[key] = _rd_str(f)
            elif vt == 9:                    # ARRAY
                (et,) = struct.unpack("<I", f.read(4))
                (n,) = struct.unpack("<Q", f.read(8))
                if et == 8:
                    kv[key] = [_rd_str(f) for _ in range(n)]
                elif et in SCALAR:
                    fmt, sz = SCALAR[et]
                    kv[key] = list(struct.unpack(f"<{n}{fmt[1]}", f.read(n * sz)))
                else:
                    raise ProbeError(f"{path}: array element type {et} at {key}")
            elif vt in SCALAR:
                fmt, sz = SCALAR[vt]
                (val,) = struct.unpack(fmt, f.read(sz))
                kv[key] = val
            else:
                raise ProbeError(f"{path}: KV value type {vt} at {key}")
        tensors = []
        for _ in range(n_tensors):
            name = _rd_str(f)
            (nd,) = struct.unpack("<I", f.read(4))
            dims = [struct.unpack("<Q", f.read(8))[0] for _ in range(nd)]
            (dt,) = struct.unpack("<I", f.read(4))
            (off,) = struct.unpack("<Q", f.read(8))
            tensors.append({"name": name, "dims": dims, "dtype": dt})
    return {"version": ver, "n_tensors": n_tensors, "n_kv": n_kv, "kv": kv, "tensors": tensors}


def summarize(head: dict, kv_keys: list[str]) -> dict:
    """Fold blk.N -> blk.* and collect distinct (dims, dtype) per module name."""
    arch = head["kv"].get("general.architecture", "?")
    modules: dict[str, dict] = {}
    for t in head["tensors"]:
        mod = BLK_RE.sub("blk.*.", t["name"]) if BLK_RE.match(t["name"]) else t["name"]
        entry = modules.setdefault(mod, {"count": 0, "shapes": {}})
        entry["count"] += 1
        key = json.dumps([t["dims"], t["dtype"]])
        entry["shapes"][key] = entry["shapes"].get(key, 0) + 1
    shape_list = {}
    for mod, entry in modules.items():
        shape_list[mod] = {"count": entry["count"], "variants": [json.loads(k) for k in entry["shapes"]]}
    return {
        "architecture": arch,
        "n_tensors": head["n_tensors"],
        "kv": {k: v for k, v in head["kv"].items() if any(k.startswith(p) for p in kv_keys)},
        "modules": shape_list,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="GGUF header probe (KV + tensor info, never the data blob)")
    ap.add_argument("gguf")
    ap.add_argument("--json", action="store_true", help="machine-readable output")
    ap.add_argument("--summarize", action="store_true", help="group tensors by blk.*.module name")
    ap.add_argument("--kv-prefix", action="append", default=["general.", "adapter."],
                    help="KV key prefixes to keep in --summarize output (repeatable)")
    a = ap.parse_args(argv)
    try:
        head = read_header(a.gguf)
    except (ProbeError, OSError) as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1
    if a.json and a.summarize:
        print(json.dumps(summarize(head, a.kv_prefix), indent=1))
    elif a.json:
        for t in head["tensors"]:
            t["type_name"] = DEQUANT_TYPES.get(t["dtype"], f"type<{t['dtype']}>")
        print(json.dumps(head, indent=1))
    else:
        print(f"{a.gguf}: GGUF v{head['version']}, {head['n_tensors']} tensors, {head['n_kv']} KV")
        for k, v in head["kv"].items():
            if any(k.startswith(p) for p in ("general.", "adapter.")):
                print(f"  KV {k} = {v}")
        for t in head["tensors"][:40]:
            tname = DEQUANT_TYPES.get(t["dtype"], "type<%d>" % t["dtype"])
            print(f"  {t['name']} {t['dims']} {tname}")
        if head["n_tensors"] > 40:
            print(f"  ... {head['n_tensors'] - 40} more")
    return 0


if __name__ == "__main__":
    sys.exit(main())

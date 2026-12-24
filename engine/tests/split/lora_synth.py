# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy"]
# ///
"""lora_synth.py: bit-exact proof for Gguf::apply_lora (engine/src/split/src/gguf.cpp).

Builds a tiny base GGUF (one Q8_0 tensor, one F32 tensor) and a llama.cpp-format adapter GGUF, runs the
lora_check tool over them, and compares every folded value with this file's own numpy fold that mirrors the
C++ arithmetic op by op (float32 rounding, lround-away-from-zero quantization, f16 scales). Also checks the
refusals: an adapter naming an expert, and a shape mismatch.

usage: python lora_synth.py <path-to-lora_check>
"""
import math
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

GGUF_MAGIC = b"GGUF"
T_F32, T_Q8_0 = 0, 8
GG_F32, GG_STRING = 6, 8


def gguf_bytes(kvs, tensors):
    """kvs: list of (key, gg_type, value); tensors: list of (name, dims, ggml_type, raw bytes)."""
    align = 32
    out2 = bytearray(GGUF_MAGIC + struct.pack("<IQ", 3, len(tensors)))
    out2 += struct.pack("<Q", len(kvs))
    for key, gt, val in kvs:
        out2 += struct.pack("<Q", len(key)) + key.encode()
        out2 += struct.pack("<I", gt)
        if gt == GG_STRING:
            out2 += struct.pack("<Q", len(val.encode())) + val.encode()
        elif gt == GG_F32:
            out2 += struct.pack("<f", val)
        elif gt == 4:
            out2 += struct.pack("<I", val)
        else:
            raise ValueError("kv type")
    info2 = bytearray()
    off = 0
    for name, dims, gt, raw in tensors:
        info2 += struct.pack("<Q", len(name)) + name.encode()
        info2 += struct.pack("<I", len(dims))
        for d in dims:
            info2 += struct.pack("<Q", d)
        info2 += struct.pack("<I", gt)
        info2 += struct.pack("<Q", off)
        off += len(raw)
        off = (off + align - 1) // align * align
    head2 = bytes(out2) + bytes(info2)
    ds = (len(head2) + align - 1) // align * align
    file = bytearray(head2) + b"\0" * (ds - len(head2))
    for name, dims, gt, raw in tensors:
        file += raw
        pad = (-len(raw)) % align
        file += b"\0" * pad
    return bytes(file)


def q8_blocks(values):
    """values: np.float32 array (len % 32 == 0) -> Q8_0 bytes, mirroring conv::quantize_q8_0."""
    n = len(values)
    out = bytearray()
    for b in range(n // 32):
        blk = values[b * 32:(b + 1) * 32]
        amax = np.float32(0.0)
        for v in blk:
            amax = np.float32(max(float(amax), abs(float(v))))
        d = np.float32(amax / np.float32(127.0))
        out += struct.pack("<e", d)  # f16, round-to-nearest-even like f2h
        id_ = np.float32(1.0) / d if d != 0 else np.float32(0.0)
        for v in blk:
            q = float(np.float32(v) * id_)
            r = math.floor(q + 0.5) if q >= 0 else -math.floor(-q + 0.5)  # std::lround: half away from zero
            out += struct.pack("<b", int(r))
    return bytes(out)


def dequant_q8(raw):
    vals = np.zeros(len(raw) // 34 * 32, dtype=np.float32)
    for b in range(len(raw) // 34):
        d = np.float32(struct.unpack("<e", raw[b * 34:b * 34 + 2])[0])
        for j in range(32):
            q = raw[b * 34 + 2 + j]
            if q >= 128:
                q -= 256
            vals[b * 32 + j] = np.float32(d * np.float32(q))
    return vals


def fold(w, n_out, n_in, a, b, r, alpha):
    """mirror of Gguf::apply_lora's inner loops (float32, same order)."""
    scale = np.float32(np.float32(alpha) / np.float32(r))
    w = w.copy()
    for o in range(n_out):
        for k in range(r):
            bv = np.float32(b[o * r + k]) * scale
            if bv == 0:
                continue
            row = a[k * n_in:(k + 1) * n_in]
            w[o * n_in:(o + 1) * n_in] = np.float32(w[o * n_in:(o + 1) * n_in]) + np.float32(bv * row)
    return w


def main():
    tool = sys.argv[1]
    tmp = Path(tempfile.mkdtemp(prefix="lora_synth_"))
    rng = np.random.default_rng(7)

    # base: blk.0.attn_q.weight Q8_0 (32 in x 4 out), blk.0.attn_k.weight F32 (32 in x 4 out)
    wq = np.float32(rng.normal(0, 0.3, 4 * 32))
    wq_bytes = q8_blocks(wq)
    wk = np.float32(rng.normal(0, 0.3, 4 * 32))
    base = gguf_bytes(
        [("general.architecture", GG_STRING, "qwen"), ("general.alignment", 4, 32)],
        [("blk.0.attn_q.weight", [32, 4], T_Q8_0, wq_bytes),
         ("blk.0.attn_k.weight", [32, 4], T_F32, wk.tobytes()),
         ("blk.0.ffn_up_exps.weight", [32, 4], T_Q8_0, q8_blocks(np.float32(rng.normal(0, 0.3, 4 * 32))))],
    )
    alpha = 16.0
    aq = np.float32(rng.normal(0, 0.1, 4 * 32))   # r=4 rows of 32
    bq = np.float32(rng.normal(0, 0.1, 4 * 4))    # 4 rows of r=4
    ak = np.float32(rng.normal(0, 0.1, 2 * 32))   # r=2
    bk = np.float32(rng.normal(0, 0.1, 4 * 2))
    adapter = gguf_bytes(
        [("general.architecture", GG_STRING, "qwen"),
         ("general.type", GG_STRING, "adapter"),
         ("adapter.type", GG_STRING, "lora"),
         ("adapter.name", GG_STRING, "synth"),
         ("lora.version", 4, 1),
         ("adapter.lora.alpha", GG_F32, alpha)],
        [("blk.0.attn_q.weight.lora_a", [32, 4], T_F32, aq.tobytes()),
         ("blk.0.attn_q.weight.lora_b", [4, 4], T_F32, bq.tobytes()),
         ("blk.0.attn_k.weight.lora_a", [32, 2], T_F32, ak.tobytes()),
         ("blk.0.attn_k.weight.lora_b", [2, 4], T_F32, bk.tobytes())],
    )
    (tmp / "base.gguf").write_bytes(base)
    (tmp / "adapter.gguf").write_bytes(adapter)
    out_dir = tmp / "out"
    out_dir.mkdir()

    res = subprocess.run([tool, str(tmp / "base.gguf"), str(tmp / "adapter.gguf"), str(out_dir)],
                         capture_output=True, text=True)
    print(res.stdout, res.stderr)
    if res.returncode != 0:
        print("FAIL: lora_check exited", res.returncode)
        return 1

    ok = True
    # Q8_0 path: reference = requantize(dequant(base) + delta), then compare the dequantized dump
    w0 = dequant_q8(wq_bytes)
    ref_q = fold(w0, 4, 32, aq, bq, 4, alpha)
    ref_q_bytes = q8_blocks(ref_q)
    ref_q_deq = dequant_q8(ref_q_bytes)
    got = np.frombuffer((out_dir / "blk.0.attn_q.weight.f32").read_bytes(), dtype=np.float32)
    if not np.array_equal(got, ref_q_deq):
        ok = False
        print("FAIL attn_q: max diff", float(np.max(np.abs(got - ref_q_deq))))
    else:
        print("OK attn_q (Q8_0 fold bit-exact, %d values)" % len(got))

    # F32 path: direct compare
    ref_k = fold(wk, 4, 32, ak, bk, 2, alpha)
    got_k = np.frombuffer((out_dir / "blk.0.attn_k.weight.f32").read_bytes(), dtype=np.float32)
    if not np.array_equal(got_k, ref_k):
        ok = False
        print("FAIL attn_k: max diff", float(np.max(np.abs(got_k - ref_k))))
    else:
        print("OK attn_k (F32 fold bit-exact, %d values)" % len(got_k))

    # refusal: adapter naming an expert tensor
    bad = gguf_bytes(
        [("general.type", GG_STRING, "adapter"), ("adapter.type", GG_STRING, "lora"),
         ("adapter.lora.alpha", GG_F32, alpha)],
        [("blk.0.ffn_up_exps.weight.lora_a", [32, 4], T_F32, aq.tobytes()),
         ("blk.0.ffn_up_exps.weight.lora_b", [4, 4], T_F32, bq.tobytes())],
    )
    (tmp / "bad_expert.gguf").write_bytes(bad)
    r2 = subprocess.run([tool, str(tmp / "base.gguf"), str(tmp / "bad_expert.gguf"), str(out_dir)],
                        capture_output=True, text=True)
    if r2.returncode == 0 or "frozen" not in r2.stderr:
        ok = False
        print("FAIL: expert adapter not refused:", r2.stderr[:200])
    else:
        print("OK expert adapter refused:", r2.stderr.strip()[:120])

    # refusal: shape mismatch
    bad2 = gguf_bytes(
        [("general.type", GG_STRING, "adapter"), ("adapter.type", GG_STRING, "lora"),
         ("adapter.lora.alpha", GG_F32, alpha)],
        [("blk.0.attn_q.weight.lora_a", [16, 4], T_F32, np.float32(rng.normal(0, 0.1, 4 * 16)).tobytes()),
         ("blk.0.attn_q.weight.lora_b", [4, 4], T_F32, bq.tobytes())],
    )
    (tmp / "bad_shape.gguf").write_bytes(bad2)
    r3 = subprocess.run([tool, str(tmp / "base.gguf"), str(tmp / "bad_shape.gguf"), str(out_dir)],
                        capture_output=True, text=True)
    if r3.returncode == 0 or "shape mismatch" not in r3.stderr:
        ok = False
        print("FAIL: shape mismatch not caught:", r3.stderr[:200])
    else:
        print("OK shape mismatch caught:", r3.stderr.strip()[:120])

    print("RESULT:", "ALL OK" if ok else "FAILURES")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())



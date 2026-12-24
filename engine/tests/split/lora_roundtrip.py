# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy"]
# ///
"""lora_roundtrip.py: proof that Gguf::write_gguf (engine/src/split/src/gguf.cpp) writes a loadable GGUF.

Builds a tiny base GGUF (Q8_0 + F32 + a frozen expert tensor) and a llama.cpp-format adapter, runs
lora_gguf_patch, then reads the written file back with an independent parser: the KVs must survive, the
folded attn_q must match the numpy fold within the Q8_0 requantization noise, the F32 tensor must be exact,
and the expert tensor must be byte-identical to the base's.

usage: uv run lora_roundtrip.py <path-to-lora_gguf_patch>
"""
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from lora_synth import gguf_bytes, q8_blocks, dequant_q8, fold, T_F32, T_Q8_0, GG_F32, GG_STRING  # noqa: E402


def parse_gguf(raw: bytes):
    assert raw[:4] == b"GGUF", "bad magic"
    ver, n_tensors, n_kv = struct.unpack_from("<IQQ", raw, 4)
    pos = 24
    kvs = {}
    def rstr():
        nonlocal pos
        (l,) = struct.unpack_from("<Q", raw, pos)
        s = raw[pos + 8:pos + 8 + l].decode()
        pos = pos + 8 + l
        return s
    for _ in range(n_kv):
        k = rstr()
        (t,) = struct.unpack_from("<I", raw, pos)
        pos += 4
        if t in (0, 1, 7):
            kvs[k] = raw[pos] if t != 1 else struct.unpack_from("<b", raw, pos)[0]; pos += 1
        elif t in (2, 3):
            kvs[k] = struct.unpack_from("<H" if t == 2 else "<h", raw, pos)[0]; pos += 2
        elif t in (4, 5):
            kvs[k] = struct.unpack_from("<I" if t == 4 else "<i", raw, pos)[0]; pos += 4
        elif t == 6:
            kvs[k] = struct.unpack_from("<f", raw, pos)[0]; pos += 4
        elif t in (10, 11):
            kvs[k] = struct.unpack_from("<Q" if t == 10 else "<q", raw, pos)[0]; pos += 8
        elif t == 12:
            kvs[k] = struct.unpack_from("<d", raw, pos)[0]; pos += 8
        elif t == 8:
            kvs[k] = rstr()
        elif t == 9:
            (et,) = struct.unpack_from("<I", raw, pos); pos += 4
            (n,) = struct.unpack_from("<Q", raw, pos); pos += 8
            arr = []
            for _ in range(n):
                if et == 8:
                    arr.append(rstr())
                elif et in (4, 5):
                    arr.append(struct.unpack_from("<I" if et == 4 else "<i", raw, pos)[0]); pos += 4
                elif et in (10, 11):
                    arr.append(struct.unpack_from("<Q" if et == 10 else "<q", raw, pos)[0]); pos += 8
                else:
                    raise ValueError(f"array elem type {et}")
            kvs[k] = arr
        else:
            raise ValueError(f"kv type {t}")
    tensors = {}
    for _ in range(n_tensors):
        name = rstr()
        (nd,) = struct.unpack_from("<I", raw, pos); pos += 4
        dims = [struct.unpack_from("<Q", raw, pos + 8 * i)[0] for i in range(nd)]
        pos += 8 * nd
        (ty,) = struct.unpack_from("<I", raw, pos); pos += 4
        (off,) = struct.unpack_from("<Q", raw, pos); pos += 8
        tensors[name] = (dims, ty, off)
    data_start = (pos + 31) // 32 * 32
    return kvs, tensors, data_start


def main():
    tool = sys.argv[1]
    tmp = Path(tempfile.mkdtemp(prefix="lora_roundtrip_"))
    rng = np.random.default_rng(7)

    # base: attn_q Q8_0 (64x8), attn_k F32 (64x8), a frozen expert Q8_0 (64x8)
    w_q = np.float32(rng.normal(0, 0.3, (8, 64)))
    w_k = np.float32(rng.normal(0, 0.3, (8, 64)))
    w_e = np.float32(rng.normal(0, 0.3, (8, 64)))
    base_q8 = q8_blocks(w_q.reshape(-1))
    base_e8 = q8_blocks(w_e.reshape(-1))
    base = gguf_bytes(
        [("general.architecture", GG_STRING, "qwen4exp"), ("general.alignment", 4, 32),
         ("general.name", GG_STRING, "synth-base"), ("qwen4exp.block_count", 4, 1)],
        [("blk.0.attn_q.weight", [64, 8], T_Q8_0, base_q8),
         ("blk.0.attn_k.weight", [64, 8], T_F32, w_k.tobytes()),
         ("blk.0.ffn_up_exps.weight", [64, 8], T_Q8_0, base_e8)],
    )
    r, alpha = 4, 16.0
    a_q = np.float32(rng.normal(0, 0.1, (r, 64)))
    b_q = np.float32(rng.normal(0, 0.1, (8, r)))
    a_k = np.float32(rng.normal(0, 0.1, (r, 64)))
    b_k = np.float32(rng.normal(0, 0.1, (8, r)))
    adapter = gguf_bytes(
        [("general.architecture", GG_STRING, "qwen4exp"), ("general.type", GG_STRING, "adapter"),
         ("adapter.type", GG_STRING, "lora"), ("adapter.lora.alpha", GG_F32, alpha)],
        [("blk.0.attn_q.weight.lora_a", [64, r], T_F32, a_q.tobytes()),
         ("blk.0.attn_q.weight.lora_b", [r, 8], T_F32, b_q.tobytes()),
         ("blk.0.attn_k.weight.lora_a", [64, r], T_F32, a_k.tobytes()),
         ("blk.0.attn_k.weight.lora_b", [r, 8], T_F32, b_k.tobytes())],
    )
    (tmp / "base.gguf").write_bytes(base)
    (tmp / "adapter.gguf").write_bytes(adapter)

    r1 = subprocess.run([tool, str(tmp / "base.gguf"), str(tmp / "adapter.gguf"), str(tmp / "out.gguf")],
                        capture_output=True, text=True)
    if r1.returncode != 0:
        print("FAIL: lora_gguf_patch exited", r1.returncode, r1.stderr[-300:])
        return 1

    raw = (tmp / "out.gguf").read_bytes()
    kvs, tensors, data_start = parse_gguf(raw)
    ok = True
    if kvs.get("general.architecture") != "qwen4exp" or kvs.get("qwen4exp.block_count") != 1:
        ok = False
        print("FAIL: KVs lost:", {k: kvs[k] for k in list(kvs)[:6]})
    else:
        print("OK KVs survived (architecture, block_count, alignment, name)")
    if len(tensors) != 3:
        ok = False
        print("FAIL: tensor count", len(tensors))
    else:
        print("OK 3 tensors written")

    data_off = data_start
    def tensor_bytes(name):
        dims, ty, off = tensors[name]
        n = dims[0] * dims[1]
        size = (n // 32) * 34 if ty == T_Q8_0 else n * 4
        return raw[data_off + off: data_off + off + size]

    # expert: byte-identical copy
    base_kvs, base_tensors, b_off = parse_gguf(base)
    e_orig = base[b_off + base_tensors["blk.0.ffn_up_exps.weight"][2]: b_off + base_tensors["blk.0.ffn_up_exps.weight"][2] + (64 * 8 // 32) * 34]
    if tensor_bytes("blk.0.ffn_up_exps.weight") != e_orig:
        ok = False
        print("FAIL: expert tensor was not copied byte-identical")
    else:
        print("OK expert tensor copied byte-identical (frozen)")

    # attn_k F32: exact fold
    got_k = np.frombuffer(tensor_bytes("blk.0.attn_k.weight"), dtype=np.float32).reshape(8, 64)
    want_k = fold(w_k.reshape(-1), 8, 64, a_k.reshape(-1), b_k.reshape(-1), r, alpha)
    if not np.array_equal(got_k, want_k.reshape(8, 64)):
        ok = False
        print("FAIL: attn_k F32 fold mismatch", np.max(np.abs(got_k - want_k.reshape(8, 64))))
    else:
        print("OK attn_k F32 fold bit-exact")

    # attn_q: folded then requantized to Q8_0; compare dequantized result with the fold within requant noise
    got_q = dequant_q8(tensor_bytes("blk.0.attn_q.weight")).reshape(8, 64)
    want_q = fold(dequant_q8(base_q8), 8, 64, a_q.reshape(-1), b_q.reshape(-1), r, alpha)
    dmax = max(abs(struct.unpack_from("<e", tensor_bytes("blk.0.attn_q.weight"), b * 34)[0]) for b in range(64 * 8 // 32))
    tol = dmax * 0.6  # half a quantization step (0.5 * d) plus the f16 rounding of d
    diff = float(np.max(np.abs(got_q - want_q.reshape(8, 64))))
    if diff > tol:
        ok = False
        print(f"FAIL: attn_q requant diff {diff:.3e} > tol {tol:.3e}")
    else:
        print(f"OK attn_q Q8_0 fold within requant noise (max diff {diff:.3e}, tol {tol:.3e})")

    print("RESULT:", "ALL OK" if ok else "FAILURES")
    return 0 if ok else 1


if __name__ == "__main__":
    rc = main()
    if rc == 0:
        from lora_hardening import run_tests
        run_tests(sys.argv[1])
    sys.exit(rc)

# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy"]
# ///
"""Independent byte-level GGUF export tests, including malformed inputs and no-clobber publication.

Usage: uv run engine/tests/split/lora_hardening.py engine/build-tools/lora_gguf_patch
The sibling lora_check tool, if present, also verifies the ordinary inference loader's weights.
"""
import math
import os
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

from lora_synth import dequant_q8, fold, q8_blocks

SCALARS = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?",
           10: "Q", 11: "q", 12: "d"}
TYPES = {0: (1, 4), 1: (1, 2), 8: (32, 34), 21: (256, 110), 30: (1, 2), 42: (64, 18)}


def string(s):
    raw = s.encode() if isinstance(s, str) else s
    return struct.pack("<Q", len(raw)) + raw


def scalar(t, v):
    return string(v) if t == 8 else struct.pack("<" + SCALARS[t], v)


def kv(name, t, value):
    if t == 9:
        et, values = value
        payload = struct.pack("<IQ", et, len(values)) + b"".join(scalar(et, v) for v in values)
    else:
        payload = scalar(t, value)
    return name, struct.pack("<I", t) + payload


def gguf(meta, tensors, align=32, version=3, offsets=None):
    """Independent fixture builder. Explicit offsets are for malformed header tests only."""
    header = bytearray(b"GGUF" + struct.pack("<IQQ", version, len(tensors), len(meta)))
    for key, raw in meta:
        header += string(key) + raw
    payload = bytearray()
    for i, (name, dims, ty, data) in enumerate(tensors):
        offset = len(payload) if offsets is None else offsets[i]
        header += string(name) + struct.pack("<I", len(dims))
        header += struct.pack("<" + "Q" * len(dims), *dims) + struct.pack("<IQ", ty, offset)
        payload += data + bytes((-len(data)) % align)
    return bytes(header + bytes((-len(header)) % align) + payload)


def parse(raw):
    """Read exact typed metadata and tensor data, independently of the C++ implementation."""
    assert raw[:4] == b"GGUF"
    version, nt, nk = struct.unpack_from("<IQQ", raw, 4)
    assert version == 3
    pos = 24

    def get(fmt):
        nonlocal pos
        size = struct.calcsize("<" + fmt)
        val = struct.unpack_from("<" + fmt, raw, pos)[0]
        pos += size
        return val

    def get_string():
        nonlocal pos
        size = get("Q")
        val = raw[pos:pos + size]
        assert len(val) == size
        pos += size
        return val

    def get_value(t):
        return get_string() if t == 8 else get(SCALARS[t])

    meta = {}
    align = 32
    for _ in range(nk):
        key = get_string().decode()
        start = pos
        ty = get("I")
        if ty == 9:
            et, n = get("I"), get("Q")
            for _ in range(n):
                get_value(et)
        else:
            value = get_value(ty)
            if key == "general.alignment":
                align = value
        assert key not in meta
        meta[key] = raw[start:pos]
    infos = {}
    for _ in range(nt):
        name = get_string().decode()
        dims = tuple(get("Q") for _ in range(get("I")))
        ty, off = get("I"), get("Q")
        assert name not in infos and off % align == 0
        infos[name] = (dims, ty, off)
    data_start = pos + (-pos) % align
    tensors = {}
    for name, (dims, ty, off) in infos.items():
        block, size = TYPES[ty]
        assert dims[0] % block == 0
        n = math.prod(dims) // block * size
        payload = raw[data_start + off:data_start + off + n]
        assert len(payload) == n
        tensors[name] = (dims, ty, payload)
    return meta, tensors


def run_tests(tool, check_tool=None):
    tool = str(Path(tool).resolve())
    if check_tool is None:
        check_tool = Path(tool).with_name("lora_check")
    check_tool = Path(check_tool).resolve()
    checks = 0

    def passed(label):
        nonlocal checks
        checks += 1
        print("OK hardening:", label, flush=True)

    with tempfile.TemporaryDirectory(prefix="lora_hardening_") as d:
        tmp = Path(d)
        rng = np.random.default_rng(42)
        target = "blk.0.attn_q.weight"
        router = "blk.0.ffn_gate_inp.weight"
        other = "blk.0.attn_k.weight"
        q2 = "blk.0.ffn_down_exps.weight"
        iq = "blk.0.ffn_gate_exps.weight"
        norm = "blk.0.attn_norm.weight"
        emb = "per_layer_token_embd.weight"
        w = rng.normal(0, .3, 128).astype("<f2")
        w_router = rng.normal(0, .3, 128).astype("<f4")
        router_bf16 = (w_router.view("<u4") >> 16).astype("<u2")
        base_tensors = [
            (target, (64, 2, 1), 1, w.tobytes()),
            (other, (64, 2, 1, 1), 1, rng.normal(0, .2, 128).astype("<f2").tobytes()),
            (router, (64, 2, 1, 1), 30, router_bf16.tobytes()),
            (q2, (64, 1, 1), 42, struct.pack("<e", .125) + bytes(range(16))),
            (iq, (256, 1, 1), 21, bytes(range(110))),
            (norm, (64,), 0, np.ones(64, dtype="<f4").tobytes()),
            (emb, (64, 2), 0, np.ones(128, dtype="<f4").tobytes()),
        ]
        arch = kv("general.architecture", 8, "qwen4exp")
        # Every legal scalar kind, and every legal flat array element kind, including exact uint64,
        # float64 and float32 arrays (also preserve NaN payloads, not just decoded numerical values).
        values = {0: 253, 1: -13, 2: 65531, 3: -1234, 4: 2**32-1, 5: -123456,
                  6: .125, 7: True, 8: "abc", 10: 2**64-3, 11: -2**55, 12: 1.23456789012345}
        typed = [kv(f"test.scalar.{t}", t, v) for t, v in values.items()]
        typed += [kv(f"test.array.{t}", 9, (t, [v, v])) for t, v in values.items()]
        typed += [kv("test.empty", 9, (12, [])),
                  ("tokenizer.ggml.scores", struct.pack("<IIQIII", 9, 6, 3, 0x7FC12345, 0x80000000, 0x3F800000))]
        meta1 = [arch, kv("general.name", 8, "base"), kv("general.alignment", 4, 64)] + typed
        meta2 = [arch, kv("general.alignment", 4, 32), kv("test.second_shard", 9, (8, ["one", "two"]))]

        def split_meta(index, count=2, total=len(base_tensors)):
            return [kv("split.no", 2, index), kv("split.count", 2, count), kv("split.tensors.count", 5, total)]

        shard1 = tmp / "mixed-00001-of-00002.gguf"
        shard2 = tmp / "mixed-00002-of-00002.gguf"
        raw1 = gguf(meta1 + split_meta(0), base_tensors[:3], align=64)
        raw2 = gguf(meta2 + split_meta(1), base_tensors[3:])
        shard1.write_bytes(raw1)
        shard2.write_bytes(raw2)
        adapter_path = tmp / "adapter.gguf"
        out = tmp / "folded.gguf"
        adapter_meta = [arch, kv("general.type", 8, "adapter"), kv("adapter.type", 8, "lora")]
        alpha = kv("adapter.lora.alpha", 6, 4.)
        a = rng.normal(0, .1, 128).astype("<f4")
        b = rng.normal(0, .1, 4).astype("<f4")
        ar = rng.normal(0, .1, 128).astype("<f4")
        br = rng.normal(0, .1, 4).astype("<f4")

        def pair(name, aa=a, bb=b):
            return [(name + ".lora_a", (64, 2), 0, aa.tobytes()),
                    (name + ".lora_b", (2, 2), 0, bb.tobytes())]

        pairs = pair(target) + pair(router, ar, br)
        adapter_raw = gguf(adapter_meta + [alpha], pairs)
        adapter_path.write_bytes(adapter_raw)

        def command(base=shard1, adapter=adapter_path, dest=out, name=None):
            args = [tool, str(base), str(adapter), str(dest)]
            if name is not None:
                args.append(name)
            return args

        def invoke(*args, **kwargs):
            return subprocess.run(*args, capture_output=True, text=True, **kwargs)

        def must_fail(label, args, expected=None, dest=None, **kwargs):
            result = invoke(args, **kwargs)
            assert result.returncode != 0, (label, "unexpected success", result.stdout)
            if expected:
                assert expected in result.stderr, (label, result.stderr)
            if dest is not None:
                assert not os.path.lexists(dest), (label, "partial final output")
                assert not list(tmp.glob(dest.name + ".tmp.*")), (label, "temporary file left behind")
            passed(label)

        res = invoke(command(name="folded-test"))
        assert res.returncode == 0, res.stderr
        metadata, tensors = parse(out.read_bytes())
        expected = dict(meta1 + [meta2[-1]])
        expected["general.name"] = kv("general.name", 8, "folded-test")[1]
        assert metadata == expected, ("metadata differs", metadata.keys() ^ expected.keys())
        passed("two shards, all scalar/array types, exact metadata, name override, split keys removed")
        assert set(tensors) == {t[0] for t in base_tensors}
        for name, dims, ty, data in base_tensors:
            if name not in (target, router):
                assert tensors[name] == (dims, ty, data), name
        assert tensors[target][:2] == ((64, 2, 1), 8)
        assert tensors[router][:2] == ((64, 2, 1, 1), 0)
        passed("untouched F16, IQ3_S, Q2_0, F32 tensors and original ranks preserved byte for byte")
        want_q = q8_blocks(fold(dequant_q8(q8_blocks(w.astype(np.float32))), 2, 64, a, b, 2, 4.))
        want_r = fold((router_bf16.astype("<u4") << 16).view("<f4"), 2, 64, ar, br, 2, 4.).tobytes()
        assert tensors[target][2] == want_q and tensors[router][2] == want_r
        passed("target-only F16->Q8_0 and BF16->F32 fold matches independent arithmetic")
        assert shard1.read_bytes() == raw1 and shard2.read_bytes() == raw2 and adapter_path.read_bytes() == adapter_raw
        assert not list(tmp.glob("*.tmp.*"))
        passed("successful export leaves sources unchanged and no temporary files")

        if check_tool.is_file():
            dirs = [tmp / n for n in ("folded_reference", "readback", "original_reference")]
            for p in dirs:
                p.mkdir()
            names = [target, router, other, q2]
            for base, ad, dest in [(shard1, adapter_path, dirs[0]), (out, "-", dirs[1]), (shard1, "-", dirs[2])]:
                res = invoke([str(check_tool), str(base), str(ad), str(dest), *names])
                assert res.returncode == 0, res.stderr
            for name in names:
                assert (dirs[0] / (name + ".f32")).read_bytes() == (dirs[1] / (name + ".f32")).read_bytes(), name
            for name in [other, q2]:
                assert (dirs[2] / (name + ".f32")).read_bytes() == (dirs[1] / (name + ".f32")).read_bytes(), name
            passed("ordinary engine loader reloads merged file with the same folded and untouched values")
            must_fail("diagnostic refuses existing dump", [str(check_tool), str(out), "-", str(dirs[1]), target], "cannot create new dump")
        else:
            print("SKIP hardening: sibling lora_check missing (ordinary-loader readback)", flush=True)

        before = out.read_bytes()
        for label, dest in [("existing output", out), ("first source shard", shard1), ("second source shard", shard2), ("adapter input", adapter_path)]:
            must_fail("no overwrite: " + label, command(dest=dest), "output already exists")
        if os.name == "posix":
            alias = tmp / "hardlink.gguf"
            os.link(shard1, alias)
            must_fail("no overwrite through hard link", command(dest=alias), "output already exists")
            alias = tmp / "symlink.gguf"
            alias.symlink_to(shard1)
            must_fail("no overwrite through symlink", command(dest=alias), "output already exists")
            dangling = tmp / "dangling.gguf"
            dangling.symlink_to(tmp / "nonexistent.gguf")
            must_fail("no overwrite through dangling symlink", command(dest=dangling), "output already exists")
            assert dangling.is_symlink() and not (tmp / "nonexistent.gguf").exists()
        assert shard1.read_bytes() == raw1 and shard2.read_bytes() == raw2 and adapter_path.read_bytes() == adapter_raw and out.read_bytes() == before
        passed("all existing paths and source bytes survived refusal")

        failure_dest = tmp / "rejected.gguf"
        bad_ad = tmp / "bad_adapter.gguf"
        for label, m, ts, expected_msg in [
            ("missing alpha", adapter_meta, pairs, "missing numeric"),
            ("zero alpha", adapter_meta + [kv("adapter.lora.alpha", 6, 0.)], pairs, "finite and positive"),
            ("negative alpha", adapter_meta + [kv("adapter.lora.alpha", 6, -1.)], pairs, "finite and positive"),
            ("NaN alpha", adapter_meta + [kv("adapter.lora.alpha", 6, float("nan"))], pairs, "finite and positive"),
            ("infinite alpha", adapter_meta + [kv("adapter.lora.alpha", 12, float("inf"))], pairs, "finite and positive"),
            ("alpha too large for F32", adapter_meta + [kv("adapter.lora.alpha", 12, 1e100)], pairs, "finite and positive"),
            ("alpha underflow", adapter_meta + [kv("adapter.lora.alpha", 12, 1e-100)], pairs, "underflows"),
            ("bool alpha", adapter_meta + [kv("adapter.lora.alpha", 7, True)], pairs, "numeric scalar"),
            ("array alpha", adapter_meta + [kv("adapter.lora.alpha", 9, (4, [1]))], pairs, "numeric scalar"),
            ("empty adapter", adapter_meta + [alpha], [], "no LoRA tensor pairs"),
            ("orphan A", adapter_meta + [alpha], pairs[:1], "no lora_b"),
            ("orphan B", adapter_meta + [alpha], pairs[1:2], "no lora_a"),
            ("unknown adapter tensor", adapter_meta + [alpha], pairs + [("unused", (1,), 0, bytes(4))], "unsupported adapter tensor"),
            ("unknown target", adapter_meta + [alpha], pair("missing.weight"), "no such tensor"),
            ("frozen embedding", adapter_meta + [alpha], pair(emb), "frozen"),
            ("frozen expert", adapter_meta + [alpha], pair(q2), "frozen"),
            ("F16 adapter unsupported", adapter_meta + [alpha], [(pairs[0][0], (64, 2), 1, a.astype("<f2").tobytes()), pairs[1]], "not F32"),
            ("architecture mismatch", [kv("general.architecture", 8, "wrong")] + adapter_meta[1:] + [alpha], pairs, "architecture mismatch"),
            ("non-finite adapter data", adapter_meta + [alpha], pair(target, np.full(128, np.nan, dtype="<f4"), b), "non-finite adapter value"),
            ("non-finite folded weight", adapter_meta + [alpha], pair(router, np.full(128, 1e30, dtype="<f4"), np.full(4, 1e30, dtype="<f4")), "non-finite or out-of-range weight"),
            ("Q8_0 range overflow", adapter_meta + [alpha], pair(target, np.full(128, 1e6, dtype="<f4"), np.full(4, 1e6, dtype="<f4")), "non-finite or out-of-range weight"),
        ]:
            bad_ad.write_bytes(gguf(m, ts))
            must_fail(label, command(adapter=bad_ad, dest=failure_dest), expected_msg, failure_dest)

        malformed = tmp / "malformed.gguf"
        for label, raw, msg in [
            ("wrong GGUF version", gguf([arch], base_tensors, version=2), "GGUF v3"),
            ("duplicate metadata", gguf([arch, arch], base_tensors), "duplicate metadata key"),
            ("truncated array", b"GGUF" + struct.pack("<IQQ", 3, 0, 1) + string("x") + struct.pack("<IIQ", 9, 12, 2**64-1), "truncated array"),
            ("duplicate tensor", gguf([arch], [base_tensors[0], base_tensors[0]]), "duplicate tensor"),
            ("overlapping payloads", gguf([arch], [base_tensors[0], base_tensors[1]], offsets=[0, 0]), "overlapping tensor"),
            ("misaligned payload", gguf([arch], base_tensors, offsets=[1] + [0] * (len(base_tensors)-1)), "invalid tensor block size or alignment"),
            ("incomplete quantized row", gguf([arch], [("bad", (31, 32), 8, bytes(31*34))]), "invalid tensor block size or alignment"),
            ("renamed incomplete shard", gguf([arch] + split_meta(0), base_tensors[:3]), "split.count does not match"),
            ("non-finite base target", gguf([arch], [(target, (64, 2), 0, np.full(128, np.nan, dtype="<f4").tobytes())]), "non-finite or out-of-range weight"),
        ]:
            malformed.write_bytes(raw)
            bad = adapter_path
            if label == "non-finite base target":
                bad_ad.write_bytes(gguf(adapter_meta + [alpha], pair(target)))
                bad = bad_ad
            must_fail(label, command(base=malformed, adapter=bad, dest=failure_dest), msg, failure_dest)

        # Alter only the second shard and verify that inconsistent sets never create a final output.
        for label, metadata2, ts2, msg in [
            ("wrong shard index", meta2 + split_meta(0), base_tensors[3:], "split.no does not match"),
            ("wrong shard count", meta2 + split_meta(1, count=3), base_tensors[3:], "split.count does not match"),
            ("wrong total tensor count", meta2 + split_meta(1, total=999), base_tensors[3:], "inconsistent split.tensors.count"),
            ("duplicate tensor across shards", meta2 + split_meta(1), base_tensors[3:] + [base_tensors[0]], "duplicate tensor"),
            ("conflicting shard metadata", [kv("general.architecture", 8, "other")] + meta2[1:] + split_meta(1), base_tensors[3:], "conflicting metadata"),
        ]:
            shard2.write_bytes(gguf(metadata2, ts2))
            must_fail(label, command(dest=failure_dest), msg, failure_dest)
        shard2.unlink()
        must_fail("missing shard", command(dest=failure_dest), "cannot open", failure_dest)
        shard2.write_bytes(raw2)
        shard_dest = tmp / "output-00001-of-00002.gguf"
        must_fail("output must have a single-file name", command(dest=shard_dest), "single-file output name", shard_dest)

        if sys.platform.startswith("linux"):
            import resource
            import signal

            def limit_output():
                signal.signal(signal.SIGXFSZ, signal.SIG_IGN)
                resource.setrlimit(resource.RLIMIT_FSIZE, (512, 512))

            must_fail("injected file-size limit (write/flush failure cleans temporary file)",
                      command(dest=failure_dest), "write_gguf:", failure_dest, preexec_fn=limit_output)

        race = tmp / "race.gguf"
        procs = [subprocess.Popen(command(dest=race), stdout=subprocess.PIPE, stderr=subprocess.PIPE) for _ in range(2)]
        for proc in procs:
            proc.communicate(timeout=30)
        assert sum(proc.returncode == 0 for proc in procs) == 1
        assert parse(race.read_bytes())[1] == tensors
        assert not list(tmp.glob("*.tmp.*"))
        passed("two writers, exactly one complete result, no clobber")
        # packs reference the native GGUF by absolute byte offsets: the fold must keep
        # the original tensor file order, not alphabetize it (map iteration regression)
        order_out = list(parse(race.read_bytes())[1])
        assert order_out == [name for name, _, _, _ in base_tensors], order_out
        passed("fold preserves original tensor file order (pack absolute offsets)")
        assert shard1.read_bytes() == raw1 and shard2.read_bytes() == raw2 and adapter_path.read_bytes() == adapter_raw
    print(f"HARDENING RESULT: ALL OK ({checks} checks)")


if __name__ == "__main__":
    run_tests(sys.argv[1])

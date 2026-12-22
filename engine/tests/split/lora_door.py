# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy"]
# ///
"""lora_door.py: the registered adapter's door (the engine's --lora flag) against the eager door.

GgufFile::set_lora_adapter registers the adapter process-wide; every GgufFile opened afterwards
folds it at open and re-lays the directory out (every span grows to the folded geometry, the
file's real offsets go to the reader's side map).  lora_reader_test grew the matching modes:
--lora (register, open, dump), --spans (native_dense's directory checks over the opened
directory), --twice (the double-apply guard).

What is proven here, at the CPU level of the engine's start path:
  1. the registered door's dump equals the eager door's dump, byte for byte (same fold, same
     bytes - the Q4_K -> Q8_0 target is DENSE, 288 B of source become 544 B of fold);
  2. --spans passes over the re-laid-out directory: native_dense's span checks (sorted offsets,
     no duplicates, every tensor's block-geometry bytes inside its gap and the payload) hold with
     the folded geometry - the integration risk Task 3's re-review raised, closed without a
     native_dense change;
  3. --twice: the second apply_lora is refused, both eager+eager and registered+explicit;
  4. the refusals through the door: a wrong-architecture adapter and a frozen-tensor adapter die
     loud at the open (exit 1, the message undiluted);
  5. a file carrying none of the adapter's tensors is left alone (the skip rule: the PLE table,
     the control vectors, a shard without the named tensors - dump equals the unfolded dump);
  6. the flag-off probe: --dump keeps the original directory types (the battery's dump-hash gate
     is the full byte-identity proof; this is the manifest side of it);
  7. the structural arch guard: a foreign-architecture file (hy4flash's model files, say) is
     skipped by the hook by construction - no fold, no re-layout, fold count zero - not by the
     fold whitelist's tensor names happening not to match;
  8. the fold counter: the matching file counts its folds, the no-overlap file counts zero - the
     engine's start path aborts on a zero count (an adapter fitting no opened file would run the
     base model silently).

usage: python lora_door.py <path-to-lora_reader_test>
"""
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

from lora_synth import gguf_bytes, q8_blocks, GG_STRING, GG_F32

reader = str(Path(sys.argv[1]).resolve())
rng = np.random.default_rng(20261222)

ALPHA = 4.0
FAILURES = []


def check(name, ok, detail=""):
    print(f"{'ok  ' if ok else 'FAIL'} {name}" + (f" - {detail}" if detail else ""))
    if not ok:
        FAILURES.append(name)


def rb(n):
    return bytes(rng.integers(0, 256, n, dtype=np.uint8))


def run(*args):
    p = subprocess.run([reader, *args], capture_output=True, text=True)
    return p.returncode, p.stdout, p.stderr


def fold_count(err):
    for line in err.splitlines():
        if "fold count" in line:
            return int(line.split()[-1])
    return -1


def build_fixtures(d: Path):
    """base.gguf: one dense Q4_K target, a Q8_0 neighbour, an IQ3_S marker, an F32 float-side
    target and the frozen token embedding.  adapter.gguf: the attn_q and ssm_alpha pairs.
    The frozen adapter names token_embd; the wrong-arch adapter is the good one under qwen4exp."""
    a1 = rng.normal(0, .1, 256 * 8).astype("<f4")
    b1 = rng.normal(0, .1, 8 * 2).astype("<f4")
    a2 = rng.normal(0, .1, 256 * 8).astype("<f4")
    b2 = rng.normal(0, .1, 8 * 1).astype("<f4")
    ta = rng.normal(0, .1, 32 * 4).astype("<f4")
    tb = rng.normal(0, .1, 4 * 8).astype("<f4")
    base_kvs = [("general.architecture", GG_STRING, "qwen35moe"), ("general.alignment", 4, 32)]
    tensors = [
        ("blk.0.attn_q.weight", [256, 2], 12, bytes(288)),            # Q4_K, dense fold source
        ("blk.0.attn_k.weight", [256, 2], 8, q8_blocks(rng.normal(0, .1, 512).astype("<f4"))),
        ("blk.0.smooth_marker.weight", [256, 2], 21, rb(220)),        # IQ3_S: mixed-quant marker
        ("blk.0.ssm_alpha.weight", [256, 1], 0, rng.normal(0, .1, 256).astype("<f4").tobytes()),
        ("token_embd.weight", [32, 8], 8, q8_blocks(rng.normal(0, .1, 256).astype("<f4"))),
    ]
    (d / "base.gguf").write_bytes(gguf_bytes(base_kvs, tensors))
    # A shard carrying none of the adapter's tensors: the skip rule's fixture (the Q8_0 neighbour
    # and the frozen embedding - neither is named by the adapter).
    (d / "base2.gguf").write_bytes(
        gguf_bytes(base_kvs, [tensors[1], tensors[4]]))
    # A foreign-architecture file carrying the same tensors: the structural guard's fixture.
    (d / "base_hy4.gguf").write_bytes(
        gguf_bytes([("general.architecture", GG_STRING, "hy4"), ("general.alignment", 4, 32)], tensors))
    # A file WITHOUT general.architecture: the guard's inheritance case (a split model's later
    # shards declare split.count only) - the adapter's architecture carries the fold.
    (d / "base_noarch.gguf").write_bytes(gguf_bytes([], tensors))

    def adapter_kvs(arch="qwen35moe"):
        return [("general.architecture", GG_STRING, arch), ("general.type", GG_STRING, "adapter"),
                ("adapter.type", GG_STRING, "lora"), ("adapter.name", GG_STRING, "door"),
                ("adapter.lora.alpha", GG_F32, ALPHA)]

    pair_q = [("blk.0.attn_q.weight.lora_a", [256, 8], 0, a1.tobytes()),
              ("blk.0.attn_q.weight.lora_b", [8, 2], 0, b1.tobytes())]
    pair_s = [("blk.0.ssm_alpha.weight.lora_a", [256, 8], 0, a2.tobytes()),
              ("blk.0.ssm_alpha.weight.lora_b", [8, 1], 0, b2.tobytes())]
    pair_t = [("token_embd.weight.lora_a", [32, 4], 0, ta.tobytes()),
              ("token_embd.weight.lora_b", [4, 8], 0, tb.tobytes())]
    (d / "adapter.gguf").write_bytes(gguf_bytes(adapter_kvs(), pair_q + pair_s))
    (d / "adapter_frozen.gguf").write_bytes(gguf_bytes(adapter_kvs(), pair_t))
    (d / "adapter_wrongarch.gguf").write_bytes(gguf_bytes(adapter_kvs("qwen4exp"), pair_q + pair_s))
    return d


with tempfile.TemporaryDirectory() as td:
    d = build_fixtures(Path(td))
    base, adapter = str(d / "base.gguf"), str(d / "adapter.gguf")

    # 1. the registered door's dump equals the eager door's dump, byte for byte.
    rc_e, _, _ = run(base, adapter, str(d / "dump_eager"))
    rc_d, _, _ = run("--lora", adapter, base, str(d / "dump_door"))
    check("eager door exits 0", rc_e == 0)
    check("registered door exits 0", rc_d == 0)
    if rc_e == 0 and rc_d == 0:
        eager = (d / "dump_eager").read_bytes()
        door = (d / "dump_door").read_bytes()
        check("door dump == eager dump", eager == door,
              f"{len(eager)} vs {len(door)} bytes")

    # 2. native_dense's span checks hold over the re-laid-out directory (and over the file's own).
    rc, out, err = run("--spans", base)
    check("spans: file's own directory", rc == 0 and "spans: OK" in out, (err or out).strip())
    rc, out, err = run("--spans", base, adapter)
    check("spans: re-laid-out directory", rc == 0 and "spans: OK" in out, (err or out).strip())

    # 3. the double-apply guard: eager+eager and registered+explicit are both refused.
    rc, out, err = run("--twice", base, adapter)
    check("twice: guard refuses", rc == 0 and "refused" in err, (err or out).strip())

    # 4. the refusals through the door: loud at the open, exit 1, message undiluted.
    rc, out, err = run("--lora", str(d / "adapter_wrongarch.gguf"), base, str(d / "dump_wa"))
    check("door refuses wrong arch", rc == 1 and "architecture mismatch" in err, err.strip())
    rc, out, err = run("--lora", str(d / "adapter_frozen.gguf"), base, str(d / "dump_fr"))
    check("door refuses frozen tensor", rc == 1 and "frozen" in err, err.strip())

    # 5. the skip rule: a file carrying none of the adapter's tensors is left alone.
    base2 = str(d / "base2.gguf")
    rc, out, err = run("--lora", adapter, base2, str(d / "dump_skip"))
    check("skip rule: no-overlap file opens", rc == 0, err.strip())
    if rc == 0:
        rc_u, _, _ = run("--dump", base2, str(d / "dump_unfolded"))
        check("skip rule: dump == unfolded dump",
              rc_u == 0 and (d / "dump_skip").read_bytes() == (d / "dump_unfolded").read_bytes())

    # 6. the flag-off probe: the manifest keeps the original types.
    rc, _, _ = run("--dump", base, str(d / "dump_off"))
    head = (d / "dump_off").read_bytes().split(b"\n", 1)[0].decode() if rc == 0 else ""
    check("flag off: original directory types", rc == 0 and head.startswith("blk.0.attn_q.weight 12 "),
          head)

    # 7. the structural arch guard: a foreign-architecture file is skipped by construction.
    base_hy4 = str(d / "base_hy4.gguf")
    rc, out, err = run("--lora", adapter, base_hy4, str(d / "dump_hy4"))
    rc_u, _, _ = run("--dump", base_hy4, str(d / "dump_hy4_off"))
    check("guard: foreign arch skipped",
          rc == 0 and rc_u == 0 and (d / "dump_hy4").read_bytes() == (d / "dump_hy4_off").read_bytes()
          and fold_count(err) == 0,
          f"fold count {fold_count(err)}")

    # 8. the fold counter: the matching file counts its folds, the no-overlap file counts zero.
    rc, out, err = run("--lora", adapter, base, str(d / "dump_c1"))
    check("counter: matching file folds", rc == 0 and fold_count(err) == 2, f"fold count {fold_count(err)}")
    rc, out, err = run("--lora", adapter, base2, str(d / "dump_c2"))
    check("counter: no-overlap file counts zero", rc == 0 and fold_count(err) == 0,
          f"fold count {fold_count(err)}")

    # 9. the guard's inheritance: an arch-less file folds under the adapter's architecture -
    #    the dump equals the matching file's, not the unfolded one.
    rc, out, err = run("--lora", adapter, str(d / "base_noarch.gguf"), str(d / "dump_na"))
    check("guard: arch-less file inherits adapter arch",
          rc == 0 and fold_count(err) == 2 and (d / "dump_na").read_bytes() == (d / "dump_door").read_bytes(),
          f"fold count {fold_count(err)}")

print()
if FAILURES:
    print("LORA DOOR RESULT: FAIL: " + ", ".join(FAILURES))
    sys.exit(1)
print("LORA DOOR RESULT: ALL OK")

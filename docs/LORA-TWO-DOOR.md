# LoRA, two doors

One fold implementation, two entry points. Both fold a llama.cpp LoRA adapter
(`.gguf`, `general.type=adapter`) into native STRATA GGUF weights:

```text
W_new = W_base + (alpha / rank) * B * A      (FP32, then back to the storage format)
```

The shared implementation is `engine/include/strata/artifact/lora_fold.hpp`
(`strata::lora::validate_adapter` / `strata::lora::fold_tensor`).

## Door 1 — offline fold (split engine)

`lora_gguf_patch` folds the adapter into a **new model file**:

```bash
./engine/build-tools/lora_gguf_patch base-00001-of-00002.gguf adapter.gguf new-model.gguf "new-model"
# --normal variant: fold the tensor as stored (normal-engine fold shape)
```

`Gguf::apply_lora()` (split engine) runs the shared helper, keeps untouched
tensor bytes, and publishes atomically. The result loads with zero engine
changes.

## Door 2 — load-time fold (normal engine reader)

`strata generate --lora adapter.gguf <model args...>` folds **at file open**,
before the native upload:

- the flag registers the adapter once (`GgufFile::set_lora_adapter`),
- every `GgufFile::open()` afterwards folds it (`GgufFile::apply_lora`),
- the directory is re-laid out for the folded geometry; raw byte readers use
  `real_offset()`,
- a probe open at the flag turns a defective adapter into a loud early error,
- a fold counter aborts (exit 1) if the adapter matches no opened file.

**Default off, no hot-path changes:** the fold is one load-time step per
opened file. Decoding runs on already-uploaded weights as before; no kernel,
prefill or decode-loop change.

## Rules and errors (both doors)

Frozen tensors, refused loudly: `token_embd.weight`,
`per_layer_token_embd.weight`, `output.weight`, any `*_exps.weight`.

Loud abort, never a silent skip: non-F32 adapter tensor, `lora_a` without
`lora_b`, alpha non-numeric / `<= 0` / underflow, architecture mismatch
(structural guard: `qwen35moe` / `qwen4exp` only), freeze violation. Every
fold is staged and committed only when all of them succeed — no partial fold.

## Tests — `engine/tests/split/run_lora_cpu.sh` (all CPU)

| Suite | Result |
|---|---|
| `gguf_reader_test` (pre-existing reader unit) | all passed |
| `lora_fold_test` (shared helper unit) | passed |
| `lora_synth` | ALL OK |
| `lora_roundtrip` | ALL OK |
| `lora_hardening` | ALL OK (54 checks) |
| `lora_normal` (9 source types × 2 archs vs offline fold, byte-identical) | ALL OK (21 checks) |
| `lora_door` (flag door vs eager fold 2796 == 2796 bytes, arch guard, fold counter, double-apply guard) | ALL OK (14 checks) |

Regression gates: flag off = byte-identical reader (dump hash + stdout diff
empty); door == eager fold byte-identical.

## Diff statistics

Both statistics are measured at lane commit `3f624134a`, i.e. excluding the
documentation commit itself.

Whole lane vs `origin/main` (`git diff --stat origin/main 3f624134a`) — includes
the pre-existing split-engine line on the lane's base (not part of this work):

```text
 43 files changed, 11854 insertions(+), 110 deletions(-)
```

LoRA-only range (`git diff --stat 994c605bc..3f624134a`, lane base = merge of
upstream main):

```text
 17 files changed, 1809 insertions(+), 131 deletions(-)
```

9 of the 17 files are tests or tooling, 2 are two-line load-time offset
accessor fixes; the remaining 6 are the fold, both doors and the flag
plumbing. No CUDA file and no compute-kernel change in the range (the one
file under `kernels/` is the two-line load-time accessor fix in `ngram.cpp`).

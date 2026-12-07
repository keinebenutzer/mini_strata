# MiniCPM5 native b2: source installation

MiniCPM5 has two independent engine choices in the existing source setup:

1. Mini-Strata Native Engine (b2, compiled locally)
2. llama.cpp Engine (existing downloaded component)

Both use the same pinned model and optional DSpark GGUF files, with the existing
SHA-256 checks and tokenizer extraction. The setup writes separate run configs
and start scripts. No additional Python environment or performance profile format
is introduced. Existing unattended llama.cpp installs keep their previous names
and engine unless an engine is explicitly requested.

## Install

From the repository root, use the normal setup entry point:

```sh
STRATA_UV=1 ./setup.sh --setup --family minicpm5
```

For an explicit, unattended native installation (without starting inference):

```sh
STRATA_UV=1 ./setup.sh --setup --family minicpm5 --model Q4_K_M \
  --minicpm-engine native --drafter dspark --context 65536 --no-start --yes
```

For the alternative engine with the same model and context:

```sh
STRATA_UV=1 ./setup.sh --setup --family minicpm5 --model Q4_K_M \
  --minicpm-engine llamacpp --drafter dspark --context 65536 --no-start --yes
```

Use `--drafter off` for target-only operation, `--gpu N` to select a GPU,
`--cuda 12` if required by the local toolchain, and `--gguf-dir /path/to/models`
for already downloaded official GGUF files. The existing model download folder
and CUDA toolchain discovery rules apply. Omit `--context` to select the context
interactively (8K default). Native setup also accepts `--kv fp16`.

## Files

- `terminal/engine/strata-minicpm`: locally built native executable.
- `terminal/engine/strata-minicpm.BUILD.json`: native build metadata, independent
  of the main engine's build stamp.
- `terminal/strata-minicpm5-q4_k_m-native.json` and
  `terminal/run-minicpm5-q4_k_m-native.sh`.
- `terminal/strata-minicpm5-q4_k_m-llamacpp.json` and
  `terminal/run-minicpm5-q4_k_m-llamacpp.sh`.

These are the names for explicit installs in the standard source layout; custom
installation/data directories follow the existing setup conventions. The two
configs may use different ports (`--port N`) but simultaneous inference requires
sufficient VRAM. A second config does not imply a second model download.

The native CMake target retains the name `strata-minicpm5` for compatibility with
existing developer builds. The installed binary reports `strata-minicpm b2`.
Rerun the explicit native setup after updating the source to rebuild it; the
existing component updater is not a native MiniCPM5 compiler.

## Scope and defaults

This b2 integration provides Linux x86-64 source builds for NVIDIA CUDA GPUs
(sm_75 and newer), one GPU, one inference slot, text only. Stage 9 was tested on
sm_86 with Q4_K_M. Other GPU generations and model quantizations still need
real-device validation. The native engine sizes the expert cache after required
weights, KV buffers and workspaces, using detected GPU memory and a reserve.
CPU threads follow the existing core detection. These are starting defaults,
not measured optimal parameters. No machine-specific tuning is included.

The existing run-config `args`, `user_args` and `args_written` mechanism remains
in use. The native engine uses batch verification, prefix reuse and GPU greedy
by default. Audit mode remains available for diagnostics. Keep the two engines'
settings distinct when comparing their outputs and performance.

## Regression tests

```sh
cd terminal
uv run python tools/test_setup_minicpm5.py
uv run python tools/test_minicpm5_stage6_tokenizer.py
```

The setup regression tests mock downloads and builds, testing the installation
contract without downloading a model or needing a GPU. A real CUDA build and
model smoke test are required before distributing a compiled native binary.

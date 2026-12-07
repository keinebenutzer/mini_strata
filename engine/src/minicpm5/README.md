# MiniCPM5 native CPU/CUDA with DSpark (stage 2 experimental)

Independent native MiniCPM5 GGUF execution target for Mini-Strata v0.2.28,
engine 0.1.75.0. Requires the stage-1 patch. It has no llama.cpp runtime
or ggml dependency. The existing production dispatcher and Qwen/Inkling
backends are untouched. This is a bring-up backend, not a finished production
performance port or server.

## Build and validate

CPU oracle (old commands remain valid):

```sh
cmake -S engine/src/minicpm5 -B build-minicpm5 -DCMAKE_BUILD_TYPE=Release
cmake --build build-minicpm5 --target strata-minicpm5 --parallel 8
ctest --test-dir build-minicpm5 --output-on-failure
```

Standalone CUDA build, for an RTX A2000/A4000 (sm_86). Set compiler/toolkit
paths if CUDA is not on PATH. The SIMD CPU path uses Strata's own quant
layer and runtime ISA dispatch. Enable the actual device tests deliberately:

```sh
cmake -S engine/src/minicpm5 -B build-minicpm5-cuda \
    -DCMAKE_BUILD_TYPE=Release \
    -DSTRATA_MCP5_CUDA=ON \
    -DSTRATA_MCP5_NATIVE_CPU=ON \
    -DSTRATA_MCP5_GPU_TESTS=ON \
    -DCMAKE_CUDA_ARCHITECTURES=86
cmake --build build-minicpm5-cuda --target strata-minicpm5 minicpm5_cuda_kernel_test --parallel 8
ctest --test-dir build-minicpm5-cuda --output-on-failure
```

For an integrated engine build enable `STRATA_BUILD_MINICPM5=ON` and
`STRATA_ENABLE_CUDA=ON`. The optional `STRATA_MCP5_STRATA_MMVQ=ON` links
Strata's existing CUDA MMVQ kernels; select them at runtime using `--mmvq 1`.
Without that option, the standalone CUDA code uses the new shape-independent
quantized-weight / F32-activation kernels. The integrated MMVQ mode is an
additional optimization path, not required for initial parity testing.

## Model and draft

```sh
MAIN=/path/to/MiniCPM5-15B-A2.5B-Q4_K_M.gguf
DRAFT=/path/to/MiniCPM5-15B-A2.5B-DSpark-Q4_K_M.gguf
EXE=./build-minicpm5-cuda/strata-minicpm5
$EXE info "$MAIN"
$EXE draft-info "$MAIN" "$DRAFT"
```

The supported draft contract is the full-vocabulary anchor-first variant:
`general.architecture=dflash`, common feature fusion (`fc.weight`, encoder
RMS), no recurrent Markov context, five target **layer inputs** (actual
MiniCPM5 file: 2,8,14,20,26), per-head Q/K norm, noncausal attention over the
noise block plus committed prefix, shared target embedding and LM head,
Markov rows and optional confidence projection. Draft block width is loaded
from the file. The actual draft is 5 layers, block size 7, Markov rank 256.
Unsupported DFlash2, per-layer context mixing, separate vocab/head variants
are rejected where recognized. The existing GGUF reader retains only a
prefix of large string arrays, so the vocab check is size + sampled prefix,
not full tokenizer equality. Use the matched published model and draft.

### First parity run (F32 KV, no expert cache, exact-weight CPU path)

```sh
$EXE run "$MAIN" --tokens 0,5,7,11127,45050,1307 --gen 8 --ctx 128 \
    --backend cuda --threads 8 --prefill-batch 2 \
    --kv f32 --expert-cache-mib 0 --cpu-fast 0 --draft "$DRAFT" \
    --draft-max 2 --draft-p-min 0 --trace-draft 1
```

Remove `--draft`, `--draft-max`, `--draft-p-min`, `--trace-draft` for a
non-speculative comparison. `--backend reference` without a draft retains
the stage-1 serial CPU oracle. `--backend cpu` uses the new layer-major
batched forward with FP32 KV; `--backend cpu-fast` uses SIMD K-quant dots
when built with `STRATA_MCP5_NATIVE_CPU=ON`.

### Initial low-VRAM hybrid run

```sh
$EXE run "$MAIN" --tokens 0,5,7,11127,45050,1307 --gen 32 --ctx 8096 \
    --backend cuda --threads 8 --prefill-batch 8 \
    --kv q4_0 --expert-cache-mib 1880 --vram-headroom-mib 192 \
    --cpu-fast 1 --draft "$DRAFT" --draft-max 2 --draft-p-min 0
```

This is a token-ID CLI with greedy sampling only. No tokenizer/chat/server
protocol is implemented yet. `--logits-out FILE` writes the final prompt
position's float32 logits and refuses to overwrite an existing readable
file. `--trace-draft 1` prints proposed IDs and accepted prefix lengths.
`draft_proposed`, `draft_accepted`, `draft_acceptance`, `draft_seconds`,
`verify_seconds`, `inject_seconds` and expert residency/hit counters are
reported. The target verification processes anchor + proposed tokens in one
layer-major batch (up to eight rows). Rejected suffixes are hidden by the
logical KV position and overwritten on the next step. Only committed features
are injected into the draft KV. CPU and CUDA contexts keep the draft and
main caches separate.

## CUDA and hybrid behavior

- Permanent quantized matrices resident on GPU, except row-lookup embeddings
  and Markov W1 read from the mapped host file. Q4_K / Q5_K / Q6_K / F32 /
  FP16 / BF16 / Q4_0 / Q8_0 are handled without expanding full weights.
- The expert budget is an upper bound after GPU KV/workspace and permanent
  allocations. It is split into whole-expert slots per layer. Prompt routing
  admits expert gate/up/down triples into the per-layer slots, then the cache
  is frozen for decode. Actual residency can be below the budget. Decode
  misses stay on CPU, with SIMD quantized dot kernels if enabled. No dynamic
  eviction, streaming misses, or overlapping CPU/GPU expert workers yet.
- GPU KV supports F32, FP16, and ordinary unrotated Q4_0. The latter is not
  identical to llama.cpp's rotated KV arithmetic. GPU score workspace is
  sized for eight rows per cache and the selected context. Reserve is
  enforced using cudaMemGetInfo before allocating. Use a smaller cache or
  context if mandatory weights and workspaces cannot fit.
- Attention and matrix operations run on the GPU. RMSNorm, RoPE, routing,
  residuals, activation functions, and orchestration are still host-side.
  Matrix calls and KV writes synchronize explicitly. No CUDA graph capture,
  fused full-device forward, persistent workers, or throughput claim yet.
  A subsequent optimization should eliminate the per-matrix host round trips.
- Greedy verification is exact with respect to the target logits used for
  verification; cross-backend numerical parity is not guaranteed. GPU FP32
  reductions and SIMD activation quantization can differ from the scalar
  reference, especially when top logits are nearly tied.

## Validation

CPU tests compare the old and new batch forward against an independent tiny
Python model. Synthetic DSpark fixtures exercise all/partial/no acceptance,
rollback, EOS, confidence pruning, context bounds, malformed GGUF, mixed
K-quant tensors, and the optional native CPU path. The actual main/draft
metadata dumps were also recreated as sparse zero-payload GGUFs and passed
loader validation; this tests shapes, quantization and mapped bounds, not
real model inference. CPU builds and tests pass in the development sandbox.
CUDA tests are provided but require a local CUDA compiler and NVIDIA GPU;
they have not been built or executed in the development sandbox. Do not treat
this patch as a validated 41 t/s implementation. The actual full model and
draft must be tested on hardware and compared with the known llama.cpp run.

Architecture references (MIT implementation in llama.cpp):
- https://github.com/ggml-org/llama.cpp/blob/master/src/models/minicpm5-moe.cpp
- https://github.com/ggml-org/llama.cpp/blob/master/src/models/dflash.cpp
- https://github.com/ggml-org/llama.cpp/blob/master/common/speculative.cpp
- https://github.com/OpenBMB/MiniCPM/blob/main/docs/deployment/minicpm5-15b-a2.5b/llama_cpp.md

## Stage 3: opt-in performance path

Apply this incrementally after Stage 1, Stage 2 and its CMake language-enable
fix. No other model engine or server protocol is changed. `--perf 0` (default)
retains the Stage-2 synchronous GPU/reference arithmetic. `--perf 1` enables:

* A persistent CPU worker pool across routed expert groups, with independent
  CPU and GPU jobs from the same layer in flight concurrently. The final
  weighted reduction still follows the original router rank order. Cache
  admissions remain on the inference thread, and decode misses stay on CPU.
* Optional Strata four-row SIMD dots for Q4_K/Q5_K/Q6_K CPU experts, selected
  by the existing ISA/arith dispatcher. Single-row fallback remains available.
* Persistent pinned staging, batched Q/K/V projections for DSpark, fused
  GPU-resident gate/up/SwiGLU/down FFNs, and a complete device target-attention
  block (Q/K/V/gate, RoPE, cache store, causal GQA, gate, output projection).
  Residuals, RMSNorm, routing, feature collection and logits/greedy selection
  still return to the host between blocks. No CUDA Graph capture yet.
* `--expert-workers N`: override the persistent worker count (0 = automatic,
  max(1, threads-1)). Applies only to `--perf 1`.
* `--warp-gemv 1`: optional four output rows per CUDA block for FP32 dots.
  Changes reduction order, not the quantized weight values.
* `--kquant-gemv 1`: optional standalone Q4_K/Q5_K/Q6_K integer-dot kernel.
  It uses DP4A on sm_61+, with 32-value Q8 activation blocks (FP32 scales),
  and reuses a quantized activation across projections sharing the same input.
  This is **not** FP32 arithmetic and is **not** native Strata MMVQ. It can
  change logits, greedy choices and DSpark acceptance. It is mutually exclusive
  with `--mmvq 1` (the existing full-engine MMVQ build option). Other tensor types
  use FP32 GEMV. Leave both optional GEMV switches at zero for the first parity
  run. The performance path itself also changes some floating-point operations
  (device RoPE and activation functions); exact bitwise equality is not claimed.

For the previously validated FP32 test, use `--perf 1 --warp-gemv 0
--kquant-gemv 0 --kv f32 --cpu-fast 0 --expert-cache-mib 0`. Compare against
Stage 2 and the CPU oracle. Then keep context, prompt, generation limit,
expert budget and CPU-fast setting fixed and change only the performance and
GEMV switches. Use the same backend without speculative generation to check
its own greedy token sequence if the approximate arithmetic changes output.

New diagnostics after prefill (reset when expert cache is frozen):

* `perf_expert_layers`, `perf_gpu_jobs`, `perf_cpu_jobs`: decode expert groups.
* `perf_expert_wall_seconds`: sum of per-layer concurrent expert section wall
  times (including gathering outputs); `perf_cpu_completion_seconds` and
  `perf_gpu_completion_seconds`: sum of elapsed times to completion of each
  side, measured from submission. They overlap; do not sum them as total time.
* `perf_matrix_waits`: explicit matrix-path stream waits, not every CUDA API
  synchronization. `perf_projection_groups`, `perf_fused_ffns`,
  `perf_device_attention`: optimized decode blocks executed.

Tests: `minicpm5_expert_workers` (persistent scheduling and exception propagation),
CPU reference/DSpark regression, GPU reference with all-CPU, all-GPU and mixed
expert placement, GPU DSpark acceptance/rejection/EOS/rollback tests, and
CUDA kernel parity including warp GEMV, integer GEMV against independently
quantized CPU activations, RoPE, SwiGLU, gate and KV. Include
`minicpm5_worker_test` when building only selected targets for CTest.
Actual CUDA compiler/device testing and real-model performance are required
on a CUDA machine. Host-only tests cannot validate kernel scheduling or speed.

## Stage 4: grouped resident experts and fused attention-to-router path

This incremental patch requires Stage 3 (including the Stage 2 CMake fix).
The default remains `--stage4 0` for A/B testing. Enable with `--perf 1 --stage4 1`.
The target MoE layer performs both RMS normalizations, attention and its residual
on the device, followed by router projection, before the single host rendezvous
for expert selection. The host still performs top-k routing, expert reduction,
final residual, feature collection and token selection. The dense first layer
retains the Stage 3 path. CUDA Graphs and a fully GPU-resident forward are not
implemented here.

For `--warp-gemv 0 --kquant-gemv 0 --mmvq 0`, all resident routed experts and the
shared FFN use a grouped CUDA GEMV: packed input transfer, grouped gate/up launch,
SwiGLU, grouped down launch, packed output transfer. Each descriptor preserves
its own weight format and token count. The independent CPU misses run in the
persistent worker pool while the GPU runs these groups. With alternative GEMV
modes enabled, Stage 4 still fuses attention-to-router and schedules the shared
expert during the routed expert phase, but uses the existing per-expert GEMVs.
The shared expert is excluded from routed hit/miss counters.

`--cpu-x4 1` is the unchanged Stage 3 policy. `--cpu-x4 0` uses the ordinary
one-row native dot kernels, and `--cpu-x4 -1` uses the upstream Strata policy:
4-row kernels only when at least two tokens share the expert. This option
matters only for native CPU K-quant workers. It is not a KV or weight
quantization change. Try it separately after measuring Stage 4 with x4=1.

The new diagnostic fields are `stage4_fused_layers`, `stage4_grouped_rounds`,
`stage4_shared_overlap` (number of shared FFNs scheduled with the routed
expert phase, not a measured overlap duration), and `stage4_device_scratch_mib`.
Compare `perf_matrix_waits` and verify milliseconds per target_forward_row
as well as overall throughput. Real-device tests cover heterogeneous grouped
GEMVs, RMSNorm, residual addition, mixed CPU/GPU experts and DSpark rollback.
The Stage 3 fallback remains available without rebuilding.

## Stage 6: resident native server

Stage 6 adds `--serve --native MODEL` and the existing Strata line protocol.
It is additive: `run` and all Stage-5 CUDA kernels remain available. Native
stdout is reserved for INFO, READY, RESUME, PP, T, DONE, ERR and RESET replies;
performance logs stay on stderr. Example:

```sh
printf 'GEN 8 0,5,7,11127,45050,1307\nGEN 8 0,5,7,11127,45050,1307\nQUIT\n' | \
  "$EXE" --serve --native "$MAIN" --backend cpu --ctx 128 --draft "$DRAFT"
```

A single committed target/draft KV prefix survives requests. The common token
prefix (except the final prompt token, needed for fresh logits) is reused;
changed suffixes overwrite old KV cells. Model, frozen expert cache, and graph
buffers are not recreated. STOP is observed at forward boundaries and hold=N:ID
implements the frontend's reasoning-budget handoff. Non-neutral sampling uses
ordinary target decoding; DSpark is enabled only for neutral greedy sampling.
Unknown GEN options are rejected, not silently ignored. Disk session save,
multiple concurrent inference slots, logprobs, and logit-bias are not supported.
The expert placement is frozen from the first complete prompt; it is not an
adaptive cross-conversation cache. Use an actual representative prompt first.

From the repository root, prepare a new run profile (the tool never overwrites
an existing profile):

```sh
python terminal/tools/minicpm5_stage6.py --exe build-minicpm5-stage5/src/minicpm5/strata-minicpm5 \
  --model "$MAIN" --draft "$DRAFT" --out minicpm5-stage6-profile
cd terminal
STRATA_KEEP_LEFTOVERS=1 python -m serve.server --engine strata \
  --config ../minicpm5-stage6-profile/strata-minicpm5.json --host 127.0.0.1 --port 11436
```

The Python runtime needs the existing Strata dependencies. This uses the
original GGUF chat template, the MiniCPM5-specific sequential BPE split,
GGUF BOS and EOS metadata, and the existing OpenAI frontend. First test
`/v1/chat/completions` with temperature=0 and stream=false, then stream=true
and a repeated/extended prompt. Check `RESUME`/`DONE` and engine.log.
No new MMQ prefill or device-resident DSpark features are introduced in this
patch. Test actual GPU execution and official tokenizer ID parity separately.

## Stage 7: native tensor cores, greedy heads, calibration and comparison

Requires the same integrated CUDA build as stage 5. All new execution options
are opt-in; existing stage-6 profiles retain their behavior. The current Strata
CUDA source uses its own kernels (`dense_i8_tc`, `native_mmvq` and native grouped
experts); legacy llama.cpp MMQ is an absent stub in this version. We therefore
reuse the native INT8 tensor-core path for dense projections, not legacy MMQ.

* `--stage7-tc-min-rows 4`: use native INT8 TC with Q8_1 activations for
  supported large dense projections with at least four rows. Falls back to
  native MMVQ for unsupported shapes. `0` disables the new explicit dispatch.
  This covers batches within the existing 1..8 row window, including any
  sufficiently large speculative verification or draft batch. This is not a
  new wide prefill implementation or a replacement for grouped routed experts.
* `--stage7-gpu-greedy 1`: reduce target logits on the GPU using Strata's native
  argmax and nonfinite checks; copy only token IDs and validity flags. The draft
  keeps the shared head logits resident, adds the Markov correction on GPU, and
  reduces there. Non-greedy server requests keep the original full-logit path.
  The CLI still prints its full initial top-10 logits for diagnostics.
* `--stage7-cache-frequency 1`: count actual routed rows in the first prompt,
  select per-layer hot experts, and recompute that prompt with the new fixed
  placement before returning any tokens. This calibration adds cold-start work.
  No graph pointer table is mutated after the cache freezes. A later request
  can reuse prefix and graph state as before. This is static calibration, not
  live eviction or cross-request dynamic cache adaptation.

`terminal/tools/minicpm5_stage6.py` now also accepts `--tc-min-rows`,
`--gpu-greedy`, `--cache-policy first|frequency`, `--kv`,
`--vram-headroom-mib`, `--draft-p-min`, `--cpu-x4`, and `--reasoning-effort`.
Use separate profile directories for separate runs and `uv run python` from
`terminal/`. The diagnostics include cumulative TC enqueues (graph capture is
counted once, not every replay), GPU picks, and estimated avoided logit D2H
bytes (less validity flag/ID bytes). `stage7_cache_placed` reports calibration
coverage; `stage7_rebuild_prompt` reports the extra first-prompt work.

For fair A/B comparisons use the same context, model/draft GGUFs, prompt,
reasoning budget, output cap, seed, cache warmup and sampling settings. Context
capacity is not the same as actual occupied context length; log both. Frequency
calibration and TC arithmetic can change logits and therefore token sequences.
At 64K the KV and attention workspace allocation is larger and may reduce the
planned expert capacity. Measure actual VRAM and resident experts rather than
assuming a requested cache size is realized. Keep the existing stage-6 path
available as the reference. GPU regression test: `minicpm5_stage7_native`.


## Stage 8: split-context attention for long-context hybrid decoding

Stage 7 writes a full score matrix and uses one CTA per query head for the
entire softmax and V accumulation. Stage 8 adapts the Qwen36 split-K
partial/merge method (`qwen35/q36_engine.cu`) to MiniCPM5's existing row-major
unrotated F32/F16/Q4_0 cache. It does not import Qwen's rotated cache format or
its fixed 256-dimensional heads. The attention gate remains a separate,
unchanged operation. This is split-K attention, not a claim of FlashAttention
or tensor-core attention parity with llama.cpp.

`--stage8-attn-tile 0|128|256|512` (default 0, legacy) enables the new kernel for
both target and draft. A tile CTA computes a local max, sum of exponentials and
weighted V vector, and a second kernel combines them with stable softmax.
Both causal target and noncausal draft attention respect the actual position;
padded graph blocks return without reading KV, and the merge never reads
partials outside the visible range. The old full-size score workspace is
replaced, not allocated in addition. Workspace floats are
`8 * heads * ceil(capacity / tile) * (head_dim + 2)` per cache. For 32 heads,
128 dimensions and 64K capacity, tile 256 uses 32.5 MiB per cache rather than
64 MiB, saving 63 MiB across the target and draft. Tile 128 uses more space
than the legacy scores; tile 512 uses less but offers less parallelism.

The profile generator (`terminal/tools/minicpm5_stage6.py`) now accepts
`--attn-tile`. The log reports `cuda_stage8_attn_tile`, target and draft
attention scratch separately, and the existing total cache/workspace memory.
Use tile 256 first. Keep cache size, workers, prompt and output limit constant
for a legacy vs split-K A/B test. Test tile 128 and 512 separately. Do not
compare a 64K-capacity short prompt with a genuinely filled 64K sequence.

The CUDA kernel test now includes multi-tile parity against the dequantized CPU
oracle, all three formats, causal and noncausal visibility, poisoned future KV,
and graph replays at increasing and decreasing positions. The native Stage 8
server test adds a split-context attention path to the Stage 7 native fixture.
GPU tests and real performance require a CUDA-capable machine. Reduction order
changes slightly, so bitwise logits or identical greedy output for near ties
are not promised. Reasoning-budget behavior is unchanged by this patch.

Optional isolated benchmark after stopping other GPU inference processes:
`minicpm5_cuda_kernel_test --bench-attn`. It emits CSV latency per attention
layer (Q4_0, 32/2 heads, head dim 128, batch 3, CUDA Graph replay) at context
lengths 256 through 65536 for tile 0/128/256/512. This is not end-to-end t/s.

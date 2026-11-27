# AUFTRAG 4 — Entwurf: Gemma 4 (gemma4) CUDA-Kernpfad für die Strata-Engine

Ziel: Entwurf des CUDA-Kernpfads, mit dem die Strata-Engine (mini_strata-Baum, Engine 0.1.67) das Modell
`google_gemma-4-26B-A4B-it` (GGUF-Architektur "gemma4") auf einer 16GB-Karte (sm_86, RTX A4000) dienen kann.
Dies ist ein Entwurfsdokument, kein fertiges System. Der Hermes-Vater prüft und übernimmt in den echten Baum.

Referenzen: `inputs/gemma4-architecture.md`, `inputs/atomic-gemma4-map.md`, `inputs/gemma4-ref-parity.md`,
`inputs/gemma4.cpp`, `inputs/gemma4_main.cpp`, `inputs/gemma4_ref.cpp`, `inputs/kv_q4.cu`,
`inputs/kv_turbo3.cu`, `inputs/flash_next.hpp`, `inputs/geometry.hpp`, `inputs/strata_geometry.cmake`,
`inputs/CMakeLists.txt`.

---

## 1. Model Geometry (geometries/gemma4.hpp)

Siehe `ablage/geometries/gemma4.hpp` — nach dem Muster `flash_next.hpp` (ModelGeometry-Konstante + kCompiledGeometry
+ kGeometryName).

### Konstanten (compile-time)

| Wert | Voll (full) | SWA | Quelle |
|---|---|---|---|
| n_embd | 2816 | — | gemma4.ffn_gate_inp → 2816 |
| n_layers | 30 | — | block_count |
| n_head | 16 | 16 | attention.head_count |
| n_head_kv | 8 | 2 | attention.head_count_kv (per-layer array) |
| head_dim | 512 | 256 | attention.key_length[.swa] |
| n_rot | 512 | 256 | attention.rope.dimension_count[.swa] |
| n_vocab | 262144 | — | tokenizer.ggml.tokens |
| n_expert | 128 | — | gemma4.expert_count |
| n_expert_used | 8 | — | gemma4.expert_used_count |
| n_ff_expert | 704 | 704 | gemma4.expert_feed_forward_length |
| n_ff_shared | 2112 | 2112 | gemma4.expert_shared_feed_forward_length |
| sliding_window | 1024 | — | gemma4.attention.sliding_window |
| shared_kv_layers | 0 | — | gemma4.attention.shared_kv_layers |
| rms_eps | 1e-6 | 1e-6 | gemma4.attention.layer_norm_rms_epsilon |
| softcap | 30 | 30 | gemma4.final_logit_softcapping |
| rope_base | 1e6 | 1e4 | gemma4.rope.freq_base[.swa] |
| rope_freqs | [256] | absent | gemma4.rope.freqs (full layers only) |
| layer_output_scale | [1] | [1] | gemma4.layer_output_scale |

### Voll/SWA-Unterscheidung je Schichtindex

Per-Layer-Arrays in `gemma4.hpp` (geladen aus `gemma4.attention.sliding_window_pattern`,
`gemma4.attention.head_count_kv`, `gemma4.expert_feed_forward_length`, `gemma4.rope.freq_base[.swa]`,
`gemma4.rope.dimension_count[.swa]`):

- `kFullAttentionLayers[30]`: bool, `true` = full attention.  Default = vendored upstream pattern for 30 layers:
  full at layers 0,4,8,12,16,20,24,28 (every 4th, starting at 0).  Loader validates against metadata.
- `kHeadCountKv[30]`: 8 (full), 2 (SWA).
- `kHeadDim[30]`: 512 / 256.
- `kNRot[30]`: 512 / 256.
- `kRopeBase[30]`: 1e6 / 1e4.
- `kNfFShared[30]`: 2112 (all layers).
- `kNExpert[30]`: 128 (all layers).
- `kHasAttnV[30]`: `true` on full layers (the target GGUF has attn_v), `false` on SWA layers.

The compile-time defaults are the vendored upstream pattern; the actual pattern comes from the GGUF metadata and is
validated at load in `read_gemma4_geometry`.

---

## 2. Kernel-Entwurf (mit Code-Gerüsten .cu)

### 2a. Dequant + Matvec für Q2_K und Q5_K

**Dateien:** `ablage/kernels/dequant_q2k.cu`, `ablage/kernels/dequant_q5k.cu`

**Q2_K** (block_q2_K: `float d; uint8_t qs[16];`, 16 values × 2 bits = 4 bytes):
- `q2k_decode(d, qs, out)`: block decode, `q = trunc(x/d + 0.5)`, clamp to [-3, 3], `value = q * d`.
- `dequant_q2k_row(base, o, ne0, scratch, out)`: one row, `ne0 / 16` blocks.
- `matvec_q2k_kernel`: grid = one block per output row, 256 threads; each thread handles 2 values/iter.
- Host: `matvec_q2k(w, x, y, o0, o1)`.
- Used for: `ffn_gate_up_exps` [2816, 1408, 128] (fused gate/up, Q2_K).

**Q5_K** (block_q5_K: `float d; uint8_t qs[8];`, 8 values × 5 bits = 5 bytes):
- `q5k_decode(d, qs, out)`: block decode, `q = trunc(x/d + 0.5)`, clamp to [-15, 15], `value = q * d`.
- `dequant_q5k_row(base, o, ne0, scratch, out)`: one row, `ne0 / 8` blocks.
- `matvec_q5k_kernel`: grid = one block per output row, 256 threads; each thread handles 2 values/iter.
- Host: `matvec_q5k(w, x, y, o0, o1)`.
- Used for: `ffn_down_exps` [704, 2816, 128] (Q5_K).

**Die .scale-Begleiter der Experten:**
- `ffn_gate_inp.scale` [2816]: applied to the router logits (`tmp *= scale[i]`), per-input-dimension.
- `ffn_down_exps.scale` [128]: applied per-expert to the down output (`acc += w * es * down`, `es = scale[e]`).
- Neither is applied inside the dequantizer; the dequantizer is a pure arithmetic pass (same as ggml's
  `dequantize_row_*`).

**Blockgroessen:**
- Q2_K: 16 values/block, 4 bytes/block.  For ne0=2816: 176 blocks, rbytes = 704.
- Q5_K: 8 values/block, 5 bytes/block.  For ne0=2816: 352 blocks, rbytes = 1760.
- Threads pro Zeile: 256 (one block per output row); each thread handles 2 values/iteration (Q2_K: 16/8; Q5_K: 8/4).

### 2b. Attention (volle + SWA-Schichten)

**Datei:** `ablage/kernels/attention.cu`

**Full layer (n_rot=512, head_dim=512, n_head_kv=8, base=1e6):**
- Q: `wqkv`-View or `wq` → [n_head, head_dim]; RMS-norm with `attn_q_norm` (weights); NEOX-RoPE with `rope_freqs`
  [256] (only pairs j < 256; the non-rotated pairs use the 1e30 sentinel → identity).
- K: `wk` → [n_head_kv, head_dim]; RMS-norm with `attn_k_norm` (weights); NEOX-RoPE.
- V: `wv` (present in target GGUF) → [n_head_kv, head_dim]; RMS-norm WITHOUT weights, no RoPE.
- `kq_scale = 1.0` (no 1/sqrt(d)).
- Softmax over all positions; `out = V · probs`.

**SWA layer (n_rot=256, head_dim=256, n_head_kv=2, base=1e4):**
- Same norm/RoPE structure, no freq_factors (`ff = nullptr`).
- Causal within the 1024-window: positions with `p1 - p0 >= 1024` are masked to -INF.
- KV cells fp16 (cache type).

**Host:** `kv_attention_full(Q, K, V, K_cache, V_cache, n_head, head_dim, n_head_kv, n_rot, rope_base, pos, window,
scores, probs, attn_out)`.

### 2c. Router + MoE-Ausfaltung

**Datei:** `ablage/kernels/moe_router.cu`

**Router (auf attn_out, nicht auf dem normierten FFN-Zweig):**
1. `tmp = rms_norm(attn_out, eps=1e-6)` (no weights).
2. `tmp *= 1/sqrt(2816)`.
3. `tmp *= ffn_gate_inp.scale` [2816].
4. `logits = ffn_gate_inp^T · tmp` → [128, n_tokens].
5. `probs = softmax(logits)` (over 128).
6. `idx = argsort_top_k(probs, 8)` (stable tie-break by index, descending prob).
7. `wts = probs[idx]`; `wsum = clamp(sum(wts), 6.103515625e-5, INF)`; `wts /= wsum`.

**Experts (fused gate_up_exps [2816, 1408, 128] Q2_K; down_exps [704, 2816, 128] Q5_K):**
For each selected expert e (from idx):
1. `gate = rows 0..703` of `gate_up_exps[:, e]` (Q2_K dequantized).
2. `up = rows 704..1407` of `gate_up_exps[:, e]` (Q2_K dequantized).
3. `act = gelu_tanh(gate) * up` (GEGLU, no clamp).
4. `down = down_exps[:, e] · act` (Q5_K).
5. `es = down_exps.scale[e]`.
6. `acc += w * es * down`.
Then `acc = rms_norm(acc, eps=1e-6, w=post_ffw_norm_2)`.

**Shared dense FFN (parallel from attn_out, before the merge):**
`cur_mlp = rms_norm(attn_out, eps, ffn_norm) → GEGLU(ffn_gate, ffn_up) → ffn_down → post_ffw_norm_1`.

**Merge:** `cur = cur_mlp + cur_moe; post_ffw_norm; residual (cur += attn_out); layer_output_scale; out_scaled`.

**Streaming (wie die qwen35-Lane):**
- The layer's expert slice (gate_up + down, = one expert) lives either in VRAM (slots experts per layer, per
  `gemma4_main.cpp` placement) or in the host arena.
- `MUL_MAT_ID` with `ids [8, n_tokens]` dispatches each expert row to the right backend:
  - VRAM experts: `cudaMemcpyAsync` → MMA kernel.
  - Host experts: mmap/deque access (like the qwen35 lane: read the `.bin` shard directly; no cudaMemcpy).
- The `qwen35`-style batching: `cudaMemcpyAsync` for VRAM, direct host access for the arena.

---

## 3. Vorwaerts-Schleife in gemma4::run

Skizze des Ablaufs pro Token (Folge aus `gemma4.cpp` und `gemma4_ref.cpp::forward_token`):

1. **Embedding:** `inp = token_embd[tok] * sqrt(n_embd)` (F32; rohe Embeddings mit 1.0).
2. **30 Schichten:** pro Layer `il`:
   - `cur = RMSNorm(inpL, attn_norm)` (pre-norm).
   - Q: matvec, per-head RMS-norm with `attn_q_norm`, NEOX-RoPE (full/swa).
   - K/V: `wk`/`wv` (full: V = wv projection, RMS-norm without weights, no RoPE; SWA: same, no attn_v).
   - Attention: `scores = Q · K^T`, `softmax`, `out = V · probs`; `kq_scale = 1.0`.
   - `attn_out = RMSNorm(cur, attn_post_norm) + inpL` (residual).
   - Shared FFN: `cur_mlp = RMSNorm(attn_out, ffn_norm) → GEGLU(ffn_gate, ffn_up) → ffn_down → RMSNorm(cur_mlp, post_ffw_norm_1)`.
   - MoE: `cur_moe = RMSNorm(attn_out, pre_ffw_norm_2)`; router → `logits` → softmax → top-8 → weights;
     `cur_moe = build_moe_ffn(...)` → `RMSNorm(cur_moe, post_ffw_norm_2)`.
   - `cur = cur_mlp + cur_moe; RMSNorm(cur, post_ffw_norm); cur += attn_out; cur *= layer_output_scale;`.
3. **Output-Norm:** `cur = RMSNorm(cur, output_norm)`.
4. **tied lm_head:** `logits = token_embd · cur` (F32).
5. **Softcap:** `logits = 30 * tanh(logits / 30)` (ONLY at the logit output; attention has no softcap).
6. **Sampler:** argmax / top-k / greedy (the serve protocol below).

**serve-Protokoll-Zeilen (Muster: Kommentare oben in `gemma4_main.cpp`, q36-Beschreibung in den Journal-Dateien):**

| Zeile | Bedeutung |
|---|---|
| `READY` | Engine geladen, Architektur- und Geometry-Check bestanden, Experts platziert (VRAM + Host). |
| `GEN` | Generierung startet (Tokenentwicklung). |
| `T` | Ein Token wurde erzeugt (pos, tok, logit, logprob, top-k). |
| `DONE` | Generierung beendet (Endpos, letzte Logits). |
| `STOP` | Generierung durch custodian/Interrupt beendet. |
| `PP` | Prompt/Prefix verarbeitet (prompt processing / prefix pass). |

The `gemma4_main.cpp` `kUsage` and the comments in the file describe the CLI contract; the serve protocol lines
mirror the q36 journal descriptions: `READY` after `load_phase1`, `GEN`/`T`/`DONE`/`STOP`/`PP` during generation.

---

## 4. Paritaets-Harness-Plan

Muster: `kv_q4_parity.cpp`-Tests in `engine/src/kernels/` (bit-/vektorweise Vergleiche gegen `gemma4_ref.cpp`).

### 4.1. Teststruktur

Für jeden neuen Kernel eine Test-Datei `eng_<kernel>.parity.cpp` in `ablage/kernels/` (next to the kernel .cu):

```
ablage/kernels/
  dequant_q2k.cu        # kernel
  dequant_q2k.parity.cpp # parity test
  dequant_q5k.cu
  dequant_q5k.parity.cpp
  attention.cu
  attention.parity.cpp
  moe_router.cu
  moe_router.parity.cpp
```

### 4.2. Testvoraussetzungen

- Build mit `-DSTRATA_ENABLE_CUDA=ON` (no server, no build-system start from the task — the test is a design artifact;
  the real harness runs in the engine tree). The kernel .cu files are language-neutral C++/CUDA sources; the parity
  test compiles them with the engine's CUDA toolchain.
- Reference: `gemma4_ref.cpp` (CPU, F32, `--logitdump` → bit-/vektorweiser F32-Vollvektor je Position).
- Model: `google_gemma-4-26B-A4B-it-Q2_K_L.gguf` (or the Q2_K/Q5_K variant for the dequant tests).

### 4.3. Testverfahren (bit-/vektorweise)

1. **Dequant + Matvec (Q2_K / Q5_K):**
   - Load one expert slice (one expert of `gate_up_exps` or `down_exps`) from the GGUF.
   - Run the CUDA dequant+matvec kernel; compare against `dot_row` in `gemma4_ref.cpp` (which uses the engine's
     scalar dequantizer `strata/quant/dequant.hpp`).
   - Compare bit-exact (F32 inputs) or with the documented rounding (F16 K/V via `f32_to_f16_bits`/`f16_bits_to_f32`).
   - Test both block layouts (Q2_K: 16 vals/block; Q5_K: 8 vals/block) and the `.scale` application.

2. **Attention:**
   - One layer, one head, one KV head, small ctx (e.g. 4 positions).
   - Compare `attn_out` against the reference's `forward_layer` output (F16 K/V in the cache, F32 accumulate).
   - Test full layer (512 head, 8 KV heads, no mask) and SWA layer (256 head, 2 KV heads, window mask).
   - Test `kq_scale = 1.0` (no 1/sqrt(d)).

3. **Router + MoE:**
   - One layer, small ctx (e.g. 4 tokens).
   - Compare `logits`, `probs`, `idx` (top-8), `wts` (renormed) against `gemma4_ref.cpp`'s router dump.
   - Compare `cur_moe` (expert outputs, weighted and summed) against the reference.
   - Test the `.scale` companions (`gate_inp.scale`, `down_exps.scale`).

4. **Forward loop (end-to-end):**
   - One token, small ctx (e.g. 4 positions).
   - Compare full logits (softcapped) against `gemma4_ref.cpp::forward_token` with `--logitdump`.
   - Cosine over the logits vector; compare argmax.

### 4.4. Testkos players

- `--logitdump <file>`: one record per position — int64 pos, int64 n_vocab, then n_vocab float32 logits (native order).
- Compare with `compare_logits.py` (from `gemma4ref/compare_logits.py`): Ref-Dump, Orakel-JSON, Position.
- Cosine > 0.99 = same probability mountain; Near-Tie argmax-Kippen are expected (cf. `gemma4-ref-parity.md` §Offene Punkte).

### 4.5. Offene Punkte (aus `gemma4-ref-parity.md`)

1. Pos-4-Abweichung (236769 vs 7243) und France pos5 (669 vs 506): Near-Tie-Ursache. Werkzeuge: `--routerdump`,
   `--fa16`.
2. Router-Tiebreak: argsort-Stabilitaet bei gleichen Probs; Clamp 6.103515625e-5.
3. KV-Cache-F16-Rundung in der Referenz vs. Orakel-Quantisierung.
4. after Phase 4: run the parity suite against the saved `oracle_full_*.json` dumps.

---

## Regeln

- Arbeite NUR in `/workspace/tmp/opencode/gemma4_phase4/` (inputs/ ist unveraenderlich, Ergebnisse nach ablage/).
- Keine git-Kommandos, keine Server, keine Build-Systeme starten, keine Endlosschleifen.
- Lies NICHT unter `/work/hermes/**` oder `/tmp/*`.
- Deutsch in den Textdateien. Ergebnis am Ende: kurze Bilanz in `ablage/bilanz.md`.

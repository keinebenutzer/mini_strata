# q36-Engine-Pfad: Inventar aller Qwen-Geometrie-Annahmen (Strata v0.2.20, Engine 0.1.66)

Zweck: Kartierung des q36-Pfads (Qwen3.6-35B-A3B, GGUF-Architektur `qwen35moe`) als Grundlage für die
Frage, was nötig wäre, um eine andere MoE-Geometrie — **Gemma 4 26B-A4B** — darauf laufen zu lassen.
Reine Lese-Analyse; keine Änderungen im Repo. Alle Zeilenangaben beziehen sich auf
`/work/hermes/home/strata_clone` (HEAD `366f87c7b`, main).

Kurzform der Markierung:
- **[G]** generisch (läuft mit jeder Geometrie, Werte kommen aus dem GGUF)
- **[P]** parameterisierbar / Bereichs-Guard (andere Werte möglich, aber Grenzen hart)
- **[H]** hartkodiert Qwen-spezifisch (Zahl im Code, muss geändert/verallgemeinert werden)

---

## 1. Architektur-/Familien-Erkennung und Verzweigung

Kette: `general.architecture` → `ModelFamily` → Familien-Switch in `main()` → `strata::qwen35::run`.

| Schritt | Ort | Detail |
|---|---|---|
| Architektur-String lesen | `engine/include/strata/artifact/gguf_reader.hpp:662` | `model_family()` → `model_family_from_arch(arch->s)`; `Unknown` ohne `general.architecture` |
| Familien-Enum | `engine/include/strata/artifact/model_family.hpp` | `ModelFamily { Unknown, Qwen4Exp, Qwen35Moe, Hy4Flash }`; `model_family_from_arch`: `"qwen4exp"` / `"qwen35moe"` / `"hy_v4_flash"`; `model_family_runs()` = nur Qwen4Exp im Hauptpfad; Refusal-Text für SYCL-Builds |
| **Der Familien-Switch** | `engine/src/program/generate.cpp:3838-3853` (umgeben von `#if defined(STRATA_HAVE_QWEN35)`) | Schleife über argv, nur `--native`/`--model`; liest **nur den Header** des ersten Shards (`GgufFile meta(gguf_split_paths(...).front())`); `:3847` `qwen35 = model_family(meta) == Qwen35Moe`; `:3851` `if (qwen35) return strata::qwen35::run(argc, argv);` — passiert, **bevor irgendein Engine-Zustand existiert** |
| Build-Gate | `engine/cmake/strata_gpu_engine.cmake:567-579` | `add_library(strata_qwen35 STATIC src/qwen35/q36_engine.cu)`; `target_compile_definitions(strata PRIVATE STRATA_HAVE_QWEN35=1)`; nicht auf gfx906 (#3172/#3271, cuBLAS-Entry-Punkte); `strata-q36`-Executable = Wrapper `src/qwen35/q36_main.cpp` (5 Zeilen) |
| Guard der Metadaten | `gguf_reader.hpp:937-945` `check_architecture` → `:720 check_architecture_qwen35moe` | für qwen35moe: **jeder** Geometrie-Key muss vorhanden sein; sonst `read_geometry` + `geometry_unsupported` |
| Refusal-Ausgabe | `generate.cpp:5220` | `model_family_not_supported(...)` (Intel Arc/SYCL hat noch keinen q36-Pfad) |

**Bedeutung für Gemma 4:** Der Switch selbst ist generisch (Enum + String-Vergleich). Ein neuer Zweig
`"gemma4"` → neuer `ModelFamily`-Eintrag + eigener `run`-Pfad (oder Erweiterung von q36) ist der vorgesehene
Mechanismus. `check_architecture` (`gguf_reader.hpp:941`) muss um den neuen Zweig erweitert werden.

---

## 2. Geometrie: gelesen vs. hartkodiert

### 2.1 Aus dem GGUF gelesen (`core::geometry_from_gguf`)
`engine/include/strata/core/family_layout.hpp:31-105`; aufgerufen in `q36_engine.cu:1582`.
Keys mit Präfix `"qwen35moe."` (q36 liest zusätzlich `m.eps`, `m.rope_base`, `m.n_rot` direkt, `q36_engine.cu:1595-1598`):

| Key | Feld | q36-Wert |
|---|---|---|
| `block_count` | `g.n_layers` | 40 (+1 MTP) **[G]** |
| `embedding_length` | `g.n_embd` | 2048 **[G]** |
| `attention.head_count` | `g.n_head` | 16 **[G]** (Per-Layer-Array via `read_qwen35moe_layer_int`, `family_layout.hpp:67`) |
| `attention.head_count_kv` | `g.n_head_kv` | 2 **[G]**, Array-Auflösung `family_layout.hpp:70`, Helper `gguf_reader.hpp:677` (Issue #6522) |
| `attention.key_length` | `g.head_dim` | 256 **[G gelesen, H benutzt]** |
| `attention.value_length` | `g.head_dim_v` | 256 |
| `expert_count` | `g.n_expert` | 256 **[G]** |
| `expert_used_count` | `top_k` (Default 10) | 8 **[G]** |
| `expert_feed_forward_length` | `g.n_ff` | 512 **[G]** |
| `expert_shared_feed_forward_length` | `g.n_ff_shexp` | 512 **[G]** |
| `ssm.conv_kernel` | `g.ssm_d_conv` | 4 **[G gelesen, H benutzt]** |
| `ssm.state_size` | `g.ssm_state_size` | 128 **[G gelesen, H benutzt]** |
| `ssm.group_count` | `g.ssm_k_heads` | 16 **[G gelesen, H benutzt]** |
| `ssm.time_step_rank` | `g.ssm_v_heads` | 32 **[G gelesen, H benutzt]** |
| `ssm.inner_size` | `g.ssm_value_dim` | 4096 **[G]** |
| `full_attention_interval` | `g.qsa_interval` | 4 **[G gelesen, H benutzt]** (`is_qsa_layer`: `l % 4 == 3`) |
| `nextn_predict_layers` | `g.n_mtp_layers` | 1 **[G]** (q35moe-Zweig) |
| `attention.layer_norm_rms_epsilon` | `m.eps` | 1e-6 **[G]** (`q36_engine.cu:1595`) |
| `rope.freq_base` | `m.rope_base` | 1e7 **[G]** (`:1596`) |
| `rope.dimension_count` | `m.n_rot` | 64 **[G gelesen, H benutzt]** (`:1597`) |
| `tokenizer.ggml.tokens` | `g.n_vocab` | 248320 **[G]** |

### 2.2 Der Laufzeit-Geometrie-Guard von q36
`engine/src/qwen35/q36_engine.cu:1590-1592`:
```
g.head_dim != 256 || g.ssm_state_size != 128 || g.ssm_d_conv != 4 || g.n_expert > 512 || m.top_k > 15
  -> "a geometry this driver's kernels do not take (head 256, state 128, conv 4, <= 512 experts, top-k <= 15)"
```
- `head_dim == 256` **[H]**, `state == 128` **[H]**, `conv == 4` **[H]**
- `n_expert <= 512` **[P]**, `top_k <= 15` **[P]**

### 2.3 Die Build-Zeit-Form (`kCompiledGeometry`) — betrifft den q36-Pfad nur mittelbar
`core/geometry.hpp` (Defaults = Flash-Next), ausgewählt über `cmake/strata_geometry.cmake` →
`geometries/flash_next.hpp` (`kCompiledGeometry{}` = Member-Defaults). Die **static_asserts** in
`engine/include/strata/core/geometry_checks.hpp` definieren, was „jede Qwen-Form“ festhalten muss:
- fest: `ssm_state_size==128`, `ssm_k_heads==16`, `ssm_d_conv==4`, `head_dim==256`, `n_rot==64`,
  `qsa_interval==4`, `hc==4`, Indexer `4x128`, `idx_block==4` **[H]**
- Bereiche: `n_embd % 256 == 0, 1024..4096`; `n_ff % 64 == 0, 256..1100`; `n_ff_shexp == n_ff`;
  `n_head/n_head_kv <= 16`; `ssm_v_heads/ssm_k_heads 1..4`; `n_expert % 32 == 0, 32..512`;
  `n_expert_used 1..16`; `n_layers % qsa_interval == 0` **[P]**
- abgeleitet: `ssm_conv_channels == 2*state*k_heads + state*v_heads`, `ssm_value_dim == state*v_heads` **[H]**

`compiled_geometry_mismatch` (`family_layout.hpp:107`) vergleicht die GGUF-Geometrie mit der kompilierten Form —
wird im q36-Pfad **nicht** aufgerufen (q36 hat seinen eigenen Guard 1590); Expert-Anzahl/top-k werden nie verglichen.

**Gemma-4-Probleme hier:** head_dim 512 (Full-Layer) ≠ 256; rope.dimension_count 512/256 ≠ 64; kein GDN/SSM
(`ssm.*`-Keys fehlen komplett); `full_attention_interval` fehlt; head_count_kv pro Layer **unterschiedlich**
(8 SWA / 2 Full) — `read_qwen35moe_layer_int` (`gguf_reader.hpp:677`) verwirft Arrays, deren nicht-Null-Einträge
nicht alle gleich sind; `expert_feed_forward_length` 704 ✓ (%64, Bereich ✓); `expert_count` 128 ✓; vocab 262144 ✓.

---

## 3. Expert-Kernel-Schnittstelle

### 3.1 Tensor-Layout: getrennte gate/up, **nicht** fused
Layout-Tabelle `family_layout.hpp:168-175` (q35moe, jede Layer-Schicht):
```
ffn_gate_inp.weight   [N, NE]        Router
ffn_gate_inp_shexp.weight [N]        Shared-Expert-Gate (Vektor)
ffn_gate_shexp/up_shexp/down_shexp   [N,FS]/[N,FS]/[FS,N]   Shared-Expert
ffn_gate_exps.weight  [N, FF, NE]    gate   (getrennt!)
ffn_up_exps.weight    [N, FF, NE]    up     (getrennt!)
ffn_down_exps.weight  [FF, N, NE]    down
```
Der Engine-Blob pro Expert = `src_g | src_u | src_d` (ggf. mit `up_off`/`down_off`-Lücken,
`expert_blob` `q36_engine.cu:1755-1765`; `NativeExpertLayout` `include/strata/kernels/iq_kernels.hpp:44-70`:
`gu.w_rows = 2*FF` — gate+up werden als **eine** `[2FF, N]`-Matrix adressiert, aber aus zwei GGUF-Tensoren
gebaut). **Gemma 4 bringt fused `ffn_gate_up_exps [2816,1408,128]`** — das passt von der Form her zu
`gu.w_rows = 2*704 = 1408`, aber die Layout-Tabelle und der Blob-Aufbau erwarten getrennte Tensoren;
ein Gemma-Zweig müsste `up_off`-Semantik auf „fused, kein separates up“ umstellen.

### 3.2 Quanttypen (GU_FMTS / D_FMTS)
`engine/src/kernels/cuda/iq_kernels.cu:926-935` (Makro-Listen):
- `STRATA_GU_FMTS` (gate/up): `16 17 18 20 21 22 23 29 42 10 11 12 13 14 6 2 3 8 40 144 145 147 148 149`
  (Variante :928 ohne 14)
- `STRATA_D_FMTS` (down): `18 20 21 23 42 16 17 22 7 6 10 11 12 2 3 8 13 14 40 144 146 147 148 149`
- Decodierung: `iq_dequant_gu_f16` / `iq_dequant_d_f16` (`iq_kernels.cu:2119`, `:2389`) — switch über alle Typen,
  Blockgrößen über `strata::block_geometry` / `GGML_MAX_QSIZE` **[G]**
- Format-Eignung pro Layer: `K::native_fmt(gu_type, d_type, n_embd, n_ff, fmt, err)` (`q36_engine.cu:4670`),
  CPU- und GPU-Layout müssen identisch sein (`cpu/expert_layout.hpp`, sonst
  „the CPU and GPU expert layouts differ“ `:4672`)
- Parity-Test `src/kernels/native_grouped_parity.cpp:406-407`: D-Typen `{20,23,42,7,8,6,12}` mit
  `(512, 256)`-Form; IQ4_XS braucht `n_ff % 256` **[P]**
- `native_mmvq_supported`-Guard für dichte Matten: `q36_engine.cu:1620-1621`
  („%s is %s, which the native MMVQ does not take“) **[G]**
- expdec-Down-Pfade (`iq_kernels.cu:4379/4382`): `n_embd == 32*ED_XB`, `n_ff == 32*ED_HB` — form-abhängig **[P]**

### 3.3 `.scale`-Tensoren
q36 kennt **keine allgemeinen `.scale`-Tensoren**. Es gibt nur:
- **NVFP4-Tail** (Typ 40): pro Expert-Block 3 floats `{s_gate, s_up, s_down}` am Blob-Ende
  (`L.tail_off = L.bytes`, `q36_engine.cu:5826`; benutzt in `iq_kernels.cu:2138/2407/3146-3147` u.v.a.;
  `ld_tail_f32` `iq_kernels.cu:655`) **[P, aber expert-lokal im Blob, kein GGUF-Tensor]**
- `find_input_scale_for` (`gguf_reader.hpp` ~:640): `.weight` → `.input_scale` (kalibrierte NVFP4) **[G]**
- Router wird als F32/BF16/F16/Q8_0 via `upload_f32` geladen (`q36_engine.cu:1600-1615`) — eine
  `ffn_gate_inp.scale` à la Gemma 4 hätte hier keinen Abnehmer.
- Gemmas `ffn_down_exps.scale [128]` (per-Expert-Skala) bräuchte entweder einen NVFP4-artigen Tail pro Blob
  oder eine neue Scale-Tabelle im Layout.

### 3.4 `place_experts` / Hybrid-Modus / `E.ecpu`
`q36_engine.cu:4453-4700+` (Signatur `place_experts(Model&, Engine&, double vram_gib, int threads, int hybrid_t, int slots, std::string& err)`):
- Alle Experts aller Layer (+ MTP) nach Host-RAM; `S` Slots pro Layer in VRAM; Budget:
  `--expert-vram` oder freier VRAM − Reserve 768 MiB; `slack = 512 MiB + (kAttScoreFloats − 16 MiB)*6`
- Packed-Q8_0-Give-back (`STRATA_Q8_PACKED`, standardmäßig an, `:1631-1633`): wenn alle routed Experts sonst
  nicht passen, werden die gepackten Kopien freigegeben (`STRATA_Q36_KEEP_PACKED=1` verhindert das)
- `mtp_only`-Regel: Hauptlayer komplett in VRAM, nur MTP-Experts hybrid (Reserve 256 MiB);
  `STRATA_Q36_NO_MTP_CPU=1` erzwingt normalen Hybrid für alle Layer
- Slot-Planung: `include/strata/qwen35/hybrid_fit.hpp` (`hybrid_plan`, `HybridIn`/`HybridPlan`; staging pair,
  `outputs = T x top_k x n_embd x 4 + T x top_k x 4`, Fallback ohne Staging #5533/#5285) **[G, form-neutral]**
- `E.ecpu` (`q36_engine.cu:4684`): `T * Kp * N * 4` Byte — **T = Chunk-Zeilen, Kp = top_k, N = n_embd**
  (nicht n_expert!): Ziel-Puffer für die Ergebnisse der CPU-Pool-Experts; `moe_hybrid_cpu` (`:3505-3569`)
  rechnet CPU-Experts (ggf. `strata_kernels_cpu`, `STRATA_Q36_CPU_POOL=1` CMake `:572`), kopiert nach `ecpu`,
  `k_merge_cpu` (`:813`) mischt sie in `eparts` **[G]**
- Staging `E.stage[2]` (`max_layer + kMmqTail`), `kMmqTail = 4096` **[P]**
- `--peer-device N`: zweite Karte als Expert-Tier (`PeerTier`, `peer_share` `:3377+`) **[G]**
- `expert_info.hpp` (Issue #5012): `ExpertInfo{slots, experts, cache_mib}` → `INFO expert_slots=… experts=… expert_cache_mib=…` **[G]**

### 3.5 Grouping-Kernel (GPU-Seite des Hybrid)
- `group_entries` `:754-812` — **`__shared__ int32_t hist[256]`** **[H]** (256 Experts)
- `k_group` `:754`, `k_group_hy` `:783` (mit `slot_of`) — `hist[256]` **[H]**
- `k_route_scan` `:1088` — `ids[256]` **[H]**
- `k_merge_cpu` `:813` **[G]**
- `native_expert_grouped` (`iq_kernels.hpp:104`) nimmt `n_expert`/`n_entries` als Argument **[G]**,
  aber die internen Grouping-Histogramme sind 256-fest.

---

## 4. Attention-Pipeline: GDN vs. Full-Attention, KV, Sliding-Window

### 4.1 Layer-Auswahl
- `is_qsa_layer` (`geometry.hpp`): `layer % qsa_interval == qsa_interval - 1` → q36: Layer 3,7,…,39 sind
  Attention (10 von 40), Rest GDN **[G gelesen / H-Regel]**; `L.attn` gesetzt in `q36_engine.cu:1660`
  (`y.attn = is_mtp || is_qsa_layer`), MTP-Block ist immer Attention
- Dispatch in `Engine::layer` `q36_engine.cu:2895-2950`: `if (!L.attn) { GDN-Zweig } else { Attention-Zweig }`

### 4.2 GDN-Zweig (30 Layer)
Kernels in `q36_engine.cu`:
- `k_gdn_ab` `:248` / `k_gdn_gb` `:293` — alpha/beta Epilogues (`softplus(alpha+dt)*ssm_a`, `sigmoid(beta)`) **[G]**
- `k_conv_seq` `:1217` — 4-Tap-Conv, History `[channel][3]`, **3 Taps/4 Gewichte unrolled** **[H]** (conv_kernel 4)
- `k_gdn_seq` `:1284` — **`constexpr int S = 128`**, Block `dim3(128,4)` **[H]** (state 128)
- `k_gdn_seq_cols` `:1358` — **`S = 128`**, Spalten-Split für Prompt-Chunks **[H]**
- `k_gdn_norm` `:1425` — **`rsqrtf(ss / 128.0f + eps)`** **[H]**
- `ssm_norm.weight {128}` Layout **[H]**; `ssm_k_heads==16`/`ssm_v_heads==32` aus GGUF, aber
  `geometry_checks` fixiert 16 und Ratio 1..4 **[H/P]**
- Geteilte Referenz-Kernels: `include/strata/kernels/fused_gdn.hpp` + `src/kernels/cuda/fused_gdn.cu`
  (`fused_gdn_step_norm_silu` = „Qwen3.6's GDN“); q36 benutzt sie im Prompt-/Decode-Pfad bewusst **nicht**
  (1-ulp-Diskrepanz zu `k_conv_seq`, Kommentar `q36_engine.cu:2932-2940`)
- GDN-Zustand pro Session: `S = v_heads × 128 × 128` Floats (`alloc_session` `:2340`), Checkpoints
  `STRATA_Q36_CKPT_N/_EVERY` (`:1878-1953`) **[P]**

**Gemma 4 hat kein GDN** — der ganze Zweig wäre für Gemma tot (nur 30 „Attention“-Layer nötig); die
`layer_kind`-Regel und die `ssm.*`-Pflicht-Keys (`check_architecture_qwen35moe`) müssten für Gemma entfallen.

### 4.3 Full-Attention-Zweig (10 Layer)
- `k_attn_prep` `:321-410` (+ q8/int8-Varianten `:413+`): RMS-Norm q/k mit `attn_q_norm`/`attn_k_norm`
  (Breite `head_dim`), **NEOX-RoPE über die ersten `n_rot` Dim**, Output-Gate aus `attn_q`
  (`2*HD` pro Query-Kopf, `:340/360`) — Gate ist Qwen-spezifisch **[H]**; Norm+RoPE generisch **[G]**
- Alle Attention-Kernels: **`constexpr int HD = 256`** (`:542, 583, 626, 671, 735, 993`) **[H]**
- `k_attn_part8` `:623` / `k_attn_part4` `:668` — split-K über Kontext-Chunks (`kChunkCells = 256` `:128`),
  Kausalmaske, fp16-Scales **[G, HD-fest]**
- `k_attn_softmax16` + `k_group` — Softmax über die Score-Zeile **[G]**
- KV-Cache: `kv_alloc` `:2082-2091` (`elems = n_head_kv * ctx * head_dim`), `kv_tok_bytes` `:113-127`
  (fp32/fp16/int8/q4/turbo3), Scales pro (KV-Kopf, Zelle) **[G]**
- `--kv`-Parser `:5602-5606` → `KvMode {KV_FP32, KV_FP16, KV_INT8, KV_Q4, KV_TURBO3}` (`:108`) **[G]**
- Hadamard-Rotation für q4/turbo3: `if (HD != 256) return;` (`:848, :972`) **[H]**
- **Sliding Window: existiert nicht.** q36 macht dichte kausale Attention über den ganzen Kontext
  (Suche `window|sliding` trifft nur „verify window“ = Speculative-Decoding-Fenster). Anandockpunkte für
  Gemmas SWA 1024: Chunk-Schleife in `k_attn_part8/4` (Startposition `p0` auf
  `max(0, pos-1024)` begrenzen), `k_attn_softmax16`-Maske, und `kv_alloc`/`kv_tok_bytes` pro Layer
  (SWA-Layer bräuchten nur 1024-Zellen-Cache). Der q36-Code hat dafür keine Stellschraube.

**Gemma-4-Probleme:** head_dim 512 (Full) / 256 (SWA) — `HD=256` hartkodiert; attn_q **ohne** Output-Gate;
per-Layer unterschiedliche `head_count_kv` (8/2) und `key_length` (256/512) — q36 hat **eine** Geometrie für
alle Attention-Layer; rope 512/256 Dim, freq_base 1e6/1e4 pro Layer-Typ (q36: ein Scalar).

### 4.4 Vocab / Logits
- `token_embd`/`output` {N, n_vocab} **[G]**; `logits = dalloc(kVerify * n_vocab)` `:2172`; `k_argmax` `:3256` **[G]**
- **`final_logit_softcapping` (Gemma 30.0): nirgends implementiert** — q36 hat keinen Softcap-Hook **[fehlend]**

---

## 5. Router / Shared-Expert-Merge

- Router-Matrix: `ffn_gate_inp` {N, NE} + `ffn_gate_inp_shexp` {N} werden per
  `cudaMemcpyDeviceToDevice` zu `router_ext` **[NE+1][N]** zusammengebaut (Shared-Gate-Zeile angehängt,
  `q36_engine.cu:1690-1710`) **[G]**
- Dichte Router-Matte: `k_sgemm_nt` `:1153-1157` — Kommentar „the shared expert's gate: **n_out <= 256**“,
  Tile 16×64, `K % 4 == 0` **[P]** (256+1 Zeilen; Gemma 128+1 passt)
- Fused Router `k_route_group` (`q36_kernels.cuh:306-399`): **`constexpr int NE = 256, K = 8, V = NE/32`** **[H]**;
  Ablauf: `exp` über alle Experts → Shared-Gate `sigmoid` → **top-k durch iteratives Maximum-Remove** →
  **Renormierung durch die Summe der gewählten** (Division durch `max(sum, 6.103515625e-5)` = 2^-14) **[H-Regel]**
- Host-Fallback `native_router_topk` (`include/strata/kernels/native_router.hpp`, CUDA
  `src/kernels/cuda/native_router.cu:144-152`): `route_topk<512,10>` / `route_topk<256,8>`;
  `native_router_topk_supported` akzeptiert **nur (512,10) und (256,8)** **[H]** — Gemma (128,8) wäre abgelehnt
- Merge `k_moe_out` (`q36_engine.cu:700-750`) / `k_moe_out_small` (`q36_kernels.cuh:222-303`):
  `x += Σ_k w_k·expert_k` + `x += sigmoid(sgate)·shared` — Shared-Expert **ohne** Router-Gewicht, mit
  sigmoid-Gate **[G-Regel, Qwen-Konvention]**; `k_moe_out_small` hat `__shared__ float vv[2048]` und wird nur
  für `N <= 2048` genommen (`:2864`) **[H]** (Gemma N=2816 → kleiner Kernel fiele weg, großer läuft)
- Shared-Expert-Rechnung: `ffn_gate_shexp/up_shexp/down_shexp` als dichte Matten (MMQ/`apply`) **[G]**;
  `n_ff_shexp == n_ff`-Annahme in `geometry_checks` **[H]** (Gemma: shared 2112 ≠ routed 704!)

---

## 6. MTP / nextn-Block — q36-spezifisch

- Metadaten: `qwen35moe.nextn_predict_layers` → `g.n_mtp_layers` (`family_layout.hpp` q35moe-Zweig) **[G für q35moe]**
- Layout: `nextn.eh_proj {2N,N}`, `nextn.enorm`, `nextn.hnorm`, `nextn.shared_head_norm`
  (`family_layout.hpp:218-223`); Engine-Felder `m.mtp`, `m.eh_proj`, `mtp_enorm/mtp_hnorm/mtp_shnorm`
  (`q36_engine.cu:1470-1490`); Block wird **immer** geladen, wenn die Datei ihn hat (unabhängig von `--mtp`,
  Kommentar `:1650-1658`)
- Forward: `forward_mtp` `:3289+`, Draft-Kernels `k_mtp_prep*` (`:1900-2200`), `--mtp N`-Flag (`run` `:5560+`),
  MTP-Experts hybrid via `mtp_only`-Regel (`place_experts`), `bmtp` `:1969`
- Draft-Head-Optimierung `head_draft` `:3268`: `hd.type == 8 && hd.n_in == N && N / 32 == 64` —
  **N=2048 fest verdrahtet** **[H]** (Gemma 2816/32=88 → Fallback, korrekt aber langsamer)
- **Fazit:** Der nextn-Block ist an die qwen35moe-Tensor-Namen und -Konvention gebunden; Gemma 4 26B-A4B hat
  (nach den gescannten Metadaten) keinen nextn-Block — das ist unkritisch (`has_mtp=false`), aber der Mechanismus
  ist nicht wiederverwendbar ohne Namens-Adaption.

---

## 7. Inventar-Liste: alle Qwen-Geometrie-Annahmen (file:line)

### Hartkodiert [H] (Code-Zahl; muss für Gemma 4 geändert werden)
1. `q36_engine.cu:1590` — Guard `head_dim==256, state==128, conv==4` (plus `n_expert<=512`, `top_k<=15` [P])
2. `q36_engine.cu:542,583,626,671,735,993` — `constexpr int HD = 256` in allen Attention-Kernels
3. `q36_engine.cu:848,972` — Hadamard-Rotation `if (HD != 256) return;` (q4-/turbo3-KV)
4. `q36_engine.cu:1289,1360` — `constexpr int S = 128` (GDN-State-Kacheln)
5. `q36_engine.cu:1435` — `rsqrtf(ss / 128.0f + eps)` (GDN-Norm)
6. `q36_engine.cu:1217` — 4-Tap-Conv unrolled (`ssm_d_conv==4`)
7. `q36_kernels.cuh:314` — `constexpr int NE = 256, K = 8` (fused Router)
8. `native_router.cu:144-152` — `route_topk<512,10>` / `<256,8>` nur diese Kombinationen
9. `q36_engine.cu:754,783,1088` + `k_mtp_prep*` — `__shared__ int32_t hist[256]` / `ids[256]` (Expert-Histogramme)
10. `q36_kernels.cuh:229` — `__shared__ float vv[2048]` + Gate `N <= 2048` (`q36_engine.cu:2864`)
11. `q36_engine.cu:3268` — Draft-Head `N / 32 != 64` (N=2048)
12. `q36_engine.cu:1153` — `k_sgemm_nt` „n_out <= 256“ (Router-Breite)
13. `geometry_checks.hpp` — static_asserts `head_dim==256`, `state==128`, `conv==4`, `n_rot==64`,
    `qsa_interval==4`, `ssm_k_heads==16`, `n_ff_shexp==n_ff`, Indexer-Festwerte (betreffen die kompilierte Form;
    q36 umgeht sie per eigenem Guard, aber die Kernel-constexprs sind dieselben)
14. `family_layout.hpp:199` — `attn_q = {N, 2*n_head*head_dim}` (Qwen-Output-Gate im q-Tensor)
15. `family_layout.hpp:245` — `layout_table_complete` nur q35moe: jeder unbekannte `blk.*`-Tensor ist Fehler
    (Gemma-Normen `post_ffw_norm*`, `pre_ffw_norm_2`, `layer_output_scale`, `sliding_window_pattern` → Ablehnung)
16. `gguf_reader.hpp:720-760` — `check_architecture_qwen35moe` verlangt alle `qwen35moe.ssm.*`-Keys
17. `gguf_reader.hpp:677` — `read_qwen35moe_layer_int`: Per-Layer-Arrays müssen **einheitlich** sein
    (Gemma: head_count_kv 8 vs 2 → Konflikt)
18. Attention-Kausalität: dichter Kontext, **kein Sliding Window** (Gemma: 1024 für 25 Layer)
19. Kein `final_logit_softcapping` (Gemma 30.0)

### Parameterisierbar [P] (Bereichsgrenzen, Werte aus GGUF)
20. `n_expert <= 512` (`:1590`), `n_expert % 32 == 0` (geometry_checks) — Gemma 128 ✓
21. `top_k <= 15` (`:1590`), `n_expert_used 1..16` — Gemma 8 ✓
22. `n_embd % 256 == 0, 1024..4096` — Gemma 2816 ✓
23. `n_ff % 64 == 0, 256..1100` — Gemma 704 ✓ (IQ4_XS will %256)
24. `n_head/n_head_kv <= 16` — Gemma 16/8 bzw 16/2 ✓
25. `kMmqTail = 4096`, Staging-Pair, Reserve 768/256 MiB (`place_experts`, `hybrid_fit.hpp`) — form-neutral
26. `kv_tok_bytes`/`kv_row_bytes` (`:113-127`) — head_dim-abhängig, aber Modus-generisch

### Generisch [G] (übertragbar)
27. Familien-Switch `generate.cpp:3838-3853` + `model_family.hpp` — neuer Enum-Zweig genügt
28. `geometry_from_gguf` (`family_layout.hpp:31`) — Key-Mapping, für neue Familie erweiterbar
29. Layout-Tabelle `layer_tensors`/`global_tensors` (`family_layout.hpp:158-243`) — pro Familie tabellarisch
30. IQ-Decodierung `iq_kernels.cu:926-935` GU/D-Listen + `block_geometry` — quanttyp-generisch
31. `native_expert_grouped` / `native_mmvq` / `native_q8_1_quant` (`iq_kernels.hpp`) — nehmen n_expert/n_embd/n_ff als Argumente
32. `place_experts` + `hybrid_fit.hpp` + `E.ecpu` (`T*Kp*N*4`) + `k_merge_cpu` — rechenform-neutral
33. `--kv`-Modi, Session-KV-Allokation (`:2082-2100, 2335-2345`) — generisch (außer HD-256-Rotation)
34. Router-Konvention softmax→top-k→renorm(≥2^-14), shared expert mit sigmoid-Gate — Qwen-Konvention,
    aber als Code-Muster übertragbar
35. `expert_info.hpp` (#5012), `context_fit.hpp` (#5715) — header-only, form-neutral

---

## 8. Was für Gemma 4 26B-A4B zu tun wäre (Kurzbewertung)

1. **Neue Familie** `gemma4` in `model_family.hpp` + Switch-Zweig + `check_architecture_gemma4`
   (eigener Key-Satz: kein `ssm.*`, dafür `sliding_window`, `key_length_swa`, `rope` pro Layer-Typ,
   `final_logit_softcapping`).
2. **Zwei Attention-Geometrien pro Modell** (Full 16×512/KV 2×512 vs. SWA 16×256/KV 8×256): q36 hat
   eine `ModelGeometry` für alle Layer — hier braucht es per-Layer-Geometrie (Ansatz: `read_qwen35moe_layer_int`
   durch echte Per-Layer-Werte ersetzen).
3. **Attention-Kernels für HD 512** (oder 2×256-Split) + Gate-loses `attn_q` + SWA-Fenster in
   `k_attn_part*`/Softmax/KV-Allokation. Das ist der größte Brocken.
4. **Fused gate+up** im Expert-Layout (`up_off`-Semantik anpassen) und **per-Expert `.scale`**
   (NVFP4-Tail-Mechanismus wäre das Vorbild).
5. **Shared-Expert-Breite entkoppeln** (`n_ff_shexp != n_ff`, 2112 vs 704) — `geometry_checks`-Assert und
   `k_moe_out`-Formen anpassen.
6. **Router-Templates** für (128,8) erweitern (`native_router_topk_supported`, `k_route_group` NE/K,
   `hist[256]`→`hist[NE]` oder dynamisch).
7. **GDN-Zweig weglassen** (Gemma hat keins) — `layer_kind`-Regel durch Gemmas Full/SWA-Regel ersetzen;
   `full_attention_interval`-Logik (Layer 5,10,…,30 laut Metadaten) ist analog zu `is_qsa_layer`, aber mit
   anderer Periode/Phase.
8. **Softcap** in den Logits ergänzen.
9. MTP: nicht nötig (Gemma-Datei ohne nextn), `has_mtp=false` funktioniert bereits.

Realistisch ist kein „Flag umstellen“, sondern ein **Gemma-Zweig innerhalb des q36-Gerüsts**: dasselbe
Platzierungs-/Hybrid-/Graph-Gerüst, neue Layout-Tabelle, neue Attention-Kernel-Familie (HD 512 + SWA),
entkoppelte Shared-Expert-Breite, erweiterte Router-Templates.

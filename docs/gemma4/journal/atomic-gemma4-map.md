# Atomic Engine — Gemma 4 26B-A4B: Implementierungs- und Ausführungskarte

Referenz für die native mini_strata-Integration.
Quelle: `/workspace/hermes/atomic_engine` (Branch engine-development, HEAD `fb69fff02`, Remote `https://github.com/AtomicBot-ai/atomic-engine`).
Vergleichsbaum: `/workspace/hermes/gemma-4/mini_strata_clone/engine/third_party/strata-llama/src/models/gemma4.cpp` (498 Zeilen, älterer Upstream-Schnitt).
Getestetes GGUF: `/workspace/hermes/gemma-4/google_gemma-4-26B-A4B-it-Q2_K_L.gguf` (Fakten: `journal/gguf-facts.md`).
Alle Angaben mit Datei:Zeile belegt; Diff-Rohling: scratch `gemma4_diff.txt` (498 Zeilen).

---

## 0. Gesamtbild in einem Satz

Gemma 4 läuft im Atomic Engine praktisch auf **Standard-Upstream-llama.cpp-Mechanik**: MoE über `MUL_MAT_ID` auf 3D-Expert-Tensoren (fused gate_up), Hybrid-KV über `llama_kv_cache_iswa` (zwei Cache-Instanzen), SWA-Fenster über Maske + kompaktierte KV-Zeilen (`kv_rows`), CUDA über MMVQ/MMQ — **kein einziger atomic-eigener Kernel für gemma4**. Die Atomic-Spezialinfrastruktur (expert_executor, MoE-Cache, CUDA-Streaming) greift nur bei anderen Architekturen (Inkling/Qwen/LFM2).

---

## 1. Architektur-Hparams — `load_arch_hparams` (src/models/gemma4.cpp:4-41)

| Was | GGUF-Schlüssel | Code |
|---|---|---|
| SWA-Typ fest `STANDARD` | — | gemma4.cpp:5 |
| SWA-Muster pro Layer (Array, 30 Werte; 1=SWA) | `gemma4.attention.sliding_window_pattern` → `hparams.is_swa_impl` | gemma4.cpp:6; Name llama-arch.cpp:321 |
| Geteilte KV-Layer (unser GGUF: 0) | `gemma4.attention.shared_kv_layers` | gemma4.cpp:8-9; Name llama-arch.cpp:359 |
| `n_layer_kv_from_start = n_layer_all - shared` | — | gemma4.cpp:11 |
| KV-Quell-Layer der geteilten Layer: `n_layer_kv_from_start - (is_swa ? 2 : 1)` (SWA-layer liest KV des letzten SWA-Layers mit eigenem Typ, Full-layer den letzten Full-Layer) | — | gemma4.cpp:14-18 |
| Keine Pre-Attention-Skalierung (`f_attention_scale = 1.0`) | — | gemma4.cpp:12 |
| 2. RoPE-Basis (SWA): 1e4 | `gemma4.rope.freq_base_swa` | gemma4.cpp:20; Name llama-arch.cpp:397 |
| Expert-FFN-Breite 704 (Array pro Layer möglich) | `gemma4.expert_feed_forward_length` | gemma4.cpp:21; Name llama-arch.cpp:234 |
| SWA-Fenster 1024 | `gemma4.attention.sliding_window` | gemma4.cpp:22 |
| RMS-eps 1e-6 | `gemma4.attention.layer_norm_rms_epsilon` | gemma4.cpp:23 |
| Per-Layer-Embedding-Breite (unser GGUF: 0 → PLE deaktiviert) | `gemma4.embedding_length_per_layer_input` | gemma4.cpp:24; Name llama-arch.cpp:226 |
| head_dim SWA: k/v je 256 | `gemma4.attention.key_length_swa` / `value_length_swa` | gemma4.cpp:25-26; Name llama-arch.cpp:336 |
| Logit-Softcap 30 | `gemma4.final_logit_softcapping` | gemma4.cpp:27; Name llama-arch.cpp:267 |
| Bidirektionale Attention nur auf SWA-Layer (HF `use_bidirectional_attention=="vision"`; E2B/E4B immer kausal) | — | gemma4.cpp:29-32 |
| Modelltyp nach Layerzahl: 30→26B_A4B, 35→E2B, 42→E4B, 60→31B | — | gemma4.cpp:34-40 |

Arch-Registrierung: `LLM_ARCH_GEMMA4 = "gemma4"` (src/llama-arch.cpp:65).
`head_count_kv` pro Layer: Array `n_head_kv_arr`, `n_head_kv(il)` (src/llama-hparams.cpp:58-60); GQA-Ratio `n_head/n_head_kv` (llama-hparams.cpp:101-107).
head_dim pro Layer: `n_embd_head_k(il) = is_swa(il) ? n_embd_head_k_swa : n_embd_head_k_full` (llama-hparams.cpp:140-142) → 256 (SWA) / 512 (Full), passend zu GGUF `key_length` 512 / `key_length_swa` 256.
RoPE-Dimensionen: `n_rot(il) = is_swa ? n_rot_swa : n_rot_full` (llama-hparams.cpp:110-112; Felder llama-hparams.h:98-99) → GGUF `rope.dimension_count` 512 / `_swa` 256.

---

## 2. Layer-Aufbau — `load_arch_tensors` (src/models/gemma4.cpp:43-148)

Harte Annahmen: `n_embd_head_k == n_embd_head_v` und SWA-Variante ebenso (gemma4.cpp:49-54) — K und V haben also immer gleiche Breite.

- **Embeddings / tied head**: `tok_embd` [2816, vocab] Pflicht (gemma4.cpp:56); `output.weight` optional, fehlt er → `TENSOR_DUPLICATED` auf tok_embd (gemma4.cpp:58-62). Unser GGUF hat kein output.weight → tied, bestätigt.
- **PLE** (nur wenn `embedding_length_per_layer_input > 0`; unser GGUF: 0, alles null): `per_layer_tok_embd` mit `TENSOR_READ_LAZY` (gemma4.cpp:65), `per_layer_model_proj`, `per_layer_proj_norm` (gemma4.cpp:66-67).
- `output_norm` (gemma4.cpp:70).
- Pro Layer:
  - `attn_norm` (gemma4.cpp:82)
  - **QKV**: fusionierter Tensor `attn_qkv` [n_embd, heads*head + n_embd_k_gqa + n_embd_v_gqa] optional (`TENSOR_NOT_REQUIRED | TENSOR_SKIP_IF_VIRTUAL`, gemma4.cpp:85-86); sonst getrennt `wq`/`wk`/**`wv`**. `wk` nur nötig, wenn die Layer-Eigen-KV hat (`kv_flags`, gemma4.cpp:80,89); **`wv` immer optional** (`TENSOR_NOT_REQUIRED`, gemma4.cpp:90) — das ist der Fall der 5 Full-Layer ohne attn_v. Kommentar gemma4.cpp:84: „use_alternative_attention (v_proj is optional, if it's not present, use k_proj)".
  - `wo` (gemma4.cpp:92)
  - **QK-Norm**: `attn_q_norm` [head_dim] (gemma4.cpp:94), `attn_k_norm` (gemma4.cpp:95, mit `kv_flags`), `attn_post_norm` (gemma4.cpp:96)
  - `layer_output_scale` [1] optional (gemma4.cpp:98) — GGUF: vorhanden
  - **Full-Layer bekommen `rope_freqs` [head_dim/2]** (proportional RoPE), SWA-Layer nicht; erste Full-Layer-Schicht lädt, Rest `TENSOR_DUPLICATED` (gemma4.cpp:100-104)
  - Dense/shared FFN `ffn_gate/up/down` mit `n_ff(i)` = 2112 (gemma4.cpp:107,111-113) + `ffn_post_norm` (gemma4.cpp:114)
  - **MoE-Router** `ffn_gate_inp` [n_embd, 128] optional (gemma4.cpp:117-118); vorhanden → MoE-Layer
  - Router-Skalierung `.scale` [n_embd] → `ffn_gate_inp_s` Pflicht bei MoE (gemma4.cpp:122)
  - Extra-Normen bei MoE: `pre_ffw_norm_2` (`ffn_pre_norm_2`, gemma4.cpp:124), `post_ffw_norm_1` (125), `post_ffw_norm_2` (126)
  - **Expert-Tensoren (3D!)**: bevorzugt **fused** `ffn_gate_up_exps` [n_embd, 2*n_ff_exp=1408, 128] (gemma4.cpp:129); fehlt er, getrennt `ffn_gate_exps` + `ffn_up_exps` je [n_embd, 704, 128] (gemma4.cpp:131-134). `ffn_down_exps` [704, 2816, 128] Pflicht (gemma4.cpp:136).
  - PLE-Layer-Tensoren (gemma4.cpp:142-146, hier nicht aktiv).

### .scale-Tensoren der Experten
Werden **generisch** nach `load_arch_tensors` in `llama_model::load_tensors` angelegt (src/llama-model.cpp:1950-1964):
- `ffn_gate_exps.scale` / `ffn_down_exps.scale` / `ffn_up_exps.scale`, Form `{n_expert}` = [128] F32, jeweils `TENSOR_NOT_REQUIRED`.
- Konfliktprüfung: `ffn_up_exps.scale` + `ffn_gate_up_exps.weight` gleichzeitig → Fehler (llama-model.cpp:1958-1961).
- Fallback: fehlt `ffn_up_exps_s` und es gibt fused gate_up → `ffn_gate_up_exps.scale` wird als `ffn_up_exps_s` geladen (llama-model.cpp:1962-1964).
Unser GGUF: `ffn_down_exps.scale` [128] vorhanden; gate_up ohne .scale → die down-Scales werden in `build_moe_ffn` als `down_exps_s` angewendet (siehe §4).

---

## 3. Residualpfade und Normen im Graphen (src/models/gemma4.cpp:183-513)

Pro Layer `il` (Zeilen aus gemma4.cpp):

1. `cur = RMSNorm(inpL, attn_norm)` (282)
2. Q: `wqkv`-View oder `wq` (287-296); reshape [head_dim, n_head, n_rows] (300); **QK-Norm** `attn_q_norm` (302); **RoPE** `build_rope` (305)
3. K/V (nur `has_kv(il)`, 310): K aus `wqkv`-View oder `wk` (313-321); **V: `wv` fehlt → `Vcur = Kcur`** (322-324, Kommentar Zeile 324 „if v_proj is not present, use Kcur as Vcur"). K normiert mit `attn_k_norm` (332), **V zusätzlich RMSNorm mit `f_norm_rms_eps`** (333), K RoPE (338). Attention `build_attn(..., kq_b=nullptr, sinks=nullptr, v_mla=nullptr, scale=1.0)` (342-344).
   Layer ohne eigenes KV (geteilte Layer): `build_attn` mit `Kcur=Vcur=nullptr` — liest den KV-Cache des Quell-Layers via `kv_source`-Wiederverwendung (345-350; Cache-Seite: §7).
4. `attn_post_norm` (357-359), dann **Residual**: `attn_out = cur + inpL` (362)
5. FFN-Zweig (s.u. §4), danach `ffn_post_norm` (434-436) und **Residual**: `cur = cur + attn_out` (440)
6. PLE-Zweig (443-465, hier deaktiviert): gate `per_layer_inp_gate` → GELU (447-448), elementweise mit PLE-Zeile des Layers (450-458), `per_layer_proj` + `per_layer_post_norm` (459-460), Residual (464)
7. **`layer_output_scale`**: `cur = cur * out_scale` (468-471) — skaliert den kompletten Layer-Ausgang (Multiplikation mit [1]-Tensor)
8. `build_cvec` (473), `inpL = cur` (477)

Nach allen Layern: `output_norm` (484-486); `t_h_nextn` = post-norm Hidden State für MTP-Draft-Kontexte (488-493); LM-Head `output` (503).

**Logit-Softcap-Formel** (gemma4.cpp:505-509):
```
logits = 30 * tanh(logits / 30)     // scale(1/cap) → tanh → scale(cap), cap = final_logit_softcapping = 30
```
Softcap ist NUR am finalen Logit, nicht in der Attention (build_attn bekommt keine sinks/softcap-Parameter).

---

## 4. MoE-Dispatch

### 4.1 Router-Logits (gemma4.cpp:391-396)
Der Router arbeitet auf `attn_out` (nicht auf dem normierten FFN-Zweig):
```
tmp    = RMSNorm(attn_out, eps=1e-6)
tmp    = tmp * (1/sqrt(n_embd))          // 1/sqrt(2816)
tmp    = tmp * ffn_gate_inp_s            // elementweise [2816]
logits = ffn_gate_inp^T · tmp            // mul_mat → [128, n_rows]
```
(`build_moe_ffn` wird `probs_in=logits` vorgegeben, gate_inp-Argument null — gemma4.cpp:398-408.)

### 4.2 `build_moe_ffn` (src/llama-graph.cpp:2390-2887, aufgerufen gemma4.cpp:398-412)
Gemma4-Parameter: `type_op=LLM_FFN_GELU`, `norm_w=true`, `w_scale=1.0`, `gating_op=SOFTMAX`, `n_expert=128`, `n_expert_used=8` (GGUF `expert_used_count`), `exp_probs_b=nullptr`, `post_exp_norm=nullptr`.

Ablauf:
1. `probs = softmax(logits)` (llama-graph.cpp:2461-2464)
2. Kein Selection-Bias (2472-2475), keine Expert-Gruppen (2494)
3. **Top-8-Auswahl**: `selected_experts = argsort_top_k(probs, 8)` → [8, n_tokens] I32 (llama-graph.cpp:2527-2529)
4. Gewichte: `weights = get_rows(probs_3d, selected_experts)` → [1,8,n_tokens] (2540-2541)
5. **Router-Normalisierung** (`norm_w=true`, 2551-2573): `weights_sum = sum(weights)`, da `expert_weights_norm_eps == 0` (llama-hparams.h:140): Summe per `clamp(6.103515625e-5, INF)` abgesichert (2568-2570), dann `weights /= weights_sum` (2571). (F16-Klemm gegen Division durch 0.)
6. `ggml_build_forward_expand(weights)` früh, damit Top-K-MoE-Fusion greift (2585)
7. **Fused gate_up-Pfad** (2672-2692): EIN `mul_mat_id` auf `gate_up_exps` → `gate_up` [1408, 8, n_tokens]; dann **Schnitt in der Mitte**: `n_ff = ne[0]/2 = 704`; `gate = view(ne0=704, offset 0)`, `up = view(ne0=704, offset n_ff*nb[0])` (2687-2690). D.h. die 1408 Zeilen des fused Tensors sind [gate(704) | up(704)] hintereinander geschnitten — exakt so legt der Konverter sie an (gguf-facts.md Zeile 40).
8. Aktivierung GELU: `cur = geglu_split(gate, up)` = `gelu(gate) * up` (llama-graph.cpp:2790-2796; kein Clamp, da `swiglu_clamp_exp` für gemma4 0)
9. **Down**: `experts = mul_mat_id(down_exps, cur, ids, down_exps_s)` → [2816, 8, n_tokens] (2817-2819); `down_exps_s` [128] wird backend-intern pro Experte angewendet (cb „ffn_moe_down_scaled", 2833-2835)
10. **Router-Gewichte drauf**: `experts *= weights` (2846-2848)
11. **Aggregation**: 8 Views [2816, n_tokens] (2856-2862), dann kaskadierte Addition `moe_out = v0+v1+...+v7` (2866-2872) → `ffn_moe_out`

### 4.3 Shared/dense FFN-Addition (gemma4.cpp:367-419)
MoE-Layer fahren ZWEI parallele Zweige aus `attn_out`:
- Shared-FFN: `ffn_norm` → `build_ffn(up/gate/down, GELU, PAR)` (374-379) → `ffn_post_norm_1` (380-382) → `cur_mlp`
- Expert-FFN: `ffn_pre_norm_2` (386-388) → `build_moe_ffn` (398-412) → `ffn_post_norm_2` (413-415) → `cur_moe`
- Kombination: `cur = cur_mlp + cur_moe` (418) — shared expert wird **additiv** beigesteuert, nicht geroutet.
Nicht-MoE-Layer (ffn_gate_inp fehlt): normaler `build_ffn` (420-432). Beim 26B-A4B sind alle 30 Layer MoE (Router-Tensor vorhanden).

---

## 5. `-cmoe` — exakte Semantik

- Argumentdefinition: `common/arg.cpp:2735-2740`: `{"-cmoe", "--cpu-moe"}` — „keep all Mixture of Experts (MoE) weights in the CPU". Umsetzung: push `llm_ffn_exps_cpu_override()` in `params.tensor_buft_overrides`.
- Override-Helfer: `common/common.h:1306`: Regex `\.ffn_(up|down|gate|gate_up)_(ch|)exps`; `common.h:1314-1316`: Override auf `ggml_backend_cpu_buffer_type()`.
- `-ncmoe N` (arg.cpp:2742-2751): nur die ersten N Layer via `llm_add_n_cpu_ffn_overrides` (common.h:1318+).
- Anwendung im Loader: `src/llama-model-loader.cpp:1339-1365`: Regex über Tensor-Namen (`blk.N.ffn_gate_up_exps.weight` etc.); CPU-Override → `select_weight_buft(..., buft_list_cpu)`; Warnung bei mmap+CPU-Override (1349-1355).
- Effect: die 3D-Expert-Tensoren (`ffn_gate_up_exps`, `ffn_down_exps`) bekommen **Host-/mmap-Pages statt VRAM**; die dichte Seite (Attention, shared FFN, Router, Normen) bleibt wie gehabt per Layer-Offload auf der GPU.
- Draft-Modelle separat: `--spec-draft-cpu-moe` (arg.cpp:4251-4264).

## 6. Tensor-Offload-Politik und `--no-op-offload`

**Standard-Zuweisung** (`llama_model::load_tensors`, src/llama-model.cpp:1765-1870):
- `-ngl 99` → `n_gpu_layers = 99` (llama-model.cpp:2679-2681), `i_gpu_start = max(n_layer_all+1-99, 0) = 0` (1849) → **alle 30 Layer + Output-Schicht der GPU zugewiesen** (`get_layer_buft_list`, 1851-1859), Split über freie VRAM-Menge bei mehreren Devices.
- **Input-Layer (tok_embd, PLE, per_layer_proj) bleibt immer CPU** (1868-1870: „there is very little benefit to offloading the input layer").
- Mit `-cmoe` werden daraus die Expert-Tensoren per Regex auf CPU zurückgeholt (siehe §5) — Endzustand im Testlauf: **GPU = Attention + shared FFN + Router + Normen aller 30 Layer (~1,8 GB dichte Seite); CPU/mmap = alle 128×30 Experten (~9,3 GB)**.
- `per_layer_tok_embd` wäre zusätzlich `TENSOR_READ_LAZY` (gemma4.cpp:65) — mmap-Lesezugriff statt Vollast; hier PLE=0, irrelevant.
- **MoE-Cache** (optional, src/llama-moe-cache.h:34-37): hält „kürzlich und wiederholt benutzte" Experten von CPU-Layern in einem GPU-Buffer; aktiv erst mit `--moe-cache-mib N` (common/arg.cpp:2818-2827), Default 0 (common/common.h:633). Im gemma4-Testlauf nicht gesetzt → Experten werden pro Token per `MUL_MAT_ID` direkt aus dem Host-Tensor gelesen (ids-basiertes Gather, kein Upload).
- `--no-op_offload`-Semantik: `common/arg.cpp:3010-3013` setzt `params.no_op_offload`; `common/common.cpp:1828`: `cparams.op_offload = !no_op_offload`. `op_offload` steuert, ob **Operationen auf Host-Tensoren zur GPU gezogen** werden (Scheduler-Entscheidung, llama-context.cpp:415, 924). `--no-op-offload` = Operationen auf CPU-Tensoren bleiben auf der CPU — d.h. die Router-/Gewichts- und Aggregations-Operationen der CPU-Experten werden nicht künstlich auf die GPU migriert; die MUL_MAT_IDs mit Host-src0 laufen im CPU-Backend.
- Atomic-Budget-Gegenteil: die Atomic-„CUDA streaming"-Budget-Funktion (`common/atomic-budget.cpp:30`) **verlangt** `op_offload` (`require(!p.no_op_offload, "CUDA streaming requires op offload to preserve boundary reduction")`) und verbietet `-cmoe`-Overrides (atomic-budget.cpp:36-38), MoE-Cache (33) und verlangt 2-GPU-Setup — für unsere 1×A4000-Konfiguration ist das irrelevant; der gemma4-Lauf nutzt den klassischen Pfad.

---

## 7. KV-Cache: Sliding Window für gemma4

**Typ/Schlüssel**: `llama_kv_cache_iswa` (src/llama-kv-cache-iswa.h:12-13: „utilizes two instances of llama_kv_cache — the first for the non-SWA layers, the second for the SWA layers").

Auswahl: `llama_model::create_memory` (src/llama-model.cpp:3571-3608): `hparams.swa_type != NONE` → `llama_kv_cache_iswa` (3594-3608; der `GEMMA4_ASSISTANT`-Zweig 3576-3592 nutzt zusätzlich `share` auf den Cache eines anderen Modells).
**Layer-Wiederverwendung** für gemma4/gemma3n: `reuse = has_kv(il) ? -1 : kv_source(il)` (llama-model.cpp:3558-3562) — geteilte Layer schreiben nichts, sie lesen den Cache des Quell-Layers (bei shared_kv_layers=0 im 26B-GGUF: alle Layer haben eigenes KV, `has_kv(il) = kv_source(il)==il`, llama-hparams.cpp:336-337, `kv_source` 339-345).

**Cache-Größen** (src/llama-kv-cache-iswa.cpp:68-110):
- `size_base = kv_size` (= `cparams.n_ctx_seq`) für die 5 Full-Layer (llama-kv-cache-iswa.cpp:68, 96-101)
- `size_swa = GGML_PAD(min(kv_size, n_swa*(unified ? n_seq_max : 1) + n_ubatch), 256)` (llama-kv-cache-iswa.cpp:71-74) → **SWA-Cache hält nur ~1024+Batch Zellen pro Sequenz**, auf 256 gepolstert
- `--swa-full` (common/arg.cpp:1673-1679) setzt `size_swa = size_base` (llama-kv-cache-iswa.cpp:76-82) — Warnung „using full-size SWA cache"
- SWA-Instanz bekommt `n_swa` + `swa_type` mit (105-110), Basis-Instanz `0/NONE` (98-101)

**Fenster-Halbierung pro Batch** (src/llama-kv-cache.cpp):
- `get_kv_rows_slices` (1343-1372): pro Slice `p_min = p - n_swa + 1` (STANDARD, Zeile 1370) — Zellen unterhalb `p_min` sind für alle Tokens des Slices maskiert
- `get_n_kv_rows` (1374+): zählt nutzbare Zellen; die Attention liest K/V über **kompaktierte `kv_rows`** (Gather), nicht über den vollen Cache
- Masken: `set_input_attn_mask_impl` mit Template-Flag `swa` (llama-kv-cache.cpp:1701, 1846-1852, 1890-1891): `is_masked_swa(n_swa, swa_type, p0, p1)` setzt -INF für `p1 - p0 >= n_swa` (llama-hparams.h:564-577, STANDARD-Zweig 572-575)
- Graph-seitig: `build_attn_inp_kv_iswa` (llama-graph.cpp:4212-4240) baut pro Cache-Instanz `self_k_idxs`/`self_v_idxs` (set_rows-Ziel), `self_attn_mask` und `self_attn_mask_swa`; `build_attn` wählt pro Layer `is_swa ? mask_swa : mask` (llama-graph.cpp:3463-3466, 3997-4000, 4047-4048)

**Flash-Attention mit `-fa on`**: Das Fenster ist **kein eigener FA-Kernel-Mechanismus**, sondern:
1. F16-Maske (FA verlangt f16-Masken, llama-graph.cpp:3422) mit -INF außerhalb des Fensters, und
2. `kv_rows`-Gather: nur die Zellen ab `p_min` werden von der MMA-Kernel-Variante gelesen — „only the MMA kernel reads K/V through kv_rows" (ggml/src/ggml-cuda/fattn.cu:676-677; sparse gather (DKQ,DV,1,8) bei GQA>4, fattn.cu:695-698).
3. Kernel-Auswahl unterstützt head_dim 512 der Full-Layer: `case 512` mit Bedingungen `V->ne[0]==K->ne[0]` und GQA-Opt (fattn.cu:648-656); 256er SWA-Köpfe über `%64==0`-Vektor-/MMA-Pfade (fattn.cu:688-690).
4. KV-Typen q4_0 (`-ctk q4_0 -ctv q4_0`, common/arg.cpp:2421, 2434) sind FA-unterstützt (`ggml_cuda_fattn_kv_type_supported`, fattn.cu:665-666).
5. Attention-seitiger Logit-Softcap (op_params, fattn.cu:141-143, 678-681) wird von gemma4 **nicht** benutzt (Softcap sitzt am Logit, §3); die Softcap-FA-Kernel sind ohnehin nur für head 128/256 kompiliert (fattn.cu:678-681).

---

## 8. RoPE-Varianten

- Zwei Basen: `freq_base = is_swa(il) ? rope_freq_base_train_swa (1e4) : cparams.rope_freq_base (1e6)` — `llama_model::get_rope_freq_base` (src/llama-model.cpp:3045-3047); analog `freq_scale` (3049-3051). Default `rope_freq_base_train_swa = 10000` (llama-hparams.h:170).
- Full-Layer zusätzlich **proportionale RoPE-Faktoren** `rope_freqs` [head_dim/2] (gemma4.cpp:100-104; Auswahl `get_rope_factors`: Tensor vorhanden → benutzen, llama-model.cpp:3056-3068).
- Anwendung im Graph über `build_rope` (llama-graph.cpp:1804-1806 → `build_rope_impl` 1785), das `model.get_rope_params(cparams, il)` pro Layer auflöst (llama-model.cpp:3015-3030).
- n_rot pro Layer: 512 (Full) / 256 (SWA) → der nicht-rotierte Rest der Köpfe bleibt ungedreht (n_offs, llama-model.cpp:3018).

---

## 9. CUDA-Backend: Mul-Mat-ID / MoE-Kernel für Q2_K und Q4_0

Dispatch in `ggml_cuda_mul_mat_id` (ggml/src/ggml-cuda/ggml-cuda.cu:2696-2760):
1. **MMVQ** (decode, wenige Tokens): quantized src0 und `ne2 <= get_mmvq_mmid_max_batch(type, cc)` (2715-2722). Für sm_86 (Turing-Plus-Tabelle): **Q2_K max 7 Tokens** (mmvq.cu:185-197, `case GGML_TYPE_Q2_K: return 7`), Q4_0 → Default `MMVQ_MAX_BATCH_SIZE` (32). Vektor-Kernel `vec_dot_q2_K_q8_1` (mmvq.cu:47), Dekod-Variante `VDR_Q2_K_Q8_1_MMVQ` (mmvq.cu:76).
2. **Few-Row-MMQ** `ggml_cuda_should_use_mmq_few` (ggml-cuda.cu:2711, 2737-2740): Datei `mmq-few.cu` — Upstream-Feature (Git-Historie: „CUDA: few-row MMQ for MUL_MAT_ID (#32065)"), bis ~24 Tokens.
3. **MMQ** (prefill, große Token-Zahl): `ggml_cuda_should_use_mmq(src0->type, cc, ne12, n_experts=ne02)` → `ggml_cuda_mul_mat_q` (2748-2751); Q4_0 mit Q8-Akkumulation (mmq.cu:16-17).
4. **Fallback-Sortierpfad** (2762+): ids→sorted per Host-Synchronisation, `get_rows_cuda` + normale MMQ — nur wenn keiner der obigen passt; deaktiviert CUDA-Graphen (`ggml_cuda_mul_mat_id_needs_sync`, 2657-2694).
5. **Fusion**: MUL_MAT_ID+GLU-Fusion für MoE gate/up (ggml-cuda.cu:4226-4247 `mul_mat_id_glu_ops`), Scale-Erkennung `ggml_cuda_get_mul_mat_id_scale` (2500+, 4945-4947, 5798-5799).
6. **Keine atomic-eigenen MoE-Kernel**: `mmid.cu` (ids-Helfer, Zeile 71), mmq/mmvq/mmf sind Upstream; `mmf` (fp16) greift für quantisierte Experten nicht. Die Atomic-Expert-Infrastruktur (`llama-expert-executor.*`, `llama-expert-*.h` im src-Verzeichnis) wird in `build_moe_ffn` nur für `LLFM2MOE`, `QWEN4EXP`, `QWEN35MOE`-Profile, `INKLING2_LOOP` und `QWEN35` aktiv (llama-graph.cpp:2413-2427, 2634-2666) — **Gemma4 läuft an all dem vorbei** auf klassischem `MUL_MAT_ID`.

Konsequenz für mini_strata: Q2_K-gate_up + Q4_0-down + `MUL_MAT_ID` + ids [8,n_tokens] + `.scale`-Handling ist der komplette MoE-Vertrag; MMVQ(≤7)/MMQ(>7) sind die Decode/Prefill-Pfade.

---

## 10. Diff atomic_engine/gemma4.cpp vs. vendierter strata-llama-Stand

Vendierter Stand (498 Z.) = älterer Upstream-Schnitt; atomic (694 Z.) = deutlich neuerer Upstream-Stand + Feinschliff. Kein Hinweis, dass der vendierte Schnitt strata-eigene Änderungen trägt; die Unterschiede sind **Zeitunterschied, nicht Atomic-Eigenbau**. Wesentliche Änderungen (Diff-Datei gemma4_diff.txt):

1. **`kv_source_impl`-Belegung** für geteilte Layer (atomic 14-18) — vendiert fehlt sie (damit ist der vendierte Stand für shared_kv_layers>0-GGUFs unvollständig; bei shared=0 neutral).
2. **`prune_shared`-Mechanismus** (atomic 160-181, 220-271, 480-482, 610-694): vor dem ersten KV-geteilten Layer werden Nicht-Output-Token-Zeilen samt Masken herausgeprunt (`llm_graph_input_gemma4_prune`), `n_rows` statt `n_tokens` in Q/PLE-Berechnungen — Prompt-Beschleunigung, vendiert nur als TODO-Kommentar („strip unused token right after the last KV layer").
3. **`build_rope`-Abstraktion** statt direktem `ggml_rope_ext` mit manuell übergebenen freq_base/factors — RoPE-Parameter kommen jetzt pro Layer aus `get_rope_params` (atomic 305, 338).
4. **PLE-Eingabe als eigene Input-Klasse** `llm_graph_input_gemma4_ple` mit `llama_prefetch_rows` (Warmup der mmap-Zeilen, atomic 515-547) statt nacktem `llm_graph_input_embd`; Multimodal-Padding jetzt `get_rows` auf Token 0 statt View+Cast (564-574).
5. **Skala-Faltung in PLE**: `per_layer_input_scale` in `proj_norm_w`, `per_layer_projection_scale` in den RMS-eps (atomic 587-599) statt extra `ggml_scale`-Ops; `tok_embd_scale = sqrt(n_embd_per_layer)/sqrt(2)` (210-213); `ggml_permute` ohne `cont` (607).
6. **MTP/Helfer**: `crop_before_nextn`/`crop_after_nextn` (llama-graph.h:1182-1188) statt `cparams.embeddings_nextn_masked`-Handarbeit; `h_nextn`-Export (488-493) existiert in beiden, atomic mit Kommentar.
7. **Graph-Konstruktor** ohne `model`-Argument (neue llm_graph_context-Basis), `build_inp_embd(tok_embd, sqrt(n_embd))` mit eingebauter Skalierung.
8. `gemma4_view_2d_slice` nutzt `x->nb[1]/x->nb[2]` statt berechneter Row-Größen (155-158) — korrekt auch für quantisierte/verschobene Layouts.
9. vendiert: `ggml_build_forward_expand(gf, cur)` am Graph-Ende, atomic nicht (implizit).

**Für mini_strata relevant**: Die vendierte Fassung ist funktional vollständig für shared=0-GGUFs (unser Fall); die atomic-Fassung bringt Decode-/Prefill-Optimierungen (PLE-Prefetch, prune) und die korrekte `nb`-View-Berechnung.

---

## 11. gemma4-assistant.cpp — was ist das?

src/models/gemma4-assistant.cpp (197 Z.), Architektur `gemma4-assistant` (llama-arch.cpp:66). Es ist ein **MTP-artiges Assistenz-/Draft-Modul für Gemma 4** (nextn-Drafter), kein Bestandteil des 26B-GGUF:

- Eigener kleiner Transformer: `n_layer_nextn` Layer mit Q-only-Attention (wq, wo, q_norm, post_norm), dense FFN, `out_scale` (gemma4-assistant.cpp:60-77).
- Eingang: `concat(target_tok_embd[token], h)` → `nextn_proj_pre` [2*n_embd_backbone, n_embd] (44, 120-124); `h` = Hidden State des Zielmodells (`build_inp_embd_state`, 105-108; Zielmodell via `cparams.ctx_other`, 117-122).
- **Geteilter KV-Cache mit dem Zielmodell**: share-Callback — SWA-Draft-Layer lesen den SWA-Cache des Zielmodells-Layer `n-2`, Full-Draft-Layer den Full-Cache `n-1` (llama-model.cpp:3576-3592).
- Ausgang: Logits über tied `output` + `h_nextn = nextn_proj_post(cur)` [n_embd_backbone] für die nächste Draft-Runde (191-195).
- GGUF-Signaturen: `embedding_length_out` ≠ `embedding_length` Pflicht (31-33), optionale `masked_embd_centroids/ordering` (39-40).
- **Unser GGUF ist `gemma4` ohne nextn-Tensoren** → Modul für uns nur relevant, wenn man Speculative Decoding mit einem separaten Assistant-GGUF anbinden will; für die Basis-Integration ignorierbar.

---

## 12. Zusammenfassung für die mini_strata-Integration

1. **Modellvertrag** (alles GGUF-gesteuert): `sliding_window_pattern`-Array + `shared_kv_layers` (0) + `head_count_kv`-Array + zwei head_dims (512/256) + zwei RoPE-Basen (1e6/1e4) + `rope_freqs` nur Full-Layer + Softcap 30 am Logit + tied Embeddings + optionale V-Projektion (fehlt → `V = RMSNorm(K)`).
2. **MoE-Vertrag**: Router `rms_norm(attn_out)/sqrt(2816) * gate_inp_s → gate_inp` → softmax → argsort top-8 → Gewichte/summe (clamp 6.1e-5); fused `gate_up_exps` [2816,1408,128] Q2_K mit Mittel-Schnitt gate|up je 704; `geglu`; `down_exps` Q4_0 + per-Experte `.scale[128]`; gewichtete Summe der 8 Experten; plus paralleler shared FFN (2112, GELU) mit `post_ffw_norm_1/2`; `layer_output_scale` hintendrauf.
3. **KV-Vertrag**: zwei Caches (Full: n_ctx, SWA: ~1024+Batch, pad 256), Fenster über Maske (`p1-p0 >= 1024 → -INF`) + `kv_rows`-Kompaktierung (`p_min = p-1023`); FA liest SWA über Gather.
4. **Offload-Vertrag**: dichte Seite GPU, Experten CPU (`-cmoe`-Regex `\.ffn_(up|down|gate|gate_up)_(ch|)exps`), Input-Layer immer CPU; `--no-op-offload` hält Host-Tensor-Ops auf der CPU.
5. **CUDA-Vertrag**: `MUL_MAT_ID` mit ids [8,n_tokens]; Decode ≤7 Tokens Q2_K via MMVQ, mehr via few-row-MMQ/MMQ; Q4_0-down analog; keine Spezialkernel nötig.
6. **Atomic-Eigenbau ist für gemma4 nicht nötig** — expert_executor/MoE-Cache/CUDA-Streaming sind andere Architekturen; der vendierte strata-Schnitt reicht funktional, die atomic-Fassung liefert die neueren Optimierungen (PLE-Prefetch, prune_shared, nb-basierte Views, build_rope).

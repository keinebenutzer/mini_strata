# Gemma 4 26B-A4B (gemma4) — Architektur-Spezifikation aus dem vendierten llama.cpp / gguf-py

Quelle: `/work/hermes/home/strata_clone/engine/third_party/strata-llama` (Engine-C++) und
`.../strata-gguf-py` (Konverter). Alle Angaben mit Datei:Zeile belegt. Zielmodell-Metadaten:
30 Layer, n_embd 2816, 16 Q-Köpfe, head_dim 512 (full) / 256 (SWA), 128 Experten / top-8,
expert_ffn 704, shared-FFN 2112, window 1024, softcap 30.

Modelltyp-Erkennung: `n_layer()==30 → LLM_TYPE_26B_A4B` (gemma4.cpp:27-33); Arch-String
`"gemma4"` (llama-arch.cpp:59), Assistant-Arch `"gemma4-assistant"` (llama-arch.cpp:60).

---

## 1. Layer-Aufbau: Normen, Residualpfade, layer_output_scale

**Grundmuster: Post-Norm-Residualarchitektur** (Norm *nach* Sublayer, *vor* der Residual-Addition),
zusaetzlich Pre-Normen vor jedem Sublayer. Alle Normen sind RMSNorm mit `eps = 1e-6`
(`layer_norm_rms_epsilon`, geladen in gemma4.cpp:16).

Graph pro Layer (gemma4.cpp:184-402):

1. `cur = RMSNorm(inpL, attn_norm)` (gemma4.cpp:198) — Pre-Norm Attention.
2. Attention (Q/K/V, s.u.) → `wo` (gemma4.cpp:266-274).
3. `cur = RMSNorm(cur, attn_post_norm)` — GGUF-Tensor `post_attention_norm`
   (gemma4.cpp:282-285; Tensorname-Mapping llama-arch.cpp:458).
4. `attn_out = cur + inpL` — Residual nach Attention (gemma4.cpp:287).
5. FFN-Zweig (MoE-Layer, gemma4.cpp:291-344):
   - **Shared/dense FFN**: `cur_mlp = RMSNorm(attn_out, ffn_norm)` → GEGLU mit
     `ffn_up/ffn_gate/ffn_down` (2112) → `cur_mlp = RMSNorm(cur_mlp, post_ffw_norm_1)`
     (gemma4.cpp:294-308).
   - **Routed MoE**: `cur_moe = RMSNorm(attn_out, pre_ffw_norm_2)` → Router + Top-8-Experten
     (s.u.) → `cur_moe = RMSNorm(cur_moe, post_ffw_norm_2)` (gemma4.cpp:311-341).
   - `cur = cur_mlp + cur_moe` (gemma4.cpp:343).
6. `cur = RMSNorm(cur, ffn_post_norm)` — GGUF `post_ffw_norm`, normiert die **kombinierte**
   FFN-Ausgabe (gemma4.cpp:359-362).
7. `cur = cur + attn_out` — Residual nach FFN (gemma4.cpp:365).
8. Per-Layer-Embedding-Zweig (PLE), nur wenn `n_embd_per_layer > 0` — hier **deaktiviert**
   (`embedding_length_per_layer_input = 0`): `gate = GELU(Linear(cur)) * inp_per_layer[il]`
   → `per_layer_proj` → RMSNorm(`per_layer_post_norm`) → Residual (gemma4.cpp:368-389).
9. `cur = cur * layer_output_scale` — pro Layer ein Skalar (Tensor `layer_output_scale`,
   Form {1}, gemma4.cpp:91, 392-395; HF-Name `layer_scalar`, tensor_mapping.py:747).
   Semantik: **per-layer residual scaling** (LayerScale): skaliert den kompletten
   Layer-Ausgang nach der Residual-Addition, bevor er in den naechsten Layer geht.
10. Nach allen Layern: `cur = RMSNorm(cur, output_norm)` (gemma4.cpp:405-407).

Bedeutung der drei extra Normen: `post_ffw_norm_1` normiert den **shared-expert-Zweig**,
`post_ffw_norm_2` den **gerouteten Experten-Zweig** (je separat, bevor sie addiert werden),
`post_ffw_norm` normiert das Endergebnis beider Zweige vor dem Residual-Add. Das ist die
Gemma-typische "E2A"-artige Doppelzweig-FFN-Struktur (shared + routed mit je eigener
Post-Norm), keine Per-Layer-Residual-Scaling-Norm — dafuer ist `layer_output_scale` da.

Wichtige Details:
- Embedding-Input wird mit `sqrt(n_embd)` skaliert (Token-Pfad), rohe Embeddings (Bild) mit 1.0
  (gemma4.cpp:164).
- Norm-Gewichte werden **unveraendert** gespeichert: `norm_shift() = 0.0` (gemma.py:636-638) —
  anders als Gemma3, wo `+1.0` aufgelegt wird (gemma.py:130-131, 172-177). RMSNorm also als
  klassisch `x*w/rms(x^2+eps)` (build_norm LLM_NORM_RMS, llama-graph.cpp).
- lm_head optional: fehlt `output.weight`, wird `tok_embd` geteilt (gemma4.cpp:49-53).

---

## 2. MoE-Routing

Router-Berechnung (gemma4.cpp:316-321) — der Router arbeitet auf `attn_out`
(Residual-Strom), **nicht** auf dem normierten `cur`:

```
tmp    = RMSNorm(attn_out, eps=1e-6)            # ohne Gewichte
tmp   *= 1/sqrt(n_embd)                          # n_embd = 2816
tmp   *= ffn_gate_inp_s                          # router.scale, Vektor [2816] pro Eingangs-Dim
logits = ffn_gate_inp^T @ tmp                    # [128, n_tokens]
```

- Gating-Funktion: **Softmax** ueber alle 128 Experten
  (`LLAMA_EXPERT_GATING_FUNC_TYPE_SOFTMAX`, gemma4.cpp:332; Ausfuehrung
  `ggml_soft_max` in llama-graph.cpp:2046-2049). Kein Sigmoid.
- Top-8-Auswahl: `ggml_argsort_top_k(selection_probs, n_expert_used=8)`
  (llama-graph.cpp:2113; `expert_used_count` per Layer geladen, llama-model.cpp:1264-1265).
  Keine Gruppen-Routing (`n_expert_groups == 1`), kein Auswahl-Bias (`exp_probs_b = nullptr`,
  gemma4.cpp:328).
- **Renormalisierung: ja.** `norm_w = true` (gemma4.cpp:330): Gewichte der 8 ausgewaehlten
  Experten werden durch ihre Summe dividiert (Summe bei 6.1e-5 geclampt), `w_scale = 1.0`
  (llama-graph.cpp:2137-2155).
- Gewichte werden auf den **down-Ausgang** jedes Experten multipliziert
  (llama-graph.cpp:2313-2315), dann uber die 8 Experten aufsummiert
  (llama-graph.cpp:2320-2345).
- Shared/dense FFN (2112) wird **parallel** aus `attn_out` berechnet (siehe Abschnitt 1) und
  nach je eigener Post-Norm mit dem MoE-Ergebnis **addiert** (gemma4.cpp:343).
  Kommentar gemma4.cpp:102: "for expert layers, we use normal FFN as shared expert".
- MoE-Layer-Erkennung: `ffn_gate_inp` vorhanden → MoE-Layer (`TENSOR_NOT_REQUIRED`,
  gemma4.cpp:110-111).
- `.scale`-Tensoren:
  - `blk.N.ffn_gate_inp.scale` [2816] = HF `router.scale`: per-Eingangs-Dim-Multiplikator vor
    der Router-Matrix (gemma4.cpp:115, 319; Konverter gemma.py:799-802).
  - `blk.N.ffn_down_exps.scale` [128] = HF `router.per_expert_scale`: **per-Experte-Skalar**
    auf den down_proj-Ausgang; wird in `build_lora_mm_id` per selected-expert-Index auf die
    down-Ausgabe multipliziert (llama-graph.cpp:1553-1562, 2304-2310; Konverter-Kommentar
    gemma.py:803-807: "mathematically equivalent to a per-expert scalar on the down_proj
    output"; Laden llama-model.cpp:1615-1617).

---

## 3. Expert-Tensor-Layout

- `ffn_gate_up_exps`: GGUF-Form `[2816, 1408, 128]` = `[n_embd, 2*n_ff_exp, n_expert]`
  (gemma4.cpp:122). **Der Experten-Index ist die 3. GGUF-Achse (ne[2])**; 2D-Slices werden per
  `ggml_view_2d` mit Offset `idx * ne[0]*ne[1]` gezogen (gemma4_view_2d_slice,
  gemma4.cpp:147-152).
- Fused gate_up = **gate zuerst, dann up, nicht interleaved**:
  - Konverter: HF `model.layers.{bid}.experts.gate_up_proj` (tensor_mapping.py:619-620);
    Fallback-Fusion `torch.cat([gate, up], dim=1)` → `(n_expert, 2*n_ff, n_embd)`
    (base.py:674-690, Schalter `--fuse-gate-up-exps`, convert_hf_to_gguf.py:295).
  - Engine: nach `mul_mat_id` wird `gate = view[0 : n_ff]`, `up = view[n_ff*nb[0] : ]`
    (llama-graph.cpp:2171-2185). Also Spalten 0..703 = gate, 704..1407 = up.
- `ffn_down_exps`: Form `[704, 2816, 128]` = `[n_ff_exp, n_embd, n_expert]` (gemma4.cpp:129).
- Anwendung im MoE-Layer: `ggml_mul_mat_id(w_3d, cur_3d, selected_experts)` waehlt pro Token
  die Expertscheibe der ausgewaehlten Experten (llama-graph.cpp:1545-1583, 2171-2210);
  Ergebnis `[n_ff*2, 8, n_tokens]` bzw. `[n_embd, 8, n_tokens]`.
- Aktivierung Experten: `LLM_FFN_GELU` + `LLM_FFN_PAR` → `ggml_geglu_split(gate, up) =
  gelu_tanh(gate_out) * up_out` (gemma4.cpp:330, 356; llama-graph.cpp:2267-2271;
  GELU-Tanh-Approximation `0.5x(1+tanh(sqrt(2/pi)(x+0.044715x^3)))`, ggml-cpu/vec.h:968-970,
  1430-1433). Shared-FFN nutzt dieselbe GEGLU-Form (gemma4.cpp:299-304).
- Per-Experte-Skalierung ueber `down_exps_s` (siehe Abschnitt 2); bei fused gate_up existiert
  kein separater gate/up-scale-Ladepfad (llama-model.cpp:1612-1619).

---

## 4. Attention

- **SWA-Zuordnung**: `attention.sliding_window_pattern` ist ein Bool-Array pro Layer →
  `is_swa_impl` (gemma4.cpp:5; `is_swa(il)` llama-hparams.cpp:289-295). `true` = sliding
  window (Fenster `attention.sliding_window = 1024` → `hparams.n_swa`, gemma4.cpp:15),
  `false` = full attention. Konverter schreibt das aus HF `layer_types`
  (`"sliding_attention"` → true, gemma.py:680-681; Key
  `gemma4.attention.sliding_window_pattern`, constants.py:217, llama-arch.cpp:274).
- **head_dim pro Layer**: full-Layer 512 (`attention.key_length/value_length`),
  SWA-Layer 256 (`attention.key_length_swa/value_length_swa`); Zugriff
  `n_embd_head_k(il) = is_swa ? swa : full` (llama-hparams.cpp:143-153; geladen
  llama-model.cpp:1369-1402; Konverter gemma.py:695-700). Assert: `n_embd_head_k ==
  n_embd_head_v` pro Variante (gemma4.cpp:42-47).
- **head_count 16** fuer alle Layer; `attention.head_count_kv` ist ein **per-Layer-Array**
  (30 i32): SWA-Layer `num_key_value_heads`, full-Layer `num_global_key_value_heads`
  (gemma.py:714-725; geladen als Array llama-model.cpp:1334). Q-Dimension pro Layer:
  `16*head_dim` (8192 full / 4096 swa), K/V: `n_head_kv*head_dim`.
- **QK-Norm**: `attn_q_norm`/`attn_k_norm` = RMSNorm ueber head_dim **mit** Gewichten
  (gemma4.cpp:224, 255). Zusaetzlich: **V wird RMS-normiert ohne Gewichte**
  (`ggml_rms_norm(Vcur, eps)`, gemma4.cpp:256).
- **RoPE**: Typ NEOX (Paare `(i, i + n_rot/2)`; GEMMA4 faellt in den NEOX-Zweig,
  llama-model.cpp:3006-3011 → `LLAMA_ROPE_TYPE_NEOX`).
  - Full-Layer: `freq_base = 1e6` (`rope.freq_base`), `n_rot_full = 512`
    (`rope.dimension_count`, gemma.py:729-731). HF nutzt "proportional"-RoPE mit
    `partial_rotary_factor = 0.25`: nur 64 von 256 Paaren rotieren. Umsetzung:
    `rope_freqs`-Tensor (nur full-Layer, dupliziert; gemma4.cpp:95-97, 201-205) mit
    Werten `[1.0]*64 + [1e30]*192` (gemma.py:734-761); in ggml wird die Frequenz durch
    `theta/freq_factor` geteilt (ggml-cpu/ops.cpp:5981-5987), `1e30` ⇒ `theta≈0` ⇒
    cos=1/sin=0 ⇒ Identitaet fuer die nicht-rotierten Paare. Grund des Tricks: HF-Reihenfolge
    `cc000000ss000000` passt nicht zur NEOX-Reihenfolge `ccss0000...` und die Head-Anordnung
    darf nicht umgebaut werden (use_alternative_attention), gemma.py:735-739.
  - SWA-Layer: `freq_base_swa = 1e4` (`rope.freq_base_swa` → `rope_freq_base_train_swa`,
    gemma4.cpp:13; Auswahl pro Layer `get_rope_freq_base` llama-model.cpp:2251-2252),
    `n_rot_swa = 256` (`rope.dimension_count_swa`, volle Rotation, partial factor 1.0,
    gemma.py:728-732), keine freq_factors.
- **Attention-Skalierung**: `f_attention_scale = 1.0` — **kein** `1/sqrt(head_dim)` auf den
  QK-Logits (gemma4.cpp:11 "Gemma4 uses self.scaling = 1.0"; kq_scale fliesst in
  `soft_max_ext`/flash-attn, llama-graph.cpp:2697, 2723). Kein Attention-Softcap
  (`attn_logit_softcapping` existiert nicht, gemma.py:152).
- **Final logit_softcapping**: `logits = 30 * tanh(logits / 30)` (gemma4.cpp:426-430;
  Key `final_logit_softcapping`, gemma4.cpp:20).
- **shared_kv_layers** (`attention.shared_kv_layers = 0`):
  `n_layer_kv_from_start = n_layer_all - shared` (gemma4.cpp:7-10). Layer `il >=
  n_layer_kv_from_start` bekommen **keinen eigenen KV-Cache** und wiederverwenden den KV von
  Layer `n_layer_kv_from_start - (2 wenn SWA, sonst 1)` (reuse-Callback,
  llama-model.cpp:2658-2667; `has_kv` llama-hparams.cpp:320-329; im Graph:
  `build_attn(..., Kcur=nullptr, Vcur=nullptr)` nutzt nur Cache, gemma4.cpp:269-274).
  Wert 0 ⇒ alle 30 Layer haben eigenen KV.
- **KV-Speicher**: iSWA-Hybrid (`build_attn_inp_kv_iswa`, gemma4.cpp:171): zwei getrennte
  llama_kv_cache-Instanzen — `base` (full layers, volles Kontext) und `swa` (rollendes
  Fenster n_swa=1024) (llama-kv-cache-iswa.cpp:95-107; build_attn-Variante mit separatem
  K- und V-Cache, llama-graph.cpp:3077-3163).
- **non_causal_type = SWA_ONLY**: bei Multimodal-Input (HF `use_bidirectional_attention ==
  "vision"`) sind nur SWA-Layer bidirektional, dense/full-Layer bleiben causal; E2B/E4B sind
  immer causal (gemma4.cpp:22-25).
- `use_alternative_attention`: `attn_v` optional; fehlt er, wird K als V benutzt
  (gemma4.cpp:77, 83, 245-247). Im Zielmodell ist `attn_v` vorhanden.

---

## 5. MTP / nextn / Assistant-Modul

Ja — separate Architektur `gemma4-assistant` (gemma4-assistant.cpp), ein MTP-Drafter
("nextn"):

- Konverter: `Gemma4AssistantForCausalLM` / `Gemma4UnifiedAssistantForCausalLM`
  (gemma.py:833-852); schreibt `embedding_length_out = backbone_hidden_size` (2816) und
  `nextn_predict_layers = block_count` (gemma.py:850-851; Keys constants.py:108, 131).
- Eingaben: Target-Token-Embeddings (mit `sqrt(backbone_hidden)` skaliert,
  gemma4-assistant.cpp:111-112) **concatenated** mit dem Target-Hidden-State `h`
  (`inp_h`, Form [2816, tokens], gemma4-assistant.cpp:99-102, 115) →
  `nextn_proj_pre` `[2*2816 → n_embd_assistant]` (gemma4-assistant.cpp:55, 118).
  Der Target-Graph liefert `h` als post-final-norm Hidden-State `t_h_nextn`
  (gemma4.cpp:409-414, analog transformers/vLLM/SGLang).
- nextn-Layer: Attention **nur mit Q** (wq, wo, attn_q_norm; keine wk/wv-Tensoren,
  gemma4-assistant.cpp:59-63); K/V werden aus dem **Target-KV-Cache geteilt**:
  assistant-SWA-Layer lesen Target-Layer `n-2`, full-Layer Target-Layer `n-1`
  (share-Callback llama-model.cpp:2687-2700). Danach dense FFN (kein MoE),
  `attn_post_norm`/`ffn_post_norm`, `out_scale` (hier Pflicht-Tensor,
  gemma4-assistant.cpp:65, 180-181).
- Ausgabe: Logits ueber geteilte Target-Embedding-Matrix (`output = tok_embd`,
  duplicated, gemma4-assistant.cpp:34-35, 190); `nextn_proj_post` projiziert auf
  `h_next` fuer den naechsten Draft-Schritt (gemma4-assistant.cpp:43, 194-196).
  Kein finaler Softcap im Assistant-Graphen.
- Optionale Tensoren `masked_embd_centroids` / `masked_embd_ordering` (HF
  "masked embeddings", nur Training): im Engine-Loader NOT_REQUIRED
  (gemma4-assistant.cpp:39-40), im Konverter uebersprungen (gemma.py:842-844).
- MTP-Context-Filter: bei `n_layer_nextn > 0` filtert der KV-Cache trunk- vs.
  nextn-Layer (llama-model.cpp:2674-2683); `embeddings_nextn_masked` steuert, ob
  Hidden-States fuer alle Tokens behalten werden (gemma4.cpp:276-281, 416-418).

---

## 6. Vokabular / Chat

- `tokenizer.ggml.model = "gemma4"` → BPE-Vokabular (llama-vocab.cpp:2110-2149).
- Pre-Tokenizer `gemma4` = **SPM-artiges BPE**: Normalizer ersetzt Leerzeichen durch `▁`
  (U+2581), rohes UTF-8 **ohne** GPT-2-Byte-Fallback, Split nur an Newlines
  (`[^
]+|[
]+`), `escape_whitespaces = true`, `clean_spaces = true`, `add_space_prefix = false`
  (llama-vocab.cpp:528-538, 2149, 2232-2236; gemma.py:667). Sonderfall: reine
  Newline-Folgen werden direkt als Token aufgelöst (llama-vocab.cpp:637-642, PR-21343-Fix).
- `add_bos_token` wird fuer Gemma4 **erzwungen true** (llama-vocab.cpp:2648-2652,
  PR-21500-Workaround; Konverter setzt true, gemma.py:668). BOS=2, EOS=1 kommen aus den
  GGUF-Special-Token-Keys.
- Chat-/Tool-Tokens `<|channel> <channel|> <|tool_call> <tool_call|> <|tool_response>
  <tool_response|> <|\"|>` werden im Konverter auf `USER_DEFINED` gesetzt, damit der
  Chat-Parser sie rendern kann (gemma.py:645-654). Unified-Variante uebernimmt
  `suppress_tokens` aus generation_config (gemma.py:825-830).
- **Per-Layer-Input-Embeddings (PLE)**: Key `embedding_length_per_layer_input = 0` heisst
  **deaktiviert** — die Tensoren `per_layer_token_embd/model_proj/proj_norm` und der
  Layer-Zweig werden nur bei `> 0` angelegt (gemma4.cpp:17, 57-61, 135-139; Konverter
  schreibt 0, wenn `hidden_size_per_layer_input` fehlt, gemma.py:676-678). Der Code-Pfad
  (gemma3n-artig) existiert: `inp_per_layer = (tok_embd_per_layer*sqrt(n_pl) +
  RMSNorm(proj(tok_embd))/sqrt(n_embd)) / sqrt(2)` (build_inp_per_layer /
  project_per_layer_inputs, gemma4.cpp:440-498).

---

## 7. Die 8 wichtigsten Implementierungsregeln

1. **Post-Norm-Residual**: RMSNorm (eps 1e-6) nach Attention (`post_attention_norm`) und nach
   der kombinierten FFN-Ausgabe (`post_ffw_norm`) jeweils **vor** der Residual-Addition;
   zusaetzlich Pre-Normen `attn_norm`/`ffn_norm`. Norm-Gewichte raw speichern (kein +1-Shift
   wie bei Gemma3).
2. **Doppelzweig-FFN**: shared dense FFN (2112, GEGLU) und routed MoE laufen parallel aus
   `attn_out`; je eigener Post-Norm `post_ffw_norm_1` (shared) / `post_ffw_norm_2` (routed),
   dann Addition, dann `post_ffw_norm`, dann Residual.
3. **Router auf dem Residual-Strom**: `logits = gate_inp @ (RMSNorm(attn_out) * 1/sqrt(2816) *
   router_scale[2816])`; **Softmax** ueber 128 Experten, Top-8 per Argsort, Gewichte durch
   Summe **renormalisiert**, Anwendung auf den down-Ausgang; `router.per_expert_scale` als
   per-Experte-Skalar auf down (`ffn_down_exps.scale`).
4. **Expert-Layout**: 3D-Tensoren `[n_embd, 2*704, 128]` mit Experten als 3. Achse; fused
   gate_up = gate (0..703) dann up (704..1407), **nicht interleaved**; Aktivierung
   `gelu_tanh(gate_out) * up_out`; `down_exps [704, 2816, 128]`; Auswahl per
   `mul_mat_id`/Views.
5. **Attention ohne 1/sqrt(d)**: `kq_scale = 1.0`; Q und K per-Head RMS-normiert (mit
   Gewichten), V RMS-normiert **ohne** Gewichte; head_dim 512 (full) vs. 256 (SWA),
   `head_count_kv` per-Layer-Array, 16 Q-Koepfe.
6. **RoPE NEOX, zweifach parametrisiert**: full-Layer base 1e6, `n_rot=512` mit
   `rope_freqs = [1.0]*64 + [1e30]*192` (nur 64 Paare rotieren wirklich, Paare `(i, i+256)`);
   SWA-Layer base 1e4, `n_rot=256`, volle Rotation, keine freq_factors.
7. **SWA/Caching**: Layer-Typen aus Bool-Array `sliding_window_pattern`; Fenster 1024;
   iSWA-Hybrid-Cache (base + rollend); `shared_kv_layers=0` ⇒ jeder Layer eigener KV (bei
   >0: letzte Layer复用 `n_layer_kv_from_start-(2|1)`); finale Logits soft-cappen:
   `30*tanh(x/30)`.
8. **Tokenizer & MTP**: `gemma4` = SPM-artiges BPE (Leerzeichen→▁, rohes UTF-8, nur
   Newline-Split), `add_bos` erzwungen true, bos=2/eos=1, Tool-/Channel-Tokens
   USER_DEFINED; PLE deaktiviert (`embedding_length_per_layer_input=0`); MTP als separates
   `gemma4-assistant`-Modell (concat[emb*sqrt(2816), h_nextn] → proj_pre, Q-only-Attention
   mit geteiltem Target-KV, tied lm_head, `proj_post` → naechstes h).

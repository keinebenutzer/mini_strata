# Gemma 4 26B-A4B — GGUF-Fakten (Scan 25.11.2026)

Datei: `/workspace/hermes/gemma-4/google_gemma-4-26B-A4B-it-Q2_K_L.gguf`
11.130.710.144 B, GGUF v3, 658 Tensoren, data_start 15.824.064 (info_end 15.783.727, alignment 32).
Quant: Q2_K_L (llama.cpp-Standardweg, mit imatrix: entries 295, chunks 822).

## Architektur-Metadaten (general.architecture = `gemma4`)
| Schlüssel | Wert |
|---|---|
| block_count | 30 |
| embedding_length | 2816 |
| context_length | 262144 |
| expert_count | 128 |
| expert_used_count | 8 (top-8) |
| expert_feed_forward_length | 704 |
| feed_forward_length (shared/dense) | 2112 |
| attention.head_count | 16 |
| attention.head_count_kv | Array, 30 Werte (pro Layer!) |
| attention.sliding_window | 1024 |
| attention.sliding_window_pattern | Array bool, 30 Werte |
| key/value_length | 512 (Full-Layer) |
| key/value_length_swa | 256 (SWA-Layer) |
| rope.dimension_count | 512; rope.dimension_count_swa 256 |
| rope.freq_base | 1e6; rope.freq_base_swa 1e4 |
| final_logit_softcapping | 30.0 |
| attention.shared_kv_layers | 0 |
| attention.layer_norm_rms_epsilon | 1e-6 |
| embedding_length_per_layer_input | 0 (deaktiviert) |
| tokenizer.ggml.model | gemma4, vocab 262144, bos 2, eos 1 |

## Tensortypen (Zahlen aus engine/third_party/strata-ggml/ggml/include/ggml.h)
F32=0, F16=1, Q4_0=2, Q5_0=6, Q5_1=7, Q8_0=8, Q2_K=10, Q4_K=12, Q6_K=14, IQ2_XXS=16, IQ2_XS=17, IQ3_XXS=18, IQ2_S=22, IQ4_XS=23, BF16=30.

Histogramm: F32 392, Q4_0 60, Q8_0 56, Q2_K 106, Q4_K 30, Q6_K 14.

## Tensor-Layout pro Layer (25 SWA- + 5 Full-Layer, unterscheidbar an Shapes)
- SWA-Layer (25×): attn_q [2816,4096] (16×256; 16×Q2_K + 9×Q6_K gemischt), attn_k/attn_v [2816,2048] Q8_0 (8 KV-Köpfe ×256), attn_output [4096,2816] Q4_K, q_norm/k_norm [256] F32
- Full-Layer (5×): attn_q [2816,8192] Q6_K (16×512), attn_k [2816,1024] Q8_0 (2 KV-Köpfe ×512), attn_output [8192,2816] Q4_K, q_norm/k_norm [512] F32
- **Auffaelligkeit: attn_v existiert nur 25× — die 5 Full-Layer haben keinen v-Tensor.** (Bedeutung klaeren: geteilt? aus k abgeleitet? Konverter-Eigenheit?)
- MoE: ffn_gate_inp [2816,128] F32 + .scale [2816] F32 (Router); ffn_gate_up_exps [2816,1408,128] Q2_K (fused gate+up = 704+704); ffn_down_exps [704,2816,128] Q4_0 + .scale [128] F32
- Shared/dense FFN: ffn_gate/ffn_up [2816,2112] Q2_K, ffn_down [2112,2816] Q4_0
- Extra-Normen pro Layer: attn_norm, post_attention_norm, ffn_norm, post_ffw_norm, post_ffw_norm_1, post_ffw_norm_2, pre_ffw_norm_2 (alle [2816] F32), layer_output_scale [1] F32
- Global: token_embd [2816,262144] Q8_0 (784 MB), output_norm [2816] F32, rope_freqs [256] F32; **kein output.weight — Embeddings tied**

## Groessenbudget (Hochrechnung, Blockgroessen: Q2_K 84, Q4_0 144, Q4_K 144, Q6_K 210, Q8_0 272 je 256 Werte)
- Experten: gate_up 166,5 MB + down 142,7 MB pro Layer → **9,28 GB** (Host-RAM-Hybrid; an Offsets verifiziert: blk.0 gate_up 166.526.976 B, down_exps 142.737.408 B)
- Dichte Seite: token_embd 784 MB + Attention ~790 MB + shared FFN ~217 MB + Router/Normen ~46 MB → **~1,84 GB** (VRAM-seitig)
- KV bei 8k ctx (wenn SWA-Fenster wirklich nur 1024 Positionen halten): SWA 25×8×256×2×2B×1024 ≈ 210 MB + Full 5×2×512×2×2B×8192 ≈ 84 MB → ~300 MB. **Ohne Fenster-KV (voller Kontext wie q36): ~1,1 GB bei 8k — dann wird es eng auf 4 GB.**

## naechste Schritte
1. Engine-Karte (Subclient A → journal/q36-engine-map.md)
2. Gemma4-Semantik aus vendiertem llama.cpp (Subclient B → journal/gemma4-architecture.md)
3. Integrationsentscheid: neue ModelFamily::Gemma4 + eigener src-Pfad vs. Generifizierung q36
4. Bau auf sm_86 (Hermes-Container), Test erst auf 8gb, dann klapp (Mini-Strata-Regel: Messvergleich vor Umrollung)

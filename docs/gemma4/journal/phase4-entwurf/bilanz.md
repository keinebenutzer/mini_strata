# Bilanz — AUFTRAG 4 (Gemma 4 CUDA-Kernpfad)

Erstellt: 2026-11-26. working dir: /workspace/tmp/opencode/gemma4_phase4/ (Eingaben unveraenderlich, Ergebnisse in ablage/).

## Was entworfen wurde

### 1. geometries/gemma4.hpp
- Muster: flash_next.hpp → kGeometryName + kCompiledGeometry + ModelGeometry-Konstanten.
- Compile-time Werte: n_embd=2816, n_layers=30, n_head=16, n_head_kv=8/2, head_dim=512/256, n_rot=512/256,
  n_vocab=262144, n_expert=128, n_expert_used=8, n_ff_expert=704, n_ff_shared=2112, sliding_window=1024,
  shared_kv_layers=0, rms_eps=1e-6, softcap=30, rope_base=1e6/1e4.
- Per-Layer-Arrays: kFullAttentionLayers[30] (full at 0,4,8,12,16,20,24,28), kHeadCountKv, kHeadDim, kNRot,
  kRopeBase, kNfFShared, kNExpert, kHasAttnV. Geladen aus GGUF-Metadaten (sliding_window_pattern, head_count_kv,
  expert_feed_forward_length, rope.freq_base[.swa], rope.dimension_count[.swa]); Validierung in read_gemma4_geometry.

### 2. Kernel-Entwurf (4 .cu + entwurf.md)
- dequant_q2k.cu: Q2_K (16 Werte/Block, 4 Bytes), dequant + matvec, grid=1 Block pro Zeile, 256 Threads.
- dequant_q5k.cu: Q5_K (8 Werte/Block, 5 Bytes), dequant + matvec, same grid.
- attention.cu: volle Schicht (512er Kopf, 8 KV-Koepfe, GQA, base 1e6, freq_factors) und SWA-Schicht (256er Kopf,
  2 KV-Koepfe, Fenster 1024, base 1e4, kein freq_factor). KV-Zellen fp16. kq_scale=1.0. Softcap ausser asexit.
- moe_router.cu: Router (rms_norm(attn_out)/sqrt(2816)*gate_inp.scale → softmax → top-8 → clamped sum renormalize),
  then 8 Experten (fused gate_up Q2_K [2816,1408,128]: gate=rows 0..703, up=rows 704..1407; gelu_tanh(gate)*up;
  down Q5_K [704,2816,128]; es=down_exps.scale[e]; acc+=w*es*down); rms_norm(post_ffw_norm_2). Plus shared FFN
  (GEGLU, post_ffw_norm_1). Streaming: VRAM via cudaMemcpyAsync, Host via arena/mmap (wie qwen35-Lane).

### 3. Vorwaerts-Schleife (skizziert in entwurf.md §3)
- Embedding → 30 Schichten (attn_norm → QKV → norms → RoPE → attn → wo → post_attn_norm → residual → shared FFN +
  MoE → post_ffw_norm → residual → layer_output_scale) → output_norm → tied lm_head → softcap 30*tanh(x/30) → Sampler.
- serve-Protokoll: READY / GEN / T / DONE / STOP / PP.

### 4. Paritaets-Harness-Plan (skizziert in entwurf.md §4)
- Kernel-gerueste mit .parity.cpp alongside; bit-/vektorweiser Vergleich gegen gemma4_ref.cpp (--logitdump),
  Cosine über Logitvektoren, argtmax-Vergleich; offene Punkte aus gemma4-ref-parity.md (Near-Tie, router-Tiebreak,
  KV-F16-Rundung).

## Offene Punkte

1. **Exakte sliding_window_pattern**: die 30-bbyte bool-Array im GGUF wurde nicht im Input vorliegen; das Compile-time
   Default (full at 0,4,8,12,16,20,24,28) ist der vendored upstream-Pattern. Der Loader muss es aus
   gemma4.attention.sliding_window_pattern laden und validieren (read_gemma4_geometry).
2. **Block-Größen**: Q2_K = 16 Werte/Block (4 Bytes, rbytes=704 für ne0=2816); Q5_K = 8 Werte/Block (5 Bytes,
   rbytes=1760). Beide richten sich nach GGML block_q2_K / block_q5_K. Die `need_256`-Checks in kv_q4.cu/kv_turbo3.cu
   passen nicht (256er Hadamard); hier sind die korrekten Blockgrößen angegeben.
3. **Router-Tiebreak**: argsort with stable tie-break by index — die Implementierung in moe_router.cu ist ein
   correctness-sketch; die echte Version sollte `std::partial_sort`-stabil sein oder explizit den Index als
   Tiebreak-Wert verwenden (wie ggml_argsort_top_k).
4. **KV-Cache-F16-Rundung**: die Referenz rundet K/V in F16 (`f32_to_f16_bits`); der CUDA-Pfad muss denselben
   Rundungspfad nutzen (f16_bits.hpp). Zu klären: die Cache-Layer lesen K/V als fp16 und geben f16 zurück.
5. **MUL_MAT_ID dispatch**: die MUL_MAT_ID-Pfade (MMVQ ≤7 Tokens Q2_K, MMQ >7) und die ids-[8,n_tokens]-Dispatch
   sind beschrieben, aber die echte Integration in die Strata-Graph-Schnittstelle (llama-graph.cpp: build_moe_ffn)
   liegt im vendoredestrierten gemma4.cpp und wird nicht neu geschrieben.
6. **Softcap location**: NUR am Logit-Ausgang (30*tanh(x/30)); attention hat keinen Softcap-Parameter (cf.
   gemma4.cpp:505-509, gemma4_ref.cpp:528-529).
7. **attn_v handling**: der Ziel-GGUF hat attn_v (full layers). V = wv-Projektion, RMS-norm without weights, no RoPE.
   SWA-Layer: kein attn_v → V = K (cf. gemma4.cpp:324, gemma4_ref.cpp:384-385).
8. **Paritäts-Tests**: die .parity.cpp-Tests sind Designs; der realelle Testlauf braucht das GGUF, den CUDA-Toolchain
   und die Dumps (oracle_full_*.json). Kein Build/Start im Rahmen dieses Auftrags.

## Erstellte Dateien

- ablage/geometries/gemma4.hpp
- ablage/kernels/dequant_q2k.cu
- ablage/kernels/dequant_q5k.cu
- ablage/kernels/attention.cu
- ablage/kernels/moe_router.cu
- ablage/entwurf.md
- ablage/bilanz.md

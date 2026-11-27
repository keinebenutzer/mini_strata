# Welle 4b — Schicht-fuer-Schicht-GPU-Forward (Gemma-4, 1 Decode-Schritt, Paritaet zur CPU-Referenz)

Auftrag an ein Hermes-Kind. Dieses Dokument ist der vollständige Auftrag. Welle 4a ist fertig — lies zuerst `journal/phase4-kernel/kernel-map.md` (Kernel-API, gemessene Formate, Fallstricke).

## Ziel (Meilensteine, teilbar — auch Teilergebnis melden)
- **M1**: Ein SWA-Schicht-GPU-Forward (Attention 8 KV-Koepfe a 256, Fenster 1024, eigenes attn_v, RoPE base 1e4) gegen denselben Schichtlauf auf CPU (`gemma4_fwd.hpp`) — Vergleich attn_out, Router-Top-8, Schichtausgang. Ziel cos >= 0.9999, identische Top-8-Auswahl.
- **M2**: Dasselbe fuer eine FULL-Schicht (2 KV-Koepfe a 512, KEIN attn_v: V = rohe K-Projektion, RoPE base 1e6).
- **M3**: Alle 30 Schichten im Strom (Gewichte pro Schicht hochladen, nach Schicht freigeben), lm_head (gebunden an token_embd) + Softcap 30*tanh(x/30) -> Logits vs. CPU-Referenz-Logitdump. Akzeptanz: cos_lp >= 0.99 + Argmax-Match (Near-Ties pos1/pos4/France-pos5 sind als CPU-vs-Oracle-Abweichungen bekannt; GPU-vs-CPU-Referenz soll Argmax gleich haben).
- Ergebnis-Datei: `journal/phase4-kernel/welle-4b-paritaet.md` (Tabelle je Meilenstein, Rohzahlen, Wurzelanalyse bei Abweichung).

## Ausgangslage (verifiziert, verbindlich)
- Baum `/workspace/hermes/gemma-4/mini_strata_clone`, Ast `agent/hermes-gemma4-0167`, HEAD `7104e3b46`. GPU-Bau `build-gemma-gpu` fertig (sm_86; `libstrata_kernels.a`, `libstrata_quant.a` dort). Welle-4a-Harness als Vorbild: `engine/src/gemma4/kernels/gemma4_kpar.cu` (nvcc-Handbau gegen die .a-Dateien, CMakeLists nicht anfasst) + `extract_expert.py`.
- Tensor-Typen (vom Vater per gguf-Paket nachgemessen): gate_up Q2_K [2816,1408,128]; down **Q4_0** [704,2816,128]; attn_q Q6_K (Full [2816,8192]) bzw. Q6_K ODER Q2_K (SWA [2816,4096]) — pro Schicht aus der Datei lesen; attn_k Q8_0 (Full [2816,1024], SWA [2816,2048]); attn_v Q8_0 [2816,2048] NUR in SWA-Schichten (5,11,17,23,29 haben keinen); attn_o Q4_K (Full [8192,2816], SWA [4096,2816]); attn_q_norm/attn_k_norm F32 (512/256); gate_inp + gate_inp.scale + down_exps.scale F32; output_norm F32; lm_head = token_embd (gebunden).
- Kernel-API (kernel-map.md): `iq_mmvq(ggml_type, w, x_q8_1, y, n_in, n_out, ncols, stream)`; `quantize_q8_1_rows` verlangt GERÄTEzeiger für x; `native_expert_supported(Q2_K,Q4_0,2816,704)=1`. PRUEFE zuerst, welche Dichten-Typen (8=Q8_0, 12=Q4_K, 14=Q6_K) in `STRATA_MMVQ_FMTS` (iq_kernels.cu:936) enthalten sind; fehlende Typen: `iq_dequant_f32`-Fallback (n Vielfaches von 256!) oder eigener kleiner F32/Q8-GEMV im Harness.
- FALLSTRICK (4a gemessen): 256er-Formate schneiden Zeilenlaenge 704 stillschweigend ab (`nb = n_in / qk`). Fuer down nur Q4_0 verwenden (passt exakt: 22 32er-Blocke).
- Geometrie: FULL-Schichten 5,11,17,23,29 (Muster SSSSSF x5); Full: head_kv=2, head_dim=512, n_rot=512, rope_base=1e6; SWA: head_kv=8, head_dim=256, n_rot=256, rope_base=1e4, Fenster 1024; kq_scale=1.0; rms_eps 1e-6; Softcap nur am Logit-Ausgang. RoPE-/Attention-/Norm-Mathematik exakt aus `engine/src/gemma4/gemma4_ref.cpp` und `gemma4_fwd.hpp` abschauen (beide DATEIEN NUR LESEN; gemma4_ref.cpp und build-gemma-cpu nicht anfassen).
- KV-Cache F16: die CPU-Referenz rundet K/V ueber `f32_to_f16_bits` — GPU-Pfad muss dieselbe Rundung verwenden, sonst Paritaetsrauschen.
- Modell: `/workspace/hermes/gemma-4/google_gemma-4-26B-A4B-it-Q2_K_L.gguf`. CPU-Referenz-Logitdumps: `/work/hermes/home/.hermes/cache/scratch/gemma4ref/p3_q_hallo|france|22.bin/.txt` (Prompt + 4 Decode-Positionen).

## Test-Eingabe
- Nutze den "hallo"-Lauf: CPU-Referenz (fwd.hpp oder build-gemma-cpu2/strata-gemma4fwd, oder der vorhandene Dump) liefert Decode-Verstecke; der GPU-Harness laeuft dieselben Decode-Schritte Schicht fuer Schicht. Wenn Verstecke nicht dumpbar sind: synthetischer seeded Input pro Schicht ist fuer M1/M2 erlaubt, M3 braucht echte Verkettung.

## VRAM-Budget (verbindlich)
- A4000 16 GB, ~550 MiB frei (produktiver Engine-Prozess pid 3819443 laeuft, NICHT stoeren/killen, kein cudaDeviceReset).
- Pro Schicht live: dichte Projektionen ~30-40 MB + 8 ausgewaehlte Experten ~19 MB + KV klein. Nach jeder Schicht cudaFree. Gesamtspitze < 150 MB.

## Regeln (verbindlich)
- Keine git-commits. NIEMALS `git add -A`. Neue Dateien nur in `engine/src/gemma4/kernels/` und `journal/phase4-kernel/`.
- Kein Server starten/stoppen. `--decode` maximal 4. Keine Endlosschleifen. Eigene Prozesse am Ende killen (`pgrep -af 'strata '` Klammer-Trick).
- Python nur per uv mit PEP-723-Header. Antworte auf Deutsch.
- Wenn ein Meilenstein blockiert: dokumentiere den Blocker exakt (Fehler, Datei, Zeile) statt zu schummeln; Teilergebnis ist wertvoll.

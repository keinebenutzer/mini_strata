# Welle 4a — Kernel-Karte + erste Matvec-Paritaet (Gemma-4 CUDA)

Auftrag an ein Hermes-Kind. Vater bleibt dünn; dieses Dokument ist der vollständige Auftrag.

## Ziel (Abnahmekriterien)
1. `journal/phase4-kernel/kernel-map.md` mit:
   - Aufruf-API der bestehenden Q2_K/Q5_K-Dequant+Matvec-Kernel in `engine/src/kernels/cuda/iq_kernels.cu` (Signatur, Wirtsfunktion, wie die q36-Lane sie anruft — Call-Sites mit file:line).
   - Form constraints: Zeilenlaengen 2816 (=11x256, ganz) und 704 (=2,75x256, PARTIELLER Block!) — welche Kernel behandeln partielle 256er-Blöcke, welche nicht.
   - Was für Gemma-4 direkt wiederverwendbar ist, was fehlt.
2. Paritaets-Harness (klein, few MB VRAM):
   - Lade EINE Expertenscheibe aus dem GGUF (z.B. blk.0 gate_up Q2_K ein Experte + zugehörige down Q5_K-Zeilen).
   - Fester seeded x[2816]; GPU-Matvec mit dem bestehenden Kernel; CPU-Vergleich mit demselben Dequantizer den `gemma4_ref.cpp` nutzt (`strata/quant/dequant.hpp` dot_row).
   - Vergleich: bit-Identitaet, max Abs-Diff, Cosine. Zusätzlich Testfall Zeilenlaenge 704 (Q5_K, partieller Block).
   - Zahlen in kernel-map.md §Paritaet.
3. Kein git-commit, kein Server, keine vollen 11 GB auf die Karte.

## Baum und Bauverzeichnisse
- Baum: `/workspace/hermes/gemma-4/mini_strata_clone`, Ast `agent/hermes-gemma4-0167`, HEAD `7104e3b46`.
- GPU-Bau (fertig, wiederverwenden): `build-gemma-gpu` (konfiguriert mit `-DSTRATA_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=86 -DSTRATA_BUILD_TESTS=OFF`; Ziel `strata` 143/143 gebaut; `libstrata_quant.a`, `libstrata_kernels.a` liegen dort).
- CPU-Bruecken-Bau: `build-gemma-cpu2` (Ziel `strata-gemma4fwd`).
- FINGER WEG: `engine/src/gemma4/gemma4_ref.cpp` und `build-gemma-cpu` (fremder Prozess).
- Neuer Harness-Code: `engine/src/gemma4/kernels/` (neues Verzeichnis, ok) oder manueller nvcc-Bau in `/work/hermes/home/.hermes/cache/scratch/gemma4k/`. CMake-Anbindung wie `engine/cmake/gemma4_fwd_target.cmake` per `-DCMAKE_PROJECT_INCLUDE` (CMakeLists.txt NICHT editieren).

## GPU-Lage (verbindlich)
- RTX A4000 16 GB, sm_86. 15254 MiB belegt vom PRODUKTIVEN Engine-Prozess (serve 8080, pid 3819443). Freie VRAM ~1.1 GB.
- Den produktiven Prozess NICHT stoeren, NICHT killen, kein cudaDeviceReset. Harness bleibt unter 500 MB VRAM (Einzel-Experte: gate_up Q2_K ~1,3 MB, down Q5_K ~0,9 MB).

## Geometrie (GGUF-Auditiert, massgebend — der opencode-Entwurf hat hier Fehler!)
- Muster `SSSSSF` x5: SWA-Schichten 0-4,6-10,...; FULL-Schichten 5,11,17,23,29 (NICHT 0,4,8,...).
- FULL-Schichten: head_count_kv=2, head_dim=512, KEIN eigenes attn_v (V = rohe K-Projektion des Vorgaengers).
- SWA-Schichten: head_count_kv=8, head_dim=256, Fenster 1024, EIGENES attn_v.
- rope base 1e6 (full) / 1e4 (swa); n_rot 512/256; kq_scale=1.0; Softcap 30*tanh(x/30) NUR am Logit-Ausgang.
- Experten: 128, top-8; fused gate_up [2816,1408,128] Q2_K (gate=Zeilen 0..703, up=704..1407); down [704,2816,128] Q5_K; .scale-Begleiter: gate_inp.scale [2816] auf Router-EINGANG (vor gate_inp-Matvec), down_exps.scale [128] pro Experte auf down-Ausgang.
- Router: rms_norm(attn_out,1e-6) ohne Gewichte -> /sqrt(2816) -> *gate_inp.scale -> gate_inp^T -> softmax(128) -> top-8 (stabiler Index-Tiebreak) -> wsum-Clamp 6.103515625e-5 -> Renorm.
- Modell: `/workspace/hermes/gemma-4/google_gemma-4-26B-A4B-it-Q2_K_L.gguf` (11.131.851.776 B). Tensor-Namen via `build-gemma-gpu/strata --help` / `--list-tensors` (Schalter in gemma4_main.cpp) oder gguf-Python-Paket.
- Bestehende Kernel: `iq_kernels.cu` STRATA_D_FMTS (Zeile 933) enthaelt 10=Q2_K, 12=Q4_K, 13=Q5_K; `Split<10>` (Zeile 1517) = "exact same operations & order as vec_dot_q2_K_q8_1"; Dequant Q2_K Zeile 3295; `native_mmvq.cu`, `elementwise.cu`, `native_flash_attn.cu` vorhanden.

## Regeln (verbindlich)
- Keine git-commits (Vater committet). NIEMALS `git add -A`; nur explizite Pfade, und am besten garnichts committen.
- Keine Server starten/stoppen. `--decode` maximal 4. Keine Endlosschleifen.
- Eigene Prozesse am Ende killen; Kontrolle `pgrep -af 'strata '` (Klammer-Trick).
- Antworte auf Deutsch; Journal-Dateien auf Deutsch.
- Ergebnisse nach `journal/phase4-kernel/` (kernel-map.md, parity-rohdaten). Kein Kompilieren noetig fuer md; Harness braucht nvcc.

## Kontext aus Phase 1-3 (kurz)
- CPU-Referenz laeuft und ist orakel-paritaetsgeprueft (cos_lp 0.9977-0.9997, Argmax bis auf dokumentierte Near-Ties pos1/pos4/France-pos5). Akzeptanzkriterium fuer CUDA: cos_lp >= 0.99 + Argmax-Match auf Nicht-Near-Tie-Positionen; bit-Identitaet nur gegen die EIGENE CPU-Referenz.
- `gemma4_main.cpp` platziert Experten bereits auf die Karte: cudaMalloc pro Schicht, pro Experte gu_slice dann dn_slice hintereinander (Zeilen ~386-410), Rest im Host-Arena.
- Dumps der CPU-Referenz liegen in `/work/hermes/home/.hermes/cache/scratch/gemma4ref/` (p3_q_hallo|france|22.bin/.txt).

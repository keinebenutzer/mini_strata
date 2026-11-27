# Welle 4c — GPU-Forward in das Engine-Binary integrieren + Messlauf im Timesharing-Fenster

Auftrag an ein Hermes-Kind. Dieses Dokument ist der vollständige Auftrag. Lies zuerst:
1. `journal/phase4-kernel/welle-4b-paritaet.md` (was funktioniert, Harness-Details, behobene Fehler)
2. `journal/phase4-kernel/kernel-map.md` (Kernel-API)
3. `engine/src/gemma4/kernels/gemma4_lpar.cu` (der bewaehrte 44-KB-Harness: Attention Full/SWA, RoPE, Normen, Router, Matvec-Aufrufe, Streaming)

## Ziel (Meilensteine, teilbar — Teilergebnis melden)
- **M1 — Build-Integration**: die Kernel aus `gemma4_lpar.cu` in den CMake-Bau `build-gemma-gpu` überführen (neue .cu/.cuh unter `engine/src/gemma4/kernels/`, eingebunden über `engine/cmake/gemma4_fwd_target.cmake` oder direkten CMakeLists-Patch — CPU-Ziele `strata-gemma4ref`/`strata-gemma4fwd` dürfen nicht brechen). Nachweis: `ninja -C build-gemma-gpu strata` laeuft durch (143/143+).
- **M2 — Decode-Verdrahtung**: `gemma4_main.cpp` (hat Load + Placement, Kommentar "No CUDA kernel yet") bekommt einen GPU-Decode-Schritt: dichte Seite + token_embd (Q8_0) auf Geraet, Experten bleiben in der Host-Arena, pro Schicht die 8 ausgewaehlten hochladen (gate_up Q2_K-Slice + down Q4_0-Slice), Attention/Norm/Router wie im Harness. CPU-Pfad per Schalter erhalten (z.B. `--cpu-forward` oder Env `GEMMA4_CPU=1`). Kein Umbau der Placement-Arena noetig, wenn sie passt — sonst dokumentieren.
- **M3 — Messlauf im Timesharing-Fenster auf der A4000** (verbindliches Verfahren, Nutzer hat es eingerichtet):
  1. `/work/hermes/home/.hermes/scripts/16gb_llms_down.sh` ausfuehren (faehrt die produktive 16gb-Engine herunter; TTS/STT bleibt). Danach `nvidia-smi` notieren (~13 GiB frei erwartet).
  2. `build-gemma-gpu/strata generate --tokens-file <token-ids datei> --decode 4 --gpu 0` o.a. (Phase-2-Beweislauf nutzte `--tokens-file`; Tokenizer-Pack ist NICHT merged, keine --pack-Pflicht) mit `google_gemma-4-26B-A4B-it-Q2_K_L.gguf`. Erwartete Tokens gegen CPU-Referenz: 237323, 236881, 236888, 108, 236769 (pos4 darf 7243 sein = bekannter Near-Tie). Decode-Tempo (t/s) und Load-Zeit messen.
  3. **Zwingend danach**: `/work/hermes/home/.hermes/scripts/16gb_llms_up.sh` ausfuehren und Wiederkehr der Engine verifizieren (`pgrep -af 'serve/[s]erver.py'` + `nvidia-smi` ~15 GiB belegt + `curl -s -o /dev/null -w '%{http_code}' http://127.0.0.1:8080/v1/models` mit Key aus .env, nur Statuszahl ausgeben). Wenn up fehlschlaegt: SOFORT melden, nicht improvisieren.
  4. Gesamtfenster maximal 25 Minuten.
- Ergebnis-Datei: `journal/phase4-kernel/welle-4c-integration.md` (Build-Nachweis, Token-Vergleich, t/s, Fenster-Protokoll down/up mit Zeitstempeln).

## Verbindliche Fakten (verifiziert, nicht erneut suchen)
- Baum `/workspace/hermes/gemma-4/mini_strata_clone`, Ast `agent/hermes-gemma4-0167`, HEAD `7104e3b46`. GPU-Bau `build-gemma-gpu` (sm_86; `libstrata_kernels.a`, `libstrata_quant.a`, `libstrata_core.a`). Schalter `STRATA_ENABLE_CUDA=ON` + `CMAKE_CUDA_ARCHITECTURES=86` + `STRATA_BUILD_TESTS=OFF` + `-DCMAKE_PROJECT_INCLUDE=$PWD/engine/cmake/gemma4_fwd_target.cmake`.
- Tensor-Typen: gate_up Q2_K, down Q4_0, attn_q Q6_K/Q2_K, attn_k/v Q8_0, attn_o Q4_K, Router/Normen F32, token_embd Q8_0 (784 MB), lm_head = token_embd. Geometrie: Full-Schichten 5,11,17,23,29 (2 KV-Koepfe a 512, V=K, RoPE 1e6 + rope_freqs), SWA uebrige (8 a 256, attn_v, RoPE 1e4, Fenster 1024). Softcap 30*tanh(x/30) nur final.
- Fallstricke aus 4a/4b: 256er-Formate schneiden 704 ab (down nur Q4_0); `quantize_q8_1_rows` braucht GERÄTEzeiger; KV-Puffer PRO Schicht (sonst Schicht-0-KV ueberschrieben); output_norm-Gewicht vor rms_norm_gpu hochladen; rope_k Blockindex `blockIdx.x*n_rot`; Teacher-Forcing: Vorhersage von pos N-1 speist pos N.
- CPU-Referenz-Tokens/Dumps: `/work/hermes/home/.hermes/cache/scratch/gemma4ref/p3_q_hallo*.{bin,txt}`; Harness-Rohdaten 4b: `scratch/gemma4k/`.
- klapp (Zielmaschine, spaeter): A2000 Laptop 4096 MiB, sm 8.6, 30 GB RAM. Nicht Bestandteil dieser Welle.

## Regeln (verbindlich)
- Keine git-commits. NIEMALS `git add -A`. Neue Dateien nur in `engine/src/gemma4/` (Kernels/Quellen) und `journal/phase4-kernel/`.
- `gemma4_ref.cpp` und `build-gemma-cpu` FINGER WEG (nur lesen).
- Das Herunterfahren der 16gb-Engine ist NUR ueber die beiden Skripte erlaubt und nur im M3-Fenster; die Engine MUSS danach wiederkehren (Verifizierung s.o.). Kein cudaDeviceReset, kein Killen von pid 3819427/3819443 per Hand.
- `--decode` maximal 4. Keine Endlosschleifen. Eigene Prozesse am Ende killen (`pgrep -af 'strata '` Klammer-Trick). Python nur uv/PEP-723. Antworte auf Deutsch.
- Blocker exakt dokumentieren (Fehler, Datei, Zeile) statt schummeln.

# Welle 4d — Tempo: Experten-Zugriff bündeln (Ziel ≥ 15 t/s auf der A4000)

Auftrag an ein Hermes-Kind. Ausgangslage (verifiziert, Welle 4c): GPU-Forward läuft im Engine-Binary (`run_gpu_forward` in `gemma4_main.cpp`, Kernel `engine/src/gemma4/kernels/gemma4_gpu.{hpp,cu}`, Commit `0bdd8d7db`), Tokens korrekt, aber nur **6,2 t/s**. Atomic-Engine (llama.cpp) erreicht auf derselben Karte 22–29 t/s. mini_strata's q36-Lane erreicht auf klapp 31–36 t/s MIT Experten im Host-RAM — das ist das nachzubauende Muster.

## Hals (Annahme, zu belegen)
~576 MB/Token ungebündelt über PCIe: pro Schicht 8 Experten-Slices einzeln `cudaMemcpy` (gate_up 1408 Zeilen à 924 B + down 2816 à 396 B, nicht zusammenhängend). PCIe ~14 GB/s → reines Kopieren schon ~41 ms/Token; gemessen ~160 ms/Token gesamt.

## Meilensteine (teilbar; Teilergebnis melden)
- **M0 — Profil**: Zeit pro Token aufschlüsseln (Upload vs. Matvec vs. Attention vs. Rest), einfach per CUDA-Events oder Timer um die Abschnitte in `run_gpu_forward`. Zahlen ins Journal.
- **M1 — Parität der Gruppen-Lane**: `native_expert_grouped` (`iq_kernels.cu:7084`) ist für (Q2_K, Q4_0, 2816, 704) freigeschaltet, aber numerisch ungeprüft. Baue Gruppen-Gerüst (`grp_ptr/grp_start/n_groups/ent_tok/ent_dst`, `native_expert_scratch_bytes`) und prüfe gegen die CPU-Referenz aus Welle 4a/4b (gate_up maxAbs ~2,5e-6, down ~9,5e-7, Cosine ~1.0). Scheitert die Lane, dokumentiere warum und geh zu M2b.
- **M2 — Anbindung**: bevorzugt null-kopieren: Host-Arena per `cudaHostRegister` pinnen und Gruppen-Lane direkt auf Host-Zeigern rechnen lassen (q36-Muster, siehe Call-Sites in kernel-map.md); Fallback M2b: pro Schicht einen Gather+Upload-Block (alle 8 Experten in einem Puffer, ein `cudaMemcpyAsync`, Double-Buffering mit Compute überlappen). CPU-Pfad `--cpu-forward` bleibt.
- **M3 — Nachmessung im Timesharing-Fenster** (verbindliches Verfahren wie in welle-4c-brief.md, Abschnitt M3: down-Skript → `strata generate --tokens-file … --decode 4 --gpu 0` → Tokens gegen 237323/236881/236888/108/7243 → t/s → up-Skript → Engine-Wiederkehr verifizieren (pgrep + nvidia-smi + `curl -H 'Authorization: Bearer $KEY' http://16gb:11435/v1/models`, KEY nur aus .env, nur Statuszahl ausgeben). Fenster max 25 min. Ziel **≥ 15 t/s**; unter 10 t/s: Ursachen im Journal benennen.

## Verbindliche Fakten
- Baum `/workspace/hermes/gemma-4/mini_strata_clone`, Ast `agent/hermes-gemma4-0167`, HEAD `0bdd8d7db`. Bau `build-gemma-gpu` (sm_86). Harness-Vorbilder: `gemma4_lpar.cu` (4b), `gemma4_gpu.cu` (4c-Integration).
- Kernel-API: `iq_mmvq`/`quantize_q8_1_rows` (Gerätezeiger!), Gruppen-Lane `native_expert_grouped` `iq_kernels.cu:7084`, q36-Call-Sites `q36_engine.cu` 1693/1698/3181/3184/3206/3386/3482. Layout je Experte: gu_row 924 B, d_row 396 B, up_off 650496, down_off 1300992, 2.416.128 B gesamt.
- Fallstricke: 256er-Formate schneiden 704 ab (down nur Q4_0); KV-Puffer pro Schicht; output_norm-Gewicht vor rms_norm hochladen; rope_k Blockindex; Teacher-Forcing.
- `cudaHostRegister`-Grenze: ulimit -l im Container prüfen (`ulimit -l`); 8 MB würde das Pinnen der 8,6-GB-Arena blockieren — dann M2b nutzen und im Journal festhalten.
- Timesharing-Skripte: `/work/hermes/home/.hermes/scripts/16gb_llms_down.sh` / `_up.sh`. Up braucht bis zu 12 min (kalter Page-Cache) — außerhalb des 25-min-Fensters geduldig pruefen, Engine-Erreichbarkeit ist Pflicht vor Turn-Ende.

## Regeln (verbindlich)
- Keine git-commits, niemals `git add -A`. Neue Dateien nur in `engine/src/gemma4/` und `journal/phase4-kernel/`.
- `gemma4_ref.cpp` und `build-gemma-cpu` FINGER WEG (nur lesen).
- Engine-Down nur über die Skripte, Engine MUSS wiederkehren (Verifizierung s.o.); kein Hand-Kill von serve-Prozessen.
- `--decode` maximal 4. Keine Endlosschleifen. Eigene Prozesse am Ende killen (`pgrep -af 'strata '` Klammer-Trick). Python nur uv/PEP-723. Antworte auf Deutsch.
- Ergebnis-Datei: `journal/phase4-kernel/welle-4d-tempo.md` (Profil, Parität, gewählter Weg, t/s vor/nach, Fenster-Protokoll).

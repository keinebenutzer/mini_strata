# Welle 5 — Gemma-4 real auf klapp (4-GiB-Ziel, Nutzerfreigabe 26.11.: mini-Engine max 60 min aus)

Auftrag an ein Hermes-Kind. Ziel: der in Welle 4c/4d fertige GPU-Forward (Commits `0bdd8d7db`, `e21d1b725`, Ast `agent/hermes-gemma4-0167`) läuft auf **klapp** (RTX A2000 Laptop 4096 MiB, sm 8.6, 30 GB RAM, Ubuntu 24.04.4, glibc 2.39 — identisch zum Bauhost). Erwartetes Budget: ~1,1–2 GiB VRAM + 8,64 GiB pinned RAM.

## Vorbereitende Fakten (Vater gemessen 26.11., ~15:20)
- klapp SSH: `ssh -i /work/hermes/home/id_ed25519_hermes -o IdentitiesOnly=yes -o BatchMode=yes pott@klapp` (Git-Key geht auch).
- Produktive mini-Engine auf klapp (VOR dem Stop notieren, danach exakt so wieder starten):
  - `403033 /home/pott/mini_strata_orig/terminal/.venv/bin/python /home/pott/mini_strata_orig/terminal/serve/server.py --engine strata --config /home/pott/mini_strata_orig/terminal/strata-qwen36-ud-iq2_xxs.json --port 11435 --host 0.0.0.0 --no-api-key`
  - `403058 /home/pott/mini_strata_orig/terminal/engine/strata --serve --prefill 256 --mtp 0 --expert-vram 0.3 --native /home/pott/models/Qwen3.6-35B-A3B-UD-IQ2_XXS.mq8.gguf --kv q4_0 --max-context 51536`
  - Stop-Reihenfolge: erst die serve-Python-PID, dann die Engine-PID. `ollama serve` (PID 3300) NICHT anfassen (idle, klein).
- klapp-Festplatte: nur **19 GiB frei** (96 % voll) — nach Transfer ~8 GiB frei; nichts zusätzliches ablegen, am Ende Aufräumen was nicht gebraucht wird.
- klapp hat **kein nvcc**, aber g++/cmake; glibc identisch zum Bauhost → Binary vom Bauhost kopieren.
- Binary braucht dynamisch: `libcudart.so.12`, `libcublas.so.12`, `libcublasLt.so.12` (liegen auf dem Bauhost unter `/usr/local/cuda/lib64/`, echte Dateien `libcublas.so.12.8.4.1` etc.; `libcuda.so.1` kommt auf klapp vom Treiber). Auf klapp nach `~/gemma4/libs/` kopieren, dann `LD_LIBRARY_PATH=$HOME/gemma4/libs`.
- Experten-Cache ist automatisch (`enable_expert_cache(..., want=-1)`): passt sich der freien VRAM-Größe an; gemessene Referenz auf A4000: K=16 → 15,1 t/s bei 1,08 GiB.
- Vorlage für den Aufruf inkl. tokens-Datei: `/work/hermes/home/.hermes/cache/scratch/gemma4k/run4d.sh` (und die Logs 4d-*.log im selben Ordner).
- GGUF: `/workspace/hermes/gemma-4/google_gemma-4-26B-A4B-it-Q2_K_L.gguf` (11.130.710.144 B).

## Meilensteine
- **M1 — Transfer**: Binary `build-gemma-gpu/strata` (99 MB), die drei CUDA-Bibliotheken (realen Dateien folgen) und das GGUF per SSH-Pipe nach klapp (`~/gemma4/`), z. B. `cat datei | ssh pott@klapp 'cat > ~/gemma4/datei'`. GGUF-Prüfung auf klapp: Größe exakt vergleichen (11130710144 B). Kein scp nötig.
- **M2 — Fenster + Messlauf**: mini-Engine stoppen (PID-Befehle oben; Kommandozeilen sind bereits notiert), dann `LD_LIBRARY_PATH=$HOME/gemma4/libs ~/gemma4/strata generate --tokens-file … --decode 4 --gpu 0` mit dem GGUF. Erwartete Tokens: **237323 / 236881 / 236888 / 108 / 7243** (pos4 = erlaubter Near-Tie). t/s messen und ins Journal; VRAM-Spitze (`nvidia-smi` während des Laufs) und RAM (`free -g`) notieren. Wenn OOM/Abbruch: Ursache exakt dokumentieren (RAM? VRAM? Pinnen?), ein begrenzter Nachschlag ist erlaubt (z. B. Cache manuell kleiner — Code-Knopf `want` in `enable_expert_cache`, wenn nötig; FINGER WEG an der dichten Seite).
- **M3 — Wiederherstellung (Pflicht vor Turn-Ende)**: mini-Engine mit den notierten Kommandozeilen wieder starten (im Hintergrund, Pfade exakt), dann verifizieren: `pgrep -af 'mini_strata_orig'` liefert beide Prozesse und `curl -s -o /dev/null -w '%{http_code}' http://klapp:11435/v1/models` = **200** (kein API-Key nötig). Engine-Laden kann mehrere Minuten dauern — geduldig prüfen, nicht unverifiziert enden.

## Zeitfenster
mini-Engine insgesamt **maximal 60 Minuten** aus. Transfer (M1) läuft, während die Engine noch läuft — das Fenster beginnt erst mit dem Stop.

## Regeln (verbindlich)
- Keine git-commits, niemals `git add -A`. Neue Dateien nur in `journal/phase5-klapp/` (Baum `/workspace/hermes/gemma-4`) und auf klapp unter `~/gemma4/`.
- `gemma4_ref.cpp` und `build-gemma-cpu` FINGER WEG. Auf klapp: nichts löschen außer eigenen Transfer-/Logdateien; `~/schnell`, `~/models`, `ollama` unangetastet.
- Engine-Stop nur wie oben (beide PID), Neustart mit exakt denselben Kommandozeilen; Verifizierung ist Pflichtteil.
- `--decode` maximal 4. Keine Endlosschleifen. Eigene Prozesse am Ende killen (`pgrep -af 'strata '` Klammer-Trick — Vorsicht: trifft auch die produktive Engine; nur eigene PIDs killen). Python nur uv/PEP-723. Antworte auf Deutsch.
- Ergebnis-Datei: `journal/phase5-klapp/welle-5-klapp.md` (Transfer-Prüfsummen/Größen, Fenster-Protokoll mit Zeitstempeln, Tokens, t/s, VRAM/RAM-Spitzen, Wiederherstellungs-Beleg, Blocker exakt).

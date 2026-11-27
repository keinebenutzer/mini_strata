# Auftrag: Gemma-4 in mini_strata auf klapp integrieren

## Ziel (Erster Wurf)
Eine `strata-gemma`-Engine-Binary im mini_strata-Baum auf klapp, die über Port 11435 serviert wird.

## "Fertig" = exakt diese Prüfung (Nutzerdefinition)
1. klapp:11435 ist erreichbar und serviert.
2. GET http://klapp:11435/v1/models listet den Gemma-4-GGUF-Namen.
3. Engine trägt die mini-Fork-Kennung (mini_strata-Serve).
4. Ein POST /v1/chat/completions liefert echte Text-Antwort (Chat-Fenster arbeitbar).

Erst wenn ALLE vier erfüllt sind: "Integration fertig". Sonst "läuft noch" oder "fehlgeschlagen".

## Verifizierte Fakten (Stand 27.11.2026)
- klapp-Produktions-Engine `/home/pott/mini_strata_orig/terminal/engine/strata` (0.1.69, 99,7 MB) enthält KEINE Gemma-Kerne (strings|grep -ci gemma = 0). Sie kann Gemma NICHT.
- Gemma-fähige Engine existiert: `/workspace/hermes/gemma-4/mini_strata_clone/build-gemma-gpu/strata` (100 MB, 335 Gemma-Symbole, CUDA arch 86, Ziel 'strata', libstrata_gemma4.a eingebunden). Branch `agent/hermes-gemma4-0167`.
- Gemma-Modell auf klapp: `/home/pott/gemma4/google_gemma-4-26B-A4B-it-Q2_K_L.gguf` (11,13 GB).
- Standalone-Testbinary `/home/pott/gemma4/strata` (48 MB) lädt das Modell auf klapp bereits (Host-Arena, 1,28 GB Expert-Cache VRAM, 9,27 GB pinned RAM) und läuft.
- klapp VRAM: RTX A2000 4 GB (3,68 GB frei). klapp RAM: 31 GB.
- CUDA-Libs für Gemma auf klapp: `/home/pott/gemma4/libs` (libcublas, libcublasLt, libcudart 12.8).
- Serve-Mechanismus klapp: `terminal/serve/` + Configs `terminal/strata-*.json` + `run-*.sh`. Config-Feldformat (Beispiel qwen36): exe, args[--native GGUF --kv --max-context --prefill --mtp --expert-vram --mmap-experts --resident-cpu-experts], cwd, tokenizer, model_name, arch, log, lib_dirs, port 11435, gpu 0, allowed_hosts.
- 11435 ist aktuell DOWN (Nutzer hat Engine gestoppt).

## Mechanischer Erster-Wurf-Rezept (Hermes/Integrator)
1. Clone-Gemma-Engine nach klapp kopieren: `build-gemma-gpu/strata` -> `/home/pott/mini_strata_orig/terminal/engine/strata-gemma` (Base64-Stream, kein scp; 100 MB).
2. Config anlegen: `/home/pott/mini_strata_orig/terminal/strata-gemma-ud-q2_k_l.json` analog qwen36:
   - exe = engine/strata-gemma
   - args: --native /home/pott/gemma4/google_gemma-4-26B-A4B-it-Q2_K_L.gguf --kv q4_0 --max-context 32768 --prefill 256 --mtp 0 --expert-vram 0.3 --mmap-experts --resident-cpu-experts
   - tokenizer = /home/pott/gemma4/tokenizer_gemma4
   - model_name = gemma-4-26b-a4b-it-q2_k_l
   - arch = gemma4 (vom Engine-CLI bestätigen)
   - lib_dirs = /home/pott/gemma4/libs
   - port 11435, gpu 0, allowed_hosts klapp/localhost/127.0.0.1
3. Serve mit dieser Config auf 11435 starten (ein bounded Versuch).
4. Verify: /v1/models enthält gemma-Name; ein Chat-Completion liefert Text.
5. Erfolg -> Serve laufen lassen (idle, leise). Misserfolg -> alle strata-Prozesse killen, Artefakte für Retry liegen lassen.

## Harte Regeln
- KEINE git-commits (Vater committet). Kein `git add -A`.
- 8gb NICHT anrühren. Kein Build/Test auf 8gb.
- FINGER WEG von `gemma4_ref.cpp` und Verzeichnis `build-gemma-cpu` (anderer Prozess).
- --decode maximal 4. Keine Endlosschleifen. Eigene Prozesse am Ende killen (pgrep -af 'strata ' Klammer-Trick).
- klapp-Zugriff nur: `ssh -i /work/hermes/home/id_ed25519_hermes -o IdentitiesOnly=yes -o BatchMode=yes pott@klapp`.
- Kein Modell-Download nötig (Q2_K_L liegt schon). Q5_K_M ist NICHT für klapp (passt nicht in 4 GB).

## Spätere Phase (NICHT jetzt)
148-MB-Doppel-Engine (strata + Gemma in einem Binary), analog strata-split / separater Inkling-Engine. Erst nach erfolgreichem Erstem Wurf.

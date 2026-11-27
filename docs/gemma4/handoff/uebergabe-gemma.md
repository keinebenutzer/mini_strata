# Uebergabe Gemma-4 Engine (Stand 27.11.2026, klapp)

## Laeuft / verifiziert
- Serve `serve_gemma4.py` auf klapp, **Port 11435**, Modell `gemma-4-26b-a4b`.
  - `/v1/models` -> 200
  - `/v1/chat/completions` -> gueltige OpenAI-Antwort, Inhalt "Hello", `finish_reason: stop`
- Start (nohup, persistent):
  `cd ~/gemma4/serve && GEMMA4_TOKENS_DIR=~/gemma4/tokenizer_gemma4/tokenizer nohup python3 serve_gemma4.py --binary ~/mini_strata_orig/terminal/engine/strata-gemma --gguf ~/gemma4/google_gemma-4-26B-A4B-it-Q2_K_L.gguf --libs ~/gemma4/libs --port 11435 --timeout 180 >> serve.log 2>&1 &`

## Behobene Blocker
1. `--gpu 0` -> Engine-Fehler "gpu cap must be 1..64". In diesem Build ist `--gpu` der GPU-CAP (1..64), nicht PCI-Index. Fix: `--gpu 4`.
2. Serve-Timeout 90 s war zu kurz -> "binary timeout after 90s (killed)". Fix: `--timeout 180`.

## Warum 117 s pro Aufruf, aber 15 t/s in der Loop (aufgeloester Widerspruch)
- Das klapp-Binary `strata-gemma` ist ein **abgespeckter Einmal-Generator** (`gemma4_main.cpp`): Modell laden -> `--decode`-Loop (hart **gekappt auf 4**) -> Prozess endet. **Kein persistenten Serve-/Loop-Modus.**
- Jeder Aufruf laedt das 10-GB-GGUF neu und zieht die PLE-Tabelle von der SSD -> ~117 s Grundzeit.
- **15 t/s** = echte Decode-Rate im persistenten/vollstaendigen Harness (Modell + PLE bereits im RAM), nicht dieser Einmal-Build.
- Serve-Schleife macht pro Request `ceil(max_tokens/4)` Binary-Aufrufe:
  - max_tokens<=8 -> 1-2 Aufrufe -> paelt in 180 s
  - max_tokens=16 -> 4 Aufrufe -> ~470 s (laeuft in Timeout)

## Nicht verfuegbar in diesem Gemma-Build (geprueft: "unknown argument")
- `--ple-io direct|mmap|ram` (der RAM-only-Schalter der vollen Strata-Engine) ist **nicht verdrahtet**.
- `--max-new` existiert nicht (hier nur `--decode`, Cap 4).
- Akzeptierte Flags lt. `gemma4_main.cpp`: `--native <gguf>`, `--tokens`/`--tokens-file`, `--decode N` (<=4), `--gpu LIST` (Cap), `--cpu-forward`.
- Quelle: `/workspace/hermes/gemma-4/mini_strata_clone/engine/src/gemma4/gemma4_main.cpp` (parse_args, Zeile ~69-180).

## Schnellere Alternative (bereits gemessen, anderer Engine-Zweig)
- **Atomic-Engine** `build-cuda86/bin/llama-server` (sm_86) faehrt dieselbe GGUF:
  Load ~3 s, Prefill ~43 t/s, **Decode 22-29 t/s** mit `-ngl 99 -cmoe --no-op-offload -fa on -ctk/-ctv q4_0`.
  -> Das ist der Weg, wenn echte Serve-Geschwindigkeit (persistent, Modell im RAM) gefordert ist.

## Naechste sinnvolle Schritte
1. Fuer schnelle Antworten: Gemma-Serve auf die Atomic-Engine (persistent, llama-server) umstellen statt Einmal-Binary.
2. Wenn der mini_strata-Gemma-Build bleiben soll: `--ple-io ram` + persistenten Engine-Prozess nachrusten (Build-Arbeit, noch nicht umgesetzt).
3. Serve-Timeout und max_tokens an die ~117 s/Aufruf-Grenze anpassen, bis 1. oder 2. erledigt sind.

## Dateien
- Status: `/work/hermes/home/handoff/gemma_status.txt`
- Serve-Code klapp: `~/gemma4/serve/serve_gemma4.py`
- Binary klapp: `~/mini_strata_orig/terminal/engine/strata-gemma`
- GGUF klapp: `~/gemma4/google_gemma-4-26B-A4B-it-Q2_K_L.gguf`

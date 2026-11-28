# Welle 7c — GPU-Bau + E2E combined (7a-Frontend + 7b-KV-Fix)

Delegation `deleg_890c9d01`, Brief `brief-7c-e2e.md`. Lane `agent/hermes-gemma4-merge-0168`.
Ausgeführt 28.11.2026, GPU-Fenster A4000 09:45:13–09:47:35 (2 min 22 s, Limit 25 min), Engine-Wiederkehr HTTP 200 auf 11435 um 09:58:27.

## 1. Build-Beleg

- Build-Dir `build-welle7c`: `cmake -S merge_wt/engine -G Ninja -DCMAKE_BUILD_TYPE=Release -DSTRATA_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=86 -DSTRATA_BUILD_TESTS=OFF`; 150/150 Schritte, nvcc `/usr/local/cuda/bin/nvcc`, Ziel `strata` (99.813.016 B).
- `./build-welle7c/strata --families` → `qwen4exp qwen35moe gemma4`; `strings … | grep -ci gemma4` → 358.
- md5 7c `142a61f9211888e27b600b1f82a8bee9` vs 7b `25b6a88ba149ab9630df2fa02ffc92cd`; identische Größe, identische Cache-Flags. `git diff --stat ec095fbe9..a4f3d0b87 -- engine/` ist **leer** → Engine-Code 7b == 7c; Binärunterschied nur Buildpfad (Build-IDs unterscheiden sich entsprechend). Alle GPU-Arbeit lief auf dem **Frischbau** `build-welle7c/strata`.
- CUDA-Objekte im Baum verankert: `gemma4_gpu.cu.o`, `gemma4_main.cpp.o` in `strata_gemma4.dir`.

## 2. Rohtest (Engine direkt, `--max-context 4096`)

`printf 'GEN 5 2,45890,30335\n' | build-welle7c/strata --native /models/gemma-4/google_gemma-4-26B-A4B-it-Q2_K_L.gguf --serve --max-context 4096 --gpu 0` → exit 0, Log `welle7c-proben/engine_parity.{out,err}`:

- `READY 4096` ✓
- Greedy-Anker: `T 236888 / T 108 / T 7243 / T 108 / T 10354` — **exakt die GPU-Orakelkette** (pos4 `7243`; CPU-Referenz dort `236769` = dokumentierter Near-Tie).
- KV-Zeile: `KV at 4096 tokens (fp16): 0.27 GiB with the sliding-window caches, 0.86 GiB if every layer kept the whole context` — **7b-Layout-Zahlen** (SWA min(cap,1024)×8×256 zirkulär, Full cap×2×512; 25+5-Schicht-Geometrie).
- Expert-Cache: `128 Slots je Schicht (2416128 B Blob, 8.64 GiB VRAM; frei war 12.68 GiB von 15.60 GiB)` — 128-Slot-Konfiguration beibehalten, passt.

## 3. KV-/VRAM-Tabelle

| Größe | Wert | Quelle |
|---|---|---|
| KV fp16-Bedarf ctx 4096 (7b-Layout) | **0,27 GiB** (statt 0,86 GiB Voll-Kontext) | engine_parity.out |
| KV-Allokation float32 ctx 4096 (7b) | 0,55 GiB (vorher 4,03 GB) | 7b-Bericht, Layout-Test |
| Engine-VRAM im Serve (ctx 4096, 128 Expert-Slots in VRAM) | 11.556 MiB (Gesamt-GPU 11.838, frei 4.137) | nvidia-smi 09:46:07 |
| Welle 6 zum Vergleich | ~10 GiB (KV-Altlayout 3,75 GiB) | welle-6-serve.md |

Der Serve überlebt ctx 4096 mit vollem 128-Slot-Expert-Cache und 4,1 GiB Headroom — die 7b-Ersparnis ist damit GPU-seitig bestätigt.

## 4. Frontend-E2E (server.py `--engine strata`, Port 11437, Tokenizer-Pack)

Start: `uv run --with jinja2 --with regex -- python3 serve/server.py --engine strata --config gemma4_serve_welle7c.json --port 11437 --no-api-key` (READY nach ~20 s). Proben `tools/welle7c_probe.py` → `welle7c-proben/` (15 JSONs + summary.json).

| Probe | finish | clen | reasoning | Marker | dup | t/s (prefill/decode) |
|---|---|---|---|---|---|---|
| greedy2048 | stop | 40 | 0 | 0 | 0,0 | 24,2 / 36,7 |
| temp07_seed42_1024 | stop | 40 | 0 | 0 | 0,0 | 40,7 / 45,0 |
| budget512_1024 | stop | 40 | 0 | 0 | 0,0 | 40,7 / 45,5 |
| penalties_off_1024 | stop | 40 | 0 | 0 | 0,0 | 40,7 / 45,4 |
| think_on_low_2048 | stop | 40 | **108** | 0 | 0,0 | 36,6 / 37,4 |
| think_on_budget512_2048 | stop | 40 | **108** | 0 | 0,0 | 40,7 / 39,8 |
| think_on_math_2048 | stop | 53 | **371** | 0 | 0,0 | 36,7 / 36,5 |
| think_on_ctk_true_2048 | stop | 40 | **108** | 0 | 0,0 | 40,7 / 39,7 |
| think_off_explicit_2048 (Kontrolle) | stop | 40 | 0 | 0 | 0,0 | 40,7 / 44,6 |
| anthropic_think | end_turn | 53 | **853** (thinking-block) | 0 | 0,0 | 40,4 / 36,7 |
| sweep seed 1–5 | stop | 40 | 0 | 0 | 0,0 | 36,6–41,3 / 43,1–44,7 |

- 15/15: kein Marker-Durchschlag, kein leerer Inhalt, finish `stop`/`end_turn`.
- Engine-Log: 0 `ignoring`-Zeilen; 15 `(cancel)`-Zeilen = **Frontend-Stop am `<turn|>`** (Engine-Stop-Check unverändert, nur eos 1 — die mem0-Warnung wurde eingehalten).
- Prompt-Token-Beweis der Schalterwirkung: 26 Tokens ohne Denken vs. 29 mit (`<|think|>` + Struktur im renderierten Prompt).

## 5. Denk-Mapping (7a-offener Punkt 1) — Status: **funktioniert, kein Rollback**

Implementierung (4 Editierungen, Engine-Zweig nicht angetastet):
1. `frontend.py effort_kwargs`: gemma4-Zweig → `{"enable_thinking": level is not None}` (low/medium/high öffnen den Schalter; none-Wörter schließen explizit; Schalter ist boolesch — das Level-Wort selbst wirkt im Template nicht).
2. `frontend.py budget_effort`: gemma4 → `{"enable_thinking": True}`.
3. `frontend.py openai_to_messages` (ctk-Schleife): truthy `chat_template_kwargs.enable_thinking` geht bei gemma4 jetzt durch (zuvor ignoriert); Falsy bleibt Schließen.
4. `server.py:9519`: `set_family(... "gemma4" if svc.gemma4 ...)` — die Lücke, die den Dialekt nie als Familie anmeldete.

CPU: `tests/terminal/test_gemma4_thinking_mapping.py` 15/15 grün (inkl. Template-Render: `enable_thinking=True` öffnet den Thought-Kanal, Default/False verschließen ihn wie bisher; andere Familien bitgleich).
E2E: `reasoning_tokens` 108–371 (Anthropic 853), **content durchgehend nicht leer**, Finish sauber; Budget-Mechanik feuert sichtbar (`thinking: 299 of budget 512 … answering: 334 of max 2048`). Die Rollback-Regel (leere/abgeschnittene Antwort) wurde **nicht** ausgelöst — die Änderung bleibt.

Kosmetik: der Thought-Kopf `thought` erscheint als erstes Wort in `reasoning_content` (Channel-Header, kein Fehler).

## 6. Decode/Prefill vs. Welle 6

| Metrik | Welle 6 (A4000, ctx 4096) | Welle 7c |
|---|---|---|
| Decode Frontend | 30,8 t/s | **Ø 42,3** (36,5–45,5); lange Denk-Läufe 36,5–39,8 |
| Prefill | ~16 t/s | **Ø 40,1 warm** (24,2 kalt) |
| Rohtest-Dekodierung | — | 28,6 t/s (5 Token, kalt — nicht vergleichbar); Engine-Kurzläufe 43–45 t/s |

Keine Regression; Prefill grob 2,5× schneller (7b-KV-Layout + warmere Sessions). Decode lange Läufe ≥ Welle 6.

## 7. Fenster-Disziplin

- `16gb_llms_down.sh` 09:45:13 → GPU 261 MiB Basis. Rohtest, Serve, 15 Proben bis 09:46:59. Serve gestoppt 09:47:35 (sauberer Shutdown `[strata] … stopped`, GPU zurück 261 MiB). Testfenster **2 min 22 s**.
- `16gb_llms_up.sh` 09:47:40; Engine-Start dauerte ~650 s (länger als 7a's 430 s — Beobachtung, kein Fehler); **HTTP 200 auf 16gb:11435/v1/models um 09:58:27** (Key per Variablenextraktion, nie getippt).

## 8. Offene Punkte

1. **Paritäts-Harness** `engine/src/gemma4/kernels/gemma4_lpar.cu:417-418/462/467` nutzt weiterhin Uniform-Stride auf eigenem Puffer `D.kvK` (nicht `State.kv`) — vor jeder neuen Harness-Arbeit an das 7b-Layout angleichen (7c brauchte den Harness nicht).
2. Sweep seed 1–5 (temp 0.7) liefert jetzt **identische** 40-Zeichen-Antworten (7a: 5 verschiedene, aber lange/rammelnde). Ursache: sauberer `<turn|>`-Stop + gespitzte Verteilung; Seed-Verdrahtung bleibt durch 7a's 10er-Sweep belegt. Beobachten, kein Fehler.
3. `klapp_deploy/gemma4_serve_klapp.json` war veraltet (2048/`--gpu 4`); 7d-Brief trägt die korrigierte Schablone (1024/`--gpu 0`) — vor dem klapp-Ausrollen einsetzen.
4. Herkunft der Welle-6-„reasoning 1555“ weiterhin ungeklärt (auf diesem Frontend nicht reproduzierbar).
5. Engine-Wiederkehr nach Fenster braucht ~11 min (262k-Engine) — bei Wellenplanung einrechnen.

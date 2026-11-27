# Stufe 1b — Serve-Loop im Gemma-Zweig (GPU-Pfad)

Datei: `repo/engine/src/gemma4/gemma4_main.cpp` (einzige geänderte Quelldatei; 775 → 1190 Zeilen).
Nicht gebaut (kein `g++`/`nvcc`/`cmake` im Auftrag) — siehe `BAUBARKEIT`.

## GEAENDERT

Zeilenzahlen = Stand der Datei nach allen Änderungen. q36 = `engine/src/qwen35/q36_engine.cu`.
"1a" = die Vorversion dieser Datei (`run_gpu_forward`, Zeilen dort).

| Zeile neu | Stück | Vorbild / Herkunft |
|---|---|---|
| 37-49 | neue Includes `<atomic> <condition_variable> <deque> <mutex> <thread>` — **innerhalb** des CUDA-`#if` (43-47), Nicht-CUDA-TU unverändert | — |
| 284-287 | `ms_since(time_point)` | q36 `ms_since`-Nutzung `:5138`, `:4941`, `:5266` |
| 289-479 | `struct Runtime` (S, g, ex, embd_data/embd_type/rb, outn, escale, ctx, NE/NL/n_vocab, logits/row/top_ids/top_wts, err) | — |
| 305-419 | `Runtime::load(model, g, plans, arena, o, cap)` — `gpu::create` + Upload (rope/token_embd, 19× `pick`, `load_layer_dense`, Experten-Sichten, `pin_host_arena`, `enable_expert_cache`); die printf-Zeilen `arena pin` / `expert cache` / `gpu load` / `gpu experts` wörtlich beibehalten; Fehlerpfad: `gpu::destroy(S); S = nullptr;` + `err` + `false` | 1a:286-378 |
| 422-478 | `Runtime::step(pos, tok, max_logit, log_lse, max_abs, max_id, top, want_top5)` — Dequant ×`sqrt(NE)`, `set_embedding`, 30× `forward_layer`, `head_logits`, ein Vokabel-Durchlauf (NaN + Argmax + 5-Besten-Halde); `lse`/`exp`-Durchlauf **und** die Menschenzeile `pos %lld tok …` hängen an `want_top5`; `prof_on()/prof_host()` an denselben drei Stellen | 1a:393-449 |
| 481-514 | `run_gpu_forward(Runtime& R, const Options& o)` — dünner Nicht-Serve-Loop, gleiche Schleifenform (`step < n_prompt + o.decode`), gleiche `gpu decode`- und `cache`-Zeilen, `prof_report()`, `gpu::destroy(R.S)` hier (dieser Pfad hat keinen Loop, der überleben könnte) | 1a:380-466 |
| 515-523 | `struct Slot { active, stop, x, produced, max_new, t0 }` — `smp/rng/hist/draft/offered/accepted` weg (kein Sampler, kein MTP) | q36:4707-4718 |
| 524-535 | `struct Sess { live, pos, used, active }` — keine eigene KV, kein Checkpoint-Ring, keine Bilder | q36:1752-1765 (Felder `:1756`, `:1758`, `:1760`, `:1761`) |
| 537-551 | `parse_ids(const char*)` — toleranter Scan, `int64_t`-Ids | q36:4604-4616 |
| 553-570 | `struct Serve` — `Runtime& R`, `const Options& o`, `mu`, `cv`, `deque lines`, `eof`, `atomic stop`, `slots(1)`, `n_active`, `sess(1)`, `use_clock`; Ctor | q36:4725-4741 |
| 572-587 | `poll_control()` — `BSTOP <n>` / `BYIELD` aus der Queue, Slot-stop | q36:4744-4757 |
| 589-627 | `window_plain()` — ein Schritt je aktivem Slot, `BT <slot> <id>` + `BDONE <slot> <n> <finish> <ms>`, EOS id 1, `max_new`, `stop`, Kontext; kein `poll_control` darin (wie q36) | q36:4913-4950 |
| 628-636 | `match_len` — reine Präfixschleife, Bildregeln `:4959-4969` entfallen | q36:4956-4958 |
| 637-645 | `resume_len` — nur striktes Präfix (`L == live.size() && L < ids.size()`) | q36:4979-4980 |
| 646-662 | `pick_session` — beste Wiederaufnahme, sonst leere, sonst LRU über `used`, nie aktive; Schleifenform behalten (eine Sitzung), `: 0` als Sicherheitsanker | q36:4990-5002 |
| 663-771 | `request(line)` — nur `GEN …` (`:5008` ohne GENI-Teil); `max_new` aus der Zeile (`:5025`), Fallback `o.max_new`, sonst `ERR bad request` (`:5069`); key=value-Block: jedes fremde Schlüssel wird **einmal pro Request** auf stderr angesagt (`strata-gemma4: ignoring <key>=<value> (…)`, Stil wie `:174-180` in dieser Datei) und verworfen; Vokabel-Check (`:5085`), Kontext-Check gegen `R.ctx` (`:5079`); Sitzungswahl + `used = ++use_clock`; `reuse == 0` → `live.clear(); pos = 0`; Prompt **in Fenstern** (`win = max(1, batch>1 ? batch : prefill)`), je Fenster `say_pp` (`:5137-5138`), `poll_control`, `if (n_active > 0) window_plain()`, Stop-Prüfung (`:5147`) → DONE `cancel` (`:5164`); `emit`-Lambda (`:5226-5235`, EOS **1**, `max_new`, stop); Decode-Schleife mit `if (pos + 1 > ctx) break;` (`:5257`); `say_done` (`:5266-5267`); stderr-Zusammenfassung ohne ckpt-Feld (`:5269-5273`) | q36:5004-5085, 5091-5168, 5219-5273 |
| 773-832 | `run()` — Leser-Thread (stdin → Queue, `STOP` sofort ins Atomflag, nie in die Queue, EOF-Flag, `detach`), Hauptschleife: `cv.wait` **nur** bei `n_active == 0`, Zeile holen, ohne Zeile und ohne Slots → `return 0`, ohne Zeile mit Slots → `window_plain(); continue;`, Dispatch `BSTOP `/`BYIELD`/`GEN`, sonst `ERR expected: GEN …` (`:5324`), nach jeder Zeile `if (n_active > 0) window_plain()`. **Kein READY hier** | q36:5286-5299, 5300-5313, 5316-5327 |
| 835-843 | `serve(Runtime& R, const Options& o)` — `Serve sv(R, o); rc = sv.run(); gpu::destroy(sv.R.S);` — das **einzige** destroy, auf jedem Weg genau einmal | q36:5332-5335 |
| 936-938 | `gpu_forward = !cpu_forward && (!o.tokens.empty() || o.serve) && have_gpu;` | Plan 3.1 Punkt 16 |
| 1099-1116 | `Runtime R;` + `cap` **vor** der Serve-Verzweigung: Nicht-Serve `tokens+decode+16` (unverändert), Serve `min(max_context, 512)` mit benannter Konstante `kGpuCapMax` und Verweis auf `kernels/gemma4_gpu.cu:38` (CAPMAX, `sm[CAPMAX*2]` :116, kein Kernel in dieser Welle); `R.load(...)`; Fehler → stderr + 3 | Plan 3.1 Punkte 7, 8, 16 |
| 1118-1127 | READY: eine Stelle, direkt nach dem erfolgreichen `load()`; GPU meldet `R.ctx` (das, was die Karte wirklich gab), CPU-Pfad bleibt `o.max_context` (`ready_ctx`) | q36:5284 |
| 1129-1142 | Verzweigung: `if (gpu_forward) { if (o.serve) return serve(R, o); return run_gpu_forward(R, o); }`; CPU-Zweig (`fwd::build_model` / `fwd::generate_tokens`) unverändert, Einmal-Betrieb | Plan 3.1 Punkte 9, 11, 16 |

Reihenfolge in der Datei: `Runtime` → `run_gpu_forward` → `Slot`/`Sess`/`parse_ids` → `Serve` → `serve`.
Der Auftrag wollte `Runtime` *nach* `run_gpu_forward`; das geht in C++ nicht, weil `run_gpu_forward`
schon `Runtime&` als Parameter hat und Mitglieder darauf zugreift (unvollständiger Typ). Die
Serve-Stücke sitzen wie beauftragt zwischen dem Ende von `run_gpu_forward` und `load_phase1`.

## Klammern des CUDA-Blocks (gezählt, nicht gebaut)

Skript: `brace_check.py` (Build-Wurzel). Kommentare, String- und Char-Literale werden vorher geleert,
`#if`/`#endif` werden per Schachtelung einander zugeordnet.

* Block `#if defined(STRATA_GEMMA4_CUDA)` Zeile **283** → `#endif` Zeile **851** (enthält `Runtime`,
  `run_gpu_forward`, `Slot`, `Sess`, `parse_ids`, `Serve`, `serve`):
  `{` 88 / `}` 88, `(` 567 / `)` 567, `[` 41 / `]` 41 — **ausgeglichen**.
* Alle übrigen CUDA-`#if`-Blöcke (37-49, 937-939, 943-945, 1051-1059, 1070-1081, 1101-1104, 1106-1123,
  1131-1133, 1144-1149): jeweils ausgeglichen.
* Ganze Datei (1190 Zeilen): `{` 177 / `}` 177 ausgeglichen. `(` 1075 / `)` 1076 und `[` 65 / `]` 64 —
  die Abweichung `-1 / +1` ist **vorbestehend** (derselbe Stand vor dem Nachtrag unten) und kommt aus
  Kommentaren, nicht aus Code. Kein Zusammenhang mit 1b.

Stand nach dem `NACHTRAG` (7 Zeilen mehr, alles ab der alten Zeile 323 um 7 später; per `grep -n`
nachgeprüft): `Runtime` 296, `load()` 315 (Puffer-Größen neu in 323-329), `step()` 429,
`run_gpu_forward` 491-520, `Slot` 524-529, `Sess` 537-542, `parse_ids` 546-558, `Serve` 564-840,
`serve` 845-850, `gpu_forward` 944, `Runtime R` + `cap` + `load()` 1113-1123, READY 1134,
Verzweigung 1144-1149. Die Tabelle oben steht auf dem Stand vor dem Nachtrag.

## NICHT GEMACHT

* **Sampling nicht angewandt** — `temperature/top_p/top_k/min_p/penalty_last_n/penalty_repeat/
  penalty_freq/penalty_present/seed` werden geparst, einmal pro Request auf stderr angesagt und
  verworfen. Diese Engine hat keinen Sampler (nur Argmax); eine Sampling-Struktur wäre eine erfundene
  zweite Wahrheit über die Tokenfolge.
* **`img_keys` ebenso abgewiesen** — Gemma hat in diesem Pfad keine Bilder (kein `build_images`,
  kein `GENI`).
* **Batch / `BT` / `BDONE` / `BADM` ungenutzt** — `window_plain()` ist vorhanden und lauffähig, aber
  `n_active` wird in dieser Welle nie > 0 (`request()` dekodiert die Antwort selbst, inline), also läuft
  der Hook nie. Er ist der Batch-Haken für die Welle mit mehreren Sitzungen.
* **MTP / spekulative Fenster** nicht gebaut (`PROJECT.md:23` "kein MTP", Drafter fehlt im GGUF).
* **Checkpoint-Ring** nicht gebaut — q36s `ckpt_save`/`ckpt_resume` kopieren GDN-Zustand, den Gemma
  nicht hat; Wiederaufnahme läuft über striktes Präfix (`q36_engine.cu:4979-4980`).
* **Vision** nicht gebaut.
* **CPU-Serve bleibt Einmal-Betrieb** — `--cpu-forward --serve` (und jeder Serve-Lauf ohne Karte) druckt
  READY und endet nach dem `--tokens`, das mitgegeben wurde (oder sofort), Exit 0. Der CPU-Zweig
  (`fwd::build_model` / `fwd::generate_tokens`) ist unangetastet geblieben, wie beauftragt.
* **Kontextdecke 512 Positionen** — `cap = min(max_context, 512)`; `CAPMAX = 512`
  (`kernels/gemma4_gpu.cu:38`, geteiltes `sm[CAPMAX*2]` :116), und diese Welle darf keinen Kernel ändern.
  `--max-context 256k` im Serve-Modus wird also gekappt und READY meldet 512.
* **Kein dritter Protokollort, keine vierte Engine** — READY/T/PP/DONE bleiben die q36-Formate aus 1a.

## BAUBARKEIT

1. **Nichts gebaut.** Kein Compiler im Auftrag. Geprüft wurde nur: Klammerzählung (oben),
   Struktur-Anker per `grep` (Namespace-Schluss, Funktionsanfänge), und das Durchlesen jeder neuen Zeile.
   Ein echtes `g++`/`nvcc` steht aus.
2. **Der `Runtime`-Umbau von `run_gpu_forward`** ist der riskanteste Teil: 172 Zeilen Körper sind in
   `load()` und `step()` umgezogen, ohne neue Arithmetik, aber mit geänderten Fehlerpfaden
   (`rc = 3; break;` → `return false`). Die printf-Formate und -Reihenfolge sind unverändert; die
   Ausgabe ohne `--serve` ist Zeile für Zeile nachgelesen, nicht gemessen.
3. **`Runtime` steht vor `run_gpu_forward`** (siehe oben) — Abweichung vom Auftragstext, zwingend.
4. **`std::cin` ist nicht verfügbar.** `std::getline(std::cin, l)` (q36:5288) braucht `<iostream>`; das
   steht in dieser Include-Kette nirgends (`engine.hpp`, `gguf_reader.hpp`, `gemma4_fwd.hpp` — nachgesehen)
   und der Auftrag erlaubt nur fünf neue Includes. Der Leser-Thread liest deshalb mit `std::fgets` auf
   `stdin` (`<cstdio>`, schon da) und setzt die Zeile bei Bedarf aus mehreren Pufferstücken zusammen
   (4 KiB-Puffer, eine lange GEN-Zeile geht). Sonst identisch: `\r` ab, `STOP` ins Atomflag ohne Queue,
   EOF-Flag, `detach`. Wenn `<iostream>` erlaubt wird, ist das in vier Zeilen auf q36 zurückgebaut.
5. **Abgetrennter Leser-Thread:** `reader.detach()` wie q36:5299. `run()` gibt nur zurück, wenn `eof`
   schon gesetzt ist — und das setzt der Thread selbst kurz vor seinem Ende. Der Thread hängt also nicht
   mehr in `Serve`, wenn `serve()` das `State` zerstört und zurückkehrt. Zu verifizieren ist nur, dass
   kein Pfad früher zurückkehrt; gesehen habe ich keinen.
6. **512-Decke und READY:** READY meldet `R.ctx`. Ein Request, der über 512 hinaus will, kriegt die
   `ERR prompt … exceeds the context` Zeile — der Server muss mit 512 planen (q36 meldet dort `E.ctx`).
   KV bei 512 ≈ 480 MiB; das `reserve` rechnet weiter mit `o.max_context` (8192) für `kv.windowed`,
   das verschenkt im Serve-Modus Reserve, ändert aber nichts an der Funktion.
7. **Namen auf Namespace-Ebene** (`Runtime`, `Serve`, `Slot`, `Sess`, `serve`, `parse_ids`, `ms_since`)
   sitzen — wie vorher `run_gpu_forward` — in `strata::gemma4` außerhalb der anonymen Namespace.
   Nachgesehen: keine andere Datei in diesem Namespace, also kein ODR-Stoß. `Options`/`LayerPlan`
   kommen aus der anonymen Namespace, genau wie in 1a.
8. **`STOP` im Leerlauf weckt den Loop nicht** (q36-parität: der Thread notifyt bei `STOP` nicht). Ein
   `STOP` zwischen zwei Requests wird ignoriert; beendet wird durch EOF. Der Server muss `STOP` während
   eines Requests schicken — wie bei q36.
9. **No-op-Warnungen:** `n_active` wird nie erhöht, `Slot::t0` nie gesetzt, `Sess::active` nie wahr.
   Alles gelesene Felder, keine Warnung zu erwarten; es ist der tote Batch-Pfad.

## TESTVORSCHLAG

Nach dem Bau: `strata --native gemma.gguf --serve` (GPU-Bau, ohne `--cpu-forward`), dann auf stdin —

1. **erster Request** (die Beweisfolge aus `docs/gemma4/PROJECT.md:53`/`:56` und Plan-Abnahme Zeile 300),
   mit kleinem `max_new`, damit die gehaltene Folge kurz und vorhersagbar wird:

   ```
   GEN 2 237323,236881,236888,108,7243
   ```

   Erwartet: `READY 512 stop` **vor** der ersten gelesenen Zeile, dann `PP 5 5 …` (ein Fenster,
   `--prefill` 512 > 5 Prompt-Tokens), dann 2 `T`-Zeilen — ihre Werte seien `t1` und `t2` —, dann
   `DONE 2 5 <prompt_ms> <decode_ms> length 0 0 0 0 0 0 0 0.0 5 0`: reuse-Feld (8. Feld) **0**,
   read-Feld (14.) 5. Die Argmaxe der fünf Positionen müssen die Folge aus `PROJECT.md` bleiben.
   Danach hält die Sitzung **6** Token: die 5 Prompt-Ids plus `t1` — `t2` wird gemeldet, aber nie
   zurückgespielt, weil die Antwort dort endet.

2. **zweiter Request: dieselbe Konversation, ein Token weiter.** Wiederaufnahme gibt es nur beim
   **strikten Präfix** (Auftrag Punkt 6, `q36_engine.cu:4979-4980`): die gehaltene Folge muss
   vollständiger Anfang des neuen Prompts sein. Ein Prompt aus den 5 alten Ids plus einer weiteren trifft
   zwar fünf Positionen, ist aber kürzer als die gehaltenen sechs → reuse 0, alles wird neu gelesen
   (das ist q36-Regel, kein Fehler). Also die gehaltene Folge weitersenden:

   ```
   GEN 2 237323,236881,236888,108,7243,<t1>,108
   ```

   (`<t1>` = der erste `T`-Wert aus Request 1; die abschließende 108 ist der eine frische Token.)

   Erwartet: **kein** zweites `READY`, kein zweites `gpu load`, kein zweites `arena pin` — nur
   `PP 1 1 …` (ein einziger frischer Token, die sechs Präfix-Zellen bleiben stehen), 2 `T`-Zeilen,
   `DONE 2 7 … length 0 0 6 0 0 0 0 0.0 1 0`: **reuse-Feld = 6**, read-Feld = 1. Die stderr-Zeile muss
   `session 0: prompt 7 tokens = 6 reused + 1 read …` sagen. Ein zweiter Load (`gpu load`-Zeile noch
   einmal, ~0,4 s obendrauf) wäre der Fehlschlag dieses Tests.

Danach stdin schließen (EOF): der Prozess geht mit Exit 0 aus, ohne dass eine weitere Zeile kommt.
Zum Testen des Abbruchs: `STOP` **während** eines laufenden Requests → `DONE … cancel` binnen eines
Fensters; `STOP` im Leerlauf tut nichts (q36-parität, Punkt 8 oben).

## NACHTRAG — Verifikation nach der Implementierung

Der Stand ist Zeile für Zeile gegen `q36_engine.cu`, `kernels/gemma4_gpu.hpp` und die 1a-Fassung gelesen
(git nur lesend: `git diff` zum Abgrenzen der Änderungen). Ergebnis:

* **Ein echter Fehler, behoben:** `logits`, `row`, `top_ids`, `top_wts` waren nie belegt. Der Umbau hat
  die vier Hilfsfelder aus `run_gpu_forward` in `Runtime` verschoben, ihre Größe aber nicht mitgenommen
  (1a:383-386 legte sie mit `n_vocab`, `n_embd`, `n_expert_used` an). `step()` hätte in leere Vektoren
  geschrieben — `memcpy` über `row.data()` (null), `forward_layer` mit leerer `top_ids`-Spitze,
  `head_logits` in eine leere `logits`-Spitze — also Absturz beim ersten Positionsschritt, im Serve-
  **und** im Einmal-Pfad. Behoben in `Runtime::load`, jetzt Zeilen 323-329: vier `assign` direkt nach
  `gpu::create`, mit Kommentar. Das ist die einzige Änderung am Code nach der Abgabe; sie erklärt die
  +7 Zeilen oben.
* Nachgeprüft für richtig befunden: `pos == live.size()` in beiden Schleifen (Fensterloop und
  Decode-Schleife schreiben Zelle `pos` und erhöhen danach); die Grenze `pos + 1 > ctx` lässt Zelle
  `ctx-1` gerade noch zu; EOS auf id 1 (`docs/gemma4/journal/tokenizer-gemma4.md:3` bestätigt
  `bos 2 eos 1 mask 4 pad 0 unk 3`); die `emit`-Reihenfolge entspricht q36 `:5231-5233`; die
  Nicht-Serve-Ausgabe entspricht 1a (die Menschenzeile sitzt jetzt in `step()`, aber an derselben Stelle
  im Ablauf, und auf den `rc = 3`-Pfaden wird sie — wie vorher — nicht gedruckt); `gpu::destroy` genau
  einmal je Pfad (`load()`-Fehlerpfade setzen `S = nullptr`, `serve()` zerstört am Loop-Ende,
  `run_gpu_forward` am Ende seines Laufs); der Mittelteil von `load_phase1` ist unverändert (der Diff
  zeigt dort nur die `gpu_forward`-Zeile); Klammerausgleich nach dem Nachtrag neu gezählt, oben.
* Zwei Test-Erwartungen berichtigt (Abschnitt `TESTVORSCHLAG`): der zweite Request muss die gehaltene
  Folge **verlängern**, sonst greift die strikte Präfixregel nicht und das reuse-Feld bleibt 0 — der
  Test hätte dann die Wiederverwendung nicht geprüft.
* Offen bleibt, was oben offen steht: der Build und die Punkte in `BAUBARKEIT`.

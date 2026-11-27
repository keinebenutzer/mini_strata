# Gemma-4 an die Serve-Maschinerie — Integrationsplan

Ast `agent/hermes-gemma4-merge-0168`, Commit `2322c71c0`, Engine 0.1.68.
**Diese Welle liefert die Abschnitte 1 und 2.** Die Abschnitte 3 (Entwurf in drei Stufen),
4 (Risikoliste), 5 (Aufwandschätzung) und 6 (Was nicht gebaut wird) folgen in einer Folgewelle.
Alle Zeilenangaben sind nachgemessen (`grep -n` + gezielte `sed -n`-Bereiche), kein Code wurde geändert.

## Abschnitt 1 — Protokollkarte q36 (`engine/src/qwen35/q36_engine.cu`, 5.658 Zeilen)

### 1.1 Protokoll und Start

- Protokollzeile im Kopf: `q36_engine.cu:17` — `--serve` ist das Engine-Protokoll von `serve/server.py`:
  READY / GEN / T / DONE / STOP / PP (plus Batch-Varianten BGEN / BT / BDONE / BSTOP / BADM, Kommentar
  `q36_engine.cu:4720-4724`).
- Schalter `--serve`: `q36_engine.cu:5361` (`serve_mode = true`); unbekannte Schalter, die der Server
  mitschickt, werden im Serve-Modus angesagt und übersprungen statt fatal: `q36_engine.cu:5405-5411`.
- Startreihenfolge in `strata::qwen35::run` (`q36_engine.cu:5339`): Argumente 5348-5419 → Modell laden
  `load(model, m, err, mtp_d > 0)` `q36_engine.cu:5461` → `E.init(m, ctx, chunk, batch, vision)`
  `q36_engine.cu:5522` (Definition `q36_engine.cu:1962`) → Experten-Platzierung `place_experts(...)`
  `q36_engine.cu:5523` (Definition `q36_engine.cu:4247`) → `E.reset()` `q36_engine.cu:5555` (Definition
  `q36_engine.cu:2263`) → `E.warmup()` `q36_engine.cu:5561` (Definition `q36_engine.cu:4027`) → Verzweigung
  `if (serve_mode) return serve(E);` `q36_engine.cu:5562`; `serve(E)` = `Serve sv(E); sv.run()`
  `q36_engine.cu:5332-5335`.
- Das Modell bleibt also im Prozess, bevor die erste Zeile auf stdout steht; der Serve-Loop ist der letzte
  Zweig von `run`, alle Vorarbeit (Load, Init, Platzierung, Warmup) läuft genau einmal.

### 1.2 Kontroll-Schleife (`Serve::run`)

- `int run()` `q36_engine.cu:5281`; erst optionale INFO-Zeilen: `INFO batch_slots=%d slot_cache=1`
  `q36_engine.cu:5282`, Experten-Platzierungszeile `expert_info_line` `q36_engine.cu:5283` (Quelle
  `q36_engine.cu:1807-1814`).
- **READY**: `std::printf("READY %d stop\n", E.ctx)` `q36_engine.cu:5284` + `fflush` 5285 — der Kontext wird
  dem Frontend mitgeteilt, bevor irgendetwas gelesen wird.
- **Leser-Thread** (stdin → Queue): `q36_engine.cu:5286-5299`, detach 5299. Zeile für Zeile `getline` 5288,
  `\r`-Abschneiden 5289, `STOP` sofort ins Atomflag `stop` 5290 (ohne Queue), alles andere unter Mutex in
  `lines` 5291-5293, EOF setzt `eof` 5295-5297.
- **Hauptschleife**: `q36_engine.cu:5300-5328`. Sie wartet auf der Queue nur, wenn kein Slot aktiv decodiert
  (`cv.wait` nur bei `n_active == 0`, 5304-5305); EOF ohne aktive Slots beendet den Prozess (5310-5311).
  Keine Zeile, aber Slots aktiv → eigener Decode-Fenster-Schritt `window()` 5314. `BSTOP <slot>` 5316-5318,
  `BYIELD` 5319-5320, `GEN`/`BGEN` → `request(line)` 5321-5322, sonst `ERR` 5323-5324. Nach jeder Zeile, wenn
  Slots laufen: ein Fenster 5327. Der Serve-Loop ist also nie blockiert, solange irgendwo Decode-Arbeit liegt.

### 1.3 Request annehmen (`Serve::request`)

- `void request(const std::string& line)` `q36_engine.cu:5004`. Verb-Erkennung GEN / GENI / BGEN / BGENI
  5005-5006, falsches Verb → `ERR expected: GEN ...` 5007-5008.
- Slot-Nummer bei `BGEN <slot>`: 5014-5024; belegter oder unexistenter Slot → `ERR BGEN: no such free slot`
  5020. `max_new` 5025.
- `key=value`-Parameter (Sampling): 5028-5059 — `temperature` 5037, `top_p` 5038, `top_k` 5039, `min_p` 5040,
  `penalty_last_n` 5041, `penalty_repeat` 5042, `penalty_freq` 5043, `penalty_present` 5044, `seed` 5045,
  `img_keys` 5046-5056. Struktur: `Sampling smp` 5026.
- Token-ids am Zeilenende: `parse_ids(p)` 5067 (Definition 4604). Prüfungen: `max_new`/leere ids → ERR
  5068-5069, fehlendes `--vision` 5073-5074, `prompt + max_new > ctx` → ERR 5078-5079, id außerhalb
  Vokabular → ERR 5083-5085. Bilder: `ImgReq` + `build_images` 5086-5090.
- Vor dem Request wird das Abbruchflag gelöscht: `stop.store(false)` 5091.

### 1.4 Sitzungs-Auswahl und Wiederaufnahme (Konversationszustand)

- Sitzungs-Wahl allein (ohne Batch): `pick_session` `q36_engine.cu:4990-5001` — die Sitzung, die am weitesten
  wiederaufnehmen kann, sonst eine leere, sonst die am wenigsten benutzte (LRU-Feld `Sess::used`
  `q36_engine.cu:1761`, fortgeschrieben in `load_cur` 1950); eine decodierende Sitzung wird nie genommen
  (4994).
- `BGEN` nimmt den genannten Slot 5093 und darf den Zustand einer anderen Sitzung herüberkopieren: bester
  Finder über alle inaktiven Sitzungen 5096-5102, `E.copy_session(src, s)` 5105 (Definition 3909).
- Sitzung umhängen: `E.select(s)` 5109 (Definition `q36_engine.cu:1938`, `load_cur` 1944-1952 — tauscht
  conv/S/kc/vc/hlast/pos des aktuellen Engine-Zustands).
- Wiederaufnahme-Länge: `resume_len` `q36_engine.cu:4976-4986` über `match_len` 4954-4970 (längste gemeinsame
  Prefix-Kette der gehaltenen Tokens `ss.live`, `q36_engine.cu:1758`); ohne Checkpoints nur bei striktem
  Prefix (4979-4980), sonst der neueste GDN-Checkpoint unterhalb der Abweichung (4984, `ckpt_at_or_below`
  2280).
- `reuse == 0` → `E.reset()` und `live`/`imgs` leer (5110-5113); `reuse < live.size()` → Checkpoint
  zurückholen `E.ckpt_resume(ss, reuse, rd)` 5118 (Definition 2329), `live.resize(reuse)` 5124, Bilder
  abschneiden 5125-5129. Checkpoint-Ring pro Sitzung: `Ckpt` 1738-1747, Save 2294-2317.

### 1.5 Prompt vorladen (PP-Zeilen)

- Vortransformierter Prompt ab `reuse`: `E.process(ids.data() + reuse, fresh, callback)` 5136 (Definition
  3689, chunked Lesen), `fresh = ids.size() - reuse` 5134.
- **PP-Zeile je gelesenem Chunk**: `std::printf("PP %lld %lld %.0f %.1f\n", done, fresh, ms, tok/s)`
  `q36_engine.cu:5137-5138` mit `fflush` 5139 — Fortschritt an das Frontend, noch vor dem ersten Token.
- Zwischen den Chunks: `poll_control()` 5141 (nimmt BSTOP/BYIELD vorweg, Definition 4744-4757) und
  `read_windows` Decode-Fenster der anderen Slots 5143 (Umgebungsvariable `STRATA_Q36_READ_WINDOWS`
  4736-4741) — ein langer Prompt blockiert die decodierenden Slots nicht.
- Abbruch mitten im Prompt: `stop.load()` im Callback 5147 → `cancelled`, DONE-Zeile mit `cancel` als
  Finish-Grund 5164 (plus `BADM <slot> 0` 5165).
- Gehaltene Tokens fortschreiben: `ss.live.insert(...)` 5150, Bilder mit Zellenprüfung behalten 5152-5158;
  Position zurückschreiben `E.sess[E.cur].pos = E.pos` 5161.

### 1.6 Decode-Fenster und Antwortzeilen

- Sampling-Vorbereitung: RNG mit Seed 5169, Penalty-Fenster `penalty_history_start` 5173, Decode-Uhr `d0`
  5174; spekulativer Pfad nur für greedy Einzelrequests: `spec` 5181.
- **T-Zeile je Token** (Einzelrequest): `emit`-Lambda `q36_engine.cu:5226-5235` — `std::printf("T %d\n", t)`
  5227 + `fflush` 5228, EOS-Prüfung `is_eos` 5231 (Definition 4618), `max_new`-Grenze 5232, Abbruch →
  `finish = "cancel"` 5233. Erster Token: greedy `E.greedy()` 5184 (Definition 4056) oder Sampling über
  `E.host_logits` 5187 (Definition 4061) + `sample` 5188 (Definition 4574).
- MTP-spekulativer Schritt: `E.spec_step(nx, ..., &stop)` 5239 (Definition 3960), verworfene Drafts enden
  mitten im Fenster sauber (5246-5253). Einzelschritt sonst: `E.process(&one, 1, ...)` 5259, nächster greedy
  5262; Kontextgrenze `E.pos + 1 > E.ctx` 5257.
- **DONE-Zeile** am Antwortende: Format `DONE produced ids prompt_ms decode_ms finish accepted offered reuse
  fresh ...` `q36_engine.cu:5266-5267`, `fflush` 5268; Statistik nach stderr 5269-5273; Peer-Tier-Zeile
  5274-5277 (`tier_snap` 1851, `tier_line` 1856).
- Batch-Pfad (`BGEN`): erster Token als `T` 5190, DONE schon bei Ziel/EOS 5196-5197, sonst Slot befüllen
  5198-5210 (`struct Slot` 4707-4718: `active/stop/x/produced/max_new/smp/rng/hist/t0/draft`), Sitzung
  `active` + `n_active` 5209-5210, `BADM <slot> <weiter>` 5212.
- **Decode-Fenster über alle aktiven Slots**: `window()` 4900-4911 (wählt `window_mtp` 4764 oder `window_plain`
  4913). `window_plain` 4913-4952: `E.step_rows` 4918 (Definition 3817), je Slot eine **BT-Zeile**
  `BT <slot> <token>` 4935, Endprüfung EOS/Abbruch/max_new/Kontext 4938-4939, **BDONE-Zeile**
  `BDONE <slot> <produced> <finish> <ms>` 4941, Slot und Sitzung deaktivieren 4942-4944. `window_mtp`
  4764-4899 mit `run_rows` (Definition 3770), BT 4837, BDONE 4843.

### 1.7 STOP / BSTOP (Abbruch)

- Globales `STOP` (Zeile): Leser-Thread 5290 → `stop`-Atomflag; der Decode-Loop prüft es bei jedem emit
  (5233) und im Prompt-Callback (5147); Antwort endet mit `cancel` (5164 / 5233 → DONE 5266).
- `BSTOP <slot>`: Hauptschleife 5316-5318 setzt nur `slots[b].stop`; zwischen Fenstern greift
  `poll_control()` 4744-4757 (aus der Queue gezogen, 4747-4750), Ende als `BDONE ... cancel` 4843/4941.
  Abbruch kostet also höchstens ein Fenster (~ein Token).

### 1.8 Konversations- und Slot-Zustand (Strukturen)

- `Engine::Sess` `q36_engine.cu:1752-1766`: `conv/S/kc/vc` (GDN-Recurrent-Zustand + Attention-K/V je
  Schicht), `ksc/vsc` (Skalen), `hlast`, `pos`, `rdelta`, **`live`** = die Tokens, deren Zustand sie hält
  (1758), `imgs`, `active` (Batch-Slot decodiert darin), **`used`** (LRU-Zeitmarke 1761), Checkpoint-Ring
  `ckpts` 1762-1764.
- Sitzungs-Feld: `std::vector<Sess> sess; int n_sess, cur` 1766-1767; `--batch N`/`--slots` 5382;
  VRAM-Zuteilung je Sitzung mit klarer Fehlerzeile bei Platzmangel 2142-2157; `alloc_session` 1905.
- `struct Slot` 4707-4718 (Batch-Decodestatus), `struct Serve` 4725-4741 (Queue, Mutex, CV, Stopflag,
  `slots`, `n_active`, `read_windows`).

### 1.9 Experten-LRU-Slot-Tier (Hybrid-Modus)

- Schalter: `--expert-vram` 5384, `--expert-slots` 5386, `--cpu-threads` 5385, `--hybrid-rows` 5392,
  Peer-Karte 5388-5390. Hybrid-Flag und `n_slots` im Modell: 1278/1284.
- `place_experts` 4247 baut den Plan über `hybrid_fit.hpp`: Slotzahl aus dem Budget 46-64
  (`hybrid_plan_with`), Fallback ohne Staging-Paar 66-78 (`hybrid_plan`,
  `engine/include/strata/qwen35/hybrid_fit.hpp`).
- Score-Tabelle je Schicht (`Hy`): `slot_of`/`exp_in_slot`/`score` 1793-1805 (Scores werden halbiert, 1798);
  Routingscores speisen `after_rows` 1878-1885.
- **Rebalance alle 32 Positionen**: `kRebalanceEvery = 32` 1869; `rebalance(8)` 3445-3499 (Operatoren:
  absteigend sortieren 3458, Opfer = Bewohner außerhalb der Top-S mit niedrigstem Score 3459-3460);
  Peer-Tier-Rebalance 3506; Rebalance nach jedem Prompt 3744/3748; alle 32 Fenster im Batch 3813.
- Slot-Zugriff im Kernel: nur Experten mit `slot_of[x] >= 0` werden gruppiert (`k_group_hy` 775-797), der
  Rest läuft über die CPU-Pool-Zeilen (3124-3144, 3184-3198).

## Abschnitt 2 — Gegenkarte Gemma-Pfad (`engine/src/gemma4/gemma4_main.cpp`, 728 Zeilen)

### 2.1 Einstieg: am Engine-State vorbei

- `engine/src/program/generate.cpp:3828` — `if (family == strata::ModelFamily::Gemma4) return
  strata::gemma4::run(argc, argv);`. Der Hauptschalter `serve` (`generate.cpp:1084`, `--serve`
  `generate.cpp:4081`) und der Serve-Block des Hauptpfads werden nie erreicht: der Gemma-Zweig verlässt
  `generate.cpp`, bevor Engine-Zustand entsteht.
- `strata::gemma4::run` `gemma4_main.cpp:719-727`: nur `try { load_phase1 }` mit Exception → Exit 3.

### 2.2 Was `load_phase1` heute tut (laden → vorwärts → Ende)

- `load_phase1` `gemma4_main.cpp:428`: `parse_args` 431-433; GGUF mmap-open 438; Architekturwache 441-445;
  Geometrie 446-450; Layout-Tabelle 453-457; Schichtpläne mit Experten-Slice-Geometrie 460-500
  (`expert_slice_bytes` 191-196, `stride` 491); KV-Budget für den einmaligen Kontext 504-505
  (`kv_budget` 221-229); Zwei-Tier-Budget 507-545 (Reserve 521, Slotzahl 526-534, `gpu_forward` erzwingt
  `slots = 0` 536-538); menschenlesbare Zusammenfassung 548-589; Platzierung: Host-Arena 606-616
  (`resize` 612), VRAM-Blobs `cudaMalloc` 628-633, H→D-Kopie je Experte 635-666 (`cudaMemcpy` 647),
  **Blobs sofort wieder `cudaFree`** 677-678; dann ein Forward und Schluss: GPU-Zweig 686-688, CPU-Zweig
  689-714 (`ExpertPlacement` 690-705, `build_model` mit `cap = tokens + decode + 16` 707-708,
  `fwd::generate_tokens` 712, Definition `gemma4_fwd.hpp:551`), `return` 713/714 → **der Prozess endet nach
  der einen Schleife**.
- Schalterlage (`parse_args` 69-183): `--tokens`/`--tokens-file` 107-140, `--decode` hart bei 4 gedeckelt
  141-148, `--cpu-forward` 149-150, `--gpu` = nur `CUDA_VISIBLE_DEVICES`-Cap 151-156, `--no-place` 157-158,
  `--kv` nur fp16/fp32 90-91 + Validierung 175-178. **Kein `--serve`, kein `--max-new`, kein `--batch`,
  kein `--slots`.**

### 2.3 Der GPU-Decode heute (`run_gpu_forward`)

- `run_gpu_forward` `gemma4_main.cpp:239-426`: KV-Raum je Aufruf fest: `cap = tokens + decode + 16` 244,
  `gpu::create(g, cap, err)` 245 (Kopf `gemma4_gpu.hpp:120`, `State` 85-108: `kvK/kvV` F32 93,
  Experten-Slice-Cache `cache_k` 105 / `cache` 107 / `cache_id` 108); Upload rope + token_embd 261-262,
  dichte Seite je Schicht 305; Experten-Host-Sichten 267-330; Arena pinnen 327 (`pin_host_arena`,
  `gemma4_gpu.hpp:146`); Experten-Cache an 332 (`enable_expert_cache`, `gemma4_gpu.hpp:152`; LRU-Zeitmarken
  `gemma4_gpu.cu:245-246`, Slot-Wahl/Vertreibung 584-603).
- Decode-Schleife 351-411: Einbettung host-seitig dequantisiert + hochgeladen 353-363 (`set_embedding` 363),
  `forward_layer` je Schicht 369 (`gemma4_gpu.hpp:130`), `head_logits` 376; Vokabel-Scan mit top-5 und
  logprob auf dem Host 383-400; **Ausgabe ist die Menschenzeile** `pos N tok ... | top5: ...` 401-404,
  nicht `T`/`PP`/`DONE`; **greedy ohne alles**: `seq.push_back(max_id)` 411 — kein EOS-Test (im ganzen Pfad
  findet sich kein `is_eos`/EOS-Check), kein Abbruch, kein Sampling; Abbruch nur bei Fehlern (`rc = 3` bricht
  363/369/376/397). Ende: t/s-Zeile 416-417, Cache-Statistik 419-420, `gpu::destroy(S)` 423 → KV und
  Experten-Cache sind weg, Rückkehr nach `load_phase1`, Prozess aus.

### 2.4 Fehlende Zustände (Gegenüberstellung)

| Zustand | Gemma-Pfad heute (Beleg) | q36-Vorbild (Beleg) |
|---|---|---|
| Serve-Loop, Protokollzeilen | Menschenzeilen 401-404, kein `--serve` in `parse_args` 69-183 | READY 5284, T 5227, PP 5137, DONE 5266, Leser-Thread 5286-5299 |
| KV-Lebensdauer über Requests | `State` je Aufruf: `create` 245, `cap` 244, `destroy` 423; CPU: `build_model` 708, `return` 712-714 | Sitzungs-Feld `sess` 1766, `select`/`load_cur` 1938/1944, Cache je Sitzung 2142-2157 |
| Konversation / Wiederaufnahme | kein `live`, kein Prefix-Vergleich; Prompt wird je Aufruf komplett neu gelesen (Schleife ab 351) | `live` 1758, `match_len` 4954, `resume_len` 4976, Checkpoints 1738/2280/2329 |
| Slot-Identität / Batch | kein Slot, keine Sitzungsnummer, kein BT/BDONE | `Slot` 4707-4718, BT 4935, BDONE 4941, BADM 5212, `pick_session`-LRU 4990-5001 |
| Abbruch | kein Stop-Flag; Schleife endet nur bei Fehler (`rc` 363/369/376) oder Budget 410 | STOP 5290, `stop`-Flag 5233/5147, BSTOP 5316-5318 + `poll_control` 4744-4757 |
| EOS / Finish-Gründe | kein EOS-Test im ganzen Pfad (grep leer), Ziel = Schrittanzahl 410 | `is_eos` 4618 in emit 5231, `finish` length/stop/cancel 5231-5233/4938-4939 |
| Sampling / Vorlage | greedy nur 411 (CPU: `generate_tokens` `gemma4_fwd.hpp:551`), keine Parameter | `Sampling` 5026, key=value 5037-5045, `sample` 4574, Penalty-Fenster 5173 |
| Fortsetzungs-Tokens | `seq.push_back(max_id)` 411, `seq` lebt nur in diesem Aufruf 340 | `ss.live`-Fortschreibung 5150/5246/5260, Positionsrückgabe 5264 |
| Experten-Bewirtschaftung | statisch beim Laden: Slots aus Budget 526-534, GPU-Pfad erzwingt `slots = 0` 536-538; Slice-Cache K fix 332 (`gemma4_gpu.cu:245-246/584-603`) | Hybrid-Tier mit Scores 1793-1805, `rebalance` 3445 alle 32 (`kRebalanceEvery` 1869), `hybrid_fit.hpp` 46-78 |
| KV-Breite / Kontext | `--kv` fp16/fp32 nur 90-91/175-178; Budget einmalig 504-505 | `--kv` fp32/fp16/int8/fp4 5393-5404, je Sitzung 2142-2157 |

Kernsatz: dem Gemma-Pfad fehlt nicht ein Protokoll-Zweig, sondern der gesamte Zustand darunter —
Sitzungs-Feld mit `live`/`used`/Checkpoint-Ring, Slot-Tabelle, Stop-Flag und die Rebalance-Schleife der
Experten-Slots. Die GPU-Seite (`gemma4_gpu.hpp:85-108`) bringt immerhin KV-Puffer und einen
LRU-Slice-Cache mit (`gemma4_gpu.cu:245-246/584-603`), aber beides läuft prozesslokal und stirbt mit
`gpu::destroy` 423.

## Abschnitt 3 — Entwurf in drei Stufen

Drei Stufen, jede für sich abnehmbar. Stufe 1 bringt den Modell-Zustand in einen persistenten Prozess,
Stufe 2 bewirtschaftet darin die Experten, Stufe 3 macht den KV-Raum klein genug für 4 GiB. Die Reihenfolge
ist keine Rangliste, sondern eine Abhängigkeit: Stufe 2 braucht Decode-Fenster, in denen überhaupt
Routing-Scores anfallen (`q36_engine.cu:1878-1886`), Stufe 3 braucht eine KV, die länger lebt als ein
Binary-Aufruf (`gemma4_main.cpp:423`).

### 3.1 Stufe 1 — Serve-Loop für den Gemma-Pfad (Modell bleibt im Prozess)

**Mechanisch übernehmbar (Zeile für Zeile, höchstens umzubenennen):**

| Stück | Vorbild | Anmerkung |
|---|---|---|
| `struct Serve` — Queue, Mutex, CV, EOF, Stopflag, Slots | `q36_engine.cu:4725-4737`, Ctor `:4739-4741` | nur `Engine& E` (`:4726`) ist die Kopplung |
| Kontroll-Schleife `run()`, Abschluss `};` | `q36_engine.cu:5281-5329`, `:5330` | reine Protokollschleife, kein Modellbezug |
| Leser-Thread stdin→Queue, `STOP` sofort ins Atomflag, EOF | `q36_engine.cu:5286-5299` (`getline` 5288, STOP 5290, detach 5299) | übernehmbar |
| Hauptschleifenregel "keine Zeile, aber Slots aktiv → Fenster", EOF ohne Slots = Prozessende | `q36_engine.cu:5300-5313` (`cv.wait` nur bei `n_active == 0` 5305, `return 0` 5310-5312) | Kern des Loops |
| `parse_ids` | `q36_engine.cu:4604-4616` | formneutral |
| Sampling-Block `key=value` | `q36_engine.cu:5028-5058` (`seed` 5045) | schreibt in eine geteilte `Sampling`-Struktur |
| Protokollzeilen READY / INFO / T / PP / DONE / BT / BDONE / BADM / ERR | `:5284`, `:5282`, `:5227`, `:5137-5138`, `:5266`, `:4935`, `:4941`, `:5212`, `:5008` `:5020` `:5069` `:5079` `:5324` | Formate bleiben, wie sie sind |
| `poll_control` — BSTOP/BYIELD zwischen Fenstern | `q36_engine.cu:4744-4757` | Abbruch kostet höchstens ein Fenster |
| Unbekannte Schalter im Serve-Modus ansagen und überspringen | `q36_engine.cu:5405-5411` | sonst scheitert der Start an jedem Schalter des Frontends |
| Sitzungs-Wahl nach Präfix, sonst LRU | `q36_engine.cu:4990-5002` | Politik ist formneutral |
| Präfix-Vergleich über die gehaltenen Tokens | `q36_engine.cu:4955-4970` (Tokenschleife 4956-4958) | Bildregeln 4959-4969 fallen weg |

**Eigen zu schreiben, weil im Vorbild modelgebunden:**

- `is_eos` — q36 hartcodiert Qwen-IDS (`q36_engine.cu:4618`); Gemmas EOS ist **1**
  (`tokenizer-gemma4.md:3`: `bos 2 eos 1 mask 4 pad 0 unk 3`).
- Sitzungs-Körper — q36s `Sess` hält GDN-Convol/S-Zustand und Skalen (`q36_engine.cu:1752-1765`,
  `alloc_session` `:1905-1935`); Gemma braucht nur KV + `live` (`:1758`) + `pos` (`:1756`) + `used`
  (`:1761`). Die KV liegt als zusammenhängender Puffer schon vor (`gemma4_gpu.hpp:93`,
  Allokation `gemma4_gpu.cu:292`).
- Checkpoints — q36s `ckpt_save` (`:2296-2316`) und `ckpt_resume` (`:2329-2354`) kopieren conv/S; ohne
  GDN gegenstandslos. Wiederaufnahme in Stufe 1 nur bei striktem Präfix, das ist der q36-Pfad mit
  `ckpt_n = 0` (`q36_engine.cu:4979-4980`).
- `window_mtp` (`q36_engine.cu:4764-4897`) entfällt (kein MTP, `PROJECT.md:23`); `window()`
  (`:4900-4910`) wird zu `window_plain` (`:4913-4950`) allein.
- Bilder/Vision (`q36_engine.cu:4630-4703`) entfallen; `img_keys` (`:5046-5057`) bleibt als abgewiesener
  Schlüssel.

**Einfügeorte (`Datei:Zeile`):**

1. `gemma4_main.cpp:66/67` — neue Felder in `struct Options` (`:54-67`): `bool serve`, `int64_t max_new`,
   `int batch`. usage-Text `kUsage` `:46-52`, dort Zeile `:49` (`(N <= 4)`), muss `--serve` ohne Cap
   ausweisen.
2. `gemma4_main.cpp:160/161` — `--serve` und `--max-new` als neuer `else if`-Zweig zwischen
   `--list-tensors` (`:159-160`) und `--help` (`:161`).
3. `gemma4_main.cpp:145-148` — der `--decode`-Cap (`err = "--decode is capped at 4"` `:146`) greift nur
   noch außerhalb des Serve-Modus; im Serve-Modus kommt die Schrittzahl aus dem Request
   (`q36_engine.cu:5025`).
4. `gemma4_main.cpp:179-182` — die Prüfung `--decode needs --tokens` entfällt im Serve-Modus; Requests
   bringen ihre Tokens selbst (Hauptpfad-Vorbild `generate.cpp:5008`).
5. `gemma4_main.cpp:164` — vor dem `else`-Zweig mit `unknown argument` (`:164-167`) die
   q36-Toleranz `q36_engine.cu:5405-5411` einbauen.
6. `gemma4_main.cpp:426/428` — neuer Block zwischen dem Ende von `run_gpu_forward` (`:425`, `#endif`
   `:426`) und `int load_phase1` (`:428`): `struct Serve` + Serve-Funktion, Körper nach
   `q36_engine.cu:4725-4741` und `:5281-5335` (`serve(Engine&)` `:5332-5335`).
7. `gemma4_main.cpp:244-245` — `cap` (`:244`) und `gpu::create` (`:245`) müssen **vor** der
   Serve-Verzweigung stehen und der Loop-Lebensdauer folgen; heute sitzen sie mitten in
   `run_gpu_forward`.
8. `gemma4_main.cpp:423` — `gpu::destroy(S)` darf nicht mehr am Ende eines Aufrufs stehen, sondern nur
   beim Loop-Ende (Regel `q36_engine.cu:5310-5312`); sonst verdampft der Zustand je Request.
9. `gemma4_main.cpp:687` — `if (gpu_forward) return run_gpu_forward(...)` wird im Serve-Modus auf den
   Loop umgebogen; der CPU-Zweig `:707-712` (`cap` `:707`, `fwd::generate_tokens` `:712`) bekommt
   denselben Loop, sonst bleibt `--cpu-forward` Einmal-Betrieb.
10. `gemma4_main.cpp:401-405` — die Menschenzeile (`pos %lld tok ...` `:401-402`, `fflush` `:405`) wird im
    Serve-Modus auf `T` / `PP` / `DONE` umgestellt (`q36_engine.cu:5227`, `:5137-5138`, `:5266`); `READY`
    (`:5284`) vor der ersten gelesenen Zeile.
11. `gemma4_main.cpp:411` — `seq.push_back(max_id)` in eine `emit`-Lambda überführen
    (`q36_engine.cu:5226-5235`) mit EOS-Test (Gemma: id 1) und `max_new`-Grenze; heute endet die
    Schleife nur über die Schrittbindung (`:351`, `:410`) oder Fehlerbrüche (`:363`, `:369`, `:376`).
12. `gemma4_main.cpp:351` — die Bindung `n_prompt + o.decode` kommt pro Request aus `max_new`
    (`q36_engine.cu:5025`), die Promptlänge aus `parse_ids` (`:4604-4616`); die Kontextprüfung
    `prompt + max_new > ctx` nach `:5079`.
13. `gemma4_main.cpp:340-341` — `seq` (`:340`) und `n_prompt` (`:341`) werden Sitzungs-Eigentum
    (`live` nach `q36_engine.cu:1758`, Fortschreibung nach `:5150`), kein Aufruf-Eigentum.
14. Stop-Flag — neu: Feld nach `q36_engine.cu:4731`, Prüfpunkte nach `:5147` (mitten im Prompt) und
    `:5233` (beim emit), Finish-Grund `cancel` in der DONE-Zeile wie `:5164`.
15. `gemma4_main.cpp:505` — `kv_budget` (`:221-230`, Aufruf `:505`) liefert die Kontextzahl für die
    READY-Zeile (`q36_engine.cu:5284` meldet `E.ctx`); `--max-context` wird bereits eingelesen
    (`:82-85`), `--prefill` ebenfalls (`:86-89`).
16. `gemma4_main.cpp:719-721` — `run` (`:719`) ruft `load_phase1` (`:721`); die Serve-Verzweigung sitzt
    besser in `load_phase1` nach der Platzierung (`:687`), weil dort Geometrie, Pläne und Arena schon
    stehen — genau die Reihenfolge von q36: Load `:5461` → Init `:5522` → Platzierung `:5523` → Reset
    `:5555` → Warmup `:5561` → `if (serve_mode) return serve(E);` `:5562`.

**Abnahme Stufe 1:** ein Prozess, zwei Requests hintereinander; der zweite meldet wiederverwendete
Präfix-Länge (DONE-Feld `reuse` nach `q36_engine.cu:5266`); `STOP` beendet binnen eines Fensters; die
Token-Folge 237323/236881/236888/108/7243 bleibt bitgleich (`welle-5-klapp.md:14`); die Grundzeit pro
Request fällt von ~117 s (`gemma_status.txt:26`) und `ceil(max_tokens/4)` Aufrufen
(`gemma_status.txt:27`) auf einen Load (`welle-5-klapp.md:90`: Kartenlastung 1,23 s).

### 3.2 Stufe 2 — Experten-Bewirtschaftung an der Gemma-Geometrie

Geometrie, auf die die Bewirtschaftung passen muss (gemessen): 128 Experten je Schicht
(`gguf-facts.md:13`), top-8 (`gguf-facts.md:14`), fused gate_up **[2816,1408,128] Q2_K** und down
**[704,2816,128] Q4_0** mit per-Experten `.scale` [128] F32 (`family_layout.hpp:391-393`,
`gguf-facts.md:40`), Blob je Experte `gate_up 1.300.992 B + down 1.115.136 B = 2.416.128 B`
(`welle-4d-tempo.md:124`, Layout `kernel-map.md:117-119`: `gu_row=924`, `d_row=396`,
`up_off=650496`, `down_off=1300992`).

**Schon vorhanden — hier wird nicht nachgebaut:**

- Slot-Tier mit LRU, Nebenstream und per-Experten-Event: `enable_expert_cache`
  (`gemma4_gpu.cu:417-467`: Blob-Berechnung `:425-427`, Kontiguitätswache `:428-431`, Schrumpfen bis es
  passt `:438-442`, `cudaMalloc` `:444`, `cache_k` `:467`), Slot-Wahl und Vertreibung `:589-603`
  (Zeitmarkenzähler `:246`), asynchrone H2D-Kopie des ganzen Blobs auf dem Nebenstream `:605-606`,
  Down-Anteil aus demselben Blob `:624`. Felder: `gemma4_gpu.hpp:105-112`.
- Host-Seite für die Vertriebenen: Arena-Sichten `gemma4_main.cpp:312-322`, CPU-Zugriff über
  `matvec_slice` (`gemma4_fwd.hpp:495`) mit per-Experten-Skalar `:496`.
- Budget-Rechnung: `gemma4_main.cpp:521-534` (Reserve `:521`, Budget `:522-523`, Slotzahl `:526-534`).

**Aus dem Hauptpfad anzupassen:**

- Score-Tabelle je Schicht: Felder `slot_of` / `exp_in_slot` / `score` nach `q36_engine.cu:1796-1803`.
- Speisung aus dem Routing: Gemmas Router endet host-seitig bei `topk_renorm_host`
  (`gemma4_gpu.cu:567`; Scores-D2H `:563`, Softmax `:566`, Kernelseite `:558-559`). Genau dort hängt im
  Vorbild `after_rows` (`q36_engine.cu:1878-1886`) mit `count_rows` (`:1872-1877`).
- Rebalance alle 32 Positionen: `kRebalanceEvery = 32` (`q36_engine.cu:1869`); Tauschlogik `rebalance`
  (`:3445-3496`, Sortierung `:3458`, Opferwahl `:3459-3462`, Blob-Kopie `:3482`); Aufrufe aus
  `after_rows` (`:3715`, `:4017`) und alle 32 Fenster im Batch (`:3813`). Die Logik ist
  blob-weitenneutral und passt unverändert auf 2.416.128 B.
- Slotplan aus dem Budget: `hybrid_fit.hpp:46-64` (`S = slot_bytes / per_slot` `:52-53`,
  `fits = need + headroom <= fr` `:62`) — formneutral; Gemma liefert `per_slot = n_layers × stride`,
  `ne = 128`, `tail = 0` (q36 kennt hier eine MMQ-Schwanzkonstante `kMmqTail = 4096`,
  `q36_engine.cu:1304`, die für Gemma entfällt). Die zwei harten Margen `hybrid_fit.hpp:50-51`
  (256 MiB / 512 MiB) müssen für eine 4-GiB-Karte neu gerechtfertigt werden; q36 hat dieselbe Klasse
  fester Zahlen (`reserve = 768 MiB` `:4264`, `headroom = 96/192 MiB` `:4369`).

**Einfügeorte (`Datei:Zeile`):**

1. `gemma4_main.cpp:536-537` — `if (gpu_forward) slots = 0;` ist die Zeile, die den Hybrid-Tier im
   GPU-Pfad heute abschaltet; sie muss einer Platzierungsentscheidung weichen (Vorbild
   `q36_engine.cu:5523` `place_experts(...)`).
2. `gemma4_main.cpp:676-679` — `if (b) cudaFree(b);` (`:678`) gibt die VRAM-Blobs sofort nach dem
   Platzieren zurück; ein Tier braucht sie im Serve-Zustand (q36 hält sie je Schicht als
   `L.blobs` / `L.stride`, `:3482`).
3. `gemma4_main.cpp:628-633` — `cudaMalloc(&blobs[l], p.slots * p.stride)` (`:628`) bleibt der
   Allokationsort, die Slotzahl kommt statt aus `:531-532` aus `hybrid_fit.hpp:52-53`.
4. `gemma4_main.cpp:521` — `reserve = 768 MiB + dense_total + kv.windowed` ist der Einsatz für
   `HybridIn.budget2` (`hybrid_fit.hpp:22`); `dense_total` kommt aus `:493-498`.
5. `gemma4_gpu.cu:589-603` — die blinde Zeitmarken-Vertreibung (`:591-594`) wird um die
   Score-Opferwahl nach `q36_engine.cu:3459-3462` erweitert; der Zähler `:246` bleibt.
6. `gemma4_gpu.cu:567` — nach `topk_renorm_host` die Scores in die Tabelle schreiben, Muster
   `q36_engine.cu:1878-1886`.
7. `gemma4_gpu.cu:572-575` und `:625` / `:644` — `dn_scale[e]` ist je **Experte** definiert
   (`family_layout.hpp:393`), nicht je Slot: bei einem Slot-Tausch muss der Skalar mit dem Experten
   wandern, sonst rechnet ein Slot mit fremdem Skalar.
8. `gemma4_gpu.cu:425-426` — Blob-Breite bleibt `row_bytes(Q2_K,2816)·1408 + row_bytes(Q4_0,704)·2816`;
   die Typwahl ist zwingend (704 nur als Q4_0, `gemma4_gpu.cu:14`), Wächter
   `native_expert_supported` (`iq_kernels.cu:5806-5811`).
9. `gemma4_gpu.cu:438-442` — die feste Cache-Reserve 384 MiB (`:438`) muss die KV-Reserve aus
   `gemma4_main.cpp:521` übernehmen, sonst überbieten sich Cache und KV gegenseitig (gemessen:
   Reserve 2,08 GiB gegen 1,49 GiB frei, `welle-5-klapp.md:85-89`).

**Abnahme Stufe 2:** die gemessene Trefferquote (49,7 % bei K=16, `welle-4d-tempo.md:153`; Obergrenze
52,0 % ab K ≥ 32, `welle-4d-tempo.md:115-116`) darf durch Rebalance nicht sinken; VRAM-Spitze bleibt
≤ 3190 MiB (`welle-5-klapp.md:14`); die Rebalance-Kosten sind heute ungemessen und werden in dieser
Stufe zum ersten Mal gemessen (kein Messwert in `docs/gemma4`, `q36-engine-map.md:141-156` nennt nur die
Struktur).

### 3.3 Stufe 3 — Fenster-KV für die 25 SWA-Schichten (Fenster 1024)

Ist-Zustand, nachgemessen: **kein** Fenster in der Speicherung. Die Fenstergröße wird nur für die Reserve
gerechnet (`gemma4_main.cpp:226-227`, benutzt in `:521`, Print `:579-581`) und als Lesemaske angewandt
(`gemma4_gpu.cu:528`, `gemma4_fwd.hpp:413`, `gemma4_ref.cpp:402`); allokiert wird je Schicht die volle
Länge: `gemma4_gpu.cu:292` (`NL · 8 · cap · head_dim_full` für K und dasselbe für V), Nullung `:311-312`,
Schichtbasis `:489-490`, Store `:521-522`, Read `:529`. Das sind 0,94 MiB je Position für alle 30
Schichten, obwohl SWA-Schichten nur 8 × 256 und Full-Schichten nur 2 × 512 belegen
(`gemma4_lpar.cu:45`, `:50-53`; `family_layout.hpp:39-40`, `:359`) — Faktor 2,18 Verschwendung.
Zusätzlich blockiert `CAPMAX = 512` (`gemma4_gpu.cu:38`, Prüfung `:276`,
`__shared__ float sm[CAPMAX * 2]` `:116`) das Fenster 1024 von vornherein: `np ≤ cap ≤ 512`.

**Einfügeorte (`Datei:Zeile`):**

1. `gemma4_gpu.cu:38` — `CAPMAX` auf mindestens 1024; das geteilte Feld `:116` wächst auf 8 KB (auf
   sm_86 tragbar), die Prüfung `:276` und die Positions-Grenze `:487` ziehen mit; die
   Einzelfaden-Softmax `:135-140` und die Output-Schleife `:143-147` verdoppeln ihre Schrittanzahl.
2. `gemma4_gpu.cu:292` — Allokation je Schicht auf `n_head_kv(l) · head_dim(l)` umstellen (heute
   `KV_HEADS_MAX · head_dim_full`, `:37` / `:282`), für SWA-Schichten auf
   `min(cap, sliding_window)` (`family_layout.hpp:49`) stellen; Nullung `:311-312` mitziehen.
3. `gemma4_gpu.cu:489-490` — Schichtbasis und Kopfzeiger folgen der neuen Schichtgröße.
4. `gemma4_gpu.cu:521-522` — Store-Offset auf Ring-Index `pos % cap_layer` für die 25 SWA-Schichten,
   Lineal-Index für die 5 Full-Layer (`gemma4_lpar.cu:50-53`). Muster im selben Baum:
   `engine/src/inkling2/cuda/ink_attn.cuh:177` (`p % kv.cap_pos`).
5. `gemma4_gpu.cu:528-529` — Read-Offset: `lo` wird zum Ringanfang, `np = min(pos + 1, window)`;
   `attn_decode_k` (`:113-148`) braucht die Ringkante (`:122` K-Zeiger, `:145` V-Zeiger).
6. `gemma4_main.cpp:244` — `cap = tokens + decode + 16` ersetzt durch `cap_swa = sliding_window` und
   `cap_full = max_context` (`:82-85`); CPU-Pfad `:707` nimmt dieselbe Teilung.
7. `gemma4_fwd.hpp:355-362` — CPU-KV-Zuweisung: `:360` rechnet je Schicht schon `head_dim(l)`, aber mit
   voller Kapazität; auf Fensterlänge stellen, Lesemaske `:413` muss den Ring treffen.
   Referenzpfad analog: `gemma4_ref.cpp:345` (Größe) und `:402` (Maske).
8. `gemma4_main.cpp:221-230` — `kv_budget` bleibt die Zahlquelle, muss aber die Ringgröße je
   Schichttyp zurückgeben (heute nur Bytes für Reserve `:521` und Print `:579-581`).

**Budget — Arithmetik, keine Messung.** Gemessen sind die Reserve 2,08 GiB und die daraus freien
1,49 GiB für den Cache, der bei K = 16 genau 1,08 GiB kostet (`welle-5-klapp.md:85-89`), sowie die
Blob-Weite 2.416.128 B (`welle-4d-tempo.md:124`).

| KV auf der Karte | Bytes je Position | 25 SWA × 1024 + 5 Full × 8192 |
|---|---|---|
| heute: 8 Köpfe × 512, F32, volle Länge, ein `cap` (`gemma4_gpu.cu:292`) | 983.040 | 1007 MB bei cap 1024 (cap ist heute auf 512 gedeckelt: 503 MB) |
| je Schicht richtig (8 × 256 / 2 × 512), F32 | 450.560 | 755 MB |
| je Schicht richtig, F16-Zellen | 225.280 | 377 MB |

Die Reserve (`gemma4_main.cpp:521`) setzt `kv.windowed` an — 377 MB bei fp16 und 8192 Positionen
(`:504`, `:221-230`) — die Karte allokiert aber F32 (`gemma4_gpu.hpp:93`, `gemma4_gpu.cu:292`) in voller
Länge: bei cap 1024 klafft die Rechnung um 630 MB. Das ist der Grund, dass sich Cache und KV auf 4 GiB
gegenseitig wegnehmen, und der Grund, warum Stufe 3 an zwei Stellen zugleich anfassen muss: Geometrie
**und** Zellbreite. Bei 377 MB KV bleibt das gemessene Cache-Budget von 1,08 GiB (K = 16) unangetastet;
bei F32-Zellen wächst die Reserve um 377 MB, die freien 1,49 GiB sinken auf ~1,14 GiB, und K = 17
(1,15 GiB nach Blob-Arithmetik) passt dann nicht mehr. Die Hochrechnung `gguf-facts.md:48` ("~300 MB")
unterschätzt den Full-Anteil: 5 × 2 × 512 × 2 × 2 B × 8192 sind 168 MB, nicht 84 MB.

**Abnahme Stufe 3:** Kontext ≥ 8192 auf klapp bei KV ≤ 400 MiB und erhaltenem Cache K ≥ 16; Token-Folge
bitgleich wie in 3.1; kein Positionsfehler an der Ringkante (Test: Prompt länger als das Fenster,
derselbe Request zweimal, der zweite mit Präfix-Wiederaufnahme).

## Abschnitt 4 — Risikoliste: was nachweislich Neuland ist

**1. Zwei Kopfgeometrien in einem Kernel (256 / 512, head_kv 8 / 2).** head_count 16 in allen Layern
(`gguf-facts.md:17`), `head_count_kv` als 30-Werte-Array (`gguf-facts.md:18`) mit 2 nur in den
Full-Layern 5, 11, 17, 23, 29 (`gemma4_lpar.cu:50-53`), head_dim 256 SWA / 512 Full
(`gguf-facts.md:21-22`, `family_layout.hpp:39-40`). Der Decode-Kernel trägt `hd` als Laufzeitparameter
(`gemma4_gpu.cu:115`, Dot `:126-129`, Output `:145`), puffert aber alles auf 512 (`:282`, `:292`).
q36 kennt die Gabelung nicht: der q36-Loader verwirft per-Layer-`head_count_kv`-Arrays
(`q36-engine-map.md:88`, `:284`). → Neuland, und zwar für die KV-Adressierung ebenso wie für den Kernel.

**2. Zwei RoPE-Sätze (1e6 / 1e4) und die `rope_freqs`-Asymmetrie.** Basen
`gemma4_lpar.cu:46`, `family_layout.hpp:43-44`, `gguf-facts.md:24`; je Schicht neu berechnet
(`gemma4_gpu.cu:482-483`); der `rope_freqs`-Divisor wird nur in Full-Layern gereicht, SWA-Layer
bekommen `nullptr` (`:503`, `:520`), die Tabelle ist halbbreit (`family_layout.hpp:407`,
`gguf-facts.md:43`). Partial-Rotary `0.25` ist eine HF-Konverter-Angabe
(`gemma4-architecture.md:149-151`), kein GGUF-Wert; der GPU-Pfad rotiert den ganzen Kopf
(`n_rot = hd`, `:503`, `:520`). → Neuland; zusätzlich ungeprüft, ob `n_rot` je Schicht
(`family_layout.hpp:61`) je benutzt wird — in `engine/src/gemma4` ist `n_rot(` nirgends ein Aufruf.

**3. QK-Norm und V-Norm ohne Gewichte.** q_norm je Kopf (`gemma4_gpu.cu:502`), k_norm (`:518`), V mit
Gewicht 1 (`:519`, Kernelform `:91`), Gewichte `family_layout.hpp:377-378`, Breiten 256/512
(`gguf-facts.md:37-38`); kein `1/sqrt(head_dim)` (`:126-129`, `family_layout.hpp:372`). q36 hat diese
Kombination nicht. → Neuland, aber bereits GPU-seitig implementiert und gegen die CPU-Referenz
paritätsgprüft (`welle-4b-paritaet.md:9-11`).

**4. Softcap 30 nur am finalen Logit.** Wert `gguf-facts.md:25`, Semantik
`gemma4-architecture.md:166-167`, Entscheidung `PROJECT.md:44`. Implementiert als einziger Aufruf in
`head_logits` (`gemma4_gpu.cu:684`, `:688`); `forward_layer` (`:476-670`) hat keinen. q36 hat
nirgends einen Softcap-Hook (`q36-engine-map.md:218`). → Risiko für den Serve-Loop: sobald Logiten
host-seitig nachbearbeitet werden (Sampling, Penalties), muss der Cap **vor** der Nachbearbeitung
gewirkt haben, sonst sampelt man aus ungebremsten Logiten.

**5. `V = K` in den fünf Full-Layern.** `attn_v` fehlt dort im GGUF (`gguf-facts.md:39`), ist deshalb
optional angelegt (`family_layout.hpp:375`), Kartenpfad: Kopie `gemma4_gpu.cu:512`. Gespeichertes V ist **nicht**
gleich gespeichertem K, weil V normiert (`:519`) und K zusätzlich rotiert wird (`:520`), V aber nicht.
→ Neuland für jede KV-Ring-Implementierung, die K und V aus einer Zelle ableiten will: sie muss zwei
Zellen schreiben, auch wenn eine Projektion teilt.

**6. Geteilte Embeddings (kein `output.weight`).** `gguf-facts.md:43`, `family_layout.hpp:401`; der
Ausgang liest dieselbe Q8_0-Tabelle wie der Eingang (`gemma4_gpu.cu:687`, Feld `gemma4_gpu.hpp:115`),
Eingang `gemma4_gpu.cu:403-405`. Dichte Seite gemessen 0,98 GiB (`welle-5-klapp.md:84`). → Kein
Neuland, aber eine harte Randbedingung an den Serve-Loop: die Tabelle darf nicht je Request neu geladen
werden (Kartenlastung gemessen 1,23 s, `welle-5-klapp.md:90`).

**7. Gemischte Quanttypen auf der dichten Seite.** `attn_q` ist Q6_K auf 14 Layern und Q2_K auf den
übrigen (`gemma4_gpu.hpp:58`, gemessen), SWA-`attn_q` zusätzlich in der Datei gemischt
(`gguf-facts.md:37`); der Typ wandert mit dem Tensor (`gemma4_main.cpp:281`, Upload
`gemma4_gpu.cu:380`). → Kein Neuland im Sinne von unimplementiert, aber jede Umstellung der
dichten Seite (Serve-Loop, Stufe 2/3) muss die Typ-Tabelle je Layer mitnehmen.

**8. Ganzzahltrunkatur `nb = n_in / qk` — nachgemessen anders, als der Auftrag sie nennt.** Der
Ausdruck sitzt auf `iq_kernels.cu:967` (`const int nb = n_in / Fmt<TY>::qk;`) und `:2080`
(`const int nb = n_in / Fmt<TY>::qk, xb = n_in / 32;`); die im Auftrag genannten Zeilen 966 und 2079
sind `const int lane = threadIdx.x;`. `qk` ist keine Laufzeitvariable, sondern je Typ festgelegt
(`:870`, Werte 256 / 128 / 64 / 32 in `:871-939`; Q2_K 256 `:889`, Q4_0 32 `:901`). Die tatsächlich
gewählten Kombinationen teilen genau: 2816 = 11 × 256 und 704 = 22 × 32 (`gemma4_main.cpp:190`,
`gemma4_gpu.cu:14`). Gekürzt wird nur, wenn ein 256er-Format auf eine 704er-Zeile trifft (→ 512) oder
auf eine 1408er-Zeile (→ 1280); dieser Fall ist als synthetischer Q5_K-Test angelegt
(`gemma4_kpar.cu:193`, Aufruf `:210`, Vergleich `:219`). Ein Wächter für die Experten-Lane
**existiert** (`iq_kernels.cu:5806-5811`, `n_embd % qg == 0 && n_ff % qd == 0`), die rohe
`iq_mmvq` (`:5694`) hat keinen. Nicht-256-teilbare Zeilen gibt es bereits außerhalb von Gemma
(Flash-Next FF 640: `prefill_fused_iq_test.cpp:54`, `iq_kernels.cu:931`, `:7946`). → Nachweislich
Neuland ist nicht die Trunkatur selbst, sondern dass Gemma als erstes Modell 704er-Zeilen mit
256er-Formaten kombinieren *könnte*: die Bauwelle muss die Typwahl erzwingen (Wächter benutzen), statt
darauf zu hoffen.

**9. Kein Fenster in der KV-Speicherung — und der Kernel kann es heute nicht.** Für q36 belegt
(`q36-engine-map.md:206`), für Gemma nachgemessen: volle Länge je Schicht (`gemma4_gpu.cu:292`),
Fenster nur als Lesemaske (`:528`), `CAPMAX = 512` (`:38`) sperrt 1024 aus. Ein Ring in der KV existiert
im selben Baum nur in einer anderen Familie (`ink_attn.cuh:177`). → Echtes Neuland für diese Engine und
der einzige Punkt des Plans, der Kernel-Arbeit erzwingt.

**10. Widersprüche in den eigenen Journal-Dateien, die in die Bauwelle hineinreichen.**
17 Slots = "1,62 GiB" (`welle-5-klapp.md:92-94`) gegen die Blob-Arithmetik
17 × 2.416.128 B × 30 = 1,15 GiB; Full-Anteil "≈ 84 MB" (`gguf-facts.md:48`) gegen 168 MB bei
8192 Positionen in F16; `kernel-map.md:117-119` verweist auf `gemma4_main.cpp:151`, die
Slice-Rechnung sitzt heute in `:191-196` und `:479-480`; `bilanz.md:54-55` und `entwurf.md:56`
drehen `attn_v` full/SWA um (widerlegt durch `gguf-facts.md:38-39` und `PROJECT.md:41`); RAM 30 GB
(`welle-5-klapp.md:7`) gegen 31 GB (`gemma_integration_auftrag.md:19`); Expert-Cache "1,28 GB"
(`gemma_integration_auftrag.md:18`) gegen gemessene 1,08 GiB (`welle-5-klapp.md:89`); "15 t/s" auf
klapp ohne Messprotokoll (`uebergabe-gemma.md:17`) gegen gemessene 12,3 t/s (`welle-5-klapp.md:14`).
Die Stelle `welle-5-klapp.md:146-147` beruft sich auf `q36_engine.cu:4571/4587`; in diesem Baum steht
die Headroom-Zeile auf `:4369`.

**11. Ungemessen — muss in den Stufen mitgeliefert werden.** Rebalance-Kosten: kein Messwert in
`docs/gemma4`, `q36-engine-map.md:141-156` beschreibt nur die Struktur. Fenster-KV-Größe: nur
Hochrechnung (`gguf-facts.md:45-48`, `PROJECT.md:22-23`). Trefferquote über 1680 Verwendungen /
806 verschiedene Paare hinaus (`welle-4d-tempo.md:115`). KV mehrerer Sitzungen auf 4 GiB. Prefill-Tempo
des Gemma-Pfads (gemessen ist nur Decode, `welle-5-klapp.md:59-65`).

**12. klapp-Rahmen, der jede Stufe begrenzt.** Kartenluft 184 MiB ohne RustDesk, RustDesk kostet
120 MiB (`welle-5-klapp.md:183`, Beleg `:138-143`); fester Headroom 96 MiB in der Platzierung
(`welle-5-klapp.md:146-147`, Quelle in diesem Baum `q36_engine.cu:4369`); Platte nur 7,9 GiB frei
(`welle-5-klapp.md:32`); K = 16 ist auf dieser Karte das Cache-Maximum (`welle-5-klapp.md:184`);
vor jedem Neustart `nvidia-smi --query-compute-apps` (`welle-5-klapp.md:182-183`).

## Abschnitt 5 — Aufwandschätzung je Stufe

Tage = konzentrierte Entwicklerarbeit im bekannten Baum, inklusive Messlauf auf klapp und inklusive der
Paritätsläufe gegen die CPU-Referenz. Die CUDA-Bauzeit ist mitgerechnet, nicht die Wartezeit auf eine
Karte (`welle-5-klapp.md:132-143`).

| Stufe | Tage | Was die Zeit bindet |
|---|---|---|
| 1 — Serve-Loop | **4–6** | Protokollgerüst übernehmbar (`q36_engine.cu:5281-5329`), aber der Zustand darunter muss erst entstehen: State-Lebensdauer (`gemma4_main.cpp:244`, `:423`), `live` (`:340`), Stop-Flag, EOS = id 1 (`tokenizer-gemma4.md:3`), T/PP/DONE statt Menschenzeile (`:401-405`), CPU-Zweig mitnehmen (`:707-712`) |
| 2 — Experten-Bewirtschaftung | **6–9** | Score-Tabelle und Speisung (`gemma4_gpu.cu:567`), Rebalance auf 2.416.128-B-Blobs (`q36_engine.cu:3445-3496`), Blob-Leben statt sofortigem `cudaFree` (`gemma4_main.cpp:678`), `.scale`-Mitnahme beim Tausch (`gemma4_gpu.cu:625`), `hybrid_fit`-Margen für 4 GiB neu gerechtfertigt (`hybrid_fit.hpp:50-51`), Messlauf Trefferquote und Rebalance-Kosten |
| 3 — Fenster-KV | **8–12** | Kernel-Arbeit: `CAPMAX` und geteiltes Feld (`gemma4_gpu.cu:38`, `:116`), Per-Schicht-Geometrie (`:292`, `:489`), Ring-Index in Store und Read (`:521`, `:529`), CPU-Pfad und Referenzpfad nachziehen (`gemma4_fwd.hpp:355-362`, `gemma4_ref.cpp:345`), Parität gegen die CPU-Referenz, Ringkanten-Test |

**Wenn nur eine machbar ist: Stufe 1.** Der gemessene Flaschenhals ist nicht die Rechengeschwindigkeit,
sondern das Neuladen je Aufruf: ~117 s Grundzeit (`gemma_status.txt:26`), `ceil(max_tokens/4)` Aufrufe
je Request (`gemma_status.txt:27`), `max_tokens=16` → ~470 s (`gemma_status.txt:29`). Stufe 2 und
Stufe 3 ändern an dieser Grundzeit nichts — Stufe 2 verschiebt Experten zwischen Host und Karte
(gemessen 6,2 → 15,1 t/s auf der A4000, `welle-4d-tempo.md:150-153`), Stufe 3 gewinnt
Kontextbreite. Beide setzen einen persistenten Prozess voraus. Ohne Stufe 1 ist der Kontext außerdem
auf `tokens + decode + 16` (`gemma4_main.cpp:244`) mit `decode ≤ 4` (`:145-148`) und `cap ≤ 512`
(`gemma4_gpu.cu:38`) gedeckelt: das Fenster 1024 wäre dann selbst dann unerreicht, wenn Stufe 3 schon
läge.

**Wenn zwei machbar sind: 1 und 3.** Stufe 3 ist die, ohne die die 4-GiB-Karte keinen brauchbaren
Kontext hat (`PROJECT.md:23` "Fenster-KV ist Pflicht"), und sie hängt nicht an der Experten-Frage.
Stufe 2 ist die verzichtbarste: der Slot-Cache mit automatischer Wahl steht schon
(`gemma4_gpu.cu:417-467`) und liefert auf klapp gemessene 12,3 t/s bei K = 16
(`welle-5-klapp.md:14`, `:59`); score-gesteuertes Rebalance verbessert eine Quote, die bei K = 16
bereits 49,7 % erreicht (`welle-4d-tempo.md:153`) und deren gemessene Obergrenze 52,0 % ist
(`welle-4d-tempo.md:115-116`) — der Gewinn ist klein, die Gefahr (Tausch gegen einen teureren Experten,
Kosten ungemessen, Abschnitt 4 Punkt 11) ist es nicht.

## Abschnitt 6 — Entscheidung: welche Stufe zuerst, und was nicht gebaut wird

**Zuerst wird Stufe 1 gebaut.** Drei Gründe, alle belegt:

1. Sie ist der einzige Punkt, der den gemessenen Flaschenhals trifft — Neuladen je Binary-Aufruf
   (`gemma_status.txt:26-30`).
2. Sie ist der einzige Punkt, dessen Material fast zeilengenau übernehmbar ist (Tabelle in 3.1:
   `q36_engine.cu:4725-4741`, `:5281-5335`, `:5286-5299`, `:4604-4616`, `:4744-4757`, `:5405-5411`):
   kein Kernel, keine Geometrie-Änderung, kein neuer Quanttyp.
3. Stufe 2 und Stufe 3 hängen an ihr. Rebalance darf nur zwischen Forward-Läufen laufen
   (`q36_engine.cu:3503`, Aufrufe `:3715`, `:4017`, `:3813`) — ohne Loop gibt es keine Fenster, in
   denen Scores anfallen; und ein KV-Fenster lohnt nur, wenn die KV länger lebt als ein Aufruf
   (`gemma4_main.cpp:423`).

**Ausdrücklich nicht gebaut:**

- **Eine vierte Serve-Schleife.** Es stehen zwei: die des Hauptpfads (`generate.cpp:12314-23982`),
  hardcodiert auf Verifier (`:13238`), PLE-Tabelle (`:13870`) und Konversations-Checkpoints (`:2550`)
  des Hauptpfads, und die von q36 (`q36_engine.cu:5281-5329`). Stufe 1 ist dieselbe q36-Form im
  Gemma-Zweig, keine dritte Protokollsprache; eine vierte Stelle, an der READY/T/PP/DONE definiert wird,
  würde drei Orte erzeugen, an denen das Protokoll auseinanderläuft.
- **Eine Doppel-Engine** (Hauptpfad und Gemma in einem Binary, 148 MB). Die klapp-Übergabe schiebt sie
  ausdrücklich auf später (`gemma_integration_auftrag.md:46-47`), und der Family-Switch verlässt
  `generate.cpp` vor jedem Engine-Zustand (`:3828`) — eine Doppel-Engine müsste genau diesen Switch
  wieder auflösen.
- **Ein Nachbau des LRU-Tiers.** Er steht in beiden Zweigen schon: q36 mit Slot-Tier und Scores
  (`q36_engine.cu:1796-1803`, `:3445-3496`), Gemma mit Blob-Cache, Nebenstream und Vertreibung
  (`gemma4_gpu.cu:417-467`, `:589-603`). Stufe 2 hängt nur die Score-Seite an (`gemma4_gpu.cu:567`);
  ein dritter Cache wäre Doppelarbeit.
- **MTP und spekulative Fenster** (`q36_engine.cu:4764-4897`): `PROJECT.md:23` sagt "kein MTP", und der
  Drafter fehlt im GGUF (`PROJECT.md:48`).
- **Checkpoint-Ring in Stufe 1** (`q36_engine.cu:2296-2316`, `:2329-2354`): er kopiert GDN-Zustand,
  den Gemma nicht hat; Wiederaufnahme läuft über striktes Präfix (`:4979-4980`).
- **Peer-Zweitkarte** (`q36_engine.cu:3506-3560`) und **Bild/Vision** (`:4630-4703`): klapp hat nur die
  A2000 (`welle-5-klapp.md:1`), der Gemma-Pfad hat keine Bilder (`gemma4_main.cpp:69-183` kennt keinen
  Bildschalter).

Die Bauwelle ist damit umrissen: Stufe 1 zuerst, in `gemma4_main.cpp` an den 16 Einfügeorten aus 3.1;
Stufe 3 als zweite, sobald Kontext über 512 Positionen gebraucht wird; Stufe 2 zuletzt — und nur, wenn
ein Messlauf zeigt, dass die Trefferquote unter dem liegt, was der bestehende Cache schon liefert.

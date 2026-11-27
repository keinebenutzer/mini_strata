# Stufe 2 — Sampling in der Serve-Bahn der Gemma-4-Familie

Arbeitsverzeichnis: `/workspace/hermes/gemma-4/sampler_wt` (Zweig `agent/hermes-gemma4-merge-0168`, Stand `8271ee2fb`).
Geschrieben wurde ausschliesslich in `engine/src/gemma4/gemma4_main.cpp`. Kein Build, kein cmake, kein git-schreiben,
kein Serve-Lauf. `git diff --stat`: `engine/src/gemma4/gemma4_main.cpp | 70 ++++---` = **66 insertions(+), 4 deletions(-)**
(1 file changed). Datei jetzt 1251 Zeilen (vorher 1189).

## 1. q36-Vorbild

- `engine/include/strata/qwen35/sampling.hpp:16-22` — das `Sampling`-Struct: `temperature = 0.f` (0 = greedy),
  `top_p = 1.f`, `min_p = 0.f`, `top_k = 20`, `seed = 0`, und `needs_logits()` (temperatur > 0 oder Penalties aktiv)
  entscheidet, ob ueberhaupt gesampelt statt greedy dekodiert wird.
- `engine/src/qwen35/q36_engine.cu:5026` — `Sampling smp;` wird pro Request neu angelegt, also pro Zeile, nicht pro Engine.
- `engine/src/qwen35/q36_engine.cu:5028-5058` — der key=value-Scanner: Token bis Leerzeichen, `=`-Schnitt, dann die
  Zuweisungen; `:5037` temperature (strtof), `:5038` top_p (strtof), `:5039` top_k (atoi), `:5045` seed (strtoull).
  Fremde Keys (`min_p`, `penalty_*`, `img_keys`) haben eigene Zweige; ein Token ohne `=` beendet die Keyschleife und
  uebergibt den Rest an `parse_ids`.
- `engine/src/qwen35/q36_engine.cu:5169` — `std::mt19937_64 rng(smp.seed);` steht NACH dem Prompt-Read und VOR der
  Decode-Schleife: der Zufall wird pro Request neu geimpft, nicht pro Engine und nicht pro Token.
- `engine/src/qwen35/q36_engine.cu:4574-4600` — `sample()`, die Anwendung: erst `apply_penalties`, dann
  `if (s.temperature <= 0.f) return max_element(...)` (argmax, tiefste id bei Gleichstand), dann top_k-Schnitt
  (`kk = top_k > 0 ? top_k : 64`, `:4577`), dann `exp((logit - max) / temperature)` ueber genau diese kk Kandidaten
  (`:4585`), dann in einem Durchgang min_p- und top_p-Schnitt (`:4588-4591`), dann ein
  `uniform_real_distribution<double> u(0.0, tot)`-Zug und die Slice-Suche (`:4596-4600`).
- `engine/src/qwen35/q36_engine.cu:4824` und `:4931` — die Aufrufstellen: `y0 = sample(lg, sl.smp, sl.hist, sl.rng);`
  in den Decode-Fenstern, jeweils nur wenn `sl.smp.needs_logits()`.
- `engine/src/qwen35/q36_engine.cu:5184` und `:5262` — die greedy Seite derselben Entscheidung:
  `int nx = smp.needs_logits() ? -1 : E.greedy();` — ohne Sampler-Werte wird die argmax-Engine benutzt, nie der rng.
- Softcap in q36: kein Treffer (`grep softcap engine/src/qwen35/q36_engine.cu` = leer) — q36-Logits sind ungesperrt.
  Der Gemma-Softcap sitzt vorgelagert im Forward: `engine/src/gemma4/kernels/gemma4_gpu.cu:179-181`
  (`softcap_k`: `y[i] = cap * tanhf(x[i] * inv_cap)`) und `:692-696` (`head_logits` ruft ihn mit `g.softcap` auf,
  BEVOR die Zeile nach `logits_host` kopiert wird); Referenzseite `engine/src/gemma4/gemma4_ref.cpp:354`
  ("logits [n_vocab], softcapped"). Die Serve-Bahn sieht also bereits soft capped e Logits.

## 2. Neue Zeilen in gemma4_main.cpp

1. **Zeile 47** (im CUDA-Include-Block, damit der Nicht-CUDA-Übersetzungssatz unveraendert bleibt):
   `#include <random>   // Stufe 2: std::mt19937_64 + uniform_real_distribution for the serve sampler`
2. **Zeilen 561-572** — der Request-Setting-Koerper, direkt nach `parse_ids`:
   `struct GemmaSampling { float temperature = 0.f; float top_p = 1.f; int top_k = 0; unsigned long long seed = 0;`
   `bool active() const { return temperature > 0.f; }   // absent or 0: the argmax path, untouched`
   Defaults sind die q36-Defaults; `top_k = 0` heisst "kein Schnitt" und wird in `sample_row` auf q36's 64 gehoben.
3. **Zeilen 574-607** — der Sammler, Spiegelfunktion von q36 `sample()` ohne Penalties und ohne min_p:
   `int sample_row(const std::vector<float>& lg, const GemmaSampling& s, std::mt19937_64& rng) {`
   `const int kk = std::max(1, std::min(s.top_k > 0 ? s.top_k : 64, (int) lg.size()));   // :4577`
   `std::partial_sort(idx.begin(), idx.begin() + kk, idx.end(), [&](int a, int b) { return lg[a] > lg[b]; });`
   `for (size_t i = 0; i < idx.size(); ++i) sum += (p[i] = std::exp((lg[(size_t) idx[i]] - mx) / s.temperature));`
   `if (cum >= s.top_p) { keep = i + 1; break; }`
   `std::uniform_real_distribution<double> u(0.0, tot); double r = u(rng);`
   `if ((r -= p[i]) <= 0) return idx[i];`
   Die Zeile ist der Host-Vektor `R.logits`, den `gpu::head_logits` schon schreibt — keine neue GPU-Allokation,
   kein Kernel angefasst, `struct Runtime` und seine `logits`/`row`/`top_ids`/`top_wts` bleiben, wie sie sind.
4. **Zeilen 729-752** — der key=value-Block in `Serve::request()` (vorher: alle Keys verworfen):
   `GemmaSampling smp;` (732)
   `if (key == "temperature") smp.temperature = std::strtof(v, nullptr);          // q36 :5037` (743)
   `else if (key == "top_p") smp.top_p = std::strtof(v, nullptr);                // q36 :5038` (744)
   `else if (key == "top_k") smp.top_k = std::atoi(v);                            // q36 :5039` (745)
   `else if (key == "seed") smp.seed = std::strtoull(v, nullptr, 10);            // q36 :5045` (746)
   `else if (std::find(told.begin(), told.end(), key) == told.end()) {` (747) — fremde Keys bleiben ein einziger
   stderr-Vermerk pro Request und Schluessel; die Textbaustein-Änderung in Zeile 751:
   `: "no such key for this engine");` (vorher: `"this engine decodes greedily, it has no sampler"`).
5. **Zeilen 808-812** — rng pro Request, nach dem Prompt-Read (q36 `:5169` entsprechend), plus der erste Kandidat:
   `std::mt19937_64 rng(smp.seed);` (811)
   `if (smp.active()) nx = sample_row(R.logits, smp, rng);   // the first candidate: the last prompt row` (812)
   Noetig, weil `nx` aus dem letzten Prompt-Step der argmax ist; bei aktivem Sampler muss auch der ANTWORT-Erste
   gezogen werden. `R.logits` haelt genau die Zeile dieses letzten Prompt-Positions (step() laesst sie stehen).
6. **Zeile 830** — die eigentliche Decode-Stelle, nach jedem `R.step`:
   `if (smp.active()) nx = sample_row(R.logits, smp, rng);   // Stufe 2: the row step() just wrote`
   `R.step(...)` bleibt unveraendert aufgerufen (schreibt weiterhin `max_id` in `nx`), die Ueberschreibung passiert
   erst danach und nur bei aktivem Sampler.

Geloescht wurden genau 4 Zeilen: zwei Kommentarzeilen des alten key-blocks, die alte `if (std::find(...))`-Zeile
( sie lebt als `else if` in 747 weiter) und die alte "decodes greedily"-Meldung. `Runtime::step()`,
`run_gpu_forward`, `window_plain`, `emit`, `say_token`/`say_pp`/`say_done` und samtliche Kernel sind unveraendert.

## 3. Greedy-Schutz

- Einziger Schaltwert ist `GemmaSampling::active()`, definiert als `temperature > 0.f` (Zeile 571). Fehlt der Schluessel,
  bleibt `temperature` beim Default `0.f`; steht `temperature=0` oder ein negativer Wert, ist `active()` ebenfalls
  false — dasselbe Urteil wie q36 (`if (s.temperature <= 0.f) return max_element(...)`, `q36_engine.cu:4576`).
- Beide `sample_row`-Aufrufe (812, 830) haengen an `if (smp.active())`. Ohne Sampler wird `nx` also ausschliesslich
  von `R.step()` gesetzt — und `step()` wurde in dieser Stufe gar nicht angefasst: sein argmax ist
  `if (v > max_logit) { max_logit = v; max_id = i; }` (Zeile 469), also der erste Maximalwert = tiefste id bei
  Gleichstand, exakt die q36-`max_element`-Regel.
- `top_p`, `top_k` und `seed` sind bei greedy wirkungslos, weil `sample_row` nie aufgerufen wird; der rng (811) wird
  zwar konstruiert, aber nie gezeichnet, und eine unbenutzte mt19937-Instanz veraendert keine Ausgabe.
- Damit bleibt der Referenzpfad bitgleich: `237323,236881,236888` ohne `temperature` (oder mit `temperature=0`)
  liefert weiterhin erst `108`, dann `7243`.

## 4. Wirkende Schluessel

Reihenfolge, uebernommen aus q36 `sample()` (`q36_engine.cu:4574-4600`): **Softcap -> top_k -> temperature -> top_p ->
Ziehen.** Der Softcap (30 * tanh(x/30)) steht vorgelagert im Forward (`gemma4_gpu.cu:696` vor dem Host-Kopieren),
die Sampler-Stufen danach in genau der q36-Reihenfolge; q36s Penalties und min_p liegen vor dem top_k bzw. im
top_p-Durchgang und haben in dieser Bahn keine Schluessel (siehe offene Punkte).

| Schluessel | angewandt? | wie | Verhalten bei fehlendem Wert |
|---|---|---|---|
| `temperature` | ja | `active()`-Schalter (571) und Exponent `exp((logit - max) / temperature)` ueber den top-k-Kandidaten (591) | Default `0.f` -> greedy/argmax, bitgleich zu Welle 1b |
| `top_p` | ja | kumulierter Schnitt ueber die normalisierte Temperatur-Verteilung, `keep = i + 1` (594-596) | Default `1.f` -> kein Schnitt (keep bleibt die volle top_k-Menge) |
| `top_k` | ja | `partial_sort` ueber die 262144 Logits, `kk = top_k > 0 ? top_k : 64`, in [1, n_vocab] geklemmt (583-586) | Default `0` -> 64 Kandidaten, die q36-Regel `:4577` |
| `seed` | ja | `std::mt19937_64 rng(smp.seed)` pro Request (811); gleicher Seed + gleicher Prompt + gleiche Engine -> gleiche Tokenfolge | Default `0` — dokumentierter stabiler Standardwert, q36s eigener Default (`sampling.hpp:20`) |
| `img_keys` und alle anderen | nein | ein `strata-gemma4: ignoring <key>=<wert> (...)` auf stderr, pro Request und Schluessel genau einmal (`told`-Vektor, 747-752) | — |

Wertprüfung: bewusst keine (q36 prueft im Request-Parsing ebenfalls nicht, `check_sampling` gehoert zum
fnx-Sitzungspfad `engine/src/split/src/session.hpp:35`). Ein unlesbarer Wert ergibt `strtof`/`atoi` = 0, also
`temperature=0` -> greedy; ein `top_k=0` -> 64; ein `top_p=0` -> keep wird auf 1 geklemmt (`keep = std::max<size_t>(1, keep)`,
Zeile 598), es wird also immer mindestens der beste Kandidat gezogen, nie keiner.

## 5. Offene Punkte

1. **Penalties und min_p fehlen der Gemma-Bahn.** q36 kennt `min_p`, `penalty_last_n`, `penalty_repeat`,
   `penalty_freq`, `penalty_present` (`q36_engine.cu:5040-5043`, `apply_penalties` in
   `engine/include/strata/qwen35/sampling.hpp:26-40`). Diese Datei hat dafuer keine Schluessel; sie landen jetzt als
   `ignoring`-Vermerk. Eine echte Unterstuetzung heisst: entweder den q35-Header mitbenutzen (fremde Datei,
   `engine/src/qwen35/` ist tabu) oder die Penalties hier duplizieren — Entscheidung beim Vater.
2. **Frontend-Durchreichung muss der Vater im Serve-Test sehen.** `terminal/serve/server.py` ist tabu und wurde nicht
   gelesen/geaendert; ob es die vier Schluessel tatsaechlich in die GEN-Zeile schreibt (und DONE-Feld 8 als reused
   liest), ist nur ueber den Testlauf nachweisbar.
3. **Der Batch-Hook `window_plain()` (Zeilen 650-681) bleibt greedy.** In dieser Welle ist er wirkungslos —
   `request()` dekodiert inline und registriert nie einen Slot, `n_active` bleibt 0. Sobald eine spaetere Welle
   mehrere Sitzungen/Slots benutzt, muesste `Slot` ein eigenes `GemmaSampling` plus rng bekommen und `window_plain`
   dieselbe `if (active())`-Ueberschreibung erhalten. In dieser Datei machbar, aber ohne Batch-Slots ohne Nutzen —
   bewusst nicht getan.

Zusaetzliche Deklarationen in `engine/src/gemma4/gemma4_fwd.hpp` waren nicht noetig; die Datei bleibt unberuehrt.

Zur Absicherung (kein Engine-Bau, kein Serve-Lauf): der herausgeloeste Sammler-Block (Zeilen 566-607) wurde in
`~/.hermes/cache/scratch` isoliert mit `g++ -std=c++20 -Wall -Wextra` kompiliert (warnungsfrei) und mit einer
Kunst-Logitzeile gefahren — `seed=7` zweimal ergab dasselbe Token, Defaults meldeten `temperature=0 top_p=1 top_k=0
seed=0 active=0`.

STUFE 2 FERTIG 6 Aenderungen, 3 offene Punkte

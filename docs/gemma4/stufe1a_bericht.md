# Stufe 1a — Bericht

Alle Änderungen in `repo/engine/src/gemma4/gemma4_main.cpp`. Kein git, kein Build, keine Engine
gestartet; `gemma4_ref.cpp`, `kernels/`, `gemma4_fwd.hpp` unangetastet (die fwd.hpp wurde nicht
gebraucht). Zeilenzahlen sind der Stand nach allen Änderungen.

## GEAENDERT

1. **`kUsage` :49-50** — Cap-Zeile jetzt `--decode N   (N <= 4, outside --serve)`; neue Zeile
   `[--serve] [--max-new N]   (serve: requests on stdin, answers with the q36 protocol lines)`.
   Punkt 1; das `--serve`-Glied steht damit ohne das 4er-Cap da.
2. **`struct Options` :68-70** — neue Felder `bool serve = false`, `int64_t max_new = 0`,
   `int batch = 1` (batch = PP-Fenster, von 1b benutzt). Punkt 1.
3. **`parse_args` :149** — `--decode`-Cap jetzt mit `!o.serve`-Guard: `if (!o.serve && (o.decode < 0
   || o.decode > 4))`. Fehlerwortlaut und Ort im Pfad ohne `--serve` unverändert. Punkt 3; im
   Serve-Modus kommt die Schrittzahl pro Request (Vorbild `q36_engine.cu:5025`).
4. **`parse_args` :165-170** — neuer `else if`-Zweig `--serve` / `--max-new` zwischen
   `--list-tensors` (:163-164) und `--help` (:171), wie im Plan vorgegeben. Punkt 2.
5. **`parse_args` :174-180** — Serve-Toleranz direkt vor dem `unknown argument`-Zweig (:181-184):
   unbekannte `--`-Schalter werden im Serve-Modus mit Wert (wenn keiner mit `--` beginnt) übersprungen
   und auf stderr angesagt. Vorbild `q36_engine.cu:5405-5411`, Form eins zu eins übernommen
   (`ignoring %s%s%s (not an option of this engine)`), nur `rfind("--",0)` durch `strncmp(a,"--",2)`
   im Stil dieser Datei ersetzt. Punkt 5.
6. **`parse_args` :196** — `--decode needs --tokens` jetzt `if (!o.serve && ...)`: Requests bringen
   ihre Tokens selbst (Hauptpfad-Vorbild `generate.cpp:5008`). Punkt 4.
7. **Ausgabehilfen :249-271** (nach `kv_budget`, vor `} // namespace`) — `say_ready`
   (`READY %lld stop`, `q36_engine.cu:5284`), `say_token` (`T %lld`, `:5227`), `say_pp`
   (`PP %lld %lld %.0f %.1f`, `:5137-5138`), `say_done` (`DONE ...`, `:5266-5267`; die
   accepted/offered-Felder als festes `0 0`, da Gemma kein MTP hat — Formatstelle sonst unverändert,
   reuse-Feld an q36-Position 8). Punkt 10, wie im Auftrag auf die Helpers beschränkt.
8. **`load_phase1` :722-726** — `if (o.serve) say_ready(o.max_context);` nach Abschluss von Load,
   Checks und Platzierung, direkt vor der Phase-2-Verzweigung (:728 ff.). Die gemeldete Zahl ist der
   Kontext, mit dem `kv_budget` aufgerufen wurde (`:546`, Punkt 15; `--max-context` wird seit :82-85
   eingelesen). READY liegt damit vor der ersten gelesenen Zeile und genau an der Stelle, wo 1b den
   Loop abzweigt (Plan-Punkt 16: Load → … → `if (serve_mode) return serve(E)`, `q36_engine.cu:5562`).

**Nicht-Anserve-Pfad:** ohne `--serve` ist `o.serve` durchgehend false; alle Guards fallen auf den
alten Ausdruck zurück, die Helpers werden nie gerufen, READY wird nie gedruckt. Ausgangsverhalten
bitgleich (Abnahmebedingung).

## NICHT GEMACHT

- Der Loop selbst (Punkte 6-9, 11-14) ist bewusst nicht Teil von 1a — Auftrag: nur Argument- und
  Protokollseite. `say_token`/`say_pp`/`say_done` sind deshalb noch unbenutzt und mit
  `[[maybe_unused]]` markiert; 1b verdrahtet sie am Menschenzeilen-Ort (heute :448-452 in
  `run_gpu_forward`, vorher :401-405) und am Request-Ende.
- Kein `--batch`-Schalter geparst (Plan-Punkt 1 verlangt nur das Feld; Punkt 2 nennt nur
  `--serve`/`--max-new`).
- `--max-new` wird unvalidiert übernommen (negativ = 0-Bedeutung klärt 1b mit der Request-Seite).

## BAUBARKEIT

- Klammern- und Präprozessorbalance maschinell geprüft: 113/113 `{}`, 710/710 `()`,
  8/8 `#if/#endif`. Kein Build gefahren (Auftrag).
- `say_done`-Formatstring: 7 Konvertierungen, 7 Argumente, Feldpositionen mit q36 verglichen;
  `%zu` für `size_t` und `%lld` für `(long long)` sind auf LP64/LLP64 korrekt.
- `[[maybe_unused]]` an Funktionen braucht C++17 — Engine fährt C++20
  (`engine/CMakeLists.txt:84`), der Codebase-Stil kennt das Attribut schon (`generate.cpp:309`).
- **Ordnungsabhängigkeit (riskantester Punkt):** Cap-Guard und Toleranzzweig lesen `o.serve`
  loop-tragend — unbekannte Schalter und ein über-Cap-`--decode` werden nur toleriert, wenn
  `--serve` **vor** ihnen in der argv steht. q36 hat dieselbe Abhängigkeit (`:5361` vor `:5405`),
  und `terminal/serve/server.py:833` setzt `--serve` an erste Stelle — Frontend-Pfad sicher, ein
  manuelles `--decode 100 --serve` träfe weiter das Cap. Bewusst nicht vorgelesen, um q36-Form zu
  halten.
- READY in 1a: im Serve-Einmalpfad (ohne Loop) erscheint READY nach der Platzierung im Gemisch der
  Phase-1-Zusammenfassungen und endet der Prozess mit 0. Wenn 1b den Loop anzapft, muss genau dieser
  eine `say_ready`-Aufruf zum Loop-Einstieg werden — ein zweiter wäre ein doppeltes READY.

STUFE 1A FERTIG 8 Änderungen, 0 offene Punkte

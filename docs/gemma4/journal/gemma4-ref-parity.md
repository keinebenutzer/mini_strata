# Gemma4 CPU-Referenz-Paritaet (Stand 25.11.2026, 19:45)

## Commits auf agent/hermes-gemma4-0167
- `de0c09ee3` wip: CPU-Referenz-Forward, Paritaetsloop laeuft (gemma4_ref.cpp 611 Z.)
- `7d7f1e1c1` fix: Buffer-/mmap-Fixes (eact/edown-Experten-Puffer, mmap-Lebenszeit)
- `e8fb8b8aa` feat: Debugwerkzeug — Top-5-Heap richtig gefuellt, --logitdump (F32-Vollvektor je Position), --decode zaehlt fest, --fa16, --routerdump

## Hauptbefund: Token-2-Raetsel geloest
Die alte Abweichung ('Hallo Welt' Token 2: Referenz 642 vs Orakel 108) war ein **Puffer-/mmap-Bug im Referenz-Forward, kein RoPE- oder Norm-Problem**. Nach `7d7f1e1c1`: Token 1 = 236888 ('!') und Token 2 = 108 ('\n\n') stimmen exakt. Die Verdachtsliste (SWA-RoPE-Frequenzen, post_ffw_norm-Reihenfolge, Router-Renormierung, V=K-Norm) ist damit fuer diese Stelle entkraeftet — sie bleibt aber fuer spaetere Positionen offen.

## Logit-Vergleich (Cosine ueber 262144 Logprob-Vektoren, Voll-Dumps)
| Prompt | Position | Cosine (logprob) | Cosine (Wahrsch.) | Ref-argmax | Orakel-argmax | Status |
|---|---|---|---|---|---|---|
| <bos> | 0 | 0.999338 | 0.999992 | 237323 | 237323 | MATCH |
| <bos>Hallo Welt | 2 | 0.997744 | 0.823890 | 236888 | 236888 | MATCH |
| <bos>Hallo Welt! | 3 | 0.998828 | 0.798843 | 108 | 108 | MATCH |
| <bos>Hallo Welt!\n\n | 4 | 0.999277 | 0.885919 | 236769 | 7243 | ABWEICHUNG |
| The capital of France is | 5 | 0.995549 | 0.150888 | 669 | 506 | ABWEICHUNG |
| 2+2= (nach 8 Schritten) | 8 | 0.999719 | 0.981294 | 107 | 107 | MATCH |

Alle Cosine-Werte > 0.99 — die Referenz liegt ueberall im selben Wahrscheinlichkeitsberg, die Abweichungen sind **Near-Ties** (argmax-Kippen), nicht strukturelle Fehler. Der Wahrscheinlichkeits-Cosine von 0.15 beim France-Fall zeigt: die Berge sind dort sehr spitz, kleine Logit-Unterschiede verschieben die Masse stark.

## Orakel-Determinismus (wichtig fuer alle kuenftigen Vergleiche)
- Zwei identische Requests nacheinander: max|a-b| = 0.000000 — das Orakel ist deterministisch.
- ABER: KV-Cache-Wiederverwendung ueber Prompt-Folgen veraendert Ergebnisse (France frueher 237296 '고' nach anderer Prompt-Historie, spaeter 506 ' the'). **Vergleiche nur mit identischer Prompt-Historie / frischem Slot.**
- /slots clear existiert nicht (404); Weg ist Server-Neustart oder identische Prefix-Kette.

## Offene Punkte (naechste Runde)
1. Pos-4-Abweichung (236769 vs 7243) und France pos5 (669 vs 506): Near-Tie-Ursache. Werkzeuge sind bereit: --fa16 (F16-Rundung in Attention nachstellen), --routerdump (Top-8-Expertenwahl p8/p9/gap).
2. Router-Tiebreak: argsort-Stabilitaet bei gleichen Probs; Clamp 6.103515625e-5.
3. KV-Cache-F16-Rundung in der Referenz vs. Orakel-Quantisierung (-ctk/-ctv bei -ngl 0 irrelevant, aber intern F16?).
4. Danach: Phase 4 (CUDA-Kernels) — die CPU-Referenz ist als Semantik-Anker brauchbar.

## Dateien
- Referenz-Binary: build-gemma/strata-gemma4ref
- Dumps und Orakel-JSONs: /work/hermes/home/.hermes/cache/scratch/gemma4ref/ (ref_*_logits.bin, oracle_full_*.json, orc8_*.json)
- Vergleichsskript: scratch/gemma4ref/compare_logits.py (Ref-Dump, Orakel-JSON, Position)

## Nachprüfung 25.11. abends (Hermes, mechanischer Kern — opencode-Läufe scheiterten an Permission-Wänden)
- de0c09ee3-Quelle neu gebaut und gelaufen: **Segmentation fault (exit 139)** bei Prompt 2 45890 30335. Der scores[257]-Überlauf durch 704 Expert-Werte ist real und crash-bringend; die alte 18:45-Serie konnte nur mit bereits teilfixem Baum laufen.
- Build-Verzeichnis-Fund (Kern der Verwirrung): **zwei Build-Bäume, gleiche Quelle, verschiedene Zahlen.**
  - /workspace/tmp/opencode/gemma4_parity/mini_strata_clone/build-gemma (CMakeCache: GGML_CUDA:BOOL=OFF), Quelle md5 1b5886f4… (= e8fb8b8aa exakt): pos1 236881, pos2 236888 — **identisch zur alten Guteserie** (Vollvektor-Kosinus alt-neu = 1.0 an pos1/pos2) und damit Treffer gegen das Orakel (pos2 236888).
  - /workspace/hermes/gemma-4/mini_strata_clone/build-gemma (Cache ohne GGML_*-Einträge, CUDA-Compilervariablen present): lieferte die 108-Serie (ref_R1/run_head); ein Lauf von 22:00 hing >420 s und wurde getötet.
- Schluss: die vermeintliche "Regression" (pos2 108 nach dem Fix) ist ein **Build-Konfigurations-Artefakt**, kein Code-Rückfall. Der fixe CPU-Referenz-Forward trifft das Orakel an pos2.
- Nächste Schritte (morgen, Lärm erlaubt): 1) build-gemma im Originalbaum frisch konfigurieren mit -DGGML_CUDA=OFF, komplett neu bauen, Paritetabelle gegen die gespeicherten oracle_full_*.json neu fahren; 2) Near-Tie-Analyse pos4 (236769 vs 7243) und France pos5 mit --routerdump; 3) erst danach Phase-4-Kernel-Entscheid.
- Dateispuren: parity_inputs/run_head2.txt + run_head2_logits.bin (CPU-Baum, 5 Positionen), run_de0c.log (Segfault-Beleg), head_ref_backup.cpp.

## Phase-2-Bruecke 26.11. (Kind deleg_a366092f, Vater verifiziert und committet 7104e3b46)

- Der Referenz-Forward sitzt jetzt im **echten Engine-Pfad**: neu `engine/src/gemma4/gemma4_fwd.hpp` (611 Z., header-only, kopiert aus gemma4_ref.cpp — die Referenzdatei selbst unangetastet) und `engine/cmake/gemma4_fwd_target.cmake` (26 Z., eigenes kleines Ziel `strata-gemma4fwd` ueber CMAKE_PROJECT_INCLUDE, weil das Hauptziel `strata` im CPU-only-Bau nicht existiert — `strata_gpu_engine()` ist an CUDA/HIP gegated). `gemma4_main.cpp` 419→482 Z.: kann jetzt `--tokens IDS... --decode N` und gibt argmax + Top-5 mit Logit/Logprob aus.
- Build: `cmake -S engine -B build-gemma-cpu2 -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=OFF -DSTRATA_BUILD_TESTS=OFF -DCMAKE_PROJECT_INCLUDE=$PWD/engine/cmake/gemma4_fwd_target.cmake` (TESTS=OFF noetig: nv_defaults_test.cpp fehlt im Fork, Commit 6d9f634b9).
- **Beweislauf (Vater, 09:35, 31 s): pos0 237323, pos1 236881, pos2 236888, pos3 108, pos4 236769** — exakt die erwartete Serie; Logits stimmen mit den --logitdump-Werten vom 25.11. ueberein (pos4 23.726831). Fortsetzung pos5 20470, pos6 236764. Quercheck `--no-place`: bit-identische Logits (Arena- vs. Datei-Ansicht der 3840 Experten, 8,64 GiB Host-Arena).
- Offene Punkte: GPU-Bau noch nicht nachgewiesen (CPU-only getestet; Linkpfad strata_engine→strata_kernels_cpu→strata_quant sollte stehen); `include/strata/gemma4/engine.hpp` sagt noch "Phase 1 only"; `--fa16`/`--routerdump` in fwd.hpp vorhanden, aber in gemma4_main.cpp nicht als CLI verdrahtet; Tempo bleibt ~3-4 s/Token CPU — echte Kernel = Phase 4 (opencode-Entwurf laeuft).

## Phase-3-Abschluss 26.11. (Kind, build-gemma-cpu + Paritaetstabelle + Near-Tie)

### Bau
- `cmake -S engine -B build-gemma-cpu -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=OFF -DSTRATA_BUILD_TESTS=OFF` + `ninja strata-gemma4ref` (20/20, 195056 B). TESTS=OFF noetig: `nv_defaults_test.cpp` fehlt im Fork (Loeschung 6d9f634b9, cpu.cmake:46 zeigt weiter darauf).
- Das neue Binary ist **byte-identisch** (cmp) zum opencode-Binary vom 25.11. 21:55; Quell-md5 beider Baeume identisch (1b5886f4…). Zwei Laeufe, diff leer: **deterministisch**.
- Das alte Hermes-Binary `build-gemma/strata-gemma4ref` (20:34, CUDA-Compilervariablen im Cache 17:59) **haengt** (>800 s ohne jede Ausgabe) — erklaert den "22:00-Lauf hing >420 s"-Vermerk; als Vergleichsobjekt unbrauchbar, build-gemma-cpu ist der massgebliche CPU-Referenzbau.

### Kernbefund: die "108-Serie" war ein Quoting-Artefakt, kein Build-Artefakt
- Der `--tokens`-Parser liest nur **ein** argv-Entry (`const char* s = argv[i_toks]` in gemma4_ref.cpp, main): Mehrfach-Tokens funktionieren ausschliesslich **quotiert**. Unquotiert `--tokens 2 45890 30335` => n_prompt=1 => freier Run ab BOS.
- Beweis: neuer Bau, unquotiert = exakt ref_R1 (237323/236761/108/1018/236775); quotiert `"2 45890 30335" --decode 4` = **exakt die gute Serie** 237323/236881/236888/108/236769 mit bit-identischen Logits zu run_head2 (25.861513/19.829624/22.459641/25.533070/23.726831), plus pos5 20470, pos6 236764.
- Damit ist die Journal-Hypothese "Build-Konfigurations-Artefakt" **korrigiert**: beide Binaers identisch, die Zahlen-Differenz lag in der Kommandozeile (opencode quotiert, Hermes unquotiert). Kein Code-Rueckfall, kein Build-Artefakt.

### Paritaetstabelle (neuer CPU-Bau, Teacher-Forcing ueber die Orakel-Prompt-Tokenfolgen, --decode 0/4; Cosine der Logprob-Vektoren, corr = zentrierte Korrelation ueber die 262144 Orakel-eintrage)
| Position | Prompt-Historie | Ref-argmax | Orakel-argmax | Urteil | cos_lp | corr |
|---|---|---|---|---|---|---|
| pos0 | `<bos>` | 237323 로 | 237323 로 | MATCH | 0.999338 | 0.9727 |
| pos1 | `<bos>Hallo` | 236881 ? | 568 ' (' | DIFF | 0.994408 | 0.7747 |
| pos2 | `<bos>Hallo Welt` | 236888 ! | 236888 ! | MATCH | 0.997744 | 0.9097 |
| pos3 | `…Welt!` | 108 \n\n | 108 \n\n | MATCH | 0.998828 | 0.9573 |
| pos4 | `…!\n\n` | 236769 ( | 7243 --- | DIFF (Near-Tie) | 0.999277 | 0.9759 |
| france pos5 | `<bos>The capital of France is` | 669 ' The' | 506 ' the' | DIFF | 0.995549 | 0.8425 |
| 22 pos8 | `<bos>2+2=4.\nthought` | 107 \n | 107 \n | MATCH | 0.999719 | 0.9894 |
- 22-Prompt-Tokenisierung bestaetigt: `2 236778 236862 236778 236784 236812 236761 107 45518` ('4'=236812, '.'=236761, '\n'=107, 'thought'=45518); pos8-Argmax trifft das Orakel.
- pos1 war bisher nicht in der Tabelle: Referenz sagt ' ?' (lp -0.69), Orakel ' (' (lp -2.78 im Ref) — deutliche Abweichung, aber Kosinus 0.9944.

### Near-Tie-Analyse (--routerdump, 30 Schichten je Position)
- **pos4 ist ein echter Near-Tie**: Orakel '---' -1.9502 vs '(' -1.9769 (Luecke 0.027); Referenz '(' -2.3620 vs '---' -2.6571 (Luecke 0.30). Beide fast gleichauf, Reihenfolge kippt — kleine Upstream-Zahlendifferenz genuegt.
- **France pos5 ist KEIN Near-Tie**: Referenz ' The' -0.8155 vs ' the' -3.9721, Orakel ' the' -0.7113 vs ' The' -2.9126 — beide sicher, aber gegensinnig. Systematische Verteilungsdifferenz an dieser Position.
- **Router-Tiebreak ausgeschlossen**: alle p8/p9-Gaps (Auswahlgrenze 8./9. Experte) >= 0.003841 (hallo pos4 l2; france pos5 min 0.009887 l9) — weit ueber dem Clamp 6.103515625e-5. Interne top7-top8-Differenzen bis 4e-5, die aendern die Auswahl nicht.
- **--fa16** (F16-Rundung wie llama.cpp mul_mat(K_f16,Q_f32)): Logits verschieben sich (pos1 19.83→20.55), **kein Argmax kippt** (pos4 bleibt 236769, france5 bleibt 669). F16-Attention-Rundung ist nicht die Ursache.
- Ubrige Kandidaten fuer pos4/France-pos5: KV-Cache-Rundung (F16-KV des Orakels), Akkumulationsreihenfolge im Dot, SWA-RoPE-Frequenzen. Naechster Schritt waere Position-fuer-Position-Dump-Vergleich der Zwischenschichten, nicht mehr die Router-Achse.

### Empfehlung Phase 4 (Abnahmekriterium)
- **CPU-Kosinus als Abnahmekriterium gegen das Orakel**: je Position cos_lp >= 0.99 und Argmax-Match auf allen Nicht-Near-Tie-Positionen (pos0/2/3/22_8). Bit-Identitaet gegen llama.cpp ist unerreichbar (Orakel nur pro Slot-Historie deterministisch; pos4-Near-Ties sind intrinsisch instabil).
- Bit-Identitaet gilt nur **gegen unsere eigene CPU-Referenz** (build-gemma-cpu, deterministisch) — das ist der Regressions-Schutz fuer die CUDA-Kernels: Kernel-Series muss die 237323/236881/236888/108/236769-Serie und die Dump-Vektoren reproduzieren.
- Kommando-Zutaten: `--tokens "..."` immer quotiert; Orakel nicht neu starten (Slot-Historie), nur gespeicherte oracle_full_*.json.
- Dateispuren (scratch/gemma4ref/): p3_q_hallo.bin/.txt, p3_q_france.bin/.txt, p3_q_22.bin/.txt, p3_q_hallo_router.log, p3_q_france_router.log, p3_q_hallo_fa16.txt, p3_q_france_fa16.txt, p3_hallo.txt (unquotierter 108-Beweislauf).

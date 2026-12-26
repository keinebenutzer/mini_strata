# LoRA in mini_strata (qwen36, opt-in)

Zwei Türen, ein Faltkern (`engine/include/strata/artifact/lora_fold.hpp`):

1. **Offline-Tür** — `lora_gguf_patch [--normal] BASIS.gguf ADAPTER.gguf AUS.gguf [NAME]` faltet
   den Adapter fest in eine neue GGUF-Datei. Das Werkzeug liegt nach dem Engine-Bau in
   `engine/build-tools/`.
2. **Ladezeit-Tür** — die Run-Config nennt `--lora <adapter.gguf>`; die Engine faltet bei jedem
   Start in ihrer Leseschicht. **Die Modelldatei selbst bleibt unberührt.**

## Adapter-Konvention (GGUF)

Der Adapter ist ein GGUF mit:

| KV | Wert |
|---|---|
| `general.type` | `adapter` |
| `adapter.type` | `lora` |
| `adapter.lora.alpha` | Zahl > 0, endlich (z. B. 32.0) |
| `general.architecture` | die Architektur des **Zielmodells** (`qwen35moe`) — der Adapter muss sie nennen |

Tensor-Paare je gefaltetem Modell-Tensor, exakt benannt `<Modell-Tensorname>.lora_a` /
`.lora_b`, immer **F32**: `lora_a` mit Dimensionen `{n_in, r}`, `lora_b` mit `{r, n_out}`
(`r` = Rang, aus `lora_a` zweiter Dimension). Die Bytes einer HF-PEFT-Matrix
(`lora_A` `[r, n_in]` row-major) können direkt übernommen werden.

## Guard und Regeln

- **Architektur-Guard:** Die Ladezeit-Tür faltet nur `qwen35moe` und `qwen4exp`, und nur wenn
  der Adapter seine Architektur explizit nennt (`lora_fold.hpp`, `validate_adapter`).
- **Freeze:** `token_embd`, `per_layer_token_embd`, `output` (Embeddings liegen transponiert)
  und alle gerouteten Experten `*_exps` werden nie gefaltet — ein Adapter, der sie nennt,
  wird laut abgelehnt.
- **Weißliste (Normal-Engine):** `attn_qkv`, `attn_gate`, `attn_output`, `ssm_out`,
  `ffn_gate_shexp` / `ffn_up_shexp` / `ffn_down_shexp` (Q8_0-Ziele); Float-Seite:
  `ssm_alpha`, `ssm_beta` (F32).
- Alpha, fehlende Ziel-Tensoren, Nicht-F32: lauter Abbruch, nie ein stiller Teilerfolg.

## Einrichtung (qwen36)

```
./setup.sh --family qwen36 --lora /abs/pfad/adapter.gguf --yes
```

`--lora` validiert Existenz und `.gguf`-Endung, schreibt genau `["--lora", <absolut>]` in die
Run-Config (`args`) und den Pfad ins Nachweisfeld `lora`. Ohne Flag erscheint keine der beiden
Spuren. Mit einer anderen Familie als `qwen36` bricht das Setup laut ab. Beim Start reicht die
Config die Flag unverändert an die Engine durch (`serve/test_lora_passthrough.py` pinnt das).

## Nachweis: läuft die Faltung wirklich?

**Durchgereicht heißt nicht gefaltet.** Qwen3.6 läuft nicht im generischen Engine-Main
(`engine/src/program/generate.cpp`), sondern in einem eigenen Einstieg
(`engine/src/qwen35/q36_engine.cu`), der die Kommandozeile ein zweites Mal liest. Ein Flag, das
dieser Einstieg nicht kennt, wird **gesagt und übersprungen** — nicht abgelehnt. Der Serve kommt
dann gesund hoch, antwortet, und das Modell läuft unbearbeitet.

Der Nachweis steht im Engine-Log, nicht in der Kommandozeile:

```
strata-q36: --lora /abs/pfad/adapter.gguf: load-time fold registered
strata-q36: --lora: 120 tensor pair(s) folded into the model at load
```

120 ist die Erwartung bei Qwen3.6-35B-A3B: 30 lineare Attention-Ebenen × 4 Module
(`attn_gate`, `ssm_out`, `ssm_alpha`, `ssm_beta`). Faltet der Adapter gar nichts, bricht die Engine
mit Exit 1 ab — ein stiller Rückfall auf das Basismodell ist konstruiert unmöglich.
Gegenregression: `terminal/tools/test_q36_engine_lora_intake.py` (prüft, dass der q36-Einstieg das
Flag vor seinem Fangarm parst, die Faltung vor dem ersten Modell-Open registriert und die Zahl
meldet). Ein Hilfe-Text- oder Kommandozeilen-Test hätte diese Lücke nicht gesehen.

Zur Geschichte: die erste ausgelieferte LoRA-Version hatte die Tür nur im generischen Engine-Main;
`setup.py --lora`, die Doku und der Passthrough-Test waren damals bereits da. Ein Realtest auf einer
4-GB-Karte zeigte die ignoring-Zeile, und der Serve lief lorafrei weiter. Diese Version öffnet die
Tür auch im q36-Einstieg — deshalb ist der Log-Nachweis Teil der Abnahme.

## Was die Faltung an Speicher kostet (gemessen, nicht geschätzt)

Die Faltung ersetzt quantisierte Gewichte durch dequantisierte. Auf einer 4-GB-Karte mit
`Qwen3.6-35B-A3B-UD-IQ2_XXS.mq8` und DFlash2-Drafter wurde gemessen:

| Messstelle | lorafrei | mit Adapter |
|---|---|---|
| Modell-Anteil im Log („… on the GPU") bei ctx 65536 | 1,65 GiB | **2,29 GiB** |
| ganzer Serve bei ctx 6144 | 3565 MiB | **3737 MiB** |

Das heißt konkret: **das ausgelieferte qwen36-Rezept (ctx 65536 + Drafter) passt mit aktivem
Adapter nicht mehr auf 4 GB.** Die Engine sagt das auch selbst und nennt den nächstpassenden
Kontext — sie bricht laut ab, statt still weniger zu rechnen. Ein Lauf mit ctx 6144 lief
(3737/4096 MiB), antwortete, und derselbe Prompt bei `temperature 0` kam lorafrei und mit Adapter
**unterschiedlich** zurück (23 Wörter Abweichung) — die Gewichte wirken also nachweislich.
Auf größeren Karten wurde die Kontextgrenze nicht erprobt.

## Konvertierung (HF PEFT → GGUF-Adapter)

Ein HF-PEFT-Adapter ist safetensors, der Engine-Adapter ein GGUF. Das Werkzeug
`terminal/tools/lora_peft_to_gguf.py` übersetzt den einen in den anderen (CPU, kein Modell-Download):

```bash
uv run --with numpy terminal/tools/lora_peft_to_gguf.py <hf_adapter_ordner> adapter.gguf --arch qwen35moe
```

`<hf_adapter_ordner>` enthält `adapter_model.safetensors` + `adapter_config.json` (Aus `peft`-Training
oder `huggingface_hub.snapshot_download`). `--arch` ist das **Zielmodell**, nicht der Adapter:
`qwen35moe` = qwen36. `--alpha` überschreibt `lora_alpha` aus der Config, `--name` setzt `general.name`.

Beispiel, belegt: exakt dieser Befehl baut den unten gepinnten Testadapter **bytegenau** nach.

```bash
terminal/tools/lora_peft_to_gguf.py hf_ruixiao qwen36-testadapter.gguf \
    --arch qwen35moe --name "Ruixiao Qwen3.6-35b-lora (linear-attn subset, r=32)" --skip-unmapped
# wrote qwen36-testadapter.gguf: 240 tensors (120 pairs, 30 layers, rank 32, alpha 32.0, 63177152 bytes)
# left out on purpose (70): layer 3: self_attn.q_proj; ...
# sha256 = cb5239ae984b3be661697ac5ef06cd00be9e5aacaacbe203f1af5889265e606b   (== der gepinnte Testadapter)
```

Modulmap (einzige, deren Zielgeometrie an echten GGUF-Headern verifiziert ist):

| PEFT-Modul | GGUF-Ziel |
|---|---|
| `linear_attn.in_proj_z` | `blk.N.attn_gate` |
| `linear_attn.out_proj` | `blk.N.ssm_out` |
| `linear_attn.in_proj_a` | `blk.N.ssm_alpha` |
| `linear_attn.in_proj_b` | `blk.N.ssm_beta` |

Regeln des Werkzeugs — nichts wird geraten:

- Ein Modul ohne Eintrag in der Map bricht ab und **listet** es. `--skip-unmapped` wandelt dieselbe
  Liste in eine gedruckte, bewusste Entscheidung um (genau so entsteht der Testadapter: 30
  Linear-Ebenen drin, `self_attn.*` und `linear_attn.in_proj_qkv` draußen — Begründung unten).
- Einfrierungen (`token_embd`, `output`, `*_exps`) und ein einsames `lora_A` ohne `lora_B`: lauter
  Abbruch, denn die Engine lehnt dasselbe beim Falten ab.
- Bytes wandern unverändert: HF `lora_A [r, n_in]` → GGUF `lora_a ne={n_in, r}`, HF `lora_B [n_out, r]`
  → `lora_b ne={r, n_out}`. Nur die Dimensionsreihenfolge unterscheidet sich, kein Transponieren.
- **Zwei Typ-Enums, nicht verwechseln:** die KV-Metadaten benutzen Stratas `MetaType`
  (`engine/include/strata/artifact/gguf_reader.hpp`: `F32=6`, `STRING=8` — llama.cpps `gguf.h`
  nummeriert `STRING=9`), die Tensor-Typen sind ggml (`lora_fold.hpp`: `kFoldF32 = 0`). Ein mit `6`
  deklarierter Tensor wäre INT16 und wird verworfen.
- Neue Architektur andocken: Eintrag in `MODULE_MAPS` erst **nach** verifizierter Zielgeometrie
  (Tensor-Namen und Dimensionen aus dem echten GGUF-Header lesen, nicht aus der HF-Doku).

## Testadapter

`Ruixiao/Qwen3.6-35b-lora` (HF; r=32, α=32, Basis Qwen3.6-35B-A3B), gebaut als
`qwen36-testadapter.gguf` (SHA-256 `cb5239ae984b3be661697ac5ef06cd00be9e5aacaacbe203f1af5889265e606b`,
240 Tensoren = 120 Paare): die 30 Linear-Attention-Ebenen auf `attn_gate`, `ssm_out`,
`ssm_alpha`, `ssm_beta`. Die 10 Self-Attention-Ebenen fehlen bewusst — ihr q/k/v müsste in das
fusionierte `attn_qkv` eingesetzt werden, und deren Zeilenreihenfolge (plus die V-Kopf-Umlagerung
des Konverters) ist nicht verifiziert; eine falsche Ordnung würde Deltas still in die falschen
Zeilen falten. Nachverifizung ist ein nachgelagerter Punkt.

## Batterie

`bash engine/tests/split/run_lora_cpu.sh` (CPU, kein GPU-Bedarf): Synth, Roundtrip, Hardening
(54 Checks), Normal (21: Quelltypen × Architekturen), Door (15, inkl. Tür-vergleich bytegleich),
`lora_fold_test`, `gguf_reader_test` und das Flag-off-Gate (ohne LoRA-Code bytegleicher Dump,
SHA pin `4c19fb6c…`).

Dazu die Konvertierungsseite (`python -m pytest terminal/tools/test_lora_peft_to_gguf.py`, CPU):
11 Fälle gegen einen synthetischen PEFT-Adapter — KV-Sektion, fusionierte Namen, Dimensionsordnung,
Bytegleichheit der Tensoren durch die Konvertierung hindurch und jeder laute Abbruch
(unverifiziertes Modul, Freeze, einsame Hälfte, Nicht-F32, fehlendes Alpha, unbekannte Architektur).

## Qwen4-35B-A3B (26.12., auf einer 4-GB-Karte gemessen)

`./setup.sh --family qwen4-35b-a3b --model Qwen4-MINI --lora ADAPTER.gguf` — dieselbe
Argumentvertragsseite wie qwen36 (Guard, lauter Abbruch bei fehlender Datei oder Nicht-`.gguf`,
absoluter Pfad in `args` und im `lora`-Feld der Laufzeit-Config).

Eigenheiten dieser Familie:

- **Der Fertigmotor fehlt.** Das Feed-Paket `strata-q4-lite` (Engine 0.1.96) stammt aus Upstream
  und kennt `--lora` nicht — unsere Tür liegt in der Fork-Serie. Bei `--lora` baut das Setup den
  Engine selbst (`-DSTRATA_GEOMETRY=q4_lite`, Ziel `strata`, gleiche Geometrie wie das Feed-Paket).
  Die Laufzeit-Config zeigt dann auf die lokale Datei, nicht auf die Komponente
  (die Installer leeren `SHAPE_ENGINE` vor ihrem Engine-Schritt; das Meta trägt `local_exe` zurück).
- **Modulkarte `qwen4exp`** (`terminal/tools/lora_peft_to_gguf.py`): 8 Ziele —
  `attn_q/attn_k/attn_v/attn_o`, `ssm_out`, `ffn_gate_shexp`, `ffn_up_shexp` und der
  Attention-Ausgang des Loop-Pfads. Bewusst **nicht** gemappt: fusionierte GDN-Eingänge,
  `hc_*`, `indexer.*`, `ple_*`, `ssm_conv1d` und die gerouteten `*_exps` (eingefroren).
  Die Karte ist gegen den echten GGUF-Kopf gepinnt
  (`terminal/tools/data/qwen4exp_geometry.json`, 1022 Tensoren; der Test verlangt: jedes
  gemappte Ziel existiert und hat einen Fold-Dequantizer).
- **Messung (4-GB-Karte, Qwen4-MINI IQ2_XXS, Adapter: AtomicChat Pi-LoRA step-070, umgerechnet,
  sha256 `d991360a…`):** Engine-Log `--lora: 10 tensor pair(s) folded into the model at load`,
  health 200, Smoke richtig (`391`), Decode 77,9 t/s mit DFlash2 (13/15 Drafts angenommen),
  GPU 4009/4096 MiB — das ausgelieferte 4-GB-Rezept läuft unverändert mit Adapter.
  Verhaltensnachweis bei `temperature 0`: gleiche Frage, andere Antwort (Basis erklärt die
  Violett-Empfindlichkeit, der Adapter rechnet mit 1/λ⁴ und Sonnenuntergang).
- **Engine-Hut:** `generate.cpp` bricht mit Exit 1 ab, wenn der Adapter kein einziges Tensorpaar
  faltet — stilles Mitfahren ist nicht möglich; der Zählstein (`tensor pair(s) folded`) steht
  jetzt in beiden Einstiegen (q36 und q4_lite) mit wortgleicher Meldung.

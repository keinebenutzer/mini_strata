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

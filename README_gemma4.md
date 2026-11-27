# strata_gemma4 — Strata 0.1.68 mit dem Gemma-4-Zweig

Arbeitsrepo für die Gemma-4-26B-A4B-Integration in die **aktuelle** Strata-Engine.
Entstanden 27.11.2026 aus der Entscheidung, das in vier Tagen erworbene Gemma-Wissen in den
Bestandskörper zu heben, statt eine zweite Einmal-Engine weiter auszubauen.

## Basis und Herkunft

| Stück | Herkunft | Stand |
|---|---|---|
| Engine-Grundkörper | `pott/strata_lokal` main `2af30ccaa` (Terminal 0.2.21.1, **Engine 0.1.68**) | unverändert |
| Gemma-4-Engine-Zweig | `pott/mini_strata` Ast `agent/hermes-gemma4-0167` (`51113990e`, 8 Commits, Basis `366f87c7b` = Engine 0.1.67) | herübergehoben |
| Gemma-4-Tokenizer | `pott/mini_strata` Ast `agent/hermes-gemma4-tokenizer` (`0ef8c5801`) | herübergehoben |
| Merge-Commit | `agent/hermes-gemma4-merge-0168` → `b0507d29b` (24 Dateien, +5548/−40) | dieser Baum |

Der Engine-Patch (20 Dateien, +5154/−15) lag auf 0.1.68 **konfliktfrei**, außer
`engine/include/strata/artifact/model_family.hpp`: dort ist in 0.1.68 die Familie `Inkling2Loop`
hinzugekommen. Auflösung: beide Familien nebeneinander (Aufzählung, `model_family_from_arch`,
`model_family_arch`, `model_family_title`).

## Was im 0.1.68-Baum nachgemessen ist

- `gemma4_layout_test` → **0 failures** (CPU-Configure, Target `gemma4_layout_test`)
- `terminal/tools/test_strata_tokenizer.py` → **16 Tests, OK** (4 skipped) — `uv run --with regex --with numpy -- python3 -m unittest test_strata_tokenizer`
- CUDA-Configure `sm_86` läuft durch (`-DSTRATA_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=86`)

## Stand der Gemma-4-Seite (ehrlich)

`engine/src/program/generate.cpp` steigt bei `ModelFamily::Gemma4` **vor** jedem Engine-State in
`strata::gemma4::run()` aus. Dieser Pfad ist damit ein eigener Körper und bekommt die
Serve-Maschinerie des Hauptpfads **nicht**: keinen `--serve`-Loop, keinen Conversation-Cache, kein
Batching, kein MTP, keinen Expert-Tier. `gemma4_main.cpp` ist ein Harness: `--decode` hart bei 4,
kein `--max-new`, `--gpu` ist hier der GPU-**Cap** (1..64), nicht der PCI-Index.

Folge auf klapp (gemessen): ~117 s pro Binary-Aufruf, `ceil(max_tokens/4)` Aufrufe je Request,
`max_tokens=16` → ~470 s. Decode im Harness 12,3 t/s (klapp, Cache K=16 + Pin).

## Offene Arbeit (die eigentliche Aufgabe dieses Repos)

1. **Gemma-4 an die vorhandene Serve-/Residenz-Maschinerie hängen.** Die Schalter dafür existieren
   im 0.1.68-Hauptpfad bereits: `--serve`, `--ple-io direct|mmap|ram`, `--resident-cpu-experts`,
   `--mmap-experts`, `--expert-vram`, `--vram-reserve-mib`, `--kv`, `--max-context`, `--prefill`.
   Nachahmenswert ist `engine/src/qwen35/q36_engine.cu` (5.865 Zeilen, eigenes `--serve`-Protokoll
   READY/GEN/T/DONE/STOP/PP, LRU-Slot-Tier bei Zeile 1952, VRAM-Passung über `hybrid_fit.hpp`).
2. **Drei übertragbare Funde in den Bestandskörper:**
   - `engine/src/kernels/cuda/iq_kernels.cu:966` und `:2079`: `nb = n_in / Fmt<TY>::qk` ist
     Ganzzahldivision. Zeilen, die kein Vielfaches des 256er-Quantblocks sind, werden stillschweigend
     abgeschnitten (Beweis: `iq_mmvq` bei `n_in=704` bitgleich zu `n_in=512`). Guard + Test fehlt.
   - Die schnelle MoE-Lane ist qwen-förmig hartcodiert: `silu(gate)*up` (`iq_kernels.cu:3120`),
     `sm86_down_ws_ok()` verlangt `n_ff 640` (`iq_kernels.cu:4505`). Gemma braucht `gelu_tanh` und 704.
   - Hybrid-Decode wird von PCIe begrenzt, nicht vom Modell: A4000 hing auf Gen1 (4,25 GiB/s, 89 %
     der Schichtzeit waren Upload); klapp hängt auf Gen4. `nvidia-smi -q` (Generation Max/Current)
     vor jeder Hybrid-Planung prüfen.
3. **Nicht nachbauen:** die Serve-Schleife für Gemma ein viertes Mal, und keine Doppel-Engine.
   Pinnen (`cudaHostRegister`) bringt nur +13 % bzw. +1,4 t/s; der LRU-Experten-Cache bringt
   6,2 → 15,7 t/s — und steht in `q36_engine.cu` schon.

## Bau

```sh
# CPU (Tests, Referenz-Forward)
cmake -S engine -B build_cpu -DCMAKE_BUILD_TYPE=Release
cmake --build build_cpu --target gemma4_layout_test strata-gemma4ref -j8

# CUDA sm_86 (klapp / A4000); Schalter ist STRATA_ENABLE_CUDA, NICHT GGML_CUDA
cmake -S engine -B build_cuda -DSTRATA_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=86
cmake --build build_cuda --target strata -j10        # immer mit --target, sonst haken andere Ziele
```

Engine-Aufruf (Harness-Modus, so wie der Zweig heute ist):

```sh
strata --native <gemma4.gguf> --tokens-file <ids> --decode 4 --gpu 4
```

## Wissen im Repo

`docs/gemma4/` — `PROJECT.md` (Phasen und Entscheidungen), `journal/` (GGUF-Fakten, q36-Engine-Karte,
Architektur-Karten, Paritätstabellen, Wellen-Briefe 4a–5), `tokenizer_pack/` (vocab + merges +
tokenizer.json), `tools/gemma4_tok.py` (SPM-BPE, Anker `encode('Hallo Welt') == [2, 45890, 30335]`),
`handoff/` (die drei Übergabedateien von klapp).

## Regeln dieses Baums

- Lane-Disziplin: Arbeit auf `agent/hermes-*`, Merge auf `main` durch den Nutzer.
- Kein `git add -A` (parallele Arbeiter im selben Baum).
- 8gb nicht anfassen; klapp-Zugriff nur mit dem Hermes-Schlüssel.
- `gemma4_ref.cpp` und `build-gemma-cpu` gehören einem anderen Prozess — nicht anfassen.

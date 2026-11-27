# RustingStrata — Code-Review und Vergleich mit unserer Strata-Engine

Datum: 2026-11-25 · Clone: `/work/hermes/home/rustingstrata_clone` · Branch `main`, HEAD `932b252`
(`Cargo.toml:3` = `version = "1.3.2"`, Tag `v1.3.2` vorhanden, Release-Commit `e398d56`; HEAD liegt nach dem Release.)
Umfang: 83 `.rs`-Dateien, 44.639 Zeilen `src/`, 6.857 Zeilen `tests/`. Reines Rust, nur `memmap2`, `rayon`, `half` …
(keine llama.cpp-, keine ggml-Abhängigkeit; CUDA wird per NVRTC zur Laufzeit gebaut).

Vergleichsseite: unser C++-Zweig Strata (`/work/hermes/home/strata_clone`, origin `Niko1221/Strata.git`,
HEAD `73d4f4196` = v0.2.20, Engine 0.1.66).

---

## 1. Lizenz — RustingStrata License 1.0

`LICENSE.md` (72 Zeilen), Copyright (c) 2026 Vasyl Trefilov, „All rights reserved except as expressly granted
below" (`LICENSE.md:3-4`). Es ist **keine Open-Source-Lizenz im OSI-Sinn** und **kein Copyleft**, sondern eine
eigene, erlaubnisbasierte Lizenz mit einer Resale-Schranke.

Die entscheidenden Klauseln:

- **§1 Permission (`LICENSE.md:8-14`)**: „you may use, copy, study, modify, and distribute RustingStrata and
  modified versions of RustingStrata … for personal, educational, research, experimental, and **commercial**
  purposes. You may build, distribute, and **sell applications, tools, services** … that use RustingStrata, and you
  may sell or offer what you generate with it."
- **§2 No Commercial Resale (`LICENSE.md:18-28`)**: „You may **not** sell, license for a fee, rent, or charge for
  access to RustingStrata, whether in its original form or with modifications, when the product or service being
  offered is **substantially RustingStrata** or is marketed as a substitute for RustingStrata." Explizites Gegen-
  Beispiel: „you may run a paid chat or API service … as long as you are not selling RustingStrata itself as an
  inference engine."
- **§3 Attribution (`LICENSE.md:32-46`)**: jede distribuierte Kopie oder **erhebliche Teilmenge** (auch modifiziert)
  muss (1) diese Lizenz + Copyright-Notice enthalten, (2) Vasyl Trefilov als Originalautor nennen, (3) signifikante
  Modifikationen beschreiben, (4) **unter derselben Lizenz** stehen. Werke, die RustingStrata nur *nutzen*, dürfen
  ihren Quellcode geschlossen halten, müssen aber in Doku/Credits/Metadaten tragen:
  `> Uses RustingStrata by Vasyl Trefilov.`
- **§4 No Endorsement (`LICENSE.md:50-52`)**, **§5 Termination** (automatisch bei Verstoß, Reinstatierung bei
  Behebung binnen 30 Tagen nach Notice bei Erstverstoß, `LICENSE.md:56-58`), **§6 AS IS** (`LICENSE.md:62-66`).
- **§7 Third-Party (`LICENSE.md:70-72`)**: die Lizenz gilt nur für Material mit Copyright Trefilov. Relevant für
  uns: die Trellis-Quanttypen TQ2_T/TQK6/TQK7 stammen aus **agentionai's llama.cpp fork**
  (`docs/MODELS.md:48, 51-53`, `src/cuda/kernels.cu:279-286`) — deren Lizenzbedingungen gelten daneben.

**Verdict für uns (LAN-intern):**
- Nutzen, Studieren, Benchmarks fahren, Modifikationen intern bauen: **ausdrücklich erlaubt, auch kommerziell** (§1).
- Kein Verkauf/Vermietung/zugangsgebundener Betrieb *der Engine selbst* — unser LAN ist kein Verkauf, also unkritisch.
  Würden wir RustingStrata als bezahlten API-Dienst nach außen verkaufen, wäre das erlaubt, solange wir nicht die
  Engine als Inferenz-Engine veräußern (§2).
- **Kein Virus/Copyleft auf unsere Engine**: §3.4 („dieselbe Lizenz") greift nur bei *distribuierten Kopien oder
  erheblichen Teilmengen von RustingStrata*. Eine Übernahme von **Ideen/Konzepten** ist davon nicht erfasst —
  Ideen sind nicht urheberrechtlich geschützt.
- **Code-Zeilen in unser C++-Projekt portieren ist der riskante Fall**: eine portierte Fassung einer Funktion oder
  eines Moduls ist eine „substantial portion of RustingStrata … with modifications" und müsste dann unter RustingStrata
  License 1.0 weitergegeben, Trefilov als Originalautor genannt und die Modifikation beschrieben werden — unvereinbar
  mit unserem geschlossenen Strata-Fork. **Arbeitsregel für uns: Konzept lesen, in eigenem C++ neu schreiben
  (clean-room), keine Snippets, keine 1:1-Übersetzung, keine Datei-Übernahmen.** Falls wir doch etwas direkt
  übernehmen, dann als klar abgegrenzten, gekennzeichneten Abschnitt unter dieser Lizenz plus
  „Uses RustingStrata by Vasyl Trefilov." in unserer Doku.

---

## 2. Architektur-Abdeckung

Es gibt **kein `src/models`-Verzeichnis**. Die Architekturauslese sitzt an zwei Stellen:

- `src/config.rs:67` `fn arch(name: &str) -> Option<Arch>` — die Tabelle der **Haupt-Engine** (ein gemeinsamer
  Forward mit `--gpu`): `qwen3`, `qwen3moe`, `qwen3next`, `qwen35`, `qwen35moe`, `qwen4exp`, `flint`,
  `sensenova_loop`.
- `src/config.rs:265` `pub const OWN_ARCHS: [&str; 7] = ["gemma4", "glm5-next", "deepseek41", crate::hy4::ARCH,
  crate::kolibri::ARCH, crate::inkling2::ARCH, crate::inkling2::ARCH_RUNS]` — Modelle mit **eigenem Forward**
  (`src/gemma4`, `src/glm`, `src/deepseek`, `src/hy4`, `src/kolibri`, `src/inkling2`).

**Die „unknown architecture"-Stelle existiert, zweifach** (`src/config.rs:271-272`):

```rust
ensure!(!OWN_ARCHS.contains(&arch.as_str()), "'{arch}' models run with chat, generate, bench and serve only");
bail!("unsupported architecture '{arch}' (supported: qwen3, qwen3moe, qwen3next, qwen35, qwen35moe, qwen4exp, flint, sensenova_loop)")
```

Dazu `src/main.rs:2784` und `src/main.rs:2862`: `unwrap_or("unknown")` beim Auslesen von `general.architecture`,
`src/gguf.rs:87` `bail!("unknown GGUF value type {t}")`.

Zuordnung zu unseren Familien (`docs/MODELS.md:11-22`):

| unser Modell | RustingStrata-Arch | Pfad |
|---|---|---|
| Qwen3.5 / Qwen3.6 (35B-A3B) | `qwen35`, `qwen35moe` | Haupt-Engine |
| **Qwen3.8-Flash-Next (unser Hermes-Modell)** | **`qwen4exp`** | Haupt-Engine |
| SenseNova-Loop | `sensenova_loop` | Haupt-Engine |
| Inkling 2 Mini | `inkling2`, `inkling2_loop` | own forward |
| Kolibri 1.1 (Aleph Alpha) | `kolibri1` | own forward |
| Gemma 4 26B-A4B | `gemma4` | own forward |
| DeepSeek-V4.1-Flash, GLM-5.3-Flash, Hy4-flash | `deepseek41`, `glm5-next`, `hy_v4_flash` | own forward |

`qwen4exp` ist ausdrücklich als „Qwen3.8-Flash-Next: qwen35-style DeltaNet pairing, plus hyper-connections and PLE
read from metadata" beschrieben (`src/config.rs` `arch()`-Kommentar), und der Gate unterscheidet sich von qwen35:
`src/model.rs:697` `let gate = if c.arch == "qwen4exp" { ops::sigmoid } else { ops::silu };`.

**Läuft Gemma 4 dort wirklich?** Ja, aber als schwächster Zweig:
- Dispatch existiert: `src/main.rs:1304-1310` (generate), `1642-1650` (chat), `3590` (serve), Bench `2170-2174`,
  Chunk-Default 256 (`src/main.rs:2598`, Test `src/main.rs:4606`).
- Bildinput `gemma4v`/`gemma4uv` ist implementiert und gegen `llama-mtmd-debug -p encode` verifiziert
  (`docs/VISION.md:8-16`).
- Eigene Messung (`docs/MODELS.md:64-68`, RTX 3060, 595-Token-Prompt, warmer Page-Cache): Prefill **109-114 tok/s**,
  Decode **29 tok/s** (vorher 1.3.0: ~30 / 20-22).
- **Aber**: in `docs/BENCHMARKS.md` gibt es **keinen** Gemma-4-Eintrag (grep „gemma" = 0 Treffer), und
  `docs/MODELS.md:71-73` räumt ein: „Decode still pays a host round trip for each group of matrix products of each
  layer, and no llama.cpp run was made on this machine; the report in issue #81 has **llama.cpp well ahead on an
  RTX 4070 SUPER**." → Die Post-Behauptung „Gemma4 läuft" stimmt, „Gemma4 läuft schnell" nicht.

**Was der Loader nicht hat:** kein `llama`, `mistral`, `phi`, `mixtral` (String-Zählung über `src/` trifft nur
qwen*/deepseek*/glm*/gemma*/hy*/flint/inkling*/kolibri*). RustingStrata ist Qwen-/MoE-zentriert.

---

## 3. Experten-Hybrid-Design (Kern des Vergleichs)

Maßgebliche Dateien: `src/expert_cache.rs` (403 Zeilen), `src/gpu_model.rs` (3643 Zeilen), `src/cpu_worker.rs`,
`src/cpu_moe.rs`, `src/weights.rs`.

**Wie viel VRAM für Experten?** `src/gpu_model.rs:1086-1096`:

```rust
// STRATA_EXPERT_MB sets the expert slot budget explicitly (0: no slots, every expert on the CPU …);
// otherwise use free VRAM minus margin.
let budget = … Some(mb) => mb << 20, None => free1.saturating_sub(vram_margin);
Some(ExpertCache::new(m, &*gpu, budget, range.start..range.end + (mtp && c.eagle3.is_none()) as usize)?)
```

Also: **Budget = frei gemessene VRAM − Margin** (`--vram-margin`, auf 512 MB gedeckelt, `src/gpu_model.rs:1079-1081`),
kein kalibrierbarer Anteil. Die MTP-Schicht wird in den Cache-Bereich **hineingenommen** (`+1` Layer), sofern kein
EAGLE3-Draftmodell geladen wird. Bei uns ist MTP dagegen ein eigener Loader-Pfad für MTP-only-Dateien
(`mtp_only` = „nextn-Layer vorhanden, `blk.0.attn_norm.weight` fehlt", z. B.
`engine/third_party/strata-llama/src/models/qwen35moe.cpp:39-40`) plus Requant über die blk.40-Experten — die
MTP-Schicht bekommt also bei beiden Engines einen besonderen Platz, auf verschiedene Weise.

**Slot-Pool statt Einzelgewichte** (`src/expert_cache.rs:14-40`): `MATS = ["ffn_gate_exps.weight",
"ffn_up_exps.weight", "ffn_down_exps.weight"]`; Experten gleicher Bytegröße teilen einen Pool, **ein Slot hält
gate/up/down einer Matrix aneinander** (`Mat { ty, rows, cols, off, bytes }`, `Pool { buf, slot_bytes, owner }`),
pro Layer eine Tabelle expert-id → Slot, `-1` = Experte auf der CPU (`sync_table`, `table_dev`).
`MAX_POOL_FULL_BYTES = 2048 << 20` (`src/expert_cache.rs:71`).

**Lernende Platzierung, nicht statisch** (`src/expert_cache.rs:11-12, 216-262`):
- `KEEP = 0.95`, `LONG_KEEP = 0.999`; Counts zerfallen (`Counts::decay`).
- `adapt` läuft standardmäßig **alle 8 Tokens** und tauscht höchstens **64 Slots** pro Adapt
  (`src/gpu_model.rs:1127-1128`, Env `STRATA_ADAPT_EVERY` / `STRATA_ADAPT_SWAPS`; auf 16/16 heraufgesetzt, wenn der
  Nutzer die Env nicht setzt, `src/gpu_model.rs:3439-3440`).
- Getauscht wird „kältester residente gegen heißesten verfehlten" Experten (`swap`, `smallest`).
- **Drei Count-Ebenen**: `counts` (kurz), `long` (lange Halbwertszeit, „a memory of some ten thousand tokens",
  `src/expert_cache.rs:34-37`), `prompt` (getrennt, `src/expert_cache.rs:38-41`). Die Begründungen stehen im Code:
  - `src/expert_cache.rs:34-37`: „A profile of the last reply alone made the next run's placement fit that reply
    only, and where the placement changes the greedy text (**CPU and GPU experts round differently**), runs
    alternated between two placements." → deshalb die zweite, lange Ebene.
  - `src/expert_cache.rs:38-41` + `record_prompt` (Zeile 225): **Issue #44** — „a prompt has thousands of tokens
    for a reply's hundreds, and a profile made of prompts placed the prompt's experts while **decode, the only
    phase that pays for a miss**, routed elsewhere". Prompt-Tokens gehören deshalb nicht in `long`.
- **Persistentes Profil**: `cache_dir()` = `$XDG_CACHE_HOME` / `%LOCALAPPDATA%` / `~/.cache`, jeweils +
  `rusting_strata` (`src/expert_cache.rs:53`); `profile_update` überschichtet pro Layer, ohne fremde Layer zu
  zerstören (Test `profile_update_keeps_other_caches_layers`, Zeile 394); ein voll residenter Lauf überschreibt das
  gespeicherte Profil nicht (`recorded`, Test Zeile 370). `STRATA_FIXED_EXPERTS` deaktiviert Adapt komplett
  (Feld `profile = None`).
- Prefetch: `prefetch_geom` (`src/expert_cache.rs:210`) dimensioniert das Vorladen von Experten-Geometrie.
- Hit/Messung: `tally(routing)` in `src/gpu_model.rs:22` liest Hits/Misses aus der Mailbox (`slot < 0` = CPU),
  `R1` printet die Summe pro Lauf; `record` und die Hit-Rate nutzen **dieselben Zahlen**.

**Konzeptvergleich mit unserem Ansatz**

| | unser Strata (C++) | RustingStrata |
|---|---|---|
| Host-Seite | **pinned** Host-RAM für die Experten: `--resident-experts` = `--mmap-experts --resident-cpu-experts` („keep the experts the GPU cache does not", `engine/sycl/src/program/generate.cpp:1025-1028, 2182-2187`), Pin-Aus/Aus über `STRATA_RESIDENT_PIN` (`generate.cpp:2187`), NUMA-Nummern mit gepinnten Toucher-Threads (`engine/src/core/expert_source.cpp:626, 715, 807-814`), `cudaHostAlloc`-Arenen (`expert_source.cpp:1678, 1687`) | **OS-Page-Cache**, mmapped, evictierbar; `MADV_WILLNEED` beim Vorladen (`src/weights.rs:297-304`), `MADV_DONTNEED` für Host-Kopien, die schon auf der Karte liegen (`src/weights.rs:381-388`, Env `STRATA_COLD_KEEP`) |
| Auswahl | statische Slots + Hitprofil `FNX_EXPERT_PROFILE` / `data/expert-routes.bin` (`engine/src/split/src/model.cpp:1518, 1536-1543`) | dynamisch-lernend zur Laufzeit (adapt alle 8 Tokens) **plus** persistiertes Profil |
| PCIe-Kontrolle | Tail-Skip (`STRATA_ROUTE_TAIL_SKIP`, `terminal/strata_control/speed_switches.py:64`; Miss-Typen resident/miss/tail-skipped in `engine/src/core/expert_source.cpp:5529, 5564`) | kein pcie-frac, kein tail-skip; stattdessen Adapt-Kosten-Deckel (`adapt_every`, `adapt_swaps`) |
| MTP-Experten | Sonderregel | MTP-Layer im Cache-Bereich (`gpu_model.rs:1097`) |
| Multi-GPU | Split4 (Experten über Karten) | nur Layer-Split (`--device 0,1`, `--split 30,70`, `src/main.rs:156-163, 521-529`) |

**Übertragbare Ideen (Idee, nicht Code — Lizenz beachten!):**

1. **Prompt-Routing getrennt von Decode-Routing zählen.** `src/expert_cache.rs:38-41` (Issue #44). Bei uns
   fließt Prefill-Routing in dieselbe Hit-Rangliste; das platziert Experten, die nur im Prefill heiß waren, und
   kostet Decode-Hits. Günstig umsetzbar: zwei Count-Sätze, nur der Decode-Satz steuert die Platzierung.
2. **Zwei Zeitkonstanten statt einer** (`KEEP 0.95` kurz, `LONG_KEEP 0.999` lang, `src/expert_cache.rs:11-12`;
   Begründung `src/expert_cache.rs:34-37`). Verhindert das Oszillieren zwischen zwei Platzierungen, das im Code als
   real beobachtet dokumentiert ist.
3. **Adapt-Kosten explizit deckeln**: alle 8 Tokens, max 64 Swaps (`src/gpu_model.rs:1127-1128`). Bei uns ist
   Nachladen nicht gegen ein PCIe-Budget abgesichert.
4. **Ein Slot = gate+up+down einer Matrix, contiguous** (`src/expert_cache.rs:14-33`) → ein H2D-Transfer statt
   dreier, und Pooling nach Bytegröße. Direkt auf unsere Slot-Verwaltung übertragbar.
5. **Profil pro Layer überschreiben, nie global ersetzen; vollresidente Läufe überschreiben nichts**
   (`src/expert_cache.rs:303-311` + Tests 370/394). Unser `expert-routes.bin` ist globaler.
6. **Schreibschwelle 2 %** (`src/calibrate.rs:205` `pub const MIN_GAIN: f64 = 1.02;`, Baseline startet mit Score
   `× MIN_GAIN`, `src/calibrate.rs:221-228`): eine Kalibrierung schreibt nur, was die heutigen Defaults messbar
   schlägt. Das ist exakt unsere Umroll-Regel („nur wenn gleich oder schneller"), hier als Code mit Konstante.

---

## 4. Kernel-Strategie

**JIT ja.** `src/cuda/nvrtc.rs` (144 Zeilen) lädt NVRTC **direkt**, nicht über cudarc — Originalbegründung
(`src/cuda/nvrtc.rs:1-3`): „NVRTC, loaded here and not through cudarc: cudarc fixes its library name list at build
time to one CUDA version. On Linux `libnvrtc.so` covers every toolkit, but Windows DLL names carry the version
(`nvrtc64_120_0.dll`), so a binary built for CUDA 13 never found a 12.x NVRTC there." `open()` lädt zuerst
`nvrtc-builtins64_*.dll`; Env `STRATA_NVRTC` ersetzt die Kandidatenliste, `CUDA_PATH` wird mitbenutzt.
`src/cuda/kernels.cu` (4180 Zeilen) wird zur Laufzeit kompiliert, mit **cubin-Disk-Cache**
`$XDG_CACHE_HOME/rusting_strata/<hash>.cubin` (`src/cuda/mod.rs:1`, `src/cuda/mod.rs:392-409`; Hash über Quelltext,
Arch und Toolkit-Tag, damit „a cubin written by another toolkit is never loaded", `src/cuda/mod.rs:382`; ungenutzte
`.ptx`/`.cubin` werden wegräumt, `src/cuda/mod.rs:424-430`). Kernelanzahl laut Commit `611b705`:
`cuda::tests::kernel_names` = **397**, davon 328 auf sm_70 lauffähig.

**Quant-Typen mit Decode-Kerneln** (`src/cuda/kernels.cu:868-872`):

```
#define FTYPES(X) X(0, f32, 1024) X(30, bf16, 512) X(43, f8_e4m3, 256) X(144, tq2_t, 68) X(145, tqk6, 52) X(146, tqk7, 60)
#define ITYPES(X) X(8, q8_0, 272) X(10, q2_k, 84) X(11, q3_k, 110) X(12, q4_k, 144) X(13, q5_k, 176) X(14, q6_k, 210) \
    X(19, iq1_s, 50) X(29, iq1_m, 56) X(16, iq2_xxs, 66) X(17, iq2_xs, 74) X(22, iq2_s, 82) X(18, iq3_xxs, 98) \
    X(21, iq3_s, 110) X(23, iq4_xs, 136) X(20, iq4_nl, 144) X(42, q2_0, 72) X(34, tq1_0, 54) X(35, tq2_0, 66) \
    X(2, q4_0, 144) X(6, q5_0, 176) X(3, q4_1, 160) X(7, q5_1, 192) X(40, nvfp4, 144)
#define QTYPES(X) FTYPES(X) ITYPES(X)
```
(Drittes Argument = Super-Block-Größe in Bytes; `q2_k` bis `q6_k` und die ganze IQ-Familie inklusive **IQ4_XS,
IQ4_NL, IQ2_XXS, IQ1_M** haben also eigene Decode-Kernel — das Pendant zu llama.cpps `mmvq`.)

Pro Typ gibt es `gemv_`, **`moe_gemv_`** (Experten direkt über die `ids`-Liste, kein separates Gather) und `gemvn_`
(`src/cuda/kernels.cu:889-994`), für Prefill `gemm`/`gemmi`/`gemmd` (`1356, 1622, 1830`).

**dp4a / int8-Aktivierungen: ja.** `src/cuda/kernels.cu:349-350`: „integer path: 8 weights of a super-block as int8
(two packed words), with dequant value = d * q - m … Activations are quantized per 32 elements to int8 in shared
memory, and dot products use dp4a." Einsatz `src/cuda/kernels.cu:831`:
`acc += d * dx * (float)__dp4a(lo, xq.x, __dp4a(hi, xq.y, 0));` (mit Min-Wert-Korrektur in `:832`). Die
int8-Decode-Kernel-Familien sind `DEF_IGEMV` (`:967`) und `DEF_IGEMVN` (`:994`). Int8-Tensorcore-GEMM
(`gemmi_*`/`gemmis_*`) nur sm_80+ (`src/cuda/mod.rs:260, 367`); sm_75/sm_70 ohne int8 GEMM (dann f16), siehe
Arch-Tabelle in `docs/SUPPORTED_GPUS.md:44-48`.
Die Trellis-Typen TQ2_T/TQK6/TQK7 laufen als **Float-Typen**, „The codebook is not on an int8 grid"
(`src/cuda/kernels.cu:286`), mit Hash-Codebook `tq_lut` (`src/quant/tq_lut.rs`).

**Relevanz für uns:** TQ1_0/TQ2_0/TQK6/TQK7 sind die Trellis-Typen aus **agentionai's llama.cpp fork**
(`docs/MODELS.md:48, 51-53`) — dieselbe GSQ/RCO-Familie wie unsere
`Qwen3.8-Flash-Next-GSQ-RCO-…gguf`. RustingStrata liest unsere Dateien also nativ,
inklusive Hadamard-Rotation (`prism.hadamard.*`, `src/config.rs:89-180`, validiert `version == 1`,
`transform == "normalized-sylvester-walsh-hadamard"`, `axis == "input-last-dimension"`).
Vulkan-Backend mit cooperative matrices (f16 und int8); Grenze: der Kernel für „attention over picked keys" braucht
~35 KB Workgroup-Shared-Memory, auf kleineren Karten läuft diese Attention auf der CPU (`docs/MODELS.md:114`).

---

## 5. `docs/BENCHMARKS.md` — Methodik und die für uns relevanten Zeilen

**Methodik** (`docs/BENCHMARKS.md:5-12`):
- Regeln für jeden Eintrag: „Same machine, same GGUF file, same prompt length, **greedy** decoding, in one session.
  The machine is named per entry." llama.cpp wird pro Datei getunt (`-ncmoe`, `-ub`, flash attention) und die
  Einstellung steht neben der Zahl. Zahlen, die mit Page-Cache, Thermik oder dem Text (MTP) wandern, stehen als
  Bereich mit Caveat; Einträge, die nicht Seite an Seite gemessen wurden, sagen das.
- Referenzmaschine: RTX 3060 12 GB, Ryzen 5 7600X, 32 GB RAM (`docs/BENCHMARKS.md:12`).
- typischer Bench-Aufruf: `rustingstrata bench --gpu --mtp 0 --pp 512,4096,32768 --tg 128 --reps 3 --ctx 32896`,
  Mittel aus 3 Runden (`docs/BENCHMARKS.md:62`).
- **warm/kalt ist pro Eintrag unterschiedlich definiert** und wird ausgeschrieben: z. B. „Two loads per engine in
  alternating order; in each load a warm-up and the first 4K request are thrown away" (`:40`); „Prefill is the
  **first request (cold)**, decode is the mean of runs 2-4 on the **warm** server" (`:75`); „One warm request, then
  three measured requests per session; two sessions per engine with alternating order, so six measured runs each"
  (`:102`). MoE-Vergleiche laufen **server-to-server** über dieselbe OpenAI-Kompatibilitätsanfrage.
- Qualität wird separat als Top-Token-Quote gemessen (z. B. „46 to 48 of 48 per cell").

**Qwen3.8-Flash-Next GSQ-RCO IQ2_XS** (`docs/BENCHMARKS.md:98-114`) — unser Hermes-Modell, zwei Shards
(39,2 GB + 28,8 GB), RTX 3060 12 GB aber nur mit **30 GiB RAM**, Experten streamen vom NVMe; 1262-Token-WikiText-2-
Prompt, greedy, 128 Tokens, server-to-server:

| Engine | Decode, ohne Speculative | Cold Prefill | MTP |
|---|---:|---:|---|
| RustingStrata 1.2.1 (`serve --gpu --ctx 4096 --mtp 0`) | **33.0** tok/s (29.3-35.8) | **109.3** tok/s (99.9-118.8) | **nicht verfügbar** |
| llama.cpp b12191 (`-ngl 99 -fa on --cpu-moe --moe-cache-mib 4000`) | 25.6 (23.2-26.9) | 30.9 (29.2-32.6) | nicht verfügbar |

Wichtig für uns: RustingStrata sagt für genau diese Datei
„`--mtp 1: **not supported for this model (hyper-connections)**: decoding without drafts""
(`docs/BENCHMARKS.md:112`), und `docs/BENCHMARKS.md:378` listet MTP für Qwen3.8-Flash-Next unter „Not yet measured".
**Unsere Engine betreibt MTP auf diesem Modell** (Requant über blk.40-Experten) — das ist ein echter
Unterschied, kein Messdetail. Qualität gegen llama.cpp ist sauber gemessen: PPL 2.9212 vs 2.9156, gleiche Top-Tokens
96,78 ± 0,18 %, KLD 0.0098 (`docs/BENCHMARKS.md:126-133`).

**Inkling 2 Mini** (`docs/BENCHMARKS.md:279-300`, Server-gegen-Server, 128 Reply-Tokens, greedy, kein Prompt-Cache,
RTX 3060 12 GB / 30 GB RAM, Commit `a3a6968`, Prefill / Decode in tok/s):

| Datei | Engine | 0.5k | 3.8k | 16k | 32k |
|---|---|---|---|---|---|
| UD-IQ2_XXS | RustingStrata | 487.7 / 59.0 | 386.6 / 51.1 | 286.5 / 42.1 | **217.9 / 34.5** |
| | llama.cpp `-ngl 99` | 407.9 / 43.0 | 378.3 / 39.8 | 240.0 / 36.2 | 194.2 / 31.2 |
| IQ4_NL | RustingStrata | 295.5 / 35.8 | 256.5 / 31.2 | 202.7 / 27.6 | 162.9 / 23.6 |
| | llama.cpp `-cmoe --moe-cache-mib 8192 --moe-cache-cpu-share 0.95` | 93.7 / 31.1 | 94.7 / 29.6 | 70.6 / 25.9 | 64.4 / 22.3 |

→ **unsere 35,4 t/s (strata-inkling, 32k) liegen praktisch gleichauf mit RustingStratas 34,5 t/s (UD-IQ2_XXS, 32k)**;
bei IQ4_NL fällt RustingStrata auf 23,6. Ein separater älterer Eintrag (`docs/BENCHMARKS.md:243-268`) zeigt außerdem,
dass RustingStrata beim Prefill zunächst **langsamer** war als llama.cpp (259 vs 384 tok/s bei 512 Tokens) und der
Rückstand erst nach dem GPU-Umzug der Prefill-Attention verschwand — die Doku schreibt das offen (`:262-266`).

**PolyStrata — geklärt.** PolyStrata ist **nicht** unser Kolibri, sondern derselbe Engine-Zweig wie unserer, nur
öffentlich: `docs/BENCHMARKS.md:86` ruft für das Q3_K_M-Modell `serve/server.py --engine strata` mit
`--tail-skip 6` und expert profile auf — exakt unsere Schalter.
Beleg im Netz: GitHub `simplexai-labs/PolyStrata` (Doku nennt „0.2.17", „engine 0.1.36"), dazu Forks
`vecszn/polystrata`, `Jarson1408/FastStrata`, `ffstreet/PolyStrata-0rand`. In unserem Clone heißen dieselben
Schalter: `terminal/serve/server.py:4, 9192` (`--engine strata`), `terminal/strata_control/speed_switches.py:64`
(`STRATA_ROUTE_TAIL_SKIP = 7`, Label „tail-skip"), `terminal/strata_cli/bench_facts.py:563` (`--tail-skip`),
`engine/src/core/expert_source.cpp:5529, 5564` (tail-skipped Miss wird nicht geholt),
`engine/src/split/src/model.cpp:1518, 1536-1537` (`FNX_EXPERT_PROFILE`, `data/expert-routes.bin`).
RustingStrata misst sich also **direkt gegen unsere Engine auf derselben Karte**:

| Qwen3.6-35B-A3B **UD-Q3_K_M** (15.9 GiB, passt nicht ins VRAM), RTX 3060 12 GB (`docs/BENCHMARKS.md:77-80`) | RustingStrata | PolyStrata |
|---|---|---|
| Prefill | **2088** tok/s | 1780 tok/s |
| Decode ohne MTP | **83.0** tok/s | 79.2 tok/s (`--no-draft --lookup 0 --window 1`) |
| Decode mit MTP | 108.0 tok/s (90 % der Drafts akzeptiert) | **113.3** tok/s (Defaults) |

Die Doku hält fest: „With MTP, **PolyStrata is ahead** of RustingStrata here (113.3 against 108.0). It was not
checked why" und „PolyStrata's engine for this model is **built on llama.cpp's CUDA kernels**"
(`docs/BENCHMARKS.md:95-96`). RustingStrata selbst hat **kein** Tail-Skip (grep „tail.skip" über `src/` = 0 Treffer).

---

## 6. `docs/CALIBRATION.md` + `src/calibrate.rs` — was tatsächlich kalibriert wird

**Knob-Raum Haupt-Engine: genau drei Knobs** — `chunk`, `mtp`, `short`
(`src/main.rs:2609-2634`; Test `knob_space_is_only_chunk_mtp_and_short`, `src/main.rs:4573-4578`, Baseline
`chunk 4096, mtp 0, short 32`). Own-Arch-Modelle haben **nur `chunk`** (Test `src/main.rs:4585-4587`), mit
arch-eigenen Defaults: `gemma4 256`, `glm5-next 512`, `hy_v4_flash 1024`, `kolibri1 1024`, `inkling2* 256`,
`qwen35moe 4096` (`src/main.rs:4606`; Kolibri gegen den eigenen Default 1024 statt 4096, Commit `6f77a65`).
DeepSeek hat keinen Chunk („prefills one token at a time").

**Was NICHT kalibriert wird:** kein pcie-frac-Äquivalent, **keine Experten-Slot-Zahl** — das Budget ist rein
„freie VRAM − Margin" (`src/gpu_model.rs:1086-1096`). Und seit v2 wird auch **kein Layer-Split mehr gemessen oder
geschrieben**: „Multi-GPU runs (pass `--device 0,1`) keep the engine's free-VRAM layer split; calibration does not
measure or write a layer split, and `--split` is ignored with a note" (`docs/CALIBRATION.md:115-116`; ein altes
`split`-Feld wird beim Schreiben entfernt, `src/main.rs:2693`; `calibrated_split` in `src/main.rs:762-767` liest nur
ein Legacy-Feld aus älteren Dateien).

**Suchmechanik** (`docs/CALIBRATION.md:37-45, 75-92, 122-129`, `src/calibrate.rs`): deterministischer Sweep
(„a deterministic low-discrepancy coarse sweep over the joint knob space", `src/calibrate.rs:8`, plus
Multi-Start-Koordinatenabstieg, `src/calibrate.rs:146-148`). Defaults: `--samples 24`, `--reps 3`, `--seed 1`,
`coarse = samples/3` (max 8), `patience 2` (`src/calibrate.rs:155`, `src/main.rs:2811`).
**Score = gewichtetes geometrisches Mittel** der Verhältnisse gegen die eigene Baseline, Standard gewichtet
**0.5 Prefill / 0.5 Decode** (`src/calibrate.rs:85-105` `Objective`, `Objective::balanced()`;
`score = sqrt((prefill/baseline_prefill) · (decode/baseline_decode))`, `docs/CALIBRATION.md:37-45`), Verhältnisse
geclamped auf `[1e-3, 1e3]`, mehrere Prompt-Tiefen gleich gewichtet, TTFT bewusst kein eigenes Signal.
Commit `57fd0b3` (25.11.2026) setzte die Regel, die der Nutzer zitierte: `pub const MIN_GAIN: f64 = 1.02;`
(`src/calibrate.rs:205`) — die Baseline geht mit Score `aggregat × 1.02` in die Suche
(`src/calibrate.rs:221-228`), ein Kandidat muss die heutigen Defaults also um >2 % schlagen (etwa die Streuung eines
Bench-Laufs), und „a candidate that runs the same computation no longer wins by noise". Zusätzlich schreibt der
Caller nichts, wenn `best.score < 1.0` (`src/main.rs:2813-2816`).

---

## 7. Ehrlichkeit: wo es langsamer ist und was scheitert

Die Doku ist ungewöhnlich offen; das ist ein Plus für uns als Vergleichsquelle.

- **Gemma 4**: Decode zahlt einen Host-Roundtrip pro Matrixgruppe pro Layer; „no llama.cpp run was made on this
  machine; the report in **issue #81** has llama.cpp well ahead on an RTX 4070 SUPER" (`docs/MODELS.md:73`, Zahlen
  Tabelle `docs/MODELS.md:66-69`). Kein BENCHMARKS-Eintrag für Gemma 4.
- **Qwen3.8-Flash-Next IQ2_XS**: nur **18 %** der Experten passen ins VRAM, mit 32 GB RAM wird der Rest teils von
  der Platte gelesen; 22 / 20 tok/s (`docs/MODELS.md:43`).
- **Vulkan ist langsamer als CUDA** auf jeder gemessenen Karte (`docs/SUPPORTED_GPUS.md:13`).
- **Nicht unterstützte Karten** (`docs/SUPPORTED_GPUS.md:35-39`): Intel Arc (Vulkan-Treiber ohne `shaderFloat64`),
  NVIDIA Pascal und älter im CUDA-Backend (keine Tensor-Cores), GPUs ohne Vulkan 1.3 oder ohne Subgroup 32/64.
  **Keine einzige 4-GB-Karte ist in der Getestet-Tabelle.**
- **V100**: vor dem `gemmi_dp`-Fix endete jeder chunked Prefill auf Vulkan mit `Xid 13
  SKEDCHECK18_L1_CONFIG_TOO_SMALL` und verlorenem Gerät (`docs/V100-results.md:41-42`); „sm_80 `mma` and `cp.async`
  do not exist on sm_70" (`docs/V100-results.md:43-44`). Parity-Messung gegen llama.cpp: Strata Vulkan 625/640 =
  97,66 %, **unter der 634/640-Latte** — als Abweichung dokumentiert (`docs/baseline.md:54-56`).
- **Datacenter**: parallele Vulkan-Tests können in `vkDestroyDevice` hängen, `--test-threads=1` nötig
  (`docs/datacenter-nvidia-results.md`, Abschnitt „2026-11-10 — parallel tests can hang in vkDestroydevice").
- **`--kv q8` kostet**: „halves the KV cache (345 instead of 650 MB at 32K) at about **6 % slower 32K decode and
  14 % slower 32K prefill**" (`docs/USAGE.md:133`).
- **MTP ist nicht immer ein Gewinn**: „on most tokens `--mtp 1` decodes **slower** than no drafts"
  (`docs/USAGE.md:80`); die Kalibrierung darf `mtp 0` schreiben.
- **Split ist PCIe-blind**: „The split by free VRAM does not know which card is faster or which sits on a slow PCIe
  link (x1 riser, x4 slot)" (`docs/USAGE.md:244`).
- **Kolibri**: Datei größer als RAM+VRAM der Referenzmaschine, erste Anfrage nach Start langsamer; Vulkan nur auf der
  3060 getestet; greedy, keine Stop-Strings (`docs/MODELS.md`, Kolibri-Caveats).
- **Trellis-Lücke**: Gyro-L (TQP5-TQP7, PTQ1_0) „is not supported yet" (`docs/MODELS.md:54`).
- **Doku-Lücke**: `docs/V100-results.md:44` verweist auf `docs/ROADMAP.md` — die Datei existiert nicht.
- **llama.cpp-Baseline** (`docs/baseline.md`): auf der 3060 passt Qwen3.6-35B-A3B Q2_K_XL nur mit `--n-cpu-moe ≥ 10`;
  6/8/9 GB „does not fit"; llama.cpp-MTP crasht bei n=10/12 und ist bei n=14 langsamer als ohne MTP.

---

## 8. Fazit

### (a) Lizenz-Verdict für LAN
**Nutzung ja, Code-Übernahme nein.** Interner Betrieb, Benchmarking, Studium und interne Modifikation sind durch
§1 ausdrücklich gedeckt (auch kommerziell). Verkauf/Vermietung/zugangsgebühren für die Engine selbst sind gesperrt
(§2) — für unser LAN irrelevant. Kein Copyleft auf unsere Engine: §3 bindet nur distribuierte Kopien oder
**erhebliche Teile von RustingStrata**. Konsequenz für uns: **Ideen dürfen wir übernehmen, Code nicht** — eine
portierte Funktion wäre eine modifizierte „substantial portion" und müsste unter RustingStrata License 1.0 mit
Trefilov-Nennung und Modifikationsbeschreibung weitergegeben werden. Sauberer Weg: clean-room in eigenem C++.
Falls wir RustingStrata direkt laufen lassen (z. B. Bench auf 8gb), gehört in unsere Doku der Satz
„Uses RustingStrata by Vasyl Trefilov." (§3). Nebenbedingung: TQK6/TQK7 kommen aus agentionai's llama.cpp-Fork und
behalten deren Lizenz (§7).

### (b) Übertragbare Ideen (mit Belegen)
1. **Decode-Routing und Prefill-Routing getrennt zählen** — `src/expert_cache.rs:38-41` + `record_prompt` (Zeile 225),
   Issue #44.
2. **Zwei Halbwertszeiten (0.95 kurz / 0.999 lang)** — `src/expert_cache.rs:11-12`, Begründung `:34-37`.
3. **Adapt-Kosten deckeln: alle 8 Tokens, max 64 Swaps** — `src/gpu_model.rs:1127-1128`.
4. **Ein Slot = gate+up+down contiguous, Pooling nach Bytegröße** — `src/expert_cache.rs:14-33`.
5. **Profil pro Layer überschreiben; vollresidente Läufe überschreiben nichts** — `src/expert_cache.rs:303-311` +
   Tests 370/394.
6. **Schreibschwelle 2 % über den aktuellen Defaults** — `src/calibrate.rs:205` (Commit `57fd0b3`); formalisiert
   unsere „nur wenn schneller"-Umrollregel.
7. Bonus: **cubin-Disk-Cache pro GPU-Arch + Toolkit-Tag** (`src/cuda/mod.rs:392-409, 382`) und **`moe_gemv` mit
   direkter ids-Liste** (`src/cuda/kernels.cu:897, 943`) — kein Gather-Schritt vor dem Experten-Matvec.

### (c) Alternative für 8gb / klapp?
- **8gb (RTX 3060 12 GB): interessant als Referenz, nicht als Ersatz.** RustingStrata ist dort die
  Referenzmaschine der Autoren, die volle Test-Suite läuft (`docs/SUPPORTED_GPUS.md:12`). Gegen unsere Engine
  gemessen (Qwen3.6-35B-A3B UD-Q3_K_M, `docs/BENCHMARKS.md:77-80`): ohne MTP und im Prefill **schneller**
  (83.0 vs 79.2 decode; 2088 vs 1780 prefill), **mit MTP langsamer** (108.0 vs 113.3) — unsere MTP-Überlegenheit
  ist also extern belegt, nicht nur behauptet. Beim Inkling 2 Mini (UD-IQ2_XXS, 32k) liegt RustingStrata mit 34,5
  t/s praktisch auf unserer Messung von 35,4 t/s. Ein Testlauf auf 8gb lohnt als Meßlatte (unsere GSQ/TQ-Dateien
  werden nativ gelesen), aber ein Wechsel bedeutet Verzicht auf Split4, `--tail-skip`, pcie-frac-Anteile und unsere
  MTP-Route für Qwen3.8-Flash-Next — RustingStrata kann letzteres ausdrücklich nicht
  (`docs/BENCHMARKS.md:112`).
- **klapp (RTX A2000 Laptop 4 GB): nein.** Das Experten-Budget ist per Definition „freie VRAM − Margin"
  (`src/gpu_model.rs:1086-1096`); ohne Slots läuft alles über CPU-Matvecs durch den **OS-Page-Cache**
  (`src/weights.rs:297-304`), und RustingStrata hat **keinen Pinned-Host-RAM-Modus** — auf einem 4-GB-Laptop mit
  knappem RAM ist genau das der schlechtere Weg. Außerdem ist keine 4-GB-Karte in `docs/SUPPORTED_GPUS.md` getestet,
  und `docs/baseline.md:11` zeigt, dass auf der 3060 schon 6-9 GB nicht reichen.

### (d) Was es NICHT kann
- **Kein Expert-Split über mehrere Karten.** Nur Layer-Split `--device 0,1` mit `--split 30,70`
  (`src/main.rs:156-163, 521-529`), und die automatische Aufteilung ist PCIe-blind (`docs/USAGE.md:244`). Unser
  Split4 (Experten über 4 Karten) hat kein Gegenstück → für 2gb (4× A4000) wäre nur ein flacher Layer-Split möglich.
- **Vision nur teilweise.** Gemma 4 `gemma4v`/`gemma4uv` funktioniert (gegen `llama-mtmd-debug -p encode` verifiziert,
  `docs/VISION.md:8-16`); **GLM-4V und DeepSeek-OCR sind abgelehnt** („have no matching text forward in this repo and
  stay rejected", `docs/VISION.md:16-17`), DeepSeek V4.1-Flash und GLM-5.3 sind text-only upstream, Audio-Projektoren
  out of scope (`docs/VISION.md:28-30`).
- **Kein pcie-frac / kein Tail-Skip / keine Experten-Slot-Kalibrierung** (siehe Punkt 6).
- **Kein Pinned-Host-RAM** für Experten; Eviction folgt dem OS.
- **Greedy als Standard**, Sampler off by default und `tool_choice: "required"` erzwingt keinen Call
  (`docs/USAGE.md:198, 211`).
- **Architektur-Lücken**: kein llama/mistral/phi-Loader; Gyro-L (TQP5-TQP7, PTQ1_0) unsupported
  (`docs/MODELS.md:54`); Own-Arch-Modelle (Gemma4, DeepSeek, GLM, Hy4, Kolibri) laufen **nur** in
  chat/generate/bench/serve, nicht in den anderen Werkzeugen (`src/config.rs:271`), und DeepSeek/GLM/Hy4/Kolibri
  sind dort **greedy only** (`docs/MODELS.md:19-22`).
- **Doku/Reife**: `docs/ROADMAP.md` wird referenziert, fehlt aber; V100-Parity liegt dokumentiert unter der eigenen
  99 %-Latte.

**Kurzemfehlung:** Clone als Lesestoff behalten (Ideengeber für Expert-Cache-Adaptation und Kalibrierungs-Disziplin),
einmal `cargo build --release` + `bench` auf 8gb als Meßlatte gegen unsere Engine fahren, **keinen Code übernehmen**.

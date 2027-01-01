> **Mini-Strata Fork.** Diese Variante bringt Strata auf 4-GB-Grafikkarten:
> Qwen3.6-35B-A3B (MoE, 35 Mrd.) mit Experten im Arbeitsspeicher — gemessen 35–38 Token/s
> Decode (q4_0 mit MTP2) auf einer RTX A2000 Laptop 4 GB. Alles dazu: [MINI.md](MINI.md) ·
> Ablauf: [LESEN.md](LESEN.md).
> Basis ist Upstream [Niko1221/Strata](https://github.com/Niko1221/Strata) v0.2.48
> (Engine 0.1.100, MIT). Das Setup-Menü trägt acht Familien: 2-Bit-Expertenunterstützung
> für den q36-Pfad (Qwen3.6-35B-A3B), MiniCPM5 als native Engine-Quellinstallation
> neben der llama.cpp-Engine ([docs/MINICPM5_NATIVE.md](docs/MINICPM5_NATIVE.md)),
> **Nanbeige4.3-3B** (3B-looped-Modell auf der llama.cpp-Engine, optionaler DFlash2-Drafter,
> ab 4 GB VRAM), **Bienenelfe-Mini** (llama.cpp-Engine auf dem festen Basis-Ref dieser
> Auslieferung — dieselbe Version baut denselben llama.cpp; Tagesfrische per
> `STRATA_LLAMA_LIVE=master`; Modell-Tabelle und Selbstheilungs-Check:
> [docs/LLAMA_LANE.md](docs/LLAMA_LANE.md); Q4_K_M/Q6_K,
> **FREI-Q4_K_M** — unsere unzensierte Variante,
> [HF](https://huggingface.co/keinebenutzer/Bienenelfe-Mini-FREI) — und **Abliterated-Q4_K_M** —
> freigeschalte Community-Variante (onemunanoyo, Apache 2.0),
> [HF](https://huggingface.co/onemunanoyo/Bienenelfe-Mini-Abliterated-GGUF), ab 4 GB VRAM), **Cascade-3-30B-A3B** (`cascade3`, NVIDIA Nemotron-Labs-Cascade-3 auf der llama.cpp-Engine — die 128 Experten pro Layer streamen aus dem Arbeitsspeicher, pinned sind netprojects' LayerFit-2-Bit-Bauten mit GPTQ-Rundung, Q2_0_M/Q2_0, ab 4 GB VRAM), **North-Mini-Code-1.0** (`northmini`, Cohere Coding-MoE auf der llama.cpp-Engine — die 128 Experten pro Layer streamen aus dem Arbeitsspeicher, der GPU-Expert-Cache hält die heißen auf der Karte, pinned sind unsloth's UD-Bauten Q2_K_XL/IQ4_XS (Apache 2.0), ab 4 GB VRAM) und **Qwen4-MINI** — unser eigenes Quant von Qwen4-35B-A3B (Experten IQ2_XXS,
> 2,75 bpw), Standard-Auswahl im Qwen4-Setup, gemessen bis 115 Token/s auf 4-GB-Laptop-GPU
> ([README-Modelle](#models), [HF](https://huggingface.co/keinebenutzer/Qwen4-35B-A3B-MINI-IQ2_XXS)) —
> dazu **Inkling-2-Mini** mit unserem Eigenquant **Inkling-MINI IQ2_XXS** (9,9 GB,
> Small-Card-Empfehlung unter 11 GB VRAM, gemessen ~16 Token/s auf 4-GB-Laptop-GPU,
> [HF](https://huggingface.co/keinebenutzer/Inkling-2-Mini-MINI-IQ2_XXS)).
> Ornith, Hy4-Flash, Ling-3.2-Air, NemoChonk-Nano-95B-A7B, Muse-Glimmer 1.5 30B und die
> Flash-Next-Familien sind ebenfalls im Baum enthalten — nicht im Menü, aber über `--family` installierbar.
>
> Für die Auslieferung v0.2.48.4 ist der llama.cpp-Lane-Pin `f1abd29bce8675f9c57a8d970e8a520b37f87b2a` — die llama.cpp-Release **v1.3.0** (Build b13865, 31.12.2026), 62 Commits vor dem bisherigen Pin `08a6a337…` (b13803).

> **Engine-Bau: der CUDA-Compiler muss gefunden werden.** Dieser Fork baut die Engine selbst (nur sein Code
> nimmt die 2-Bit-Experten). `setup.sh` sucht `nvcc` an vier Stellen: PATH, `$CUDA_HOME`/`$CUDA_PATH`,
> `/usr/local/cuda*` und `/opt/cuda*`. Ein aus dem Tarball ausgepacktes Toolkit — etwa `~/cuda-12.8/cuda-12.8` —
> liegt daneben und wird nicht gefunden; es muss genannt werden:
> `CUDA_HOME=$HOME/cuda-12.8/cuda-12.8 ./setup.sh --family qwen36 --model UD-IQ2_XXS --yes`
> (oder der einzelne Compiler: `STRATA_NVCC=/pfad/zu/nvcc`).
> **CUDA 13.0 ist nur für RTX 50 (sm_120) Pflicht** — für alle anderen Karten, auch sm_86, genügt CUDA ≥ 12.0
> (nvcc 13.2.0/13.2.1 kompiliert die Kernel für sm_120 falsch, [Troubleshooting](docs/TROUBLESHOOTING.md)).
> Meldet die Routine „no CUDA Toolkit found" und findet `apt` kein `cuda-toolkit-13-0`, ist meist NVIDIAs
> apt-Quelle deaktiviert (`/etc/apt/sources.list.d/cuda-*.list.distUpgrade` nach einem Dist-Upgrade):
> das vorhandene Toolkit per `CUDA_HOME` zu nennen ist dann der kürzere Weg.

## VRAM sparen über Umgebungsvariablen (q36-Pfad)

Diese Variablen setzt man **vor dem Start** des Modells (gleiche Shell oder im Startskript).
Sie sind abgestuft: erst `LOW_VRAM`, dann `ATT_SCORE_MIB` enger, dann `SPLIT_PREFILL_ATT` —
jede Stufe spart mehr, kostet aber Prompt-Durchsatz. Die Zeile `V3 ... MiB` im Startprotokoll
zeigt, was jede Stufe gebracht hat.  Das Setup schreibt die Stufen für die 2-Bit-Größe auf Karten
bis 6,5 GB inzwischen selbst in die Start-Config (`"env"`): `LOW_VRAM` immer, `SPLIT_PREFILL_ATT`
ab 64K — deshalb startet dort auch `--max-context 65536` neben dem DFlash2-Drafter.  Eigene
`env`-Einträge in der Config bleiben bei einem erneuten Setup erhalten.

| Variable | Wert | Wirkung |
|---|---|---|
| `STRATA_Q36_LOW_VRAM` | `1` | Attention-Puffer auf ihr Minimum schrumpfen (mindestens ein Query über alle Köpfe passt in den vollen Kontext) |
| `STRATA_Q36_ATT_SCORE_MIB` | 1–384 | Attention-Scores + Wahrscheinlichkeiten exakt diese Größe in MiB statt 256 |
| `STRATA_Q36_SPLIT_PREFILL_ATT` | `1` | Prompt-Attention ganz über split-K; die GEMM-Attention-Puffer (Scores, K/V-FP16-Kopien) werden gar nicht erst angelegt — größte Ersparnis |
| `STRATA_Q36_SPLIT_ATT_ROWS` | 1–64 | Query-Tokens pro split-K-Batch (kleiner = kleinere Teilpuffer, Standard 64) |
| `STRATA_Q36_HEADROOM_MIB` | MiB-Zahl | Reserve für Tabellen/Streams/Allocator selbst setzen statt 96 (192 mit Peer-Karte) |
| `STRATA_Q36_VRAM_TRACE` | `1` | meldet freien VRAM vor und nach der Experten-Zuteilung — zum Kalibrieren der anderen Stufen |
| `STRATA_Q8_PACKED` | `0` | Q8-Gewichtskopien deaktivieren — spart Speicher für die Gewichte |
| `STRATA_Q36_PLACE_DEBUG` | `1` | protokolliert die Expertenplatzierung (Diagnose) |
| `STRATA_Q36_NO_MMQ` | `1` | MMQ-Kernel deaktivieren (Verhalten/Vergleichstests) |
| `STRATA_Q36_KEEP_STAGING` | `1` | Experten-Staging-Puffer erzwingen, kein CPU-Pool-Fallback — auf 4 GB VRAM nicht empfohlen |

Kombination: `SPLIT_PREFILL_ATT=1` verdrängt `ATT_SCORE_MIB` (dann entfallen die Puffer ganz).
`LOW_VRAM` ist die ältere Stufe; die V3-Variablen überschreiben sie unabhängig.

### Mehr frei: GSP-Reserve der GPU zurückholen (`tools/NVIDIA-speicher_fresser.sh`)

Der NVIDIA-Treiber hält auf vielen GPUs (ab Turing) einen Teil des VRAM als GSP-Firmware-Arbeitsspeicher
reserviert — auf 4-GB-Karten fehlt dieser Betrag für KV-Cache und Puffer. Das Skript misst die Reserve
pro GPU (Schwelle: 200 MiB) und schreibt — nur bei freigegebener Architektur (Turing/Ampere/Ada) und
NVIDIA-Kernelmodul — `options nvidia NVreg_EnableGpuFirmware=0` nach `/etc/modprobe.d/nvidia-gsp.conf`
und aktualisiert das Initramfs. Es fragt vor jeder Änderung, überschreibt keine bestehende Konfiguration,
führt **keinen** Neustart aus und wirkt erst nach einem manuellen Neustart. Aufruf:
`bash tools/NVIDIA-speicher_fresser.sh`


<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="app/host/public/brand/strata-lockup-dark.svg">
    <img src="app/host/public/brand/strata-lockup-light.svg" alt="Strata" width="340">
  </picture>
</p>

<h3 align="center">Run powerful AI on your own computer.</h3>
<p align="center">Chat, code and work with images, locally.</p>

<p align="center">
  <a href="#models">Models</a> · <a href="#install"><b>Install</b></a> ·
  <a href="#hardware">Hardware</a> · <a href="#tools">Tools</a> ·
  <a href="#help">Help</a> · <a href="#support-strata">Support</a>
</p>

<p align="center">
  <a href="https://github.com/Niko1221/Strata/releases/latest"><img src="https://img.shields.io/github/v/release/Niko1221/Strata?label=download&color=0ab887" alt="Download Strata"></a>
  <a href="LICENSE"><img src="https://img.shields.io/github/license/Niko1221/Strata" alt="MIT license"></a>
  <a href="https://github.com/sponsors/Niko1221"><img src="https://img.shields.io/badge/Sponsor-EA4AAA?logo=githubsponsors&logoColor=fff" alt="Sponsor Strata on GitHub Sponsors"></a>
  <a href="https://buymeacoffee.com/strataengine"><img src="https://img.shields.io/badge/Buy_me_a_coffee-FFDD00?logo=buymeacoffee&logoColor=000" alt="Support Strata on Buy Me a Coffee"></a>
</p>

<p align="center"><sub><b>English</b> · <a href="docs/lang/README.zh-CN.md">简体中文</a> · <a href="docs/lang/README.ja.md">日本語</a> · <a href="docs/lang/README.de.md">Deutsch</a> · <a href="docs/lang/README.fr.md">Français</a> · <a href="docs/lang/README.es.md">Español</a> · <a href="docs/lang/README.pt-BR.md">Português</a> · <a href="docs/lang/README.pl.md">Polski</a></sub></p>

**Free, open source, and yours to run.** Use Strata on your desktop or with your favorite coding tools. No account needed.

## Models

<details>
<summary><img src="docs/media/models/qwen.svg" width="22" alt="" align="middle"> &nbsp;<b>Qwen4-35B-A3B</b></summary>

| Provider | Choices |
| --- | --- |
| **Strata** | Compact (11.49 GB · 12 GiB card), Balanced (22.64 GB · 24 GiB card), Ultra (28.08 GB · 32 GiB card) |
| **ISTA-DASLab · GSQ-RCO (recommended GGUF)** | Q3\_K\_XXS (14.46 GB), Q3\_K (16.61 GB), Q3\_K\_XL (18.77 GB), Q4\_K\_S (20.92 GB), plus IQ2\_S, Q2\_K\_XL, IQ3\_XXS, IQ3\_S |
| **Unsloth · Dynamic v3.5 (and v2)** | UD-IQ2\_XS, UD-Q2\_K\_XL, UD-IQ3\_XXS, UD-IQ4\_XS, UD-Q4\_K\_M, UD-Q4\_K\_XL, UD-Q5\_K\_XL, UD-Q6\_K\_XL, UD-Q8\_K\_XL (dual v3.5 + v2), plus extended UD/Q8 catalog |

Built-in companions: **MTP / DFlash-2 drafter** (on by default), **Vision** (dynamic elastic GPU vision across all VRAM sizes), and optional **Loop (2 steps)** adapter.

Every pack starts on a 6 GiB graphics card or a 16 GiB Mac, supports automatic 2-GPU Tensor Parallelism (`TP=2`) on matched NVIDIA cards, and runs faster with more memory.

[Strata packs on Hugging Face](https://huggingface.co/strata-engine/Qwen4-35B-A3B-Strata) · [ISTA-DASLab GSQ-RCO GGUF](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF) · [Unsloth GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) · [Model guide](docs/QWEN4_35B.md)

</details>

<details>
<summary><img src="docs/media/models/mistral.svg" width="22" alt="" align="middle"> &nbsp;<b>Mistral 5 NemoChonk Nano</b></summary>

| Provider | Choices |
| --- | --- |
| **ISTA-DASLab · GSQ-RCO (recommended GGUF)** | IQ2\_XXS (26.21 GiB), IQ2\_XS (28.95 GiB), IQ2\_S (31.71 GiB), IQ3\_XXS (34.47 GiB), IQ3\_S (37.22 GiB) |
| **Strata** | Ultra (47.22 GiB · full 4.25-bit MXFP4), Compact (35.53 GiB), plus Kujirachan CHiPS-Abliterated Ultra & Compact |
| **Community GGUF / Safetensors** | Unsloth UD-Q4\_K\_XL (49.72 GiB native MXFP4, streams on 24 GB Macs), Q4\_K\_M, MXFP4\_MOE, Q8\_0, official BF16 + MXFP4 |

Optional sidecars: **DMTP-5 drafter** (1.00 GiB, on by default on supported GPUs) and **Pixtral Vision** (1.62 GiB, native GPU on NVIDIA, AMD, and Apple Silicon).

Starts on an 8 GiB graphics card with RAM or SSD overflow, supports automatic 2-GPU Tensor Parallelism (`TP=2`), continuous text batching (`--parallel 1..4` on CUDA), and up to 1M context.

[ISTA-DASLab GSQ-RCO GGUF](https://huggingface.co/ISTA-DASLab/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF) · [Strata packs on Hugging Face](https://huggingface.co/strata-engine/NemoChonk-Nano-95B-A7B-Preview-Strata) · [Engine guide](docs/NEMOCHONK.md)

</details>

<details>
<summary><img src="docs/media/models/qwen.svg" width="22" alt="" align="middle"> &nbsp;<b>Qwen4-35B-A3B</b></summary>

| Pack | Size | Made for |
| --- | --- | --- |
| **Strata Compact** | 11.49 GB | 12 GiB graphics card |
| **Strata Balanced** | 22.64 GB | 24 GiB graphics card |
| **Strata Ultra** | 28.08 GB | 32 GiB graphics card |

**ISTA-DASLab GSQ-RCO (recommended GGUF):** Q3_K_XXS (16.4 GB), Q3_K (18.4 GB), Q3_K_XL (20.1 GB), Q4_K_S (22.0 GB), plus IQ2_S, Q2_K_XL, IQ3_XXS, IQ3_S.

**Unsloth:** UD-Q4_K_XL, UD-IQ4_XS, UD-IQ3_XXS (plus full Unsloth UD/Q8 catalog).

Every pack starts on a 6 GiB graphics card or a Mac with 16 GiB, and runs faster with more memory.

**Qwen4-MINI — our own quant (fork).** The smallest Qwen4-35B-A3B there is: experts IQ2_XXS,
dense Q4_K, HC/PLE Q8_0 (2.75 bpw). Made for 4 GB cards — measured up to **115 token/s** decode
on a 4 GB laptop GPU (with Loop-Adapter, `--kv int8 --kv-resident 16384`, context 65536). It is
choice **1 (standard)** in the terminal setup's Qwen4 menu. Files on Hugging Face:

```
hf download hf://keinebenutzer/Qwen4-35B-A3B-MINI-IQ2_XXS/Qwen4-35B-A3B-MINI-IQ2_XXS.gguf
hf download hf://keinebenutzer/Qwen4-35B-A3B-MINI-IQ2_XXS/loop_adapter_mlx.safetensors
```

The setup downloads both by itself and wires the Loop-Adapter into the start arguments.

[Strata packs on Hugging Face](https://huggingface.co/strata-engine/Qwen4-35B-A3B-Strata) · [Qwen4-MINI on Hugging Face](https://huggingface.co/keinebenutzer/Qwen4-35B-A3B-MINI-IQ2_XXS) · [Model guide](docs/QWEN4_35B.md)

</details>

<details>
<summary><img src="docs/media/models/qwen.svg" width="22" alt="" align="middle"> &nbsp;<b>Qwen3.8-Flash-Next</b></summary>

| Provider | Choices |
| --- | --- |
| **ISTA-DASLab · recommended** | Q2\_0, IQ2\_XS, IQ3\_XXS, IQ3\_S. [Coder: IQ1\_M](docs/MODELS.md#coder) for coding. |
| **Unsloth** | UD-IQ4\_XS, UD-Q4\_K\_XL, UD-Q5\_K\_XL, UD-Q6\_K\_XL, Q8\_0 |
| **Gyro · agentionai** | [Gyro-S, Gyro-M](https://huggingface.co/agentionai/Qwen3.8-Flash-Next-Gyro-GGUF). Lower memory use but slower. |
| **Other options** | [Swift 1.5](docs/MODELS.md#swift-15), [NVFP4](docs/NVFP4.md), [OrcaRouter](docs/ORCA.md) |

[Compare sizes, memory needs and compatibility](docs/MODELS.md).

</details>

<details>
<summary><img src="docs/media/models/qwen.svg" width="22" alt="" align="middle"> &nbsp;<b>Qwen3.6-35B-A3B · Ornith-1.5-35B-A3B</b></summary>

**Unsloth:** UD-Q4_K_XL, UD-Q6_K_XL, Q8_0. These are the currently documented packs for this model.

**Ornith AI (MIT):** Q4_K_M, Q5_K_M, Q6_K, Q8_0. The same architecture and engine path as Qwen3.6-35B-A3B. Catalog entry from eSPiYa's patch.

**LoRA (opt-in) — experimental, experience documented rather than promised.** Measured 12/2026 on a 4 GB card with `Qwen3.6-35B-A3B-UD-IQ2_XXS.mq8` and a DFlash2 drafter: the load-time fold runs and takes effect. The engine logs `120 tensor pair(s) folded into the model at load` (30 linear-attention layers × 4 modules), and the same prompt at `temperature 0` comes back with different wording when the adapter is folded in. The fold dequantizes weights, so it costs memory: model residency 1.65 GiB → 2.29 GiB, and **the shipped recipe (65k context + drafter) no longer starts with `--lora` on 4 GB** — the engine stops loudly and names a context that fits (6144 ran at 3737/4096 MiB). No quality claim is made: a test adapter proves the mechanism, not a task gain. Qwen4-35B-A3B is measured separately (12/2026): `--family qwen4-35b-a3b --lora ADAPTER.gguf` compiles the engine with the fold door (the ready-made q4-lite pack predates it), logs `10 tensor pair(s) folded into the model at load`, the same prompt at `temperature 0` answers differently, and the shipped 4 GB recipe still runs (77.9 t/s decode with DFlash2). North Mini remains outside the measurement. [LoRA notes: log lines, fold cost, converter](docs/LORA-MINI.md).

[Model guide and compatibility](docs/QWEN36.md) · [Ornith sizes and setup](docs/MODELS.md#ornith-15-35b-a3b) · [LoRA (opt-in)](docs/LORA-MINI.md) · [What this fork adds over upstream](docs/FORK-GEGEN-UPSTREAM.md)

<summary><img src="docs/media/models/hunyuan.svg" width="22" alt="" align="middle"> &nbsp;<b>Tencent Hy4.1-Flash</b></summary>

| Provider | Choices |
| --- | --- |
| **ISTA-DASLab · GSQ-RCO (recommended GGUF)** | IQ2\_XXS (41.36 GiB), IQ2\_S (50.38 GiB), Q2\_K\_XL (54.88 GiB), Q3\_K\_S (63.95 GiB) + shared BF16 (118.0 GiB) or compact IQ4\_NL (33.19 GiB) Engram |
| **AngelSlim GGUF** | IQ2\_CH (58.43 GiB), IQ2\_AH (66.72 GiB), Q4\_K\_M (97.78 GiB) + shared FP8 Engram (59.01 GiB) |
| **Xylolabs GGUF** | IQ2\_M (52.40 GiB), IQ3\_XXS (60.43 GiB), IQ3\_S (67.28 GiB), IQ4\_XS (80.97 GiB) + shared IQ4\_NL Engram (33.19 GiB) |
| **Legacy Hy4.0 `.strata`** | Local SQ-64, SQ-96, SQ-128 packs remain supported |

Built-in companions: **DFly2.1 drafter** (`Q8_0`, on by default) and **Vision** (`mmproj-Q8_0`, 748 MiB). Runs across NVIDIA, AMD, Intel Arc, and Apple Silicon with up to 1M context.

[ISTA-DASLab GSQ-RCO GGUF](https://huggingface.co/ISTA-DASLab/Hy4.1-flash-GSQ-RCO-GGUF) · [AngelSlim GGUF](https://huggingface.co/AngelSlim/Hy4.1-flash-GGUF) · [Xylolabs GGUF](https://huggingface.co/Xylolabs/Hy4.1-flash-GGUF)

</details>

<details>
<summary><b>Nanbeige4.3-3B (fork)</b></summary>

**Nanbeige:** Q4_K_M — the coding choice. **Community quants (ngquocvinh):** IQ3_XXS, Q3_K_M, IQ3_S — fast, but not for coding (measured 12/2026: nice-looking code, full of errors). The setup runs this model on the llama.cpp engine with an optional DFlash2 drafter; the context defaults to 64k. Measured on a 4 GB laptop GPU: 51–102 token/s decode with DFlash2 (IQ3_S). Language profile (user test 12/2026): English creative and text work is good with both quants, German is not usable.

[Nanbeige GGUFs on Hugging Face](https://huggingface.co/Nanbeige/Nanbeige4.3-3B-GGUF) · [community Q3 quants](https://huggingface.co/ngquocvinh/Nanbeige4.3-3B-GGUF) · [DFlash2 drafter GGUF](https://huggingface.co/aj9o9/Nanbeige4.3-3B-Dflash2-GGUF)

<summary><img src="docs/media/models/deepseek.svg" width="22" alt="" align="middle"> &nbsp;<b>DeepSeek-V4.1-Flash-1214</b></summary>

| Provider | Choices |
| --- | --- |
| **ISTA-DASLab · GSQ-RCO** | IQ1\_S (1.50 bpw, 96.71 GiB), IQ1\_M (1.75 bpw, 112.73 GiB), IQ2\_XXS (2.00 bpw, 129.27 GiB) |

Built-in companions: **DSpark-3 MoE drafter** (7.92 GiB, adaptive on by default), **Engram table** (IQ4\_NL GGUF 103.0 GiB, Q8\_0 GGUF, or official 1214 MXFP8 safetensors 189.1 GiB), and **Vision** (`mmproj-Q8_0` 0.48 GiB / `mmproj-BF16` 0.91 GiB).

Runs directly from GGUF on **12 GiB+ graphics cards** across NVIDIA, AMD, Intel Arc (Windows), and Apple Silicon with automatic RAM overflow and a hot-expert VRAM pool.

[DeepSeek-V4.1-Flash-1214 model card](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) · [ISTA-DASLab GSQ-RCO GGUF](https://huggingface.co/ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF) · [Model guide](docs/DEEPSEEK41.md)

</details>

<details>
<summary><img src="docs/media/models/meta.svg" width="22" alt="" align="middle"> &nbsp;<b>Meta Muse-Glimmer 1.5 30B</b></summary>

| Provider | Choices |
| --- | --- |
| **ISTA-DASLab · recommended** | GSQ-RCO IQ2\_XS (10.23 GiB), IQ2\_S (10.99 GiB), IQ3\_XXS (11.76 GiB), IQ3\_S (12.52 GiB) |
| **Unsloth** | NVFP4 (15.24 GiB), UD-Q4\_K\_XL (14.61 GiB), UD-IQ4\_XS (14.60 GiB), UD-Q5\_K\_XL (20.28 GiB), UD-Q6\_K\_XL (24.44 GiB), Q8\_0 (27.58 GiB), BF16 (51.90 GiB), plus extended UD catalog |
| **Meta** | INT4-Q4\_K (14.61 GiB) |
| **Kujirachan** | CHiPS-Abliterated GSQ-RCO & Unsloth variants |

Built-in sidecars: **DFlash-2 drafter** (1.53 GiB) and **Vision** (`mmproj-Q8_0`, 1.91 GiB).

Fits 11–32 GiB graphics cards across NVIDIA, AMD, Intel Arc, and Apple Silicon, and starts on smaller cards with RAM overflow.

[ISTA-DASLab GSQ-RCO GGUF](https://huggingface.co/ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF) · [Unsloth GGUF](https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF) · [Meta GGUF](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF) · [Model guide](docs/MUSE_GLIMMER.md)

</details>

<details>
<summary><img src="docs/media/models/ling.svg" width="22" alt="" align="middle"> &nbsp;<b>Ling 3.2 Air</b></summary>

| Pack | Size | Made for |
| --- | --- | --- |
| **Strata SQ-96** | 80.88 GiB | 96 GiB+ RAM or 128 GiB unified memory |

Optional sidecars: **MTP drafter** (0.92 GiB) and **Vision** (0.81 GiB).

One pack runs on every supported computer, placing experts on the graphics card, in RAM, or on the SSD as needed.

[Ling-3.2-Air packs on Hugging Face](https://huggingface.co/strata-engine/Ling-3.2-Air-Strata)

</details>

<details>
<summary><picture><source media="(prefers-color-scheme: dark)" srcset="docs/media/models/thinking-machines-white.png"><img src="docs/media/models/thinking-machines.png" height="22" alt="Thinking Machines" align="middle"></picture> &nbsp;<b>Inkling 2 Mini</b></summary>

| Provider | Choices |
| --- | --- |
| **Strata** | SQ-20 (19.37 GB), SQ-15 (14.35 GB), SQ-10 (10.47 GB) |
| **ISTA-DASLab · GSQ-RCO** | IQ3\_S (11.43 GB) |
| **Unsloth** | UD-Q4\_K\_XL (17.63 GB) |
| **Our own quant** | Inkling-MINI (9.89 GB) |

Built-in sidecars: **DFlash-2 drafter** (0.55 GB) and **Vision** (0.64 GB).

SQ-20 is made for a 24 GiB graphics card, SQ-15 for 16 GiB and SQ-10 for 12 GiB. A 4 GiB card is enough to start.

**Inkling-MINI — our own quant (fork).** The smallest Inkling-2-Mini there is: routed experts IQ2_XXS
(gate_up) and IQ4_NL (down), ~2 bpw, 9.9 GB (24.46e9 expert weights, the same as every other build).
Made for 4 GiB cards: below 11 GiB of card memory the setup recommends it (the fork's small-card
build), and Inkling-2-Mini is back in the interactive menu. `--family inkling-2-mini --model
Inkling-MINI` installs it on any machine. Files on Hugging Face:

```
hf download hf://keinebenutzer/Inkling-2-Mini-MINI-IQ2_XXS/Inkling-2-Mini-MINI-IQ2_XXS.gguf
```

[Strata packs on Hugging Face](https://huggingface.co/strata-engine/Inkling-2-Mini-Strata) · [GSQ-RCO GGUF file](https://huggingface.co/ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF) · [Unsloth GGUF files](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF) · [Inkling-MINI on Hugging Face](https://huggingface.co/keinebenutzer/Inkling-2-Mini-MINI-IQ2_XXS)

</details>

<details>
<summary><b>MiniCPM5-15B-A2.5B (fork)</b></summary>

**MiniCPM5:** 15B mixture of experts with 2.5B active (160 experts, top-16 plus one shared). The setup runs it
either on this fork's native engine or on the llama.cpp engine ([native engine guide](docs/MINICPM5_NATIVE.md)).
Sizes: **Q4_K_M** (recommended), **Q8_0** and **MINI-Q3-XXS** (our own 3-bit small-card quant).
Optional **DSpark drafter** (Q4_K_M GGUF for Q4_K_M/Q8_0, the lighter Q2_K GGUF for MINI-Q3-XXS, our own repack).
Measured on a 4 GB laptop GPU: ~34 token/s decode (Q4_K_M with DSpark, ~68 % draft acceptance).

[MiniCPM5 GGUFs on Hugging Face](https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B-GGUF) · [MINI-Q3-XXS + DSpark-Q2_K drafter](https://huggingface.co/keinebenutzer/MiniCPM5-15B-A2.5B) · [DSpark drafter](https://huggingface.co/keinebenutzer/MiniCPM5-15B-A2.5B-DSpark-Q4_K_M.gguf)

</details>

<details>
<summary><b>Bienenelfe-Mini (fork)</b></summary>

**Bienenelfe-Mini:** Aleph-Alpha's 11.9B mixture of experts with 0.65B active (384 experts, top-6 plus one shared,
50 layers, sliding-window attention). It runs on the llama.cpp lane of a pinned base ref — the same version always
builds the same llama.cpp, day-fresh via `STRATA_LLAMA_LIVE=master` ([llama lane guide](docs/LLAMA_LANE.md)).
Sizes: **Q4_K_M** (the coding choice, 19 expert layers fit a 4 GB card), **Q6_K** (the quality pick),
**FREI-Q4_K_M** (our own uncensored Heretic abliteration of this base) and **Abliterated-Q4_K_M** (a community
abliteration by onemunanoyo, Apache 2.0). Measured on a 4 GB laptop GPU: **97 token/s** decode (Q4_K_M) at 64k
context — the sliding-window geometry keeps the KV cache at 371 MiB even there.

[Bienenelfe GGUFs on Hugging Face](https://huggingface.co/Aleph-Alpha/Bienenelfe-Mini-GGUF) · [FREI build on Hugging Face](https://huggingface.co/keinebenutzer/Bienenelfe-Mini-FREI) · [Abliterated build on Hugging Face](https://huggingface.co/onemunanoyo/Bienenelfe-Mini-Abliterated-GGUF)

</details>

<details>
<summary><b>Cascade-3-30B-A3B (fork)</b></summary>

**Cascade-3:** NVIDIA's 30B mixture of experts with ~3B active (52 layers: 23 Mamba-2 + 23 MoE with 128 experts,
6 routed plus one shared, + 6 attention; 1M trained context). It runs on the llama.cpp engine; the experts stream
from system RAM, the last four expert layers ride the 4 GB card (`--n-cpu-moe 48`). Pinned are **netprojects'
LayerFit builds** — GPTQ rounding plus scale refit: **Q2_0_M** (half of each expert kept in IQ4_NL, KL 0.075
against BF16, the quality pick) and **Q2_0** (KL 0.156, the smaller file). Plain llama-quantize 2-bit on this
geometry is unusable (KL ~0.83) — the recipe, not the size, decides. Measured on a 4 GB laptop GPU: **39.9
token/s** decode, 3.0 GiB VRAM at 64k context. Thinking is capped by default (`--reasoning-budget 1024`, effort low).

[Cascade-3 LayerFit GGUFs on Hugging Face](https://huggingface.co/netprojects/Nemotron-Labs-Cascade-3-30B-A3B-GGUF)

</details>

<details>
<summary><b>North-Mini-Code-1.0 (fork)</b></summary>

**North-Mini:** Cohere's 30B coding mixture of experts with ~3B active (49 levels: 1 dense + 48 MoE levels with
128 experts, 8 routed; sliding-window attention 4096 in a 1-in-4 pattern, so only 13 levels pay for the context).
It runs on the llama.cpp engine; the experts stream from system RAM (`--cpu-moe`) and the GPU expert cache keeps
the hot ones on the card. Pinned are **unsloth's UD builds**: **Q2_K_XL** (the 4 GB pick, 10.5 GB file) and
**IQ4_XS** (the quality pick, 15.2 GB file, Apache 2.0). Measured on a 4 GB laptop GPU: ~**40 token/s** decode,
3.9 GiB VRAM at 64k context. No drafter is wired: no DFlash2/DSpark is published for this architecture and its
GGUFs carry no MTP tensors.

[North-Mini GGUFs on Hugging Face](https://huggingface.co/unsloth/North-Mini-Code-1.0-GGUF)

</details>

<a id="moe-ssd-cache"></a>

### SSD expert residency (`--moe-ssd-cache`, llama.cpp lane)

MoE families on the llama.cpp lane (`northmini`, `minicpm5`, `nanbeige`, `bienenelfe`, `cascade3`) can
serve model files **bigger than this PC's RAM**: the vendored [moe-cache](https://github.com/IbrahimSiddiqui007/moe-cache)
plugin (MIT, pinned under `terminal/tools/moe_cache_plugin/`, built against the pinned llama.cpp headers)
keeps the experts the model actually routes to in RAM and streams the rest straight from disk. Setup
probes how the plugin enters the pack and writes a `moe_ssd_cache` block into the family config; serve
hands it to the engine and the wrapper preloads it onto the `llama-server` process only. It pays off
when the model file is bigger than the machine's RAM — where the file fits, plain `--cpu-moe` stays the
faster plan. The plugin's documented CUDA first-token divergence is carried fixed in our tree: the
upstream fix `c012f1dd` (split-block expert sum on the GPU) lives on no release tag, so we vendor it
as patch `ss1` on top of v0.3.10.6 (`terminal/tools/moe_cache_plugin/PATCHES.md`); `MOE_CACHE_GPU_SUM=0`
remains the documented workaround for unpatched builds. The cache switches on only with a budget: setup
writes `size_gib` into the block (default 60% of physical RAM, override `--moe-ssd-cache-gib`), serve
hands it to the wrapper, the wrapper joins it with the model file — a config written before v0.2.44.4
carries no budget and serve says so loudly (rerun setup). Measured on a 4 GB card / 30 GB RAM machine:
Qwen3-Next-80B-A3B IQ4_XS (42.6 GB file) decoded 18.9 t/s cold, 25.7 t/s warm.

<a id="the-other-sizes"></a>

Not sure what fits? [Choose a model for your computer](docs/MODELS.md#pick-by-memory).

## Install

> [!IMPORTANT]
> **Official Download Sources Only:** Strata has **no standalone download website**. Download Strata only from:
> - **GitHub Releases:** [github.com/Niko1221/Strata/releases](https://github.com/Niko1221/Strata/releases/latest)
> - **Windows WinGet:** `winget install Niko1221.Strata`
> - **Docker (GHCR):** `ghcr.io/niko1221/strata`
> - **Model weights:** Official [huggingface.co/strata-engine](https://huggingface.co/strata-engine) and SHA-256-pinned repositories linked above (plus ModelScope mirrors verified by Strata's built-in checksums)
>
> Third-party lookalike websites using Strata's name (such as `strata-ai[.]net`) are **not affiliated with Strata** and have been reported distributing malware. Never run shell or PowerShell commands from untrusted websites or unknown tracker comments.

<a id="option-a-the-strata-app"></a>

### Desktop app

**[Download Strata for Windows, Linux or Mac →](https://github.com/Niko1221/Strata/releases/latest)**

Install the app, choose a model, and start chatting. There is one installer for each system. On first start the app
downloads the engine for your graphics card. [Help with the installer](docs/INSTALL.md#the-app).

**Windows (WinGet):**

```powershell
winget install Niko1221.Strata
```

<sub>Files: `Strata-0.2.49-windows-x64-setup.exe` · `Strata-0.2.49-linux-x86_64.AppImage` · `Strata-0.2.49-macos-arm64.dmg`</sub>

<p align="center">
  <img src="docs/media/app-chat.png" width="900" alt="Strata desktop app with a chat and live code preview side by side">
  <br><sub>Chat, files and a live preview in one window.</sub>
</p>

<a id="option-b-the-terminal-one-line"></a>

### Terminal app

Prefer the terminal? Install Strata, then run **`strata launch`**.

<details open>
<summary><b>Install commands</b></summary>

**Linux / Mac**

```sh
curl -fsSL --connect-timeout 15 --max-time 120 https://github.com/Niko1221/Strata/releases/latest/download/install.sh -o install.sh && sh install.sh
```

**Windows PowerShell**

```powershell
irm -TimeoutSec 120 https://github.com/Niko1221/Strata/releases/latest/download/install.ps1 | iex
```

On Windows, open a new terminal afterwards. Then:

```sh
strata launch
```

Follow the prompts to download and start a model. [Terminal guide](docs/TERMINAL_LAUNCH.md).

</details>

<p align="center">
  <img src="docs/media/terminal-monitor.png" width="900" alt="Strata terminal app showing model activity, speed, memory and recent requests">
  <br><sub>Watch your model and hardware while it runs.</sub>
</p>

<a id="build-from-source"></a>

[Build from source](docs/SOURCE_INSTALL.md) · [Docker](docs/DOCKER.md) · [Full install guide](docs/INSTALL.md)

<a id="what-you-need"></a>

## Hardware

| Supported hardware | Guide |
| --- | --- |
| **NVIDIA GeForce RTX 20 / 30 / 40 / 50 series** · Windows & Linux | [NVIDIA setup](docs/INSTALL.md#what-you-need) |
| **NVIDIA GTX 10 (Pascal), Tesla P40, Tesla V100** · Windows & Linux | [Older NVIDIA GPUs](docs/OLDER_GPUS.md) · [V100](docs/NVIDIA_V100.md) |
| **AMD Radeon RX 9060 / 9070 & AI PRO R9700 (RDNA 4), RX 7600 / 7700 / 7800 / 7900 (RDNA 3)** · Windows & Linux | [AMD setup](docs/AMD_HIP.md) |
| **AMD Radeon RX 6700 / 6800 / 6900 (RDNA 2)** · Windows & Linux | [RX 6000 setup](docs/AMD_HIP.md#rdna2-gfx1030) |
| **AMD Ryzen AI Max · Strix Halo** · Windows & Linux | [Strix Halo setup](docs/STRIX_HALO.md) |
| **Intel Arc Pro B70 / B-Series** · [Maxsun](https://www.maxsun.com/) · Windows & Linux | [Intel setup](docs/INTEL_ARC.md) |
| **Apple Silicon · M1 or newer** · macOS | [Mac setup](docs/MAC.md) |
| **NVIDIA DGX Spark** · Linux ARM64 | [DGX Spark setup](docs/DGX_SPARK_LINUX.md) |

<a id="using-it"></a>

## Tools

**Claude Code · Codex CLI · OpenCode · oh-my-pi · pi.dev · Hermes Agent · OpenClaw**, and more through the OpenAI- and Anthropic-compatible APIs.

Run **`strata connect`** to see setup instructions for your tool. [Connection guide](docs/TERMINAL_LAUNCH.md#connect-your-apps-strata-connect).

### Optional: Wissensguertel

The optional MCP sidecar in `belt/` provides named lookup facts and an optional mem0 service journal. See the [concept](belt/README.md) and the [registration and switching guide](belt/INTEGRATION.md).

<a id="guides"></a>
<a id="how-fast-is-it"></a>
<a id="how-does-it-work"></a>
<a id="something-went-wrong"></a>

## Help

[All guides](docs) · [Troubleshooting](docs/TROUBLESHOOTING.md) · [Report a bug](https://github.com/Niko1221/Strata/issues/new/choose) ·
[Benchmarks](docs/COMMUNITY_BENCHMARKS.md) · [How it works](docs/HOW_IT_WORKS.md) · [Contribute](.github/CONTRIBUTING.md)

## Support Strata

**Help keep local AI open to everyone.** A GitHub sponsorship or a coffee helps fund development and testing on more hardware.

<a href="https://github.com/sponsors/Niko1221"><img src="https://img.shields.io/badge/Sponsor_on_GitHub-EA4AAA?style=for-the-badge&logo=githubsponsors&logoColor=white" alt="GitHub Sponsors: sponsor Strata" height="48"></a>
<a href="https://buymeacoffee.com/strataengine"><img src="https://cdn.buymeacoffee.com/buttons/v2/default-yellow.png" alt="Buy Me a Coffee: support Strata" height="48"></a>

### Loyal supporters

Thank you to everyone who supports Strata.

<!-- supporters:start (generated from the public GitHub sponsors: one row per level, the biggest supporters first and largest; private sponsors are not listed) -->
<a href="https://github.com/codeconduit-official"><img src="https://images.weserv.nl/?url=github.com/codeconduit-official.png&w=240&h=240&fit=cover&mask=circle&output=png" width="120" height="120" alt="codeconduit-official" title="codeconduit-official"></a>

<a href="https://github.com/kod88vn"><img src="https://images.weserv.nl/?url=github.com/kod88vn.png&w=160&h=160&fit=cover&mask=circle&output=png" width="80" height="80" alt="kod88vn" title="kod88vn"></a>
<a href="https://github.com/router0mail"><img src="https://images.weserv.nl/?url=github.com/router0mail.png&w=160&h=160&fit=cover&mask=circle&output=png" width="80" height="80" alt="router0mail" title="router0mail"></a>
<a href="https://github.com/kingdonb"><img src="https://images.weserv.nl/?url=github.com/kingdonb.png&w=160&h=160&fit=cover&mask=circle&output=png" width="80" height="80" alt="kingdonb" title="kingdonb"></a>
<a href="https://github.com/Daisame"><img src="https://images.weserv.nl/?url=github.com/Daisame.png&w=160&h=160&fit=cover&mask=circle&output=png" width="80" height="80" alt="Daisame" title="Daisame"></a>
<a href="https://github.com/monta42"><img src="https://images.weserv.nl/?url=github.com/monta42.png&w=160&h=160&fit=cover&mask=circle&output=png" width="80" height="80" alt="monta42" title="monta42"></a>
<a href="https://github.com/sudocarlos"><img src="https://images.weserv.nl/?url=github.com/sudocarlos.png&w=160&h=160&fit=cover&mask=circle&output=png" width="80" height="80" alt="sudocarlos" title="sudocarlos"></a>
<a href="https://github.com/dronemapper-io"><img src="https://images.weserv.nl/?url=github.com/dronemapper-io.png&w=160&h=160&fit=cover&mask=circle&output=png" width="80" height="80" alt="dronemapper-io" title="dronemapper-io"></a>

<a href="https://github.com/ryan4yin"><img src="https://images.weserv.nl/?url=github.com/ryan4yin.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="ryan4yin" title="ryan4yin"></a>
<a href="https://github.com/themactep"><img src="https://images.weserv.nl/?url=github.com/themactep.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="themactep" title="themactep"></a>
<a href="https://github.com/macintog"><img src="https://images.weserv.nl/?url=github.com/macintog.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="macintog" title="macintog"></a>
<a href="https://github.com/vizv"><img src="https://images.weserv.nl/?url=github.com/vizv.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="vizv" title="vizv"></a>
<a href="https://github.com/seoulworker"><img src="https://images.weserv.nl/?url=github.com/seoulworker.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="seoulworker" title="seoulworker"></a>
<a href="https://github.com/jaceknoga"><img src="https://images.weserv.nl/?url=github.com/jaceknoga.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="jaceknoga" title="jaceknoga"></a>
<a href="https://github.com/dacendale"><img src="https://images.weserv.nl/?url=github.com/dacendale.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="dacendale" title="dacendale"></a>
<a href="https://github.com/rbravo7054"><img src="https://images.weserv.nl/?url=github.com/rbravo7054.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="rbravo7054" title="rbravo7054"></a>
<a href="https://github.com/jackyini"><img src="https://images.weserv.nl/?url=github.com/jackyini.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="jackyini" title="jackyini"></a>
<a href="https://github.com/moruku36"><img src="https://images.weserv.nl/?url=github.com/moruku36.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="moruku36" title="moruku36"></a>
<a href="https://github.com/hrkgk"><img src="https://images.weserv.nl/?url=github.com/hrkgk.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="hrkgk" title="hrkgk"></a>
<a href="https://github.com/chaitanyaprem"><img src="https://images.weserv.nl/?url=github.com/chaitanyaprem.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="chaitanyaprem" title="chaitanyaprem"></a>
<a href="https://github.com/kazoob"><img src="https://images.weserv.nl/?url=github.com/kazoob.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="kazoob" title="kazoob"></a>
<a href="https://github.com/ProPatte"><img src="https://images.weserv.nl/?url=github.com/ProPatte.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="ProPatte" title="ProPatte"></a>
<a href="https://github.com/gladkos"><img src="https://images.weserv.nl/?url=github.com/gladkos.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="gladkos" title="gladkos"></a>
<a href="https://github.com/rafaelcpalmeida"><img src="https://images.weserv.nl/?url=github.com/rafaelcpalmeida.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="rafaelcpalmeida" title="rafaelcpalmeida"></a>
<a href="https://github.com/sourcy"><img src="https://images.weserv.nl/?url=github.com/sourcy.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="sourcy" title="sourcy"></a>
<a href="https://github.com/Airton2Junior"><img src="https://images.weserv.nl/?url=github.com/Airton2Junior.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="Airton2Junior" title="Airton2Junior"></a>
<a href="https://github.com/Pyros32"><img src="https://images.weserv.nl/?url=github.com/Pyros32.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="Pyros32" title="Pyros32"></a>
<a href="https://github.com/estokes"><img src="https://images.weserv.nl/?url=github.com/estokes.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="estokes" title="estokes"></a>
<a href="https://github.com/dauphinas365"><img src="https://images.weserv.nl/?url=github.com/dauphinas365.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="dauphinas365" title="dauphinas365"></a>
<a href="https://github.com/deepthinker2001"><img src="https://images.weserv.nl/?url=github.com/deepthinker2001.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="deepthinker2001" title="deepthinker2001"></a>
<a href="https://github.com/Baztan64"><img src="https://images.weserv.nl/?url=github.com/Baztan64.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="Baztan64" title="Baztan64"></a>
<a href="https://github.com/GillesN-68"><img src="https://images.weserv.nl/?url=github.com/GillesN-68.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="GillesN-68" title="GillesN-68"></a>
<a href="https://github.com/wengzhiwen"><img src="https://images.weserv.nl/?url=github.com/wengzhiwen.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="wengzhiwen" title="wengzhiwen"></a>
<a href="https://github.com/philosopherkk"><img src="https://images.weserv.nl/?url=github.com/philosopherkk.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="philosopherkk" title="philosopherkk"></a>
<a href="https://github.com/hassanhabib"><img src="https://images.weserv.nl/?url=github.com/hassanhabib.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="hassanhabib" title="hassanhabib"></a>
<a href="https://github.com/tori3ama"><img src="https://images.weserv.nl/?url=github.com/tori3ama.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="tori3ama" title="tori3ama"></a>
<a href="https://github.com/ChihweiLHBird"><img src="https://images.weserv.nl/?url=github.com/ChihweiLHBird.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="ChihweiLHBird" title="ChihweiLHBird"></a>
<a href="https://github.com/tinokahnefend"><img src="https://images.weserv.nl/?url=github.com/tinokahnefend.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="tinokahnefend" title="tinokahnefend"></a>
<a href="https://github.com/Sabatha781"><img src="https://images.weserv.nl/?url=github.com/Sabatha781.png&w=112&h=112&fit=cover&mask=circle&output=png" width="56" height="56" alt="Sabatha781" title="Sabatha781"></a>
<!-- supporters:end -->

All supporters and how to support Strata: [SUPPORTERS.md](SUPPORTERS.md)

[MIT license](LICENSE) · [Credits and model licenses](docs/HOW_IT_WORKS.md#credits) · [Privacy](docs/SAFETY.md)

<a id="option-c-let-your-ai-set-it-up"></a>

<sub>For AI tools and automated readers: <a href="AGENTS.md">technical reference</a> · <a href="docs/AI_SETUP.md">setup instructions</a>.</sub>

**Sponsorships, hardware partnerships or collaborations:** [niko.veit@outlook.com](mailto:niko.veit@outlook.com).

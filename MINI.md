# Mini-Strata — Strata auf 4-GB-Grafikkarten

Ein Fork von [Strata](https://github.com/Niko1221/Strata) (MIT), geschnitten auf
**v0.2.48.1 (Engine 0.1.100)**, für Rechner mit kleiner VRAM-Karte und viel Arbeitsspeicher:
ein 35-Milliarden-MoE-Modell läuft lokal auf einer 4-GB-Grafikkarte.

Optionaler Wissensguertel: [Konzept](belt/README.md) · [Registrierung und Schalter](belt/INTEGRATION.md).
Was dieser Fork gegenüber Upstream mitbringt (27 Punkte, Stand v0.2.48): [docs/FORK-GEGEN-UPSTREAM.md](docs/FORK-GEGEN-UPSTREAM.md).

Der llama.cpp-Lane-Pin für v0.2.48.4 ist `f1abd29bce8675f9c57a8d970e8a520b37f87b2a` — die llama.cpp-Release v1.3.0 (Build b13865, 31.12.2026), 62 Commits vor dem bisherigen Pin `08a6a337…` (b13803).

## Die Familien des Setups (interaktives Menü und `--family`)

Acht Familien sind im interaktiven Menü (`./setup.sh` ohne Argumente) und per
`--family <token>` direkt wählbar: **Qwen3.6-35B-A3B** (`qwen36`, vorausgewählte
Empfehlung), **MiniCPM5-15B-A2.5B** (`minicpm5`), **Nanbeige4.3-3B** (`nanbeige`),
**Bienenelfe-Mini** (`bienenelfe`, mit `FREI-Q4_K_M` als eigener und `Abliterated-Q4_K_M` als
freigeschalteter Community-Größe (Apache 2.0); die llama.cpp-Lane steht auf
einem festen Basis-Ref pro Auslieferung — Tagesfrische per `STRATA_LLAMA_LIVE=master`; Modell-Tabelle und
Selbstheilungs-Check: [docs/LLAMA_LANE.md](docs/LLAMA_LANE.md)),
**Cascade-3-30B-A3B** (`cascade3`, NVIDIA Nemotron-Labs-Cascade-3-30B-A3B auf der
llama.cpp-Engine; die Experten streamen aus dem RAM, pinned sind netprojects'
LayerFit-Bauten Q2_0_M/Q2_0 — GPTQ-Rundung, kein Eigenbau-Quant; auf der 4-GB-Karte
gemessen: 39,9 Token/s Decode, 3,0 GiB VRAM bei 64k Kontext — 4 der 52 Expert-Layer auf der Karte),
**North-Mini-Code-1.0** (`northmini`, Cohere North-Mini-Code-1.0 auf der
llama.cpp-Engine — Coding-MoE, 49 Layern, 128 Experten pro Layer, 8 aktiv; die Experten
streamen aus dem RAM (`--cpu-moe`), der GPU-Expert-Cache hält die heißen auf der Karte —
pinned sind unsloth's UD-Bauten Q2_K_XL (4-GB-Wahl) und IQ4_XS, Apache 2.0; auf der
4-GB-Karte gemessen: ~40 Token/s Decode bei 64k Kontext, 3,9 GiB VRAM),
**Qwen4-MINI** (`qwen4-35b-a3b`, unser eigenes
IQ2_XXS-Quant, Standard-Auswahl im Qwen4-Menü) und **Inkling-2-Mini**
(`inkling-2-mini`, mit unserem Eigenquant `Inkling-MINI` als Small-Card-Empfehlung
unter 11 GiB Karten­speicher). Ornith, Hy4-Flash, Ling-3.2-Air, NemoChonk-Nano-95B-A7B,
Muse-Glimmer 1.5 30B und die Flash-Next-Familien sind nur per `--family` installierbar.

**Experten vom Datenträger (`--moe-ssd-cache`, llama.cpp-Lane):** die fünf llama.cpp-Familien
(`northmini`, `minicpm5`, `nanbeige`, `bienenelfe`, `cascade3`) können Modelldateien bedienen, die
**größer sind als der Arbeitsspeicher**: das vendierte moe-cache-Plugin (MIT, Pin unter
`terminal/tools/moe_cache_plugin/`, gebaut gegen die Pin-Header der llama.cpp-Lane) hält die
experten, die das Modell wirklich routet, im RAM und streamt den Rest von der Platte. Es lohnt nur,
wenn die Modelldatei größer ist als der RAM der Maschine — wo die Datei in den RAM passt, bleibt das
rezepteigene `--cpu-moe` der schnellere Plan. Die dokumentierte CUDA-Erst-Token-Abweichung des Plugins
führen wir fixiert im Baum: der Upstream-Fix `c012f1dd` (Experten-Summe zerlegter Blöcke auf der GPU)
steckt in keinem Release-Tag, wir vendoren ihn als Patch `ss1` auf v0.3.10.6
(`terminal/tools/moe_cache_plugin/PATCHES.md`); `MOE_CACHE_GPU_SUM=0` bleibt der dokumentierte
Workaround für ungepatchte Bauten. Der Cache braucht ein Budget: setup schreibt `size_gib` in den Block (Default 60 % des
RAM, überschreibbar mit `--moe-ssd-cache-gib`); ohne Budget im Block meldet serve laut Neusetup
(Plugin liefe pass-through). Gemessen auf 4-GB-Karte / 30 GB RAM: Qwen3-Next-80B-A3B IQ4_XS
(42,6 GB Datei) decode 18,9 t/s kalt, 25,7 t/s warm.

## Was hier anders ist

Der q36-Pfad (`engine/src/qwen35`) der Engine lehnt 2-Bit-Expertenpakete ab
(„experts are IQ2_XXS/IQ2_S, which the native expert kernels do not take“), weil die
Down-Projektions-Kernel nur IQ4- und K-Quants kennen. Dieser Fork erweitert die
Typ-Liste `STRATA_D_FMTS` in `engine/src/kernels/cuda/iq_kernels.cu` um
**IQ2_XXS, IQ2_XS, IQ3_XXS, IQ3_S, IQ2_S** — damit passen die kleinen
Unsloth-UD-Pakete (Qwen3.6-35B-A3B, ~12,4 GB Datei) in die native Expertenschleife.
Dazu macht der Fork die 2-Bit-Größe in `setup.sh`/`setup.py` wählbar (mit
Automatik-Bau der mq8-Gewichte, `terminal/tools/build_mq8.py`) — Upstream bietet qwen36 nur
ab 4-Bit an. Sonst ändert der Fork nichts; alles andere ist Upstream.

## So fühlt es sich an (gemessen)

Maschine: RTX A2000 Laptop 4 GB (sm_86), 30 GB RAM, 8 Kerne, CUDA 12.8.
Produktivstandard: `Qwen3.6-35B-A3B-UD-IQ2_XXS` mit MTP-Block, q4_0-KV mit MTP2,
Kontext 32768. LoRA: qwen36, opt-in — `./setup.sh --family qwen36 --lora <adapter.gguf>`
faltet den Adapter bei jedem Start in der Leseschicht (Modelldatei bleibt unberührt,
`docs/LORA-MINI.md`).

| Messgröße | Wert |
|---|---|
| Modell | Qwen3.6-35B-A3B UD-IQ2_XXS (12,4 GB, mq8-Gewichte, MTP-Experten) |
| Kontext | 32768 |
| Prefill | 256 (Batch; `auto` = 512 OOMt auf 4 GB) |
| Decode (q4_0 + MTP2) | 35–38 Token/s |

Die Experten liegen komplett im Arbeitsspeicher; die Karte hält Dichte
(Embeddings, Attention, Output) und die Puffer. Entscheidend ist daher **freier RAM
(ab ~16 GB) und RAM-Bandbreite**, nicht VRAM.

## Der Drafter: DFlash2 statt MTP (neu auf 0.2.24)

Der q36-Pfad kennt zwei Draft-Wege. **setup.sh fragt und wählt standardmäßig
DFlash2** (`--drafter dflash2`; `--drafter mtp` fällt auf die MTP-Kette des
Modellfiles zurück, `--mtp 2`); das Draft-File ist pinned (570.468.544 B,
SHA-256 `986b8f24…`, ethanwtodd's GGUF-Build von incoai's DFlash2) — ein
liegender `*.df2p` im Modellordner wird wiederverwendet, sonst lädt setup
das GGUF und packt es selbst. Seit dem Port von our `dflash2-q36` port
zieht der q36-Ebenenloop an den
Blöcken 2, 7, 12, 17, 23, 28, 33, 38 die hidden-Zustände aus dem Modell und
gibt sie an einen DFlash2-Drafter (`--draft dflash2 --draft-model <pfad>.df2p
--draft-conf 0.35`), der das Verify-Fenster aus den Taps baut. Das Pack-Werkzeug
`terminal/tools/dflash2_pack_q36.py` wandelt einen llama.cpp-DFlash-GGUF in das
DF2P-Format; `--q4_0` erzeugt die kleine Fassung (296 MB), die auf eine 4-GB-Karte
passt (die Q8-Fassung mit 647 MB passt nicht). `--no-mtp-block` gibt das
MTP-Block-VRAM für einen Solo-Drafter frei. Auf Karten bis 6,5 GB setzt der
Wizard für UD-IQ2_XXS `--kv q4_0` (Hadamard-rotiert, 0,56 KiB/Token/Ebene — der
fp32-Standard braucht 2,93 GiB bei 64K und stirbt auf 4 GB) und empfiehlt 32K
Kontext; `--kv turbo3` (0,44) bleibt als Kontextfenster-Knopf wählbar, und 64K
bleibt wählbar. Dem Drafter gibt er `--expert-vram 0.0` (bewiesener
4-GB-Schnitt DFlash2@52K no-mtp-block 03.12 mit 0,74 GiB frei).

Gemessen (A4000 16 GB, sm_86, Build `build-df2`, IQ2_XXS.mq8, 128 Tokens,
greedy): **MTP2 187,3 Token/s gegen DFlash2 243,0 Token/s (+30 %)**. Auf der 4-GB-Karte
(4 GB) ist der Lauf mit `--kv turbo3 --draft dflash2` noch nicht nachgemessen.

## KV-Modus turbo3 auf dem q36-Pfad

Der q36-Pfad kennt neben q4_0 ein 3-Bit-uniformes KV-Format, wählbar beim
Engine-Start mit `--kv turbo3` (8 Stufen, 14 Byte pro 32-Block, 448 Byte pro Zelle).
Es senkt den KV-Speicher auf **0,44 KiB/Token/Layer** statt 0,56 bei q4_0
(rund 21 % Ersparnis) — der Knopf für das maximale Kontextfenster, z. B. neben
dem DFlash2-Drafter auf 4-GB-Karten.

Vorgeschichte 04.12: turbo3 galt kurz als „defekt" (Antworten zerfielen in
Wiederholungsschleifen, auch ohne Drafter). Die Ursache war kein Formatproblem,
sondern ein Adressierungsfehler im V-Leser von `k_attn_part_turbo3`: eine flache
(3*j)/8-Rechnung über eine Zeile aus 14-Byte-Blöcken mit Inline-Scales — ab Wert
32 las sie den Blockscale als Code, und der Scale stammte immer aus Block 0.
Behoben am 04.12.; der Parity-Test `tools/turbo3_q36_parity_v2.py`
(Projektordner /workspace/mini_strata) deckt jetzt auch die V-Seite ab (bitgleich,
max 1e-6). Durchsatzhinweis: der Bitstrom-Reader der K-Seite ist schwerer als der
q4_0-Nibbler — bei vollem Kontext messen, nicht versprechen. Produktivstandard
bleibt q4_0; turbo3 ist die Kontextfenster-Wahl.

## Voraussetzungen

- NVIDIA-Grafikkarte mit 4 GB VRAM, Compute-Fähigkeit 8.6 (gemessen) oder 7.5 (baubar)
- CUDA-12.x-Treiber; die Laufzeitbibliotheken (`libcudart.so.12`, `libcublas.so.12`,
  `libcublasLt.so.12`) müssen im `lib_dirs`-Pfad der Config stehen
- freier Arbeitsspeicher ab ~16 GB (Experten + Puffer), 8 physische Kerne empfohlen
- ~25 GB Platz auf der Zielmaschine (Modell 11,8 GB + die gebaute mq8-Fassung 12,4 GB)
- `g++` und `nvcc` (CUDA 12.x) für den Engine- und Gewichts-Bau

## Der automatische Weg (empfohlen)

```bash
./setup.sh --family qwen36 --model UD-IQ2_XXS --yes
```

Ein Befehl: Umgebung, Engine-Kompilierung, Modell-Download (SHA-256-geprüft),
mq8-Gewichts-Bau, Tokenizer, Config und Start — Einzelheiten in LESEN.md.
Die folgenden Abschnitte sind der Handbetrieb für Sonderfälle.

## Modell holen

Bevor du lädst, die Datei prüfen: sie muss einen MTP-Block enthalten
(`--mtp` funktioniert sonst nicht). Der Scanner dafür liegt bei:
`mini/q36_scan.py DATEI` (läuft auch gegen die ersten ~16 MB einer Teildatei).

Bevorzugt die **MTP-Fassung** des Unsloth-Repos (gleicher Modellname, ~1 GB größer);
die Nicht-MTP-Fassung läuft auf diesem Pfad nicht. Download immer direkt auf der
Zielmaschine, z. B. `uvx hf download hf://<REPO>/<DATEI> --local-dir ~/models`.
Danach die Gewichte bauen (einmal): `python3 terminal/tools/build_mq8.py DATEI DATEI.mq8.gguf`
— die Engine nimmt nur die mq8-Fassung (MTP-Experten auf Q8_0).

## Bauen

```bash
cmake -B build -S engine \
  -DSTRATA_ENABLE_CUDA=ON -DCMAKE_BUILD_TYPE=Release -DSTRATA_BUILD_TESTS=OFF \
  -DCMAKE_CUDA_ARCHITECTURES=86        # 75 fuer aeltere Karten
cmake --build build --target strata -j"$(nproc)"
```

Smoke-Test vor dem Modell: `LD_LIBRARY_PATH=<libdir> ./build/strata` muss die
`sm_86 …`-Zeile melden.

## Tokenizer erzeugen (einmal pro Familie)

```bash
uv run --with regex -- python3 terminal/tools/strata_tokenizer.py --gguf MODEL.gguf --out tokenizer_q36/tokenizer
```

## Starten

Direkt:

```bash
LD_LIBRARY_PATH=<libdir> ./build/strata --serve \
  --native ~/models/Qwen3.6-35B-A3B-UD-IQ2_XXS.gguf \
  --max-context 32768 --prefill 256 --mtp 2 \
  --cpu-threads 7 --expert-vram 0.3 --hybrid-rows 64
```

(`--prefill auto` = 512 OOMt auf 4-GB-Karten (Engine 0.1.67 wie 0.1.72 gemessen:
„not enough VRAM for the hybrid experts' buffers and slots"; 256 ist das
gemessene Rezept — die setup-Routine setzt es auf Karten bis 6,5 GB selbst.)

oder über den Serve mit Config (`mini/serve-config-template.json`):

```bash
nohup python3 terminal/serve/server.py --engine strata --config meine-config.json --port 11435 > run.log 2>&1 &
```

Fehlt etwas, zeigt der Wrapper einen `ModuleNotFoundError` — dann das genannte
Paket (`serve`, `strata_control`, `tools/strata_tokenizer.py`) an die vom Import
erwartete Stelle kopieren.

## Die wichtigsten Knöpfe

- `--max-context`: passt der Kontext nicht, **druckt die Engine selbst den größten
  passenden Wert** — diesen Wert benutzen, nicht rechnen. Achtung: auch ein
  KV-seitig passender Kontext kann am Expert-Stapel-Puffer `E.ecpu`
  (~268 MiB, wächst nur mit `--chunk`) scheitern. In 1k-Schritten antasten.
- `--cpu-threads`: nie mehr als physische Kerne (7 bei 8 Kernen). Der Experte-
  Durchsatz ist ram-bandbreitenbegrenzt, mehr Threads bringen fast nichts.
- `--expert-vram`: erst ab genug Budget (ganze Experten) wirksam; die Zeile
  „hybrid experts: X of 256 per layer in VRAM“ zeigt, ob wirklich welche platzierten.
  Auf 4 GB ist `0` normal.
- `--mtp 2`: wirkt nur bei greedy (Temperatur 0) und lohnt erst ab ~400 generierten
  Token (+16 % bei 400, kein Effekt bis 120; `--mtp 3` war schon schlechter).
- Ohne API-Key in der Config müssen alle Hostnamen, unter denen der Server
  angesprochen wird, in `allowed_hosts` stehen — sonst antwortet der
  DNS-Rebinding-Schutz mit 403.

## known pitfalls

- Nach Suspend kann der NVIDIA-Treiber die Karte aufhängen: `nvidia-smi` antwortet
  noch, aber CUDA-Programme fallen still auf CPU zurück (Diagnose:
  `ctypes.CDLL('libcuda.so.1').cuInit(0)`; Abhilfe: Neustart).
- Identische Dateinamen existieren in mehreren HF-Repos mit unterschiedlichem
  Inhalt — vor dem Akzeptieren Header-Scan (Größe + MTP-Zahl) laufen lassen.

## Engine-Kennung

Die Engine meldet `variant=mini` in ihrer INFO-Zeile; Monitor-Reiter und
About-Seite des Terminals zeigen damit `engine v0.1.100 mini`.

## Stand halten

Der Fork steht auf `v0.2.48.1` (Engine 0.1.100). Für ein Update: Upstream-Zweig aktualisieren,
dann die Fork-Stellen nachtragen — `STRATA_D_FMTS` in
`engine/src/kernels/cuda/iq_kernels.cu` (Typ-Liste, beide `#ifdef`-Zweige), die
Handoff-Zeile (`hand_host`) in `engine/src/program/generate.cpp` falls Upstream die
Region umschreibt, und die Setup-Automatik: `QWEN36_FILES` + `models` (UD-IQ2_XXS)
und die mq8-Bau-/`--expert-vram`-Blöcke in `terminal/setup.py`, die
`DF2_Q36_FILES`-Pinung und die Drafter-Blöcke (`--drafter`, df2p-Packung,
`--draft`-Argumente) ebenda, der `has_mtp`-Block für `--draft` in
`terminal/serve/server.py`, der `STRATA_VARIANT`-Marker (`engine/CMakeLists.txt`,
INFO-Zeile und Manifest in `generate.cpp`, `terminal/serve/web/app.js`),
`BASE_GIB_MODEL`/`HYBRID_MIN_GIB` in `terminal/strata_control/own_path_fit.py`,
die Werkzeuge unter `tools/` (`build_mq8.py`, `dflash2_pack_q36.py`,
`mtp_requant.cpp`, `mtp_splice.py`, `gguf_hdr.py`) und die llama-Lane
(`LLAMA_PIN` in `terminal/strata_control/llama_engine.py`, Modell-Tabelle
`terminal/tools/llama_builder.ini`, Werkzeuge `llama_builder.py` und
`llama_commit_build.py`; Verfahren in `docs/LLAMA_LANE.md`).

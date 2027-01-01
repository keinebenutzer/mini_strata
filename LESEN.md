# LESEN.md — Mini-Strata: ein Befehl, alles andere automatisch

## Der automatische Weg (genau wie beim Original)

```bash
git clone <fork-url> mini_strata
cd mini_strata
./setup.sh --family qwen36 --model UD-IQ2_XXS --yes
```

Das ist alles. Die Routine führt direkt zu unserem Modell
**Qwen3.6-35B-A3B-UD-IQ2_XXS** (11,8 GB, Unsloth-Repo, SHA-256-geprüft):

1. Python-Umgebung und Pakete anlegen
2. **Engine kompilieren** — dieser Fork baut ihn selbst (seine Kernel nehmen
   die 2-Bit-Experten; der fertig gelieferte Engine kann das nicht)
3. Modell automatisch herunterladen
4. **Gewichte bauen**: der MTP-Block (blk.40) kommt als Q2_K/Q3_K daher,
   die Engine-Kernel wollen Q8_0 — `terminal/tools/build_mq8.py` hebt die drei
   Experten-Tensoren auf Q8_0 und schreibt die Datei neu (`.mq8.gguf`, +0,6 GB)
5. Tokenizer aus der GGUF erzeugen
6. Config schreiben (auf Karten bis 6,5 GB VRAM setzt sie `--expert-vram`
   auf das gemessene 4-GB-Rezept: dichte Seite auf der Karte, Experten aus dem RAM)
7. Server starten — API danach auf `http://127.0.0.1:<port>/v1`

Ohne `--yes` führt der interaktive Assistent durch dieselben Schritte
(Größe, Kontext, Bilder werden gefragt, Empfehlungen vorselektiert).
Das Menü trägt acht Familien: **Qwen3.6-35B-A3B** (`qwen36`, vorausgewählt; LoRA: opt-in mit
`--lora`, siehe `docs/LORA-MINI.md`),
**MiniCPM5-15B-A2.5B** (`minicpm5`), **Nanbeige4.3-3B** (`nanbeige`),
**Bienenelfe-Mini** (`bienenelfe`, mit `FREI-Q4_K_M` als eigener und `Abliterated-Q4_K_M` als
freigeschalteter Community-Größe (Apache 2.0); die llama.cpp-Lane steht auf
einem festen Basis-Ref pro Auslieferung — Tagesfrische per `STRATA_LLAMA_LIVE=master`; Modell-Tabelle und
Selbstheilungs-Check: `docs/LLAMA_LANE.md`),
**Cascade-3-30B-A3B** (`cascade3`, NVIDIA Nemotron-Labs-Cascade-3 auf der llama.cpp-Engine;
die 128 Experten pro Layer streamen aus dem RAM — pinned sind netprojects' LayerFit-Bauten
Q2_0_M/Q2_0; 4-GB-Karte gemessen: 39,9 Token/s Decode bei 3,0 GiB VRAM und 64k Kontext),
**North-Mini-Code-1.0** (`northmini`, Cohere North-Mini-Code-1.0 auf der llama.cpp-Engine;
Coding-MoE mit 128 Experten pro Layer (8 aktiv), die aus dem RAM streamen, der GPU-Expert-Cache
hält die heißen auf der Karte — pinned sind unsloth's UD-Bauten Q2_K_XL (4-GB-Wahl) und IQ4_XS;
4-GB-Karte gemessen: ~40 Token/s Decode bei 3,9 GiB VRAM und 64k Kontext),
**Qwen4-MINI** (`qwen4-35b-a3b`, unser
Eigenquant) und **Inkling-2-Mini** (`inkling-2-mini`, unser Eigenquant
`Inkling-MINI` ist auf Karten unter 11 GiB die Empfehlung).
Auf Rechnern mit 16–31 GB RAM — den Zielrechnern dieses Forks — ist
**Qwen3.6-35B-A3B UD-IQ2_XXS** die vorausgewählte Empfehlung; die
Flash-Next-Größen, die dort nicht in den RAM passen, stehen weiterhin zur
Auswahl. Auf Karten bis 6,5 GB VRAM schreibt die Routine `--prefill 256`
in die Config (`auto` = 512 OOMt dort mit Engine 0.1.67).
Nächster Start: einfach `./setup.sh` — es startet sofort.

**Experten vom Datenträger (`--moe-ssd-cache`, llama.cpp-Lane):** die llama.cpp-Familien können
Modelldateien bedienen, die **größer sind als der Arbeitsspeicher** — das vendierte moe-cache-Plugin
(Pin unter `terminal/tools/moe_cache_plugin/`, gebaut gegen die Pin-Header) hält die gerouteten
Experten im RAM und streamt den Rest von der Platte. Es lohnt nur, wenn die Modelldatei größer ist
als der RAM der Maschine. Die CUDA-Erst-Token-Abweichung des Plugins führen wir fixiert im Baum
(Upstream-Fix `c012f1dd`, in keinem Release-Tag — Vendor-Patch `ss1`, siehe PATCHES.md);
`MOE_CACHE_GPU_SUM=0` bleibt der Workaround für ungepatchte Bauten. Der Cache schaltet sich nur mit
Budget: setup schreibt `size_gib` in den Block (Default 60 % RAM, `--moe-ssd-cache-gib` überschreibt);
serve verlangt es laut von älteren Configs (Neusetup). Messung 4-GB-Karte/30 GB RAM: Qwen3-Next-80B
IQ4_XS (42,6 GB) decode 18,9 t/s kalt / 25,7 t/s warm.

**Voraussetzungen:** NVIDIA-Karte (sm_75 oder neuer), CUDA-Compiler
(`nvcc`) und `g++` für den Engine-Bau, ~25 GB freier Festplatte
(11,8 + 12,4 GB Modell), 16 GB RAM.

**nvcc auffindbar machen:** die Routine sucht den Compiler nur in PATH,
`$CUDA_HOME`/`$CUDA_PATH`, `/usr/local/cuda*` und `/opt/cuda*`. Ein aus
einem Tarball ausgepacktes Toolkit (z. B. `~/cuda-12.8/cuda-12.8`) steht
daneben und muss genannt werden:

```bash
CUDA_HOME=$HOME/cuda-12.8/cuda-12.8 ./setup.sh --family qwen36 --model UD-IQ2_XXS --yes
# oder: STRATA_NVCC=$HOME/cuda-12.8/cuda-12.8/bin/nvcc ./setup.sh ...
```

Für sm_86 genügt CUDA ≥ 12.0; CUDA 13.0 verlangt der Bau nur für RTX 50
(sm_120 — nvcc 13.2.0/13.2.1 kompiliert dort die Kernel falsch). Ist
NVIDIAs apt-Quelle deaktiviert (`cuda-*.list.distUpgrade` nach einem
Dist-Upgrade), findet die Automatik kein `cuda-toolkit-13-0`; ein
vorhandenes Toolkit per `CUDA_HOME` ist dann der kürzere Weg.
Liegen Modell und `.mq8.gguf` schon im Ordner (Namen wie im HF-Repo), zeigt
`--gguf-dir <ordner>` der Routine die Dateien — sie lädt und baut sie dann
nicht neu.

## Der manuelle Weg (für Paketbauer und Sonderfälle)

### Bauen

```bash
cmake -B build -S engine \
  -DSTRATA_ENABLE_CUDA=ON -DCMAKE_BUILD_TYPE=Release -DSTRATA_BUILD_TESTS=OFF \
  -DCMAKE_CUDA_ARCHITECTURES=86        # 75 fuer aeltere Karten
cmake --build build --target strata -j"$(nproc)"
LD_LIBRARY_PATH=<cuda-lib-dir> ./build/strata        # Smoke: muss "sm_86" melden
```

Ohne `-DSTRATA_ENABLE_CUDA=ON` gibt es gar kein `strata`-Ziel; auf manchen
Rechnern findet CMake `nvcc` nur mit gesetztem `CUDACXX=/pfad/zu/nvcc`.

### Gewichte

```bash
python3 terminal/tools/build_mq8.py Qwen3.6-35B-A3B-UD-IQ2_XXS.gguf Qwen3.6-35B-A3B-UD-IQ2_XXS.mq8.gguf
```

### Starten

Config-Kopie von `mini/serve-config-template.json` machen, Pfade und
`allowed_hosts` anpassen, dann:

```bash
nohup python3 terminal/serve/server.py --engine strata --config meine-config.json --port 11435 > run.log 2>&1 &
```

Läuft es nicht: die Engine-Logdatei (Feld `log` in der Config) lesen — sie nennt
die entscheidende Zeile, nicht der Wrapper-Traceback.

## KV-Modus turbo3

Der q36-Engine-Start kennt neben `q4_0` das 3-Bit-uniforme KV-Format `--kv turbo3`
(8 Stufen, 14 Byte pro 32-Block, 448 Byte pro Zelle). Es senkt den KV-Speicher auf
0,44 KiB/Token/Layer statt 0,56 bei `q4_0` (rund 21 % Ersparnis) und ist damit der
Knopf für das maximale Kontextfenster. Am 04.12. wurde ein Adressierungsfehler im
V-Leser des Decode-Kernels behoben (flache Byte-Rechnung über Blockzeilen; deshalb
waren die Antworten vorher kollabiert) — der Modus ist seither wieder brauchbar,
die Parity deckt die V-Seite ab. Produktivstandard bleibt `q4_0`; turbo3 wählt man
für Kontextbreite.

## Optional: Wissensguertel

Der optionale MCP-Beiwagen in `belt/` liefert benannte Nachschlage-Fakten; Konzept: [`belt/README.md`](belt/README.md), Registrierung und Schalter: [`belt/INTEGRATION.md`](belt/INTEGRATION.md).

## Upstream-Update

`git fetch <upstream> && git merge <upstream-tag>` — danach die Fork-Stellen
nachtragen (siehe MINI.md, Abschnitt „Stand halten“), neu bauen, fertig.
Bei **jeder** Aktualisierung gehören die Doku und das Menü mitgezogen:
README.md (Banner: Upstream-Version, Engine-Version, Familienliste), MINI.md
(beide Versionszeilen) und LESEN.md (Familienliste); jede integrierte Familie
muss im interaktiven Menü und per `--family` wählbar bleiben.

## Aktueller llama.cpp-Lane-Pin

Die Auslieferung v0.2.48.4 nutzt den festen Pin `f1abd29bce8675f9c57a8d970e8a520b37f87b2a` — die llama.cpp-Release v1.3.0 (Build b13865, 31.12.2026), 62 Commits vor dem bisherigen Pin `08a6a337…` (b13803).

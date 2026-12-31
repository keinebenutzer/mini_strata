# Was dieser Fork gegenüber Original-Strata mitbringt

Verglichen: Upstream **Niko1221/Strata v0.2.44** gegen Fork-main **v0.2.45**
(Stand 31.12.2026, Basis Upstream v0.2.48). Diff: 360 Dateien, +55.805 / −2.821 Zeilen.
Familien-Einordnung per grep gegen das Upstream-Setup: **minicpm5, nanbeige, bienenelfe,
cascade3 und northmini kommen in Upstream überhaupt nicht vor** (0 Treffer); qwen36,
qwen4 und inkling sind Upstream-Familien, an denen der Fork Eigenquanten und
Small-Card-Pfade ergänzt.

Kernwahrheit: Upstream baut für große Karten — dieser Fork macht Strata auf
**4 GB VRAM** lauffähig (2-Bit-Experten und 2-Bit-KV, Expert-Streaming aus dem
Arbeitsspeicher, SSD-Expert-Cache, feste 4-GB-Goldrezepte) und liefert dafür fünf
Familien, die es in Upstream nicht gibt.

| # | Bereich | Zusätzliche Implementation |
|---|---------|---------------------------|
| 1 | Eigene Familien | **MiniCPM5-15B-A2.5B** — komplett eigene Familie: Installer + native Engine-Quellinstallation (CUDA-Kernel, DSpark-Drafter) parallel zur llama.cpp-Route |
| 2 | Eigene Familien | **Nanbeige4.3-3B** (looped 3B, llama-Lane + DFlash2-Drafter, SPM-Tokenize) |
| 3 | Eigene Familien | **Bienenelfe-Mini** — inkl. **FREI-Q4_K_M** (eigene Heretic-Abliteration, HF-Pin) und Community-Abliterated-Variante |
| 4 | Eigene Familien | **Cascade-3-30B-A3B** (NVIDIA Nemotron-Labs, LayerFit-Q2_0-Pins, 4-GB-Rezept) |
| 5 | Eigene Familien | **North-Mini-Code-1.0** (Cohere cohere2moe) — Chat-Pfad über den Pin-Parser, VRAM-Gate per Tensor-Summen |
| 6 | Eigenquanten | **Qwen4-MINI IQ2_XXS** (2,75 bpw, Standard-Auswahl im Qwen4-Menü, bis 115 t/s auf 4 GB) und **Inkling-MINI IQ2_XXS** (Small-Card-Empfehlung unter 11 GiB VRAM) |
| 7 | Engine C++ | **2-Bit-Experten auf dem q36-Pfad** (UD-IQ2_XXS) — der Grund, warum der Fork die Engine selbst baut |
| 8 | Engine C++ | **turbo2/turbo3: 2-Bit-KV-Speicher** auf Walsh-Hadamard-Rotation (`--kv turbo2/turbo3`) + Paritäts-Batterie |
| 9 | Engine C++ | **Suffix-Automaten-Drafter** (gewichtslos, portiert aus Kinetic; längste Suffix-Wiederholung in amortisiert O(1)) |
| 10 | Engine C++ | **LoRA-Faltung mit zwei Türen**: Offline `lora_gguf_patch` (neue Modelldatei) + Ladezeit `--lora`; Arch-Guard qwen35moe/qwen4exp |
| 11 | Engine C++ | **Multinode-Layer-Split**: mittlere Stufe läuft per TCP in einem Engine-Prozess auf einem anderen PC |
| 12 | llama-Lane | **LLAMA_PIN** (fester Basis-Commit pro Auslieferung, `STRATA_LLAMA_LIVE`-Override) + datengetriebener llama.cpp-Bau als Komponenten-Pack |
| 13 | llama-Lane | **Modell-Tabelle mit PR-/Commit-Trick**: ein neues Modell ist eine Zeile in `llama_builder.ini` — reine Zahl = GitHub-PR-Nummer (`refs/pull/<n>/head`, als Voll-Merge gebaut), Hex ab 7 Stellen = Commit. So bauen wir llama.cpp-Unterstützung für neuartige Modelle **ein, bevor Upstream sie merged**. Dreifacher Selbstheilungs-Check (Markerdatei, Architektur-Registry, Support-Commit als Ahn): trägt der Basis-Ref das Modell schon, lautet das Verdikt `native` und nichts wird angewandt — die Zeile bleibt als Herkunfts-Nachweis stehen. Das Werkzeug schreibt die Tabelle nie (Mensch-Grund, sonst blockiert `setup.sh --update`) |
| 14 | llama-Lane | **Wrapper `strata-minicpm5`**: llama-server-Kind mit Chat-Pfad (`--chat`, messages/tools-Rekonstruktion), `--stop`+preserved_tokens, Flush-Protokoll, Frische-Gate |
| 15 | llama-Lane | **chonk.cpp-Patchserie** vendored (VRAM-Expert-Cache, async PCIe-Prefetch, MTP-Rollback), opt-in `--chonk`, SHA-Pins + Rollback-Gate |
| 16 | llama-Lane | **moe-cache-Plugin** vendored (SSD-Expert-Cache als ggml-Plugin, LD_PRELOAD nur am llama-server-Kind), Upstream-CUDA-Fix als dokumentierter Vendor-Patch, `setup --moe-ssd-cache` |
| 17 | serve | **cohere2-Dialekt** (North-Kanal-Marker `<|END_THINKING|>` etc., `family_think_end`, nested-template-Tools, Turn-End) |
| 18 | serve | **GPU-Busy-Gate** zählt nur Engines (Desktop-Apps blockieren den Start nicht mehr) |
| 19 | serve | **KV-Options-Filterung** (Monitor zeigt nur `--kv`-Werte, die die laufende Engine akzeptiert) + Fork-Warmup mit lazy-Load-Ausnahme |
| 20 | serve | **Denk-Schutz in allen 8 Familien** (reasoning effort low + Budget-Kappe; kleine-Karte-Bande, explizites `--effort` gewinnt) |
| 21 | QA/Delivery | **Goldene Rezepte** pro Familie (`terminal/recipes/*.json`) + Vergleich gegen Setup-Funktion + **Wrapper-Passthrough-Gate** (jedes Flag genau einmal) |
| 22 | QA/Delivery | **Versionierter 4-GB-Harness** (`tools/delivery_cycle.sh` + `delivery_thresholds.json`): Setup→Start→health→Smoke mit Reasoning-Beleg→Decode gegen Schwellen→Orphan-Gate |
| 23 | Wissensgürtel | **`belt/`-MCP-Beiwagen**: SQL-Fakten-Registry + mem0, stdio-JSON-RPC (`wissen_suchen`, `dienstjournal`, `guertel_status`), GUI-Schalter Settings→Tools, kleine-Karte-Sonde |
| 24 | Tokenizer | **SPM-Tokenize** (Nanbeige) und **tiny_aya**-Pre-Tokenzier (North, Zifferngruppen von links) — 1:1 aus llama.cpp am Pin transkribiert |
| 25 | Werkzeuge | Drafter-/GGUF-Bau: `dflash2_pack_q36.py`, `mtp_requant.cpp`, `mtp_splice.py`, `build_mq8.py`, `gguf_arch_probe.py`, `gguf_hdr.py`, `q36_scan.py`, `lora_peft_to_gguf.py` (HF-PEFT→GGUF, laut bei ungedecktem Modul) |
| 26 | Doku/GUI | MINI.md, LESEN.md, README-Fork-Banner, docs LLAMA_LANE/LLAMA_COMMIT_BUILD/LORA-MINI/LORA-TWO-DOOR; GUI: SettingsTools, ctk-Optionen, 10 Locale-Dateien |
| 27 | Sonstiges | NVIDIA-GSP-Speicher-Fix-Skript, `update.sh`-Anpassung |

Die Details zu einzelnen Punkten stehen in den verlinkten Dokumenten:
[llama-Lane](LLAMA_LANE.md) · [LLAMA_COMMIT_BUILD](LLAMA_COMMIT_BUILD.md) ·
[LoRA zwei Türen](LORA-TWO-DOOR.md) · [LoRA mini](LORA-MINI.md) ·
[MiniCPM5 nativ](MINICPM5_NATIVE.md) · [Wissensgürtel](../belt/README.md).

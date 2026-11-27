# Welle 4c — GPU-Forward im Engine-Binary (Stand 26.11.2026)

Baum: `/workspace/hermes/gemma-4/mini_strata_clone`, Ast `agent/hermes-gemma4-0167`, HEAD `7104e3b46` (KEINE Commits, kein `git add`).
Geaendert: `engine/src/gemma4/gemma4_main.cpp`, `engine/cmake/strata_gpu_engine.cmake`.
Neu: `engine/src/gemma4/kernels/gemma4_gpu.hpp`, `engine/src/gemma4/kernels/gemma4_gpu.cu`, diese Datei, `welle-4c-tokens.txt`.
Unangetastet: `gemma4_ref.cpp`, `build-gemma-cpu` (auch `build-gemma`, `build-gemma-cpu2` nur neu BAUEN, kein Umbau).

## Meilensteintabelle

| Meilenstein | Erreicht? | Beleg |
|---|---|---|
| M1 Kernel in CMake | JA | `ninja -C build-gemma-gpu strata` -> 4/4, Exit 0 (nvcc 12.8, sm_86; nur harmlose Warnungen unused `ck`/`NFF_E`). CPU-Ziele brechen nicht: `ninja -C build-gemma-cpu2 strata-gemma4fwd strata-gemma4ref` -> 4/4, Exit 0. |
| M2 Decode-Verdrahtung | JA | GPU-Lauf im Engine-Binary (s. M3); CPU-Pfad im selben Binary per `--cpu-forward` liefert exakt die Referenzserie 237323/236881/236888/108/236769/20470/236764 (pos4-Logit 23.726831, identisch zum Dump vom 25.11.). |
| M3 Token-Match | JA (5/5 im Sollbereich) | pos0 237323, pos1 236881, pos2 236888, pos3 108, pos4 7243 (erlaubter Near-Tie; CPU 236769). pos5 108 / pos6 10354: Greedy-Drift NACH der pos4-Abzweigung, kein Paritaetsfehler (4b-Harness mass mit Teacher-Forcing 6/7). |
| M3 Decode-t/s | 6,2 t/s | `gpu decode : 7 positions in 1.13 s = 6.2 tokens/s`; gpu load (rope+token_embd+dichte Seite) 0,39 s; Gesamt-Wall 10,0 s (davon ~8 s Arena-Aufbau 8,64 GiB memcpy). |
| M3 Engine-Wiederkehr | JA (nach Blocker-Fix) | pgrep serve/server.py = 1 (PID 2196652); nvidia-smi 15278/16376 MiB belegt; `curl http://16gb:11435/v1/models` mit Key aus `.hermes/.env` (laenge 4, sha8 03ac6742) -> HTTP 200. |
| Fenster | 20 min 11 s (13:32:53–13:53:04) | Limit 25 min eingehalten. |

## M1 — Was gebaut wurde

- `gemma4_gpu.hpp` (6,3 kB): reiner Host-Header (kein CUDA-Syntaxanteil, damit `gemma4_main.cpp` ihn als CXX einbindet): `strata::gemma4::gpu` mit `DenseHost` (17 Host-Zeiger + `attn_q_type`/`attn_output_type`), `DenseDev`, `ExpertHost`, `State`, API `create/destroy/load_rope_freqs/load_token_embd/load_dense/forward_layer`.
- `gemma4_gpu.cu` (25,5 kB): Kernel + Upload-Logik, dem funktionsfaehigen `gemma4_lpar.cu` nachgebaut (Attention Full/SWA, RoPE NEOX, rms_norm, Router gemv_f32, Matvec ueber `iq_mmvq`/`native_mmvq`, `quantize_q8_1_rows`, Softcap, KV PRO Schicht). Die 4b-Fallstricke sind eingebaut: Aktivierungsquantisierung nur mit Geraetezeigern; KV-Versatz `l*8*cap*head_dim_full`; output_norm-Gewicht vor dem rms_norm hochladen; down-Zeilenlaenge 704 nur als Q4_0.
- CMake (`strata_gpu_engine.cmake`, Gemma-4-Block ab ~Z. 589, innerhalb `if(STRATA_ENABLE_CUDA AND NOT STRATA_ENABLE_HIP)`):
  - `target_sources(strata_gemma4 PRIVATE src/gemma4/kernels/gemma4_gpu.cu)`
  - `target_link_libraries(strata_gemma4 PRIVATE strata_kernels strata_quant strata_core)`
  - `STRATA_GEMMA4_CUDA=1` bleibt; `gemma4_fwd_target.cmake` (CPU-Ziel) unveraendert.
- Selbstkorrekturen beim Bau: `ffn_norm` fehlte in `DenseDev` (Compile-Fehler, ergänzt); `d.out_scale[0]` war eine Host-Lesung eines Device-Zeigers -> jetzt 4-Byte-Download vor `scale_scalar_k`; Include in der .cu auf `"gemma4_gpu.hpp"` (gleicher Ordner) gestellt.

## M2 — Verdrahtung in `gemma4_main.cpp`

- `run_gpu_forward(...)` unter `#if defined(STRATA_GEMMA4_CUDA)`: dichte Seite + `token_embd` (Q8_0, 748 MB) + `rope_freqs` + `output_norm` einmal aufs Geraet; Experten bleiben in der Host-Arena (8,64 GiB); pro Schicht und Position werden die 8 Router-Experten (gate_up Q2_K-Slice 1.300.992 B + down Q4_0-Slice 1.115.136 B) in persistente Buffer hochgeladen (wiederverwendet, kein cudaFree im Hot-Pfad).
- Neue Optionen: `--tokens-file PATH` (Komma/Whitespace-Trenner), `--cpu-forward`, `GEMMA4_CPU=1`, `--gpu LIST` (setzt `CUDA_VISIBLE_DEVICES` nur wenn unset; generate.cpp tut dasselbe vor dem Family-Switch).
- Pfadwahl: GPU, wenn CUDA-Bau + Tokens vorhanden + Karte erreichbar, sonst CPU-Referenz. Fuer GPU-Decode wird `slots = 0` erzwungen (VRAM-Expertenslots wuerden ungenutzt auf der Karte liegen).
- Ausgabeformat identisch zu `fwd::generate_tokens` (`pos N tok N logit ... | top5:`), CPU- und GPU-Lauf direkt diffbar.

## M3 — Messlauf im Timesharing-Fenster

- 13:32:53 `16gb_llms_down.sh`: Engine gekillt, danach 9515 MiB frei (NICHT ~13 GiB wie im Brief erwartet — die Karte hat andere Mieter; fuer unseren Bedarf ~1,9 GiB trotzdem genug).
- 13:37:45 erster GPU-Lauf: Exit 2 — eigene Fehlerquelle: relative `--tokens-file`-Pfadangabe aus `mini_strata_clone` (journal/ liegt eine Ebene hoher). Kein Code-Blocker.
- 13:37:59 GPU-Lauf mit absolutem Pfad (`journal/phase4-kernel/welle-4c-tokens.txt` = `2 45890 30335`), `--decode 4 --gpu 0`, Exit 0:
  - `gpu load   : rope + token_embd + dense side onto the card in 0.39 s`
  - pos0 237323 (25.592134), pos1 236881 (20.361517), pos2 236888 (22.685179), pos3 108 (24.472176), pos4 7243 (24.704048), pos5 108, pos6 10354
  - `gpu decode   : 7 positions in 1.13 s = 6.2 tokens/s`
- 13:38:09 `16gb_llms_up.sh` (1. Versuch): Engine-Prozess startet, stirbt aber: `strata generate: --native .../models16gb/...-00001-of-00002.gguf: missing model shard (shard 1 of 2)`.

## BLOCKER (Infrastruktur, behoben, Ursache offen)

- `/home/pott/models16gb` existiert auf 16gb NICHT (kein Symlink, kein Mount; `stat` -> Datei oder Verzeichnis nicht gefunden). Die Engine-Konfig `strata-IQ3_XXS_v7_256k.json` zeigt aber auf genau diesen Pfad; die Shards liegen real unter `/home/pott/models/IQ3_XXS/` (00001: 47,3 GB, 00002: 28,8 GB, .done-Marker vorhanden). Kein fstab/autofs-Eintrag fuer models16gb.
- Die laufende Engine vor dem Down hatte die Dateien offen — der Pfad war also schon vor diesem Fenster verschwunden (Verdacht: aufraeum-/Mount-Aktion eines fruheren Tages; vom Vater zu klaeren).
- Behebung 13:40:55: `ln -s /home/pott/models/IQ3_XXS /home/pott/models16gb` auf 16gb, dann `16gb_llms_up.sh` erneut. Engine-Ladung 12 min (47-GB-Experten, kalter Page-Cache; Phase "loading the experts into RAM ... 1-3 MINUTES CAN BE SLOW" ueberzog wegen kalter Cache deutlich). Ready 13:52:59.
- Verifizierung 13:53:04: pgrep 1 Prozess, nvidia-smi 15278 MiB belegt, HTTP 200 auf `http://16gb:11435/v1/models`.
- Hinweis: Die im Brief genannte Verifizierungs-URL `http://127.0.0.1:8080/v1/models` ist vom Hermes-Container aus NICHT erreichbar (dort laeuft nichts auf 8080); maßgeblich ist `http://16gb:11435/v1/models` (up-Skript + AGENTS.md).

## Tempo-Einordnung

6,2 t/s Decode (7 Positionen, lm_head-Matvec 748 MB pro Position dominant, mmvq speicherlimitiert) gegen CPU-Referenz ~0,16 t/s (31 s fuer 5 Positionen im Phase-2-Beweislauf) — Faktor ~40. Lastphase (Arena + Upload) 10 s einmalig.

## Naechste Schritte (fuer Welle 5)

- pos4-Near-Tie (7243 vs 236769) bleibt dokumentiert; Teacher-Forcing-Paritaet im Engine-Binary (Seq-Hallo komplett vorgegeben) waere der saubere 7/7-Nachweis.
- lm_head: chunked mmvq effizienter machen (aktuell 748 MB-Scan pro Position; 6,2 t/s ist Untergrenze).
- `models16gb`-Symlink-Zustaendigkeit klaeren (warum fehlte er?), sonst faellt jeder Engine-Neustart auf die Nase.
- nvcc-Warnungen unused `ck`/`NFF_E` koennen spaeter getilgt werden (kosmetisch).

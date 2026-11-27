# Welle 5 — Gemma-4 GPU-Forward real auf klapp (RTX A2000 Laptop, 4 GiB, sm_86)

Stand: 26.11.2026, 15:45. Baum `/workspace/hermes/gemma-4/mini_strata_clone`, Ast `agent/hermes-gemma4-0167`
(GPU-Forward Commits `0bdd8d7db` + `e21d1b725`, Vorarbeit: `journal/phase4-kernel/welle-4c-integration.md`,
`welle-4d-tempo.md`). **Keine git-commits, kein `git add -A`.**
Zielrechner klapp (klapprechner): RTX A2000 Laptop 4096 MiB, Driver 595.71.05, PCIe Gen4 (Max 4 / Current 4),
30 GB RAM, Ubuntu 24.04.4 (Kernel 6.17.0-35-generic), glibc 2.39 — identisch zum Bauhost.

## Meilensteintabelle

| Meilenstein | Status | Zahlen |
|---|---|---|
| **M1 Transfer** | **erfüllt** | Binary 100009056 B, CUDA-Bibliotheken 728800 / 116388640 / 751771728 B, GGUF **11130710144 B = Soll**, sha256 auf beiden Rechnern identisch `87f966c3f2e226017acc32b72f68111691e0bb9a2e8b64eaf6c30baadad94be8`. Pipe-Durchsatz ~10–16 MB/s, GGUF 11 min 30 s. |
| **M2 Messlauf** | **erfüllt** | Tokens **237323 / 236881 / 236888 / 108 / 7243** in allen Läufen (5/5), Logits bitgleich zur A4000-Referenz aus 4d. Decode **12,3 t/s** (Experten-Cache automatisch K=16), 10,8 t/s ohne Pinnen, 7,4–7,6 t/s mit Cache aus. VRAM-Spitze eigener Prozess **3190 MiB** (Karte 4096), RAM-Spitze **20,0 GB** von 30 GB. |
| **M3 Wiederherstellung** | **BLOCKIERT (fremder Prozess)** | Engine-Neustart mit exakt den notierten Kommandozeilen scheitert zweimal deterministisch: `not enough VRAM left for the hybrid experts' buffers and slots (16 MiB needed, 58 MiB free ...)`. Ursache: `rustdesk --server` (PID 498359, seit 10:05:19 aktiv, Client 192.168.22.203 verbunden) belegt **120 MiB VRAM**. Details und Behebungen unten. |

## M1 — Transfer per SSH-Pipe (15:20–15:34)

Zielordner auf klapp: `/home/pott/gemma4/` (neu: `strata`, `libs/`, `logs/`, `welle-4c-tokens.txt`, `run.sh`, `run2.sh`).
Kein scp, nur `cat datei | ssh pott@klapp 'cat > …'` mit
`ssh -i /work/hermes/home/id_ed25519_hermes -o IdentitiesOnly=yes -o BatchMode=yes`.

| Datei | Quelle | Ziel auf klapp | Groesse (B) | Pruefung |
|---|---|---|---|---|
| strata (GPU-Engine-Binary) | `mini_strata_clone/build-gemma-gpu/strata` | `~/gemma4/strata` | 100009056 = 100009056 | ja; `chmod +x`; `--help` laeuft (Libs werden aufgelöst) |
| libcudart.so.12.8.90 | `/usr/local/cuda/lib64/` | `~/gemma4/libs/` | 728800 = 728800 | ja (+ Symlink `libcudart.so.12`) |
| libcublas.so.12.8.4.1 | `/usr/local/cuda/lib64/` | `~/gemma4/libs/` | 116388640 = 116388640 | ja (+ Symlink `libcublas.so.12`) |
| libcublasLt.so.12.8.4.1 | `/usr/local/cuda/lib64/` | `~/gemma4/libs/` | 751771728 = 751771728 | ja (+ Symlink `libcublasLt.so.12`) |
| GGUF | `/workspace/hermes/gemma-4/google_gemma-4-26B-A4B-it-Q2_K_L.gguf` | `~/gemma4/google_gemma-4-26B-A4B-it-Q2_K_L.gguf` | **11130710144 = Soll 11130710144** | ja: sha256 identisch (siehe oben), 15:22:16 -> 15:33:46 |
| welle-4c-tokens.txt | `journal/phase4-kernel/welle-4c-tokens.txt` | `~/gemma4/welle-4c-tokens.txt` | 14 | ja, Inhalt `2 45890 30335` |

Festplatte klapp: 19 GiB frei vor dem Transfer (96 %), **7,9 GiB frei danach** (99 %). Es wurde nichts
zusätzlich abgelegt; `~/schnell`, `~/models`, ollama nicht angefasst, nichts gelöscht.

**Nebenbefund (dauerhaft):** klapp hat bereits ein vollständiges CUDA-12.8-Toolkit unter
`/home/pott/cuda-12.8/cuda-12.8/lib64/` mit **identischen** Bibliotheken (751771728 / 116388640 / 728800 B) —
die produktive mini-Engine nutzt genau diesen Pfad bereits (`LD_LIBRARY_PATH` in `/proc/403058/environ`).
Der 868-MB-Transfer nach `~/gemma4/libs` war also entbehrlich; künftig genügt
`LD_LIBRARY_PATH=/home/pott/cuda-12.8/cuda-12.8/lib64`. `libcuda.so.1` kommt vom Treiber.

## M2 — Fenster und Messlauf (Fenster 15:34:10 – 15:36:35, also 2 min 25 s Messarbeit)

Stop der produktiven mini-Engine 15:34:10: erst serve-python `403033`, dann Engine `403058`
(`kill 403033; sleep 3; kill 403058`). Danach `pgrep -af mini_strata_orig` = keine Treffer,
`ollama serve` (3300) unverändert, GPU 145/4096 MiB (rustdesk 120 + Xorg 4), RAM 11 GB benutzt.

Vor dem Stop aus `/proc` ausgelesen (für originalgetreuen Neustart): beide Prozesse `cwd =
/home/pott/mini_strata_orig/terminal`; Engine ist Kind der serve-python; Engine-Umgebung
`CUDA_VISIBLE_DEVICES=0`, `CUDA_DEVICE_ORDER=PCI_BUS_ID`, `STRATA_ROUTE_TAIL_SKIP=0`,
`LD_LIBRARY_PATH=/home/pott/cuda-12.8/cuda-12.8/bin:/home/pott/cuda-12.8/cuda-12.8/lib64`
(diese Werte setzt `serve/server.py` aus der Konfig selbst, Zeilen 4127/4154/4256 — ein karger Start der
notierten Kommandozeile ist also vollständig).

Aufruf (Vorlage `run4d.sh`, auf klapp als `~/gemma4/run.sh` / `run2.sh` mit VRAM/RAM-Sampling):
`LD_LIBRARY_PATH=$HOME/gemma4/libs GEMMA4_PROF=1 ~/gemma4/strata --native ~/gemma4/google_gemma-4-26B-A4B-it-Q2_K_L.gguf --tokens-file ~/gemma4/welle-4c-tokens.txt --decode 4 --gpu 0`

| Lauf | Schalter | Zeit | Decode | VRAM-Spitze (eigener Prozess / Karte) | RAM benutzt (Spitze, System) |
|---|---|---|---|---|---|
| A_default | Default (Cache auto K=16, Pin an) | 15:34:22–15:34:32 | 7 pos in 0,57 s = **12,3 t/s** | 3190 MiB / 3354 MiB | 20813 MiB |
| B_cache0 (1. Versuch) | — | 15:34:49 | exit 2 | — | — |
| C_pin0 | `GEMMA4_PIN=0` | 15:35:16–15:35:24 | 0,66 s = 10,6 t/s | (2-s-Sampling: 1464 MiB, zu grob) | 19843 MiB |
| B_cache0 | `GEMMA4_EXPERT_CACHE=0` | 15:35:05–15:35:16 | 0,92 s = 7,6 t/s | 2082 MiB / 2246 MiB | 20049 MiB |
| D_pin | Default, 1-s-Sampling | 15:35:59–15:36:08 | 0,57 s = **12,2 t/s** | 3190 MiB / 3354 MiB | 20000 MiB |
| C2_pin0 | `GEMMA4_PIN=0`, 1-s-Sampling | 15:36:17–15:36:25 | 0,65 s = 10,8 t/s | 3190 MiB / 3340 MiB | 19909 MiB |
| B2_cache0 | `GEMMA4_EXPERT_CACHE=0`, 1-s-Sampling | 15:36:26–15:36:35 | 0,94 s = 7,4 t/s | 2082 MiB / 2246 MiB | 20049 MiB |

**Eigener Fehler im Messskript (kein Code-Blocker):** der erste Lauf B_cache0 endete mit exit 2 —
`strata-gemma4: unknown argument GEMMA4_EXPERT_CACHE=0`, weil die Umgebungsvariable als Argument
weitergegeben wurde. Nach Umstellung auf `env GEMMA4_PROF=1 "$@" …` läuft B korrekt.

**Tokens (alle Läufe identisch, pos4 = erlaubter Near-Tie):**

```
pos 0 tok 237323 logit 25.592134 | pos 1 tok 236881 logit 20.361517 | pos 2 tok 236888 logit 22.685179
pos 3 tok   108 logit 24.472176 | pos 4 tok  7243 logit 24.704048 | pos 5 tok 108 | pos 6 tok 10354
```

Soll aus dem Brief: 237323 / 236881 / 236888 / 108 / 7243 -> **5/5 getroffen**. Die Logits stimmen auf die
Stelle mit dem A4000-Referenzlauf aus Welle 4d überein (25.592134 / 20.361517 / 22.685179 / 24.472176 /
24.704048) — der GPU-Forward ist auf klapp also numerisch identisch, nicht nur token-treu.

**Speicher-Aufteilung (aus dem Log, Lauf A):**
```
weights    : 8.64 GiB routed experts, 0.98 GiB dense side, 10.37 GiB file
tiers      : 0 experts per layer in VRAM, 128 on the host (8.64 GiB)
             (card: 3.38 GiB free of 3.68 GiB; reserve for dense side, KV and working room: 2.08 GiB)
placed     : 3840 experts in the host arena (8.64 GiB)
arena pin  : cudaHostRegister ok (9277931520 B)          <- klappt auf klapp, ulimit -l = 4004760 KB bremst nicht
expert cache: 16 Slots je Schicht (2416128 B Blob, 1.08 GiB VRAM; frei war 1.49 GiB von 3.68 GiB)
gpu load   : rope + token_embd + dense side onto the card in 1.23 s
```
Der automatische Experten-Cache (`enable_expert_cache(..., want=-1)`) wählt auf 4 GiB **K=16** — das ist auch
das Maximum: 17 Slots wären 1.62 GiB und die Reserve (2.08 GiB) lässt nur 1.49 GiB. K=128 (8,64 GiB) passt
auf diese Karte grundsätzlich nicht.

**M0-Profil (Lauf A, `GEMMA4_PROF=1`, 7 Positionen):**
```
  experten (8)                379.1 ms   (210 Schichten, 1.805 ms/Schicht)
  Summe Schichten             521.3 ms   -> davon PCIe-Upload nur 2.1 ms (898.36 GiB/s bei 1945 MiB)
  30 Schichten (wall)         556.5 ms
  k/v_proj+store               56.9 ms | q_proj+rope 31.8 ms | head_logits 33.3 ms
  dense_ffn 16.6 | attention+out 15.0 | vokabel-scan+lse (host) 10.6 | tail 8.8 | router 7.0
  norm+quant 3.4 | host_softmax+top8 2.8 | embedding 0.1
```
Der PCIe-Upload ist praktisch verschwunden (Cache-Treffer); die Restzeit sitzt in der Experten-Rechnung
(379 ms), k/v_proj (57 ms), lm_head (33 ms) und dem Host-Vokabel-Scan (11 ms) — dasselbe Bild wie auf der
A4000, nur mit weniger Cache.

**Tempo-Einordnung:** klapp (A2000, 4 GiB, PCIe Gen4) erreicht **12,3 t/s** mit dem maximal möglichen Cache
K=16 — nah am A4000-Wert für K=16 (15,1 t/s) und deutlich über dem Cache-aus-Pfad (7,4–7,6 t/s auf klapp
gegen 6,2 t/s auf der A4000, deren PCIe auf Gen1 hing). Pinnen bringt auf klapp +1,4 t/s (12,3 gegen 10,8).

## M3 — Wiederherstellung: BLOCKER (fremder Prozess, exakt dokumentiert)

Neustartversuche mit exakt den notierten Kommandozeilen (cwd `/home/pott/mini_strata_orig/terminal`,
`setsid nohup … > ~/gemma4/logs/serve_restart*.log`):

```
15:37:03  serve-PID 932064  -> Engine 15:37:04 gestartet, exit 1
15:38:12  serve-PID 933926  -> Engine 15:38:13 gestartet, exit 1
15:42:44  Kontrolle: rustdesk haelt weiterhin 120 MiB, Client weiter verbunden
15:44:07  dritter Versuch (serve -> ~/gemma4/logs/serve_restart3.log): identischer exit 1, curl 000
```

Engine-Meldung (identisch in allen drei Versuchen, `~/mini_strata_orig/terminal/strata-qwen36-ud-iq2_xxs.log`):
```
[strata] 2026-11-26 15:38:13 engine started: /home/pott/mini_strata_orig/terminal/engine/strata --serve
          --prefill 256 --mtp 0 --expert-vram 0.3 --native /home/pott/models/Qwen3.6-35B-A3B-UD-IQ2_XXS.mq8.gguf
          --kv q4_0 --max-context 51536
strata-q36: 753 tensors, 1.69 GiB on the GPU in 0.7 s
strata-q36: context 51536 cells, ... 0.06 GiB of VRAM free
strata-q36: not enough VRAM left for the hybrid experts' buffers and slots (16 MiB needed, 58 MiB free
          after the weights, the context and the sessions): use a smaller --prefill chunk, fewer slots
          ("parallel" / --batch), a shorter --max-context
serve.server_parts.engines.EngineDied: the engine exited before it was ready (exit code 1)
```

**Ursache (belegt):** `rustdesk --server` PID 498359 (gestartet Do 26.11. **10:05:19**, Parent `sudo -E … -u pott`)
haelt als CUDA-Compute-App **120 MiB** auf der Karte (`nvidia-smi --query-compute-apps`: `498359, 120 MiB`) und
hat eine aktive Gegenstelle: `ESTAB [192.168.22.60]:21118 <-> [192.168.22.203]:62005 (rustdesk, fd=19)`.
Die letzten erfolgreichen Engine-Starts **vor** 10:05 (23:10:02, 23:42:56, 06:42:53, 07:21:33) meldeten jeweils
`0.18 GiB of VRAM free`; seit rustdesk die 120 MiB belegt, sind es nur noch `0.06 GiB` — die Differenz ist
exakt rustdesk. Die Engine selbst hat sich nicht veraendert (identische Kommandozeile, identische Konfig).

**Warum 58 MiB nicht reichen (Regel aus der Engine-Quelle, `engine/include/strata/qwen35/hybrid_fit.hpp`):**
`fits = need + headroom <= fr` mit `headroom = 96 MiB` (Karte 0, kein `--peer-device`;
`q36_engine.cu:4571/4587`). Hier: `16 MiB + 96 MiB = 112 MiB` gebraucht gegen 58 MiB frei — **54 MiB fehlen**.
Ohne rustdesk waeren es 178 MiB (wie gemessen 184 MiB) -> passt. `context_fit.hpp` stellt klar: „It never
changes the context itself“ — die Engine hilft sich also nicht selbst, sie exitet mit 1.
Auch `--expert-slots 0` oder ein kleineres `--prefill` helfen nicht, weil der 96-MiB-Headroom fest ist;
nur mehr freies VRAM oder ein kuerzerer Kontext aendern die Rechnung. Beleg: `grep -n headroom
engine/src/qwen35/q36_engine.cu` kennt nur die harten Werte 96 MiB (Karte 0) / 192 MiB (`--peer-device`),
kein `STRATA_Q36_*`-Umgebungsschalter senkt ihn.

**Behebung (Entscheidung liegt beim Nutzer — ich habe fremde Prozesse nicht angefasst):**
1. RustDesk-Sitzung von `192.168.22.203` trennen (oder in RustDesk den Hardware-Codec/NVENC abschalten):
   danach startet die Engine mit **exakt** der notierten Kommandozeile wieder — nachweisbar mit
   `pgrep -af mini_strata_orig` (2 Prozesse) und `curl -s -o /dev/null -w '%{http_code}' http://klapp:11435/v1/models` = 200.
2. Falls RustDesk bleiben muss: `--max-context` der Konfig senken. Aus den Log-Zahlen kalibriert:
   61536 Zellen -> 82 MiB frei, 51536 Zellen -> 184 MiB frei, also **10,2 MiB je 1000 Zellen**;
   noetig sind >= 54 MiB -> **max-context ca. 46080** (45 x 1024) waere die kleinste sichere Stufe.
   Das ist eine Aenderung der produktiven Konfiguration und wurde hier bewusst **nicht** vorgenommen.
3. `rustdesk --server` neu starten (fremder Prozess, Regel „nur eigene Prozesse killen“ -> nicht getan).

**Zustand am Ende des Turn:** die produktive mini-Engine auf klapp ist **nicht** am Dienst (11435 antwortet
nicht, HTTP 000). ollama (3300) laeuft unveraendert. Meine eigenen Prozesse sind alle beendet
(`pgrep -af "strata|server.py"` ohne Treffer außer rustdesk/Xorg). Fenster: Stop 15:34:10, letzte
Engine-Prüfung 15:42:44 — also 8 min 34 s, gut innerhalb der 60 min; die Engine bleibt aber bis auf
Nutzerentscheid unten.

## Dateien

- klapp `~/gemma4/`: `strata` (100009056 B), `libs/` (3 Bibliotheken + Symlinks),
  `google_gemma-4-26B-A4B-it-Q2_K_L.gguf` (11130710144 B), `welle-4c-tokens.txt`, `run.sh`, `run2.sh`,
  `logs/{A_default,B_cache0,C_pin0,D_pin,C2_pin0,B2_cache0,serve_restart,serve_restart2}.log`.
- Hermes-Scratch `/work/hermes/home/.hermes/cache/scratch/gemma4k/`: `klapp_run.sh`, `klapp_run2.sh`.
- Journal: diese Datei. Keine git-Aktionen, `gemma4_ref.cpp` und `build-gemma-cpu` nicht angefasst.

## Naechste Schritte

1. Nutzerentscheid zu M3 (RustDesk trennen oder `--max-context` senken), dann Engine verifizieren.
2. Dauerhafte Regel: auf klapp vor jedem Engine-Neustart `nvidia-smi --query-compute-apps` pruefen —
   RustDesk-Sitzungen kosten 120 MiB und die 4-GiB-Karte hat nur 184 MiB Luft.
3. Fuer Gemma-4 auf klapp: K=16 ist das Maximum; groesserer Cache braucht eine groessere Karte.

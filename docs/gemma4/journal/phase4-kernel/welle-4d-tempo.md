# Welle 4d — Tempo des Engine-GPU-Forwards (Gemma-4 26B-A4B, RTX A4000)

Stand: 26.11.2026, Baum `/workspace/hermes/gemma-4/mini_strata_clone`, Branch `agent/hermes-gemma4-0167`,
Basis-Commit `0bdd8d7db` (Welle 4c). **Keine git-commits, kein `git add -A`** — alles nur Arbeitsbaum.
`gemma4_ref.cpp` und `build-gemma-cpu` nicht angefasst.

## Ergebnis in einem Satz

Der GPU-Decode ging von **6,2 t/s auf 15,7 t/s** (Ziel >=15 erreicht), indem die 8 Experten-Slices pro
Schicht nicht mehr pro Token einzeln synchron hochgeladen werden, sondern in einem **LRU-Experten-Cache im
VRAM** wohnen und über eine **Nebenstream + Events** asynchron nachgeladen werden; die Host-Arena ist
zusätzlich mit `cudaHostRegister` gepinnt. Token-Reihe und Logits bleiben **bitgleich** zum 4c-Stand.

## Meilensteintabelle

| Meilenstein | Status | Zahlen |
|---|---|---|
| **M0** Profil | **erfüllt** | 162,6 ms/Position total; davon Experten-Abschnitt **968,6 ms von 1089,1 ms Schichtzeit (89 %)**, allein PCIe-Upload **910,7 ms** (3871 MiB in 910,7 ms = **4,25 GiB/s**). Rest: k/v_proj 51,4 ms, q_proj 26,3 ms, head_logits 16,8 ms, Vokabel-Scan (host) 16,9 ms, dense_ffn 11,5 ms, attention 10,4 ms, tail 8,2 ms, router 6,5 ms, norm+quant 3,0 ms, host-softmax 3,3 ms. Hals-Hypothese des Briefs ist damit **bestätigt und quantifiziert**. |
| **M1** Parität `native_expert_grouped` | **geprüft, NICHT verwendbar** | Harness `engine/src/gemma4/kernels/gemma4_gpar.cu` (274 Z.), Geometrie Q2_K x Q4_0, 2816/704. Layout korrekt (`gu_row=924 d_row=396 up_off=650496 down_off=1300992 bytes=2416128 tail_off=0`), Gruppen-Geruest funktioniert, `grid_groups` 1..4 = bitgleich zu 0, alle 8 Entries identisch. **Aber:** die Lane aktiviert mit **SiLU**, Gemma-4 verlangt **gelu_tanh** -> out-Vergleich `bitgleich=1809/2816, maxAbsDiff=2,359e+06`. Lane ist für Gemma-4 numerisch falsch. |
| **M2** Upload-Weg | **erfüllt (Variante M2b + Cache)** | `cudaHostRegister` über die ganze 8,64-GiB-Arena **funktioniert** (`ulimit -l` = 8192 KB blockiert nicht). Kein Null-Kopieren möglich (Lane gesperrt, s. M1) -> **VRAM-Experten-Cache** (LRU, Nebenstream, per-Experten-Event) + asynchrone Kopien. Messung: **15,7 t/s** (K=128, pin an), **15,1 t/s** (K=16, pin an, nur 1,08 GiB VRAM), **13,9 t/s** (K=128, pin aus). |
| **M3** Nachmessung im Timesharing-Fenster | **erfüllt** | Fenster 14:41:38 down -> 14:45:20 up (3 min 42 s). Tokens **237323 / 236881 / 236888 / 108 / 7243** in allen Läufen, Logits bitgleich zum 4c-Referenzlauf. Engine-Wiederkehr: siehe Fensterprotokoll. |

## M0 — Zeit-pro-Token-Profil (neu, `GEMMA4_PROF=1`)

Neu in `gemma4_gpu.cu`: CUDA-Events an 9 Abschnittsgrenzen je Schicht (`PBOUND`, Z. 205; `NSEC`/`SEC_NAME`
Z. 231), ein `cudaEventSynchronize` pro Schicht; reine Host-Arbeit über Chrono-Konten `prof_host()`
(`gemma4_main.cpp` Z. 364/377/407: embedding, 30 Schichten, Vokabel-Scan). Ohne `GEMMA4_PROF=1` passiert nichts.

Vorher (Cache aus, 7 Positionen, 1,13 s = 6,2 t/s):

```
  experten (8)                968.6 ms   (4.612 ms/Schicht)
  Summe Schichten            1089.1 ms   -> davon PCIe-Upload 910.7 ms (4.25 GiB/s bei 3871 MiB)
  30 Schichten (wall)        1108.6 ms
  k/v_proj+store               51.4 ms | q_proj+rope 26.3 ms | head_logits 16.8 ms
  vokabel-scan+lse (host)      16.9 ms | dense_ffn 11.5 ms | attention+out 10.4 ms
  tail 8.2 | router 6.5 | norm+quant 3.0 | host_softmax+top8 3.3 | embedding 0.1
```

Nachher (K=128 + Pin, 7 Positionen, 0,45 s = 15,7 t/s):

```
  experten (8)                288.8 ms   (1.375 ms/Schicht)   <- war 968.6 ms
  Summe Schichten             408.9 ms   (PCIe-Upload nur noch 3.0 ms Host-Wart: die Kopien laufen im Nebenstream)
  30 Schichten (wall)         428.0 ms
  k/v_proj+store               51.0 ms | q_proj+rope 26.1 ms | head_logits 16.9 ms
  vokabel-scan+lse (host)      18.6 ms | dense_ffn 11.4 ms | attention+out 10.4 ms
```

**Lesart:** 89 % der alten Laufzeit waren PCIe. Nach dem Cache bleiben ~125 ms GPU-Grundarbeit + ~190 ms
Experten-Rechnung + ~35 ms lm_head/Vokabel. Die verbleibenden 227 ms im Experten-Fenster sind **Anlauf**
(Warm-up: jeder der 806 verschiedenen (Schicht,Experten)-Paare wird genau einmal hochgeladen). Bei laengerem
Decode steigt der Satz weiter (steady state grob 30 t/s); mit `--decode 4` (Regel) dominiert der Warm-up.

## M1 — Paritaet der Gruppen-Lane (`native_expert_grouped`, iq_kernels.cu:7084)

Harness: `engine/src/gemma4/kernels/gemma4_gpar.cu` (neu, 274 Z.), gebaut gegen die vorhandenen
`build-gemma-gpu/libstrata_*.a` (CMake nicht angefasst):

```
/usr/local/cuda/bin/nvcc -O2 -arch=sm_86 -std=c++17 -Iengine/include \
  engine/src/gemma4/kernels/gemma4_gpar.cu \
  build-gemma-gpu/libstrata_kernels.a build-gemma-gpu/libstrata_quant.a build-gemma-gpu/libstrata_core.a \
  -o /work/hermes/home/.hermes/cache/scratch/gemma4k/gemma4_gpar -lcudart
```

Ergebnis (`scratch/gemma4k/gpar-run2.txt`), ein Experten-Blob 2416128 B, ein Token, 8 Entries:

- Struktur stimmt: `Layout(10,2,2816,704): gu_row=924 d_row=396 up_off=650496 down_off=1300992 bytes=2416128 tail_off=0 had=0`;
  `native_expert_supported(10,2,2816,704)` = ja; `n_ff % 32 == 0` (704) -> kein Abbruch.
- Gate/Up nahe beieinander, aber nicht bitgleich: gate `38/704, maxAbs 1.311e-06, cos 1.0000000000`,
  up `32/704, maxAbs 1.200e+01, maxRel 2.103e-04, cos 1.0000000000` (Relativfehler klein, Absolutwert grob).
- **Ausschlaggebender Befund — Aktivierung:** die Lane rechnet SiLU
  (`iq_kernels.cu:2381  h[i] = (g / (1.0f + __expf(-g))) * up[i];`,
  `iq_kernels.cu:3096  swiglu_q8_1_entries_kernel` mit `__fmul_rn(g/(1+__expf(-g)), up[i])`),
  Gemma-4 verlangt gelu_tanh (`gemma4_fwd.hpp:494  eact[i] = gelu_tanh(a[i]) * b[i];`, ebenso `gemma4_ref.cpp:479`).
  `grep -i gelu` in `iq_kernels.cu` und in `engine/src/kernels/cuda/*.cuh` = **keine Treffer** — die Lane kennt
  gelu_tanh nirgends. Vergleich `CPU silu vs CPU gelu_tanh` auf denselben gate/up-Werten:
  `224/704 bitgleich, maxAbs 2.765e+06, maxRel 7.877e-01`.
- Down-Ausgabe gegen CPU-Referenz auf der Lane-eigenen hq-Zwischenstufe:
  `out[0] vs CPU down auf Lane-hq: 1809/2816 bitgleich, maxAbs 2.359e+06, maxRel 1.571e-04, cos 1.0000000000`
  -> nicht bitgleich, Betrag deutlich ueber den 4a/4b-Schwellen (gate_up ~2.5e-6, down ~9.5e-7).
- Gut zu wissen: `grid_groups = 1/2/3/4` liefert **bitgleich** zu `grid_groups = 0` (2816/2816), und alle
  8 Entries mit gleichem Blob/Token liefern identische out-Zeilen. Die Lane ist also intern konsistent,
  nur numerisch ein anderes Aktivierungsmodell.
- Warum die Lane auf dieser Karte zusatzlich nicht in Bestform laeuft: `exp_mode()` (iq_kernels.cu:6763)
  liefert fuer sm_86 ohne Env-Flags **Modus 0** (CUDA-Layout); `gu_swiglu_on()` (4577) ist auf sm_86 **false**
  (nur GB10/sm12x); der fused gate/up-Kern laeuft nur bei Modus 8; `sm86_down_ws_ok` (4523) verlangt
  `n_ff == 640` und `d_row` 360/180 — fuer Gemma-4 (704 / 396) **unbrauchbar**.

**Entscheidung:** M1 = dokumentierter Fehlschlag, Lane wird **nicht** angebunden. Eine Korrektur
(gelu_tanh in `swiglu_entries_kernel`/`swiglu_q8_1_entries_kernel`) griffe in die fremde, fuer Qwen3.6
produktiv genutzte Lane — das ist ausserhalb des Auftrags und wuerde q36-Ergebnisse veraendern.
Damit greift der Brief-Fallback: **M2b**.

## M2 — Upload-Weg: Pinnen + Cache statt Einzelkopien

### Vorab-Messung (`scratch/gemma4k/pin_test.cu`, sm_86, CUDA 12.8)

- `ulimit -l` = **8192 KB** — und trotzdem: `cudaHostRegister` ueber **0,01 / 0,06 / 1,00 / 9,00 GiB** gibt
  `no error`. Die Brief-Sorge "8-MB-Limit blockiert das Pinnen der 8,64-GiB-Arena" ist **widerlegt**.
  (Code-Fund bleibt: `generate.cpp:644` `pin_blobs` ist nur unter `STRATA_USE_HIP`/`STRATA_HIP_GFX906` aktiv,
  auf CUDA gibt es keinen Pinning-Helfer — den haben wir jetzt selbst in `gemma4_gpu.cu:409`.)
- Bandbreite H2D 512 MiB: pinned **6,68 / 7,55 GiB/s**, pageable **7,41 / 7.39 GiB/s** -> Pinnen bringt hier
  **keinen** messbaren Gewinn.
- **480 kleine Kopien a ~1,2 MiB (576 MiB gesamt): 118,2 ms = 4,54 GiB/s** — das ist exakt die alte
  4c-Struktur (30 Schichten x 16 Slices) und erklaert die gemessenen 4,25 GiB/s im M0-Profil.
  Buendelung waere also ~1,6x, aber die echte Obergrenze bei 576 MB/Token waere ~76 ms/Token = ~13 t/s:
  **ohne Wiederverwendung ist das Ziel >=15 t/s nicht erreichbar.**
- PCIe-Link: `nvidia-smi -q` -> Generation **Max 3 / Current 1** (Device Max 4), Width Max 16x. Die Karte
  haengt aktuell auf Gen1 — das erklaert, warum wir bei ~4-7 GiB/s liegen und nicht bei 12-14 GiB/s.

### Wiederverwendungs-Analyse (aus `scratch/gemma4k/m3_router.log`, 7 Positionen, 30 Schichten)

1680 Experten-Verwendungen, **806 verschiedene (Schicht,Experten)-Paare**. LRU je Schicht:
K=8 -> 26,8 % Hits, K=16 -> 45,2 %, K=24 -> 51,5 %, **K>=32 -> 52,0 %** (max. 33 verschiedene Paare je Schicht).

### Gebaut (alles in `engine/src/gemma4/`, CMake unveraendert)

1. `pin_host_arena()` (`gemma4_gpu.cu:409`): `cudaHostRegister(host, bytes, ReadOnly|Portable)` auf der
   Placement-Arena; `GEMMA4_PIN=0` schaltet ab. Aufgerufen in `gemma4_main.cpp:327`, meldet
   `arena pin : cudaHostRegister ok (9277931520 B)`.
2. `enable_expert_cache()` (`gemma4_gpu.cu:417`): reserviert **K Blobs je Schicht im VRAM**
   (Blob = gate_up 1300992 B + down 1115136 B = **2416128 B**), prueft vorab `cudaMemGetInfo` und
   verkleinert K, bis es passt (Reserve 384 MiB); Slot-Verwaltung (`cache_id`, `cache_stamp`) liegt auf dem
   **Host**, die Gewichte im Geraet. Nebenstream (`cudaStreamNonBlocking`) + 8 `cudaEventDisableTiming`-Events.
   `GEMMA4_EXPERT_CACHE=<K>` (Default 128), `=0` stellt den 4c-Pfad wieder her.
3. Experten-Lane in `forward_layer`: pro Token/Schicht LRU-Pruefung der 8 Router-Experten; Treffer =
   keine Kopie, Miss = **eine `cudaMemcpyAsync` je Slice auf den Nebenstream**, Compute-Stream wartet per
   Event nur auf die wirklich gebrauchten Slots. Die 4c-Kette (gate_up matvec -> gelu_mul -> quant ->
   down matvec -> akkumulierte Gewichtung) bleibt unveraendert, sie liest nur aus residenten Slots.
4. M0-Zaehler und `prof_report()` am Ende jedes Decode-Laufs; `GEMMA4_DBG=1` fuer Fehlersuche.

**Double-Buffering:** bewusst nicht als Zwei-Stufen-Ganzer-Schicht-Kopie gebaut (q36-Muster
`stream_kick`, q36_engine.cu:3290), sondern als Resident-Cache mit Nebenstream — die Kopien ueberlappen
damit die Rechnung, ohne dass eine zweite 2,4-GiB-Buehne noetig waere. Der q36-Fall "ganze Schicht kopieren"
waere erst sinnvoll, wenn gar kein Cache passt; dann waere die Buendelung der 8 Slices zu einem
`cudaMemcpyAsync` der naechste Schritt (noch nicht gebaut).

### Bug, der gefunden und behoben wurde (dauerhafte Lehre)

Erster Cache-Lauf **dumped core** nach `arena pin`. Ursache: `std::fill` auf `cudaMalloc`-Zeigern
(`cache_id`/`cache_stamp` waren Device-Speicher, der Host hat sie direkt geschrieben).slots-Verwaltung muss
Host-Speicher sein (`std::vector`), nur die Gewichte sind Device-Speicher. Nach Umstellung laeuft alles.

## M3 — Timesharing-Fenster und Nachmessung

```
14:41:38  bash ~/.hermes/scripts/16gb_llms_down.sh   -> "keine" Strata-Prozesse, GPU 2996/16376 MiB frei=13,4 GiB
14:44:30  Lauf A  GEMMA4_PROF=1 GEMMA4_EXPERT_CACHE=0 GEMMA4_PIN=0   -> 7 pos in 1.13 s =  6.2 t/s   (4c-Referenz reproduziert)
14:44:40  Lauf B  GEMMA4_PROF=1 (K=128, Pin an)                      -> 7 pos in 0.45 s = 15.7 t/s   Cache: 788 Uploads / 892 Hits = 53.1 %
14:44:49  Lauf C  GEMMA4_PROF=1 GEMMA4_PIN=0 (K=128)                -> 7 pos in 0.50 s = 13.9 t/s   Pin bringt +13 %
14:44:58  Lauf D  GEMMA4_PROF=1 GEMMA4_EXPERT_CACHE=16 (Pin an)     -> 7 pos in 0.46 s = 15.1 t/s   nur 1.08 GiB VRAM, 844/836 = 49.7 %
14:45:08  Messungen fertig (Fenster bisher 3 min 30 s)
14:45:20  bash ~/.hermes/scripts/16gb_llms_up.sh   -> serve/server.py PID 2258598 gestartet
```

Befehl (jeder Lauf): `./build-gemma-gpu/strata --native /workspace/hermes/gemma-4/google_gemma-4-26B-A4B-it-Q2_K_L.gguf
--tokens-file journal/phase4-kernel/welle-4c-tokens.txt --decode 4 --gpu 0` (Logs:
`/work/hermes/home/.hermes/cache/scratch/gemma4k/4d-{A,B,C,D}*.log`).

**Token-Vergleich (alle vier Laeufe identisch, auch die Logits bitgleich):**

```
pos 0 tok 237323 logit 25.592134 | pos 1 tok 236881 logit 20.361517 | pos 2 tok 236888 logit 22.685179
pos 3 tok   108 logit 24.472176 | pos 4 tok  7243 logit 24.704048 | pos 5 tok 108 | pos 6 tok 10354
```

Referenz aus dem Brief: 237323 / 236881 / 236888 / 108 / 7243 — **5/5 getroffen** (pos4 7243 ist der
dokumentierte Near-Tie gegen CPU 236769; pos5/pos6 sind Greedy-Drift wie in 4c).

**Engine-Wiederkehr: bestaetigt.** `run_up.log` meldete bis ~551 s "still starting" (Laden der 47-GiB-Experten,
wie im Brief angekuerdigt bis zu 12 min). Dann: `serve/server.py` PID **2258598** laeuft,
`http://16gb:11435/v1/models` antwortet **HTTP 200** (350 B), GPU wieder **15278/16376 MiB** belegt.
Gesamtfenster down->Engine wieder erreichbar: 14:41:38 -> ~14:57:50 (16 min 12 s), davon nur **3 min 30 s**
mit Messarbeit — die restliche Zeit ist reines Engine-Laden ausserhalb des Fensters.

## VRAM-Realitaet auf der geteilten A4000

- Bei laufendem Engine: 15278/16376 MiB belegt, nur **0,43 GiB frei** -> ein Experten-Cache ist nur im
  Timesharing-Fenster moeglich.
- Im Fenster (Engine aus): 13,21 GiB frei nach `create()`; K=128 braucht **8,64 GiB** und passt;
  K=16 braucht **1,08 GiB** und kostet nur 0,6 t/s. **Faustregel fuer die nachsten Wellen: K=16 bis K=32 ist
  der gunstige Bereich** (unter 2 GiB, praktisch derselbe Satz), K=128 nur, wenn die Karte ganz frei ist.
- Andere Mieter auf der Karte: auch nach dem Engine-Down bleiben 2996 MiB belegt (TTS/STT).

## Blocker und offene Punkte

1. **M1 ist ein harter Blocker fuer die Gruppen-Lane:** SiLU statt gelu_tanh in `iq_kernels.cu` (2381/3096).
   Ohne Aenderung an der fremden Lane kann `native_expert_grouped` fuer Gemma-4 nicht benutzt werden.
   Moeglicher Ausweg (nicht gemacht): gate/up-Phase isoliert nutzen (`g_exp_phase == 3`, iq_kernels.cu:6805),
   dann eigene `gelu_mul_k` + `quantize_q8_1_rows` + `launch_down` — das waere ein eigener Zwischenschritt,
   kein Gewinn gegen den jetzigen Cache.
2. **PCIe haengt auf Gen1** (Max 3/4). Ein Gen-3/Gen-4-Link (oder ein anderer Slot/Riser) waere der
   groesste einzelne Hebel fuer den Warm-up: 4,25 GiB/s -> ~8 GiB/s halbierte die Anlaufzeit.
3. **Warm-up dominiert bei kurzem Decode:** 788 Uploads = im Wesentlichen jedes verschiedene Paar einmal.
   Bei laengerem Decode (Regel: `--decode` max 4) steigt der Satz ueber 15,7 t/s hinaus.
4. **Noch nicht angefasst (nachste Hebel, alle klein gegen den alten Hals):** k/v_proj+store 51 ms
   (groester GPU-Posten nach den Experten), Vokabel-Scan auf dem Host 17-19 ms (262144 long double-
   `log_softmax` pro Position), `head_logits` 17 ms.
5. `GEMMA4_DBG=1`-Ausgaben und die Chrono-Zaehler sind noch im Code (unschaedlich, nur mit Env aktiv).

## Dateien und Schalter

Neu/geaendert (Arbeitsbaum, **uncommitted**):

- `engine/src/gemma4/kernels/gemma4_gpu.hpp` (160 Z.) — M0-Profil-API (`prof_on`, `prof_report`, `prof_host`),
  M2-Cache-Felder (`cache_k`, `blob_bytes`, `cache` (VRAM), `cache_id`/`cache_stamp` (Host-Vektoren),
  Nebenstream + Events).
- `engine/src/gemma4/kernels/gemma4_gpu.cu` (702 Z.) — M0: `PBOUND` (205), `NSEC`/`SEC_NAME` (231),
  `prof_report` (257), Event-Erzeugung in `create()` (317), 9 Abschnittsgrenzen in `forward_layer`
  (491/497/505/525/537/551/561/...); M2: `pin_host_arena` (409), `enable_expert_cache` (417),
  LRU-Expertenpfad in `forward_layer`, `g_stamp` (246), `g_dbg` (248), Aufraeumen in `destroy()`.
- `engine/src/gemma4/gemma4_main.cpp` (728 Z.) — M0-Chrono im Decode-Loop (364/377/407),
  `pin_host_arena` (327), `enable_expert_cache` (332). `--cpu-forward` unveraendert erhalten.
- `engine/src/gemma4/kernels/gemma4_gpar.cu` (274 Z., neu) — M1-Paritaets-Harness Gruppen-Lane.
- `/work/hermes/home/.hermes/cache/scratch/gemma4k/` — `pin_test.cu`/`pin_test`, `gemma4_gpar`,
  `gpar-run.txt`, `gpar-run2.txt`, `4d-A_cache0_pin0.log`, `4d-B_cache128_pin.log`,
  `4d-C_cache128_pin0.log`, `4d-D_cache16_pin.log`, `run4d.sh`, `strata_m0`, `strata_m2`.

Umweltschalter: `GEMMA4_PROF=1` (Profil), `GEMMA4_EXPERT_CACHE=<K>` (Default 128, 0 = alter 4c-Pfad),
`GEMMA4_PIN=0` (Pinnen aus), `GEMMA4_DBG=1` (Fehlersuche auf stderr), `GEMMA4_CPU=1` / `--cpu-forward` (CPU-Pfad).

Bau: `ninja -C build-gemma-gpu strata` (3-4 Schritte, ~9 s). Warnungen weiterhin:
`NFF_E` unbenutzt (gemma4_gpu.cu:364) und `ck` unbenutzt (gemma4_gpu.cu:40) — harmlos.

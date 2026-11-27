# Phase 4 / Welle 4a — Kernel-Karte der bestehenden Experten-Matvec-Kernel

Stand: Baum `/workspace/hermes/gemma-4/mini_strata_clone`, Ast `agent/hermes-gemma4-0167`, HEAD `7104e3b46`.
GPU: RTX A4000 (sm_86), CUDA 12.8. Alle Zeilennummern beziehen sich auf diesen Stand.

---

## 0. Gemessene Geometrie — und eine Korrektur am Brief

Der Brief sagt "down Q5_K". **Gemessen ist der Down-Anteil Q4_0 (ggml-Typ 2).** Beleg aus der Modelldatei
`/workspace/hermes/gemma-4/google_gemma-4-26B-A4B-it-Q2_K_L.gguf` (Auslesen mit `gguf`-Python-Paket,
Größen gegen die Blockstrukturen in `engine/include/strata/quant/strata-quant-common.h` gerechnet):

| Tensor blk.0 | ggml-Typ | Shape | n_bytes | Slice/Experte (÷128) | Zeile |
|---|---|---|---|---|---|
| `ffn_gate_up_exps.weight` | **10 = Q2_K** | [2816, 1408, 128] | 166.526.976 | 1.300.992 B | 1408 Zeilen à 924 B = 11 × 84 B (11 ganze 256er-Blöcke) |
| `ffn_down_exps.weight` | **2 = Q4_0** | [704, 2816, 128] | 142.737.408 | 1.115.136 B | 2816 Zeilen à 396 B = 22 × 18 B (22 ganze 32er-Blöcke) |
| `ffn_gate_inp.weight` / `.scale` | 0 = F32 | [2816,128] / [2816] | — | — | Router |
| `ffn_down_exps.scale` | 0 = F32 | [128] | — | — | Skalar je Experte |

Rechnung, die Q5_K ausschließt: eine 704er-Zeile in Q5_K wäre `704/256 = 2,75` Blöcke —
`iq_row_bytes(13, 704)` liefert 352 B (nur 2 Blöcke), 2816 × 352 = 989.184 B ≠ 1.115.136 B.
Q4_0 passt exakt: 22 × `sizeof(block_q4_0)` = 22 × 18 = 396 B, 2816 × 396 = 1.115.136 B.
(ggml-Typnummern: `engine/include/strata/quant/types.hpp` — Q2_K=10, Q4_K=12, Q5_K=13, Q6_K=14, Q4_0=2, BF16=30.)

Damit ist die für Phase 4 maßgebliche Formkombination: **gate_up Q2_K (Zeilenlänge 2816) × down Q4_0
(Zeilenlänge 704)**. Q5_K bleibt als Randfall behandelt (Abschnitt 5), weil der Brief ihn nennt.

---

## 1. Die Einzel-Matvec-API (der Pfad, den ein einzelner Experte nimmt)

Header: `engine/include/strata/kernels/iq_kernels.hpp` (Namespace `strata::kernels`)

| API | Zeile im Header | Signatur / Semantik |
|---|---|---|
| `iq_row_bytes` | 20 | `size_t iq_row_bytes(int ggml_type, int64_t n)` — Bytes pro Gewichtszeile; **Ganzzahldivision** `n / qk` (Rumpf wird verworfen, siehe 5) |
| `quantize_q8_1_rows` | 23 | `void quantize_q8_1_rows(const float* x, int64_t n_rows, int64_t n_cols, void* y, void* stream)` — x → q8_1-Blöcke (36 B je 32 Werte). **x muss ein Gerätezeiger sein** (Hostzeiger → illegal memory access, im Harness beobachtet) |
| `iq_mmvq` | 26 | `void iq_mmvq(int ggml_type, const void* w, const void* x_q8_1, float* y, int n_in, int n_out, int ncols, void* stream)` — `y[c][r] = W[r] · x[c]`, eine Zeile `w` pro Ausgabe, Aktivblocke mit Stride `n_in/32` |
| `iq_dequant_f16` / `iq_dequant_f32` | 29/31 | Dequant für den Prompt-/Fallback-Pfad, verlangt `n` als Vielfaches von 256 |
| `iq_embed_rows` | 34 | Tabellenzeilen (Embeddings) → F32, `n_embd` Vielfaches von 256 |
| `iq_dequant_gu_f16` | 40 | gate+up in das interleaved F16-Layout des Prompt-Pfads |

Kernimplementierung `engine/src/kernels/cuda/iq_kernels.cu` (7972 Zeilen):

| Stück | Zeile | Was es ist |
|---|---|---|
| `STRATA_GU_FMTS` / `STRATA_D_FMTS` | 927 / 933 | Typen, für die es **Gruppen-Experten**-Kernel gibt. D-Liste enthält 13 (Q5_K) und 2 (Q4_0), GU-Liste enthält 10 (Q2_K) |
| `STRATA_MMVQ_FMTS` | 936 | Typen für den Einzel-Matvec-Pfad — enthält 10 (Q2_K) **und** 13 (Q5_K) |
| `Fmt<TY>` | 940 | `{qk, ipb, step}`: qk = Werte pro Block (256 bei K-Formaten, 32 bei Q4_0), ipb = Bytes pro Block |
| `row_dot<TY>` | 951 | Kern-Reduktion: Lane liest Blöcke `lane, lane+32, …` bis `nb = n_in / qk`, dann `warp_sum` |
| `mmvq_kernel<TY>` | 960 | grid `((n_out+3)/4, 1)`, block `(32, 4)` → 4 Ausgaben pro Block, 32 Lanes pro Ausgabe; `y[4*blockIdx.x + threadIdx.y]` |
| `vec_dot_q2_K_q8_1` | 596 | Q2_K·q8_1-Dot (dp4a-Kette) |
| `vec_dot_q5_K_q8_1` | 411 | Q5_K·q8_1-Dot |
| `Split<TY>` decode-once | 1490ff (`kSplit`), `Split<10>` ab 1517, `Split<13>` ab 1537 | `load()` dequantisiert die Gewichtsblöcke einmal in geteilten Speicher, `apply()` rechnet die Dot-Produkte |
| `g_old_kernels = env_on("STRATA_OLD_IQ_MMVQ")` | 3693 | erzwingt den alten pro-Spalte-dequantisierenden Kernel |
| `g_stage_grid_mmvq` | 3701 | Split-Only-Grid für die decode-once-Formate |
| `launch_mmvq<TY,NC>` | 3790 | Wahlschalter: Split-Formate → `mmvq_multi_kernel` (NC 1..8), sonst `mmvq_kernel` |
| `iq_mmvq` (Wirtsfunktion) | 5693 | Dispatch über `STRATA_MMVQ_FMTS`; Typ 10 → `launch_mmvq<10, …>`, Typ 13 → `launch_mmvq<13, …>` |
| `iq_row_bytes` (Fall 10 / 13 / 2) | 5663 / 5667 / ~5655 | `(n/256)*84`, `(n/256)*110`, `(n/32)*18` |
| `native_expert_supported` | 5806ff | Formprüfung der Gruppen-Lane (siehe 3) |
| `native_expert_layout` | 5812ff | Blob-Layout `[gate | up | down]` |
| `native_expert_grouped` | 7084ff | Gruppen-Experten-Lane; Dispatch `native_gu_fused_kernel<10>` (7210), `native_down_lds_kernel<13>` (7363) |
| `dq_q2_k` / `dq_q5_k` | 3297 / 3400 | Referenz-Dequant in derselben Datei; Dispatch 3588 (Fall 10) / 3592 (Fall 13) |

Zweite Kernel-Familie `engine/src/kernels/cuda/native_mmvq.cu` (4230 Zeilen, API `native_mmvq.hpp:153/155`):
`native_quantize_q8_1_kernel` 160, `native_q5_k_mmvq_kernel` 259, `native_q2_0_mmvq_kernel` 327,
`native_q3_k_mmvq_kernel` 423, `native_q4_k_mmvq_kernel` 611, `native_q6_k_mmvq_kernel` 746,
`native_small_mmvq_kernel` 858, `native_mmvq_multi_kernel` 1255.

Umwalters (aus `docs/native-mmvq.md`, im Code verifiziert): `STRATA_KQ_SPLIT=0` (Zeile 1490),
`STRATA_OLD_IQ_MMVQ=1` (Zeile 3693), `iq_set_old_kernels(bool)` (Zeile 5646).

---

## 2. Call-Sites

**q36-Lane (produktiver Expertenpfad, `engine/src/qwen35/q36_engine.cu`):**

| Zeile | Aufruf | Rolle |
|---|---|---|
| 1693 | `K::native_expert_supported(tg->type, td->type, g.n_embd, g.n_ff)` | Startprüfung je Schicht, **vor** jeder Allokation |
| 1698 | `K::native_expert_layout(...)` | legt Blob-Layout/Stride fest |
| 3181 | `K::native_expert_i8(...)` | int8-Route (wenig Zeilen, `q36_i8_chunk_takes`) |
| 3184 | `K::native_expert_grouped(...)` | Gruppen-Kernel-Route innerhalb derselben Verzweigung |
| 3206 | `K::native_expert_grouped(...)` | Standardroute (kein MMQ) |
| 3386 | `K::native_expert_grouped(...)` | Decode-/Batch-Pfad |
| 3482 | `K::native_expert_grouped(...)` | Hybrid-/Stream-Pfad |
| 1620, 2640, 2763, 2894 | `K::native_mmvq_supported` / `K::native_mmvq(...)` | dichte Projektionen (Attention, Shared Expert) |

**Gemma-4-Lane (`engine/src/gemma4/`):** `gemma4_main.cpp` — `expert_slice_bytes` 151, `ExpertPlacement` 103,
`gu_slice`/`dn_slice` 245/246, `stride` 258, `cudaMalloc` je Schicht 386–410. Gerechnet wird dort bisher über
die CPU-Brücke `gemma4_fwd.hpp`: `dot_row` 132 (nutzt `strata::quant::dequant_row`), `matvec` 147, `matvec_slice` 156.
**Die GPU-Kernel sind an die Gemma-4-Lane noch nicht angebunden** — sie existieren nur im q36/Prefill-Pfad.
Genau hier setzt Phase 4 an.

---

## 3. Formgrenzen bei 2816 / 704 (gemessen, nicht gelesen)

Regel aus `iq_kernels.cu:5806ff`:

```
qg > 0 && qd > 0 && iq_row_bytes(gu, n_embd) > 0 && iq_row_bytes(d, n_ff) > 0 &&
is_iq(gu) && is_iq(d) && n_embd % qg == 0 && n_ff % qd == 0 &&
n_embd % 256 == 0 && (n_ff * n_embd) % 256 == 0
```

Harness-Ausgabe (direkter Aufruf):

| Kombination | `native_expert_supported` |
|---|---|
| gate_up Q2_K × down **Q4_0**, 2816 × 704 | **1 (ja)** |
| gate_up Q2_K × down **Q5_K**, 2816 × 704 | **0 (nein)** — 704 % 256 = 192 |
| gate_up Q2_K × down **Q4_K**, 2816 × 704 | **0 (nein)** — 704 % 256 = 192 |

Layout `native_expert_layout(10, 2, 2816, 704)`: `gu_row=924`, `d_row=396`, `up_off=650496`,
`down_off=1300992`, `bytes=2416128`, `tail_off=0`. Das ist exakt die Scheibengröße, die
`gemma4_main.cpp:151` für gate_up (1.300.992 B) und down (1.115.136 B) zusammenrechnet —
die q36-Gruppen-Lane kann die Gemma-4-Experten also in ihrer eigenen Blobform aufnehmen.

Blockgrößen im Überblick: 2816 = 11 × 256 (Q2_K ganz), 704 = 22 × 32 (Q4_0 ganz),
704 = 2,75 × 256 (Q5_K **nicht** ganz).

---

## 4. Parität: GPU-Kernel gegen CPU-Referenz

Harness: `engine/src/gemma4/kernels/gemma4_kpar.cu` (neu, 230 Zeilen). Er lädt **eine** Expertenscheibe
blk.0/Experte 0 (gate_up 1.300.992 B + down 1.115.136 B), quantisiert die festen Testvektoren
`x[2816]` (Seed 20261126) und `h[704]` mit demselben `quantize_q8_1_rows`-Kernel und vergleicht
`iq_mmvq` mit der CPU-Referenz, die denselben Referenz-Dequantizer benutzt wie `gemma4_fwd.hpp`
(`strata::quant::dequant_row`) und `dot_f32` wörtlich aus dieser Datei übernimmt.

Rohausgabe: `journal/phase4-kernel/parity-run.txt` (Kopie: `/work/hermes/home/.hermes/cache/scratch/gemma4k/parity-run1.txt`).

| Vergleich | n | bitgleich | max Abs-Diff | max Rel-Diff | Cosine |
|---|---|---|---|---|---|
| gate_up Q2_K: neuer `mmvq_multi_kernel` vs. alter `mmvq_kernel` (`STRATA_OLD_IQ_MMVQ`-Pfad) | 1408 | **1408/1408** | 0,0 | 0,0 | 1,0000000000 |
| gate_up Q2_K: GPU vs. CPU (Dequant × **q8_1**-Aktivierung) | 1408 | 88/1408 | **2,503e-06** | 2,090e-04 | **1,0000000000** |
| gate_up Q2_K: GPU vs. CPU (Dequant × rohe F32-Aktivierung) | 1408 | 0/1408 | 1,366e-02 | 1,604e+00 | 0,9999861623 |
| down Q4_0: GPU vs. CPU (Dequant × **q8_1**-Aktivierung) | 2816 | 377/2816 | **9,537e-07** | 1,684e-04 | **1,0000000000** |
| down Q4_0: GPU vs. CPU (Dequant × rohe F32-Aktivierung) | 2816 | 0/2816 | 1,405e-02 | 1,856e+00 | 0,9999860612 |

Lesart:
- **Der Kernel-Dequant ist referenzgleich.** Gegen dieselbe q8_1-Aktivierung gerechnet bleibt die
  Abweichung rein float-rounding (≤ 2,5e-6 absolut, Cosine 1,0 auf 10 Stellen). Die Kernel-Arithmetik
  (dp4a-Ketten, `dm`-Halbpräzision, `warp_sum`-Reihenfolge) reproduziert die Referenz.
- Bit-Identität gibt es dort nicht, weil der Kernel in einer anderen Summenreihenfolge addiert
  (32 Lanes + `warp_sum`) als die 4-Wege-Akkumulation von `dot_f32`.
- Die Zeile "rohe F32-Aktivierung" ist **kein Kernel-Fehler**: sie zeigt die q8_1-Quantisierung der
  Aktivierung selbst (Cosine 0,999986). Ein CPU-Vergleich muss die q8_1-Antastung nachbilden, sonst
  vergleicht man zwei verschiedene Funktionen.
- Neuer vs. alter Matvec-Kernel ist bit-identisch — bestätigt die Aussage aus `docs/native-mmvq.md`,
  dass decode-once/Split die Ergebnisse nicht verändert.

VRAM: vor `cudaMalloc` 553,6 MiB frei, nach Allokation 549,6 MiB, am Ende 547,6 MiB — der Harness selbst
belegt **unter 10 MiB** (CUDA-Kontext der Karte nicht mitgezählt). Der produktive Engine-Prozess
(pid 3819443, Port 8080) lief unverändert weiter.

Zweite Kontrolle: `STRATA_KQ_SPLIT=0` (Split/decode-once ausgeschaltet, also der nackte `mmvq_kernel`)
produziert eine zur Ersten **bit-identische** Ausgabe — aufbewahrt als
`journal/phase4-kernel/parity-run-split0.txt`. Rohergebnisse als F32-Arrays liegen in
`/work/hermes/home/.hermes/cache/scratch/gemma4k/{gpu,cpu}_{gateup_q2k,down_q40}.bin`.

---

## 5. Test Zeilenlänge 704 mit partiellem 256er-Block (Q5_K)

Künstliche Q5_K-Zeile (3 Blöcke = 768 Werte, mit PRNG gefüllt), Aktivvektor 768 Werte,
`iq_mmvq(13, …, n_in, 1, 1)` für `n_in = 704 / 512 / 768`:

| n_in | GPU-Ergebnis | CPU-Referenz |
|---|---|---|
| 704 | **-30548,4355** | dot über 512 Werte: -30543,6191 |
| 512 | **-30548,4355** (bitgleich zu 704) | — |
| 768 | -17249210 | dot über 768 Werte: -17245016 |

Ergebnis: **704 verhält sich bit-identisch zu 512.** Die Kernel-Lesart ist
`nb = n_in / qk` (Ganzzahldivision, `row_dot` Zeile 951) und `iq_row_bytes(13,704) = 352 B = 2 Blöcke`
(Zeile 5667) — der partielle dritte Block wird **nicht gelesen, nicht angerechnet, nicht gemeldet**.
Die CPU-Referenz `dequant_row` rechnet dagegen über alle 704 Werte (Differenz 4,816).

Konsequenz für Phase 4:
1. Für down-Zeilen der Länge 704 sind 256er-Formate (Q5_K, Q4_K, Q3_K, IQ-Formate) **unbrauchbar**:
   sie würden stillschweigend auf 512 Werte gekürzt (und `native_expert_supported` verweigert sie ohnehin).
2. Das Modell nutzt dafür Q4_0 (32er-Blöcke, 704 = 22 × 32) — das ist die einzige im Modell vorhandene
   K-Form, die 704 exakt abdeckt, und sie funktioniert (Paritätstabelle oben).
3. Wer trotzdem Q5_K/Q4_K bei 704 will, braucht entweder eine Rumpf-Spalte (Tail-Block) oder
   Padding der Zeilenlänge auf 768 — beides wäre eine Kernel-/Layoutänderung, keine Option dieser Welle.

---

## 6. Reproduktion

```bash
cd /workspace/hermes/gemma-4/mini_strata_clone
uv run engine/src/gemma4/kernels/extract_expert.py          # Scheibe + Testvektoren -> scratch/gemma4k
nvcc -O2 -arch=sm_86 -std=c++17 -Iengine/include \
     engine/src/gemma4/kernels/gemma4_kpar.cu \
     build-gemma-gpu/libstrata_kernels.a build-gemma-gpu/libstrata_quant.a \
     -o /work/hermes/home/.hermes/cache/scratch/gemma4k/gemma4_kpar -lcudart
/work/hermes/home/.hermes/cache/scratch/gemma4k/gemma4_kpar
```

(CMakeLists.txt wurde nicht angefasst; der Harness wird manuell gegen die fertigen
`build-gemma-gpu`-Bibliotheken gebaut.)

## 7. Offene Punkte für Welle 4b

- `native_expert_grouped` (Zeile 7084) ist die eigentliche Experten-Lane und für 2816/704 mit
  Q2_K×Q4_0 **freigeschaltet** (Abschnitt 3). Ihr Paritätstest braucht ein Gruppen-Gerüst
  (`grp_ptr`, `grp_start`, `n_groups`, `ent_tok`, `ent_dst`, `native_expert_scratch_bytes`) —
  aufwendiger als der Einzel-Matvec, aber der entscheidende Beweis für die Anbindung.
- Anbindung in `gemma4_main.cpp`: die Scheiben liegen dort schon als `gu_slice`/`dn_slice`
  (Zeilen 245/246) und als `stride` (258) — der Weg in die q36-Blobform `[gate|up|down]`
  (`up_off = 650496`, `down_off = 1300992`) ist reine Umschichtung, keine Konvertierung.
- Router (`ffn_gate_inp`, F32) und `ffn_down_exps.scale` sind nicht Teil der Kernel-Karte;
  sie bleiben F32/CPU.

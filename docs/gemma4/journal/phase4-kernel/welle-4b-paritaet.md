# Welle 4b — Schicht-fuer-Schicht-GPU-Forward mit CPU-Paritaet (Gemma-4 26B-A4B)

Datum: 2026-11-26. Baum: `mini_strata_clone`, Ast `agent/hermes-gemma4-0167` (HEAD 7104e3b46, keine Commits, nur untracked `engine/src/gemma4/kernels/`). GPU: RTX A4000 sm_86, produktiver Engine-Prozess ungestoert.

## Meilensteintabelle

| Meilenstein | Erreicht? | cos-Zahlen | Top-8 / Argmax | Blocker |
|---|---|---|---|---|
| M1 SWA-Schicht 0 (attn_q Q6_K, 8x256, Fenster 1024, attn_v, RoPE 1e4) | JA | attn_out cos=0.9999829, Schichtausgang cos=0.9999181 (pos0..3) | Top8 IDENTISCH (maxWeightDiff 6.0e-04) | keiner |
| M1b SWA-Schicht 3 (attn_q Q2_K) — Zusatzbeweis | JA | attn_out cos=0.9999835, Schichtausgang cos=0.9999749 | Top8 IDENTISCH (maxWeightDiff 2.3e-03) | keiner |
| M2 FULL-Schicht 5 (2x512, V=K, RoPE 1e6 + rope_freqs) | JA | attn_out cos=0.9999864, Schichtausgang cos=0.9999696 | Top8 IDENTISCH (maxWeightDiff 1.2e-03) | keiner |
| M3 alle 30 Schichten + lm_head + Softcap vs CPU-Logitdump | JA (6/7 Argmax; alle cos_lp >= 0.9985) | cos_lp: pos0 0.99969, pos1 0.99847, pos2 0.99918, pos3 0.99919, pos4 0.99956, pos5 0.99967, pos6 0.99988 | Argmax MATCH an pos0..3,5,6 (237323, 236881, 236888, 108, 20470, 236764); pos4 GPU=7243 vs CPU=236769 | pos4 ist dokumentierter Near-Tie: das llama.cpp-Orakel waehlt dort ebenfalls 7243 (journal/gemma4-ref-parity.md) |

Akzeptanzkriterien: M1/M2 cos >= 0.9999 + identische Top-8 — erfuellt. M3 cos_lp >= 0.99 — an allen 7 Positionen erfuellt; Argmax-Match 6/7, der Ausfall pos4 ist ein in Welle 3 bekannter intrinsischer Tie (Referenz-vs-Orakel divergiert dort genauso).

## M3-Router-Vergleich gegen `p3_q_hallo_router.log`

158/210 Top-8-Mengen identisch; 1618/1680 (96,3 %) aller Experten gemeinsam. Abweichungen sind fast ausschliesslich Einzel-Austausche (7/8 gemeinsam) an der 8./9.-Rang-Grenze — MoE-Router-Drift durch Q8_1-Aktivierungsquantisierung, kein Strukturfehler. Pro Position: pos0 28/30, pos1 22/30, pos2 20/30, pos3 18/30, pos4 24/30, pos5 20/30, pos6 26/30 identische Top-8.

## VRAM (A4000, produktiver Engine laeuft weiter)

- nach dev_init: frei 541,6 MiB (persistent ~10 MB inkl. KV 30x8x7x512 F32 je K/V)
- Spitze (FULL-Schicht 5, attn_output Q4_K 13 MB live): frei 525,6 MiB → **Spitze ~26 MB < 150 MB Budget** ✓
- Experte gu+dn live: frei 537,6 MiB; nach cudaFree aller Buffer: frei 551,6 MiB (vollstaendig zurueck)

## Harness

- `engine/src/gemma4/kernels/gemma4_lpar.cu` — M1/M1b/M2/M3 in einem Programm; dichte Projektionen: `native_mmvq` fuer Q6_K (attn_q, 14 Schichten) und Q8_0 (attn_k/attn_v), `iq_mmvq` fuer Q4_K (attn_o), Q2_K (ffn_gate/up), Q4_0 (ffn_down, 22 32er-Blocke — 704er-Fallstrick umgangen); Experten: gate_up Q2_K-Slice + down Q4_0-Slice pro ausgewaehltem Experten, nach Gebrauch cudaFree. Aktivierungsquantisierung `quantize_q8_1_rows` (Geratezeiger!). CPU-Referenzpfad arithmetisch wortgetreu aus `gemma4_fwd.hpp` (dot_f32-Additionsordnung, double-RMS-Norm, F16-KV-Rundung, rope_neox mit rope_freqs nur FULL). RoPE/Attention/Norm-Mathematik aus fwd.hpp abgeschrieben; `gemma4_ref.cpp` und `build-gemma-cpu` nicht angefasst.
- `engine/src/gemma4/kernels/gemma4_manifest.py` (PEP-723, stdlib) — GGUF-Header-Parser, schreibt `scratch/gemma4k/manifest.tsv` (658 Tensoren, Offsets) + `geometry.json`; Datenabschnitt ab Byte 15824064.
- Bau: `/usr/local/cuda/bin/nvcc -O2 -arch=sm_86 -std=c++17 -Iengine/include engine/src/gemma4/kernels/gemma4_lpar.cu build-gemma-gpu/libstrata_kernels.a build-gemma-gpu/libstrata_quant.a build-gemma-gpu/libstrata_core.a -o scratch/gemma4k/gemma4_lpar -lcudart` (libstrata_core.a wegen row_bytes/dequant noetig).
- Laeufe: M1/M1b/M2 je < 20 s, M3 (7 Positionen x 30 Schichten + lm_head) 8,0 s. Logit-Ausgabe: `scratch/gemma4k/m3_logits.bin`, Router-Zeilen: `scratch/gemma4k/m3_router.log`. Debug-Schalter `LPAR_DEBUG=1`.

## Gefundene und behobene Fehler (alle im Harness, nicht in der Referenz)

1. `rope_k` ohne `blockIdx.x*n_rot` — RoPE griff fuer alle Koepfe in denselben Vektor.
2. CPU-`matvec_cpu` Typ 0: `w + r*n_in` auf `uint8_t*` verschob Bytes statt Floats — Router-Zeilen 1..127 falsch gelesen (scores[0] stimmte, Rest nicht). Fix: `(const float*)w + r*n_in`.
3. Vergleich `attn_out`: CPU verglich Nach-wo-Vektor gegen GPU-vor-wo. Fix: CPU-Wert vor `attn_output`-Matvec greifen.
4. M3: `output_norm.weight` als HOST-Vektor an `rms_norm_gpu` gegeben → illegal memory access (compute-sanitizer-Fund: rms_norm_k mit Hostzeiger). Fix: erst `upload_b` in `D.normw`.
5. M3: KV-Puffer einmalig fuer alle 30 Schichten — Schicht 29 ueberschrieb Schicht-0-KV; ab pos1 las jede Schicht fremde KV (pos0 blieb korrekt, Router ab pos1 eingebrochen). Fix: KV pro Schicht (Offset `l*8*cap*HD_FULL`).
6. `SEQ_HALLO` Teacher-Forcing falsch: pos3..6 waren um 3 Positionen verschoben (237323/236881 sind Vorhersagen von pos0/pos1, keine Eingaben). Korrekt: `{2, 45890, 30335, 236888, 108, 236769, 20470}` — Vorhersage von pos N-1 speist pos N. Danach 6/7 Argmax-Match.

## Bewertung / naechste Schritte

- Der GPU-MMVQ-Pfad (Q8_1-Aktivierungen) reproduziert die F32-CPU-Referenz pro Schicht auf cos ~0.99992..0.99999; ueber 30 Schichten akkumuliert das zu Logit-drift cos_raw 0.71..0.99, aber log-softmax-weich (cos_lp >= 0.9985) und greedy-stabil bis auf den bekannten pos4-Tie.
- Router-Einzel-Austausche an der 8./9.-Grenze erklaeren den pos4-Wechsel: GPU und Orakel waehlen dort denselben Token.
- Fuer Welle 5: identische Paritaet ueber die 704er-Expertenscheiben ist bereits aus 4a bitwise belegt; die verbleibende Drift sitzt in der Aktivierungsquantisierung der dichten Pfade — Kandidaten: F32-GEMV fuer attn_o/Router-Vorverarbeitung oder hoeherauflösende Aktivierungsquantisierung, falls der Engine-Pfad pos4-Ties vermeiden soll.

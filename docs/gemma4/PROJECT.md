# Gemma 4 26B-A4B in mini_strata — Projekt

Start: 25.11.2026. Kandidat: `/workspace/hermes/gemma-4/google_gemma-4-26B-A4B-it-Q2_K_L.gguf` (11,13 GB, MoE 128-Experts top-8, SWA+Full-Attention-Hybrid).

## Lieferbasis
- **`/workspace/hermes/gemma-4/mini_strata_clone`** = frischer Gitea-Klon `pott/mini_strata` main `366f87c7b`, Engine **0.1.67**. (q36-Pfad, model_family.hpp und src/kernels byte-identisch zu strata_clone 0.1.66 — verifiziert per diff -rq.)
- Arbeitsast geplant: `agent/hermes-gemma4-0167` (Lane-Regel: Hermes schreibt auf eigenen Ast, Merge auf main nach Pruefung).
- Referenz-Quelle fuer Semantik: vendiertes llama.cpp im Engine-Baum (`engine/third_party/strata-llama/src/models/gemma4.cpp`) — dort existiert gemma4 bereits als llama-Architektur.

## Kernunterschiede Gemma4 vs. q36 (aus Header-Scan, journal/gguf-facts.md)
| | q36 (Qwen3.6-35B-A3B) | Gemma 4 26B-A4B |
|---|---|---|
| Layer | 40 (10 full + 30 GDN) | 30 (5 full + 25 SWA-Fenster 1024) |
| hidden | 2048 | 2816 |
| Experten | 256, top-8, FFN 512, gate/up getrennt | 128, top-8, FFN 704, **gate_up fused [2816,1408,128] Q2_K**, down Q4_0 + per-Expert .scale |
| shared FFN | — (in dense) | 2112 (Q2_K/Q4_0) |
| head_dim | 256 | 256 (SWA) / 512 (full), head_count_kv pro Layer |
| RoPE | einer | zwei Saetze (1e6 full / 1e4 swa) |
| Extras | MTP nextn | QK-Norm, logit softcap 30, 7 Normen + layer_output_scale pro Layer, tied embeddings, kein v-Tensor in Full-Layern (klaeren!) |
| Router | softmax top-8 (q36-Implementierung) | ffn_gate_inp F32 + .scale — Semantik aus llama.cpp ubernehmen |

## Budget (Hochrechnung)
Experten 9,28 GB Host-RAM (Hybrid), dichte Seite ~1,84 GB VRAM, KV ~300 MB bei 8k **nur wenn SWA-Fenster implementiert wird** (sonst ~1,1 GB). klapp 4 GB: machbar, aber eng — Fenster-KV ist Pflicht, kein MTP.

## Abschau-Referenz (Nutzerfund, 25.11.2026, verifiziert)
- **Atomic-Engine** (`/workspace/hermes/atomic_engine`, llama.cpp-Fork AtomicBot-ai/atomic-engine, Branch engine-development fb69fff02; Gitea pott/atomic_engine_lokal): CUDA-sm86-Build `build-cuda86/bin/llama-server` startet dasselbe Gemma-4-GGUF: `-ngl 99 -cmoe --no-op-offload -fa on -ctk/-ctv q4_0`, Load ~3 s, Prefill ~43 t/s, Decode 22–29 t/s.
- Atomic's `src/models/gemma4.cpp` (694 Z.) **unterscheidet sich** von der vendierten Strata-llama-Version — eigene/neuere Implementierung, Kartierung laeuft (Subclient deleg_dbbb565b → journal/atomic-gemma4-map.md).

## Phasen
1. [x] GGUF-Scan → journal/gguf-facts.md
2. [→] Engine-Karte q36 (Subclient sa-0) → journal/q36-engine-map.md
3. [→] Gemma4-Semantik llama.cpp (Subclient sa-1) → journal/gemma4-architecture.md
3b. [→] Atomic-Implementierungskarte (Subclient sa-0-b666f917) → journal/atomic-gemma4-map.md
4. [x] Integrationsentscheid: **eigener src/gemma4-Zweig im q36-Geruest** (Begruendung in journal/q36-engine-map.md Summary: place_experts/E.ecpu form-neutral; fused gate_up passt gu-Blob-Adressierung [2FF,N]; Q2_K/Q4_0 schon in GU/D-Listen; Attention-Kernels HD512/256+SWA und Router-Templates (128,8) sind Neuland; GDN faellt weg, MTP nicht needed)
5. [→] Implementierung Welle 1: Engine-Skelett 'Nur Laden' (Subclient deleg_6c6524fe, Ast agent/hermes-gemma4-0167) + Tokenizer gemma4 (Subclient deleg_c0e06b57, Ast agent/hermes-gemma4-tokenizer in tok_work) — laeuft
5b. [→] Atomic-Karte (deleg_dbbb565b) — laeuft
6. [ ] Bau sm_86 im Hermes-Container, Parity-Test (GPU vs. CPU-Referenz, native_expert_parity-Rezept), dann Live-Test auf 8gb (Testport), Messung Prefill/Decode
7. [ ] klapp-Rollout nur nach Messvergleich (Strata-Update-Regel), mit Rueckweg

## Offene Fragen — beantwortet (Atomic-Karte 25.11., journal/atomic-gemma4-map.md)
- **attn_v fehlt in Full-Layern: V = K** (`Vcur = Kcur`, dann separate RMSNorm; gemma4.cpp:322-333)
- Fused gate_up: ein `mul_mat_id`, Schnitt in der Mitte (gate 0..703, up 704..1407) — bestaetigt Kompatibilitaet mit Strata-gu-Blob [2FF,N]
- Router exakt: `rms_norm(attn_out)/sqrt(2816) * gate_inp.scale -> gate_inp -> softmax -> argsort_top_k(8) -> Gewichte/Summe (F16-Clamp 6.1e-5)`; GEGLU; down Q4_0; shared FFN parallel addiert (gemma4.cpp:391-418)
- `layer_output_scale`: Mul [1] nach post-FFN-Residual; Softcap `30*tanh(logits/30)` nur final (505-509)
- **-cmoe = --cpu-moe**: Regex `\.ffn_(up|down|gate|gate_up)_(ch|)exps` -> CPU-Buffer — das ist exakt mini_stratas Hybrid-Idee (9,3 GB Experten im Host)
- Atomic-CUDA hat **keine** eigenen MoE-Kernel: upstream mul_mat_id (Q2_K decode <=7 Tokens MMVQ, prefill MMQ); FA-SWA = Maske ab p-1023 + kv_rows-Gather; head_dim 512 ok
- KV-Design Referenz: **iSWA = zwei Cache-Instanzen**, SWA-Groesse PAD(min(n_ctx, 1024*n_seq+n_ubatch),256) (llama-kv-cache-iswa.cpp:71-74)
- gemma4-assistant = MTP-artiger Drafter mit geteiltem KV — in unserem GGUF **nicht vorhanden** (kein nextn), spaeter optional fuer Speculative Decoding

## Phasen-Status (26.11.2026, 10:35)
- Phase 1 Karten: FERTIG (gguf-facts, q36-engine-map, gemma4-architecture, atomic-gemma4-map)
- Phase 2 Skelett 'Nur Laden': **FERTIG** (Commit 5daacaef1, Exit 0, Hybrid-Plaetzung bewiesen, Layout-Test 32/32)
- Phase 2b Bruecke Referenz-Forward -> Engine-Pfad: **FERTIG** (Commit 7104e3b46; gemma4_fwd.hpp 611 Z., Beweislauf 237323/236881/236888/108/236769; Vater verifiziert)
- Phase 3 Abschluss Paritaetstabelle + Near-Tie: **FERTIG** (journal/gemma4-ref-parity.md; Quoting-Artefakt aufgeklaert; Abnahmekriterium cos_lp>=0.99 + Argmax auf Nicht-Near-Tie-Positionen)
- GGUF-Metadaten-Audit 26.11. per gguf-Paket: Muster SSSSSFx5 (Full: 5,11,17,23,29), head_kv 8/2, RoPE 1e6/1e4, Vokabul 262144 bos=2 add_bos=True, Softcap nur final 30, KV-Type-Feld u32 — alles konsistent mit Referenz/Phase-1, keine Korrektur noetig
- Phase 4 CUDA-Kernel (Attention 512/256+SWA-Fenster, Router, fused-Expert mit .scale, Softcap): **Welle 4a FERTIG 26.11.** (Kind deleg_e8f0dc07, Vater per gguf-Paket nachgemessen): Kernel-Karte `journal/phase4-kernel/kernel-map.md`; Matvec-Paritaet an echter Scheibe: mmvq alt/neu 1408/1408 bitgleich, GPU-vs-CPU maxAbs 2,5e-6 (gate_up Q2_K) / 9,5e-7 (down), Cosine 1.0. **Korrekturen:** down-Experten sind Q4_0 (nicht Q5_K); 256er-Formate schneiden Zeilenlange 704 stillschweigend ab (nur 32er-Formate passen); dichte Formate gemischt (attn_q Q6_K/Q2_K, k/v Q8_0, o Q4_K, Router F32). Harness: engine/src/gemma4/kernels/gemma4_kpar.cu (nvcc-Handbau, untracked). **Welle 4b FERTIG 26.11.** (Kind deleg_6edbabf2, Vater verifiziert): GPU-Schichtforward paritätsgleich — SWA/Full cos 0.99992–0.99998, alle 30 Schichten + lm_head + Softcap: cos_lp 0.9985–0.9999 an allen 7 Positionen, Argmax 6/7 (pos4 = bekannter Near-Tie, GPU = Orakel 7243); Router 158/210 Top-8 identisch (Rest 8./9.-Rang-Grenze); VRAM-Spitze 26 MB. Journal `welle-4b-paritaet.md`, Harness `gemma4_lpar.cu` + `gemma4_manifest.py`. klapp verifiziert: A2000 Laptop 4 GB **sm 8.6** (sm_86-Bau passt), 30 GB RAM; token_embd Q8_0 748 MB; klapp-Budget dichte+Embedding+KV ≈ 1,9 GB. Welle 4c **FERTIG 26.11.** (Kind deleg_54b2ea35, Vater verifiziert + committet `0bdd8d7db`): `gemma4_gpu.hpp/.cu` in `strata_gpu_engine.cmake`, `run_gpu_forward` in `gemma4_main.cpp` (+235 Z., `--cpu-forward` erhalten); erster GPU-Lauf auf A4000 im Timesharing-Fenster: Tokens 237323/236881/236888/108/7243 (pos4=Near-Tie), **6,2 t/s**, Load 0,39 s, Engine danach wieder da (HTTP 200). INFRA-FALL behoben: 16gb-Konfig `strata-IQ3_XXS_v7_256k.json` zeigte auf gelöschtes `/home/pott/models16gb` — Kind setzte Symlink → `models/IQ3_XXS`, Neustart verifiziert; Ursache der Löschung unklar. Welle 4d **FERTIG 26.11.** (Kind deleg_c9dffe6b, Vater verifiziert + committet `e21d1b725`): GPU-Decode **6,2 → 15,7 t/s** (LRU-Experten-Cache im VRAM + `cudaHostRegister`; K=16: 15,1 t/s bei 1,08 GiB — günstiger Bereich K=16–32), Tokens unverändert korrekt. HARTER BLOCKER: `native_expert_grouped`-Lane für Gemma-4 unbrauchbar (SiLU statt gelu_tanh, maxAbs 2,36e6; `sm86_down_ws_ok` will n_ff 640 ≠ 704). INFRA-BEFUND: PCIe der A4000 auf **Gen1** (Max 3/4) → nur 4,25 GiB/s. Journal `welle-4d-tempo.md`. Phase 4 damit KERNFERTIG (Integration + Tempo); Phase 5 in Arbeit; GPU-Bau fertig (26.11. 10:54, build-gemma-gpu: `strata` 99,8 MB, 143/143, `libstrata_gemma4.a` + `gemma4_main.cpp.o` eingebunden; Schalter ist `STRATA_ENABLE_CUDA=ON` + `CMAKE_CUDA_ARCHITECTURES=86`, NICHT GGML_CUDA; `strata-gemma4fwd` ist CPU-only by Design, im GPU-Bau steckt der Gemma4-Einstieg im Engine-Ziel `strata`)
- Phase 5 Serve-Anbindung + Messung: **Welle 5 FERTIG 26.11.** (Kind deleg_f503175e): Gemma-4 real auf klapp: Tokens korrekt 5/5, **12,3 t/s** (Cache K=16 + Pin, VRAM-Spitze 3190/4096 MiB, RAM 20/30 GB, PCIe Gen4). Journal `journal/phase5-klapp/welle-5-klapp.md`. OFFENER NACHWEH erledigt: RustDesk-Sitzung vom Nutzer geschlossen (26.11., ~16:00), Engine exakt neu gestartet (serve 1094951, Kontext 51536 unveraendert), verifiziert HTTP 200 status=loaded. Skill `klapp-engine-vram-headroom`
- Phase 6 Coding-Qualitaetsvergleich (Nutzerentscheid 25.11.): zwei Endpunkte, gleiche Aufgaben — 2gb Qwen3.8-Flash-Next (Flaggschiff) vs. Gemma4 Q5_K_M auf 8gb mini_strata. Budget gepraeft: 8gb hat 62 GB RAM (43 verfuegbar), 1,2 TB Disk, Q5_K (ggml 13) ist in STRATA_D_FMTS (iq_kernels.cu:933) — lauffaehig; erwarteter Decode ~15-25 t/s (Q2_K_L waere das Speed-Tier). Q5_K_M-Datei (~20 GB) ist heruntergeladen, Ablageort im LAN noch unklar (nicht gefunden: /workspace, 8gb ~/, 16gb ~/, Windows Downloads+D:)
- ~~attn_v fehlt in den 5 Full-Layern~~ → beantwortet: V = K (siehe oben)
- ~~fused gate_up: Adaptionsweg~~ → beantwortet: Schnitt in der Mitte, passt zu gu-Blob
- .scale: in unserem GGUF existieren nur `ffn_down_exps.scale` (= router.per_expert_scale, wird auf den down-Ausgang angewandt) und `ffn_gate_inp.scale` (Router-Eingangs-Skala) — kein gate_up_exps.scale
- strata_tokenizer.py: gemma4-Zweig → **FERTIG** (25.11., Commit 0ef8c5801 auf agent/hermes-gemma4-tokenizer in tok_work; 136/136 Orakel-Ids, 47/47 Roundtrips; Pack in /workspace/hermes/gemma-4/tokenizer_gemma4/; Merge in den Lieferbaum zusammen mit dem Engine-Skelett, dabei setup.py-Manifest-Hash pruefen)

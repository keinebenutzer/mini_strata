# Ideen-Karte: Streaming-Architektur (25.11.2026, Nutzerideen — gesichert, Nutzung offen)

## Idee 1: Zero-Copy über cudaHostRegister auf der RAM-Disk
- GGUF-Tensorregionen der RAM-Disk einmal pinnen, dann Host→VRAM per cudaMemcpyAsync: echtes DMA ohne CPU-Zwischenkopie, Überlappung "Compute Schicht N / Laden Schicht N+1".
- Einordnung: Bringt keine höheren GB/s (Flaschenhals PCIe, A4000 Gen3 ~10–12 GB/s praktisch), sondern den Wegfall des Staging-Umwegs und echte Pipeline-Überlappung.
- **Harte Klammer im Container:** `ulimit -l` = 8 MB. cudaHostRegister über große Regionen schlägt ohne CAP_IPC_LOCK / `--ulimit memlock=-1` still fehl. Vor jedem Spike: Image-Start mit memlock unlimited prüfen.
- Nur page-aligned Tensorregionen pinnen, nicht die ganzen 44 GB; Pinning-Kosten einmalig (~1 s/GB).

## Idee 2: Kern statisch im VRAM, PLE auf RAM-Disk (Gemma 4 E4B)
- Transformer-Kern (~2,6 GB) bleibt dauerhaft im VRAM; nur die Per-Layer-Embeddings liegen auf der RAM-Disk.
- Traffic pro Token: 30 Layer × 2816 × 2 B ≈ 170 KB (mit Fenster-Conv das Vierfache) → ~5 MB/s bei 30 t/s = 0,05 % der PCIe-Bandbreite. Prefill 1000 Token ≈ 170–340 MB, überlappbar.
- Kern + KV + Aktivatoren passen auf 16 GB; die Embedding-Tabelle ist riesig auf Platte, winzig im Traffic. Das ist das Experten-Tiering-Konzept, nur für Embeddings.
- Falle: keine Null-Kopie-Kleinzugriffe aus dem Kernel (PCIe-Latenz). Stattdessen pro Lookup ein gebündelter cudaMemcpyAsync der Scheibe `token_id × hidden`, vorgelegt während der Vorgängerschicht rechnet. Selbst unüberlappt ~30 µs pro 300 KB — rauschfrei.

## Status
- Noch nicht umgesetzt, nicht vermessen. Vorgeschlagener Spike (1 h): memlock anheben, 4 GB registrieren, 1000× 300 KB async kopieren, Zeit messen; dann Entscheidung für die gemma4/PLE-Schiene in mini_strata.
- Nutzerhaltung (25.11.): Jede Idee verdient Beachtung; ob Nutzung oder Verwerfung, entscheidet die Messung — A4000-Sonderfälle sind dabei nachrangig, Ziel ist mini_strata.

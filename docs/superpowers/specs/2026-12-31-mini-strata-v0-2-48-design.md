# Mini-strata v0.2.48 nach dem Nachtkonzept — Designvorschlag

## Ziel
Upstream Strata v0.2.48 (Commit `0ad1f3d24`, Engine 0.1.100) einschließlich der neuen Tensor-Parallelität in einen neuen Fork-Lane übernehmen. Dabei alle Fork-Funktionen und der lokale MiniCPM5-Think-Cap `f293cfae7` erhalten; jede Familienkonfiguration muss `reasoning_effort="low"` und eine Token-Kappe tragen.

## constraints und Nicht-Ziele
- Der bereits genehmigte Nachtvertrag bleibt unverändert.
- Keine GPU Starts oder GPU-Tests; CPU-Gates sind der erste QS-Schritt.
- Keine Vertragsänderungen, keine Lane-Aeste auf den Remotes.
- Main-Push, Tags und GitHub-Release bleiben Auslieferungsschritte; der manuelle Main-Push bleibt beim Nutzer.

## Approaches
1. **Upstream-Merge in einen neuen Lane-Aest (empfohlen):** Upstream v0.2.48 mergen, Konflikte zwischen Upstream-Tensor-Parallelität und Fork-Installer/Tokenizer/LoRA/Doku auflösen, Reasoning-Kappen durch Tests pinnen, danach CPU-Gates. Dies erhält sowohl die neue Upstream-Funktion als auch alle Fork-Verbesserungen.
2. **Direkt Upstream aktualisieren:** einfacher, aber der Fork verliert Eigenquants, LoRA, SPM-Tokenizer und MiniCPM5-Think-Cap; daher nicht passend.
3. **Nur lokale Reasoning-Fixes ohne Upstream-Merge:** die Kappen bleiben erhalten, aber die gewünschte v0.2.48-Tensor-Parallelität wird nicht geliefert; daher nicht passend.

## Weitere Schritte nach Genehmigung
Konflikte seitenweise gegen beide Merge-Eltern prüfen, inklusive Aufruf-/Definitions-Parität; gezielte Reasoning-Tests ausführen; anschließend den bestehenden Nachtupdate-Plan mit CPU-Gates und Baseline-Vergleich abarbeiten.

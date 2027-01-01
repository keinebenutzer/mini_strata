# Die llama.cpp-Lane: Modell-Tabelle, Selbstheilung, fester Basis-Ref

Die Familien **MiniCPM5**, **Nanbeige4.3-3B**, **Bienenelfe-Mini** und **Cascade-3-30B-A3B**
laufen auf einer llama.cpp-Engine (ein Component-Pack auf dem Shape `minicpm5`). Diese Doku beschreibt,
wie diese Engine gebaut wird und wie ein neues Modell dazukommt — ohne Code-Änderung.

Entwurfsdok (18.12.2026): `docs/superpowers/specs` des llama-builder-Projekts; die
bewiesene Bash-Herkunft (Testlauf 17./18.12.2026 auf einer CPU-Maschine) lebt im
Projekt `llama-builder`.

## Der feste Basis-Ref pro Auslieferung (Nutzerentscheid 18.12.2026)

Für v0.2.48.4 ist der Pin `f1abd29bce8675f9c57a8d970e8a520b37f87b2a` — die llama.cpp-Release **v1.3.0** (Build b13865, 31.12.2026); sie liegt 62 Commits vor dem Pin `08a6a337…` (b13803, 29.12.2026) der Auslieferung v0.2.45/0.2.48.

`terminal/strata_control/llama_engine.py` hält `LLAMA_PIN`:

- **Der Pin ist ein fester Commit.** Dieselbe mini_strata-Version baut damit immer
  denselben llama.cpp — Nachbau und Vergleich sind reproduzierbar, und ein Basis-
  wechsel ist ein bewusster Auslieferungsschritt, nicht der Tagesnebenbefund.
- **Tagesfrische als ausdrücklicher Override:** `STRATA_LLAMA_LIVE=master` (oder ein
  anderer beweglicher Ref) in der Umgebung des Setups stellt das Verhalten von 0.2.33
  wieder her: jeder `ensure` löst den Ref vor jeder Antwort auf die aktuelle Spitze auf.
  Abfrage: `llama_engine.effective_pin()` → `(ref, live)`; Umgebung gewinnt.
- `ensure()`/`ensure_commit()` bauen den Pin-Commit, wenn das Pack fehlt; `prune()`
  lässt ihn nie fallen. Kein Release-Pack wird je unter den Pin geschoben — die
  Familien-Modelle stecken in keinem Release.

## Die Modell-Tabelle: ein neues Modell ist eine Zeile

`terminal/tools/llama_builder.ini` (neben dem Werkzeug `terminal/tools/llama_builder.py`):

```ini
[models]
bienenelfe = a9760f8203f648e68aa1abcbcad3529857278070
minicpm5   = e18d1b21505423004e48b85403e3c699407e97c1
nanbeige   = b77d646751d01c0962bc203b6809e9d94f7d50b7
cascade3   = 994118a1831fdede28ee2d228e0570db9b728c45   # nemotron_h_moe, nativ seit 2026-05-04
```

- Format `name = <commit oder PR-Nummer>`; Name nur `[a-z0-9_-]`.
- **Reine Zahl = GitHub-Pull-Request** (`refs/pull/<n>/head`), **Hex ab 7 Stellen = Commit**.
- Die Datei gehört dem Menschen: **das Werkzeug schreibt sie nie.** Ein selbst-
  heilender Schreibgriff in eine getrackte Datei würde `setup.sh --update` blockieren
  (das zieht per `git pull --ff-only`).

## Der Selbstheilungs-Check (dreifach, relativ zum ausgecheckten Baum)

Vor jedem Einbau fragt das Werkzeug nicht „steht der Eintrag in der Liste?", sondern
**trägt der aktuelle Basis-Ref das Modell schon?** Drei Zweige, jeder genügt:

1. **Markerdatei:** die Dateien, die der Support-Commit hinzufügte (`git show
   --no-renames --diff-filter=A`; bei Umbenennungen wie `a9760f820` „rename Kolibri
   to Bienenelfe" zählt der NEUE Name), liegen im ausgecheckten Baum — z. B.
   `src/models/bienenelfe1.cpp`.
2. **Architektur-Registry:** der Modellname steht in `src/llama-arch.cpp` oder
   `include/llama-arch.h`.
3. **Ahnenschaft:** der Support-Commit ist Ahn der ausgecheckten Historie
   (`git merge-base --is-ancestor`).

Trifft ein Zweig zu, lautet das Verdikt `native` und es wird **nichts** angewandt —
der Eintrag darf stehen bleiben und dokumentiert die Herkunft. Verdikte liegen im
Data-Ordner (`~/.cache/strata/llama_builder/verdicts-<basis-hash>.json`), pro
Basis-Ref, mit Basis-Hash und Datum.

## Anwenden, was fehlt: PR als Voll-Merge, Commit als Cherry-Pick

- **Commit-Eintrag:** `git cherry-pick`. Konflikt → **lauter Abbruch (Exit 3)**, der
  Baum bleibt unangetastet (`cherry-pick --abort`); kein halboffener Zustand.
- **PR-Eintrag:** zuerst die **GitHub-Merge-Status-Frage** (Befund 18.12.2026: ein
  squash-mergeter PR bringt seinen rohen Branch-Kopf nicht in den Baum — die Zahl
  allein lügt). Ist der PR gemergt, ist die Anwendung ein lautes Nichtstun und nennt
  den GitHub-Merge-Commit. Sonst: **Voll-Merge des Zweigs** (`refs/pull/<n>/head`),
  denn ein Cherry-Pick nur des PR-Kopfs kürzt Mehre-Commit-PRs ab. Konflikt auf
  sauberem Baum → der PR-Zweig wird selbst gebaut (laut gesagt); Konflikt bei bereits
  gelegter Arbeit → die PR-Commits werden einzeln cherry-gepickt, und wo einer
  konflikiert, bricht das Werkzeug laut ab — zwei unvereinbare PRs stapeln sich nicht.
- Erreichbarkeit der API ist kein Schalter: nicht erreichbar heißt laut „nicht
  ermittelbar" und der normale Weg läuft weiter.

## Ziele und Component-Pack

`--destination CPU | GPU-CUDA | GPU-VULKAN` (CLI > Umgebung `LLAMA_DEST` > INI).
Jedes `cmake` schreibt **alle Backend-Flags explizit** (`-DGGML_CUDA=ON/OFF`,
`-DGGML_VULKAN=ON/OFF`) — ein Zielwechsel darf kein Flag aus dem CMake-Cache erben.
Nach dem Bauen verifiziert `llama-server --version` den ausgecheckten Commit (nie dem
Ordner trauen). **GPU-CUDA** installiert das Component-Pack des Shapes (Manifest,
`BUILD.json`, `state.json`-Pin, Start-Check) wie `llama_commit_build.py` es immer tat;
CPU und Vulkan bauen und verifizieren und können ein `tar.gz` bekommen — das
Component-Schema ist ein CUDA-Schema, ein AMD-Pfad ist nicht gemessen.

Exit-Codes: **0** ok · **1** allgemein · **2** Bedienung · **3** Auflösung/Konflikt ·
**4** Bau · **5** Verifikation.

## Aufruf

```bash
# nur die Verdikte zeigen (baut nichts):
uv run terminal/tools/llama_builder.py --check-only
# festen Basis bauen, Tabelle anwenden, CUDA-Pack installieren:
uv run terminal/tools/llama_builder.py --base <ref> --destination GPU-CUDA --archs 86
```

Das Werkzeug **startet keinen Serve** (oberstes Gesetz: kein ungefragter GPU-Betrieb).
Ref-Auflösung, Quell-Cache und Pack-Mechanik sind die bewiesene Maschine von
`terminal/tools/llama_commit_build.py` — dieses Modul steuert sie, es verdoppelt sie nicht.

## CHONK: die chonk.cpp-Patch-Serie als optionale Ebene (Nutzerbefehl 20.12.2026)

**CHONK ist keine Familie.** Es sind drei Patches von
[chonk.cpp](https://github.com/V3sr/chonk.cpp) (MIT) auf dem Quellbaum der
llama-Lane: VRAM-heißer Experten-Cache, async PCIe-Prefetch und MTP-2-Rollback.
Die Cache- und Prefetch-Arbeit ist der Nutzen für unsere MoE-Familien; der
Rollback gehört zum nemochonk-Zweig des Autors und bleibt Mitnahme des Patches —
das Modell selbst bieten wir nicht an. Auf 4-GB-Karten ist kein Gewinn erwartet;
der Nutzen beginnt ab ~12 GB Karten­speicher bei MoE über der Karte.

Opt-in pro Bau: `--chonk` am Build-Werkzeug oder Umgebung `STRATA_CHONK=1`.
Die vendored Serie liegt in `terminal/tools/chonk_patches/` (drei `.patch` +
`chonk_patches.json` mit SHA-256 je Datei und Reihenfolge — Drift ist ein lauter
Fehler, nie eine stille Mitnahme).

Das **Gate** gilt bei jedem Build mit CHONK und bei jedem Pin-Wechsel: jede Datei
wird `git apply --check`-geprüft, unmittelbar bevor sie angewendet wird (die Serie
ist **inkremental** — die v2-Patches sind Diffs über Bäume, die ihre Vorgänger
erst erzeugen; ein Check aller drei gegen den nackten Pin schlägt deshalb
scheinbar fehl und ist kein Befund). Schlägt ein Patch fehl, rolliert das Gate die
bis dahin gelegte Serie zurück und der Bau bricht laut ab — **nie** wird still ein
Stock-Bau unterschoben. Verdikte gehen in den Data-Ordner
(`~/.cache/strata/llama_builder/chonk-apply-<pin>.json`), nie in eine verfolgte Datei.

Ein CHONK-Pack ist ein eigenes Component-Pack: Ordner-Suffix `-chonk1`
(z. B. `13235-chonk1-linux-x86_64-cuda12`) und `chonk`-Stempel im `BUILD.json`.
Ein Stock-Pack desselben Commits beantwortet keine CHONK-Anfrage und umgekehrt —
gleicher Commit, anderes Binary. Der frühere Pin `50283ac0...` war am 20.12.2026
konfliktfrei bewiesen (49 Dateien, +3489/−348). Gegen den Pin `f1abd29b...`
(Release v1.3.0) am 01.01.2027 nachgeprüft: alle drei Patches der Serie
(konkret `common/sampling.cpp`, `ggml/src/ggml-cuda/ggml-cuda.cu`,
`src/llama-graph.cpp`, `src/llama-moe-cache.cpp`, `ggml/include/ggml-cuda.h`)
laufen ins KONFLIKT — `applies_to_current_pin` bleibt `false`, ohne `--chonk`
bleibt der Stock-Build; der Re-Check wiederholt sich bei jedem Pin-Wechsel.

## Tests

`terminal/tools/test_llama_builder.py` ist die **gerätefreie Klasse**: Fixture-Git-Baum
(Mini-„llama.cpp"), PR-Antworten gegen lokale `refs/pull/<n>/head`, GitHub-Frage gegen
die Naht `LLAMA_BUILDER_PR_JSON_CMD`. Die Plattform-Klasse (echt bauen) läuft nur mit
Karte; ohne dieses Gate wären Gerätefall und Logik nicht trennbar wiederholbar.
`terminal/tools/test_chonk_integration.py` hält die CHONK-Verträge: Manifest-Hashen,
Pack-Varianten (`-chonk1`), Gate mit Rollback, Idempotenz; der Beweis gegen den echten
Pin läuft nur mit `STRATA_CHONK_NET_TEST=1` (Netz).

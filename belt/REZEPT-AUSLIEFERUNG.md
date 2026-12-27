# Auslieferung des Wissensguertels

## 1. Clone und Ast

Clone: **dein Clone dieses Repositories**. Rückweg: **der Ast, auf dem dieses Dokument liegt**, bleibt bis zur Abnahme unverändert; `main` bleibt unberührt.

## 2. Beispiel-Datenbank bauen

Voraussetzung ist Python 3.10 oder neuer. Aus dem Repo-Root:

```sh
uv run --project belt python belt/sql/build_db.py --repo . --out belt/sql/belt.db
```

Die `--out`-Datei wird bei jedem Lauf neu geschrieben; sichere deine eigene Kopie vorher. Die Beispiel-DB enthält **144 Fakten**: 13 Familien, 124 Pins (davon 105 mit `groesse`), 5 Rezepte und 2 Versionen.

## 3. Frisch-Klon-Prüfung

`<temp-dir>` ist ein temporärer Worktree-Pfad; `<lane-tip>` ist der aktuelle Lane-Commit. Von ausserhalb des Worktrees:

```sh
git worktree add <temp-dir> <lane-tip>
cd <temp-dir>
uv run --project belt python belt/sql/build_db.py --repo . --out <temp-dir>/belt.db
uv run --project belt python -m pytest belt/tests -q
uv run --project belt python -m pytest belt/tests/test_vendoring.py -q
cd -
git worktree remove --force <temp-dir>
```

## 4. Registrieren und schalten

Die MCP-Registrierung steht in [`INTEGRATION.md`](INTEGRATION.md). In **Settings → Tools** werden **Wissensguertel (SQL)** und optional **Dienstjournal (mem0)** aktiviert. Das Dienstjournal ist nur mit einem `mem0`-Objekt in `belt/belt_config.json` sichtbar.

## 5. Wirkungsnachweis-Sonde (Vorher/Nachher)

Kopf auf der kleinen Karte (4 GB): Bienenelfe-Mini Q4_K_M (15M, ~100 t/s). Drei
sha8-Revisions-Pins aus der Beispiel-Registry, die dem Kopf unmoeglich bekannt sein
koennen. Aus dem Repo-Root, bei laufendem Serve auf `127.0.0.1:11435`:

```sh
uv run --project belt python belt/sonde_small_card.py
```

Gemessen 27.12.: nackig (Control) **0/3** — der Kopf antwortet jedes Mal ehrlich
'keine Ahnung', keine Halluzination. Guertel-Auslieferung uechten MCP-Pfad **3/3** —
alle drei Pins intakt im Prompt, mit Quellenangabe. Guertel-Wiedergabe durch den
15M-Kopf **1/3** — der Kopf kopiert den Pin, kappt aber Hex-Zeichen. Das ist eine
Schwaechung kleiner Koepfe bei wortgetreuer Wiedergabe, kein Guertel-Defekt: der
Block traegt den vollen Pin. Fuer wortgenaue Pin-Zitate groesseren Kopf waehlen oder
Antwort formatieren (Tabelle/Feld); fuer den Mehrwert in Chat und Rezepten reicht der
Block nachweislich.

## 6. Versions- und Push-Regel

Eigene Releases nur als Subnummer auf Upstream-Basis, z. B. `v0.2.44.x`; die Hauptnummer folgt ausschließlich Upstream. Erst nach Wirkungsnachweis und ausdrücklichem Einzelbefehl des Besitzers: Marker-Scan des gesamten Push-Range, Ausschluss von `docs/superpowers/`, dann ein Push-Batch auf Lane-Remote und GitHub. Kein automatischer `main`-Push.

## English

Use your clone of this repository and the branch containing this document; that branch remains unchanged until acceptance, and `main` remains untouched. Build the example database with `uv run --project belt python belt/sql/build_db.py --repo . --out belt/sql/belt.db`; the output file is rewritten on every run, so back up your own copy beforehand. The example database contains 144 facts: 13 families, 124 pins (105 with a size), 5 recipes, and 2 versions. The fresh-worktree check builds the database and runs the belt tests plus the vendoring tests. Register the MCP server as described in `INTEGRATION.md` and use the Settings → Tools switches. Publish only after acceptance and an explicit owner command, using a sub-version on the upstream base such as `v0.2.44.x`.

# Auslieferung des Wissensguertels

## 1. Clone und Ast

```sh
git clone <lane-remote-url> <repo>
cd <repo>
git checkout <lane-ast>
```

Der Lane-Remote enthält den Auslieferungs-Ast. `main` bleibt bis zur Abnahme unverändert.

## 2. Beispiel-Datenbank bauen

Voraussetzung ist Python 3.10 oder neuer. Aus dem Repo-Root:

```sh
uv run --project belt python belt/sql/build_db.py --repo . --out belt/sql/belt.db
```

## 3. Registrieren und schalten

Die MCP-Registrierung steht in [`INTEGRATION.md`](INTEGRATION.md). In **Settings → Tools** werden **Wissensguertel (SQL)** und optional **Dienstjournal (mem0)** aktiviert. Das Dienstjournal ist nur mit einem `mem0`-Objekt in `belt/belt_config.json` sichtbar.

## 4. Versions- und Push-Regel

Eigene Releases nur als Subnummer auf Upstream-Basis, z. B. `v0.2.44.x`; die Hauptnummer folgt ausschließlich Upstream. Erst nach Wirkungsnachweis und ausdrücklichem Einzelbefehl des Besitzers: Marker-Scan des gesamten Push-Range, Ausschluss von `docs/superpowers/`, dann ein Push-Batch auf Lane-Remote und GitHub. Kein automatischer `main`-Push.

## English

To deliver the Guertel, clone the lane repository, check out the delivery branch, and build the example database with `uv run --project belt python belt/sql/build_db.py --repo . --out belt/sql/belt.db`. Register the MCP server as described in `INTEGRATION.md` and use the Settings → Tools switches. Publish only after acceptance and an explicit owner command, using a sub-version on the upstream base such as `v0.2.44.x`; `main` remains untouched until acceptance.

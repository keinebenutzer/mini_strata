# Vendoring provenance and patches

Base: denker1_umgebung (companion project), commit `2b73c756ebc93bfd9e766169dd4cd16e4dba4b32`, copied 2026-12-27. Only `__init__.py`, `types.py`, `mem0belt.py`, `sqlbelt.py`, and `config.py` were vendored. `sources.md`, `factory.py`, `webchannels.py`, and `config_local.example.py` were excluded.

`__init__.py`, `types.py`, and `sqlbelt.py` are byte-identical to the source. Every other change is listed below; the reason is **marker-neutral** (plus the required reduction of `config.py` to `BELT_CAP`). `UPSTREAM.sha256` pins the post-patch state.

## Marker-neutral changes

- `belts/config.py`, source line 1: before `"""Kanalauswahl — genau EIN Kanal, keine Auto-Fallbacks (Nutzerprinzip 12.12.)."""`; after: removed. Reason: marker-neutral config reduction; only `BELT_CAP` remains.
- `belts/config.py`, source line 2: before `from pathlib import Path`; after: removed. Reason: marker-neutral config reduction; the import belonged only to the removed path constants.
- `belts/config.py`, source line 4: before `WEB_CHANNEL = <channel literal, removed>`; after: removed. Reason: marker-neutral; endpoint/channel configuration moves to `belt_config.json`.
- `belts/config.py`, source line 5: before `METASEARCH_URL = <endpoint literal, removed>`; after: removed. Reason: marker-neutral; endpoint configuration moves to `belt_config.json`.
- `belts/config.py`, source line 6: before `MCP_URL = <LAN endpoint literal, removed>`; after: removed. Reason: marker-neutral; endpoint configuration moves to `belt_config.json`.
- `belts/config.py`, source line 7: before `MEM0_URL = <LAN endpoint literal, removed>`; after: removed. Reason: marker-neutral; endpoint configuration moves to `belt_config.json`.
- `belts/config.py`, source line 8: before `MEM0_USER_ID = <user literal, removed>`; after: removed. Reason: marker-neutral; user configuration moves to `belt_config.json`.
- `belts/config.py`, source line 15: before `# SQL-Guertel (Task 7): Derivat-DB + Query-Registry, gebaut von sql/build_db.py.`; after: removed. Reason: marker-neutral config reduction; database paths are supplied by callers.
- `belts/config.py`, source line 16: before `SQL_DB = <database path expression, removed>`; after: removed. Reason: marker-neutral config reduction; database paths are supplied by callers.
- `belts/config.py`, source line 17: before `SQL_REGISTRY = <registry path expression, removed>`; after: removed. Reason: marker-neutral config reduction; registry paths are supplied by callers.
- `belts/mem0belt.py`, source lines 3-4: before `API-Form abgelesen am roten Plugin-Quelltext` and `<absolute plugin source path with line references>`; after `API-Form aus dem mem0-Plugin des Quellprojekts:`. Reason: marker-neutral; the API description remains unchanged.
- `belts/mem0belt.py`, response validation: require a JSON object with a list-valued `results` field; invalid JSON or a missing/non-list field raises `BeltUnavailableError('mem0 answer has no results list')`. Reason: an HTTP 200 empty object or non-list field must not look like an empty journal. Post-patch SHA-256: `f18326576bf417b93f4f80d2bf100d0b5edcd074d127c5e5fee1047485622f52`.

The `BELT_CAP` comment block and assignment are unchanged. No vendored module imports any removed constant; only `BELT_CAP` is imported.

## Post-patch tree pin

Per-file SHA-256 values are in `UPSTREAM.sha256`. The tree SHA-256 is `c86db633c4b44b5b4e19a9c7137a23c6d3f89a492cd11dc5efb9ef9d81aeea08`, computed as SHA-256 of the concatenated, sorted per-file hexadecimal digests.

## eigener mem0 anhaengen

Kopiere `belt/belt_config.example.json` nach `belt/belt_config.json` und trage dort deinen eigenen mem0-Endpunkt als `url` und `user_id` ein. Fehlt die Datei oder das Feld `mem0`, ist `dienstjournal` nicht registriert. Bei konfiguriertem, aber nicht erreichbarem mem0 liefert der Tool-Aufruf einen `isError`-Text mit Grund; es gibt keinen stillen Rueckfall auf SQL oder leere Fakten.

Die SQL-DB wird mit `python belt/sql/build_db.py --repo <repo-root> --out belt/sql/belt.db` gebaut. DB und Registry werden relativ zur Position von `belt/mcp_server.py` geloest, nicht relativ zum Arbeitsverzeichnis. Der Server akzeptiert `--db`, `--registry` und `--config`; ein nicht vorhandener Config-Pfad schaltet mem0 aus.

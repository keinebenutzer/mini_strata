# Guertel als MCP-Toolserver registrieren

## 1. SQL-Datenbank bauen

Aus dem Repo-Root:

```sh
uv run --project belt python belt/sql/build_db.py --repo . --out belt/sql/belt.db
```

Die Registry bleibt in `belt/sql/lookups.yaml`. Für einen isolierten Test können `--db` und `--registry` auf temporäre Dateien zeigen; `--config` zeigt auf eine nicht vorhandene Datei.

## 2. Server in den Tools registrieren

1. **Settings → Tools → "Connect a tool server (MCP)"** öffnen.
2. Als Servername `guertel` eintragen.
3. Den Start aus dem Repo-Root eintragen. Bei getrennten Feldern für Programm und Argumente:

| Python-Wahl | Programm | Argumente |
|---|---|---|
| Empfohlen: Projekt-Umgebung | `uv` | `run --project belt python belt/mcp_server.py` |
| Vorhandene virtuelle Umgebung, POSIX | `belt/.venv/bin/python` | `belt/mcp_server.py` |
| Vorhandene virtuelle Umgebung, Windows | `belt/.venv/Scripts/python.exe` | `belt/mcp_server.py` |
| Bloßes Python | `python3` oder `python` | `belt/mcp_server.py` |

Die äquivalent eine Zeile lautende empfohlene Variante ist:

```sh
uv run --project belt python belt/mcp_server.py
```

`python3`/`python` ist nur geeignet, wenn die Interpreter-Version **Python 3.10 oder neuer** ist und die Projekt-Abhängigkeiten `httpx` und `pyyaml>=6.0.5` bereits installiert sind. Das Arbeitsverzeichnis muss der Repo-Root sein, damit die relativen Pfade stimmen.

Nach der Registrierung erscheinen die Tools als `mcp__guertel__wissen_suchen`, `mcp__guertel__guertel_status` und — nur bei mem0-Konfiguration — `mcp__guertel__dienstjournal`.

## 3. Config und mem0-Schalter

Die Standard-Config liegt in **`belt/belt_config.json`**. Eine Vorlage ist `belt/belt_config.example.json`; sie ist nur ein Beispiel und muss für einen echten mem0-Endpunkt ersetzt werden. Fehlt die Datei oder fehlt das Feld `mem0`, bleibt `dienstjournal` unsichtbar. Ein Objekt wie

```json
{
  "mem0": {
    "url": "https://mem0.example.invalid",
    "user_id": "beispiel"
  }
}
```

macht `dienstjournal` sichtbar. Ohne dieses Objekt werden nur `wissen_suchen` und `guertel_status` gelistet; der SQL-Suchkanal benötigt keinen mem0-Endpunkt.

## Belegkommentar: App- und Client-Verhalten

<!--
- `app/host/server/agent/agent-bridge.mjs:361-378` schreibt das Profil-Patch und startet den Harness. `app/host/server/agent/profile.mjs:102-117` baut aus Config `transport`, `command`, `args`, `cwd`, `env` und `toolCallTimeoutMs`; die Zeilen werden in den Patch eingefügt (`profile.mjs:546-559`). Das Muster `custom-tools-mcp.mjs` wird ebenfalls als stdio-Programm gestartet (`profile.mjs:473-474`; `custom-tools-mcp.mjs:8-9,63`).
- Der gepinnte Client ist `@deepseek-ai/dsh-mcp-client` 0.2.1-alpha.3 (`app/desktop/scripts/harness-mcp-session.mjs:16-22`). Im Paket belegt `node_modules/@deepseek-ai/dsh-mcp-client/lib/index.js:38-45` den stdio-Start mit `command`/`args`/`cwd`; `:127-147` listet Tools und übergibt das Tool-Call-Timeout; `:764-787` legt 60.000 ms Default-Timeout und die Config-Felder fest.
- Der zugehörige SDK 2.2.0 führt `initialize` vor `notifications/initialized` aus (`node_modules/@modelcontextprotocol/client/dist/index.mjs:3334-3355`); der Client ruft danach `tools/list` (`node_modules/@deepseek-ai/dsh-mcp-client/lib/index.js:127-130`). Unbekannte Versions-Negotiations-Probes fallen auf Legacy zurück (`node_modules/@modelcontextprotocol/client/dist/index.mjs:2452-2478`).
- Der SDK liest zeilenbasierte JSON-RPC-Nachrichten (`node_modules/@modelcontextprotocol/client/dist/stdio.mjs:136-144`; `node_modules/@modelcontextprotocol/client/dist/src-xKF0PJN-.mjs:6739-7746`). Auf Child-Exit wird `onclose` gesetzt (`stdio.mjs:95-98`); `close()` endet stdin und wartet maximal 2 s, danach kommen SIGTERM/SIGKILL als Fallback (`:181-204`). Der Guertel-Server endet nach stdin-EOF durch den `for line in sys.stdin`-Loop (`belt/mcp_server.py:256-259`) und flusht jede Antwort.
-->

## English

Register this server from the repository root as a stdio MCP server. The recommended command is `uv run --project belt python belt/mcp_server.py`; an existing virtual-environment Python can be used instead. Without `belt/belt_config.json` or without a `mem0` field, only `wissen_suchen` and `guertel_status` are listed. `dienstjournal` appears only when `mem0` is configured. The handshake test uses temporary files and needs neither the application nor a network endpoint.

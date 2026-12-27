# Guertel als MCP-Toolserver registrieren

## 1. SQL-Datenbank bauen

`<abs>` ist der absolute Repo-Root und muss vor dem Eintragen durch den echten absoluten Pfad ersetzt werden. Für einen lokalen Shell-Aufruf (nicht für die Tools-UI):

```sh
uv run --project <abs>/belt python <abs>/belt/sql/build_db.py --repo <abs> --out <abs>/belt/sql/belt.db
```

Die Registry bleibt in `belt/sql/lookups.yaml`. Für einen isolierten Test können `--db` und `--registry` auf temporäre Dateien zeigen; `--config` zeigt auf eine nicht vorhandene Datei.

Die Beispiel-DB enthält **144 Fakten**: 13 Familien, 124 Pins (davon 105 mit `groesse`), 5 Rezepte und 2 Versionen.

## 2. Server in den Tools registrieren

1. **Settings → Tools → "Connect a tool server (MCP)"** öffnen.
2. Name `guertel` eintragen und **How it works = server** wählen.
3. Das Programm-Feld enthält nur das Programm. Das Feld „Extra settings for the program“ enthält **ein Argument pro Zeile**, keinen shell-geparsed Einzeilenkommando.

### Variante A: `uv` mit Projekt-Umgebung

Programm-Feld:

```text
uv
```

Argumentfeld, zeilenweise:

```text
run
--project
<abs>/belt
python
<abs>/belt/mcp_server.py
--db
<abs>/belt/sql/belt.db
--registry
<abs>/belt/sql/lookups.yaml
--config
<abs>/belt/belt_config.json
```

### Variante B: vorhandene virtuelle Umgebung

Programm-Feld für POSIX:

```text
<abs>/belt/.venv/bin/python
```

Programm-Feld für Windows:

```text
<abs>/belt/.venv/Scripts/python.exe
```

Argumentfeld für beide Varianten, zeilenweise:

```text
<abs>/belt/mcp_server.py
--db
<abs>/belt/sql/belt.db
--registry
<abs>/belt/sql/lookups.yaml
--config
<abs>/belt/belt_config.json
```

### Variante C: bloßes Python 3.10+

Programm-Feld:

```text
python3
```

Alternativ `python`, wenn damit Python 3.10 oder neuer gemeint ist. Argumentfeld:

```text
<abs>/belt/mcp_server.py
--db
<abs>/belt/sql/belt.db
--registry
<abs>/belt/sql/lookups.yaml
--config
<abs>/belt/belt_config.json
```

Diese Variante setzt voraus, dass `httpx` und `pyyaml>=6.0.5` für genau diesen Interpreter installiert sind.

**Warum absolute Argumente?** Der Custom-Server erhält aus dieser UI kein `cwd`. Der Harness startet aus `<dataDir>/agent/run`, nicht aus dem Repo-Root. Ohne explizite `--db`/`--registry`-Argumente löst der Server seine Defaults zwar relativ zu `belt/mcp_server.py` selbst auf, die UI braucht für einen zuverlässigen Start aber absolute Argumente.

Bei einer neu angelegten Eingabe mit Name `guertel` und ohne ID-Collision heißen die öffentlichen Tools:

- `mcp__custom-guertel__wissen_suchen`
- `mcp__custom-guertel__guertel_status`
- bei mem0-Konfiguration zusätzlich `mcp__custom-guertel__dienstjournal`

Die ID wird aus dem Namen slugifiziert; ein bestehender ID-Kollisions-Suffix führt zu einem anderen Custom-Server-Namen.

## 3. Config und mem0-Schalter

Die Standard-Config liegt in **`belt/belt_config.json`**; das UI-Rezept oben verwendet ihren absoluten Pfad. Eine Vorlage ist `belt/belt_config.example.json`; sie ist nur ein Beispiel und muss für einen echten mem0-Endpunkt ersetzt werden. Fehlt die Datei oder fehlt das Feld `mem0`, bleibt `dienstjournal` unsichtbar. Ein Objekt wie

```json
{
  "mem0": {
    "url": "https://mem0.example.invalid",
    "user_id": "beispiel"
  }
}
```

macht `dienstjournal` sichtbar. Ohne dieses Objekt werden nur `wissen_suchen` und `guertel_status` gelistet; der SQL-Suchkanal benötigt keinen mem0-Endpunkt.

Die Schalter wirken ab der nächsten Nachricht: Bei Tools-Änderungen startet der Harness sein Agent-Profil automatisch neu (Beleg `app/host/server/agent/agent-bridge.mjs:414-421`); ein von Hand ausgelöster Neustart ist nicht nötig.

Config-Aenderungen wirken nach dem Toggle-Zyklus oder dem naechsten Harness-Neustart.

## Belegkommentar: App- und Client-Verhalten

<!--
- `app/host/src/components/SettingsTools.tsx:117,223-226` überträgt das Programm als `address` und teilt das Argumente-Feld an Newlines in einen Array. `app/host/server/agent/tools-settings.mjs:93-97,218-222` erzeugt die ID aus dem Namen; `:153-158` bildet `custom-<id>` und überträgt nur `command`, `args` und `timeoutSec`, ohne Server-`cwd`.
- `app/host/server/agent/agent-bridge.mjs:167-169,369-371` legt `<dataDir>/agent/run` als Harness-Arbeitsverzeichnis fest; `app/host/server/agent/harness-runtime.mjs:101-105` spawnt mit diesem `cwd`.
- `app/host/server/agent/agent-bridge.mjs:361-378` schreibt den Profil-Patch und startet den Harness. `app/host/server/agent/profile.mjs:102-117` baut aus Config `transport`, `command`, `args`, optional `cwd`, `env` und `toolCallTimeoutMs`; die Zeilen werden in den Patch eingefügt (`profile.mjs:546-559`). Das Muster `custom-tools-mcp.mjs` wird ebenfalls als stdio-Programm gestartet (`profile.mjs:473-474`; `custom-tools-mcp.mjs:8-9,63`).
- Der Server löst seine Default-Pfade relativ zu seiner eigenen Datei auf (`belt/mcp_server.py:18-20,41-45,248-255`).
- Der gepinnte Client ist `@deepseek-ai/dsh-mcp-client` 0.2.1-alpha.3 (`app/desktop/scripts/harness-mcp-session.mjs:16-22`). Im Paket belegt `node_modules/@deepseek-ai/dsh-mcp-client/lib/index.js:38-45` den stdio-Start mit `command`/`args`/`cwd`; `:127-147` listet Tools und übergibt das Tool-Call-Timeout; `:764-787` legt 60.000 ms Default-Timeout und die Config-Felder fest.
- Der zugehörige SDK 2.2.0 führt `initialize` vor `notifications/initialized` aus (`node_modules/@modelcontextprotocol/client/dist/index.mjs:3334-3355`); der Client ruft danach `tools/list` (`node_modules/@deepseek-ai/dsh-mcp-client/lib/index.js:127-130`). Unbekannte Versions-Negotiations-Probes fallen auf Legacy zurück (`node_modules/@modelcontextprotocol/client/dist/index.mjs:2452-2478`).
- Der SDK liest zeilenbasierte JSON-RPC-Nachrichten (`node_modules/@modelcontextprotocol/client/dist/stdio.mjs:136-144`; `node_modules/@modelcontextprotocol/client/dist/src-xKF0PJN-.mjs:6739-6753`). Auf Child-Exit wird `onclose` gesetzt (`stdio.mjs:95-98`); `close()` endet stdin und wartet maximal 2 s, danach kommen SIGTERM/SIGKILL als Fallback (`:181-204`). Der Guertel-Server endet nach stdin-EOF durch den `for line in sys.stdin`-Loop (`belt/mcp_server.py:256-259`) und flusht jede Antwort.
-->

## English

Open **Settings → Tools → "Connect a tool server (MCP)"**, choose `server`, and enter only the program in the address field. Enter **one argument per line** in the extra-settings field; do not enter a single shell command. Use absolute repository paths because custom servers have no `cwd`; the recommended `uv` variant uses `run`, `--project`, `<abs>/belt`, `python`, `<abs>/belt/mcp_server.py`, plus absolute database, registry, and config paths. With the name `guertel` and no ID collision, the tools are `mcp__custom-guertel__wissen_suchen`, `mcp__custom-guertel__guertel_status`, and, with mem0 configured, `mcp__custom-guertel__dienstjournal`. Without a `mem0` field, only the first two are listed.

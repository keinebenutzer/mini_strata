# Wissensguertel

Der Wissensguertel ist ein optionaler MCP-Beiwagen für benannte Nachschlage-Fakten aus den Repo-Artefakten. Die SQL-Registry liefert Familien, Pins, Rezepte und Versionen; optional ergänzt `dienstjournal` Fakten aus einem konfigurierten mem0-Dienstjournal. Gebaut, registriert und geschaltet wird er nach [`INTEGRATION.md`](INTEGRATION.md). Er ist read-only und erlaubt kein freies LLM-SQL, sondern nur die benannten SELECTs in [`sql/lookups.yaml`](sql/lookups.yaml). Ein kaputter konfigurierter Kanal meldet einen Fehler; die einzige Ausnahme ist ein erreichbares, aber leeres mem0-Dienstjournal mit einer leeren Faktliste.

Der stdio-MCP-Server stellt `wissen_suchen`, optional `dienstjournal` und `guertel_status` bereit. Die bereits eingebaute Websuche wird nicht dupliziert.

## Beispiel: eigene Registry und mem0-Config

Die Beispiel-DB enthält **144 Fakten**: 13 Familien, 124 Pins (davon 105 mit `groesse`), 5 Rezepte und 2 Versionen.

Die Zeile in `sql/lookups.yaml` definiert `pin_zu_modell`:

```yaml
pin_zu_modell:
  beschreibung: "vollstaendiger HF-Repo-Name, sha8 und groesse"
  keywords: [pin, sha, sha8, groesse, quant, gguf, dateigroesse, byte, modell]
  select: "SELECT art, name, wert, quelle FROM guertel_fakten WHERE art = 'pin' AND (name LIKE '%' || :name_like || '%' ESCAPE '\\' OR wert LIKE '%' || :name_like || '%' ESCAPE '\\') ORDER BY name LIMIT 10"
  params:
    name_like: '[A-Za-z0-9._-]{4,}'
  extraktion: longest
```

Für einen eigenen mem0-Endpunkt wird `belt_config.json` nach der Vorlage `belt_config.example.json` gefüllt:

```json
{
  "mem0": {
    "url": "https://mem0.example.invalid",
    "user_id": "beispiel"
  }
}
```

## English abstract

The Guertel is an optional read-only MCP sidecar for named lookup facts built from repository artifacts, with an optional mem0 service journal. It uses only named SELECTs and provides `wissen_suchen`, `dienstjournal` when configured, and `guertel_status`; setup and switching are documented in `INTEGRATION.md`. A broken configured channel returns an error; only a reachable but empty mem0 journal returns an empty fact list. The built-in web search is not duplicated.

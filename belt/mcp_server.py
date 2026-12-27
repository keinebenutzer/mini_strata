"""Read-only MCP server for the SQL and mem0 belts over newline JSON-RPC."""
from __future__ import annotations

import argparse
import hashlib
import json
import sqlite3
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from belts.config import BELT_CAP
from belts.mem0belt import Mem0Belt
from belts.sqlbelt import SqlBelt
from belts.types import BeltFact, BeltUnavailableError

BELT_DIR = Path(__file__).resolve().parent
SQL_DIR = BELT_DIR / "sql"
DEFAULT_CONFIG = BELT_DIR / "belt_config.json"


@dataclass
class BeltConfig:
    mem0: dict | None = None

    @classmethod
    def load(cls, path: Path) -> "BeltConfig":
        path = Path(path)
        if not path.is_file():
            return cls()
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError(f"Config {path} muss ein JSON-Objekt sein")
        if "mem0" not in data:
            return cls()
        mem0 = data["mem0"]
        if not isinstance(mem0, dict):
            raise ValueError(f"Config-Feld mem0 muss ein Objekt mit url und user_id sein")
        url = mem0.get("url")
        user_id = mem0.get("user_id")
        if not isinstance(url, str) or not url.strip() or not isinstance(user_id, str) or not user_id.strip():
            raise ValueError(f"Config-Feld mem0 muss nicht-leere url und user_id enthalten")
        return cls(mem0=mem0)


@dataclass
class ServerState:
    db_path: Path = SQL_DIR / "belt.db"
    registry_path: Path = SQL_DIR / "lookups.yaml"
    no_mem0: bool = False


def _query_schema() -> dict:
    return {
        "type": "object",
        "properties": {
            "query": {"type": "string", "description": "Natuerliche Frage an den Guertel"}
        },
        "required": ["query"],
        "additionalProperties": False,
    }


def list_tools(cfg: BeltConfig) -> list[dict]:
    tools = [
        {
            "name": "wissen_suchen",
            "description": "Sucht Fakten in der benannten SQL-Registry",
            "inputSchema": _query_schema(),
            "annotations": {"readOnlyHint": True},
        }
    ]
    if cfg.mem0 is not None:
        tools.append(
            {
                "name": "dienstjournal",
                "description": "Sucht Fakten im konfigurierten mem0-Dienstjournal",
                "inputSchema": _query_schema(),
                "annotations": {"readOnlyHint": True},
            }
        )
    tools.append(
        {
            "name": "guertel_status",
            "description": "Zeigt DB-Zeilen, Registry-Stand und mem0-Erreichbarkeit",
            "inputSchema": {
                "type": "object",
                "properties": {},
                "additionalProperties": False,
            },
            "annotations": {"readOnlyHint": True},
        }
    )
    return tools


def _text_result(text: str, is_error: bool = False) -> dict:
    return {
        "content": [{"type": "text", "text": text}],
        "isError": is_error,
    }


def _fact_text(facts: list[BeltFact]) -> str:
    if not facts:
        return "Keine Fakten gefunden."
    lines = []
    for fact in facts:
        suffix = f" (via {fact.source})"
        room = max(0, BELT_CAP - 2 - len(suffix))
        text = str(fact.text)[:room]
        lines.append(f"- {text}{suffix}")
    return "\n".join(lines)


def _query(arguments: dict) -> str:
    query = arguments.get("query")
    if not isinstance(query, str) or not query.strip():
        raise ValueError("query muss ein nicht-leerer String sein")
    return query


def _sql_result(query: str, state: ServerState) -> dict:
    try:
        belt = SqlBelt(state.db_path, registry=state.registry_path)
        facts = belt.search(query)
    except FileNotFoundError as exc:
        return _text_result(
            f"Registry nicht gebaut — erst `python belt/sql/build_db.py` laufen lassen: {exc}",
            True,
        )
    except (BeltUnavailableError, ValueError, sqlite3.Error, OSError) as exc:
        return _text_result(str(exc), True)
    return _text_result(_fact_text(facts))


def _mem0_result(query: str, cfg: BeltConfig) -> dict:
    if cfg.mem0 is None:
        return _text_result("dienstjournal ist nicht konfiguriert", True)
    try:
        belt = Mem0Belt(cfg.mem0["url"], cfg.mem0["user_id"])
        facts = belt.search(query, limit=5)
    except (BeltUnavailableError, KeyError, TypeError, ValueError, OSError) as exc:
        return _text_result(str(exc), True)
    return _text_result(_fact_text(facts))


def _file_date(path: Path) -> str:
    try:
        return datetime.fromtimestamp(path.stat().st_mtime, tz=timezone.utc).date().isoformat()
    except OSError:
        return "unbekannt"


def _status_result(cfg: BeltConfig, state: ServerState) -> dict:
    try:
        belt = SqlBelt(state.db_path, registry=state.registry_path)
        connection = sqlite3.connect(f"file:{belt.db}?mode=ro", uri=True)
        try:
            rows = connection.execute(
                "SELECT art, COUNT(*) FROM guertel_fakten GROUP BY art ORDER BY art"
            ).fetchall()
        finally:
            connection.close()
        counts = {art: 0 for art in ("familie", "pin", "rezept", "version")}
        counts.update({str(art): int(count) for art, count in rows})
        registry_digest = hashlib.sha256(belt.registry_path.read_bytes()).hexdigest()[:8]
        lines = [f"DB: {belt.db.name}"]
        lines.extend(f"{art}: {counts.get(art, 0)}" for art in ("familie", "pin", "rezept", "version"))
        lines.append(f"gesamt: {sum(counts.values())}")
        lines.append(
            f"Registry: {belt.registry_path.name}; Query-IDs: {len(belt.registry)}; "
            f"Registry-SHA8: {registry_digest}; Dateistand: {_file_date(belt.registry_path)}"
        )
        lines.append(f"DB-Dateistand: {_file_date(belt.db)}")
        if cfg.mem0 is None:
            lines.append("mem0: deaktiviert (--no-mem0)" if state.no_mem0 else "mem0: nicht konfiguriert")
        else:
            try:
                Mem0Belt(cfg.mem0["url"], cfg.mem0["user_id"]).search("guertel_status", limit=1)
            except Exception as exc:
                lines.append(f"mem0: erreichbar nein ({exc})")
            else:
                lines.append("mem0: erreichbar ja")
        return _text_result("\n".join(lines))
    except FileNotFoundError as exc:
        return _text_result(
            f"Registry nicht gebaut — erst `python belt/sql/build_db.py` laufen lassen: {exc}",
            True,
        )
    except (BeltUnavailableError, ValueError, sqlite3.Error, OSError) as exc:
        return _text_result(str(exc), True)


def _call_tool(name: str, arguments: dict, cfg: BeltConfig, state: ServerState) -> dict:
    try:
        if name == "wissen_suchen":
            return _sql_result(_query(arguments), state)
        if name == "dienstjournal":
            return _mem0_result(_query(arguments), cfg)
        if name == "guertel_status":
            return _status_result(cfg, state)
        return _text_result(f"Tool {name!r} ist nicht verfuegbar", True)
    except Exception as exc:
        return _text_result(str(exc), True)


def _rpc_error(request_id, code: int, message: str) -> str:
    return json.dumps(
        {"jsonrpc": "2.0", "id": request_id, "error": {"code": code, "message": message}},
        ensure_ascii=False,
    )


def handle_line(line: str, cfg: BeltConfig, state: ServerState) -> str:
    try:
        message = json.loads(line)
    except (TypeError, ValueError) as exc:
        return _rpc_error(None, -32700, f"Parse error: {exc}")
    if not isinstance(message, dict):
        return _rpc_error(None, -32600, "Invalid Request")
    if "id" not in message:
        return ""
    request_id = message.get("id")
    method = message.get("method")
    params = message.get("params", {})
    if not isinstance(params, dict):
        return _rpc_error(request_id, -32602, "Invalid params")
    try:
        if method == "initialize":
            result = {
                "protocolVersion": params.get("protocolVersion", "2024-11-05"),
                "capabilities": {"tools": {"listChanged": False}},
                "serverInfo": {"name": "denker-guertel", "version": "1.0.0"},
            }
        elif method == "ping":
            result = {}
        elif method == "tools/list":
            result = {"tools": list_tools(cfg)}
        elif method == "tools/call":
            name = params.get("name", "")
            arguments = params.get("arguments", {})
            if not isinstance(arguments, dict):
                return _rpc_error(request_id, -32602, "Invalid params")
            result = _call_tool(str(name), arguments, cfg, state)
        else:
            return _rpc_error(request_id, -32601, f"Method not found: {method}")
    except Exception as exc:
        return _rpc_error(request_id, -32603, str(exc))
    return json.dumps({"jsonrpc": "2.0", "id": request_id, "result": result}, ensure_ascii=False)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, default=SQL_DIR / "belt.db")
    parser.add_argument("--registry", type=Path, default=SQL_DIR / "lookups.yaml")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument(
        "--no-mem0",
        action="store_true",
        help="Dienstjournal deaktivieren, auch wenn die Config mem0 enthaelt",
    )
    args = parser.parse_args(argv)
    cfg = BeltConfig.load(args.config)
    if args.no_mem0:
        cfg.mem0 = None
    state = ServerState(db_path=args.db, registry_path=args.registry, no_mem0=args.no_mem0)
    for line in sys.stdin:
        response = handle_line(line, cfg, state)
        if response:
            print(response, flush=True)


if __name__ == "__main__":
    main()

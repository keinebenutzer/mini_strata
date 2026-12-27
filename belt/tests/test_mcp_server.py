"""Behavior tests for the stdio MCP server."""
from __future__ import annotations

import json
import sqlite3
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
BELT_DIR = REPO_ROOT / "belt"
SERVER = BELT_DIR / "mcp_server.py"


def _request(cfg, state, method: str, params: dict | None = None, request_id=1):
    from mcp_server import handle_line

    message = {"jsonrpc": "2.0", "id": request_id, "method": method}
    if params is not None:
        message["params"] = params
    return json.loads(handle_line(json.dumps(message), cfg, state))


def _tool_names(response) -> list[str]:
    return [tool["name"] for tool in response["result"]["tools"]]


def test_no_mem0_flag_hides_dienstjournal(tmp_path: Path) -> None:
    config_path = tmp_path / "belt_config.json"
    config_path.write_text(
        json.dumps({"mem0": {"url": "https://mem0.example.invalid", "user_id": "test"}}),
        encoding="utf-8",
    )
    message = {"jsonrpc": "2.0", "id": 1, "method": "tools/list"}
    completed = subprocess.run(
        [sys.executable, str(SERVER), "--config", str(config_path), "--no-mem0"],
        input=json.dumps(message) + "\n",
        cwd=str(tmp_path),
        text=True,
        capture_output=True,
        check=False,
        timeout=30,
    )
    assert completed.returncode == 0, completed.stderr
    response = json.loads(completed.stdout)
    assert _tool_names(response) == ["wissen_suchen", "guertel_status"]


def test_tools_list_without_config(tmp_path: Path) -> None:
    from mcp_server import BeltConfig, ServerState

    config_path = tmp_path / "belt_config.json"
    config_path.write_text("{}", encoding="utf-8")
    cfg = BeltConfig.load(config_path)
    state = ServerState(
        db_path=tmp_path / "missing.db",
        registry_path=tmp_path / "missing.yaml",
    )
    response = _request(cfg, state, "tools/list")
    assert _tool_names(response) == ["wissen_suchen", "guertel_status"]
    for tool in response["result"]["tools"]:
        assert tool["inputSchema"]["additionalProperties"] is False


def test_dienstjournal_registered_only_when_configured(tmp_path: Path) -> None:
    from mcp_server import BeltConfig, ServerState

    config_path = tmp_path / "belt_config.json"
    config_path.write_text(
        json.dumps({"mem0": {"url": "https://mem0.example.invalid", "user_id": "test"}}),
        encoding="utf-8",
    )
    cfg = BeltConfig.load(config_path)
    state = ServerState(
        db_path=tmp_path / "missing.db",
        registry_path=tmp_path / "missing.yaml",
    )
    response = _request(cfg, state, "tools/list")
    assert _tool_names(response) == ["wissen_suchen", "dienstjournal", "guertel_status"]


def test_wissen_suchen_loud_without_db(tmp_path: Path) -> None:
    from mcp_server import BeltConfig, ServerState

    cfg = BeltConfig()
    state = ServerState(
        db_path=tmp_path / "missing.db",
        registry_path=tmp_path / "missing.yaml",
    )
    response = _request(
        cfg,
        state,
        "tools/call",
        {"name": "wissen_suchen", "arguments": {"query": "Welchen Pin?"}},
    )
    result = response["result"]
    assert result["isError"] is True
    assert "build_db.py" in result["content"][0]["text"]


def test_mem0_down_is_loud_no_fallback(tmp_path: Path, monkeypatch) -> None:
    import httpx

    from mcp_server import BeltConfig, ServerState

    def connection_down(*args, **kwargs):
        raise httpx.ConnectError("test connection refused")

    monkeypatch.setattr(httpx, "post", connection_down)
    cfg = BeltConfig(mem0={"url": "https://mem0.example.invalid", "user_id": "test"})
    state = ServerState(
        db_path=tmp_path / "missing.db",
        registry_path=tmp_path / "missing.yaml",
    )
    response = _request(
        cfg,
        state,
        "tools/call",
        {"name": "dienstjournal", "arguments": {"query": "Was weißt du?"}},
    )
    result = response["result"]
    text = result["content"][0]["text"]
    assert result["isError"] is True
    assert "nicht erreichbar" in text
    assert "build_db.py" not in text
    assert "(via sql:" not in text


def test_call_reaches_sql_belt(tmp_path: Path) -> None:
    from mcp_server import BeltConfig, ServerState

    db_path = tmp_path / "stub.db"
    registry_path = tmp_path / "stub.yaml"
    with sqlite3.connect(db_path) as connection:
        connection.execute(
            "CREATE TABLE guertel_fakten "
            "(id INTEGER PRIMARY KEY, art TEXT, name TEXT, wert TEXT, quelle TEXT)"
        )
        connection.execute(
            "INSERT INTO guertel_fakten (art, name, wert, quelle) VALUES (?, ?, ?, ?)",
            ("pin", "Bienenelfe-Mini-GGUF", "Bienenelfe-Mini-GGUF: abcdef12", "terminal/setup.py"),
        )
    registry_path.write_text(
        """pin_zu_modell:
  beschreibung: "sha8-Pin eines Modells"
  keywords: [pin, sha8, modell]
  select: "SELECT art, name, wert, quelle FROM guertel_fakten WHERE art = 'pin' AND name = :name"
  params:
    name: '[A-Za-z0-9._-]+'
  extraktion: longest
""",
        encoding="utf-8",
    )
    cfg = BeltConfig()
    state = ServerState(db_path=db_path, registry_path=registry_path)
    response = _request(
        cfg,
        state,
        "tools/call",
        {
            "name": "wissen_suchen",
            "arguments": {"query": "Welchen Pin hat Bienenelfe-Mini-GGUF?"},
        },
    )
    result = response["result"]
    assert result["isError"] is False
    text = result["content"][0]["text"]
    assert "- pin | Bienenelfe-Mini-GGUF" in text
    assert "(via sql:pin_zu_modell)" in text


def test_tools_list_rejects_invalid_params(tmp_path: Path) -> None:
    from mcp_server import BeltConfig, ServerState

    cfg = BeltConfig()
    state = ServerState(
        db_path=tmp_path / "missing.db",
        registry_path=tmp_path / "missing.yaml",
    )
    response = _request(cfg, state, "tools/list", params=[], request_id=7)
    assert response["id"] == 7
    assert response.get("error", {}).get("code") == -32602
    assert "result" not in response


def test_tools_call_rejects_invalid_arguments(tmp_path: Path) -> None:
    from mcp_server import BeltConfig, ServerState

    cfg = BeltConfig()
    state = ServerState(
        db_path=tmp_path / "missing.db",
        registry_path=tmp_path / "missing.yaml",
    )
    response = _request(
        cfg,
        state,
        "tools/call",
        {"name": "guertel_status", "arguments": []},
        request_id=8,
    )
    assert response["id"] == 8
    assert response.get("error", {}).get("code") == -32602
    assert "result" not in response


def test_stdio_smoke_with_real_database(tmp_path: Path) -> None:
    db_path = tmp_path / "isolated.db"
    registry_path = tmp_path / "isolated-registry.yaml"
    registry_path.write_text(
        (BELT_DIR / "sql" / "lookups.yaml").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    config_path = tmp_path / "missing-config.json"
    build = subprocess.run(
        [
            sys.executable,
            str(BELT_DIR / "sql" / "build_db.py"),
            "--repo",
            str(REPO_ROOT),
            "--out",
            str(db_path),
        ],
        cwd=str(REPO_ROOT),
        text=True,
        capture_output=True,
        check=False,
        timeout=30,
    )
    assert build.returncode == 0, build.stderr

    messages = [
        {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2024-11-05"}},
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
        {
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {"name": "guertel_status", "arguments": {}},
        },
    ]
    completed = subprocess.run(
        [
            sys.executable,
            str(SERVER),
            "--db",
            str(db_path),
            "--registry",
            str(registry_path),
            "--config",
            str(config_path),
        ],
        input="\n".join(json.dumps(message) for message in messages) + "\n",
        cwd=str(tmp_path),
        text=True,
        capture_output=True,
        check=False,
        timeout=30,
    )
    assert completed.returncode == 0, completed.stderr
    responses = [json.loads(line) for line in completed.stdout.splitlines() if line.strip()]
    assert len(responses) == 3, completed.stdout
    assert responses[0]["id"] == 1
    assert responses[0]["result"]["serverInfo"]["name"] == "denker-guertel"
    assert _tool_names(responses[1]) == ["wissen_suchen", "guertel_status"]
    status = responses[2]["result"]
    assert status["isError"] is False
    status_text = status["content"][0]["text"]
    assert db_path.name in status_text
    assert registry_path.name in status_text
    assert "pin" in status_text
    assert "mem0: nicht konfiguriert" in status_text

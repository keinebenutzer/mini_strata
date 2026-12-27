"""Prove the legacy stdio handshake and clean shutdown on stdin EOF."""
from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
BELT_DIR = REPO_ROOT / "belt"
SERVER = BELT_DIR / "mcp_server.py"
BUILD_DB = BELT_DIR / "sql" / "build_db.py"
REGISTRY = BELT_DIR / "sql" / "lookups.yaml"


def test_stdio_handshake_and_clean_eof(tmp_path: Path) -> None:
    """A wrong notification answer, missing tool, SQL failure, or hung EOF fails."""
    db_path = tmp_path / "handshake.db"
    registry_path = tmp_path / "handshake-registry.yaml"
    config_path = tmp_path / "missing-config.json"
    shutil.copyfile(REGISTRY, registry_path)

    build = subprocess.run(
        [sys.executable, str(BUILD_DB), "--repo", str(REPO_ROOT), "--out", str(db_path)],
        cwd=str(REPO_ROOT),
        text=True,
        capture_output=True,
        check=False,
        timeout=30,
    )
    assert build.returncode == 0, build.stderr

    setup_text = (REPO_ROOT / "terminal" / "setup.py").read_text(encoding="utf-8")
    pin = re.search(
        r'^\s*"Aleph-Alpha/Bienenelfe-Mini-GGUF"\s*:\s*"([0-9a-f]{40})"',
        setup_text,
        re.MULTILINE,
    )
    assert pin is not None, "known pin missing from setup.py"
    expected_sha8 = pin.group(1)[:8]

    messages = [
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {
                "protocolVersion": "2024-11-05",
                "capabilities": {},
                "clientInfo": {"name": "stdio-test", "version": "1.0.0"},
            },
        },
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}},
        {
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {
                "name": "wissen_suchen",
                "arguments": {"query": "Welchen Pin und sha8 hat Bienenelfe-Mini-GGUF?"},
            },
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
        cwd=str(tmp_path),
        input="\n".join(json.dumps(message) for message in messages) + "\n",
        text=True,
        capture_output=True,
        check=False,
        timeout=30,
    )

    # subprocess.run closes stdin; a zero exit and a bounded wait prove clean EOF handling.
    assert completed.returncode == 0, completed.stderr
    assert completed.stderr == "", completed.stderr
    responses = [json.loads(line) for line in completed.stdout.splitlines() if line.strip()]
    assert len(responses) == 3, completed.stdout
    assert [response["id"] for response in responses] == [1, 2, 3]

    initialized = responses[0]
    assert initialized["jsonrpc"] == "2.0"
    assert initialized["result"]["protocolVersion"] == "2024-11-05"
    assert initialized["result"]["serverInfo"] == {"name": "denker-guertel", "version": "1.0.0"}
    assert initialized["result"]["capabilities"] == {"tools": {"listChanged": False}}

    listed = responses[1]["result"]["tools"]
    assert [tool["name"] for tool in listed] == ["wissen_suchen", "guertel_status"]
    assert all(tool["inputSchema"]["additionalProperties"] is False for tool in listed)

    called = responses[2]["result"]
    assert called["isError"] is False
    assert len(called["content"]) == 1
    assert called["content"][0]["type"] == "text"
    text = called["content"][0]["text"]
    assert isinstance(text, str)
    assert "Bienenelfe-Mini-GGUF" in text
    assert expected_sha8 in text
    assert "(via sql:pin_zu_modell)" in text

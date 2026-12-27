"""CLI contract tests for the example fact registry."""
from __future__ import annotations

import re
import sqlite3
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
BUILD_SCRIPT = REPO_ROOT / "belt" / "sql" / "build_db.py"


def _build(repo: Path, out: Path) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(BUILD_SCRIPT), "--repo", str(repo), "--out", str(out)],
        cwd=str(REPO_ROOT),
        text=True,
        capture_output=True,
        check=False,
    )


def test_finds_known_pin(tmp_path: Path) -> None:
    setup_text = (REPO_ROOT / "terminal" / "setup.py").read_text(encoding="utf-8")
    match = re.search(
        r'^\s*"Aleph-Alpha/Bienenelfe-Mini-GGUF"\s*:\s*"([0-9a-f]{40})"',
        setup_text,
        re.MULTILINE,
    )
    assert match is not None, "known pin missing from setup.py"
    model = "Aleph-Alpha/Bienenelfe-Mini-GGUF"
    expected = match.group(1)[:8]

    db_path = tmp_path / "registry.db"
    result = _build(REPO_ROOT, db_path)
    assert result.returncode == 0, result.stderr
    with sqlite3.connect(db_path) as connection:
        row = connection.execute(
            "SELECT wert FROM guertel_fakten WHERE art='pin' AND name LIKE ?",
            (f"%{model}%",),
        ).fetchone()
    assert row is not None, "known model pin was not registered"
    assert row[0].startswith(model), "model name must lead the value"
    assert expected in row[0], "registered pin does not match setup.py"


def test_loud_on_missing_artifact(tmp_path: Path) -> None:
    db_path = tmp_path / "missing.db"
    result = _build(tmp_path, db_path)
    assert result.returncode != 0, "empty repository must not produce an empty registry"
    assert "terminal/setup.py" in result.stderr, result.stderr
    assert not db_path.exists(), "failed build must not leave a database"


def test_row_count_floor(tmp_path: Path) -> None:
    db_path = tmp_path / "registry.db"
    result = _build(REPO_ROOT, db_path)
    assert result.returncode == 0, result.stderr
    with sqlite3.connect(db_path) as connection:
        count = connection.execute("SELECT COUNT(*) FROM guertel_fakten").fetchone()[0]
    assert count >= 20, f"expected at least 20 facts, got {count}"


def test_familie_aus_setup_constanten(tmp_path: Path) -> None:
    setup_text = (REPO_ROOT / "terminal" / "setup.py").read_text(encoding="utf-8")
    entry = re.search(
        r'^    "qwen36":\s*\{(.*?)^    "ornith":\s*\{',
        setup_text,
        re.MULTILINE | re.DOTALL,
    )
    assert entry is not None, "qwen36 constant entry missing"
    body = entry.group(1)

    def field(name: str) -> str:
        match = re.search(rf'"{name}"\s*:\s*"([^"]+)"', body)
        assert match is not None, f"{name} missing from qwen36 entry"
        return match.group(1)

    family_name = field("name")
    expected = f"{family_name}: {field('title')} — {field('by')}"
    db_path = tmp_path / "registry.db"
    result = _build(REPO_ROOT, db_path)
    assert result.returncode == 0, result.stderr
    with sqlite3.connect(db_path) as connection:
        count = connection.execute(
            "SELECT COUNT(*) FROM guertel_fakten WHERE art='familie'"
        ).fetchone()[0]
        row = connection.execute(
            "SELECT wert, quelle FROM guertel_fakten WHERE art='familie' AND name=?",
            (family_name,),
        ).fetchone()
    assert count >= 5, f"expected at least 5 setup families, got {count}"
    assert row == (expected, "terminal/setup.py"), row


def test_same_basename_pins_are_distinct(tmp_path: Path) -> None:
    from sql.build_db import read_pins

    (tmp_path / "terminal").mkdir()
    (tmp_path / "terminal" / "setup.py").write_text(
        """HF_REVISIONS = {
    "owner-a/Same-GGUF": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
    "owner-b/Same-GGUF": "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb",
}
""",
        encoding="utf-8",
    )
    facts = read_pins(tmp_path)
    assert len(facts) == 2
    assert {fact[1] for fact in facts} == {"owner-a/Same-GGUF", "owner-b/Same-GGUF"}
    assert all(fact[1] in fact[2] for fact in facts)


def test_size_pins_are_registered(tmp_path: Path) -> None:
    db_path = tmp_path / "registry.db"
    result = _build(REPO_ROOT, db_path)
    assert result.returncode == 0, result.stderr
    with sqlite3.connect(db_path) as connection:
        rows = connection.execute(
            "SELECT name, wert FROM guertel_fakten WHERE art='pin' AND wert LIKE '%groesse%'"
        ).fetchall()
    assert rows, "no literal size pin was registered"
    assert any("Bytes" in row[1] for row in rows)


def test_unknown_family_constant_is_loud(tmp_path: Path, capsys) -> None:
    from sql.build_db import read_families

    (tmp_path / "terminal").mkdir()
    (tmp_path / "terminal" / "setup.py").write_text(
        """FAMILIES = {
    "known": {"title": "Known", "by": "Tester", "name": "known"},
}
OWN_PATH_FAMILIES = {
    "own": {"title": "Own", "by": "Tester", "name": "own"},
}
UNKNOWN_FAMILIES = {
    dynamic_key: {"title": dynamic_title, "by": dynamic_by},
}
""",
        encoding="utf-8",
    )
    assert len(read_families(tmp_path)) == 2
    captured = capsys.readouterr()
    assert "UNKNOWN_FAMILIES" in captured.err, captured.err


def test_annotated_family_constants_are_processed_or_loud(tmp_path: Path, capsys) -> None:
    from sql.build_db import read_families

    (tmp_path / "terminal").mkdir()
    (tmp_path / "terminal" / "setup.py").write_text(
        """FAMILIES = {
    "known": {"title": "Known", "by": "Tester", "name": "known"},
}
FEED_FAMILIES: dict = {
    "feed": {"title": "Feed", "by": "Tester", "name": "feed"},
}
UNKNOWN_FAMILIES: dict = {
    dynamic_key: {"title": dynamic_title, "by": dynamic_by},
}
""",
        encoding="utf-8",
    )
    facts = read_families(tmp_path)
    assert len(facts) == 2
    assert {fact[1] for fact in facts} == {"known", "feed"}
    captured = capsys.readouterr()
    assert "UNKNOWN_FAMILIES" in captured.err, captured.err


def test_dynamic_pins_are_loud(tmp_path: Path) -> None:
    setup_text = (REPO_ROOT / "terminal" / "setup.py").read_text(encoding="utf-8")
    assignment = re.search(
        r"^HF_REVISIONS\[([^\]]+)\]\s*=\s*([A-Za-z_][A-Za-z0-9_.]*)",
        setup_text,
        re.MULTILINE,
    )
    assert assignment is not None, "dynamic pin assignment missing"
    target, source = assignment.groups()

    db_path = tmp_path / "registry.db"
    result = _build(REPO_ROOT, db_path)
    assert result.returncode == 0, result.stderr
    expected = f"dynamische HF-Pin-Zuweisung {target} = {source} nicht ausgewertet"
    assert expected in result.stderr, result.stderr

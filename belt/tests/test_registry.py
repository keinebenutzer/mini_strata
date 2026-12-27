"""Tests for the named SQL registry using the real SqlBelt class."""
from __future__ import annotations

import re
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest

from belts.sqlbelt import SqlBelt
from belts.types import BeltFact, BeltUnavailableError

REPO_ROOT = Path(__file__).resolve().parents[2]
BELT_ROOT = Path(__file__).resolve().parents[1]
BUILD_SCRIPT = BELT_ROOT / "sql" / "build_db.py"
REGISTRY = BELT_ROOT / "sql" / "lookups.yaml"
EXPECTED_QUERIES = {
    "fakten_zu_stichwort",
    "familie_details",
    "pin_zu_modell",
    "rezept_fuer",
    "version_von",
}


@pytest.fixture
def belt(tmp_path: Path) -> SqlBelt:
    """Build a fresh example database and open it with an explicit registry path."""
    db_path = tmp_path / "registry.db"
    result = subprocess.run(
        [sys.executable, str(BUILD_SCRIPT), "--repo", str(REPO_ROOT), "--out", str(db_path)],
        cwd=str(REPO_ROOT),
        text=True,
        capture_output=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    return SqlBelt(db_path, registry=REGISTRY)


def test_registry_ids(belt: SqlBelt) -> None:
    assert set(belt.registry) == EXPECTED_QUERIES


def test_pin_lookup_exakt(belt: SqlBelt) -> None:
    setup_text = (REPO_ROOT / "terminal" / "setup.py").read_text(encoding="utf-8")
    match = re.search(
        r'^\s*"Aleph-Alpha/Bienenelfe-Mini-GGUF"\s*:\s*"([0-9a-f]{40})"',
        setup_text,
        re.MULTILINE,
    )
    assert match is not None, "known pin missing from setup.py"
    expected = match.group(1)[:8]

    facts = belt.search("Welchen sha8-Pin hat Bienenelfe-Mini-GGUF?")
    assert facts
    assert all(isinstance(fact, BeltFact) for fact in facts)
    assert any(fact.source == "sql:pin_zu_modell" for fact in facts)
    assert any(expected in fact.text for fact in facts)


def test_size_pin_lookup(belt: SqlBelt) -> None:
    facts = belt.run("pin_zu_modell", {"name_like": "groesse"})
    assert facts
    assert any("groesse" in fact.text for fact in facts)


def test_fact_keyword_lookup(belt: SqlBelt) -> None:
    facts = belt.run("fakten_zu_stichwort", {"name_like": "nanbeige"})
    assert facts
    assert any("nanbeige" in fact.text.lower() for fact in facts)


def test_family_details_lookup(belt: SqlBelt) -> None:
    facts = belt.search("Welche Details hat die Familie qwen3.8-flash-next?")
    assert facts
    assert any(fact.source == "sql:familie_details" for fact in facts)


def test_recipe_lookup(belt: SqlBelt) -> None:
    facts = belt.search("Welches Rezept fuer Nanbeige?")
    assert facts
    assert any(fact.source == "sql:rezept_fuer" for fact in facts)


def test_version_lookup(belt: SqlBelt) -> None:
    facts = belt.search("Welche Version hat strata engine?")
    assert facts
    assert any(fact.source == "sql:version_von" for fact in facts)


def test_unbekanntes_stichwort_laut(belt: SqlBelt) -> None:
    with pytest.raises(BeltUnavailableError) as exc:
        belt.search("xyzzy")
    assert "kein Registry-Treffer" in str(exc.value)


def test_kein_freies_sql(belt: SqlBelt) -> None:
    with pytest.raises(ValueError):
        belt.run("DROP TABLE guertel_fakten", {})


def test_same_basename_pin_lookup_keeps_full_repo_names(tmp_path: Path) -> None:
    db_path = tmp_path / "same-basename.db"
    with sqlite3.connect(db_path) as connection:
        connection.execute(
            "CREATE TABLE guertel_fakten (art TEXT, name TEXT, wert TEXT, quelle TEXT)"
        )
        connection.executemany(
            "INSERT INTO guertel_fakten (art, name, wert, quelle) VALUES (?, ?, ?, ?)",
            [
                ("pin", "owner-a/Same-GGUF", "a" * 40, "terminal/setup.py"),
                ("pin", "owner-b/Same-GGUF", "b" * 40, "terminal/setup.py"),
            ],
        )
    belt = SqlBelt(db_path, registry=REGISTRY)
    rows = belt.run("pin_zu_modell", {"name_like": "Same-GGUF"})
    assert len(rows) == 2
    texts = [row.text for row in rows]
    assert any("owner-a/Same-GGUF" in text for text in texts)
    assert any("owner-b/Same-GGUF" in text for text in texts)

    selected = belt.search("Welchen Pin hat owner-a/Same-GGUF?")
    assert len(selected) == 1, [row.text for row in selected]
    assert "owner-a/Same-GGUF" in selected[0].text
    assert "owner-b/Same-GGUF" not in selected[0].text

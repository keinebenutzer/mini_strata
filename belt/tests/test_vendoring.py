"""Integrity and marker-neutral tests for the vendored belts package."""
from __future__ import annotations

import hashlib
import re
from pathlib import Path

from belts.config import BELT_CAP


BELT_ROOT = Path(__file__).resolve().parents[1]
BELTS_DIR = BELT_ROOT / "belts"
PIN_FILE = BELT_ROOT / "UPSTREAM.sha256"
MARKER_PARTS = (
    "kl" + "app",
    "po" + "tt",
    "2" + "gb",
    "8" + "gb",
    "16" + "gb",
    "her" + "mes",
    "open" + "code",
    "git" + "ea",
    "/" + "workspace",
    "/" + "work/",
)
MARKER_RE = re.compile("|".join(re.escape(marker) for marker in MARKER_PARTS))


def _pin_entries() -> dict[str, str]:
    entries: dict[str, str] = {}
    for line in PIN_FILE.read_text(encoding="utf-8").splitlines():
        if not line or line.startswith("#"):
            continue
        digest, relative = line.split("  ", 1)
        entries[relative] = digest
    return entries


def _source_files(belts_dir: Path) -> list[Path]:
    return sorted(path for path in belts_dir.rglob("*.py") if path.is_file())


def test_package_imports() -> None:
    assert BELT_CAP == 600


def test_vendored_tree_matches_pin() -> None:
    for relative, expected in _pin_entries().items():
        path = BELT_ROOT / relative
        assert path.is_file(), f"missing vendored file: {relative}"
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        assert actual == expected, f"hash mismatch: {relative}"


def test_pin_lists_every_file() -> None:
    pinned = set(_pin_entries())
    present = {
        path.relative_to(BELT_ROOT).as_posix()
        for path in _source_files(BELTS_DIR)
    }
    assert pinned == present, f"pin/tree mismatch: pinned={sorted(pinned)}, present={sorted(present)}"


def test_no_internal_markers() -> None:
    files = _source_files(BELTS_DIR)
    assert files, "vendored tree is empty"
    hits: list[str] = []
    for path in files:
        text = path.read_text(encoding="utf-8")
        for marker in MARKER_RE.findall(text):
            hits.append(f"{path.relative_to(BELT_ROOT)}: {marker}")
    assert not hits, "internal markers in vendored tree:\n" + "\n".join(hits)


def test_marker_list_is_complete() -> None:
    assert len(MARKER_PARTS) == 10
    for marker in MARKER_PARTS:
        assert MARKER_RE.search(marker), marker


def test_generated_pycache_is_ignored(tmp_path: Path) -> None:
    source = tmp_path / "source.py"
    source.write_text("", encoding="utf-8")
    cache = tmp_path / "__pycache__"
    cache.mkdir()
    (cache / "generated.pyc").write_bytes(b"\xff\x00")
    assert _source_files(tmp_path) == [source]


def test_public_provenance_is_marker_neutral() -> None:
    hits: list[str] = []
    for path in (PIN_FILE, BELT_ROOT / "PATCHES.md"):
        text = path.read_text(encoding="utf-8")
        for marker in MARKER_RE.findall(text):
            hits.append(f"{path.relative_to(BELT_ROOT)}: {marker}")
    assert not hits, "internal markers in public provenance:\n" + "\n".join(hits)

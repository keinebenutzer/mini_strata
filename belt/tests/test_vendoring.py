"""Integrity and marker-neutral tests for the vendored belts package."""
from __future__ import annotations

import hashlib
import re
from pathlib import Path

from belts.config import BELT_CAP


BELT_ROOT = Path(__file__).resolve().parents[1]
BELTS_DIR = BELT_ROOT / "belts"
PIN_FILE = BELT_ROOT / "UPSTREAM.sha256"
MARKER_RE = re.compile(r"klapp|pott|2gb|8gb|16gb|hermes|opencode|gitea|/workspace|/work/")


def _pin_entries() -> dict[str, str]:
    entries: dict[str, str] = {}
    for line in PIN_FILE.read_text(encoding="utf-8").splitlines():
        if not line or line.startswith("#"):
            continue
        digest, relative = line.split("  ", 1)
        entries[relative] = digest
    return entries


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
        for path in BELTS_DIR.rglob("*")
        if path.is_file()
    }
    assert pinned == present, f"pin/tree mismatch: pinned={sorted(pinned)}, present={sorted(present)}"


def test_no_internal_markers() -> None:
    files = [path for path in BELTS_DIR.rglob("*") if path.is_file()]
    assert files, "vendored tree is empty"
    hits: list[str] = []
    for path in files:
        text = path.read_text(encoding="utf-8")
        for marker in MARKER_RE.findall(text):
            hits.append(f"{path.relative_to(BELT_ROOT)}: {marker}")
    assert not hits, "internal markers in vendored tree:\n" + "\n".join(hits)

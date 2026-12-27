"""Build a small SQLite registry from repository artifacts."""
from __future__ import annotations

import argparse
import json
import re
import sqlite3
import sys
from pathlib import Path

BELT_CAP = 600
SETUP_SOURCE = "terminal/setup.py"
RECIPE_DIR = "terminal/recipes"
ENGINE_SOURCE = "engine/CMakeLists.txt"
TERMINAL_SOURCE = "terminal/strata_cli/__init__.py"


def unclassified(message: str) -> None:
    """Report artifacts that cannot be classified without dropping the build."""
    print(f"unclassified artifact: {message}", file=sys.stderr)


def require_file(repo: Path, relative: str) -> Path:
    path = repo / relative
    if not path.is_file():
        raise ValueError(f"missing artifact: {relative}")
    return path


def capped_value(name: str, detail: str) -> str:
    value = f"{name}: {detail}"
    if len(value) > BELT_CAP:
        return value[: BELT_CAP - 3] + "..."
    return value


def read_recipes(repo: Path) -> list[tuple[str, str, str, str]]:
    directory = repo / RECIPE_DIR
    paths = sorted(directory.glob("*.json")) if directory.is_dir() else []
    if not paths:
        raise ValueError(f"missing artifact: {RECIPE_DIR}/*.json")

    facts: list[tuple[str, str, str, str]] = []
    for path in paths:
        relative = path.relative_to(repo).as_posix()
        try:
            recipe = json.loads(path.read_text(encoding="utf-8"))
            family = recipe["family"]
            args = recipe["args"]
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"invalid artifact: {relative}: {exc}") from exc
        if not isinstance(family, str) or not family or not isinstance(args, list):
            raise ValueError(f"invalid artifact: {relative}: family and args are required")
        facts.append(("familie", family, capped_value(family, "model family"), relative))
        encoded_args = json.dumps(args, ensure_ascii=False, separators=(",", ":"))
        facts.append(("rezept", family, capped_value(family, encoded_args), relative))
    return facts


def read_pins(repo: Path) -> list[tuple[str, str, str, str]]:
    path = require_file(repo, SETUP_SOURCE)
    text = path.read_text(encoding="utf-8")
    block = re.search(r"^HF_REVISIONS\s*=\s*\{(.*?)^\}", text, re.MULTILINE | re.DOTALL)
    if block is None:
        raise ValueError(f"invalid artifact: {SETUP_SOURCE}: HF_REVISIONS not found")

    facts: list[tuple[str, str, str, str]] = []
    for line in block.group(1).splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        entry = re.match(r'\s*"([^"]+)"\s*:\s*"([0-9a-f]{40})"', line)
        if entry is None:
            unclassified(f"{SETUP_SOURCE}: {line.strip()}")
            continue
        repository, revision = entry.groups()
        model = repository.rsplit("/", 1)[-1]
        if not model:
            unclassified(f"{SETUP_SOURCE}: {repository}")
            continue
        facts.append(("pin", model, capped_value(model, revision[:8]), SETUP_SOURCE))
    if not facts:
        raise ValueError(f"invalid artifact: {SETUP_SOURCE}: no pins found")
    return facts


def read_versions(repo: Path) -> list[tuple[str, str, str, str]]:
    engine_path = require_file(repo, ENGINE_SOURCE)
    engine_text = engine_path.read_text(encoding="utf-8")
    engine = re.search(r"project\(strata\s+VERSION\s+([0-9]+(?:\.[0-9]+)+)", engine_text)
    if engine is None:
        raise ValueError(f"invalid artifact: {ENGINE_SOURCE}: engine version not found")

    terminal_path = require_file(repo, TERMINAL_SOURCE)
    terminal_text = terminal_path.read_text(encoding="utf-8")
    terminal = re.search(r'^PRODUCT_VERSION\s*=\s*"([0-9]+(?:\.[0-9]+)+)"', terminal_text, re.MULTILINE)
    if terminal is None:
        raise ValueError(f"invalid artifact: {TERMINAL_SOURCE}: product version not found")

    return [
        ("version", "strata engine", capped_value("strata engine", engine.group(1)), ENGINE_SOURCE),
        ("version", "strata terminal", capped_value("strata terminal", terminal.group(1)), TERMINAL_SOURCE),
    ]


def collect_facts(repo: Path) -> list[tuple[str, str, str, str]]:
    require_file(repo, SETUP_SOURCE)
    return read_recipes(repo) + read_pins(repo) + read_versions(repo)


def build_database(repo: Path, out: Path) -> int:
    facts = collect_facts(repo)
    schema = Path(__file__).with_name("schema.sql").read_text(encoding="utf-8")
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        out.unlink()
    with sqlite3.connect(out) as connection:
        connection.executescript(schema)
        connection.executemany(
            "INSERT INTO guertel_fakten (art, name, wert, quelle) VALUES (?, ?, ?, ?)",
            facts,
        )
    return len(facts)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", required=True, type=Path, help="repository root")
    parser.add_argument("--out", required=True, type=Path, help="SQLite output path")
    args = parser.parse_args(argv)
    try:
        count = build_database(args.repo, args.out)
    except (OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(f"wrote {count} facts to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

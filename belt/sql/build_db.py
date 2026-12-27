"""Build a small SQLite registry from repository artifacts.

Literal top-level family, HF_REVISIONS and file-size blocks are covered. Dynamic
assignments are reported on stderr and are neither imported nor evaluated.
"""
from __future__ import annotations

import argparse
import ast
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


def read_families(repo: Path) -> list[tuple[str, str, str, str]]:
    """Read literal entries from top-level Assign or AnnAssign constants ending in FAMILIES."""
    path = require_file(repo, SETUP_SOURCE)
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=SETUP_SOURCE)
    facts: list[tuple[str, str, str, str]] = []
    for node in tree.body:
        if isinstance(node, ast.Assign):
            targets = node.targets
        elif isinstance(node, ast.AnnAssign):
            targets = [node.target]
        else:
            continue
        block_value = node.value
        for target in targets:
            if not isinstance(target, ast.Name):
                continue
            constant = target.id
            if constant != "FAMILIES" and not constant.endswith("FAMILIES"):
                continue
            if not isinstance(block_value, ast.Dict):
                unclassified(f"{SETUP_SOURCE}: {constant} is not a literal family block")
                continue
            constant_facts = 0
            reported = False
            for key, entry_value in zip(block_value.keys, block_value.values):
                block_key = key.value if isinstance(key, ast.Constant) and isinstance(key.value, str) else None
                if block_key is None or not isinstance(entry_value, ast.Dict):
                    unclassified(f"{SETUP_SOURCE}: {constant} has a non-literal family entry")
                    reported = True
                    continue
                fields: dict[str, str] = {}
                for field_key, field_value in zip(entry_value.keys, entry_value.values):
                    if (
                        isinstance(field_key, ast.Constant)
                        and isinstance(field_key.value, str)
                        and isinstance(field_value, ast.Constant)
                        and isinstance(field_value.value, str)
                    ):
                        fields[field_key.value] = field_value.value
                if "title" not in fields or "by" not in fields:
                    unclassified(f"{SETUP_SOURCE}: {constant} {block_key} lacks literal title/by")
                    reported = True
                    continue
                name = fields.get("name", block_key)
                detail = f"{fields['title']} — {fields['by']}"
                facts.append(("familie", name, capped_value(name, detail), SETUP_SOURCE))
                constant_facts += 1
            if constant_facts == 0 and not reported:
                unclassified(f"{SETUP_SOURCE}: {constant} has no literal family entries")
    if not facts:
        raise ValueError(f"invalid artifact: {SETUP_SOURCE}: no literal families found")
    return facts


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
        if not repository:
            unclassified(f"{SETUP_SOURCE}: {repository}")
            continue
        facts.append(("pin", repository, capped_value(repository, revision[:8]), SETUP_SOURCE))

    for line in text.splitlines():
        assignment = re.match(
            r"^HF_REVISIONS\[([^\]]+)\]\s*=\s*([A-Za-z_][A-Za-z0-9_.]*)",
            line,
        )
        if assignment is not None:
            target, source = assignment.groups()
            unclassified(
                f"dynamische HF-Pin-Zuweisung {target} = {source} nicht ausgewertet"
            )
    if not facts:
        raise ValueError(f"invalid artifact: {SETUP_SOURCE}: no pins found")
    return facts


def read_size_pins(repo: Path) -> list[tuple[str, str, str, str]]:
    """Read literal file sizes from setup.py without evaluating dynamic values."""
    path = require_file(repo, SETUP_SOURCE)
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=SETUP_SOURCE)
    facts: list[tuple[str, str, str, str]] = []
    for node in tree.body:
        if not isinstance(node, ast.Assign):
            continue
        for target in node.targets:
            if not isinstance(target, ast.Name):
                continue
            constant = target.id
            if not constant.endswith(("FILES", "SHARDS", "GGUF_BUILDS")):
                continue
            if not isinstance(node.value, ast.Dict):
                unclassified(f"{SETUP_SOURCE}: {constant} is not a literal size block")
                continue
            for key, value in zip(node.value.keys, node.value.values):
                file_name = key.value if isinstance(key, ast.Constant) and isinstance(key.value, str) else None
                if (
                    file_name is None
                    or not isinstance(value, ast.Tuple)
                    or len(value.elts) != 2
                    or not isinstance(value.elts[0], ast.Constant)
                    or not isinstance(value.elts[0].value, int)
                    or not isinstance(value.elts[1], ast.Constant)
                    or not isinstance(value.elts[1].value, str)
                ):
                    unclassified(f"{SETUP_SOURCE}: {constant} has a non-literal size entry")
                    continue
                size = value.elts[0].value
                sha256 = value.elts[1].value
                name = f"{constant}:{file_name}"
                detail = f"groesse {size} Bytes; sha8 {sha256[:8]}"
                facts.append(("pin", name, capped_value(name, detail), SETUP_SOURCE))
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
    return read_families(repo) + read_recipes(repo) + read_pins(repo) + read_size_pins(repo) + read_versions(repo)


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

"""Prüfe alle Projektquelldateien unter `belt/` mit Python-3.10-Syntax.

Generierte Artefaktverzeichnisse wie `.venv` sind ausgenommen; sie existieren nicht im Frisch-Klon.
"""
import ast
from pathlib import Path


BELT_ROOT = Path(__file__).resolve().parents[1]


def _source_files() -> list[Path]:
    return sorted(
        path
        for path in BELT_ROOT.rglob("*.py")
        if path.is_file() and ".venv" not in path.relative_to(BELT_ROOT).parts
    )


def test_python_310_syntax() -> None:
    files = _source_files()
    assert files, "Belt source tree is empty"
    errors: list[str] = []
    for path in files:
        try:
            ast.parse(
                path.read_text(encoding="utf-8"),
                filename=str(path),
                feature_version=(3, 10),
            )
        except SyntaxError as exc:
            errors.append(f"{path.relative_to(BELT_ROOT)}: {exc}")
    assert not errors, "Python 3.10 syntax errors:\n" + "\n".join(errors)

"""Gemeinsame Typen der Guertel."""
from typing import NamedTuple


class BeltFact(NamedTuple):
    text: str
    source: str
    kind: str = ""


class BeltUnavailableError(RuntimeError):
    """Konfigurierter Guertel-Kanal ist nicht erreichbar — laut, kein stiller Fallback."""

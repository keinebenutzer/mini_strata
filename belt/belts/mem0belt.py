"""mem0-Dienstjournal-Guertel — READ-ONLY.

API-Form aus dem mem0-Plugin des Quellprojekts:
  POST <url>/search  {"query": ..., "user_id": ...}   Header: Content-Type: application/json
  Antwort: {"results": [{"memory": ..., "metadata": {...}}]}
Kein Auth-Header. Ein 'limit' wird serverseitig nicht gefuehrt — lokal geschnitten.

Invarianten:
- Leere Ergebnisliste (Embedding-Bank tot -> count 0) ist KEIN Fehler: [].
- Verbindungs-/Zeit-/HTTP-Fehler -> BeltUnavailableError (Nutzerprinzip: laut, kein Fallback).
- Nie /memories schreiben.
"""
import httpx

from belts.config import BELT_CAP
from belts.types import BeltFact, BeltUnavailableError


class Mem0Belt:
    def __init__(self, url: str, user_id: str, timeout_s: float = 6.0) -> None:
        self._url = url.rstrip("/")
        self._user = user_id
        self._timeout_s = timeout_s

    def search(self, query: str, limit: int = 5) -> list[BeltFact]:
        try:
            resp = httpx.post(
                f"{self._url}/search",
                json={"query": query, "user_id": self._user},
                headers={"Content-Type": "application/json"},
                timeout=self._timeout_s,
            )
        except httpx.HTTPError as exc:  # ConnectError, TimeoutException, ...
            raise BeltUnavailableError(f"mem0-Kanal {self._url} nicht erreichbar: {exc}") from exc
        if resp.status_code >= 400:
            raise BeltUnavailableError(f"mem0-Kanal {self._url} antwortete HTTP {resp.status_code}")
        data = resp.json()
        results = data.get("results") if isinstance(data, dict) else data
        facts: list[BeltFact] = []
        for item in results or []:
            if not isinstance(item, dict):
                continue
            memory = " ".join((str(item.get("memory") or "")).split())[:BELT_CAP]
            if not memory:
                continue
            meta = item.get("metadata") or {}
            source = str(meta.get("source") or "mem0") if isinstance(meta, dict) else "mem0"
            facts.append(BeltFact(text=memory, source=source, kind="mem0"))
            if len(facts) >= limit:
                break
        return facts

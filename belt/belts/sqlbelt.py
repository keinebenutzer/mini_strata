"""SQL-Guertel (Task 7): fuehrt ausschliesslich benannte SELECTs aus der Registry.

Der Kopf/Arm waehlt nur `query_id` + Params — freies LLM-SQL gibt es hier nicht
(Injektionsflaeche + kaputte JOINs kleiner Koepfe). Params werden gebunden, nie
interpoliert. DB wird read-only geoeffnet UND per Authorizer auf Lesen beschraenkt
(ro allein schuetzt das Dateisystem nicht: ATTACH war aus der ro-Connection moeglich).
SQLite = heutige Wahrheit, mem0 = Geschichte.
"""
from __future__ import annotations

import re
import sqlite3
from pathlib import Path

import yaml

from belts.config import BELT_CAP
from belts.types import BeltFact, BeltUnavailableError

_STOPWORTER = {"und", "der", "die", "das", "ein", "eine", "von", "mit", "auf", "fuer",
               "nicht", "oder", "sowie", "wie", "welche", "welcher", "welches", "was",
               "ist", "des", "den", "dem", "wer", "wann", "wo", "warum", "wieso",
               "steht", "geht", "gibt", "macht", "man", "auch", "noch", "bei"}


class SqlBelt:
    def __init__(self, db, registry: str | Path = "sql/lookups.yaml"):
        self.db = Path(db)
        self.registry_path = Path(registry)
        if not self.db.is_file():
            raise FileNotFoundError(f"SQL-Guertel: DB {self.db} fehlt — zuerst sql/build_db.py fahren")
        self.registry = self._laden()

    # --- Registry -------------------------------------------------------------
    def _laden(self) -> dict:
        if not self.registry_path.is_file():
            raise FileNotFoundError(f"Registry {self.registry_path} fehlt")
        daten = yaml.safe_load(self.registry_path.read_text(encoding="utf-8"))
        if not isinstance(daten, dict) or not daten:
            raise ValueError(f"Registry {self.registry_path} leer oder kein Mapping")
        for qid, spec in daten.items():
            if not isinstance(spec, dict):
                raise ValueError(f"Registry-Eintrag {qid!r} ist kein Mapping")
            for feld in ("beschreibung", "select"):
                if not spec.get(feld):
                    raise ValueError(f"Registry-Eintrag {qid!r} fehlt '{feld}'")
            # WITH war frueher erlaubt — 'WITH t AS (SELECT 1) DELETE ...' passiert damit
            # die Vorpruefung (Beweis aus dem Review). Nur noch blosses SELECT.
            if not spec["select"].strip().upper().startswith("SELECT"):
                raise ValueError(f"Registry-Eintrag {qid!r}: nur SELECT erlaubt (auch WITH ist hier DML-Vorwand)")
            # LIKE mit Bind-Param ohne ESCAPE ist die stille Wildcard-Verbreiterung
            # (Param '%' liefert alle Zeilen). Registry muss ESCAPE explizit tragen.
            for teil in re.split(r"\bLIKE\b", spec["select"], flags=re.I)[1:]:
                abschnitt = re.split(r"\b(?:AND|ORDER|GROUP|LIMIT|HAVING)\b", teil, flags=re.I)[0]
                if re.search(r":\w+", abschnitt) and "ESCAPE" not in abschnitt.upper():
                    raise ValueError(
                        f"Registry-Eintrag {qid!r}: LIKE mit Bind-Param braucht ESCAPE-Klausel "
                        f"(sonst verbreitern %-/_-Wildcards im Param die Abfrage still)")
        return daten

    # --- Ausfuehrung ------------------------------------------------------------
    def _connect(self) -> sqlite3.Connection:
        """Private API! Read-only UND Authorizer: nur Lesen von Tabellen.
        mode=ro schuetzt nur die Ziel-DB — ohne Authorizer gelang aus ihr heraus
        ATTACH + Schreiben auf fremde Dateien (Review-Beweis 25.12.)."""
        con = sqlite3.connect(f"file:{self.db}?mode=ro", uri=True)
        # Read-Tuer offen halten (LIKE ist ein Funktionsaufruf), alles Schreibende
        # und Dateisystem-Zugriff (ATTACH/DETACH) verweigern der Authorizer.
        erlaubt = {sqlite3.SQLITE_READ}
        for name in ("SQLITE_SELECT", "SQLITE_FUNCTION"):
            code = getattr(sqlite3, name, None)
            if code is not None:
                erlaubt.add(code)

        def _autorisiert(aktion, *_):
            return sqlite3.SQLITE_OK if aktion in erlaubt else sqlite3.SQLITE_DENY

        con.set_authorizer(_autorisiert)
        return con

    @staticmethod
    def _paramnamen(sql: str) -> set[str]:
        return set(re.findall(r":([A-Za-z_][A-Za-z0-9_]*)", sql))

    @staticmethod
    def _like_paramnamen(sql: str) -> set[str]:
        """Param-Namen, die in einem LIKE-Ausdruck stehen — deren Werte wildcardmaskiert."""
        out: set[str] = set()
        for teil in re.split(r"\bLIKE\b", sql, flags=re.I)[1:]:
            abschnitt = re.split(r"\b(?:AND|ORDER|GROUP|LIMIT|HAVING)\b", teil, flags=re.I)[0]
            out.update(re.findall(r":([A-Za-z_][A-Za-z0-9_]*)", abschnitt))
        return out

    @staticmethod
    def _escape_like(w: str) -> str:
        return w.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")

    def run(self, query_id: str, params: dict | None = None) -> list[BeltFact]:
        """Nur Registry-IDs; Params gebunden. Unbekannte ID -> ValueError (laut)."""
        if query_id not in self.registry:
            raise ValueError(
                f"query_id {query_id!r} gibt es nicht in {self.registry_path.name} — "
                f"freies SQL wird nicht ausgefueht; erlaubt: {', '.join(self.registry)}")
        spec = self.registry[query_id]
        sql = spec["select"]
        needed = self._paramnamen(sql)
        gegeben = dict(params or {})
        fehlend = needed - set(gegeben)
        if fehlend:
            raise ValueError(f"query {query_id!r} braucht Params: {', '.join(sorted(fehlend))}")
        like = self._like_paramnamen(sql)
        gebunden = {}
        for k, v in gegeben.items():
            if k not in needed:
                continue
            if k in like and isinstance(v, str):
                # '%'/'_' als 'Name' ist kein Suchbegriff, sondern Parsing-Muell:
                # nach Maskierung waere das 'finde Zeilen mit Prozentzeichen' —
                # Antwort des Belt ist und bleibt: nichts gefunden. (Review-Befund 9)
                if re.fullmatch(r"[%_]+", v):
                    return []
                v = self._escape_like(v)
            gebunden[k] = v
        con = self._connect()
        try:
            zeilen = con.execute(sql, gebunden).fetchall()
        finally:
            con.close()
        return [BeltFact(text=" | ".join(str(z) for z in zeile)[:BELT_CAP],
                         source=f"sql:{query_id}", kind="sql")
                for zeile in zeilen]

    # --- SSA-LOOKUP-Eingang (Guertel-Verschraubung, 26.12.) ----------------------
    # Der Denker-1-Kopf nennt nach dem Compilieren den Namen direkt — die
    # Keyword-Klassifikation der Batterie-Search entfaellt, der Kopf hat bereits
    # gewaehlt. Ausgefuehrt wird trotzdem nur ein Faecher benannter Registry-
    # SELECTs mit gebundenen Params; kein Zeilentreffer -> [] (der Loop meldet
    # laut NOT_FOUND, der Belt raeet nie).
    LOOKUP_FANOUT = [
        ("port_von_dienst", "dienst"),
        ("cron_nach_name", "wort"),
        ("schlagwort", "wort"),
        ("datei_fuer_zweck", "stichwort"),
        ("variablen_name", "stichwort"),
        ("llm_pin_stichwort", "name"),
        ("serve_id_auf_host", "host"),
        ("endpunkt_von_host", "host"),
        ("host_auf_serveid", "serve_id"),
        ("fehlerprotokoll_fund", "maschine"),
    ]

    def lookup_name(self, name: str) -> list[BeltFact]:
        name = (name or "").strip()
        if not name:
            raise ValueError("lookup_name: leerer Name — der Belt raeet nicht")
        fakten: list[BeltFact] = []
        for qid, pname in self.LOOKUP_FANOUT:
            fakten += self.run(qid, {pname: name})
        return fakten

    # --- Batterien-Interface ------------------------------------------------------
    @staticmethod
    def _worttreffer(w: str, frage_lower: str) -> bool:
        """Wortgrenzen statt Substring ('host' in 'hostname' ist KEIN Treffer),
        aber Kuerzel duerfen direkt von Ziffern gefolgt sein ('sha' in 'sha8') —
        die Abkuerzungs-Untergrenze duerfen wir nicht mit der Substring-Flaeche
        bezahlen (Review-Befund 10 + Skill-Lektion 3-Zeichen-Kuerzel)."""
        return re.search(rf"(?<!\w){re.escape(w)}(?:\d|\b)", frage_lower) is not None

    def _ausgeschlossen(self, frage_lower: str, qid: str) -> bool:
        """Registry-Feld 'ausschluss': nennt die Frage eines dieser Woerter (Wortgrenze),
        faellt der Kandidat ganz raus — Kuratierungshebel gegen Nachbarschuss-Fragen."""
        return any(self._worttreffer(str(a).lower(), frage_lower)
                   for a in (self.registry[qid].get("ausschluss") or []))

    def _score(self, frage_lower: str, qid: str) -> int:
        spec = self.registry[qid]
        # Keywords (Setzungen des Registry-Pflegers) zaehlen immer und mit Wortgrenze;
        # Beschreibungwoerter nur ab len>=5 — sonst gewinnt Frage-Rausch.
        woerter = {str(w).lower() for w in spec.get("keywords", []) if len(str(w)) >= 2}
        beschw = {w.strip(".,:;()").lower() for w in spec["beschreibung"].split()}
        score = sum(2 for w in woerter if self._worttreffer(w, frage_lower))
        score += sum(1 for w in beschw
                     if len(w) >= 5 and w not in _STOPWORTER and self._worttreffer(w, frage_lower))
        return score

    def search(self, query: str, limit: int = 3) -> list[BeltFact]:
        """Klassifikation (Keyword-Score) + Parameter-Extraktion + Ausfuehrung.
        Kandidaten in Score-Reihenfolge: fehlende Params, SQL-Fehler oder leere Zeilen
        beim Besten blockieren nicht den naechsten Kandidaten. Kein Kandidat ->
        BeltUnavailableError mit Begruendung (kein Raten). Schwacher Einzeltreffer
        (Score 1) bekommt Unsicherheitsvermerk in den Fakttext."""
        frage_lower = query.lower()
        kandidaten = [(self._score(frage_lower, qid), qid) for qid in self.registry
                      if not self._ausgeschlossen(frage_lower, qid)]
        kandidaten = [(s, qid) for s, qid in sorted(kandidaten, key=lambda t: -t[0]) if s >= 1]
        if not kandidaten:
            raise BeltUnavailableError(
                f"kein Registry-Treffer fuer {query!r} — kein Raten; Lookups: {', '.join(self.registry)}")
        letzte_begr = ""
        for score, qid in kandidaten:
            spec = self.registry[qid]
            params: dict[str, str] = {}
            fuer_langeste = spec.get("extraktion") == "longest"
            fuer_kandidaten = spec.get("extraktion") == "alle"
            for pname, muster in (spec.get("params") or {}).items():
                funde = re.findall(muster, query, re.IGNORECASE)
                # Capture-Gruppen: findall liefert tuples — vor Auswertung auswickeln,
                # sonst wandert ein tuple als Bind-Param in sqlite (ProgrammingError).
                funde = [f[0] if isinstance(f, tuple) else f for f in funde]
                if not funde:
                    continue
                if fuer_kandidaten:
                    params[pname] = max(funde, key=len)  # Rest folgt in der Wiederholung
                else:
                    params[pname] = max(funde, key=len) if fuer_langeste else funde[0]
            fehlend = self._paramnamen(spec["select"]) - set(params)
            if fehlend:
                letzte_begr = f"{qid}: Params in Frage nicht gefunden ({', '.join(sorted(fehlend))})"
                continue
            # 'alle': groesster Fund zuerst, bei leerer Antwort die naechsten —
            # sonst blockiert ein langes Prazisionswort ('Strata-Upstream-Watchdog')
            # einen Treffer, den ein kuerzeres Wort ('Watchdog') in der DB findet.
            versuche = [params]
            if fuer_kandidaten and len(params) == 1:
                pname = next(iter(params))
                alle = sorted(re.findall((spec.get("params") or {})[pname], query, re.IGNORECASE),
                              key=len, reverse=True)
                for w in alle[1:]:
                    versuche.append({pname: w})
            for p in versuche:
                try:
                    zeilen = self.run(qid, p)
                except sqlite3.Error as e:
                    # Registry-SQL, das erst zur Laufzeit kracht, darf nie roh durchgereicht
                    # werden — die Belt-Schnittstelle kennt nur BeltUnavailableError.
                    letzte_begr = f"{qid}: SQL-Fehler {type(e).__name__}: {e}"
                    break
                if zeilen:
                    fakten = zeilen[:limit]
                    if score <= 1:
                        fakten = [BeltFact(text=f"[Klassifikation unsicher: {qid}] {f.text}"[:BELT_CAP],
                                           source=f.source, kind=f.kind) for f in fakten]
                    return fakten
                letzte_begr = f"{qid}: ausgefuehrt, aber keine Zeile in der DB"
        raise BeltUnavailableError(
            f"kein Registry-Treffer fuer {query!r} — {letzte_begr}; Lookups: {', '.join(self.registry)}")

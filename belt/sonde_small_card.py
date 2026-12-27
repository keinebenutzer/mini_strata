# /// script
# requires-python = ">=3.10"
# dependencies = ["httpx"]
# ///
"""Vorher/Nachher-Sonde: nackter Kopf gegen Kopf+Guertel (MCP-Pfad) auf der kleinen Karte.

Die Fakten kommen NUR durch mcp_server.handle_line (tools/call wissen_suchen)
ins Prompt. Soll-Werte sind der Registry selbst abgelesen (gegen die DB
verifiziert, laut SKIP wenn nicht vorhanden) — sha8-Revisions-Pins kann der
kopf nicht kennen, die stehen nur in setup.py.
"""
import json
import sys
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).parent / "belt"))
import mcp_server  # noqa: E402

BASE = "http://127.0.0.1:11435"
MODEL = "bienenelfe-mini-q4_k_m"

SYSTEM = (
    "Du bist ein Assistent. Steht in der Anfrage ein WISSENSBLOCK, gilt NUR "
    "dieser Block fuer Fakten; uebernehme Zahlen, IDs und Pins woertlich. "
    "Steht nichts Passendes im Block, antworte: keine Ahnung."
)

PROBEN = [
    ("elfe_mini",
     "Welchen sha8-Pin hat das HF-Repo 'Aleph-Alpha/Bienenelfe-Mini-GGUF' in dieser Auslieferung?",
     "f6781ff8"),
    ("minicpm5",
     "Welchen sha8-Pin hat das HF-Repo 'openbmb/MiniCPM5-15B-A2.5B-GGUF'?",
     "9f0e57b2"),
    ("elfe_frei",
     "Welchen sha8-Pin hat das HF-Repo 'keinebenutzer/Bienenelfe-Mini-FREI'?",
     "47fbd7c1"),
]


def belt_facts(cfg, question):
    """Eine echte MCP-Runde: initialize, tools/call wissen_suchen."""
    state = mcp_server.ServerState()
    lines = [
        json.dumps({"jsonrpc": "2.0", "id": 1, "method": "initialize",
                    "params": {"protocolVersion": "2024-11-05",
                               "capabilities": {},
                               "clientInfo": {"name": "sonde", "version": "1"}}}),
        json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}),
        json.dumps({"jsonrpc": "2.0", "id": 2, "method": "tools/call",
                    "params": {"name": "wissen_suchen",
                               "arguments": {"query": question}}}),
    ]
    out = [json.loads(r) for r in
           (mcp_server.handle_line(l, cfg, state) for l in lines) if r]
    call = out[-1]
    if call.get("result", {}).get("isError"):
        return None, call["result"]["content"][0]["text"]
    return call["result"]["content"][0]["text"], None


def ask(question, facts=None):
    text = question
    if facts:
        text = f"[WISSENSBLOCK]\n{facts}\n[/WISSENSBLOCK]\n\n{question}"
    r = httpx.post(
        f"{BASE}/v1/chat/completions",
        json={"model": MODEL, "temperature": 0.0, "max_tokens": 700,
              "messages": [{"role": "system", "content": SYSTEM},
                           {"role": "user", "content": text}]},
        timeout=240.0,
    )
    r.raise_for_status()
    return r.json()["choices"][0]["message"]["content"] or ""


def main():
    cfg = mcp_server.BeltConfig.load(Path("belt/belt_config.json"))
    db = __import__("sqlite3").connect("belt/sql/belt.db")
    ergebnis = []
    for name, frage, soll in PROBEN:
        hat = db.execute("SELECT COUNT(*) FROM guertel_fakten WHERE wert LIKE ?",
                         (f"%{soll}%",)).fetchone()[0]
        if not hat:
            print(f"SKIP {name}: Soll {soll} nicht in der Registry")
            continue
        bare = ask(frage)
        facts, err = belt_facts(cfg, frage)
        belt = ask(frage, facts) if facts is not None else None
        bare_ok = soll in bare
        belt_ok = soll in (belt or "")
        ergebnis.append({"name": name, "soll": soll, "bare_ok": bare_ok,
                         "belt_ok": belt_ok, "belt_err": err,
                         "guertel_text": (facts or "")[:400],
                         "bare": bare[:300], "belt": (belt or "")[:300]})
        print(f"{name}: soll={soll} | bare_ok={bare_ok} | belt_ok={belt_ok}")
        print(f"  guertel: {(facts or err or '')[:180]}")
        print(f"  bare   : {bare[:180]}")
        print(f"  belt   : {(belt or '')[:180]}")
    n = len(ergebnis)
    print(f"GESAMT: bare {sum(e['bare_ok'] for e in ergebnis)}/{n} | "
          f"belt {sum(e['belt_ok'] for e in ergebnis)}/{n}")
    Path("sonde_receipt.json").write_text(
        json.dumps(ergebnis, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()

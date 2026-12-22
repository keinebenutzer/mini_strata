#!/usr/bin/env bash
# One delivery cycle for one family: setup -> start via the generated run script -> /health ->
# smoke with a reasoning proof -> decode t/s from the engine log -> clean stop, no orphan.
# Verdict against terminal/tools/delivery_thresholds.json; receipt JSON for the delivery report.
#
# This is the versioned form of the throwaway /tmp/zyklus.sh from the 0.2.37 night — that one was
# gone the next morning and every number had to be re-measured by hand.
#
# Usage:  delivery_cycle.sh <family> [port]
#         ZYK_TREE=<checkout>   (default: this repo's terminal/)
#         ZYK_LOG_DIR=<dir>     (default: /tmp)
# Exit:   0 pass | 1 setup | 2 health | 3 orphan gate | 4 threshold | 9 tree missing
set -u
fam="${1:?usage: delivery_cycle.sh <family> [port]}"
port="${2:-8080}"
HERE="$(cd "$(dirname "$0")" && pwd)"
T="${ZYK_TREE:-$(cd "$HERE/../.." && pwd)}"
LOGD="${ZYK_LOG_DIR:-/tmp}"
mkdir -p "$LOGD"
THRESH="$HERE/delivery_thresholds.json"
[ -d "$T/terminal" ] || { echo "no terminal/ under $T (set ZYK_TREE)"; exit 9; }
[ -f "$THRESH" ] || { echo "missing $THRESH"; exit 9; }

# --- orphan gate (the small-card lesson of 13.12.2026: a serve leaves its llama-server behind, and the
# next start hits the GPU-busy gate).  Report, never kill what this run did not start.
left=$(pgrep -af "serve/server[.]py|llama-server" | grep -v delivery_cycle || true)
if [ -n "$left" ]; then
  echo "ORPHAN GATE: an engine is already running — stop it first (never killed by this script):"
  echo "$left"
  exit 3
fi

cd "$T" || exit 9
echo "== SETUP $fam"
./setup.sh --family "$fam" --yes --no-start > "$LOGD/zyk-setup-$fam.log" 2>&1; se=$?
echo "setup exit=$se"; tail -4 "$LOGD/zyk-setup-$fam.log"
[ $se -ne 0 ] && exit 1

run=$(ls -t "$T"/terminal/run-*.sh 2>/dev/null | head -1)
echo "== START $(basename "$run")"
setsid nohup "$run" < /dev/null > "$LOGD/zyk-run-$fam.log" 2>&1 &
pid=$!
hb=$(python3 -c "import json;print(json.load(open('$THRESH')).get('$fam',{}).get('health_budget_s',240))")
s=000
for i in $(seq 1 $((hb/2))); do
  s=$(curl -s -o /dev/null -w '%{http_code}' "http://127.0.0.1:$port/health" 2>/dev/null)
  [ "$s" = 200 ] && break
  sleep 2
done
health_s=$((i*2))
echo "health=$s nach ${health_s}s"
if [ "$s" != 200 ]; then tail -12 "$LOGD/zyk-run-$fam.log"; kill -TERM -- -"$pid" 2>/dev/null; exit 2; fi

echo "== SMOKE"
curl -s "http://127.0.0.1:$port/v1/chat/completions" -H 'Content-Type: application/json' \
  -d '{"model":"probe","messages":[{"role":"user","content":"Ein Bauer hat 17 Schafe. Alle ausser 9 sterben. Wie viele leben noch? Rechne es kurz durch, dann Antwort."}],"max_tokens":500,"temperature":0.6}' \
  -o "$LOGD/zyk-smoke-$fam.json"

echo "== ZAHLEN"
log=$(ls -t "$T"/terminal/strata-*.log 2>/dev/null | head -1)
echo "log: $(basename "${log:-none}")"
grep -E "eval time|prompt eval time" "${log:-/dev/null}" | tail -2
grep -iE "accept|draft" "${log:-/dev/null}" | tail -3

echo "== STOP"
kill -TERM -- -"$pid" 2>/dev/null
sleep 5
left=$(pgrep -af "serve/server[.]py|llama-server|strata-minicpm5" | grep -v delivery_cycle || true)
echo "uebrige Prozesse: ${left:-keine}"

# --- verdict + receipt (CPU-only; reads the smoke answer and the engine log)
python3 - "$fam" "$THRESH" "$LOGD" "$health_s" "${log:-}" <<'PY'
import json, re, sys
fam, thresh_path, logd, health_s, log = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), sys.argv[5]
th = json.load(open(thresh_path)).get(fam, {})
fails = []

rt = rc = c = None
try:
    r = json.load(open(f"{logd}/zyk-smoke-{fam}.json"))
    m = r["choices"][0]["message"]
    rc = m.get("reasoning_content") or ""
    c = m.get("content") or ""
    u = r.get("usage", {})
    rt = (u.get("completion_tokens_details") or {}).get("reasoning_tokens", 0)
except Exception as e:
    fails.append(f"smoke unreadable: {e}")
if rt is not None:
    print(f"reasoning_tokens={rt} reasoning_zeichen={len(rc)} antwort_zeichen={len(c)}")
    print("DENK:", (rc[:150]).replace("\n", " "))
    print("ANTW:", (c[:200]).replace("\n", " "))
    if rt < th.get("min_reasoning_tokens", 16) and len(rc) < th.get("min_reasoning_tokens", 16):
        fails.append(f"no reasoning proof: reasoning_tokens={rt}, reasoning chars={len(rc)}")
    if not c.strip():
        fails.append("smoke answer empty")

tps = None
if log:
    txt = open(log, errors="replace").read()
    hits = re.findall(r"decode eval time:.*?\(([\d.]+) tokens per second", txt)
    if not hits:  # llama.cpp's plain line
        hits = re.findall(r"eval time:.*?\(([\d.]+) tokens per second", txt)
    if not hits:  # llama.cpp print_timing (0.2.38, live on the 4 GB card): "eval time = 291.32 ms / 30 tokens ( 10.05 ms per token, 99.55 tokens per second)"
        hits = re.findall(r"eval time\s*=.*?,\s*([\d.]+)\s+tokens per second", txt)
    if not hits:  # strata serve's own line (0.2.38, live on the 4 GB card): "4 generated in 108 ms (37.2 tok/s)"
        hits = re.findall(r"generated in \d+ ms \(([\d.]+) tok/s\)", txt)
    if hits:
        tps = float(hits[-1])
if tps is None and rt is not None:  # engine writes no timing line (inkling, 0.2.38 on the 4 GB card): the response carries its own timings
    tps = (r.get("timings") or {}).get("predicted_per_second")
floor = th.get("min_decode_tps")
if tps is not None:
    print(f"decode_tps={tps}")
    if floor and tps < floor:
        fails.append(f"decode {tps} t/s under the floor {floor} t/s")
elif floor:
    fails.append("no decode number in the engine log")

verdict = "PASS" if not fails else "FAIL"
receipt = {"family": fam, "verdict": verdict, "health_s": health_s,
           "reasoning_tokens": rt, "decode_tps": tps, "fails": fails}
json.dump(receipt, open(f"{logd}/zyk-receipt-{fam}.json", "w"), indent=1)
print(f"== VERDIKT {fam}: {verdict}" + ("" if not fails else " — " + "; ".join(fails)))
sys.exit(0 if verdict == "PASS" else 4)
PY

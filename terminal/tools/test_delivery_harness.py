"""The delivery harness is checked on CPU: syntax, coverage, sane floors, and the orphan rule.

delivery_cycle.sh runs on the small card (only ever on an explicit order — the supreme GPU rule),
but everything about it that can break silently is pinned here: it parses, every delivery family has
a threshold entry, every entry is a registered --family token, floors are positive, and the script
never kills processes it did not start (the small-card orphan lesson of 13.12.2026)."""
from __future__ import annotations

import json
import subprocess
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import setup as mini_setup  # noqa: E402

SCRIPT = HERE / "delivery_cycle.sh"
THRESH = HERE / "delivery_thresholds.json"

# the eight families the 0.2.37 hard gate walked on the 4 GB card
DELIVERY_FAMILIES = ["bienenelfe", "minicpm5", "nanbeige", "qwen36", "qwen4-35b-a3b",
                     "inkling-2-mini", "cascade3", "northmini"]


class DeliveryHarness(unittest.TestCase):
    def test_the_script_parses(self):
        r = subprocess.run(["bash", "-n", str(SCRIPT)], capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)

    def test_every_delivery_family_has_a_threshold(self):
        th = json.loads(THRESH.read_text(encoding="utf-8"))
        for fam in DELIVERY_FAMILIES:
            self.assertIn(fam, th, f"{fam} has no delivery floor")
            entry = th[fam]
            self.assertGreater(entry["min_decode_tps"], 0)
            self.assertGreater(entry["health_budget_s"], 0)
            self.assertGreaterEqual(entry["min_reasoning_tokens"], 1)
            self.assertIn("measured_0237", entry, "a floor without its measurement note is a guess")

    def test_threshold_names_are_registered_family_tokens(self):
        th = json.loads(THRESH.read_text(encoding="utf-8"))
        registered = set()
        for table in ("FAMILIES", "OWN_PATH_FAMILIES", "HY4_FAMILIES", "INKLING_FAMILIES",
                      "LING32_FAMILIES", "MINICPM5_FAMILIES", "NANBEIGE_FAMILIES",
                      "BIENENELFE_FAMILIES", "CASCADE3_FAMILIES", "NORTHMINI_FAMILIES",
                      "QWEN4_FAMILIES"):
            registered |= set(getattr(mini_setup, table))
        for fam in th:
            if fam.startswith("_"):
                continue
            self.assertIn(fam, registered, f"{fam} is not a --family token setup knows")

    def test_the_golden_recipes_are_a_subset_of_the_thresholds(self):
        th = json.loads(THRESH.read_text(encoding="utf-8"))
        goldens = {p.stem for p in (HERE.parent / "recipes").glob("*.json")}
        self.assertTrue(goldens, "no golden recipes found")
        self.assertTrue(goldens <= set(th), f"goldens without a threshold: {goldens - set(th)}")

    def test_the_script_never_kills_what_it_did_not_start(self):
        src = SCRIPT.read_text(encoding="utf-8")
        self.assertNotIn("pkill", src, "pkill would kill engines this run did not start (orphan rule)")
        self.assertIn("ORPHAN GATE", src)

    def test_decode_patterns_read_every_engine_log_format(self):
        # 0.2.38, live on the 4 GB card: the harness read no decode number although the log had one —
        # llama.cpp print_timing spells "eval time = ... ( 10.05 ms per token, 99.55 tokens per second)".
        # The patterns live inside the script's verdict heredoc; pull them out and run them on fixtures.
        import re
        src = SCRIPT.read_text(encoding="utf-8")
        pats = re.findall(r're\.findall\(r"([^"]+)"', src)
        self.assertGreaterEqual(len(pats), 3, "the decode parser lost a format")
        self.assertIn("predicted_per_second", src,
                      "the response-timings fallback (inkling writes no timing line) is gone")
        fixtures = {
            "strata": "decode eval time: 291.32 ms (99.55 tokens per second)",
            "llama_plain": "eval time: 291.32 ms (99.55 tokens per second)",
            "llama_print_timing": ("0.08.553.090 I slot print_timing: id  0 | task 10 |"
                                   "        eval time =     291.32 ms /    30 tokens"
                                   " (   10.05 ms per token,    99.55 tokens per second)"),
            "serve_own_line": ("strata serve: prompt 53 tokens = 0 reused + 53 read in 557 ms"
                               " (95.2 tok/s), 81 generated in 813 ms (99.55 tok/s),"
                               " drafts accepted 47 of 109, 1 checkpoints"),
        }
        for name, line in fixtures.items():
            got = None
            for p in pats:
                hits = re.findall(p, line)
                if hits:
                    got = float(hits[-1])
                    break
            self.assertIsNotNone(got, f"no decode pattern reads the {name} line")
            self.assertAlmostEqual(got, 99.55, msg=name)


if __name__ == "__main__":
    unittest.main()

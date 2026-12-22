"""inkling-2-mini carries the thinking guard in its run config like every other family (2026-12-22).

The owner rule (contract mini_strata_aktualisierung.md, "Denk-Schutz ist Auslieferpflicht"): every
family's recipe sets reasoning effort to low AND caps the thinking tokens.  Inkling's dialect already
defaults to level low (serve/inkling_dialect.py DEFAULT_EFFORT), but nothing ever capped the LENGTH of
the chain: on a small card an uncapped chain floods the context, and a plain serve — what an external
user runs — has none of the per-request budget guard the LAN routers inject for our own machines.
serve reads both keys family-generically (#1641: the config's reasoning_effort is the level of requests
that name none; #123: its reasoning_budget_tokens the default thinking budget), so the installer only
has to write them.

    python -m unittest tools.test_setup_inkling_think_guard
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import setup  # noqa: E402,F401
from strata_control import inkling_family  # noqa: E402

#: the words serve/server_parts/http_api.py::clean_shared_defaults accepts for EVERY family
SERVE_LEVEL_WORDS = {"none", "low", "medium", "high"}


class ThinkGuardKeys(unittest.TestCase):
    def test_the_guard_is_low_and_capped(self):
        self.assertEqual(inkling_family.think_guard_keys(),
                         {"reasoning_effort": "low", "reasoning_budget_tokens": 1024})

    def test_the_cap_is_the_number_the_other_recipes_use(self):
        # nanbeige/bienenelfe/cascade3/q36/qwen4 all write 1024 on the small card
        self.assertEqual(inkling_family.THINK_BUDGET_TOKENS, 1024)

    def test_an_asked_level_wins_and_the_cap_stays(self):
        for asked, level in (("off", "none"), ("low", "low"), ("medium", "medium"),
                             ("high", "high"), ("xhigh", "high"), ("HIGH", "high")):
            keys = inkling_family.think_guard_keys(asked)
            self.assertEqual(keys["reasoning_effort"], level, asked)
            self.assertEqual(keys["reasoning_budget_tokens"], 1024, asked)

    def test_unknown_or_missing_words_fall_back_to_the_guard(self):
        for asked in (None, "", "   ", "on", "whatever"):
            self.assertEqual(inkling_family.think_guard_keys(asked)["reasoning_effort"], "low", repr(asked))

    def test_every_level_it_can_write_passes_serves_generic_check(self):
        written = {inkling_family.think_guard_keys(w)["reasoning_effort"]
                   for w in (None, "", "off", "low", "medium", "high", "xhigh", "nonsense")}
        self.assertTrue(written <= SERVE_LEVEL_WORDS, written)


class InstallerWiring(unittest.TestCase):
    def test_install_inkling2_writes_both_keys(self):
        src = (ROOT / "setup.py").read_text(encoding="utf-8")
        i = src.index("def install_inkling2(")
        body = src[i:src.index("\ndef ", i + 1)]
        self.assertIn("inkling_family.think_guard_keys", body)
        self.assertIn("cfg.update(guard)", body)


if __name__ == "__main__":
    unittest.main()

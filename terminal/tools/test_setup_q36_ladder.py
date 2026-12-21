"""The fork's q36 VRAM ladder must be IN the run config, not only in the README (21.12.2026).

The 4 GB card's live failure: UD-IQ2_XXS at --max-context 65536 beside the DFlash2 drafter leaves ~50 MiB free
after weights, context and sessions; place_experts needs 8 MiB plus the 96 MiB headroom and refuses
("not enough VRAM left for the hybrid experts' buffers and slots") - while the ladder that frees the
GEMM attention buffers (~390 MiB at 64K) was documented in README.md but never applied by setup.
setup.q36_small_card_env decides the config's "env" (serve passes it to the engine, server.py);
the wizard's small-card recommendation is 64K (owner 21.12.: below 64K makes no sense on this path).

    python -m unittest tools.test_setup_q36_ladder
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import setup  # noqa: E402


class Q36SmallCardEnv(unittest.TestCase):
    def test_small_card_32k_gets_the_first_stage(self):
        self.assertEqual(setup.q36_small_card_env("UD-IQ2_XXS", 4.0, 32768),
                         {"STRATA_Q36_LOW_VRAM": "1"})

    def test_small_card_64k_gets_the_big_stage_too(self):
        self.assertEqual(setup.q36_small_card_env("UD-IQ2_XXS", 4.0, 65536),
                         {"STRATA_Q36_LOW_VRAM": "1", "STRATA_Q36_SPLIT_PREFILL_ATT": "1"})

    def test_big_card_gets_nothing(self):
        # the ladder is the small card's fit answer; a 16 GB card keeps the full GEMM attention buffers
        self.assertEqual(setup.q36_small_card_env("UD-IQ2_XXS", 16.0, 65536), {})
        self.assertEqual(setup.q36_small_card_env("UD-IQ2_XXS", 6.5, 65536),
                         {"STRATA_Q36_LOW_VRAM": "1", "STRATA_Q36_SPLIT_PREFILL_ATT": "1"})   # the band edge is <= 6.5, as the recipe's
        self.assertEqual(setup.q36_small_card_env("UD-IQ2_XXS", 6.6, 65536), {})

    def test_other_sizes_get_nothing(self):
        # the ladder is the q36 engine path's; the K-quant sizes of the same family start without it on 4 GB? no -
        # they are not the fork's 2-bit build and their own-path fit already caps the context; keep the ladder to UD-IQ2_XXS
        self.assertEqual(setup.q36_small_card_env("UD-Q4_K_XL", 4.0, 65536), {})
        self.assertEqual(setup.q36_small_card_env(None, 4.0, 65536), {})

    def test_unknown_card_gets_nothing(self):
        self.assertEqual(setup.q36_small_card_env("UD-IQ2_XXS", 0.0, 65536), {})


class WizardRecommendation(unittest.TestCase):
    def test_small_card_recommends_64k(self):
        # the wizard's rec_ctx line: small_q36 (UD-IQ2_XXS, vram <= 6.5) recommends 64K, not 32K
        src = (ROOT / "setup.py").read_text(encoding="utf-8")
        self.assertIn('rec_ctx = 65536 if small_q36 and 65536 in own_path_contexts(fam)', src)

    def test_the_env_reaches_the_config(self):
        src = (ROOT / "setup.py").read_text(encoding="utf-8")
        self.assertIn('cfg["env"] = q36_env', src)
        self.assertIn('q36_env = q36_small_card_env(model, vram_gb, ctx)', src)

    def test_small_card_config_carries_the_thinking_guard(self):
        # the nanbeige/cascade3 installers write it since weeks - the q36 wizard must not be the one family left without it
        src = (ROOT / "setup.py").read_text(encoding="utf-8")
        self.assertIn('cfg["reasoning_effort"] = "low"', src)
        self.assertIn('cfg["reasoning_budget_tokens"] = 1024', src)


if __name__ == "__main__":
    unittest.main()

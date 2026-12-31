"""fork (0.2.29+): the setup's DFlash2 question for the Qwen4 GGUF builds — the MiniCPM5 DSpark pattern, and the standard here.

Measured on an RTX A2000 Laptop 4 GB (09.12.): ~59 t/s with DFlash2 vs ~54.6 t/s without (same VRAM recipe), 53-73 % of the drafts accepted.  The drafter and its head eat
about 1.2 GiB, so the Qwen4-MINI row pins its own df2_recipe: K/V q4_0, resident KV window 4096, prefill 128 (the plain row: int8, 16384, 512).  Loop and DFlash2 do not run
together: the drafter is the default and takes the Loop out (an explicit --loop on keeps the Loop and drops the drafter instead).

    python -m pytest tests/terminal/test_qwen4_mini_drafter.py
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path
from unittest import mock

TERMINAL = Path(__file__).resolve().parents[2]
if str(TERMINAL) not in sys.path:
    sys.path.insert(0, str(TERMINAL))

import setup  # noqa: E402
from strata_control import qwen4_family as F  # noqa: E402


class NS:
    def __init__(self, **kw):
        self.__dict__.update({"drafter": None, "yes": True, "loop": None, "kv": None})
        self.__dict__.update(kw)


class DrafterChoice(unittest.TestCase):
    def test_the_yes_run_gets_the_drafter(self):
        with mock.patch.object(F, "dflash2_ready", return_value=True):
            self.assertEqual(setup.qwen4_drafter_choice(NS(), F.MINI_BUILD, "cuda"), "dflash2")

    def test_other_drafter_words_keep_the_plain_start(self):
        with mock.patch.object(F, "dflash2_ready", return_value=True):
            self.assertEqual(setup.qwen4_drafter_choice(NS(drafter="off"), F.MINI_BUILD, "cuda"), "off")
            self.assertEqual(setup.qwen4_drafter_choice(NS(drafter="mtp"), F.MINI_BUILD, "cuda"), "off")
            self.assertEqual(setup.qwen4_drafter_choice(NS(drafter="dflash2"), F.MINI_BUILD, "cuda"), "dflash2")

    def test_not_offered_off_CUDA_and_where_the_engine_lacks_it(self):
        self.assertEqual(setup.qwen4_drafter_choice(NS(drafter="dflash2"), F.MINI_BUILD, "hip"), "off")
        self.assertEqual(setup.qwen4_drafter_choice(NS(drafter="dflash2"), "UD-Q4_K_XL", "metal"), "off")
        with mock.patch.object(F, "dflash2_ready", return_value=False):
            self.assertEqual(setup.qwen4_drafter_choice(NS(), F.MINI_BUILD, "cuda"), "off")

    def test_the_person_is_asked_and_dflash2_is_the_default(self):
        with mock.patch.object(F, "dflash2_ready", return_value=True), \
             mock.patch.object(setup, "ask", return_value="off") as q, mock.patch.object(setup, "say"):
            self.assertEqual(setup.qwen4_drafter_choice(NS(yes=False), F.MINI_BUILD, "cuda"), "off")
        prompt, choices, default = q.call_args[0][0], q.call_args[0][1], q.call_args[0][2]
        self.assertIn("DFlash2 drafter", prompt)
        self.assertEqual(choices, ["dflash2", "off"])
        self.assertEqual(default, "dflash2")


class Recipe(unittest.TestCase):
    def test_the_mini_row_pins_its_measured_df2_recipe(self):
        rec = F.df2_recipe(F.MINI_BUILD)
        self.assertEqual(rec.get("kv"), "q4_0")
        self.assertEqual(rec.get("kv_resident"), 4096)
        self.assertIn("--prefill", rec.get("run_args", []))
        self.assertEqual(rec["run_args"][rec["run_args"].index("--prefill") + 1], "128")
        # 31.12. (v0.2.47.1): the cache/reserve pair after the dense arena — 900 slots beside a 120 MiB reserve
        # (the arena returned the ~394 MiB of per-allocation granules the 493 single allocations burned; see df2_recipe)
        self.assertEqual(rec["run_args"][rec["run_args"].index("--expert-cache") + 1], "900")
        self.assertEqual(rec["run_args"][rec["run_args"].index("--vram-reserve-mib") + 1], "120")

    def test_gguf_engine_args_follow_the_df2_flag(self):
        plain = F.gguf_engine_args("/m/trunk.gguf", "/m/ple.gguf", ctx=65536, kv="int8", build=F.MINI_BUILD)
        df2 = F.gguf_engine_args("/m/trunk.gguf", "/m/ple.gguf", ctx=65536, kv="q4_0", build=F.MINI_BUILD, df2=True)
        self.assertEqual(plain[plain.index("--prefill") + 1], "512")
        self.assertEqual(df2[df2.index("--prefill") + 1], "128")
        self.assertEqual(plain[plain.index("--kv-resident") + 1], "16384")
        self.assertEqual(df2[df2.index("--kv-resident") + 1], "4096")
        self.assertEqual(df2[df2.index("--kv") + 1], "q4_0")

    def test_a_row_without_a_recipe_is_untouched(self):
        self.assertEqual(F.df2_recipe("UD-Q4_K_XL"), {})
        a = F.gguf_engine_args("/m/trunk.gguf", "/m/ple.gguf", ctx=131072, kv="int8", build="UD-Q4_K_XL")
        b = F.gguf_engine_args("/m/trunk.gguf", "/m/ple.gguf", ctx=131072, kv="int8", build="UD-Q4_K_XL", df2=True)
        self.assertEqual(a, b)


class WizardWiring(unittest.TestCase):
    """Source-level: the question runs in install_qwen4, the pack fetch and the drafting key in install_qwen4_gguf."""

    def setUp(self):
        self.text = (TERMINAL / "setup.py").read_text(encoding="utf-8")

    def test_install_qwen4_asks_and_settles_the_loop_conflict(self):
        body = self.text[self.text.index("def install_qwen4("):self.text.index("def mac_qwen4_setup(")]
        self.assertIn("qwen4_drafter_choice(a, model, backend)", body)
        self.assertIn("Loop and DFlash2 do not run together", body)
        self.assertIn("loop_on = False", body)
        self.assertIn("drafter=drafter", body)

    def test_install_qwen4_gguf_fetches_the_pack_and_writes_the_key(self):
        body = self.text[self.text.index("def install_qwen4_gguf("):self.text.index("def install_qwen4(")]
        self.assertIn("drafting_fetch.ensure_for(data, model_name=qwen4_family.model_key(model), backend=backend)", body)
        self.assertIn('"drafting": "dflash2" if df2_pack is not None else "off"', body)
        self.assertIn("df2=df2_pack is not None", body)


if __name__ == "__main__":
    unittest.main()

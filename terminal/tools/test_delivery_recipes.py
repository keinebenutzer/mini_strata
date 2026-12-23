"""Golden delivery recipes: the exact start-args each llama-lane family writes on the 4 GB reference card.

Why this exists: two deliveries lost hours because a merge or a wrapper silently changed what the engine
actually receives (a chimera helper, wrapper defaults overriding measured flags). These goldens pin the
measured recipes; changing one is allowed only with a measurement in the commit message (delivery contract).
The test is CPU-only: it calls the pure recipe functions, it never starts an engine."""
from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import setup as mini_setup  # noqa: E402

RECIPES = HERE.parent / "recipes"

# family -> (golden file, recipe function on setup)
TABLE = {
    "bienenelfe": ("bienenelfe.json", "bienenelfe_recipe_args"),
    "cascade3": ("cascade3.json", "cascade3_recipe_args"),
    "northmini": ("northmini.json", "northmini_recipe_args"),
    "nanbeige": ("nanbeige.json", "nanbeige_recipe_args"),
    "minicpm5": ("minicpm5.json", "minicpm5_llama_recipe_args"),
}


class DeliveryRecipes(unittest.TestCase):
    def _check(self, family: str) -> None:
        name, fn_name = TABLE[family]
        golden = json.loads((RECIPES / name).read_text(encoding="utf-8"))
        call = dict(golden["call"])
        gguf = call.pop("gguf")
        args = getattr(mini_setup, fn_name)(gguf, **call)
        self.assertEqual(args, golden["args"], f"{family}: start-args drifted from the golden recipe")
        # config/engine parity: the engine flag and the serve budget must be the same number.
        # fork: nanbeige and minicpm5-native carry the budget serve-side only (their installers write the
        # reasoning keys into the config; the llama wrapper gets no --reasoning-budget there — the installer
        # comment at the cfg write says: "serve reads them outside args"). The engine flag is required
        # only for families whose recipe names one (bienenelfe, cascade3, northmini).
        budget = golden["cfg"].get("reasoning_budget_tokens")
        if budget is not None and "--reasoning-budget" in args:
            self.assertEqual(args[args.index("--reasoning-budget") + 1], str(budget),
                             f"{family}: --reasoning-budget and reasoning_budget_tokens disagree")

    def test_bienenelfe(self):
        self._check("bienenelfe")

    def test_cascade3(self):
        self._check("cascade3")

    def test_northmini(self):
        self._check("northmini")

    def test_nanbeige(self):
        self._check("nanbeige")

    def test_minicpm5(self):
        self._check("minicpm5")

    def test_goldens_cover_the_llama_lane(self):
        # every family whose installer builds args inline must have a golden; new families land here too
        self.assertEqual(sorted(TABLE), ["bienenelfe", "cascade3", "minicpm5", "nanbeige", "northmini"])


if __name__ == "__main__":
    unittest.main()

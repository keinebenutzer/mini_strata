"""Nanbeige setup contract: family table, pinned files, folder helpers, drafter wiring, context calibration."""
from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import setup


class NanbeigeSetup(unittest.TestCase):
    def test_family_table(self):
        fam = setup.NANBEIGE_FAMILIES["nanbeige"]
        self.assertEqual(fam["arch"], "nanbeige")
        self.assertEqual(fam["file"], "Nanbeige4.3-3B-{q}.gguf")
        for q in ("Q4_K_M", "IQ3_XXS", "Q3_K_M", "IQ3_S"):
            self.assertIn(q, fam["models"])
        self.assertEqual(set(fam["sha256"]), {
            "Nanbeige4.3-3B-Q4_K_M.gguf", "Nanbeige4.3-3B-IQ3_XXS.gguf",
            "Nanbeige4.3-3B-Q3_K_M.gguf", "Nanbeige4.3-3B-IQ3_S.gguf"})
        df2 = fam["df2"]
        self.assertEqual(df2["file"], "Nanbeige4.3-3B-Dflash2-Q4_K_M.gguf")
        self.assertIn("Nanbeige4.3-3B-Dflash2-Q4_K_M.gguf", df2["sha256"])
        # the size/sha pins must agree between the family table and the module-level dicts
        for name, (size, sha) in fam["sha256"].items():
            pin = setup.NANBEIGE_FILES[name]
            self.assertEqual(pin, (size, sha), name)
        for name, (size, sha) in df2["sha256"].items():
            pin = setup.DF_NANBEIGE_FILES[name]
            self.assertEqual(pin, (size, sha), name)
        # Q3 quants come from the community repo, Q4_K_M from the official one
        for q in ("IQ3_XXS", "Q3_K_M", "IQ3_S"):
            self.assertIn("ngquocvinh", fam["models"][q]["hf"])
        self.assertNotIn("ngquocvinh", fam["models"]["Q4_K_M"].get("hf", ""))
        # 22 layers x 8 KV heads x 128 dims x 2 (K+V) x 2 bytes x 2 loops = 176 KiB f16
        self.assertEqual(fam["kv_bytes_per_token"], 180224)

    def test_revisions_pinned(self):
        self.assertIn("Nanbeige/Nanbeige4.3-3B-GGUF", setup.HF_REVISIONS)
        self.assertIn("aj9o9/Nanbeige4.3-3B-Dflash2-GGUF", setup.HF_REVISIONS)
        self.assertIn("ngquocvinh/Nanbeige4.3-3B-GGUF", setup.HF_REVISIONS)

    def test_default_context_is_64k(self):
        self.assertEqual(setup.NANBEIGE_DEFAULT_CONTEXT, 65536)
        # 64 KiB effective (calibrated 12.12.2026): the loop layers' KV rows count too - the raw
        # 44 KiB/token let the cap pick 11264, which loads but OOMs on the first generation.
        self.assertEqual(setup.NANBEIGE_KV_BYTES_PER_TOKEN_Q4_0, 64 * 1024)

    def test_ctx_cap(self):
        q4 = setup.NANBEIGE_FILES["Nanbeige4.3-3B-Q4_K_M.gguf"][0]
        iq3 = setup.NANBEIGE_FILES["Nanbeige4.3-3B-IQ3_XXS.gguf"][0]
        df = setup.DF_NANBEIGE_FILES["Nanbeige4.3-3B-Dflash2-Q4_K_M.gguf"][0]
        # a 16 GB card holds Q4_K_M + drafter at the full 64k
        cap16 = setup.nanbeige_ctx_cap(16.0, q4, df)
        self.assertIsNotNone(cap16)
        self.assertGreaterEqual(cap16, 65536)
        # a 4 GB card: Q4_K_M + drafter lands on the proven 8192 (12.12.2026: 11264 loads but the
        # first generation OOMs on the pp buffer; 8192 runs at 84-88 t/s with DFlash2 on)
        cap4 = setup.nanbeige_ctx_cap(4.0, q4, df)
        self.assertEqual(cap4, 8192)
        # IQ3_XXS + drafter on 4 GB: more room - 23552 at the calibrated 64 KiB/token (the old ~33k
        # figure rode on the optimistic 44 KiB; the number is unproven on hardware, the floor is not)
        cap_iq3 = setup.nanbeige_ctx_cap(4.0, iq3, df)
        self.assertIsNotNone(cap_iq3)
        self.assertGreaterEqual(cap_iq3, 16384)
        # IQ3_XXS without drafter on 4 GB: 30720 at the calibrated 64 KiB/token (the old ~44k rode
        # on the optimistic 44 KiB; unproven on hardware - the floor guards the order of magnitude)
        cap_nod = setup.nanbeige_ctx_cap(4.0, iq3, 0)
        self.assertIsNotNone(cap_nod)
        self.assertGreaterEqual(cap_nod, 24576)
        # unknown card -> no calibration
        self.assertIsNone(setup.nanbeige_ctx_cap(0.0, q4, df))
        # a card too small for even a minimal context -> 0
        self.assertEqual(setup.nanbeige_ctx_cap(1.0, q4, df), 0)

    def test_config_shape(self):
        # serve warns about --reasoning-effort inside args and strips --draft-model when drafting is "off" -
        # the 4 GB crash of 12.12.2026. The installer must write reasoning as config keys and drafting manual.
        import inspect
        src = inspect.getsource(setup.install_nanbeige) + inspect.getsource(setup.nanbeige_recipe_args)
        self.assertNotIn("--reasoning-effort", src)
        self.assertNotIn("--reasoning-budget", src)
        self.assertIn('"drafting": "manual"', src)
        self.assertIn('"reasoning_effort": "low"', src)
        self.assertIn('"reasoning_budget_tokens": 128', src)
        # 4GB cards get the wrapper override (the wrapper pins -fit off; last flag wins)
        self.assertIn('"-fit", "on"', src)

    def test_folder_and_have(self):
        a = argparse.Namespace(gguf_dir=None, models_dir="/tmp/nanbeige-test-models")
        self.assertEqual(setup.nanbeige_folder(a), Path("/tmp/nanbeige-test-models/nanbeige"))
        with tempfile.TemporaryDirectory() as tmp:
            dst = Path(tmp) / "Nanbeige4.3-3B-Q4_K_M.gguf"
            self.assertFalse(setup.nanbeige_have(a, dst))
            dst.write_bytes(b"x")
            # size differs from the pin -> not "have" (no .done mark, no --gguf-dir)
            self.assertFalse(setup.nanbeige_have(a, dst))
            # with --gguf-dir an existing file counts as have
            own = argparse.Namespace(gguf_dir=str(dst))
            self.assertTrue(setup.nanbeige_have(own, dst))

    def test_installer_wired(self):
        self.assertTrue(callable(setup.install_nanbeige))
        # the family is reachable through the menu list and the --family choices
        rest = [f for f in setup.OWN_PATH_FAMILIES if f == "qwen36"] + [*setup.MINICPM5_FAMILIES, *setup.NANBEIGE_FAMILIES, *setup.QWEN4_FAMILIES]
        self.assertIn("nanbeige", rest)

    def test_q3_class_warns_about_coding(self):
        # measured finding 10.12.2026: the Q3 class is fast but unfit for coding - the menu must say so
        models = setup.NANBEIGE_FAMILIES["nanbeige"]["models"]
        for q in ("IQ3_XXS", "Q3_K_M", "IQ3_S"):
            self.assertIn("not for coding", models[q]["about"], q)
        self.assertNotIn("not for coding", models["Q4_K_M"]["about"])


if __name__ == "__main__":
    unittest.main()

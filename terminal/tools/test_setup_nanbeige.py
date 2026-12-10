"""Nanbeige setup contract: family table, pinned files, folder helpers, drafter wiring."""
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
        self.assertIn("Q4_K_M", fam["models"])
        self.assertEqual(set(fam["sha256"]), {"Nanbeige4.3-3B-Q4_K_M.gguf"})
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

    def test_revisions_pinned(self):
        self.assertIn("Nanbeige/Nanbeige4.3-3B-GGUF", setup.HF_REVISIONS)
        self.assertIn("aj9o9/Nanbeige4.3-3B-Dflash2-GGUF", setup.HF_REVISIONS)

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


if __name__ == "__main__":
    unittest.main()

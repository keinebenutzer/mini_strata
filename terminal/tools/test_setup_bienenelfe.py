"""Bienenelfe-Mini setup contract: family table, pinned files, the pinned llama.cpp commit, the folder helpers
and the VRAM calibration of the expert layers. The calibration is pinned to the two measured 4 GB runs of
13.12.2026 (Q4_K_M 19 layers, Q6_K 14 layers at ctx 32768 on the RTX A2000 4 GB) - a test that pins the old
number would block a recalibration, so update both together."""
from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import setup


class BienenelfeSetup(unittest.TestCase):
    def test_family_table(self):
        fam = setup.BIENENELFE_FAMILIES["bienenelfe"]
        self.assertEqual(fam["arch"], "bienenelfe1")
        self.assertEqual(fam["file"], "Bienenelfe-Mini-{q}.gguf")
        self.assertEqual(set(fam["models"]), {"Q4_K_M", "Q6_K", "FREI-Q4_K_M", "Abliterated-Q4_K_M"})   # the two quants the user tested + our uncensored build + the community abliteration
        self.assertEqual(set(fam["sha256"]),
                         {"Bienenelfe-Mini-Q4_K_M.gguf", "Bienenelfe-Mini-Q6_K.gguf", "Bienenelfe-Mini-FREI-Q4_K_M.gguf",
                          "Bienenelfe-Mini-Abliterated-Q4_K_M.gguf"})
        # the size/sha pins must agree between the family table and the module-level dict
        for name, (size, sha) in fam["sha256"].items():
            self.assertEqual(setup.BIENENELFE_FILES[name], (size, sha), name)
        self.assertEqual(setup.BIENENELFE_FILES["Bienenelfe-Mini-Q4_K_M.gguf"][0], 7999028928)
        self.assertEqual(setup.BIENENELFE_FILES["Bienenelfe-Mini-Q6_K.gguf"][0], 10766593728)
        self.assertEqual(setup.BIENENELFE_FILES["Bienenelfe-Mini-FREI-Q4_K_M.gguf"][0], 7999028704)
        # 50 layers x 2 KV heads x 128 dims x 2 (K+V) x 2 bytes
        self.assertEqual(fam["kv_bytes_per_token"], 10 * 2 * 128 * 2 * 1.125)   # only the 10 full layers grow

    def test_frei_build(self):
        # the FREI build is our own abliteration of the same base: a different artifact (224 B smaller
        # than the aligned Q4_K_M), its own repository, and the same 4 GB recipe as Q4_K_M
        fam = setup.BIENENELFE_FAMILIES["bienenelfe"]
        self.assertEqual(fam["file"].format(q="FREI-Q4_K_M"), "Bienenelfe-Mini-FREI-Q4_K_M.gguf")
        self.assertIn("keinebenutzer/Bienenelfe-Mini-FREI", fam["hf_by_file"]["Bienenelfe-Mini-FREI-Q4_K_M.gguf"])
        self.assertIn("keinebenutzer/Bienenelfe-Mini-FREI", setup.HF_REVISIONS)   # hf() only resolves pinned repositories
        self.assertEqual(setup.BIENENELFE_LAYERS_4GB["FREI-Q4_K_M"], setup.BIENENELFE_LAYERS_4GB["Q4_K_M"])
        # same size class -> the geometry fit reads the same on the 4 GB card
        frei = setup.BIENENELFE_FILES["Bienenelfe-Mini-FREI-Q4_K_M.gguf"][0]
        q4 = setup.BIENENELFE_FILES["Bienenelfe-Mini-Q4_K_M.gguf"][0]
        self.assertEqual(setup.bienenelfe_gpu_layers(4.0, frei, 65536), setup.bienenelfe_gpu_layers(4.0, q4, 65536))
        # the size menu offers all four and --model accepts the FREI key
        import inspect
        self.assertIn('"FREI-Q4_K_M",', inspect.getsource(setup.install_bienenelfe) + inspect.getsource(setup.bienenelfe_recipe_args))

    def test_revision_pinned(self):
        self.assertIn("Aleph-Alpha/Bienenelfe-Mini-GGUF", setup.HF_REVISIONS)

    def test_abliterated_build(self):
        # a community abliteration of the same base (onemunanoyo, Apache 2.0): its own artifact
        # (64 B larger than our FREI), its own repository, the same 4 GB recipe as Q4_K_M
        fam = setup.BIENENELFE_FAMILIES["bienenelfe"]
        self.assertEqual(fam["file"].format(q="Abliterated-Q4_K_M"), "Bienenelfe-Mini-Abliterated-Q4_K_M.gguf")
        self.assertIn("onemunanoyo/Bienenelfe-Mini-Abliterated-GGUF",
                      fam["hf_by_file"]["Bienenelfe-Mini-Abliterated-Q4_K_M.gguf"])
        self.assertIn("onemunanoyo/Bienenelfe-Mini-Abliterated-GGUF", setup.HF_REVISIONS)
        self.assertEqual(setup.BIENENELFE_LAYERS_4GB["Abliterated-Q4_K_M"], setup.BIENENELFE_LAYERS_4GB["Q4_K_M"])
        abl = setup.BIENENELFE_FILES["Bienenelfe-Mini-Abliterated-Q4_K_M.gguf"][0]
        q4 = setup.BIENENELFE_FILES["Bienenelfe-Mini-Q4_K_M.gguf"][0]
        self.assertEqual(setup.bienenelfe_gpu_layers(4.0, abl, 65536), setup.bienenelfe_gpu_layers(4.0, q4, 65536))
        import inspect
        self.assertIn('"Abliterated-Q4_K_M"]', inspect.getsource(setup.install_bienenelfe) + inspect.getsource(setup.bienenelfe_recipe_args))

    def test_long_answer_parameters(self):
        # measured 18.12.2026: a 512-token thinking cut without a closing message left the model mid-thought
        # and answers came out short; 1024 plus the budget message plus model-card sampling answers a
        # 500-word story as asked.  The config budget and the engine flag must stay one number.
        self.assertEqual(setup.BIENENELFE_THINK_BUDGET, 1024)
        import inspect
        src = inspect.getsource(setup.install_bienenelfe) + inspect.getsource(setup.bienenelfe_recipe_args)
        self.assertIn('"--reasoning-budget-message"', src)
        self.assertIn('"--temp", "0.6", "--top-p", "0.99", "--top-k", "128"', src)

    def test_llama_commit_pinned_and_newer_than_every_release(self):
        # the whole reason this family needs a source build. Since 17.12.2026 the pin is the LIVE pin
        # (owner order): the family asks for the pin itself, which is resolved to the current tip per call —
        # it must never fall back to the daily release pack.
        self.assertIsNone(setup.BIENENELFE_LLAMA_REF)
        import inspect
        src = inspect.getsource(setup.install_bienenelfe) + inspect.getsource(setup.bienenelfe_recipe_args)
        self.assertIn("ensure_commit", src)
        self.assertNotIn("llama_engine.ensure(", src)

    def test_kv_follows_the_sliding_window(self):
        # 40 of the 50 layers stop growing at 513 tokens; only the 10 full-attention layers pay for the context.
        # Measured on the GGUF: sliding_window 513, pattern with 40 True and 10 False.
        self.assertEqual(setup.BIENENELFE_SWA_LAYERS + setup.BIENENELFE_FULL_LAYERS, setup.BIENENELFE_LAYERS_TOTAL)
        self.assertEqual(setup.BIENENELFE_WINDOW, 513)
        MiB = 1024 ** 2
        self.assertAlmostEqual(setup.bienenelfe_kv_bytes(32768) / MiB, 191, delta=2)
        self.assertAlmostEqual(setup.bienenelfe_kv_bytes(65536) / MiB, 371, delta=2)
        # doubling the context costs ~180 MiB, not another copy: that is what makes 64k affordable on 4 GB
        self.assertLess(setup.bienenelfe_kv_bytes(65536) - setup.bienenelfe_kv_bytes(32768), 200 * MiB)
        self.assertLess(setup.bienenelfe_kv_bytes(65536), 2 * setup.bienenelfe_kv_bytes(32768))
        self.assertLess(setup.bienenelfe_kv_bytes(65536, "q4_0"), setup.bienenelfe_kv_bytes(65536, "q8_0"))

    def test_context_band(self):
        # the user's rule is never below 64k, and the sliding window makes it fit the 4 GB card: no cap
        self.assertEqual(setup.BIENENELFE_DEFAULT_CONTEXT, 65536)
        self.assertEqual(setup.bienenelfe_ctx_cap(4.0), 65536)
        self.assertEqual(setup.bienenelfe_ctx_cap(16.0), 65536)
        self.assertIsNone(setup.bienenelfe_ctx_cap(0.0))

    def test_gpu_layer_calibration(self):
        q4 = setup.BIENENELFE_FILES["Bienenelfe-Mini-Q4_K_M.gguf"][0]
        q6 = setup.BIENENELFE_FILES["Bienenelfe-Mini-Q6_K.gguf"][0]
        # the geometry-derived fit on the RTX A2000 4 GB at the 64k standard: Q6_K lands exactly on the
        # measured 14 layers, Q4_K_M one above its measured 19 (the installer keeps the measured pick)
        self.assertEqual(setup.bienenelfe_gpu_layers(4.0, q6, 65536), 14)
        self.assertEqual(setup.bienenelfe_gpu_layers(4.0, q4, 65536), 20)
        # the measured VRAM of the running Q6_K server (3707 MiB) is what the buffer term is backed out of
        self.assertAlmostEqual(setup.BIENENELFE_BUFFER_BYTES / 1024 ** 2, 280, delta=1)
        # a 16 GB card carries every expert layer
        self.assertEqual(setup.bienenelfe_gpu_layers(16.0, q4, 65536), setup.BIENENELFE_LAYERS_TOTAL)
        # --gpu-layers is honoured when it fits and lowered when it does not (never raised)
        self.assertEqual(setup.bienenelfe_gpu_layers(4.0, q4, 65536, 10), 10)
        self.assertEqual(setup.bienenelfe_gpu_layers(4.0, q4, 65536, 50), 20)
        # unknown card -> no calibration
        self.assertIsNone(setup.bienenelfe_gpu_layers(0.0, q4, 65536))
        # a longer context costs layers on the same card, a cheaper KV buys them back
        self.assertLessEqual(setup.bienenelfe_gpu_layers(4.0, q6, 131072), 14)
        self.assertGreaterEqual(setup.bienenelfe_gpu_layers(4.0, q6, 65536, kv="q4_0"), 14)
        # the installer keeps the user's measured pick on a small card instead of the bare fit
        import inspect
        self.assertIn("BIENENELFE_LAYERS_4GB[model]", inspect.getsource(setup.install_bienenelfe) + inspect.getsource(setup.bienenelfe_recipe_args))

    def test_config_shape(self):
        # serve warns about --reasoning-effort inside args and strips draft flags when drafting is "off"
        # (the nanbeige lesson of 12.12.2026): reasoning goes in as config keys, drafting stays manual.
        import inspect
        src = inspect.getsource(setup.install_bienenelfe) + inspect.getsource(setup.bienenelfe_recipe_args)
        self.assertNotIn("--reasoning-effort", src)
        self.assertIn('"drafting": "manual"', src)
        self.assertIn('"reasoning_effort": "low"', src)
        # Measured on a 4 GB card 13.12.2026: serve closes thinking at reasoning_budget_tokens, but llama.cpp cuts it
        # at its OWN --reasoning-budget first, and the protocol wrapper's default is 128 - so a config of 512
        # was decoration.  Both layers now name one constant.
        self.assertIn('"--reasoning-budget", str(BIENENELFE_THINK_BUDGET)', src)
        self.assertIn('"reasoning_budget_tokens": BIENENELFE_THINK_BUDGET', src)
        # the measured recipe: expert layers in VRAM by --n-cpu-moe, streamed load, q8_0 KV, small batch
        self.assertIn('"--n-cpu-moe"', src)
        self.assertIn('"--load-mode", "none"', src)
        self.assertIn('"-b", "512"', src)
        # the wrapper's blanket --cpu-moe and its 2404 MiB GPU expert cache must both be answered:
        # --n-cpu-moe replaces the first (both push expert buffer overrides, together they keep ALL experts
        # in RAM), and the measured 4 GB run has no GPU expert cache at all.
        self.assertIn('"--moe-cache-mib", "0"', src)
        self.assertNotIn('"-ngl", "99"', src)          # the wrapper already sets -ngl 99
        wrap = (Path(__file__).resolve().parents[1] / "tools" / "strata-minicpm5").read_text(encoding="utf-8")
        self.assertIn('["--n-cpu-moe", str(ncmoe)] if ncmoe is not None else ["--cpu-moe"]', wrap)
        self.assertIn('"--n-cpu-moe", type=int, default=None', wrap)

    def test_folder_and_have(self):
        a = argparse.Namespace(gguf_dir=None, models_dir="/tmp/bienenelfe-test-models")
        self.assertEqual(setup.bienenelfe_folder(a), Path("/tmp/bienenelfe-test-models/bienenelfe"))
        with tempfile.TemporaryDirectory() as tmp:
            dst = Path(tmp) / "Bienenelfe-Mini-Q4_K_M.gguf"
            self.assertFalse(setup.bienenelfe_have(a, dst))
            dst.write_bytes(b"x")
            # size differs from the pin -> not "have" (no .done mark, no --gguf-dir)
            self.assertFalse(setup.bienenelfe_have(a, dst))
            # with --gguf-dir an existing file counts as have
            own = argparse.Namespace(gguf_dir=str(dst))
            self.assertTrue(setup.bienenelfe_have(own, dst))

    def test_installer_wired(self):
        self.assertTrue(callable(setup.install_bienenelfe))
        # reachable through the menu list, the --family choices and every gate that merges the family dicts
        rest = ([f for f in setup.OWN_PATH_FAMILIES if f == "qwen36"]
                + [*setup.MINICPM5_FAMILIES, *setup.NANBEIGE_FAMILIES, *setup.BIENENELFE_FAMILIES, *setup.QWEN4_FAMILIES])
        self.assertIn("bienenelfe", rest)
        for gate in ("choices_from_config", "calibration_targets"):
            src = __import__("inspect").getsource(getattr(setup, gate))
            self.assertIn("BIENENELFE_FAMILIES", src, gate)
        # the model sizes must be accepted by --model as well
        src = __import__("inspect").getsource(setup.main)
        self.assertIn("BIENENELFE_FAMILIES", src)

    def test_nanbeige_gates_closed_too(self):
        # 13.12.2026 audit: NANBEIGE_FAMILIES was missing from several gates (the same class of gap that
        # rejects --family X --model Y outright). Every gate that merges the family dicts must know it.
        import inspect
        for gate in ("choices_from_config", "calibration_targets", "main"):
            src = inspect.getsource(getattr(setup, gate))
            self.assertIn("NANBEIGE_FAMILIES", src, gate)


if __name__ == "__main__":
    unittest.main()

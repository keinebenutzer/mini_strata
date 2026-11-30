"""Gemma-4 26B-A4B as an installer family (setup.OWN_PATH_FAMILIES["gemma4"], the engine's own gemma4 program).

These tests pin the four pieces the installer needs and the figures behind them: the pinned file table (name pattern, bytes, SHA-256
from the pinned Hugging Face revision), the family entry (arch, tag, name, license, no picture reader, no draft head), the repository
pin, the custom-build family tables, and the KV figure with the context menu the gemma4 kernels cap.  Nothing here starts an engine,
opens a card or downloads anything.

    python -m unittest tests.terminal.test_gemma4_setup_family
"""

from __future__ import annotations

import inspect
import json
import tempfile
import types
import unittest
from pathlib import Path

import setup
from strata_control import own_path_fit

REPO = "bartowski/google_gemma-4-26B-A4B-it-GGUF"
FILE = "google_gemma-4-26B-A4B-it-Q2_K_L.gguf"
SIZE = 11130710144
SHA = "87f966c3f2e226017acc32b72f68111691e0bb9a2e8b64eaf6c30baadad94be8"
CAP = 4096
# measured with build-welle7b/gemma4_kv_layout_test on the fixed layer layout (20a41f842): the 25 sliding-window layers keep
# 8 KV heads of 256 over 1024 positions, the 5 full-attention layers 2 heads of 512, K and V fp32
MEASURED_KV = {1024: 461373440, 2048: 503316480, 4096: 587202560}


class FamilyEntry(unittest.TestCase):
    def fam(self):
        return setup.OWN_PATH_FAMILIES["gemma4"]

    def test_gemma4_is_an_own_path_family_and_is_therefore_offered(self):
        self.assertIn("gemma4", setup.OWN_PATH_FAMILIES)
        self.assertIs(setup.PREVIEW_FAMILIES, setup.OWN_PATH_FAMILIES)      # --family and --model read PREVIEW_FAMILIES
        self.assertIn("gemma4", setup.PREVIEW_FAMILIES)
        self.assertIn("Q2_K_L", setup.OWN_PATH_FAMILIES["gemma4"]["models"])

    def test_the_arch_is_the_name_strata_families_answers(self):
        # the engine check asks `strata --families`, which answers "qwen4exp qwen35moe gemma4"
        self.assertEqual(self.fam()["arch"], "gemma4")

    def test_the_names_and_the_license(self):
        f = self.fam()
        self.assertEqual(f["title"], "Gemma-4 26B-A4B")
        self.assertEqual(f["tag"], "gemma4-")
        self.assertEqual(f["name"], "gemma-4-26b-a4b")
        self.assertEqual(f["hf"], setup.hf(REPO))
        # the license of the model (the quant repository's page sits behind an agreement and answers 401)
        self.assertIn("Gemma Terms of Use", f["license"])
        self.assertIn("https://huggingface.co/google/gemma-4-26B-A4B-it", f["license"])

    def test_the_size_line_carries_the_pinned_bytes_and_a_ram_need(self):
        f = self.fam()
        d = f["models"]["Q2_K_L"]
        self.assertEqual(f["file"].format(q="Q2_K_L"), FILE)
        self.assertEqual(f["sha256"][FILE], (SIZE, SHA))
        self.assertIn("about", d)
        self.assertGreater(d["ram_gb"], SIZE / 1e9)                          # the file plus the cache has to fit too
        self.assertEqual(f["state_gb"], 0.0)                                 # the KV figure below already counts the whole cache

    def test_no_picture_reader_is_wired_in(self):
        f = self.fam()
        self.assertIs(f["vision"], False)
        self.assertNotIn("mmproj", f)
        self.assertNotIn("mmproj_hf", f)
        for name in setup.GEMMA4_FILES:                                      # the repository does ship mmproj files
            self.assertFalse(name.startswith("mmproj-"), name)

    def test_the_family_has_no_draft_head_to_be_given(self):
        # engine/src/gemma4/gemma4_main.cpp has no --mtp option: an unknown flag is only answered "ignoring ..."
        self.assertNotIn("mtp", self.fam())

    def test_the_repository_is_pinned_in_both_tables(self):
        self.assertIn(REPO, setup.HF_REVISIONS)
        self.assertEqual(len(setup.HF_REVISIONS[REPO]), 40)                  # a commit id, not a branch
        self.assertIs(setup.REPO_PINS[REPO], setup.GEMMA4_FILES)
        self.assertEqual(setup.file_pin(self.fam()["hf"] + FILE), (SIZE, SHA))
        self.assertEqual(len(SHA), 64)


class KvFigure(unittest.TestCase):
    def test_the_figure_is_the_measured_cache_at_the_window_cap(self):
        f = setup.OWN_PATH_FAMILIES["gemma4"]
        self.assertGreater(f["kv_bytes_per_token"], 0)
        self.assertEqual(f["kv_bytes_per_token"] * 1024, MEASURED_KV[1024])

    def test_the_linear_estimate_never_promise_less_than_the_measured_cache(self):
        # setup multiplies the figure by the context (own_path_parallel_slot_gb), while the engine's cache grows with 40,960 B per
        # position above the 1024 window: overestimating costs a shorter menu pick, underestimating promises room a card does not have
        f = setup.OWN_PATH_FAMILIES["gemma4"]
        for ctx, measured in MEASURED_KV.items():
            self.assertGreaterEqual(ctx * f["kv_bytes_per_token"], measured, ctx)

    def test_it_is_neither_the_qwen36_figure_nor_a_uniform_stride_over_all_layers(self):
        f = setup.OWN_PATH_FAMILIES["gemma4"]
        self.assertNotEqual(f["kv_bytes_per_token"], setup.OWN_PATH_FAMILIES["qwen36"]["kv_bytes_per_token"])
        self.assertNotEqual(f["kv_bytes_per_token"], 30 * 2 * 8 * 512 * 4)   # 983040: 30 layers as if all of them were full attention
        self.assertNotEqual(f["kv_bytes_per_token"], 45056)                   # 1024 positions of one sliding window alone


class ContextMenu(unittest.TestCase):
    def fam(self):
        return setup.OWN_PATH_FAMILIES["gemma4"]

    def test_the_menu_is_the_cap_the_gemma4_kernels_keep(self):
        # kernels/gemma4_gpu.cu CAPMAX and engine/src/gemma4/gemma4_main.cpp kGpuCapMax: 4096
        f = self.fam()
        self.assertEqual(f["max_context"], CAP)
        self.assertEqual(f["contexts"], [1024, 2048, CAP])
        self.assertEqual(setup.own_path_contexts(f), [1024, 2048, CAP])

    def test_the_other_own_path_families_keep_the_full_menu(self):
        self.assertEqual(setup.own_path_contexts(), own_path_fit.MENU)
        for name in ("qwen36",):                      # (mini_strata kennt kein Ornith: die Familie faellt hier weg)
            self.assertEqual(setup.own_path_contexts(setup.OWN_PATH_FAMILIES[name]), own_path_fit.MENU, name)

    def test_the_recommendation_never_leaves_the_menu(self):
        f = self.fam()
        for vram in (4.0, 8.0, 12.0, 24.0):
            self.assertIn(setup.own_path_context(f, vram, "Q2_K_L"), setup.own_path_contexts(f), vram)

    def test_the_cap_setup_warns_past_is_the_family_cap(self):
        # install_own_path: cap = fam.get("max_context") or 262144.  gemma4 names 4096, the other paths keep the trained 262,144
        cap = lambda f: int(f.get("max_context") or 262144)
        self.assertEqual(cap(self.fam()), CAP)
        self.assertEqual(cap(setup.OWN_PATH_FAMILIES["qwen36"]), 262144)

    def test_the_fit_sentence_stays_silent_until_gemma4_has_fit_figures(self):
        # own_path_fit has no figures for "gemma-4-26b-a4b" yet, so #5715's sentence is not said; the menu above is what keeps
        # the choice inside the engine's cap.  (When someone measures the card figures, this test is the one to change.)
        self.assertIsNone(own_path_fit.inputs(self.fam()["name"], "Q2_K_L"))
        self.assertIsNone(setup.own_path_context_warning(self.fam(), "Q2_K_L", 4.0, 8192))

    def test_the_size_recommendation_on_30_gb_of_ram_is_the_pinned_file(self):
        self.assertEqual(setup.own_path_size(self.fam(), 30.0), "Q2_K_L")


class NoPictureStep(unittest.TestCase):
    def fam(self):
        return setup.OWN_PATH_FAMILIES["gemma4"]

    def test_the_installer_leaves_images_off_without_asking(self):
        a = types.SimpleNamespace(vision=None, yes=True)
        self.assertEqual(setup.own_path_vision(a, self.fam(), {"vram_gb": 12.0}, False), "none")

    def test_a_vision_asked_for_is_answered_and_stays_none(self):
        import contextlib
        import io
        for asked in ("yes", "gpu", "cpu"):
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                self.assertEqual(setup.own_path_vision(types.SimpleNamespace(vision=asked, yes=True),
                                                       self.fam(), {"vram_gb": 32.0}, False), "none", asked)
            self.assertIn("no image encoder", out.getvalue(), asked)

    def test_qwen36_still_gets_its_picture_reader(self):
        a = types.SimpleNamespace(vision="no", yes=True)
        self.assertEqual(setup.own_path_vision(a, setup.OWN_PATH_FAMILIES["qwen36"], {"vram_gb": 12.0}, False), "none")
        self.assertIn("mmproj", setup.OWN_PATH_FAMILIES["qwen36"])

    def test_the_installer_never_reads_a_picture_entry_the_family_does_not_have(self):
        """Tripwire.  The mini delivery tree carried `mmproj = folder / fam["mmproj"]` outside the vision guard, and
        gemma4 has no picture entry: every gemma4 setup run died there with KeyError before the tokenizer, the config
        and the run scripts.  Every read of that key inside the installer must therefore name the guard in the same
        statement, so a merge cannot put the unguarded lookup back."""
        for line in inspect.getsource(setup.install_own_path).splitlines():
            if 'fam["mmproj"]' in line:
                self.assertIn('fam.get("mmproj")', line, line.strip())


class CustomBuindTrip(unittest.TestCase):
    """setup writes a run config with arch "gemma4" and reads its choices back out of it."""

    def test_a_gemma4_config_is_read_as_gemma4(self):
        # mini_strata hat keinen run_tag-Helfer (Custom-Build-Weg abgespeckt): ohne Custom ist der Tag <tag><size>
        f = setup.OWN_PATH_FAMILIES["gemma4"]
        self.assertEqual(f["tag"] + "Q2_K_L", "gemma4-Q2_K_L")
        with tempfile.TemporaryDirectory() as tmp:
            cfg = Path(tmp) / "strata-gemma4-q2_k_l.json"
            cfg.write_text(json.dumps({"exe": "/engine/strata", "arch": "gemma4",
                                       "model_name": f"{f['name']}-q2_k_l",
                                       "args": ["--native", "/models/gemma4/" + FILE, "--max-context", "4096",
                                                "--prefill", "auto"]}), encoding="utf-8")
            got = setup.choices_from_config(cfg)
            self.assertEqual((got["family"], got["model"], got["context"]), ("gemma4", "Q2_K_L", 4096))
            self.assertEqual(got["vision"], "none")
            self.assertIsNone(got["kv"])

    def test_the_start_script_of_the_family_gives_no_draft_head(self):
        # the args install_own_path builds: --mtp only for a family that names one
        f = setup.OWN_PATH_FAMILIES["gemma4"]
        args = ["--native", "x.gguf", "--max-context", "4096", "--prefill", "auto"]
        if f.get("mtp"):
            args += ["--mtp", str(f["mtp"])]
        self.assertNotIn("--mtp", args)
        self.assertIn("--mtp", ["--mtp", str(setup.OWN_PATH_FAMILIES["qwen36"]["mtp"])])


class CatalogSeesGemma4(unittest.TestCase):
    def test_gemma4_is_a_group_of_its_own_after_qwen36(self):
        from tests.terminal.launch_support import HW_12, Home, catalog
        with Home():
            cat = catalog(HW_12)
            table = cat.strata.model_table(cat.hardware())
        order = [f["family"] for f in table]
        self.assertIn("gemma4", order)
        self.assertLess(order.index("qwen36"), order.index("gemma4"))
        gemma = next(f for f in table if f["family"] == "gemma4")
        self.assertEqual(gemma["title"], "Gemma-4 26B-A4B")
        self.assertEqual([s["model"] for s in gemma["sizes"]], ["Q2_K_L"])
        size, _sha = setup.GEMMA4_FILES[FILE]
        self.assertAlmostEqual(gemma["sizes"][0]["download_gb"], size / 1e9, delta=0.1)


if __name__ == "__main__":
    unittest.main()

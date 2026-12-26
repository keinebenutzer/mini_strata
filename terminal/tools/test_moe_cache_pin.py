"""test_moe_cache_pin.py: the moe-cache plugin is vendored with a SHA pin (25.12.2026).

The llama-Lane's SSD expert cache is IbrahimSiddiqui007/moe-cache's out-of-tree ggml
backend (ACCEL device: hot MoE experts in RAM, the rest streamed O_DIRECT from disk).
We vendor ONLY the plugin under tools/moe_cache_plugin/ — no patch series, no launcher,
no planner. This gate pins the provenance so a later re-vendor cannot drift silently:
the tag's commit, the per-file hashes of the vendored source, and the BUILD_COMMIT the
plugin stamps into its own start-up line.

    python -m unittest tools.test_moe_cache_pin -v        (from terminal/)
"""
import hashlib
import re
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from strata_control import llama_engine


class TheSourceIsVendored(unittest.TestCase):
    def test_the_plugin_source_dir_carries_the_single_tu_and_license(self):
        src = llama_engine.MOE_CACHE_SRC_DIR
        self.assertTrue((src / "src" / "moe_cache_plugin.cpp").is_file(),
                        "the plugin's single translation unit must be vendored")
        self.assertTrue((src / "LICENSE").is_file(), "MIT license text must travel with it")

    def test_no_launcher_no_patch_series(self):
        src = llama_engine.MOE_CACHE_SRC_DIR
        for excluded in ("patches", "install.sh", "install.ps1", "ui", "bin"):
            self.assertFalse((src / excluded).exists(),
                             f"{excluded} is the author's kit machinery — not integrated")


class ThePinIsHonest(unittest.TestCase):
    def test_upstream_sha256_matches_every_vendored_source_file(self):
        src = llama_engine.MOE_CACHE_SRC_DIR
        pin_file = src / "UPSTREAM.sha256"
        self.assertTrue(pin_file.is_file())
        patched = set(re.findall(r"`(src/[^`]+)`", (src / "PATCHES.md").read_text())) if (src / "PATCHES.md").is_file() else set()
        checked = 0
        for line in pin_file.read_text().splitlines():
            if not line.strip() or line.startswith("#"):
                continue
            want, rel = line.split()
            if rel in patched:
                continue  # documented patch: the sha is checked against PATCHES.md, see the patched-file test
            got = hashlib.sha256((src / rel).read_bytes()).hexdigest()
            self.assertEqual(want, got, f"drift in vendored {rel}")
            checked += 1
        self.assertGreater(checked, 10, "the pin must cover the whole src/ tree")

    def test_build_commit_names_the_pinned_tag_commit(self):
        self.assertTrue(llama_engine.moe_cache_pin_ok(),
                        "BUILD_COMMIT must equal the first 9 hex chars of the tag commit "
                        "recorded in UPSTREAM.sha256's header (a documented patch suffix is allowed)")

    def test_split_sum_fix_is_vendored(self):
        # CUDA first-token divergence (known-issues): a split block summed on the CPU. Upstream fix
        # c012f1dd (split_tail_on_gpu) lives on NO release tag - we carry it as a documented patch.
        src = llama_engine.MOE_CACHE_SRC_DIR
        self.assertIn("split_tail_on_gpu", (src / "src" / "mc_backend.inl").read_text(),
                      "the SPLIT-SUM fix must be in the vendored source")
        self.assertEqual((src / "BUILD_COMMIT").read_text().strip(), "639b03b7d+ss1",
                         "a patched vendor must say so in its identity")

    def test_patched_files_are_recorded_not_blindly_hashed(self):
        # UPSTREAM.sha256 records the pristine tag; a patched file must match the sha recorded in
        # PATCHES.md instead - drift is still caught, the patch is still visible
        src = llama_engine.MOE_CACHE_SRC_DIR
        patches_md = (src / "PATCHES.md").read_text()
        patched = re.findall(r"`(src/[^`]+)`", patches_md)
        self.assertIn("src/mc_backend.inl", patched)
        for rel in patched:
            want = re.search(rf"`{re.escape(rel)}`[^0-9a-f]*([0-9a-f]{{64}})", patches_md)
            self.assertTrue(want, f"PATCHES.md must record the post-patch sha256 of {rel}")
            got = hashlib.sha256((src / rel).read_bytes()).hexdigest()
            self.assertEqual(want.group(1), got, f"drift in patched {rel}")
        self.assertIn("c012f1dd", patches_md)


if __name__ == "__main__":
    unittest.main()

"""test_llama_moe_cache_build.py: the vendored moe-cache plugin builds against OUR pinned headers.

The plugin is one pure-C++ translation unit. It must compile against the ggml headers of
LLAMA_PIN's checkout — never against the author's vendored third_party headers: op numbers
moved at ggml 1.0 and his API4 headers sit on b12969, while our pin is hundreds of commits
newer (delivery contract llama_moe_cache_integration, review focus 1). The build is portable:
no link to libggml-base, the symbols resolve against the llama-server that loads the .so.

    python -m unittest tools.test_llama_moe_cache_build -v        (from terminal/)
"""
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from strata_control import llama_engine

#: the pinned llama.cpp checkout the engine builder keeps on disk (created by llama_commit_build)
PIN_SRC = Path(os.path.expanduser("~/.cache/strata/llama_commit_build/src"))


def pin_source_ready() -> bool:
    ref, _ = llama_engine.effective_pin()
    if not (PIN_SRC / ".git").is_dir():
        return False
    head = subprocess.run(["git", "-C", str(PIN_SRC), "rev-parse", "HEAD"],
                          capture_output=True, text=True).stdout.strip()
    return head == ref


@unittest.skipUnless(pin_source_ready(),
                     f"no llama.cpp checkout of pin {llama_engine.effective_pin()[0][:9]} at {PIN_SRC} "
                     "(run tools/llama_commit_build.py once; CPU-only)")
class ThePluginBuildsAgainstThePin(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.work = Path(tempfile.mkdtemp(prefix="mcc-build-"))
        cls.so = llama_engine.ensure_moe_cache_plugin(PIN_SRC, work=cls.work)

    def test_the_so_exists_and_carries_the_identity_strings(self):
        self.assertTrue(self.so.is_file(), "portable .so must exist")
        blob = self.so.read_bytes()
        self.assertIn(b"moe-cache-api=4", blob, "must be tagged as the ggml 1.x op-number build")
        commit = (llama_engine.MOE_CACHE_SRC_DIR / "BUILD_COMMIT").read_text().strip()
        self.assertIn(commit.encode(), blob, "BUILD_COMMIT must be stamped into the .so")

    def test_symbols_come_from_the_loading_server(self):
        nm = subprocess.run(["nm", "-D", str(self.so)], capture_output=True, text=True).stdout
        self.assertIn("U ggml_backend_register", nm,
                      "portable build: ggml symbols stay undefined for the server to resolve")
        dyn = subprocess.run(["readelf", "-d", str(self.so)], capture_output=True, text=True).stdout
        self.assertNotIn("libggml-base", dyn, "must NOT link libggml-base (the server's own copy rules)")

    def test_second_call_is_the_cached_file(self):
        again = llama_engine.ensure_moe_cache_plugin(PIN_SRC, work=self.work)
        self.assertEqual(again, self.so)
        self.assertEqual(again.stat().st_mtime_ns, self.so.stat().st_mtime_ns, "no silent rebuild")

    def test_missing_headers_fail_loudly(self):
        with tempfile.TemporaryDirectory() as empty:
            with self.assertRaises(OSError) as cm:
                llama_engine.ensure_moe_cache_plugin(Path(empty), work=self.work / "loud")
            self.assertIn("ggml", str(cm.exception).lower(), "the error must name the missing headers")


if __name__ == "__main__":
    unittest.main()

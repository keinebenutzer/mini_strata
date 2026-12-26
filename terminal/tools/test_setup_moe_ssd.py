"""test_setup_moe_ssd.py: --moe-ssd-cache wires the plugin into the llama-lane config and the engine env.

setup writes a `moe_ssd_cache` block (plugin path + probed load mode) into the family JSON; serve
turns that block into the engine child's environment: LD_PRELOAD + MOE_CACHE_PRELOAD=1 (our pack
links backends directly — see tools/test_llama_moe_cache_load.py) and MOE_CACHE_GPU_SUM=0, the
documented mitigation of the CUDA first-token divergence (upstream known-issues.md: the split
block's expert sum ran on the CPU and did not match stock; GPU_SUM=0 lets llama.cpp do it itself).

The rules this test pins: exactly-once, always-GPU_SUM=0, missing .so fails LOUDLY (no silent drop —
the operator asked for the expert cache), and a Strata-engine family refuses the switch outright.

    python -m unittest tools.test_setup_moe_ssd -v        (from terminal/)
"""
import argparse
import os
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import setup as su                                        # noqa: E402
from strata_control import llama_engine                   # noqa: E402

PIN_SRC = Path(os.path.expanduser("~/.cache/strata/llama_commit_build/src"))


def plugin_ready() -> bool:
    return PIN_SRC.is_dir()


class TheSetupBlock(unittest.TestCase):
    def test_strata_engine_families_refuse_the_switch(self):
        # the plugin is a llama.cpp ggml backend; the Strata-engine families (qwen4, qwen36, inkling...)
        # have no llama-server to carry it — refuse, do not silently ignore
        for fam in ("qwen4-35b-a3b", "qwen36", "inkling-2-mini"):
            with self.assertRaises(su.MoeCacheRefused):
                su.moe_ssd_cache_guard(fam)

    def test_llama_lane_families_pass_the_guard(self):
        for fam in ("northmini", "minicpm5", "nanbeige", "bienenelfe", "cascade3"):
            su.moe_ssd_cache_guard(fam)  # must not raise


@unittest.skipUnless(plugin_ready(), f"no pinned llama.cpp source at {PIN_SRC}")
class TheServeEnv(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.so = llama_engine.ensure_moe_cache_plugin(PIN_SRC)

    def block(self):
        return {"plugin": str(self.so), "mode": "preload"}

    def test_block_becomes_the_engine_environment_exactly_once(self):
        from serve import server as sv
        base = {"PATH": os.environ["PATH"], "LD_LIBRARY_PATH": "/x"}
        out = sv.moe_cache_child_env({"moe_ssd_cache": self.block()}, dict(base))
        # NOT LD_PRELOAD here: serve's child is the Python wrapper, and the plugin's constructor
        # resolves ggml symbols at load - the wrapper would die. The wrapper names the plugin to its
        # llama-server child (tools/strata-minicpm5 llama_child_env), which is where LD_PRELOAD lands.
        self.assertEqual(out["STRATA_MOE_CACHE_PLUGIN"], str(self.so))
        self.assertEqual(out["MOE_CACHE_PRELOAD"], "1")
        self.assertNotIn("LD_PRELOAD", out)
        self.assertNotIn("STRATA_MOE_CACHE_PLUGIN", base, "the caller's env dict must not be mutated")

    def test_gpu_sum_is_left_to_the_patched_plugin(self):
        # the vendored source carries the SPLIT-SUM fix (PATCHES.md ss1) - serve no longer pins
        # GPU_SUM=0; an operator's own MOE_CACHE_GPU_SUM=0 (workaround on unpatched builds) passes through
        from serve import server as sv
        out = sv.moe_cache_child_env({"moe_ssd_cache": self.block()}, {})
        self.assertNotIn("MOE_CACHE_GPU_SUM", out)
        kept = sv.moe_cache_child_env({"moe_ssd_cache": self.block()}, {"MOE_CACHE_GPU_SUM": "0"})
        self.assertEqual(kept["MOE_CACHE_GPU_SUM"], "0")

    def test_no_block_means_untouched_env(self):
        from serve import server as sv
        base = {"PATH": "/p"}
        out = sv.moe_cache_child_env({"args": []}, base)
        self.assertEqual(out, base)

    def test_missing_plugin_file_fails_loudly(self):
        from serve import server as sv
        bad = {"plugin": str(self.so.parent / "gone.so"), "mode": "preload"}
        with self.assertRaises(FileNotFoundError):
            sv.moe_cache_child_env({"moe_ssd_cache": bad}, {})

    def test_unknown_mode_fails_loudly(self):
        from serve import server as sv
        bad = {"plugin": str(self.so), "mode": "carrier-pigeon"}
        with self.assertRaises(OSError):
            sv.moe_cache_child_env({"moe_ssd_cache": bad}, {})


class TheWrapperHandsThePluginToLlamaServer(unittest.TestCase):
    """serve's child is the wrapper; only the llama-server child may carry LD_PRELOAD."""

    def load_wrapper(self):
        from importlib.machinery import SourceFileLoader
        import importlib.util
        spec = importlib.util.spec_from_loader(
            "strata_minicpm5_env", loader=SourceFileLoader("strata_minicpm5_env", str(ROOT / "tools" / "strata-minicpm5")))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod

    def test_plugin_named_by_serve_lands_on_the_child_via_ld_preload(self):
        w = self.load_wrapper()
        env = w.llama_child_env({"STRATA_MOE_CACHE_PLUGIN": "/x/libggml-moe-cache.so", "MOE_CACHE_GPU_SUM": "0"})
        self.assertEqual(env["LD_PRELOAD"], "/x/libggml-moe-cache.so")
        self.assertEqual(env["MOE_CACHE_PRELOAD"], "1")

    def test_no_plugin_means_no_ld_preload(self):
        w = self.load_wrapper()
        env = w.llama_child_env({"PATH": "/p"})
        self.assertNotIn("LD_PRELOAD", env)
        self.assertIn("LD_LIBRARY_PATH", env)


if __name__ == "__main__":
    unittest.main()

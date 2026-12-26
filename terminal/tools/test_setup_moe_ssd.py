"""test_setup_moe_ssd.py: --moe-ssd-cache wires the plugin into the llama-lane config and the engine env.

setup writes a `moe_ssd_cache` block (plugin path + probed load mode) into the family JSON; serve
turns that block into the engine child's environment: STRATA_MOE_CACHE_PLUGIN + MOE_CACHE_PRELOAD=1
(the wrapper puts LD_PRELOAD on its llama-server child only). The vendored plugin carries the
SPLIT-SUM fix (PATCHES.md ss1), so MOE_CACHE_GPU_SUM stays with the plugin default; =0 remains the
documented workaround for unpatched builds.

The rules this test pins: exactly-once, the probe receives the PACK DIR (not the exe reference),
missing .so fails LOUDLY (no silent drop — the operator asked for the expert cache), and a
Strata-engine family refuses the switch outright.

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
@unittest.skipUnless(plugin_ready(), f"no pinned llama.cpp source at {PIN_SRC}")
class ThePackDirectoryProbe(unittest.TestCase):
    """Regression 4 GB card 26.12.: setup passed the run config's `exe` — for the llama lane that is a
    component REFERENCE name ('strata-minicpm5'), and deriving a server path from it produced a bare
    'llama-server' that exists nowhere: setup died with FileNotFoundError in the start-script step.
    The helper must receive the PACK DIRECTORY (ensure_commit/ensure's return) and probe the
    wrapper's sibling inside it — exactly where tools/strata-minicpm5 finds its llama-server."""

    def test_helper_probes_the_packs_sibling_not_the_exe_reference(self):
        import tempfile
        import strata_control.llama_engine as le
        pack = Path(tempfile.mkdtemp()) / "13581-linux-x86_64-cuda12"
        pack.mkdir()
        (pack / "llama-server").write_text("#!/bin/sh\nexit 0\n")
        seen = []
        real = le.plugin_load_mode
        try:
            le.plugin_load_mode = lambda p: (seen.append(Path(p)), "preload")[1]
            block = su.moe_ssd_cache_cfg(argparse.Namespace(moe_ssd_cache=True, moe_ssd_cache_gib=None),
                                         pack, "northmini")
            sized = su.moe_ssd_cache_cfg(argparse.Namespace(moe_ssd_cache=True, moe_ssd_cache_gib=7),
                                         pack, "northmini")
        finally:
            le.plugin_load_mode = real
        self.assertEqual(block["mode"], "preload")
        self.assertEqual(seen[0], pack / "llama-server")
        # 4 GB card probe 26.12.: the plugin caches ONLY with a budget (MOE_CACHE_SIZE_GIB switches it on)
        self.assertIsInstance(block["size_gib"], int)
        self.assertGreaterEqual(block["size_gib"], 4)
        self.assertEqual(sized["size_gib"], 7)

    def test_the_installers_hand_the_pack_dir_not_the_exe_reference(self):
        # greppable pin: every call site passes `eng` (the pack dir from ensure/ensure_commit)
        src = (ROOT / "setup.py").read_text(encoding="utf-8")
        self.assertNotIn("moe_ssd_cache_cfg(a, exe,", src,
                         "call sites must pass eng (the pack dir), not the exe reference")
        self.assertEqual(src.count("moe_ssd_cache_cfg(a, eng, family)"), 5)


@unittest.skipUnless(plugin_ready(), f"no pinned llama.cpp source at {PIN_SRC}")
class TheServeEnv(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.so = llama_engine.ensure_moe_cache_plugin(PIN_SRC)

    def block(self):
        return {"plugin": str(self.so), "mode": "preload", "size_gib": 18}

    def test_block_without_size_gib_fails_loudly(self):
        # 4 GB card 26.12.: the plugin only caches when MOE_CACHE_SIZE_GIB + MOE_CACHE_GGUF are set;
        # without them it announces pass-through and does nothing. A config written before that
        # knowledge must NOT silently serve pass-through - it must demand a setup rerun.
        from serve import server as sv
        stale = {"plugin": str(self.so), "mode": "preload"}
        with self.assertRaises(OSError):
            sv.moe_cache_child_env({"moe_ssd_cache": stale}, {})

    def test_size_budget_hands_off_to_the_wrapper(self):
        from serve import server as sv
        out = sv.moe_cache_child_env({"moe_ssd_cache": self.block()}, {})
        self.assertEqual(out["STRATA_MOE_CACHE_SIZE_GIB"], "18")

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
        # 4 GB card 26.12. probe: the plugin caches ONLY with MOE_CACHE_SIZE_GIB + MOE_CACHE_GGUF set;
        # without them it announces pass-through and does nothing. The wrapper knows the model file
        # (its own --model), serve knows the budget (config block) - the wrapper joins them.
        w = self.load_wrapper()
        env = w.llama_child_env({"STRATA_MOE_CACHE_PLUGIN": "/x/libggml-moe-cache.so",
                                 "STRATA_MOE_CACHE_SIZE_GIB": "18", "MOE_CACHE_GPU_SUM": "0"},
                                model="/m/Qwen3-Next.gguf")
        self.assertEqual(env["LD_PRELOAD"], "/x/libggml-moe-cache.so")
        self.assertEqual(env["MOE_CACHE_PRELOAD"], "1")
        self.assertEqual(env["MOE_CACHE_SIZE_GIB"], "18")
        self.assertEqual(env["MOE_CACHE_GGUF"], "/m/Qwen3-Next.gguf")

    def test_plugin_without_budget_or_model_fails_loudly(self):
        # no silent pass-through: if serve asked for the expert cache, the child must actually run it
        w = self.load_wrapper()
        with self.assertRaises(RuntimeError):
            w.llama_child_env({"STRATA_MOE_CACHE_PLUGIN": "/x.so"}, model="/m/a.gguf")
        with self.assertRaises(RuntimeError):
            w.llama_child_env({"STRATA_MOE_CACHE_PLUGIN": "/x.so", "STRATA_MOE_CACHE_SIZE_GIB": "18"}, model=None)

    def test_no_plugin_means_no_ld_preload(self):
        w = self.load_wrapper()
        env = w.llama_child_env({"PATH": "/p"})
        self.assertNotIn("LD_PRELOAD", env)
        self.assertIn("LD_LIBRARY_PATH", env)


if __name__ == "__main__":
    unittest.main()

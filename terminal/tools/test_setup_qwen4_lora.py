"""qwen4 --lora contract (fork 26.12.): the family guard accepts qwen4-35b-a3b next to qwen36 and still
stops every other family loudly.  The argument contract is the qwen36 one (shared helper): exactly
["--lora", <absolute path>], nothing without the flag, a missing file or a non-.gguf name stops setup.
The engine side is not trusted blindly: generate.cpp aborts (exit 1) when the registered adapter folded
zero tensors, so a run config can never ride along silently unadapted - that guard is pinned here by
reading the engine source, the way the delivery pins read the wrapper."""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import setup

ENGINE_GENERATE = Path(__file__).resolve().parents[2] / "engine" / "src" / "program" / "generate.cpp"


class Qwen4LoraFamilyGuard(unittest.TestCase):
    def test_flag_with_qwen4_passes(self):
        setup.lora_family_guard("qwen4-35b-a3b", "adapter.gguf")

    def test_flag_with_qwen36_still_passes(self):
        setup.lora_family_guard("qwen36", "adapter.gguf")

    def test_flag_with_llama_lane_family_stops_loudly(self):
        for fam in ("minicpm5", "nanbeige", "bienenelfe", "northmini", "cascade3"):
            with self.subTest(fam=fam), self.assertRaises(SystemExit):
                setup.lora_family_guard(fam, "adapter.gguf")

    def test_flag_without_family_stops_loudly(self):
        with self.assertRaises(SystemExit):
            setup.lora_family_guard(None, "adapter.gguf")


class Qwen4LoraArgsContract(unittest.TestCase):
    """The qwen4 install paths call the shared helper - pin the contract once, under both names."""

    def test_no_flag_no_trace(self):
        self.assertEqual(setup.qwen36_lora_args(None), [])

    def test_flag_gives_lora_once_with_absolute_path(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "qwen4-adapter.gguf"
            p.write_bytes(b"GGUF")
            args = setup.qwen36_lora_args(str(p))
            self.assertEqual(args, ["--lora", str(p.resolve())])
            self.assertEqual(args.count("--lora"), 1)

    def test_missing_path_stops_loudly(self):
        with self.assertRaises(SystemExit):
            setup.qwen36_lora_args("/nonexistent/qwen4-adapter.gguf")


class SetupWritesTheProof(unittest.TestCase):
    """Both qwen4 install paths write the adapter into args AND the cfg['lora'] proof field - pinned on
    the source, the way the other setup-path pins work (a merge that drops the block fails here)."""

    def test_gguf_and_main_install_paths_carry_the_block(self):
        src = Path(setup.__file__).read_text(encoding="utf-8")
        for fn in ("def install_qwen4_gguf", "def install_qwen4_main"):
            start = src.index(fn)
            body = src[start:src.index("\ndef ", start + 1)]
            self.assertIn('cfg["lora"] = lora_args[1]', body, f"{fn}: proof field missing")
            self.assertIn('cfg["args"] += lora_args', body, f"{fn}: args wiring missing")
            # the installers clear SHAPE_ENGINE before their engine step; without this restore,
            # engine_exe names the feed component (no door) even though the local build succeeded
            self.assertIn('SHAPE_ENGINE["local_exe"] = meta["local_exe"]', body, f"{fn}: local_exe restore missing")

    def test_engine_refuses_a_zero_fold_loudly(self):
        # the run config's --lora is only honest if the engine aborts when nothing folded
        text = ENGINE_GENERATE.read_text(encoding="utf-8")
        self.assertIn("lora_fold_count() == 0", text)


if __name__ == "__main__":
    unittest.main()

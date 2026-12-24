"""qwen36 --lora contract (opt-in): the wizard writes exactly ["--lora", <absolute path>] into
the run config's args and mirrors the path into cfg["lora"] (the proof field).  Without the flag
neither trace appears.  A missing path, a non-.gguf path, or the flag with any family other than
qwen36 stops setup loudly — no silent fallback, no silent ignore."""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import setup


class Qwen36LoraArgs(unittest.TestCase):
    def test_no_flag_no_trace(self):
        self.assertEqual(setup.qwen36_lora_args(None), [])

    def test_flag_gives_lora_once_with_absolute_path(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "adapter.gguf"
            p.write_bytes(b"GGUF")
            args = setup.qwen36_lora_args(str(p))
            self.assertEqual(args, ["--lora", str(p.resolve())])
            self.assertEqual(args.count("--lora"), 1)

    def test_missing_path_stops_loudly(self):
        with self.assertRaises(SystemExit):
            setup.qwen36_lora_args("/nonexistent/adapter.gguf")

    def test_non_gguf_suffix_stops_loudly(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "adapter.bin"
            p.write_bytes(b"x")
            with self.assertRaises(SystemExit):
                setup.qwen36_lora_args(str(p))


class Qwen36LoraFamilyGuard(unittest.TestCase):
    def test_no_flag_any_family_passes(self):
        setup.lora_family_guard("minicpm5", None)
        setup.lora_family_guard(None, None)

    def test_flag_with_qwen36_passes(self):
        setup.lora_family_guard("qwen36", "adapter.gguf")

    def test_flag_with_other_family_stops_loudly(self):
        with self.assertRaises(SystemExit):
            setup.lora_family_guard("minicpm5", "adapter.gguf")

    def test_flag_without_family_stops_loudly(self):
        # the interactive menu could pick any family: --lora demands --family qwen36
        with self.assertRaises(SystemExit):
            setup.lora_family_guard(None, "adapter.gguf")


if __name__ == "__main__":
    unittest.main()

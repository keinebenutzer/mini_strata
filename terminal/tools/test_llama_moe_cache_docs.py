"""test_llama_moe_cache_docs.py: the moe-ssd-cache layer is documented where the family docs live.

Delivery contract (mini_strata_contracts/llama_moe_cache_integration.md, Task 5): README/MINI/LESEN
must carry one paragraph on what the layer is, the CUDA exception (MOE_CACHE_GPU_SUM=0 pinned) and
the regime hint (it pays off only when the model file is bigger than the machine's RAM). A feature
that only exists in code invites operators to discover it live.

    python -m unittest tools.test_llama_moe_cache_docs -v        (from terminal/)
"""
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


class TheDocsCarryTheLayer(unittest.TestCase):
    def test_every_top_doc_names_the_switch(self):
        for name in ("README.md", "MINI.md", "LESEN.md"):
            text = (ROOT / name).read_text(encoding="utf-8")
            self.assertIn("--moe-ssd-cache", text, f"{name} must name the switch")

    def test_the_cuda_exception_is_written_down(self):
        # at least one top doc must state the pinned GPU_SUM (operators debugging speed must find it)
        texts = [(ROOT / n).read_text(encoding="utf-8") for n in ("README.md", "MINI.md", "LESEN.md")]
        self.assertTrue(any("MOE_CACHE_GPU_SUM" in t for t in texts),
                        "the pinned CUDA mitigation must be in the docs")

    def test_the_regime_hint_is_written_down(self):
        texts = [(ROOT / n).read_text(encoding="utf-8") for n in ("README.md", "MINI.md", "LESEN.md")]
        self.assertTrue(any("bigger than" in t and "RAM" in t for t in texts),
                        "the docs must say when the layer pays off (file > RAM)")


if __name__ == "__main__":
    unittest.main()

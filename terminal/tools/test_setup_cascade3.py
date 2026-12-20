"""Cascade-3-30B-A3B setup contract: family table, pinned netprojects LayerFit files, the HF revision pin,
the folder helpers, the KV math of the 6 attention layers, the context ladder and the dense-side VRAM gate.
The 4 GB numbers are the plan of 20.12.2026 (dense ~1 GiB + 32k KV q4_0 + buffers on an RTX A2000 4 GB);
the first measured 4 GB run may recalibrate CASCADE3_BUFFER_BYTES - update the test together with it."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import setup


class Cascade3Setup(unittest.TestCase):
    def test_family_table(self):
        fam = setup.CASCADE3_FAMILIES["cascade3"]
        self.assertEqual(fam["arch"], "nemotron_h_moe")
        self.assertEqual(fam["file"], "Nemotron-Labs-Cascade-3-30B-A3B-LayerFit-{q}.gguf")
        self.assertEqual(set(fam["models"]), {"Q2_0_M", "Q2_0"})
        self.assertEqual(set(fam["sha256"]), set(setup.CASCADE3_FILES))
        for name, (size, sha) in fam["sha256"].items():
            self.assertEqual(setup.CASCADE3_FILES[name], (size, sha), name)
        self.assertEqual(setup.CASCADE3_FILES["Nemotron-Labs-Cascade-3-30B-A3B-LayerFit-Q2_0_M.gguf"][0], 13846293632)
        self.assertEqual(setup.CASCADE3_FILES["Nemotron-Labs-Cascade-3-30B-A3B-LayerFit-Q2_0.gguf"][0], 9715461248)
        self.assertIn("netprojects/Nemotron-Labs-Cascade-3-30B-A3B-GGUF", fam["hf"])
        self.assertIn("netprojects/Nemotron-Labs-Cascade-3-30B-A3B-GGUF", setup.HF_REVISIONS)

    def test_kv_math_only_attention_layers_grow(self):
        # 6 attention layers x 2 KV heads x 128 dims x 2 (K+V) x 0.5625 B (q4_0) per token
        fam = setup.CASCADE3_FAMILIES["cascade3"]
        self.assertEqual(fam["kv_bytes_per_token"], 6 * (2 * 128 * 2) * 0.5625)
        self.assertEqual(setup.cascade3_kv_bytes(32768), int(6 * 32768 * (2 * 128 * 2) * 0.5625))
        # the Mamba-2 layers cost no KV: 32k context is ~54 MiB, not the ~1 GiB a full-attention 30B would need
        self.assertLess(setup.cascade3_kv_bytes(32768), 60 * 1024 * 1024)

    def test_ctx_ladder(self):
        self.assertEqual(setup.cascade3_ctx_cap(4.0), 65536)
        self.assertEqual(setup.cascade3_ctx_cap(8.0), 131072)
        self.assertEqual(setup.cascade3_ctx_cap(12.0), 131072)
        self.assertEqual(setup.cascade3_ctx_cap(16.0), 262144)
        self.assertIsNone(setup.cascade3_ctx_cap(0.0))

    def test_dense_fits_the_4gb_card(self):
        q2m = setup.CASCADE3_FILES["Nemotron-Labs-Cascade-3-30B-A3B-LayerFit-Q2_0_M.gguf"][0]
        self.assertTrue(setup.cascade3_dense_fits(4.0, q2m, 32768))
        # a card that cannot even hold the dense side is refused with a warning, not silently started
        self.assertFalse(setup.cascade3_dense_fits(0.5, q2m, 32768))
        # unknown VRAM: the measured run decides, no gate
        self.assertTrue(setup.cascade3_dense_fits(0.0, q2m, 32768))

    def test_family_is_registered_everywhere(self):
        # --family accepts it, --model accepts its sizes, the interactive menu offers it
        fam_src = Path(setup.__file__).read_text(encoding="utf-8")
        self.assertIn("list(CASCADE3_FAMILIES)", fam_src)
        self.assertIn("*CASCADE3_FAMILIES, *QWEN4_FAMILIES]", fam_src)
        self.assertIn('if family in CASCADE3_FAMILIES:', fam_src)
        self.assertIn("install_cascade3(a, family, gpu, hip, amd, cuda_tk, multi, port, ram, adopted)", fam_src)

    def test_recipe_shape(self):
        # the family rides the llama lane on the live pin (no source-build ref of its own)
        self.assertIsNone(setup.CASCADE3_LLAMA_REF)
        self.assertEqual(setup.CASCADE3_LAYERS_TOTAL, 52)
        self.assertEqual(setup.CASCADE3_ATTENTION_LAYERS, 6)
        self.assertEqual(setup.CASCADE3_KV, "q4_0")
        self.assertEqual(setup.CASCADE3_DEFAULT_CONTEXT, 65536)
        self.assertEqual(setup.CASCADE3_EXPERTS_ON_CARD, 4)
        self.assertGreaterEqual(setup.CASCADE3_THINK_BUDGET, 512)


class Cascade3Tokenizer(unittest.TestCase):
    def test_tekken_kind(self):
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        import strata_tokenizer as st
        self.assertEqual(st.pre_tokenizer_kind("tekken"), "tekken")
        self.assertIn("tekken", st.IGNORE_MERGES_PRES)
        self.assertEqual(len(st.TEKKEN_PATTERNS), 2)
        self.assertEqual(st.TEKKEN_PATTERNS[0], r"\p{N}")

    def test_tekken_split(self):
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        import strata_tokenizer as st
        import regex
        seq = [regex.compile(p) for p in st.TEKKEN_PATTERNS]
        pieces = st._sequence_findall(seq, "Hello World 123 test")
        # digits split into single codepoints (llama.cpp's custom digit handler for tekken)
        self.assertIn("1", pieces)
        self.assertIn("2", pieces)
        self.assertIn("3", pieces)
        self.assertNotIn("123", pieces)
        # words keep their leading space, no contraction arms
        self.assertIn("Hello", pieces)
        self.assertIn(" World", pieces)


if __name__ == "__main__":
    unittest.main(verbosity=2)

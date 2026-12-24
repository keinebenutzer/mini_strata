"""North-Mini-Code-1.0 setup contract: family table, the pinned unsloth UD files, the HF revision pin,
the folder helpers, the KV math of the 13 full-attention levels (the 36 sliding-window levels cost a flat
window), the context ladder, the GPU expert cache per size and the dense-side VRAM gate.
The 4 GB numbers are the owner's measured runs (northmini4.sh Q2_K_XL at 1750 MiB cache as of 23.12.2026 -
at 1950 the long-context runs OOM'd at cuMemCreate; northmini5.sh IQ4_XS at 1450 MiB, both 65536 tokens on an
RTX A2000 4 GB) - the pair (size, cache) is the calibration, so the test pins both halves together."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import setup


class NorthminiSetup(unittest.TestCase):
    def test_family_table(self):
        fam = setup.NORTHMINI_FAMILIES["northmini"]
        self.assertEqual(fam["arch"], "cohere2moe")
        self.assertEqual(fam["file"], "North-Mini-Code-1.0-UD-{q}.gguf")
        self.assertEqual(set(fam["models"]), {"Q2_K_XL", "IQ4_XS"})
        self.assertEqual(set(fam["sha256"]), set(setup.NORTHMINI_FILES))
        for name, (size, sha) in fam["sha256"].items():
            self.assertEqual(setup.NORTHMINI_FILES[name], (size, sha), name)
        # the sizes verified against the Hugging Face LFS oids of the pinned revision (21.12.2026)
        self.assertEqual(setup.NORTHMINI_FILES["North-Mini-Code-1.0-UD-Q2_K_XL.gguf"][0], 10480001120)
        self.assertEqual(setup.NORTHMINI_FILES["North-Mini-Code-1.0-UD-IQ4_XS.gguf"][0], 15230132320)
        self.assertIn("unsloth/North-Mini-Code-1.0-GGUF", fam["hf"])
        self.assertIn("unsloth/North-Mini-Code-1.0-GGUF", setup.HF_REVISIONS)

    def test_kv_math_full_levels_grow_swa_levels_do_not(self):
        fam = setup.NORTHMINI_FAMILIES["northmini"]
        # 13 full levels x (K+V x 128 x 4 KV heads) x 0.5625 B (q4_0) per token
        self.assertEqual(fam["kv_bytes_per_token"], 13 * (2 * 128 * 4) * 0.5625)
        self.assertEqual(setup.NORTHMINI_FULL_ATTENTION_LAYERS + setup.NORTHMINI_SWA_LAYERS,
                         setup.NORTHMINI_LAYERS_TOTAL)
        # 64k context: ~549 MiB, NOT the ~2 GiB a linear estimate over all 49 levels would read
        self.assertEqual(setup.northmini_kv_bytes(65536),
                         int((13 * 65536 + 36 * 4096) * (2 * 128 * 4) * 0.5625))
        self.assertLess(setup.northmini_kv_bytes(65536), 600 * 1024 * 1024)
        # doubling the context does NOT double the cache: the window part is flat
        self.assertLess(setup.northmini_kv_bytes(131072) - setup.northmini_kv_bytes(65536),
                        setup.northmini_kv_bytes(65536))

    def test_ctx_ladder(self):
        self.assertEqual(setup.northmini_ctx_cap(4.0), 65536)
        self.assertEqual(setup.northmini_ctx_cap(8.0), 131072)
        self.assertEqual(setup.northmini_ctx_cap(12.0), 131072)
        self.assertEqual(setup.northmini_ctx_cap(16.0), 262144)
        self.assertIsNone(setup.northmini_ctx_cap(0.0))

    def test_moe_cache_is_pinned_per_size(self):
        # the owner's measured pair on the 4 GB card: Q2_K_XL 1750 MiB, IQ4_XS 1450 MiB
        self.assertEqual(setup.northmini_moe_cache_mib(4.0, "Q2_K_XL"), 1750)
        self.assertEqual(setup.northmini_moe_cache_mib(4.0, "IQ4_XS"), 1450)
        self.assertEqual(setup.northmini_moe_cache_mib(0.0, "IQ4_XS"), 1450)   # unknown card: the measured value
        # above the small card the cache grows with the card, but never past the cap
        self.assertGreater(setup.northmini_moe_cache_mib(12.0, "Q2_K_XL"), 1750)
        self.assertLessEqual(setup.northmini_moe_cache_mib(48.0, "Q2_K_XL"), setup.NORTHMINI_MOE_CACHE_MAX_MIB)

    def test_dense_gate_the_measured_4gb_runs_pass(self):
        q2 = setup.NORTHMINI_FILES["North-Mini-Code-1.0-UD-Q2_K_XL.gguf"][0]
        iq4 = setup.NORTHMINI_FILES["North-Mini-Code-1.0-UD-IQ4_XS.gguf"][0]
        # the dense sides are the tensor-table sums, not a fitted share
        self.assertEqual(setup.NORTHMINI_DENSE_BYTES["Q2_K_XL"], 1085865984)
        self.assertEqual(setup.NORTHMINI_DENSE_BYTES["IQ4_XS"], 1623867392)
        # both sizes ran 65536 tokens on the 4 GB card on 21.12.2026 - the gate must not refuse them
        self.assertTrue(setup.northmini_dense_fits(4.0, q2, 65536, "Q2_K_XL"))
        self.assertTrue(setup.northmini_dense_fits(4.0, iq4, 65536, "IQ4_XS"))
        # a card that cannot hold dense + KV + its expert cache is refused with a warning, not silently started
        self.assertFalse(setup.northmini_dense_fits(2.0, q2, 65536, "Q2_K_XL"))
        # forcing the 8 GB context onto the 4 GB card is what the gate catches (the ladder would have capped it)
        self.assertFalse(setup.northmini_dense_fits(4.0, iq4, 131072, "IQ4_XS"))
        # unknown VRAM: the measured run decides, no gate
        self.assertTrue(setup.northmini_dense_fits(0.0, iq4, 65536, "IQ4_XS"))

    def test_family_is_registered_everywhere(self):
        # --family accepts it, --model accepts its sizes, the interactive menu offers it, the dispatch reaches it
        fam_src = Path(setup.__file__).read_text(encoding="utf-8")
        self.assertIn("list(NORTHMINI_FAMILIES)", fam_src)
        self.assertIn("*NORTHMINI_FAMILIES, *QWEN4_FAMILIES]", fam_src)
        self.assertIn('if family in NORTHMINI_FAMILIES:', fam_src)
        self.assertIn("install_northmini(a, family, gpu, hip, amd, cuda_tk, multi, port, ram, adopted)", fam_src)
        # the --model watcher lists every family list by hand: a missing entry makes --family X --model Y
        # refuse itself (the cascade3 lesson) - so the guard must name northmini too
        self.assertIn("a.family not in NORTHMINI_FAMILIES", fam_src)

    def test_recipe_shape(self):
        # the family rides the llama lane on the lane pin (no source-build ref of its own): the arch is
        # native at LLAMA_PIN (cohere2moe.cpp, PR #24260 merged 13.06.2026)
        self.assertIsNone(setup.NORTHMINI_LLAMA_REF)
        self.assertEqual(setup.NORTHMINI_LAYERS_TOTAL, 49)
        self.assertEqual(setup.NORTHMINI_EXPERT_LAYERS, 48)
        self.assertEqual(setup.NORTHMINI_EXPERT_COUNT, 128)
        self.assertEqual(setup.NORTHMINI_EXPERTS_PER_TOKEN, 8)
        self.assertEqual(setup.NORTHMINI_FULL_ATTENTION_LAYERS, 13)
        self.assertEqual(setup.NORTHMINI_WINDOW, 4096)
        self.assertEqual(setup.NORTHMINI_KV, "q4_0")
        self.assertEqual(setup.NORTHMINI_DEFAULT_CONTEXT, 65536)
        self.assertEqual(setup.NORTHMINI_THINK_BUDGET, 256)   # the owner's measured runs, not the family's 1024
        self.assertEqual(setup.NORTHMINI_BATCH["Q2_K_XL"], ("512", "256"))
        self.assertEqual(setup.NORTHMINI_BATCH["IQ4_XS"], ("1024", "128"))
        self.assertEqual(setup.NORTHMINI_THREADS["Q2_K_XL"], ("8", "8"))
        self.assertEqual(setup.NORTHMINI_THREADS["IQ4_XS"], ("6", None))


class NorthminiTokenizer(unittest.TestCase):
    """The GGUF says tokenizer.ggml.pre = 'tiny_aya'; llama.cpp maps that name (and the arch name
    'cohere2moe') to LLAMA_VOCAB_PRE_TYPE_TINY_AYA.  A pre-tokenizer this file does not know is refused
    loudly (UnknownPreTokenizer), so the family's rule must be here before setup can build its pack."""

    def test_kind(self):
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        import strata_tokenizer as st
        self.assertEqual(st.pre_tokenizer_kind("tiny_aya"), "tiny_aya")
        self.assertEqual(st.pre_tokenizer_kind("cohere2moe"), "tiny_aya")
        # tiny_aya does NOT set ignore_merges (llama.cpp L2752 sets only clean_spaces)
        self.assertNotIn("tiny_aya", st.IGNORE_MERGES_PRES)
        self.assertNotIn("cohere2moe", st.IGNORE_MERGES_PRES)

    def test_digit_groups_of_three_from_the_right(self):
        # the pin's first entry is \d{1,3}(?=(?:\d{3})*\b), which llama.cpp runs through
        # unicode_regex_split_custom_afmoe: a digit run pays its count%3 leading digits first, then
        # triples - groups of three FROM THE RIGHT, the opposite of the minicpm5 rule
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        import strata_tokenizer as st
        import regex
        seq = [regex.compile(p) for p in st.TINY_AYA_PATTERNS]
        self.assertEqual(st._sequence_findall(seq, "1234"), ["1", "234"])
        self.assertEqual(st._sequence_findall(seq, "12345"), ["12", "345"])
        self.assertEqual(st._sequence_findall(seq, "1234567"), ["1", "234", "567"])
        self.assertEqual(st._sequence_findall(seq, "42"), ["42"])
        self.assertEqual(st._sequence_findall(seq, "123"), ["123"])

    def test_digit_rule_reproduces_the_cpp_handler(self):
        # the C++ handler (unicode.cpp, unicode_regex_split_custom_afmoe) cut a run of n digits into
        # n%3 leading digits plus full triples; the transcribed regex must answer identically for every
        # length, and a run mixed with letters must keep the letters in one piece
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        import strata_tokenizer as st
        import regex
        seq = [regex.compile(p) for p in st.TINY_AYA_PATTERNS]
        for n in range(1, 31):
            run = "".join(str((i + 1) % 10) for i in range(n))
            head, rest = n % 3, n - (n % 3)
            want = ([run[:head]] if head else []) + [run[head + 3 * i: head + 3 * i + 3] for i in range(rest // 3)]
            self.assertEqual(st._sequence_findall(seq, run), want, f"run of {n}")
        self.assertEqual(st._sequence_findall(seq, "12a34"), ["12", "a", "34"])

    def test_words_and_contractions(self):
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        import strata_tokenizer as st
        import regex
        seq = [regex.compile(p) for p in st.TINY_AYA_PATTERNS]
        pieces = st._sequence_findall(seq, "Hello World don't 2026!")
        self.assertIn("Hello", pieces)
        self.assertIn(" World", pieces)
        # the contraction arm glues to the word (the whole arm is one match) - unlike tekken, which has
        # no contraction arms at all
        self.assertIn(" don't", pieces)
        self.assertNotIn("don", pieces)
        self.assertIn("2", pieces)
        self.assertIn("026", pieces)             # 4-digit run: remainder first, then a triple
        self.assertNotIn("2026", pieces)
        self.assertNotIn("202", pieces)          # left-grouping would have produced this

    def test_a_tokenizer_with_the_rule_builds(self):
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        import strata_tokenizer as st
        tk = st.Tokenizer(["<|im_start|>", "<|im_end|>", "a", "b", "Ġa"], [], [3, 3, 1, 1, 1],
                          pre="tiny_aya", special_ids={"<|im_start|>": 0, "<|im_end|>": 1})
        self.assertFalse(tk.ignore_merges)
        self.assertTrue(tk._split("hello 1234"))


class RecipeMatchesTheOwnersScripts(unittest.TestCase):
    """The 0.2.38 cycle CUDA-OOM'd at the calibrated cache 1950 because the recipe carried `--fit on` while BOTH of
    the owner's measured scripts (northmini4.sh Q2_K_XL, northmini5.sh IQ4_XS) say `-fit off`.  A golden recipe is
    only golden while it says what the measured runs say — these pins are that check."""

    def _args(self, model):
        return setup.northmini_recipe_args("/m.gguf", setup.NORTHMINI_DEFAULT_CONTEXT,
                                           1750 if model == "Q2_K_XL" else 1450, "q4_0", model)

    def test_fit_is_off_for_both_sizes(self):
        for model in ("Q2_K_XL", "IQ4_XS"):
            a = self._args(model)
            self.assertEqual(a[a.index("--fit") + 1], "off", model)

    def test_cache_reuse_follows_each_script(self):
        for model, want in (("Q2_K_XL", "0"), ("IQ4_XS", "4096")):
            a = self._args(model)
            self.assertEqual(a[a.index("--cache-reuse") + 1], want, model)

    def test_the_expert_cache_pair_is_the_calibration(self):
        for model, want in (("Q2_K_XL", "1750"), ("IQ4_XS", "1450")):
            a = self._args(model)
            self.assertEqual(a[a.index("--moe-cache-mib") + 1], want, model)

    def test_the_turn_end_stop_is_named_for_both_sizes(self):
        # The owner's scripts learn the turn end from llama.cpp's chat parser (--jinja on the request path).
        # Our serve renders the prompt itself and speaks raw /completion: llama.cpp never sees the template,
        # and the pack's GGUF warns "special_eos_id is not in special_eog_ids" - so the recipe must name the
        # stop or the engine writes past the answer (4 GB card, 24.12.2026: 1474 answer + 2731 junk = 111 s).
        # ONE stop: the pack's template closes text turns AND action turns with END_OF_TURN (line 241).
        # END_STEP was Cohere's doc spelling, absent from this pack - naming it bricks serve startup.
        for model in ("Q2_K_XL", "IQ4_XS"):
            a = self._args(model)
            stops = [a[i + 1] for i, x in enumerate(a) if x == "--stop"]
            self.assertEqual(stops, ["<|END_OF_TURN_TOKEN|>"], model)

    def test_the_chat_path_is_pinned_for_both_sizes(self):
        # 24.12.: northmini runs on llama.cpp's OWN chat path (/chat/completions): the pin's
        # common/parsers/cohere2moe.cpp renders the template, forces the turn grammar, splits
        # reasoning and parses the action JSON. The raw /completion imitation lost this family
        # (empty eog list, invented markers); the wrapper translates both directions now.
        for model in ("Q2_K_XL", "IQ4_XS"):
            args = setup.northmini_recipe_args("/m.gguf", 65536, 1750, "q4_0", model)
            self.assertIn("--chat", args, model)

    def test_the_output_cap_is_pinned_in_the_golden_recipe(self):
        # a client that names no max_tokens used to get the whole context ("answering: 955 of max 65388",
        # 24.12.2026): with no closing marker from the model that is ~27 min of hot fans. The run config's
        # "max_tokens" caps such requests at 4096 - four times the largest answer measured on the card.
        import json
        golden = json.loads((Path(setup.__file__).resolve().parent / "recipes" / "northmini.json")
                            .read_text(encoding="utf-8"))
        self.assertEqual(setup.NORTHMINI_OUTPUT_CAP, 4096)
        self.assertEqual(golden["cfg"].get("max_tokens"), setup.NORTHMINI_OUTPUT_CAP)


if __name__ == "__main__":
    unittest.main(verbosity=2)

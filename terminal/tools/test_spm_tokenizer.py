"""Tests for the SentencePiece (SPM) mode of tools/strata_tokenizer.py - Nanbeige4.3-3B's shape.

GGUF `tokenizer.ggml.model = "llama"` is LLAMA_VOCAB_TYPE_SPM (llama.cpp src/llama-vocab.cpp
L2311): no merges, ▁-prefixed pieces, one unigram score per entry.  _spm_encode mirrors
llm_tokenizer_spm_session (L110): escape spaces to ▁, split into characters, merge the adjacent
pair whose concatenation is a vocabulary token with the HIGHEST score first (equal scores: smaller
left index first, as the C++ priority_queue pops), re-expand through rev_merge, byte-fallback via
<0xNN>.  The synthetic vocabulary below keeps chains single-level so every assertion is about the
algorithm, not about a real model's piece inventory.

    python -m unittest tools.test_spm_tokenizer -v
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import strata_tokenizer as ST  # noqa: E402

SP = ST.SPM_SPACE                       # ▁


def spm_tokenizer() -> ST.Tokenizer:
    """A small SPM vocabulary: specials, the 256 <0xNN> byte tokens, and ▁-prefixed pieces whose
    formation chains are all in the vocabulary (SPM merges only pair symbols whose concatenation is
    a token).  Scores order the merges: higher wins, as in llama.cpp's priority_queue."""
    specials = {"<unk>": 0, "<s>": 1, "</s>": 2, "<|im_start|>": 3, "<|im_end|>": 4}
    pieces = ["▁", "a", "b", "ab", "▁a", "▁ab", "▁b", "x", "▁x", "the", "▁the", "▁t", "▁th",
              "▁cat", "c", "cat", "▁c", "▁ca"]
    tokens = list(specials) + ["<0x%02X>" % b for b in range(256)] + pieces
    # type 3 = CONTROL (matched with parse_special), 6 = byte token, 1 = normal piece
    types = [3] * len(specials) + [6] * 256 + [1] * len(pieces)
    scores = [0.0] * len(tokens)
    for i, t in enumerate(tokens):
        if t in specials:
            scores[i] = -1000.0
        elif t.startswith("<0x"):
            scores[i] = 0.0
        else:
            scores[i] = 10.0 + len(t)          # longer pieces score higher, deterministic
    special_ids = {"tokenizer.ggml.bos_token_id": 3, "tokenizer.ggml.eos_token_id": 4,
                   "tokenizer.ggml.padding_token_id": 0, "tokenizer.ggml.unknown_token_id": 0}
    return ST.Tokenizer(tokens, [], types, "default", special_ids,
                        scores=scores, spm=True, metaspace_prepend_scheme="first")


class SpmTest(unittest.TestCase):
    def setUp(self):
        self.tk = spm_tokenizer()
        self.ids = self.tk.ids

    def test_encode_prefixes_and_escapes(self):
        # "ab" -> " ab" (add_space_prefix) -> "▁ab" -> one token
        self.assertEqual(self.tk.encode("ab"), [self.ids["▁ab"]])

    def test_merge_order_by_score(self):
        # "the": "▁t"(12)+… chain vs "▁th"… the longest/highest-scored chain wins: "▁the" as one token
        self.assertEqual(self.tk.encode("the"), [self.ids["▁the"]])

    def test_byte_fallback(self):
        # "az": "▁a" is a token, "az"/"▁az" are not, and z is not a piece -> "▁a" then z's byte token
        got = self.tk.encode("az")
        self.assertEqual(got, [self.ids["▁a"], self.ids["<0x7A>"]])

    def test_byte_token_case(self):
        # the byte map is built from the vocabulary's own spelling, whatever case it uses
        self.assertIn(0xFF, self.tk._spm_byte_ids)
        self.assertEqual(self.tk._spm_byte_ids[0xFF], self.ids["<0xFF>"])

    def test_round_trip(self):
        for s in ["ab", "the cat", "a b", "hello world", "abc", "x y z", "the the", "cat ab"]:
            ids = self.tk.encode(s)
            self.assertEqual(self.tk.decode(ids), s, "round trip failed for %r -> %r" % (s, self.tk.decode(self.tk.encode(s))))

    def test_decode_keeps_leading_space_after_bos(self):
        bos = self.ids["<|im_start|>"]
        ids = [bos] + self.tk.encode("the")
        # specials decode as their literal text (as on the BPE path); a leading BOS keeps the first
        # piece's space instead of dropping it (remove_space = add_space_prefix)
        self.assertEqual(self.tk.decode(ids), "<|im_start|> the")
        self.assertEqual(self.tk.decode(self.tk.encode("the")), "the")

    def test_special_tokens(self):
        got = self.tk.encode("<|im_start|>the", parse_special=True)
        self.assertEqual(got[0], self.ids["<|im_start|>"])
        self.assertEqual(got[1:], self.tk.encode("the"))   # the run after a special gets its own prefix

    def test_special_without_parse_special(self):
        # type-3 CONTROL literals are text when parse_special is off
        got = self.tk.encode("<|im_start|>", parse_special=False)
        self.assertNotIn(self.ids["<|im_start|>"], got)

    def test_prompt_encoder_matches_plain_encode(self):
        pe = ST.PromptEncoder(self.tk)
        texts = ["the cat", "ab the", "<|im_start|>the cat", "x y", "cat"]
        for t in texts:
            self.assertEqual(pe.encode(t), self.tk.encode(t, parse_special=True), "mismatch for %r" % t)

    def test_plain_spans(self):
        # a quoted literal inside a plain span stays text
        lit = "<|im_start|>"
        span = (0, len(lit))
        got = self.tk.encode(lit + "the", parse_special=True, plain=[span])
        self.assertNotIn(self.ids[lit], got)

    def test_empty(self):
        self.assertEqual(self.tk.encode(""), [])
        self.assertEqual(self.tk.decode([]), "")

    def test_no_unknown_pre_without_spm(self):
        # the same vocabulary WITHOUT spm=True must be refused (pre "default" has no BPE rule here)
        with self.assertRaises(ST.UnknownPreTokenizer):
            ST.Tokenizer(self.tk.tokens, [], self.tk.token_types, "default", None)

    def test_scores_required(self):
        with self.assertRaises(ValueError):
            ST.Tokenizer(self.tk.tokens, [], self.tk.token_types, "default", None, spm=True)


if __name__ == "__main__":
    unittest.main()
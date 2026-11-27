"""Tests for tools/strata_tokenizer.py: llama.cpp's reference vectors, the piece cache (0.1.41: the ids are the ones the
merge loop gives, cache cold, warm or switched off), and the incremental prompt encoder, which must give exactly the
ids of a plain encode.

    python -m unittest tools.test_strata_tokenizer -v

The real vocabulary comes from $STRATA_TOKENIZER (a pack's tokenizer/ directory) when set, else from llama.cpp's
`models/ggml-vocab-qwen35.gguf` next to the gguf-py the tools use ($STRATA_GGUF_PY, third_party/llama.cpp); the
tests that need it are skipped without one.  The chat template's USER_DEFINED tokens (`<think>`, `<tool_call>`,
...) are added to the llama.cpp vocabulary, which does not have them, as the pack's has.
"""
from __future__ import annotations

import json
import os
import random
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT))
import strata_tokenizer as ST  # noqa: E402

ADDED = ["<think>", "</think>", "<tool_call>", "</tool_call>", "<tool_response>", "</tool_response>",
         "<|vision_start|>", "<|image_pad|>", "<|vision_end|>"]


def vocab_gguf() -> Path | None:
    cands = [os.environ.get("STRATA_GGUF_PY"), ROOT.parent / "engine" / "third_party" / "llama.cpp" / "gguf-py" / "opt" / "llama.cpp" / "gguf-py"]
    for c in cands:
        if c and (Path(c).parent / "models" / "ggml-vocab-qwen35.gguf").is_file():
            return Path(c).parent / "models" / "ggml-vocab-qwen35.gguf"
    return None


def load_tokenizer():
    pack = os.environ.get("STRATA_TOKENIZER")
    if pack and (Path(pack) / "vocab.json").is_file():
        t = Path(pack)
        vocab = json.loads((t / "vocab.json").read_text(encoding="utf-8"))
        tokens = [None] * len(vocab)
        for s, i in vocab.items():
            tokens[i] = s
        return ST.Tokenizer(tokens, (t / "merges.txt").read_text(encoding="utf-8").split("\n"),
                            json.loads((t / "token_type.json").read_text()))
    path = vocab_gguf()
    return None if path is None else gguf_tokenizer(path)


def gguf_tokenizer(path):
    """llama.cpp's qwen35 vocabulary with the template's added tokens: the one its test vectors were made with."""
    from gguf_reader import GGUFFile
    md = GGUFFile(path).metadata
    tokens, types = list(md["tokenizer.ggml.tokens"]), list(md["tokenizer.ggml.token_type"])
    for s in ADDED:
        if s not in tokens:
            tokens.append(s)
            types.append(4)
    return ST.Tokenizer(tokens, list(md["tokenizer.ggml.merges"]), types)


def byte_tokenizer(specials: list[str]) -> ST.Tokenizer:
    """A vocabulary of the 256 byte tokens and `specials` (CONTROL), no merges: small enough to build per test."""
    tokens = [ST.BYTE_TO_UNICODE[b] for b in range(256)] + specials
    return ST.Tokenizer(tokens, [], [1] * 256 + [3] * len(specials))


WORDS = ["the", "tokenizer", " ", "  ", "\n", "\n\n", "\t", "def", "f(x):", "return", "x", "==", "->", "café",
         "你好", "\U0001f600", "é", "1234", "don't", "I'm", "<|im_", "<think", "</", "tool", "_call>",
         " ", "\r\n", "Hello,", "world!", "<", ">", "|", "      ", "x" * 70]


def random_text(rnd: random.Random, n: int, specials=()) -> str:
    parts = []
    for _ in range(n):
        parts.append(rnd.choice(WORDS) if not specials or rnd.random() > 0.05 else rnd.choice(specials))
        if rnd.random() < 0.5:
            parts.append(" ")
    return "".join(parts)


def conversation_prompts(template, rnd: random.Random) -> list[tuple[str, str]]:
    """Rendered prompts, in the order a server would see them, from clients that grow a conversation turn after turn,
    use tools, send images, change the start of the prompt, edit an earlier turn, send a shorter conversation, and
    interleave with each other: (what happens, prompt)."""
    out: list[tuple[str, str]] = []
    specials = ["<|im_start|>", "<|im_end|>", "<think>", "</think>", "<tool_call>", "</tool_response>"]
    weather = [{"type": "function", "function": {"name": "get_weather", "description": "Get the weather",
                                                  "parameters": {"type": "object", "properties": {
                                                      "city": {"type": "string"}}, "required": ["city"]}}}]

    def add(what, msgs, tools=None, **kw):
        out.append((what, template.render(msgs, tools=tools, **kw)))

    # several turns, with unicode, a literal special token inside the text, and reasoning kept or not
    msgs = [{"role": "system", "content": "Be brief. Réponds en français si on te parle en français."}]
    for turn in range(6):
        msgs.append({"role": "user", "content": random_text(rnd, 60, specials) + " é你\U0001f600 " * turn})
        add(f"turn {turn}", msgs)
        answer = {"role": "assistant", "content": random_text(rnd, 30)}
        if turn % 2:
            answer["reasoning_content"] = random_text(rnd, 30)
        msgs.append(answer)
    grown = list(msgs)

    # tools: definitions, a call, its response, then a following turn
    tmsgs = [{"role": "user", "content": "Weather in Oslo?"}]
    add("tools 1", tmsgs, weather)
    tmsgs += [{"role": "assistant", "content": "", "tool_calls": [{"type": "function", "function": {
        "name": "get_weather", "arguments": {"city": "Oslo"}}}]},
        {"role": "tool", "content": "{\"temp\": 3}", "name": "get_weather"}]
    add("tools 2", tmsgs, weather)
    tmsgs += [{"role": "assistant", "content": "3 degrees."}, {"role": "user", "content": "And in Bergen? " * 20}]
    add("tools 3", tmsgs, weather)

    # images: one per user turn, the placeholder tokens are specials
    imsgs = []
    for turn in range(3):
        imsgs.append({"role": "user", "content": [{"type": "image", "source": f"img{turn}"},
                                                   {"type": "text", "text": f"What is on picture {turn}?"}]})
        add(f"images {turn}", imsgs)
        imsgs.append({"role": "assistant", "content": "A cat."})

    # the start of the prompt changes (a thinking level, a system message), then the old conversation grows again
    add("effort changed", grown, reasoning_effort="low")
    add("system changed", [dict(grown[0], content=grown[0]["content"] + " Be kind.")] + grown[1:])
    grown.append({"role": "user", "content": "one more question"})
    add("grown again", grown)

    # an earlier turn edited, then a conversation that got shorter, then the full one again
    edited = list(grown)
    edited[3] = dict(edited[3], content=edited[3]["content"] + " (edited)")
    add("edited", edited)
    add("shorter", grown[:5])
    add("empty user", [{"role": "user", "content": ""}])
    add("full again", grown)
    return out


class Oracle(unittest.TestCase):
    """llama.cpp's own tokenizer test vectors for qwen35."""

    def test_llama_cpp_vectors(self):
        path = vocab_gguf()
        if path is None or not path.with_suffix(".gguf.inp").is_file():
            self.skipTest("llama.cpp's ggml-vocab-qwen35.gguf test vectors are not here")
        tk = gguf_tokenizer(path)                  # not $STRATA_TOKENIZER: the vectors belong to this vocabulary
        inp = path.with_suffix(".gguf.inp").read_text(encoding="utf-8").split("\n__ggml_vocab_test__\n")
        out = path.with_suffix(".gguf.out").read_text(encoding="utf-8").split("\n")
        n = 0
        for text, want in zip(inp, out):
            if text.endswith("\n__ggml_vocab_test__"):
                text = text[:-len("\n__ggml_vocab_test__")]
            self.assertEqual(tk.encode(text), [int(x) for x in want.split()], repr(text[:40]))
            n += 1
        self.assertGreater(n, 40)


class Marks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tk = load_tokenizer()
        if cls.tk is None:
            raise unittest.SkipTest("no tokenizer (set STRATA_TOKENIZER or STRATA_GGUF_PY)")

    def test_marks(self):
        text = "a<|im_start|>user\nhi<|im_end|>\n<think>\n"
        ids, marks = self.tk.encode_marked(text, parse_special=True)
        self.assertEqual(ids, self.tk.encode(text, parse_special=True))
        self.assertEqual([m[0] for m in marks], [text.index("user"), text.index("<|im_end|>") + len("<|im_end|>"),
                                                  len(text) - 1])
        for end, n in marks:                            # each mark: the ids of the text up to it
            self.assertEqual(ids[:n], self.tk.encode(text[:end], parse_special=True))


class Prompts(unittest.TestCase):
    """PromptEncoder: the ids of a plain encode, whatever the earlier prompts were."""

    @classmethod
    def setUpClass(cls):
        cls.tk = load_tokenizer()
        if cls.tk is None:
            raise unittest.SkipTest("no tokenizer (set STRATA_TOKENIZER or STRATA_GGUF_PY)")
        from serve.frontend import ChatTemplate
        cls.template = ChatTemplate(ROOT / "serve" / "chat_template.jinja")

    def check(self, enc, text):
        self.assertEqual(enc.encode(text), self.tk.encode(text, parse_special=True))

    def test_chat_golden(self):
        cases = json.loads((ROOT / "serve" / "chat_golden.json").read_text(encoding="utf-8"))
        enc = ST.PromptEncoder(self.tk)
        for c in cases + cases:                         # the second round finds its own earlier prompts
            if c.get("rendered"):
                with self.subTest(case=c["name"]):
                    self.check(enc, c["rendered"])

    def test_conversations(self):
        for seed in range(3):
            prompts = conversation_prompts(self.template, random.Random(seed))
            wants = [self.tk.encode(prompt, parse_special=True) for _, prompt in prompts]
            for keep in (1, 2, 4):
                enc = ST.PromptEncoder(self.tk, keep=keep)
                for (what, prompt), want in zip(prompts, wants):
                    with self.subTest(seed=seed, keep=keep, what=what):
                        self.assertEqual(enc.encode(prompt), want)

    def test_growing_turn_reuses_the_previous_prompt(self):
        enc = ST.PromptEncoder(self.tk)
        msgs = [{"role": "user", "content": "first question " * 50}]
        prev = ""
        for turn in range(4):
            prompt = self.template.render(msgs)
            self.check(enc, prompt)
            if turn:
                self.assertGreater(enc.last_reused, len(prev) - 100)
            prev = prompt
            msgs += [{"role": "assistant", "content": f"answer {turn}"}, {"role": "user", "content": f"question {turn}"}]

    def test_prefix_of_an_earlier_prompt_and_unrelated_prompts(self):
        enc = ST.PromptEncoder(self.tk, keep=2)
        a = self.template.render([{"role": "user", "content": "first question " * 50}])
        b = self.template.render([{"role": "user", "content": "another conversation"}])
        c = self.template.render([{"role": "user", "content": "a third one"}])
        for text in (a, a[:len(a) // 2], b, c, a, a + "tail", "", "<|im_end|>", "<|im_end|><|im_end|>x"):
            with self.subTest(text=text[:30]):
                self.check(enc, text)

    def test_a_read_only_encode_gives_the_ids_and_stores_nothing(self):
        enc = ST.PromptEncoder(self.tk)
        a = self.template.render([{"role": "user", "content": "first question " * 50}])
        enc.encode(a)
        kept = list(enc.entries)
        for text in (a + "<|im_start|>user\nand a follow-up<|im_end|>\n", a[:len(a) // 2], "<|im_end|>x",
                     self.template.render([{"role": "user", "content": "another conversation"}])):
            with self.subTest(text=text[:30]):
                self.assertEqual(enc.encode(text, store=False), self.tk.encode(text, parse_special=True))
                self.assertTrue(enc.entries == kept, "a read-only encode wrote an entry")
        self.assertEqual(enc.encode(a + "tail", store=False), self.tk.encode(a + "tail", parse_special=True))
        self.assertGreater(enc.last_reused, len(a) // 2)

    def test_the_returned_ids_are_the_callers(self):
        enc = ST.PromptEncoder(self.tk)
        text = "<|im_start|>user\nhi<|im_end|>\n" + "and a tail longer than the look-ahead margin. " * 3
        want = self.tk.encode(text, parse_special=True)
        got = enc.encode(text)
        got[0] = -1                                     # inside the part the next call takes from this one
        got.append(-1)
        self.assertEqual(enc.encode(text), want)
        self.assertGreater(enc.last_reused, 0)


class Margin(unittest.TestCase):
    """A special literal that is a prefix of a longer one: cutting at the shorter one's end without the look-ahead
    margin would give different ids."""

    def test_longer_literal_past_the_common_prefix(self):
        tk = byte_tokenizer(["<|a|>", "<|a|>zz"])
        enc = ST.PromptEncoder(tk)
        first = "x<|a|>y" + "<|a|>" * 3 + "q"
        self.assertEqual(enc.encode(first), tk.encode(first, parse_special=True))
        second = "x<|a|>y" + "<|a|>" * 3 + "zz"             # shares everything up to the last <|a|>
        got = enc.encode(second)
        self.assertEqual(got, tk.encode(second, parse_special=True))
        self.assertEqual(got[-1], tk.special_tokens["<|a|>zz"])
        self.assertGreater(enc.last_reused, 0)              # the earlier boundaries were still reused

    def test_literal_ending_inside_another(self):
        tk = byte_tokenizer(["<|a|>", "b<|a|>c"])
        enc = ST.PromptEncoder(tk)
        for text in ("zzb<|a|>d", "zzb<|a|>c", "zzb<|a|>cz<|a|>", "zzb<|a|>cz<|a|>b<|a|>c"):
            with self.subTest(text=text):
                self.assertEqual(enc.encode(text), tk.encode(text, parse_special=True))

    def test_random_specials(self):
        """Literals that extend or end inside one another, texts that change right after one of them."""
        rnd = random.Random(3)

        def word(lo, hi):
            return "".join(rnd.choice("<|ab>") for _ in range(rnd.randint(lo, hi)))
        for trial in range(60):
            a, b = word(2, 4), word(2, 4)
            lits = sorted({a, a + word(1, 3), b, word(1, 2) + b + word(0, 2)})
            tk = byte_tokenizer(lits)
            enc = ST.PromptEncoder(tk, keep=3)
            pieces = lits + [x[:rnd.randint(1, len(x))] for x in lits] + ["x", "y", "a", "|"]
            base = "".join(rnd.choice(pieces) for _ in range(60))
            for _ in range(30):
                cut = rnd.randint(0, len(base))
                text = base[:cut] + "".join(rnd.choice(pieces) for _ in range(rnd.randint(0, 6)))
                self.assertEqual(enc.encode(text), tk.encode(text, parse_special=True), (lits, text))
                if rnd.random() < 0.3:
                    base = text + base[cut:]


class CommonPrefix(unittest.TestCase):
    def test_against_a_loop(self):
        rnd = random.Random(5)
        for _ in range(500):
            a = "".join(rnd.choice("ab") for _ in range(rnd.randint(0, 9000)))
            k = rnd.randint(0, len(a))
            b = a[:k] + rnd.choice(["", "c", "cd"]) + a[k:k + rnd.randint(0, 50)]
            want = 0
            while want < min(len(a), len(b)) and a[want] == b[want]:
                want += 1
            self.assertEqual(ST.common_prefix_len(a, b), want)
            self.assertEqual(ST.common_prefix_len(b, a), want)



def toy() -> ST.Tokenizer:
    base = [ST.BYTE_TO_UNICODE[b] for b in range(256)]
    merges = ["t h", "th e", "i n", "a n", "an d", "Ġ t", "Ġt h", "Ġth e", "e r", "o n"]
    merges = [m.replace("Ġ", ST.BYTE_TO_UNICODE[32]) for m in merges]
    tokens = list(base)
    for m in merges:
        a, b = m.split(" ")
        tokens.append(a + b)
    return ST.Tokenizer(tokens, merges)


class PieceCache(unittest.TestCase):
    def test_same_ids_cold_warm_and_off(self):
        rng = random.Random(7)
        words = ["the", "and", "in", "on", "there", "other", "x" * 70, "你好", "def", "return", "\n\n", "  "]
        text = "".join(rng.choice(words) + rng.choice([" ", "", "\n", "\t"]) for _ in range(3000))
        a = toy()
        a.PIECE_CACHE_MAX = 0
        want = a.encode(text)
        b = toy()
        cold = b.encode(text)
        warm = b.encode(text)
        self.assertEqual(cold, want)
        self.assertEqual(warm, want)
        self.assertGreater(len(b._piece_ids), 0)
        self.assertEqual(b.decode(warm), text)

    def test_the_cache_is_bounded(self):
        t = toy()
        t.PIECE_CACHE_MAX = 5
        t.encode(" ".join("w%d" % i for i in range(100)))
        self.assertLessEqual(len(t._piece_ids), 5)


class ByteCache(unittest.TestCase):
    def test_decode_before_encode_cold_and_warm(self):
        t = toy()
        text = "café 日本語 🙂\r\n\x00"
        ids = list(text.encode("utf-8"))  # toy's first 256 token IDs are the raw bytes
        self.assertEqual(t.decode(ids, errors="strict"), text)
        self.assertEqual(t.decode(ids, errors="strict"), text)
        self.assertEqual(t.decode([]), "")
        for i in range(256):
            self.assertEqual(t.token_bytes(i), bytes([i]))

    def test_invalid_ids_before_and_after_cache_use(self):
        t = toy()
        for _ in range(2):
            for i in (-1, len(t.tokens), len(t.tokens) + 100):
                with self.assertRaises(IndexError):
                    t.token_bytes(i)
            self.assertEqual(t.token_bytes(65), b"A")

    def test_instances_with_different_vocabularies_stay_independent(self):
        tokens = [ST.BYTE_TO_UNICODE[b] for b in range(256)]
        a, b = ST.Tokenizer(tokens, []), ST.Tokenizer(tokens[::-1], [])
        text = "the café 日本語 🙂\n"
        for t in (a, b, a, b):
            expected = [t.ids[ST.BYTE_TO_UNICODE[byte]] for byte in text.encode("utf-8")]
            self.assertEqual(t.encode(text), expected)
            self.assertEqual(t.decode(expected, errors="strict"), text)
        self.assertEqual(a.token_bytes(0), b"\x00")
        self.assertEqual(b.token_bytes(0), b"\xff")

    def test_shared_tokenizer_concurrent_first_decode(self):
        import threading
        from concurrent.futures import ThreadPoolExecutor
        t = toy()
        texts = ["café", "日本語", "🙂\r\n", "\x00plain"]
        barrier = threading.Barrier(len(texts))
        def decode(text):
            ids = list(text.encode("utf-8"))
            barrier.wait(timeout=5)
            for _ in range(100):
                if t.decode(ids, errors="strict") != text:
                    raise AssertionError("concurrent decode changed the text")
            return text
        with ThreadPoolExecutor(len(texts)) as pool:
            self.assertEqual(list(pool.map(decode, texts)), texts)


if __name__ == "__main__":
    unittest.main()


class PreTokenizerType(unittest.TestCase):
    """P4 (Qwen4 prep): an unknown tokenizer.ggml.pre is refused, never split with another model's rule.  The types that were
    accepted before (qwen35, an empty one, anything starting with deepseek) still build and split exactly as they did."""

    def test_known_types(self):
        self.assertEqual(ST.pre_tokenizer_kind("qwen35"), "qwen35")
        self.assertEqual(ST.pre_tokenizer_kind("qwen2"), "qwen2")
        self.assertEqual(ST.pre_tokenizer_kind(None), "qwen35")
        self.assertEqual(ST.pre_tokenizer_kind(""), "qwen35")
        for p in ("deepseek3", "deepseek-v3", "deepseek-llm", "deepseek41"):
            self.assertEqual(ST.pre_tokenizer_kind(p), "deepseek3", p)

    def test_qwen2_and_qwen35_differ_on_combining_marks(self):
        # The two rules are identical except `p{M}`: a combining mark groups with the letters under qwen35
        # and falls into the punctuation run under qwen2.  Pinning the difference is what keeps a future
        # "they look the same, share one rule" edit from silently re-splitting every Qwen2/Qwen3-Next prompt.
        toks = ["a", "b", "ab", "a\u0301", "\u0301-"]
        text = "a\u0301-"
        q35 = ST.Tokenizer(toks, [], None, "qwen35")._split(text)
        q2 = ST.Tokenizer(toks, [], None, "qwen2")._split(text)
        self.assertEqual(q35, ["a\u0301", "-"])
        self.assertEqual(q2, ["a", "\u0301-"])

    def test_unknown_types_are_refused_with_the_name(self):
        for p in ("qwen3", "qwen4", "default", "gpt2", "llama-bpe", "joyai-llm", "Qwen35", " qwen35"):
            with self.subTest(p):
                self.assertIsNone(ST.pre_tokenizer_kind(p))
                with self.assertRaises(ST.UnknownPreTokenizer) as cm:
                    ST.Tokenizer([chr(i) for i in range(4)], [], None, p)
                self.assertIn(repr(p), str(cm.exception))
                self.assertIsInstance(cm.exception, ValueError)       # callers that catch ValueError keep working

    def test_from_gguf_refuses_an_unknown_type(self):
        import tempfile
        import struct
        from gguf_reader import GGUF_MAGIC
        from gguf_writer import GGUFWriter
        w = GGUFWriter()
        w.add("tokenizer.ggml.model", "gpt2")
        w.add("tokenizer.ggml.pre", "qwen4")
        w.add("tokenizer.ggml.tokens", ["a", "b"], "array:string")
        w.add("tokenizer.ggml.merges", ["a b"], "array:string")
        with tempfile.TemporaryDirectory() as d:
            p = w.write(Path(d) / "x.gguf")
            with self.assertRaises(ST.UnknownPreTokenizer):
                ST.Tokenizer.from_gguf(p)
            w.add("tokenizer.ggml.pre", "qwen35")
            w.add("tokenizer.ggml.tokens", ["a", "b", "ab"], "array:string")
            w.add("tokenizer.ggml.merges", ["a b"], "array:string")
            ok = ST.Tokenizer.from_gguf(w.write(Path(d) / "y.gguf"))
            self.assertEqual(ok.pre, "qwen35")
            self.assertEqual(ok.encode("ab"), [2])

    def test_accepted_types_split_as_before(self):
        rnd = random.Random(7)
        toks = [chr(i) for i in range(32, 127)] + ["\n", "\t", "你", "好"]
        text = "".join(rnd.choice(toks) for _ in range(400)) + "Hello, World 123 你好\n\n  x_y"
        a = ST.Tokenizer(toks, [], None, "qwen35")
        self.assertEqual(a._split(text), ST.regex.compile(ST.QWEN35_PATTERN).findall(text))
        self.assertEqual(ST.Tokenizer(toks, [], None, None)._split(text), a._split(text))
        self.assertEqual(ST.Tokenizer(toks, [], None, "")._split(text), a._split(text))
        d = ST.Tokenizer(toks, [], None, "deepseek3")
        seq = [ST.regex.compile(x) for x in ST.DEEPSEEK3_PATTERNS]
        self.assertEqual(d._split(text), ST._sequence_findall(seq, text))
        self.assertEqual(ST.Tokenizer(toks, [], None, "deepseek-v3")._split(text), d._split(text))


def gemma4_gguf() -> Path | None:
    """The Gemma 4 GGUF the expected ids were taken from ($STRATA_GEMMA4_GGUF); without it these tests skip."""
    c = os.environ.get("STRATA_GEMMA4_GGUF")
    return Path(c) if c and Path(c).is_file() else None


def _rle(*pairs) -> list[int]:
    """`_rle((130987, 625))` instead of 625 literals."""
    return [i for i, n in pairs for _ in range(n)]


# Every id below is an answer llama.cpp itself gave: `llama-server -m google_gemma-4-26B-A4B-it-Q2_K_L.gguf -ngl 0`
# answering POST /tokenize, 2026-11-25.  The gemma4 branch of strata_tokenizer.py reproduces all of them.
GEMMA4_TEXTS = {
    "empty":               '',
    "german":              'Grüße, Straße — Größe 12, weiß nicht.',
    "english":             'The quick brown fox jumps over the lazy dog.',
    "code":                'def f(x):\n    if x > 0:\n        return [x, (x+1)]\n',
    "newlines":            'a\n\n\nb\n',
    "emoji":               '😀🚀🇺🇸',
    "digits":              '1234567890 42 3.14159',
    "mixed":               'Café 2026 — naïve über 50 Länder, 日本 and Россия',
    "chat_specials":       '<|turn>user\nhi<turn|>\n<|tool_response>response:name{value:ok}<tool_response|>',
    "spaces_edge":         '  leading and trailing  ',
    "tab":                 'a\tb\t\tc',
    "long_line":           'xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx',
    "crlf":                'a\r\nb\r\n\r\nc',
    "nbsp":                '\xa0non-breaking\xa0space',
    "combining":           'é́ combining',
    "control":             '\x00\x01\x7f control',
    "cjk":                 '你好，世界',
    "arabic":              'مرحبا',
    "special_in_text":     'literal <|tool> and <|tool_call> markers',
    "five_newlines":       '\n\n\n\n\n',
    "many_newlines":       '\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n',
    "cr_alone":            '\r',
    "ls_ps":               '\u2028\u2029',
    "vt_ff_esc":           '\x0b\x0c\x1b',
    "nel":                 '\x85',
    "ligatures":           'ﬁ ﬀ ﬃ',
    "combining3":          'á̂̃',
    "zwj_family":          '👨\u200d👩\u200d👧',
    "tag_flag":            '🏴🇦🇧🇿',
    "tool_response_pipe":  '<|tool_response|>',
    "turn_pipe":           '<|turn>|<turn|>',
    "one_space":           ' ',
    "two_spaces":          '  ',
    "three_spaces":        'Hello   world',
    "tabs3":               '\t\t\t',
    "space_newline_mix":   '  \n  \n  ',
    "nuls":                '\x00\x00\x00',
    "unassigned":          'a\u0378b\ufdd0c',
    "private_use":         '\ue000\uf8ff',
    "ideo_space":          '\u3000中文\u3000',
    "rtl_mix":             'abcمرحباdef',
    "long_cjk":            '中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中中',
    "emoji_run":           '😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀😀',
    "code_block":          'def f(x):\n    if x > 0:\n        return [i for i in range(x)]  # ok\n\n\n',
    "tool_markup":         '<|tool|>name<tool|><|tool_call|>arg<tool_call|>body<|tool_response|>',
    "think_tag":           '<|think|>hidden<|channel|>channel<channel|>',
}

GEMMA4_IDS = {                       # parse_special=True, add_special=False
    "empty":               [],
    "german":              [9322, 236959, 16756, 236764, 80176, 2192, 112880, 236743, 236770, 236778, 236764, 48885, 5732, 236761],
    "english":             [818, 3823, 8864, 37423, 38167, 1024, 506, 31770, 4799, 236761],
    "code":                _rle((2063, 1), (517, 1), (236769, 1), (236781, 1), (1473, 1), (107, 1), (140, 1), (584, 1), (1123, 1), (1890, 1), (236743, 1), (236771, 1), (236787, 1), (107, 1), (144, 1), (2060, 1), (870, 1), (236781, 1), (236764, 1), (568, 1), (236781, 1), (236862, 1), (236770, 1), (7066, 1), (107, 1)),
    "newlines":            [236746, 109, 236763, 107],
    "emoji":               [242398, 242015, 243721, 243912],
    "digits":              _rle((236770, 1), (236778, 1), (236800, 1), (236812, 1), (236810, 1), (236825, 1), (236832, 1), (236828, 1), (236819, 1), (236771, 1), (236743, 1), (236812, 1), (236778, 1), (236743, 1), (236800, 1), (236761, 1), (236770, 1), (236812, 1), (236770, 1), (236810, 1), (236819, 1)),
    "mixed":               _rle((160319, 1), (236859, 1), (236743, 1), (236778, 1), (236771, 1), (236778, 1), (236825, 1), (2192, 1), (120362, 1), (8046, 1), (236743, 1), (236810, 1), (236771, 1), (160463, 1), (236764, 1), (33375, 1), (532, 1), (61346, 1)),
    "chat_specials":       _rle((105, 1), (2364, 1), (107, 1), (2202, 1), (106, 1), (107, 1), (50, 1), (6275, 1), (236787, 1), (1201, 1), (236782, 1), (2394, 1), (236787, 1), (680, 1), (236783, 1), (51, 1)),
    "spaces_edge":         [138, 26016, 532, 45330, 138],
    "tab":                 [236746, 255968, 236763, 255969, 236755],
    "long_line":           _rle((130987, 625)),
    "crlf":                [236746, 251, 107, 236763, 251, 107, 251, 107, 236755],
    "nbsp":                [432, 398, 9181, 236772, 28384, 432, 398, 5780],
    "combining":           [236744, 238288, 238288, 26614],
    "control":             [238, 249732, 251541, 2256],
    "cjk":                 [144626, 236900, 12811],
    "arabic":              [236873, 150345],
    "special_in_text":     [82951, 236743, 46, 532, 236743, 48, 26401],
    "five_newlines":       [111],
    "many_newlines":       [137, 115],
    "cr_alone":            [251],
    "ls_ps":               [464, 366, 406, 464, 366, 407],
    "vt_ff_esc":           [249, 250, 239473],
    "nel":                 [432, 371],
    "ligatures":           [240811, 236743, 244485, 236743, 247291],
    "combining3":          [236746, 238288, 242238, 240810],
    "zwj_family":          [243874, 237243, 243767, 237243, 244814],
    "tag_flag":            [247292, 243744, 243694, 246679],
    "tool_response_pipe":  [236820, 236909, 13205, 236779, 6275, 111038],
    "turn_pipe":           [105, 236909, 106],
    "one_space":           [236743],
    "two_spaces":          [138],
    "three_spaces":        [9259, 139, 12392],
    "tabs3":               [255970],
    "space_newline_mix":   [138, 107, 138, 107, 138],
    "nuls":                [238, 238, 238],
    "unassigned":          [236746, 443, 422, 236763, 477, 421, 382, 236755],
    "private_use":         [245863, 247245],
    "ideo_space":          [465, 366, 366, 55041, 465, 366, 366],
    "rtl_mix":             [28180, 236873, 150345, 2063],
    "long_cjk":            _rle((237103, 3000)),
    "emoji_run":           _rle((242398, 50)),
    "code_block":          _rle((2063, 1), (517, 1), (236769, 1), (236781, 1), (1473, 1), (107, 1), (140, 1), (584, 1), (1123, 1), (1890, 1), (236743, 1), (236771, 1), (236787, 1), (107, 1), (144, 1), (2060, 1), (870, 1), (236747, 1), (573, 1), (858, 1), (528, 1), (2644, 1), (236769, 1), (236781, 1), (7066, 1), (138, 1), (236865, 1), (7546, 1), (109, 1)),
    "tool_markup":         _rle((236820, 1), (236909, 1), (13205, 1), (111038, 1), (1201, 1), (47, 1), (236820, 1), (236909, 1), (13205, 1), (236779, 1), (6639, 1), (111038, 1), (1187, 1), (49, 1), (3063, 1), (236820, 1), (236909, 1), (13205, 1), (236779, 1), (6275, 1), (111038, 1)),
    "think_tag":           [98, 13333, 236820, 236909, 12027, 111038, 12027, 101],
}

GEMMA4_IDS_PLAIN = {                 # parse_special=False: what is left between the specials
    "chat_specials":       _rle((236820, 1), (236909, 1), (887, 1), (236813, 1), (2364, 1), (107, 1), (2202, 1), (236820, 1), (887, 1), (111038, 1), (107, 1), (236820, 1), (236909, 1), (13205, 1), (236779, 1), (6275, 1), (236813, 1), (6275, 1), (236787, 1), (1201, 1), (236782, 1), (2394, 1), (236787, 1), (680, 1), (236783, 1), (51, 1)),
    "special_in_text":     [82951, 655, 236909, 13205, 236813, 532, 236743, 48, 26401],
    "tool_markup":         _rle((236820, 1), (236909, 1), (13205, 1), (111038, 1), (1201, 1), (236820, 1), (13205, 1), (236909, 1), (1798, 1), (236909, 1), (13205, 1), (236779, 1), (6639, 1), (111038, 1), (1187, 1), (49, 1), (3063, 1), (236820, 1), (236909, 1), (13205, 1), (236779, 1), (6275, 1), (111038, 1)),
    "think_tag":           [236820, 236909, 36345, 111038, 13333, 236820, 236909, 12027, 111038, 12027, 101],
    "tool_response_pipe":  [236820, 236909, 13205, 236779, 6275, 111038],
    "turn_pipe":           [236820, 236909, 887, 236813, 71303, 887, 111038],
    "five_newlines":       [111],
    "cr_alone":            [251],
    "tabs3":               [255970],
}


class Gemma4(unittest.TestCase):
    """The `gemma4` pre-tokenizer: SPM-style BPE over raw UTF-8, no byte-level alphabet.

    The expected ids are llama.cpp's own answers (the vendored engine serving the Gemma GGUF, POST /tokenize);
    this file matches all 46 of them, and the round-trip `decode(encode(s)) == s` holds for every text here.
    """

    @classmethod
    def setUpClass(cls):
        cls.path = gemma4_gguf()
        if cls.path is None:
            raise unittest.SkipTest("no Gemma 4 GGUF ($STRATA_GEMMA4_GGUF)")
        cls.tk = ST.Tokenizer.from_gguf(cls.path)

    def test_the_pre_tokenizer_is_derived_from_the_model_name(self):
        # the GGUF carries no `tokenizer.ggml.pre` at all (llama-vocab.cpp L2149 names it after the model)
        self.assertEqual(self.tk.pre, "gemma4")
        self.assertTrue(self.tk.spm_bpe)
        self.assertTrue(self.tk.add_bos)                        # forced for Gemma4 (llama-vocab.cpp L2648-2652)
        self.assertEqual(len(self.tk.byte_fallback_ids), 256)   # <0x00> .. <0xFF>
        self.assertEqual(self.tk.ids["\u2581"], 236743)
        self.assertNotIn(" ", self.tk.ids)                      # no token holds a real space - the normalizer does

    def test_the_oracle_vectors_parse_special(self):
        for name, text in GEMMA4_TEXTS.items():
            self.assertEqual(self.tk.encode(text, parse_special=True), GEMMA4_IDS[name], name)

    def test_the_oracle_vectors_without_parse_special(self):
        for name, ids in GEMMA4_IDS_PLAIN.items():
            self.assertEqual(self.tk.encode(GEMMA4_TEXTS[name], parse_special=False), ids, name)

    def test_tool_response_is_a_stop_token_even_without_parse_special(self):
        # `<|tool>`, `<tool|>`, `<|think|>`, `<|turn>` and `<turn|>` are CONTROL (type 3) in this GGUF and are left
        # as text when parse_special is off.  `<|tool_response>` is USER_DEFINED (type 4) - but llama.cpp's
        # end-of-generation list (llama-vocab.cpp L2904-2906) ORs CONTROL into it (L2917, with the load warning
        # "control-looking token: 50 ... will be overridden"), so it behaves like them.  `<|tool_call>` and
        # `<tool_response|>` are not on that list and keep their own behaviour.
        self.assertEqual(self.tk.encode("<|tool_response>", parse_special=True), [50])
        self.assertEqual(self.tk.encode("<|tool_response>", parse_special=False),
                         [236820, 236909, 13205, 236779, 6275, 236813])
        self.assertEqual(self.tk.encode("<|tool_call>", parse_special=False), [48])
        self.assertEqual(self.tk.encode("<tool_response|>", parse_special=False), [51])

    def test_only_newlines_split_the_text(self):
        self.assertEqual(self.tk._split("a\n\nb, c (d)"), ["a", "\n\n", "b, c (d)"])
        self.assertEqual(self.tk.encode("\n" * 5), [111])           # one token, not five merges
        self.assertEqual(self.tk.encode("\n" * 40), [137, 115])     # 31 + 9: the vocabulary's runs stop at 31

    def test_a_missing_character_costs_its_utf8_bytes(self):
        self.assertEqual(self.tk.encode("\r"), [251])               # <0x0D>: '\r' is no token of this vocabulary
        self.assertEqual(self.tk.encode("\x00"), [238])             # <0x00>
        self.assertEqual(self.tk.tokens[251], "<0x0D>")
        self.assertEqual(self.tk.decode([251]), "\r")

    def test_spaces_are_escaped_and_two_of_them_are_one_token(self):
        self.assertEqual(self.tk.encode(" "), [236743])              # '\u2581'
        self.assertEqual(self.tk.encode("  "), [138])               # '\u2581\u2581'
        self.assertEqual(self.tk.encode("a \u2581 b"), self.tk.encode("a   b"))   # llama.cpp is lossy here too

    def test_round_trip(self):
        for name, text in GEMMA4_TEXTS.items():
            self.assertEqual(self.tk.decode(self.tk.encode(text, parse_special=True)), text, name)

    def test_extract_writes_and_reads_back_the_newline_merges(self):
        # 465 merge rules of this model name a run of newlines: merges.txt can only hold them escaped
        with tempfile.TemporaryDirectory() as d:
            cfg = ST.extract(self.path, d)
            self.assertEqual(cfg["pre"], "gemma4")
            self.assertTrue(cfg["merges_escaped"])
            t = Path(d) / "tokenizer"
            lines = (t / "merges.txt").read_text(encoding="utf-8").split("\n")
            self.assertEqual(len(lines), cfg["n_merges"])
            vocab = json.loads((t / "vocab.json").read_text(encoding="utf-8"))
            tokens = [None] * len(vocab)
            for s, i in vocab.items():
                tokens[i] = s
            back = ST.Tokenizer(tokens, lines, json.loads((t / "token_type.json").read_text()), "gemma4",
                                merges_escaped=True)
            self.assertEqual(back.ranks, self.tk.ranks)
            for name, text in GEMMA4_TEXTS.items():
                self.assertEqual(back.encode(text, parse_special=True), GEMMA4_IDS[name], name)

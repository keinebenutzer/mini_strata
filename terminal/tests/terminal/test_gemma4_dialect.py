"""Welle 7a: the Gemma 4 frontend dialect (serve/gemma4_dialect.py) and its parser.

CPU-only: no engine, no card.  Covers the three findings of welle-6:
markers (`<turn|>`, `<channel|>`, thought channel) never reach `content`; the thought channel becomes
`reasoning` events (the q36 `reasoning_content` form); the wrap-up closes an open channel; a BPE text that
merely spells a marker cannot flip the state machine (the #6675 rule from serve/inkling_dialect.py).
"""
from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent                       # terminal/
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from serve import gemma4_dialect as gd          # noqa: E402
from serve import toolformat                    # noqa: E402
from serve.frontend import Gemma4OutputParser, parser_for_template  # noqa: E402

TEMPLATE = ROOT.parent / "docs" / "gemma4" / "tokenizer_pack" / "tokenizer" / "chat_template.jinja"


def kinds(events):
    return [(e.kind, e.text) for e in events]


class TemplateForm(unittest.TestCase):
    def test_template_is_gemma4(self):
        self.assertEqual(toolformat.tool_format(TEMPLATE.read_text(encoding="utf-8")), "gemma4")

    def test_parser_choice(self):
        self.assertIs(parser_for_template(TEMPLATE.read_text(encoding="utf-8")), Gemma4OutputParser)

    def test_other_forms_keep_their_parser(self):
        # the gemma4 rule must not swallow the shipped Qwen form or a template without tools
        qwen = '{% if tools %}<tool_call><function={{ name }}>{% endif %}<parameter="x">'
        self.assertEqual(toolformat.tool_format(qwen), "xml")
        self.assertEqual(toolformat.tool_format("hello world"), "none")


class DialectTokens(unittest.TestCase):
    def test_thought_channel_streams_as_reasoning(self):
        d = gd.Gemma4Dialect()
        out = []
        out += d.feed_token("<|channel>", is_special=True)
        self.assertTrue(d.reasoning_now)
        out += d.feed_token("thought\n", is_special=False)
        out += d.feed_token("Die Frage ist einfach.", is_special=False)
        out += d.feed_token("<channel|>", is_special=True)
        self.assertFalse(d.reasoning_now)
        out += d.feed_token("Paris.", is_special=False)
        out += d.feed_token("<turn|>", is_special=True)
        self.assertEqual([(k, t) for k, t in out],
                         [("reasoning", "thought\n"),
                          ("reasoning", "Die Frage ist einfach."),
                          ("content", "Paris.")])
        self.assertEqual(d.turns_closed, 1)

    def test_markers_never_appear_in_chunks(self):
        d = gd.Gemma4Dialect()
        chunks = (d.feed_token("<|channel>", is_special=True)
                  + d.feed_token("thought\nstill\n", is_special=False)
                  + d.feed_token("<channel|>", is_special=True)
                  + d.feed_token("Antwort<turn|>", is_special=False))  # spelled as plain text: stays text
        text = "".join(t for _, t in chunks)
        self.assertIn("Antwort<turn|>", text)          # plain-text spelling is content, not a transition
        self.assertNotIn("<|channel>", text)
        self.assertNotIn("<channel|>", text)

    def test_unknown_special_token_is_dropped(self):
        d = gd.Gemma4Dialect()
        out = d.feed_token("a", is_special=False) + d.feed_token("<|image|>", is_special=False)
        # as a REAL special token it must not leak:
        out2 = d.feed_token("<|image|>", is_special=True) + d.feed_token("b", is_special=False)
        self.assertEqual([t for _, t in out2], ["b"])

    def test_tool_call_body_passes_without_markers(self):
        d = gd.Gemma4Dialect()
        out = (d.feed_token("<|tool_call>", is_special=True)
               + d.feed_token('call:get_weather{city:"Paris"}', is_special=False)
               + d.feed_token("<tool_call|>", is_special=True))
        self.assertEqual([(k, t) for k, t in out], [("content", 'call:get_weather{city:"Paris"}')])

    def test_turn_open_closes_an_open_channel(self):
        d = gd.Gemma4Dialect()
        out = (d.feed_token("<|channel>", is_special=True)
               + d.feed_token("thought\nhalf a thought", is_special=False)
               + d.feed_token("<|turn>", is_special=True)
               + d.feed_token("next", is_special=False))
        self.assertEqual([(k, t) for k, t in out],
                         [("reasoning", "thought\n"), ("reasoning", "half a thought"), ("content", "next")])


class DialectTextMode(unittest.TestCase):
    """wrap-up and retry paths feed detokenized text (serve/server.py:6402): tags must be found across pieces."""

    def test_tags_split_across_pieces(self):
        d = gd.Gemma4Dialect()
        out = d.feed_channels("<|chan")
        self.assertFalse(d.clean)                       # half a tag held back
        out += d.feed_channels("nel>thought\nDenk<channel|>Antwort")
        self.assertTrue(d.clean)
        self.assertEqual([(k, t) for k, t in out],
                         [("reasoning", "thought\n"), ("reasoning", "Denk"), ("content", "Antwort")])

    def test_wrap_up_closes_an_open_thought(self):
        d = gd.Gemma4Dialect()
        d.feed_channels("<|channel>thought\nlong thinking ...")
        self.assertTrue(d.reasoning_now)
        out = d.feed_channels(gd.REASONING_WRAP_UP)
        self.assertFalse(d.reasoning_now)
        out += d.feed_channels("Die Antwort.")
        self.assertEqual([t for k, t in out if k == "content"], ["Die Antwort."])

    def test_final_flushes_held_tail_as_literal(self):
        d = gd.Gemma4Dialect()
        out = d.feed_channels("text with a stray <|tur", final=True)
        self.assertEqual([t for _, t in out], ["text with a stray <|tur"])

    def test_finish_closes_open_channel_head(self):
        d = gd.Gemma4Dialect()
        out = d.feed_channels("<|channel>unknown")
        out += d.feed_channels("", final=True)
        self.assertEqual([(k, t) for k, t in out], [("reasoning", "unknown")])


class ParserEvents(unittest.TestCase):
    def test_events_reasoning_and_content(self):
        p = Gemma4OutputParser(thinking=False, tools=None, stream_tools=True)
        ev = (p.feed_token("<|channel>", is_special=True)
              + p.feed_token("thought\n", is_special=False)
              + p.feed_token("Ich denke.", is_special=False)
              + p.feed_token("<channel|>", is_special=True)
              + p.feed_token("Paris ist die Antwort.", is_special=False))
        kinds_seen = [e.kind for e in ev]
        self.assertIn("reasoning", kinds_seen)
        content = "".join(e.text for e in ev if e.kind == "content")
        self.assertEqual(content, "Paris ist die Antwort.")
        reasoning = "".join(e.text for e in ev if e.kind == "reasoning")
        self.assertIn("Ich denke.", reasoning)
        self.assertNotIn("<", reasoning)

    def test_wrap_up_constants(self):
        p = Gemma4OutputParser()
        self.assertEqual(p.wrap_up, "\n<channel|>")
        self.assertEqual(p.wrap_up_short, "<channel|>")


class PackIds(unittest.TestCase):
    def test_special_ids_cover_the_pack_markers(self):
        pack = ROOT.parent / "docs" / "gemma4" / "tokenizer_pack" / "tokenizer"
        types = json.loads((pack / "token_type.json").read_text())
        vocab = json.loads((pack / "vocab.json").read_text())
        toks = [None] * len(vocab)
        for t, i in vocab.items():
            toks[i] = t
        ids = gd.special_ids(types, toks)
        self.assertIn(vocab["<turn|>"], ids)
        self.assertIn(vocab["<channel|>"], ids)
        self.assertIn(vocab["<|tool_call>"], ids)
        self.assertIn(vocab["<eos>"], ids)
        self.assertNotIn(vocab["Paris"] if "Paris" in vocab else 5, ids)

    def test_end_ids_single_token(self):
        class Tok:
            def encode(self, text, parse_special=True):
                return [106] if text == "<turn|>" else [60, 116]
        self.assertEqual(gd.end_ids(Tok()), {106})

        class NoTag:
            def encode(self, text, parse_special=True):
                return [60, 116, 117, 114, 110, 124, 62]
        self.assertEqual(gd.end_ids(NoTag()), set())


if __name__ == "__main__":
    unittest.main(verbosity=2)

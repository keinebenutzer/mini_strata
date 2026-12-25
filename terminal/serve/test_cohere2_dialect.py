"""North-Mini-Code's channel spelling (serve/cohere2_dialect.py): pure text in, typed chunks out.

Why this file exists: the 0.2.38 delivery cycle failed northmini with "smoke answer empty" while the owner's direct
llama-server run (`--jinja`, 40 t/s) answered.  The receipt shows the answer WAS generated — inside `reasoning_content`,
behind the pack's own markers:  reasoning_tokens=187, completion=187, content=''.  serve closes thinking on `</think>`,
which this family never writes; it closes on `<|END_THINKING|>`.  No engine, no server here.
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

TERMINAL = Path(__file__).resolve().parents[1]
if str(TERMINAL) not in sys.path:
    sys.path.insert(0, str(TERMINAL))

from serve import cohere2_dialect as D


def run(chunks, final=True):
    """Feed a list of deltas through the dialect; returns (reasoning_text, content_text)."""
    d = D.Cohere2Dialect()
    reasoning, content = [], []
    for c in chunks:
        for kind, text in d.feed_events(c):
            if kind == "reasoning":
                reasoning.append(text)
            elif kind in ("content", "literal"):
                content.append(text)
    if final:
        for kind, text in d.feed_events("", final=True):
            if kind == "reasoning":
                reasoning.append(text)
            elif kind in ("content", "literal"):
                content.append(text)
    return "".join(reasoning), "".join(content), d


class TheMeasuredFailure(unittest.TestCase):
    def test_the_answer_after_the_cohere_close_is_content_not_reasoning(self):
        # the 11:28 receipt, verbatim shape: thinking, then the pack's own close + text opener, then the answer
        reasoning, content, d = run([
            "The user asks about a riddle. No policy issues.",
            "<|END_THINKING|><|START_TEXT|>Die Aussage „Alle außer 9 sterben“ bedeutet, dass 9 Schafe überleben.",
            "<|END_TEXT|><|END_OF_TURN_TOKEN|>",
        ])
        self.assertEqual(reasoning, "The user asks about a riddle. No policy issues.")
        self.assertIn("9 Schafe überleben", content)
        self.assertNotIn("<|END_THINKING|>", content)
        self.assertNotIn("<|START_TEXT|>", content)
        self.assertEqual(d.state, "done")

    def test_a_marker_split_across_deltas_still_closes_the_block(self):
        reasoning, content, _ = run(["denke", "<|END_THINKI", "NG|><|START_TE", "XT|>Antwort", "<|END_TEXT|>"])
        self.assertEqual(reasoning, "denke")
        self.assertEqual(content, "Antwort")

    def test_prose_without_a_text_opener_is_still_content(self):
        reasoning, content, _ = run(["denke<|END_THINKING|>einfach weitergeredet"])
        self.assertEqual(reasoning, "denke")
        self.assertEqual(content, "einfach weitergeredet")

    def test_nothing_leaks_after_the_turn_end(self):
        reasoning, content, d = run(["denke<|END_THINKING|><|START_TEXT|>antwort<|END_TEXT|><|END_OF_TURN_TOKEN|>phantom"])
        self.assertEqual(reasoning, "denke")
        self.assertEqual(content, "antwort")
        self.assertEqual(d.state, "done")


class ToolCalls(unittest.TestCase):
    def test_the_parameters_key_of_the_packs_template_is_read(self):
        # the template and the wrapper both spell the arguments `parameters`; an earlier
        # _translate invented `tool_input`, never matched, and every call went out with {}
        d = D.Cohere2Dialect(tools=[{"name": "weather"}])
        out = d.feed_events(D.ACTION_OPEN + '[{"tool_call_id": "0", "tool_name": "weather", '
                            '"parameters": {"city": "Hamburg"}}]' + D.ACTION_CLOSE)
        text = "".join(t for k, t in out if k == "content")
        self.assertIn("<function=weather>", text)
        self.assertIn('"city": "Hamburg"', text)

    def test_an_action_block_becomes_the_parsers_xml_call(self):
        d = D.Cohere2Dialect(tools=[{"name": "lookup"}])
        out = []
        for delta in ("denke<|END_THINKING|><|START_ACTION|>[{\"tool_name\": \"lookup\", \"tool_input\": {\"q\": \"x\"}}]",
                      "<|END_ACTION|>"):
            out += d.feed_events(delta)
        text = "".join(t for k, t in out if k in ("content", "literal"))
        self.assertIn("<tool_call>", text)
        self.assertIn("<function=lookup>", text)
        self.assertIn('{"q": "x"}', text)
        self.assertNotIn("<|START_ACTION|>", text)

    def test_a_half_written_call_is_held_until_the_close(self):
        d = D.Cohere2Dialect()
        out = d.feed_events("<|END_THINKING|><|START_ACTION|>[{\"tool_name\": \"a\"")
        self.assertEqual("".join(t for k, t in out if k in ("content", "literal")), "")
        out = d.feed_events(", \"tool_input\": {}}]<|END_ACTION|>")
        text = "".join(t for k, t in out if k in ("content", "literal"))
        self.assertIn("<function=a>", text)

    def test_an_unparseable_action_body_is_passed_through_as_literal_text(self):
        d = D.Cohere2Dialect()
        out = d.feed_events("<|END_THINKING|><|START_ACTION|>kein json<|END_ACTION|>")
        kinds = [k for k, _ in out]
        self.assertIn("literal", kinds)                       # never fed to the tool-call parser
        self.assertIn("kein json", "".join(t for k, t in out if k == "literal"))


class TheRedundantOpener(unittest.TestCase):
    """The rendered prompt already opened the thinking, and the wrapper re-states the channel
    with its own START_THINKING marker token (24.12 chat path). In the think state that opener
    is an echo: consume it as a boundary - as text it landed in reasoning_content, the client
    read '<|START_THINKING|>The user asks...' as the thinking, and restoring such a thinking
    into the next prompt doubled the marker and made the model drift."""

    def test_an_opener_at_the_start_of_the_thinking_is_consumed(self):
        r, c, d = run([D.THINK_OPEN + "The user asks a simple multiplication",
                       D.THINK_CLOSE + D.TEXT_OPEN + "17 x 23 = 391." + D.TEXT_CLOSE])
        self.assertEqual(r, "The user asks a simple multiplication")
        self.assertEqual(c, "17 x 23 = 391.")

    def test_an_opener_echoed_mid_thought_is_consumed_and_a_partial_one_is_held(self):
        r, c, d = run(["first thought", D.THINK_OPEN, "second thought",
                       D.THINK_CLOSE + D.TEXT_OPEN + "answer"])
        self.assertEqual(r, "first thoughtsecond thought")
        self.assertEqual(c, "answer")
        r2, c2, d2 = run(["thought <|START_THI"], final=False)   # split across deltas: held, not text
        self.assertEqual(r2, "thought ")
        r3, c3, _ = run(["thought <|START_THI", "NKING|>more"])
        self.assertEqual(r3, "thought more")


class BudgetClose(unittest.TestCase):
    def test_the_family_closes_thinking_with_its_own_marker(self):
        self.assertEqual(D.WRAP_UP_CLOSE, "<|END_THINKING|>")
        self.assertNotEqual(D.WRAP_UP_CLOSE, "</think>")       # serve's default: what silently broke northmini


class TheWiring(unittest.TestCase):
    """The pack's template carries both channel markers (verified in the pack's chat_template.jinja: `<|START_ACTION|>`
    in the tool-call section, `<|START_THINKING|>` in the generation prompt) — that is what selects this parser."""

    COHERE2_TEMPLATE = ('{{ tools | tojson }} … tool calls as <|START_ACTION|>[{"tool_name": "F", '
                        '"tool_input": {}}]<|END_ACTION|> … <|START_OF_TURN_TOKEN|><|CHATBOT_TOKEN|>'
                        '<|START_THINKING|>')

    def test_the_cohere_template_selects_the_cohere2_parser(self):
        from serve import frontend, toolformat
        self.assertEqual(toolformat.tool_format(self.COHERE2_TEMPLATE), "cohere2")
        self.assertIs(frontend.parser_for_template(self.COHERE2_TEMPLATE), frontend.Cohere2OutputParser)

    def test_other_families_are_not_grabbed_by_the_new_form(self):
        from serve import toolformat
        # a Qwen-style template: tools rendered as JSON, no Cohere channels
        self.assertIn(toolformat.tool_format('{{ tools | tojson }} and <tool_call><function=F>'), ("json", "xml"))
        # thinking markers alone are not enough — both Cohere channel markers must be present
        self.assertNotEqual(toolformat.tool_format("<|START_THINKING|>nur denken<|END_THINKING|>"), "cohere2")

    def test_the_services_think_end_follows_the_family(self):
        # server.py applies `family_think_end` to svc.think_end: the budget wrap-up and a forced close must append the
        # marker this family writes, not `</think>`
        from serve import cohere2_dialect, frontend
        self.assertEqual(frontend.Cohere2OutputParser.family_think_end, cohere2_dialect.THINK_CLOSE)


class ThroughTheParser(unittest.TestCase):
    def test_the_measured_stream_yields_an_answer_in_content(self):
        from serve import frontend
        p = frontend.Cohere2OutputParser(thinking=True)
        reasoning, content = [], []
        for delta in ("Überlegung: die Frage ist ein Rätsel.",
                      "<|END_THINKING|><|START_TEXT|>Neun Schafe überleben.<|END_TEXT|><|END_OF_TURN_TOKEN|>"):
            for ev in p.feed(delta):
                (reasoning if ev.kind == "reasoning" else content).append(ev.text)
        for ev in p.finish("stop"):
            (reasoning if ev.kind == "reasoning" else content).append(ev.text)
        self.assertIn("Rätsel", "".join(reasoning))
        self.assertIn("Neun Schafe überleben", "".join(content))     # the 0.2.38 cycle: this was ''
        self.assertNotIn("<|START_TEXT|>", "".join(content))


if __name__ == "__main__":
    unittest.main()

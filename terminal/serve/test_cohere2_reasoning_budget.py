"""reasoning_budget_tokens is enforced on North-Mini-Code's thinking (a 4 GB card run, 24.12.2026: "thinking: 20049 of budget 256").

The budget loop counts with the parser's `reasoning_now` (the dialect's channel, not the base parser's state) and closes the
thinking at a CLEAN point.  Cohere2OutputParser.clean demanded `state in ("between", "text")` - never true while the model
thinks (`state == "think"`), so the wrap-up could never fire and the thinking ran past any budget.  Inkling learned this in
#6734 ("thinking: 7953 of budget 4000"): clean must allow the think channel itself, everything held back is already covered
by the base parser's clean and the dialect's buffer.

    python -m pytest serve/test_cohere2_reasoning_budget.py
"""
from __future__ import annotations

import sys
import threading
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from serve import cohere2_dialect  # noqa: E402
from serve.frontend import ChatTemplate, Cohere2OutputParser  # noqa: E402
from serve.server import ByteTokenizer, Service  # noqa: E402

TEMPLATE = ROOT / "tests" / "data" / "northmini" / "chat_template.jinja"


class NorthTokenizer(ByteTokenizer):
    SPECIALS = [cohere2_dialect.THINK_OPEN, cohere2_dialect.THINK_CLOSE,
                cohere2_dialect.TEXT_OPEN, cohere2_dialect.TEXT_CLOSE,
                cohere2_dialect.ACTION_OPEN, cohere2_dialect.ACTION_CLOSE,
                cohere2_dialect.STEP_END, cohere2_dialect.TURN_END]
    # the real pack names its EOS in special_ids, and end_token_ids() falls back to it when neither
    # <|im_end|> nor <|endoftext|> is one token (serve/server_parts/end_tokens.py, #4576)
    special_ids = {"eos": 256 + SPECIALS.index(cohere2_dialect.TURN_END)}


class ThinkingEngine:
    """Writes its (endless) thought inside `<|START_THINKING|>` unless it is asked after the server's wrap-up,
    where it answers at once: `<|START_TEXT|>ANSWER<|END_TEXT|><|END_OF_TURN_TOKEN|>`."""
    batch = 0
    can_hold = False
    can_hold_batch = False
    max_context = 65536

    def __init__(self, tok, thought, answer="The answer is 4."):
        self.tok, self.thought, self.answer = tok, thought, answer
        self.last = {}
        self.passes: list[dict] = []
        self.wrap = tok.encode(cohere2_dialect.WRAP_UP, parse_special=True)
        self.end = tok.encode(cohere2_dialect.TURN_END, parse_special=True)

    def _script(self, ids):
        if ids[-len(self.wrap):] == self.wrap:
            return (self.tok.encode(self.answer)
                    + self.tok.encode(cohere2_dialect.TEXT_CLOSE, parse_special=True) + self.end)
        return (self.tok.encode(self.thought)
                + self.tok.encode(cohere2_dialect.THINK_CLOSE, parse_special=True)
                + self.tok.encode(cohere2_dialect.TEXT_OPEN, parse_special=True)
                + self.tok.encode(self.answer)
                + self.tok.encode(cohere2_dialect.TEXT_CLOSE, parse_special=True) + self.end)

    def generate(self, ids, max_new, sampling, cancel, embeddings=None):
        out = self._script(list(ids))
        row = {"prompt": len(ids), "sent": 0, "finish": "length"}
        self.passes.append(row)
        for t in out:
            if row["sent"] >= max_new:
                break
            if cancel.is_set():
                row["finish"] = "cancel"
                return
            row["sent"] += 1
            if t in self.end:
                row["finish"] = "stop"
                self.last = dict(row)
                yield t
                return
            yield t
        self.last = dict(row)


class BudgetCase(unittest.TestCase):
    THOUGHT = "Let me think step by step about two plus two. " * 40          # 1800 bytes of thinking

    def start(self, thought=None):
        self.tok = NorthTokenizer()
        self.engine = ThinkingEngine(self.tok, self.THOUGHT if thought is None else thought)
        self.svc = Service(self.engine, self.tok, ChatTemplate(TEMPLATE))
        self.assertIs(self.svc.parser_cls, Cohere2OutputParser)

    def run_request(self, thinking=True, max_new=4000, **sampling):
        ids = self.tok.encode(cohere2_dialect.THINK_OPEN, parse_special=True)
        content, reasoning, done = "", "", None
        for kind, payload in self.svc.run(ids, thinking, [], max_new, sampling, threading.Event()):
            if kind == "event" and payload.kind == "content":
                content += payload.text or ""
            elif kind == "event" and payload.kind == "reasoning":
                reasoning += payload.text or ""
            elif kind == "done":
                done = payload
        return content, reasoning, done


class TheChatPathLeavesThinkingToTheEngine(BudgetCase):
    """READY ... chatreason: the wrapper speaks llama's own chat path, and the engine's
    --reasoning-budget closes the thinking INSIDE one completion (its chat parser names the
    thinking_end tags).  Serve's wrap-up must not fire there: it ends the completion and
    re-renders a half answer through the wrapper - the model restarts thinking (24.12 live:
    30 s stall, thinking past the budget, literal markers in the answer, the next request
    rambles to max_tokens)."""

    def test_no_wrap_up_is_injected(self):
        self.start()
        self.engine.chat_reasoning = True
        content, reasoning, done = self.run_request(reasoning_budget_tokens=60)
        self.assertEqual(len(self.engine.passes), 1)      # one completion, no wrap-up continuation
        self.assertEqual(content, "The answer is 4.")     # the engine closed thinking itself
        self.assertEqual(done["finish"], "stop")

    def test_the_budget_still_wraps_without_the_flag(self):
        self.start()                                      # same case as above, flag off
        content, reasoning, done = self.run_request(reasoning_budget_tokens=60)
        self.assertEqual(len(self.engine.passes), 2)      # the wrap-up continuation is there
        self.assertEqual(content, "The answer is 4.")


class TheParserSaysWhereItMayClose(unittest.TestCase):
    def test_clean_allows_the_think_channel(self):
        # the regression: while the model thinks, the budget must have a place to inject its wrap-up
        p = Cohere2OutputParser(thinking=True, tools=None, stream_tools=True)
        p.feed("some plain thought words")
        self.assertTrue(p.reasoning_now)
        self.assertTrue(p.clean)                       # nothing held: the wrap-up may close right here

    def test_a_half_marker_is_never_clean(self):
        p = Cohere2OutputParser(thinking=True, tools=None, stream_tools=True)
        p.feed("thinking and then <|END_THINK")        # a marker tail waits in the dialect's buffer
        self.assertTrue(p.reasoning_now)
        self.assertFalse(p.clean)


class TheBudgetCutsTheThinking(BudgetCase):
    def test_a_budget_cuts_the_thinking_and_the_model_answers(self):
        self.start()
        content, reasoning, done = self.run_request(reasoning_budget_tokens=60)
        self.assertEqual(content, "The answer is 4.")
        self.assertTrue(reasoning.startswith(self.THOUGHT[:50]))
        self.assertEqual(done["finish"], "stop")
        passes = self.engine.passes
        self.assertEqual(len(passes), 2)
        # the first pass was cut at the budget (60 thinking tokens), not run to the end of the thought
        self.assertLess(passes[0]["sent"], 90)
        self.assertGreaterEqual(done["reasoning_tokens"], 60)
        self.assertLessEqual(done["reasoning_tokens"], 60 + len(self.engine.wrap) + 8)

    def test_a_budget_larger_than_the_thought_changes_nothing(self):
        self.start(thought="short thought")
        content, _, done = self.run_request(reasoning_budget_tokens=500)
        self.assertEqual(content, "The answer is 4.")
        self.assertEqual(len(self.engine.passes), 1)


if __name__ == "__main__":
    unittest.main()

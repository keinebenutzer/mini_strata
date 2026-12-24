"""The family's OWN turn endings must stop the engine (both card runs of 24.12.2026).

North-Mini-Code ends a TEXT turn with `<|END_OF_TURN_TOKEN|>` and an ACTION turn with
`<|END_ACTION|><|END_STEP|>` - the action turn never writes the first one. Neither token is in the pack's
eog list (the GGUF warns "special_eos_id is not in special_eog_ids"), so on the raw /completion path the
engine stopped at neither: a finished answer ran 2731 junk tokens past its end (111 s, finish=length), and
after the turn-end stop shipped, the next request - an action turn - ran past n_gen 8000. serve registers
BOTH ends as stop ids AND `_model_eos_ids`, the recipe names both as `--stop` (the wrapper sends them as
`stop` + `preserved_tokens` - a stop string only matches the engine's detokenized text, and special tokens
are invisible there unless preserved), and llama.cpp ends at either (stop_type `word`). Every other family
registers its turn end (muse_kind/inkling_kind/...); cohere2 must do the same, ONE token each (#4576).

    python -m pytest serve/test_cohere2_turn_end.py
"""
from __future__ import annotations

import threading
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
import sys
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
    special_ids = {"eos": 256 + SPECIALS.index(cohere2_dialect.TURN_END)}


class RamblingEngine:
    """Thinks briefly, answers, ends the turn - and would then write `junk` more tokens IF the serve let it.
    `yielded` counts what the engine actually got to write: the serve must close the generator at the turn end."""

    batch = 0
    can_hold = False
    can_hold_batch = False
    max_context = 65536

    def __init__(self, tok, answer="The answer is 4.", junk=500):
        self.tok, self.answer, self.junk = tok, answer, junk
        self.last = {}
        self.yielded = 0

    def _script(self):
        thought = self.tok.encode("Thinking briefly. " * 8)
        return (thought
                + self.tok.encode(cohere2_dialect.THINK_CLOSE, parse_special=True)
                + self.tok.encode(cohere2_dialect.TEXT_OPEN, parse_special=True)
                + self.tok.encode(self.answer)
                + self.tok.encode(cohere2_dialect.TEXT_CLOSE, parse_special=True)
                + self.tok.encode(cohere2_dialect.TURN_END, parse_special=True)
                + self.tok.encode("x" * self.junk))

    def generate(self, ids, max_new, sampling, cancel, embeddings=None):
        row = {"prompt": len(ids), "sent": 0, "finish": "length"}
        try:
            for t in self._script():
                if row["sent"] >= max_new:
                    break
                if cancel.is_set():
                    row["finish"] = "cancel"
                    return
                row["sent"] += 1
                self.yielded += 1
                yield t
        finally:
            self.last = dict(row)


class TheTurnEndStopsTheEngine(unittest.TestCase):
    def start(self):
        self.tok = NorthTokenizer()
        self.engine = RamblingEngine(self.tok)
        self.svc = Service(self.engine, self.tok, ChatTemplate(TEMPLATE))
        self.assertIs(self.svc.parser_cls, Cohere2OutputParser)

    def run_request(self, **sampling):
        ids = self.tok.encode(cohere2_dialect.THINK_OPEN, parse_special=True)
        content, done = "", None
        for kind, payload in self.svc.run(ids, True, [], 4000, sampling, threading.Event()):
            if kind == "event" and payload.kind == "content":
                content += payload.text or ""
            elif kind == "done":
                done = payload
        return content, done

    def test_the_turn_end_token_is_a_stop_id(self):
        self.start()
        turn_end = self.tok.encode(cohere2_dialect.TURN_END, parse_special=True)
        self.assertEqual(len(turn_end), 1)
        self.assertIn(int(turn_end[0]), self.svc.stop_ids)

    def test_the_step_end_token_is_a_stop_id_too(self):
        # an ACTION turn closes with `<|END_ACTION|><|END_STEP|>` and NEVER writes the turn-end token
        # (the pack's own template spelling, cohere2_dialect docstring) - a stop list that only knows
        # TURN_END can never stop one: the card's second request of 24.12. ran to n_gen 8000+ this way
        self.start()
        step_end = self.tok.encode(cohere2_dialect.STEP_END, parse_special=True)
        self.assertEqual(len(step_end), 1)
        self.assertIn(int(step_end[0]), self.svc.stop_ids)

    def test_an_action_turn_stops_at_the_step_end(self):
        self.tok = NorthTokenizer()
        thought = self.tok.encode("Planning. " * 8)
        script = (thought
                  + self.tok.encode(cohere2_dialect.THINK_CLOSE, parse_special=True)
                  + self.tok.encode(cohere2_dialect.ACTION_OPEN, parse_special=True)
                  + self.tok.encode('[{"search": {"q": "x"}}]')
                  + self.tok.encode(cohere2_dialect.ACTION_CLOSE, parse_special=True)
                  + self.tok.encode(cohere2_dialect.STEP_END, parse_special=True)
                  + self.tok.encode("x" * 500))

        class ActionEngine(RamblingEngine):
            def _script(self_inner):
                return script

        engine = ActionEngine(self.tok)
        svc = Service(engine, self.tok, ChatTemplate(TEMPLATE))
        ids = self.tok.encode(cohere2_dialect.THINK_OPEN, parse_special=True)
        done = None
        for kind, payload in svc.run(ids, True, [{"name": "search"}], 4000, {}, threading.Event()):
            if kind == "done":
                done = payload
        self.assertEqual(done["finish"], "stop")
        step_end = self.tok.encode(cohere2_dialect.STEP_END, parse_special=True)[0]
        self.assertEqual(engine.yielded, script.index(step_end) + 1)

    def test_the_engine_stops_at_the_turn_end(self):
        self.start()
        content, done = self.run_request(max_tokens=4000)
        self.assertEqual(content, "The answer is 4.")
        self.assertEqual(done["finish"], "stop")
        # serve must consume EXACTLY through the turn-end token: the byte-level thought (8 x 18 bytes),
        # the channel markers, the answer and the turn end - not one of the 500 junk tokens the engine
        # would otherwise write (the 4 GB card's run of 24.12.2026 drained 2731 of them).
        script = self.engine._script()
        turn_end = self.tok.encode(cohere2_dialect.TURN_END, parse_special=True)[0]
        self.assertEqual(self.engine.yielded, script.index(turn_end) + 1)


if __name__ == "__main__":
    unittest.main()

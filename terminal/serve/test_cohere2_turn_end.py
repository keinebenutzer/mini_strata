"""The family's own turn-end marker must stop the ENGINE (the 4 GB card run of 24.12.2026).

North-Mini-Code answered correctly and wrote `<|END_OF_TURN_TOKEN|>` after ~1474 tokens; serve's token cut
exists (end_token_ids falls back to the tokenizer's named eos, 255001) and marked the reply done - but the
wrapper speaks raw /completion and llama.cpp's GGUF warns "special_eos_id is not in special_eog_ids", so the
engine kept generating: 2731 more tokens, and serve can only DRAIN them (the wrapper names no STOP flag) -
111 s of GPU work for a finished reply, done line "1474 tokens in 111 s (13.3 tok/s), finish=length".
Two layers must name the marker: serve registers it as a stop id AND `_model_eos_ids` (the cut the batch
paths read), and the recipe names `--stop` so the wrapper puts it into every /completion request and llama.cpp
ends there (stop_type `match`).  Every other family registers its turn end (muse_kind/inkling_kind/...);
cohere2 must do the same, at the token level, ONE token only (#4576).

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

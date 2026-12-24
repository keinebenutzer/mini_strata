"""North-Mini-Code's channel spelling (Cohere's chat format as the pack's own chat template writes it).

The pack's template ends the generation prompt INSIDE the thinking block
(`chat_template.jinja`, last line):

    ...<|START_OF_TURN_TOKEN|><|CHATBOT_TOKEN|><|START_THINKING|>

so the reply starts as reasoning, and the model itself switches the channels:

    reasoning...<|END_THINKING|><|START_TEXT|>answer<|END_TEXT|><|END_OF_TURN_TOKEN|>
    reasoning...<|END_THINKING|><|START_ACTION|>[{"tool_name": "F", "tool_input": {...}}]<|END_ACTION|><|END_OF_TURN_TOKEN|>

(The action line ends with the TURN end, template line 241.  Cohere's North DOCS spell it `<|END_STEP|>`, but that token is
NOT in this pack's vocab - `STEP_END` below stays watched as a courtesy in case a model writes it as literal text, and it
must NEVER be named as an engine stop: encoding it yields five text tokens and serve refuses to start (measured 24.12.2026).)

serve's default parser closes thinking on `</think>` (frontend.THINK_END), which this family never writes: without this
dialect the whole reply — the answer included — lands in `reasoning_content` and `content` stays empty (measured on the
0.2.38 delivery cycle: reasoning_tokens 187, answer 0 chars, finish=length, while the owner's direct llama-server run
with `--jinja` answers at 40 t/s).  The markers are the template's own, not invented here.

`Cohere2Dialect.feed_events()` turns the stream into typed chunks, ("reasoning", text) and ("content", text); a tool call
is translated to the XML form serve's OutputParser reads (`<tool_call><function=NAME><arguments>{json}</arguments></function>`),
held until `<|END_ACTION|>` so a half-written call is never run.  A marker split across deltas waits in `buf`.
"""
from __future__ import annotations

import json

THINK_OPEN, THINK_CLOSE = "<|START_THINKING|>", "<|END_THINKING|>"
TEXT_OPEN, TEXT_CLOSE = "<|START_TEXT|>", "<|END_TEXT|>"
ACTION_OPEN, ACTION_CLOSE = "<|START_ACTION|>", "<|END_ACTION|>"
STEP_END, TURN_END = "<|END_STEP|>", "<|END_OF_TURN_TOKEN|>"

#: what closes a thinking block for this family (serve's per-family `think_end`: the budget wrap-up and a forced
#: close append this, the way the model would)
WRAP_UP_CLOSE = THINK_CLOSE
#: the budget is spent: close thinking and open the answer channel (serve's per-family `wrap_up`)
WRAP_UP = THINK_CLOSE + TEXT_OPEN
#: little room left to answer: only the block's end
WRAP_UP_SHORT = THINK_CLOSE

_MARKERS = (THINK_OPEN, THINK_CLOSE, TEXT_OPEN, TEXT_CLOSE, ACTION_OPEN, ACTION_CLOSE, STEP_END, TURN_END)


def _earliest(buf: str, tags: tuple[str, ...]) -> tuple[int, str | None]:
    """(index, tag) of the first tag in buf; (-1, None) when none is present."""
    best, tag = -1, None
    for t in tags:
        i = buf.find(t)
        if i >= 0 and (best < 0 or i < best):
            best, tag = i, t
    return best, tag


def _hold(buf: str, tags: tuple[str, ...]) -> int:
    """Length of the buf tail that could still grow into one of `tags` (emit only up to there)."""
    for n in range(min(max(len(t) for t in tags) - 1, len(buf)), 0, -1):
        tail = buf[-n:]
        if any(t.startswith(tail) for t in tags):
            return len(buf) - n
    return len(buf)


class Cohere2Dialect:
    """The stream machine: think -> (text | action)* until the turn ends.

    Starts in "think" because the rendered prompt already opened `<|START_THINKING|>`.  A model that skips an opener
    (writes prose straight after `<|END_THINKING|>`) is read as text, never dropped."""

    def __init__(self, tools: list[dict] | None = None):
        self.state = "think"          # think | text | action | between | done
        self.buf = ""
        self.schemas = {t.get("name") for t in tools or [] if isinstance(t, dict)}

    @property
    def in_reasoning(self) -> bool:
        return self.state == "think"

    def feed_events(self, text: str = "", final: bool = False, reason=None) -> list[tuple[str, str]]:
        """Stream events: ('reasoning'|'content'|'literal'|'boundary', text)."""
        self.buf += text
        out: list[tuple[str, str]] = []
        while self._step(out, final=final):
            pass
        if final:
            self._flush(out)
        return [(k, t) for k, t in out if t or k == "boundary"]

    # ------------------------------------------------------------------ one step of the machine
    def _step(self, out: list[tuple[str, str]], final: bool) -> bool:
        if self.state == "done":
            return False
        if self.state == "action":
            return self._action(out, final)
        tags = {"think": (THINK_CLOSE, TEXT_OPEN, ACTION_OPEN, TURN_END, THINK_OPEN),
                "between": (TEXT_OPEN, THINK_OPEN, ACTION_OPEN, TURN_END),
                "text": (TEXT_CLOSE, ACTION_OPEN, THINK_OPEN, TURN_END)}[self.state]
        i, tag = _earliest(self.buf, tags)
        if tag is None:
            cut = _hold(self.buf, tags) if not final else len(self.buf)
            if cut <= 0:
                return False
            out.append(("reasoning" if self.state == "think" else "content", self.buf[:cut]))
            self.buf = self.buf[cut:]
            return True
        if i:
            out.append(("reasoning" if self.state == "think" else "content", self.buf[:i]))
            self.buf = self.buf[i:]
            return True
        # the buffer starts with a marker of ours
        if tag == THINK_CLOSE:
            self.buf = self.buf[len(THINK_CLOSE):]
            self.state = "between"
            out.append(("boundary", ""))
            return True
        if tag == TEXT_OPEN:
            self.buf = self.buf[len(TEXT_OPEN):]
            self.state = "text"
            out.append(("boundary", ""))
            return True
        if tag == THINK_OPEN:                       # a second thinking block inside one turn
            self.buf = self.buf[len(THINK_OPEN):]
            self.state = "think"
            out.append(("boundary", ""))
            return True
        if tag == ACTION_OPEN:
            self.buf = self.buf[len(ACTION_OPEN):]
            self.state = "action"
            out.append(("boundary", ""))
            return True
        if tag in (TEXT_CLOSE, TURN_END):
            self.buf = self.buf[len(tag):]
            if tag == TURN_END:
                self.state = "done"
            else:
                self.state = "between"
            out.append(("boundary", ""))
            return True
        return False

    def _action(self, out: list[tuple[str, str]], final: bool) -> bool:
        """Collect the action JSON whole, then hand the base parser its XML spelling."""
        i = self.buf.find(ACTION_CLOSE)
        if i < 0:
            if not final:
                return False
            body, self.buf = self.buf, ""            # the stream ended inside a call: emit what is there
        else:
            body, self.buf = self.buf[:i], self.buf[i + len(ACTION_CLOSE):]
        self.state = "between"
        xml = self._translate(body)
        out.append(("literal" if xml is None else "content", xml if xml is not None else body))
        out.append(("boundary", ""))
        return True

    def _translate(self, body: str) -> str | None:
        """`[{"tool_name": F, "parameters": {...}}]` -> the XML form OutputParser reads. None: not that shape.

        The key is `parameters` - the pack's own chat template writes it that way
        (`{"tool_call_id": ..., "tool_name": ..., "parameters": {...}}`). An earlier version
        of this file invented `tool_input` and never matched, so every tool call reached the
        client with empty arguments (measured on the card 24.12.: raw args correct in the
        wrapper, `args: '{}'` in the response). All three spellings are accepted."""
        try:
            calls = json.loads(body)
        except (ValueError, TypeError):
            return None
        if isinstance(calls, dict):
            calls = [calls]
        if not isinstance(calls, list):
            return None
        parts = []
        for call in calls:
            if not isinstance(call, dict):
                return None
            name = call.get("tool_name") or call.get("name")
            if not isinstance(name, str) or not name:
                return None
            args = call.get("parameters")
            if args is None:
                args = call.get("tool_input")
            if args is None:
                args = call.get("arguments") or {}
            parts.append(f"<tool_call>\n<function={name}>\n<arguments>{json.dumps(args)}</arguments>\n</function>\n</tool_call>")
        return "\n".join(parts) if parts else None

    def _flush(self, out: list[tuple[str, str]]) -> None:
        if self.state == "done":
            self.buf = ""             # the turn ended: whatever follows it is not part of the answer
            return
        if self.buf:
            out.append(("reasoning" if self.state in ("think", "action") else "content", self.buf))
            self.buf = ""

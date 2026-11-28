"""Gemma 4's wire dialect: turn markers, thought channels, and the frontend-side trimming.

Gemma 4 wraps every conversation turn in `<|turn>role ... <turn|>` and writes its thinking in an explicit
channel block `<|channel>thought ... <channel|>` (tokenizer pack chat_template.jinja; the template's own
`strip_thinking` macro drops every channel block from a model message's content).  Every one of these markers
is a single special token in the tokenizer pack (token_type.json: type 3 = turn/control markers, type 4 =
channel delimiters).  The engine streams them as raw `T` lines (engine/src/gemma4/gemma4_main.cpp:269; its
only stop check is eos id 1 at :883), so this module is the frontend side of what q36 runs on `</think>` plus
stop ids (serve/frontend.py OutputParser, serve/server.py:6143): text inside a thought channel becomes
`reasoning` events, text outside a channel becomes `content`, every marker itself is dropped, and `<turn|>`
ends the reply (added to Service.stop_ids, serve/server.py).

Tool calls (`<|tool_call>call:NAME{...}<tool_call|>`) pass through as text with their markers stripped;
reading them as OpenAI calls is a later wave (open point in journal/phase5-klapp/welle-7a.md).
"""
from __future__ import annotations

TURN_OPEN = "<|turn>"
TURN_END = "<turn|>"
CHANNEL_OPEN = "<|channel>"
CHANNEL_END = "<channel|>"
THINK = "<|think|>"
TOOL_OPEN = "<|tool>"
TOOL_END = "<tool|>"
TOOL_CALL_OPEN = "<|tool_call>"
TOOL_CALL_END = "<tool_call|>"
TOOL_RESP_OPEN = "<|tool_response>"
TOOL_RESP_END = "<tool_response|>"
QUOTE = '<|"|>'

ALL_TAGS = frozenset({TURN_OPEN, TURN_END, CHANNEL_OPEN, CHANNEL_END, THINK,
                      TOOL_OPEN, TOOL_END, TOOL_CALL_OPEN, TOOL_CALL_END,
                      TOOL_RESP_OPEN, TOOL_RESP_END, QUOTE})
# longest first: `<|tool_call>` must match before `<|tool>`, `<tool_call|>` before `<tool|>`
_TAGS = sorted(ALL_TAGS, key=len, reverse=True)

# What the server writes when the thinking budget is spent (serve/server.py:6381 reads parser.wrap_up):
# close the thought channel the way the model itself would; it then writes its answer.
REASONING_WRAP_UP = "\n" + CHANNEL_END
WRAP_UP_SHORT = CHANNEL_END


def end_ids(tokenizer) -> set[int]:
    """The id of `<turn|>`: the token that ends a Gemma 4 answer (added to Service.stop_ids).  A tokenizer
    without the tag as ONE token ends nothing extra (the eos fallback of end_token_ids stays)."""
    got = tokenizer.encode(TURN_END, parse_special=True)
    return {int(got[0])} if len(got) == 1 else set()


def special_ids(types, toks) -> set[int]:
    """The pack's control-token ids (token_type.json type 3/4): the dialect sees these as markers and never
    lets them become content text, known tag or not (image/audio placeholders included)."""
    return {i for i, ty in enumerate(types) if ty in (3, 4) and i < len(toks)}


class Gemma4Dialect:
    """State machine over a Gemma 4 model turn: `content` (answer text), `channel_head` (the name line after
    `<|channel>`), `thought` (inside a channel block), `tool_call` (inside `<|tool_call>...<tool_call|>`).
    Emits `("reasoning" | "content", text)` chunks; markers themselves never appear in a chunk."""

    def __init__(self) -> None:
        self.state = "content"
        self.buf = ""          # text-mode feed: a tail that could still complete a tag
        self.head = ""         # channel_head: the channel name line so far
        self.tool_acc = ""     # tool_call: the body so far
        self.turns_closed = 0  # how many `<turn|>` this stream closed (diagnostics)

    @property
    def reasoning_now(self) -> bool:
        return self.state in ("channel_head", "thought")

    @property
    def clean(self) -> bool:
        """A clean point to cut at: nothing held that could still become a tag."""
        return not self.buf

    # ---- text in the current channel --------------------------------------------------------------

    def _emit(self, chunk: str, out: list[tuple[str, str]]) -> None:
        if not chunk:
            return
        if self.state == "thought":
            out.append(("reasoning", chunk))
        elif self.state == "channel_head":
            self.head += chunk
            if "\n" in self.head:
                name, rest = self.head.split("\n", 1)
                self.head = ""
                self.state = "thought"
                # every channel block is thinking for this template (its strip_thinking drops all of them);
                # an unknown channel name is kept as reasoning too, never as content
                out.append(("reasoning", name + "\n"))
                if rest:
                    out.append(("reasoning", rest))
        elif self.state == "tool_call":
            self.tool_acc += chunk
        else:
            out.append(("content", chunk))

    def _close_current(self, out: list[tuple[str, str]]) -> None:
        """A channel was left open (turn end, budget cut, a stray marker): close it and land in content."""
        if self.state == "channel_head":
            if self.head:
                out.append(("reasoning", self.head))
            self.head = ""
        elif self.state == "tool_call":
            if self.tool_acc:
                out.append(("content", self.tool_acc))   # markers stripped, body as text (later wave reads it as a call)
            self.tool_acc = ""
        self.state = "content"

    # ---- markers ------------------------------------------------------------------------------------

    def _handle(self, tag: str, out: list[tuple[str, str]]) -> None:
        if tag == CHANNEL_OPEN:
            self._close_current(out)
            self.state = "channel_head"
        elif tag == CHANNEL_END:
            if self.state in ("channel_head", "thought"):
                if self.state == "channel_head" and self.head:
                    out.append(("reasoning", self.head))
                self.head = ""
            self.state = "content"
        elif tag == TURN_END:
            self._close_current(out)
            self.turns_closed += 1
        elif tag == TURN_OPEN:
            self._close_current(out)
        elif tag == TOOL_CALL_OPEN:
            self._close_current(out)
            self.state = "tool_call"
        elif tag == TOOL_CALL_END:
            if self.state == "tool_call":
                if self.tool_acc:
                    out.append(("content", self.tool_acc))
                self.tool_acc = ""
                self.state = "content"
        # THINK, TOOL_OPEN/END, TOOL_RESP_OPEN/END, QUOTE and any unknown marker: dropped.  They are prompt-side
        # or structural; a model that writes one mid-answer gets the marker removed, not the marker's text.

    # ---- entry points ------------------------------------------------------------------------------

    def feed_token(self, piece: str, *, is_special: bool) -> list[tuple[str, str]]:
        """Token-aware streaming entry point (the #6665/#6675 pattern, serve/inkling_dialect.py): ordinary BPE
        tokens are literal text in the current channel and can never trigger a structural transition even when
        they spell `<turn|>`; real special tokens drive the state machine directly.  An unknown special token is
        dropped: a control token never becomes answer text."""
        out: list[tuple[str, str]] = []
        if not piece:
            return out
        if self.buf:
            pending, self.buf = self.buf, ""
            self._emit(pending, out)
        if is_special:
            if piece in ALL_TAGS:
                self._handle(piece, out)
            return out
        self._emit(piece, out)
        return out

    def _split(self) -> tuple[int, str | None, int]:
        """Earliest complete tag in buf, or the position from which a tag could still start (hold)."""
        i = 0
        while True:
            j = self.buf.find("<", i)
            if j < 0:
                return -1, None, -1
            for t in _TAGS:
                if self.buf.startswith(t, j):
                    return j, t, -1
            if any(t.startswith(self.buf[j:]) for t in _TAGS):
                return -1, None, j
            i = j + 1

    def feed_channels(self, text: str = "", final: bool = False,
                      reason: str | None = None) -> list[tuple[str, str]]:
        """Text-mode entry point (wrap-up and retry paths feed detokenized text, not ids): scan for tags, hold a
        tail that could still complete one, emit the rest as text in the current channel."""
        self.buf += text
        out: list[tuple[str, str]] = []
        while True:
            i, tag, hold = self._split()
            if tag is None:
                end = len(self.buf) if (hold < 0 or final) else hold
                chunk, self.buf = self.buf[:end], self.buf[end:]
                self._emit(chunk, out)
                break
            chunk, self.buf = self.buf[:i], self.buf[i + len(tag):]
            self._emit(chunk, out)
            self._handle(tag, out)
        if final:
            if self.buf:
                tail, self.buf = self.buf, ""
                self._emit(tail, out)      # no tag will complete any more: the held text was literal
            self._close_current(out)
        return out

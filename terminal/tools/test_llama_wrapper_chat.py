"""The chat-mode wrapper: llama.cpp renders the prompt, we only translate (northmini, 24.12.2026).

The raw /completion path had to imitate everything llama.cpp's chat path does for this family - and lost:
the pack's GGUF has an EMPTY eog list, our imitated dialect guessed marker spellings (END_STEP was invented
from docs, `tool_input` instead of the pack's `parameters`), and the model ran past finished answers.
llama.cpp's pin carries a SPECIALIZED parser for exactly this template (common/parsers/cohere2moe.cpp:
detected by `<|START_TEXT|>` + `<|START_ACTION|>`): it renders the template, forces the turn structure with
a grammar, splits reasoning into `reasoning_content`, parses the action JSON and ends the turn itself.
So for northmini the wrapper now rebuilds the messages from serve's rendered prompt (the template's own
marker grammar makes that deterministic), POSTs /chat/completions, and re-wraps the answer with the
family's markers back into serve's T-line protocol - serve's dialect and tool loop stay untouched.

    python -m pytest tools/test_llama_wrapper_chat.py
"""
import importlib.util
import json
import os
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_loader(
    "strata_minicpm5",
    importlib.machinery.SourceFileLoader("strata_minicpm5", str(HERE / "strata-minicpm5")))
w = importlib.util.module_from_spec(spec)
spec.loader.exec_module(w)


PLATFORM = (
    "<|START_OF_TURN_TOKEN|><|SYSTEM_TOKEN|><|START_TEXT|>\n"
    "# Available Tools\n"
    "```json\n"
    "[\n"
    "{\"name\": \"search\", \"description\": \"Search the web\", \"parameters\": {\"type\": \"object\", "
    "\"properties\": {\"q\": {\"type\": \"string\"}}}, \"responses\": {}},\n"
    "{\"name\": \"calc\", \"description\": \"Calculate\", \"parameters\": {\"type\": \"object\", "
    "\"properties\": {\"x\": {\"type\": \"number\"}}}, \"responses\": {}}\n"
    "]\n"
    "```\n"
    "<|END_TEXT|><|END_OF_TURN_TOKEN|>"
)
DEV = "<|START_OF_TURN_TOKEN|><|SYSTEM_TOKEN|><|START_TEXT|>You are helpful.<|END_TEXT|><|END_OF_TURN_TOKEN|>"
USER1 = "<|START_OF_TURN_TOKEN|><|USER_TOKEN|><|START_TEXT|>Fix the bug<|END_TEXT|><|END_OF_TURN_TOKEN|>"
ASSIST1 = ("<|START_OF_TURN_TOKEN|><|CHATBOT_TOKEN|><|START_THINKING|>I will search"
           "<|END_THINKING|><|START_ACTION|>[{\"tool_call_id\": \"0\", \"tool_name\": \"search\", "
           "\"parameters\": {\"q\": \"bug\"}}]<|END_ACTION|><|END_OF_TURN_TOKEN|>")
TOOLRES = ("<|START_OF_TURN_TOKEN|><|SYSTEM_TOKEN|><|START_TOOL_RESULT|>[\n"
           "{\"tool_call_id\": \"0\", \"content\": {\"results\": [\"42\"]}}\n"
           "]<|END_TOOL_RESULT|><|END_OF_TURN_TOKEN|>")
USER2 = "<|START_OF_TURN_TOKEN|><|USER_TOKEN|><|START_TEXT|>Now? (turn two)<|END_TEXT|><|END_OF_TURN_TOKEN|>"
GEN = "<|START_OF_TURN_TOKEN|><|CHATBOT_TOKEN|><|START_THINKING|>"

FULL = "\n".join([PLATFORM, DEV, USER1, ASSIST1, TOOLRES, USER2, GEN])


class TestParseCoherePrompt(unittest.TestCase):
    def test_the_rendered_prompt_becomes_messages_and_tools(self):
        msgs, tools = w.parse_cohere_prompt(FULL)
        self.assertEqual([m["role"] for m in msgs],
                         ["system", "user", "assistant", "tool", "user"])
        self.assertEqual(msgs[0]["content"], "You are helpful.")
        self.assertEqual(msgs[1]["content"], "Fix the bug")
        self.assertEqual(msgs[2]["reasoning_content"], "I will search")
        self.assertEqual(msgs[2]["tool_calls"],
                         [{"id": "0", "type": "function",
                           "function": {"name": "search", "arguments": "{\"q\": \"bug\"}"}}])
        self.assertEqual(msgs[3]["tool_call_id"], "0")
        self.assertEqual(msgs[4]["content"], "Now? (turn two)")
        self.assertEqual([t["function"]["name"] for t in tools], ["search", "calc"])
        self.assertEqual(tools[0]["type"], "function")
        self.assertEqual(tools[0]["function"]["parameters"]["properties"]["q"]["type"], "string")

    def test_a_tool_result_stays_a_string_the_engine_accepts(self):
        # llama's /chat/completions answers 400 'Expected content to be a string or an array'
        # for an object result; the engine reads a JSON-string result fine (measured 24.12.)
        base = ("<|START_OF_TURN_TOKEN|><|SYSTEM_TOKEN|><|START_TOOL_RESULT|>[%s]"
                "<|END_TOOL_RESULT|><|END_OF_TURN_TOKEN|>")
        obj, _ = w.parse_cohere_prompt(base % '{"tool_call_id": "0", "content": {"temp_c": 7}}')
        self.assertEqual(obj[0]["content"], '{"temp_c": 7}')
        s, _ = w.parse_cohere_prompt(base % '{"tool_call_id": "0", "content": "{\\"temp_c\\": 7}"}')
        self.assertEqual(s[0]["content"], '{"temp_c": 7}')
        p, _ = w.parse_cohere_prompt(base % '{"tool_call_id": "0", "content": "it is 7 C"}')
        self.assertEqual(p[0]["content"], "it is 7 C")

    def test_a_result_rendered_by_the_packs_template_is_lifted_back_out(self):
        # serve renders the tool turn through the template, which nests the data under
        # 'results' as {"0": {"content": ...}}; reading only 'content' handed the model a
        # literal 'null' and it reported 'the tool returned no data' (measured 24.12.)
        base = ("<|START_OF_TURN_TOKEN|><|SYSTEM_TOKEN|><|START_TOOL_RESULT|>[%s]"
                "<|END_TOOL_RESULT|><|END_OF_TURN_TOKEN|>")
        r, _ = w.parse_cohere_prompt(base % (
            '{"tool_call_id": "0", "results": {"0": {"content": "{\\"temp_c\\": 7}"}}, '
            '"is_error": null}'))
        self.assertEqual(r[0]["content"], '{"temp_c": 7}')
        r2, _ = w.parse_cohere_prompt(base % (
            '{"tool_call_id": "0", "results": {"0": {"temp_c": 7}, "1": {"wind": "SW"}}, '
            '"is_error": null}'))
        self.assertEqual(json.loads(r2[0]["content"]), {"temp_c": 7, "wind": "SW"})

    def test_a_plain_text_turn_survives(self):
        text = (USER1 + "\n"
                "<|START_OF_TURN_TOKEN|><|CHATBOT_TOKEN|><|START_THINKING|>hmm<|END_THINKING|>"
                "<|START_TEXT|>done<|END_TEXT|><|END_OF_TURN_TOKEN|>\n" + USER2 + "\n" + GEN)
        msgs, tools = w.parse_cohere_prompt(text)
        self.assertEqual(tools, [])
        self.assertEqual([m["role"] for m in msgs], ["user", "assistant", "user"])
        self.assertEqual(msgs[1]["content"], "done")
        self.assertEqual(msgs[1]["reasoning_content"], "hmm")


class FakeEngine:
    """Stands in for Engine: fixed /tokenize answers, scripted SSE chunks."""
    chat = True
    stops = ["<|END_OF_TURN_TOKEN|>"]

    def __init__(self, chunks):
        self.chunks = chunks
        self.tokenized = []
        self.parse_specials = []
        self.payload = None

    def _call(self, method, path, payload=None, timeout=3600.0):
        if path == "/detokenize":
            return 200, json.dumps({"content": FULL})
        if path == "/tokenize":
            self.tokenized.append(payload["content"])
            self.parse_specials.append(payload.get("parse_special"))
            s = payload["content"]
            if payload.get("parse_special"):
                # what llama's parse_special=True does: markers out of the text become the
                # marker tokens, the rest stays text
                import re
                ids = {m: i for i, m in enumerate(w.CHAT_MARKERS)}
                out, pos = [], 0
                for m in re.finditer("|".join(map(re.escape, w.CHAT_MARKERS)), s):
                    if m.start() > pos:
                        out.append(1000 + len(out))
                    out.append(ids[m.group()])
                    pos = m.end()
                if pos < len(s) or not out:
                    out.append(1000 + len(out))
                return 200, json.dumps({"tokens": out})
            return 200, json.dumps({"tokens": [1000 + len(self.tokenized)]})
        raise AssertionError(f"unexpected call {method} {path}")

    def post_chat_stream(self, payload):
        self.payload = payload
        return iter(self.chunks)


class TestRequestChat(unittest.TestCase):
    def _run(self, chunks):
        import builtins
        eng = FakeEngine(chunks)
        lines = []
        real_print = builtins.print
        try:
            def capture(*a, **k):
                lines.append(" ".join(str(x) for x in a))
            builtins.print = capture
            w.request_chat(eng, 4096, {}, [1, 2, 3])
        finally:
            builtins.print = real_print
        return eng, lines

    def test_the_chat_request_carries_messages_tools_and_reasoning_split(self):
        eng, _ = self._run([])
        p = eng.payload
        self.assertEqual(p["messages"][0]["role"], "system")
        self.assertEqual([t["function"]["name"] for t in p["tools"]], ["search", "calc"])
        self.assertEqual(p["reasoning_format"], "auto")   # the pin has no "split" (chat.cpp)
        # thinking stays open: the template's bare `reasoning` var comes via chat_template_kwargs
        self.assertTrue(p["chat_template_kwargs"]["reasoning"])
        self.assertEqual(p["max_tokens"], 4096)
        self.assertTrue(p["stream"])

    def test_reasoning_and_content_come_back_marker_wrapped(self):
        chunks = [
            {"choices": [{"delta": {"reasoning_content": "think"}}]},
            {"choices": [{"delta": {"reasoning_content": "ing"}}]},
            {"choices": [{"delta": {"content": "answer"}}]},
            {"choices": [{"delta": {}, "finish_reason": "stop"}],
             "usage": {"prompt_n": 3, "prompt_ms": 50.0, "predicted_n": 3,
             "predicted_ms": 40.0, "cache_n": 0}},
        ]
        eng, lines = self._run(chunks)
        toks = [int(l.split()[1]) for l in lines if l.startswith("T ")]
        names = [w.CHAT_MARKERS[t] for t in toks if t < len(w.CHAT_MARKERS)]
        self.assertEqual(names, ["<|START_THINKING|>", "<|END_THINKING|>",
                                 "<|START_TEXT|>", "<|END_TEXT|>", "<|END_OF_TURN_TOKEN|>"])
        done = [l for l in lines if l.startswith("DONE ")][0].split()
        # serve parses DONE positionally (server.py _parse_done): f5 finish, f2 prompt_n,
        # f3/f4 ms floats - a float where an int belongs crashes it (int('0.0'), card 24.12.)
        self.assertEqual(done[5], "stop")
        self.assertEqual(done[2], "3")
        self.assertEqual(done[3], "50.0")
        self.assertEqual(done[4], "40.0")
        self.assertGreaterEqual(len(done), 16)

    def test_tool_calls_come_back_as_an_action_block(self):
        chunks = [
            {"choices": [{"delta": {"reasoning_content": "plan"}}]},
            {"choices": [{"delta": {"tool_calls": [
                {"index": 0, "id": "7", "function": {"name": "calc", "arguments": "{\"x\": 2}"}}]}}]},
            {"choices": [{"delta": {}, "finish_reason": "tool_calls"}],
             "usage": {"prompt_n": 3, "prompt_ms": 50.0, "predicted_n": 2,
             "predicted_ms": 40.0, "cache_n": 0}},
        ]
        eng, lines = self._run(chunks)
        joined = "".join(eng.tokenized)
        self.assertIn("<|START_ACTION|>", joined)
        self.assertIn("tool_name", joined)          # the pack's spelling, not OpenAI's
        self.assertIn('"parameters"', joined)
        done = [l for l in lines if l.startswith("DONE ")][0].split()
        # serve parses DONE positionally (server.py _parse_done): f5 finish, f2 prompt_n,
        # f3/f4 ms floats - a float where an int belongs crashes it (int('0.0'), card 24.12.)
        self.assertEqual(done[5], "stop")
        self.assertEqual(done[2], "3")
        self.assertEqual(done[3], "50.0")
        self.assertEqual(done[4], "40.0")
        self.assertGreaterEqual(len(done), 16)  # tool_calls finish = a finished turn

    def test_a_length_finish_does_not_re_emit_the_turn_end(self):
        chunks = [{"choices": [{"delta": {"content": "runaway"}, "finish_reason": "length"}],
                   "usage": {"prompt_n": 3, "prompt_ms": 50.0, "predicted_n": 4096,
                   "predicted_ms": 40.0, "cache_n": 0}}]
        eng, lines = self._run(chunks)
        toks = [int(l.split()[1]) for l in lines if l.startswith("T ")]
        names = [w.CHAT_MARKERS[t] for t in toks if t < len(w.CHAT_MARKERS)]
        self.assertNotIn("<|END_OF_TURN_TOKEN|>", names)
        done = [l for l in lines if l.startswith("DONE ")][0].split()
        self.assertEqual(done[5], "length")

    def test_the_reconstruction_is_reported_on_the_log(self):
        # one line per chat request: which turns the wrapper rebuilt from the rendered
        # prompt - the only way to see a lost tool result without stopping the card
        eng, lines = self._run([{"choices": [{"delta": {"content": "ok"}}]}])
        info = [l for l in lines if l.startswith("chat roles:")]
        self.assertEqual(len(info), 1)
        self.assertIn("system,user,assistant,tool,user", info[0])
        self.assertIn("calls: 1", info[0])
        self.assertIn("results: 1", info[0])

    def test_a_marker_the_model_re_writes_never_reaches_serve(self):
        """The model imitates the template and re-writes the opening marker inside its thought
        (24.12 live: the user read '<|START_THINKING|>The user asks...' as the answer). The
        wrapper already opens every channel itself: a marker inside a delta is the model's
        echo, and it must be dropped - as a token it would make serve open a second channel
        and as text it lands in the answer."""
        chunks = [{"choices": [{"delta": {"reasoning_content": "<|START_THINKING|>The user asks"}}]}]
        eng, lines = self._run(chunks)
        toks = [int(l.split()[1]) for l in lines if l.startswith("T ")]
        think = w.CHAT_MARKERS.index("<|START_THINKING|>")
        self.assertEqual(toks.count(think), 1)        # only the wrapper's own phase marker
        self.assertTrue(eng.parse_specials)           # and every text call asked for specials
        self.assertTrue(all(eng.parse_specials))


class TestTheReadyLine(unittest.TestCase):
    """serve gates its thinking wrap-up on the READY token `chatreason`: on the chat path the
    engine's own --reasoning-budget closes the thinking inside one completion."""

    def _ready(self, chat):
        import builtins
        import io
        real_engine, real_stdin, real_argv = w.Engine, sys.stdin, sys.argv
        real_print = builtins.print
        try:
            class StubEngine:
                port = 1
                def __init__(self, a): pass
                def wait_ready(self): pass
                def shutdown(self): pass
            w.Engine = StubEngine
            sys.stdin = io.StringIO("")
            sys.argv = ["strata-minicpm5", "--serve", "--model", "m.gguf",
                        "--max-context", "65536"] + (["--chat"] if chat else [])
            lines = []
            builtins.print = lambda *x, **k: lines.append(" ".join(str(i) for i in x))
            try:
                w.main()
            finally:
                builtins.print = real_print
        finally:
            w.Engine, sys.stdin, sys.argv = real_engine, real_stdin, real_argv
        return [l for l in lines if l.startswith("READY")]

    def test_chat_mode_announces_chatreason(self):
        self.assertEqual(self._ready(True), ["READY 65536 chatreason"])

    def test_raw_mode_names_no_chatreason(self):
        self.assertEqual(self._ready(False), ["READY 65536"])


class TestThePromptParserSurvivesDetokenizeCorruption(unittest.TestCase):
    """The tokenizer merges the two-character escape backslash+n into ONE newline token;
    /detokenize hands it back as a raw newline inside JSON strings. The fence, the tool
    results and the action blocks must parse anyway (measured on the card 24.12.:
    'Invalid control character at: line 5 column 149')."""

    def test_raw_newline_inside_json_strings(self):
        prompt = (
            "<|START_OF_TURN_TOKEN|><|SYSTEM_TOKEN|># Available Tools\n"
            "```json\n[{\n  \"name\": \"search\",\n  \"description\": \"line one\nline two\",\n"
            "  \"parameters\": {\"type\": \"object\", \"properties\": {}}\n}]\n```\n"
            "<|END_OF_TURN_TOKEN|>"
            "<|START_OF_TURN_TOKEN|><|USER_TOKEN|>hi\nthere<|END_OF_TURN_TOKEN|>")
        msgs, tools = w.parse_cohere_prompt(prompt)
        self.assertEqual(tools[0]["function"]["name"], "search")
        self.assertIn("line one", tools[0]["function"]["description"])
        self.assertEqual(msgs[-1]["content"], "hi\nthere")


class TestRealEngineAgainstAStubServer(unittest.TestCase):
    """The earlier chat tests mocked post_chat_stream itself - so the REAL Engine method was
    never exercised and shipped an invented helper (self._conn). This test runs the real
    class against a stub llama-server over a real socket."""

    def test_the_real_engine_talks_the_chat_protocol(self):
        import builtins
        import http.server
        import threading

        seen = {}

        class Stub(http.server.BaseHTTPRequestHandler):
            def do_POST(self):
                n = int(self.headers.get("Content-Length", 0))
                body = json.loads(self.rfile.read(n)) if n else {}
                if self.path == "/detokenize":
                    out = json.dumps({"content": FULL}).encode()
                elif self.path == "/tokenize":
                    s = body["content"]
                    if body.get("parse_special"):
                        import re
                        ids_map = {m: i for i, m in enumerate(w.CHAT_MARKERS)}
                        ids, pos = [], 0
                        for m in re.finditer("|".join(map(re.escape, w.CHAT_MARKERS)), s):
                            if m.start() > pos:
                                ids.append(7000 + len(ids))
                            ids.append(ids_map[m.group()])
                            pos = m.end()
                        if pos < len(s) or not ids:
                            ids.append(7000 + len(ids))
                    else:
                        ids = [7000 + i for i in range(max(1, len(s) // 4))]
                    out = json.dumps({"tokens": ids}).encode()
                elif self.path == "/chat/completions":
                    seen["payload"] = body
                    sse = ("data: " + json.dumps(
                               {"choices": [{"delta": {"reasoning_content": "think"}}]}) + "\n\n"
                           "data: " + json.dumps(
                               {"choices": [{"delta": {"content": "hi"}}]}) + "\n\n"
                           "data: " + json.dumps({"choices": [{"delta": {}, "finish_reason": "stop"}],
                                                  "usage": {"prompt_n": 5, "prompt_ms": 50.0,
                                                            "predicted_n": 2, "predicted_ms": 40.0,
                                                            "cache_n": 0}}) + "\n\n"
                           "data: [DONE]\n\n").encode()
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Content-Length", str(len(sse)))
                    self.end_headers()
                    self.wfile.write(sse)
                    return
                else:
                    self.send_response(404)
                    self.end_headers()
                    return
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(out)))
                self.end_headers()
                self.wfile.write(out)

            def log_message(self, *a):
                pass

        srv = http.server.HTTPServer(("127.0.0.1", 0), Stub)
        port = srv.server_address[1]
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        lines = []
        real_print = builtins.print
        try:
            eng = w.Engine.__new__(w.Engine)   # skip llama-server startup, keep the real methods
            eng.port = port
            eng.stops = ["<|END_OF_TURN_TOKEN|>"]
            try:
                builtins.print = lambda *a, **k: lines.append(" ".join(str(x) for x in a))
                w.request_chat(eng, 4096, {}, [1, 2, 3])
            finally:
                builtins.print = real_print
        finally:
            srv.shutdown()
        p = seen["payload"]
        self.assertEqual(p["messages"][0]["role"], "system")
        self.assertEqual([t["function"]["name"] for t in p["tools"]], ["search", "calc"])
        toks = [int(l.split()[1]) for l in lines if l.startswith("T ")]
        names = [w.CHAT_MARKERS[t] for t in toks if t < len(w.CHAT_MARKERS)]
        self.assertEqual(names, ["<|START_THINKING|>", "<|END_THINKING|>",
                                 "<|START_TEXT|>", "<|END_TEXT|>", "<|END_OF_TURN_TOKEN|>"])
        done = [l for l in lines if l.startswith("DONE ")][0].split()
        # serve parses DONE positionally (server.py _parse_done): f5 finish, f2 prompt_n,
        # f3/f4 ms floats - a float where an int belongs crashes it (int('0.0'), card 24.12.)
        self.assertEqual(done[5], "stop")
        self.assertEqual(done[2], "5")
        self.assertEqual(done[3], "50.0")
        self.assertEqual(done[4], "40.0")
        self.assertGreaterEqual(len(done), 16)


class TestTheProtocolLinesAreFlushed(unittest.TestCase):
    """serve reads the wrapper through a PIPE: python block-buffers stdout there, and an
    unflushed T-line looks like a frozen engine (measured 24.12.: engine generated 2067
    tokens at 40 t/s while serve saw 90 s of silence and killed it, exit -9)."""

    def test_every_protocol_print_flushes(self):
        import ast
        src = open(os.path.join(os.path.dirname(__file__), "strata-minicpm5")).read()
        bad = []
        for node in ast.walk(ast.parse(src)):
            if (isinstance(node, ast.Expr) and isinstance(node.value, ast.Call)
                    and getattr(node.value.func, "id", "") == "print"
                    and node.value.args
                    and isinstance(node.value.args[0], ast.Constant)
                    and str(node.value.args[0].value).split()[0]
                        in ("T", "DONE", "ERR", "INFO", "READY")):
                kw = {k.arg for k in node.value.keywords}
                if "flush" not in kw:
                    bad.append(node.lineno)
        self.assertEqual(bad, [], f"protocol prints without flush at lines {bad}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
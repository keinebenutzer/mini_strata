"""A tool request must render on North-Mini-Code's pack template (klapp live run, 24.12.2026).

serve's internal tool format is FLAT: openai_to_messages unwraps OpenAI's
{"type":"function","function":{...}} to {"name":...,"parameters":...} (serve/frontend.py).
The pack's own chat_template.jinja reads the NESTED form - `tool['function']['name']` - so every
request carrying tools died with jinja2.UndefinedError -> HTTP 500 before the engine saw anything
(measured on klapp:8080 with repro_toolhang.py: first tool request, both runs, 24.12.2026).
The parser side is unaffected: Cohere2OutputParser takes the flat list and translates the model's
ACTION channel itself.

    python -m pytest serve/test_cohere2_nested_tools.py
"""
from __future__ import annotations

import sys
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


class StubEngine:
    batch = 0
    can_hold = False
    can_hold_batch = False
    max_context = 65536


TOOLS = [{"name": "run_python", "description": "Runs Python code.",
          "parameters": {"type": "object", "properties": {"code": {"type": "string"}},
                         "required": ["code"]}}]


class ThePackTemplateGetsTheNestedForm(unittest.TestCase):
    def start(self):
        self.tok = NorthTokenizer()
        self.svc = Service(StubEngine(), self.tok, ChatTemplate(TEMPLATE))
        self.assertIs(self.svc.parser_cls, Cohere2OutputParser)

    def test_a_tool_request_renders_the_tool_declaration(self):
        self.start()
        prompt = self.svc.render_prompt([{"role": "user", "content": "Liste die Dateien auf."}], TOOLS, {})
        self.assertIn('"name": "run_python"', prompt)
        self.assertIn("Runs Python code.", prompt)

    def test_the_flat_list_is_not_mutated(self):
        self.start()
        before = [dict(t) for t in TOOLS]
        self.svc.render_prompt([{"role": "user", "content": "hi"}], TOOLS, {})
        self.assertEqual(TOOLS, before)      # the re-wrap must not rewrite serve's internal format

    def test_a_request_without_tools_still_renders(self):
        self.start()
        prompt = self.svc.render_prompt([{"role": "user", "content": "hi"}], None, {})
        self.assertIn("hi", prompt)


if __name__ == "__main__":
    unittest.main()

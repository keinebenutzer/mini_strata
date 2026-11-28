"""Welle 7c: the Gemma 4 thinking mapping (reasoning_effort / enable_thinking -> the template's switch).

CPU-only: no engine, no card.  Closes welle-7a open point 1: the pack template pre-closes an empty
thought channel (chat_template.jinja:186 `enable_thinking | default(false)`, :384 writes the empty
`<|channel>thought` block when thinking is off) and `openai_to_messages` never passed a truthy
enable_thinking, so the thinking budget never fired E2E (reasoning_len 0 in every 7a probe).
The mapping mirrors the Inkling pattern (#6734): the request's thinking ask reaches the template.
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent                       # terminal/
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from serve import frontend                      # noqa: E402
from serve.frontend import ChatTemplate, openai_to_messages  # noqa: E402

TEMPLATE = ROOT.parent / "docs" / "gemma4" / "tokenizer_pack" / "tokenizer" / "chat_template.jinja"
PRE_CLOSED = "<|channel>thought\n<channel|>"   # the generation prompt's closed thought channel (:384)


class FamilyCase(unittest.TestCase):
    """use_family is module state: every case sets it, tearDown restores the Qwen form."""

    family = "gemma4"

    def setUp(self):
        frontend.use_family(self.family)

    def tearDown(self):
        frontend.use_family(None)


class EffortKwargsGemma4(FamilyCase):
    def test_levels_open_the_switch(self):
        for word in ("low", "medium", "high", "xhigh", "max"):
            self.assertEqual(frontend.effort_kwargs(word), {"enable_thinking": True}, word)

    def test_none_words_close_it_explicitly(self):
        for word in ("none", "off", "minimal", "disabled", "false"):
            self.assertEqual(frontend.effort_kwargs(word), {"enable_thinking": False}, word)

    def test_false_is_a_level(self):
        self.assertEqual(frontend.effort_kwargs(False), {"enable_thinking": False})

    def test_unknown_word_still_a_400(self):
        with self.assertRaises(ValueError):
            frontend.effort_kwargs("ultra")


class BudgetEffortGemma4(FamilyCase):
    def test_budget_asks_for_thinking(self):
        self.assertEqual(frontend.budget_effort(512), {"enable_thinking": True})
        self.assertEqual(frontend.budget_effort(8192), {"enable_thinking": True})


class OpenaiToMessagesGemma4(FamilyCase):
    def req(self, **extra):
        return {"model": "gemma-4-26b-a4b",
                "messages": [{"role": "user", "content": "Was ist die Hauptstadt von Frankreich?"}], **extra}

    def test_reasoning_effort_maps_to_the_switch(self):
        _, _, kwargs = openai_to_messages(self.req(reasoning_effort="low"))
        self.assertEqual(kwargs, {"enable_thinking": True})

    def test_responses_style_reasoning_object(self):
        _, _, kwargs = openai_to_messages(self.req(reasoning={"effort": "medium"}))
        self.assertEqual(kwargs, {"enable_thinking": True})

    def test_chat_template_kwargs_truthy_opens_it(self):
        _, _, kwargs = openai_to_messages(self.req(chat_template_kwargs={"enable_thinking": True}))
        self.assertEqual(kwargs, {"enable_thinking": True})

    def test_chat_template_kwargs_falsy_closes_it(self):
        _, _, kwargs = openai_to_messages(self.req(chat_template_kwargs={"enable_thinking": False}))
        self.assertEqual(kwargs, {"enable_thinking": False})

    def test_plain_request_stays_default(self):
        _, _, kwargs = openai_to_messages(self.req())
        self.assertEqual(kwargs, {})


class TemplateRender(FamilyCase):
    """The switch must reach the pack template: on -> the model's own thought channel stays open;
    off -> the empty channel is pre-closed as before (the 7a finding, kept)."""

    def setUp(self):
        super().setUp()
        self.tpl = ChatTemplate(TEMPLATE)
        self.msgs = [{"role": "user", "content": "Was ist die Hauptstadt von Frankreich?"}]

    def test_thinking_on_opens_the_channel(self):
        prompt = self.tpl.render(self.msgs, tools=None, enable_thinking=True)
        self.assertIn("<|think|>", prompt)
        self.assertNotIn(PRE_CLOSED, prompt)

    def test_thinking_off_pre_closes_as_before(self):
        prompt = self.tpl.render(self.msgs, tools=None)
        self.assertIn(PRE_CLOSED, prompt)
        self.assertNotIn("<|think|>", prompt)

    def test_explicit_false_pre_closes(self):
        prompt = self.tpl.render(self.msgs, tools=None, enable_thinking=False)
        self.assertIn(PRE_CLOSED, prompt)


class OtherFamiliesUnchanged(unittest.TestCase):
    def test_qwen_form_keeps_reasoning_effort(self):
        frontend.use_family(None)
        try:
            self.assertEqual(frontend.effort_kwargs("low"), {"reasoning_effort": "low"})
            self.assertEqual(frontend.effort_kwargs("none"), {"enable_thinking": False})
            self.assertEqual(frontend.budget_effort(512), {"reasoning_effort": "low"})
        finally:
            frontend.use_family(None)

    def test_chat_template_kwargs_truthy_stays_ignored_for_qwen(self):
        frontend.use_family(None)
        try:
            _, _, kwargs = openai_to_messages(
                {"model": "m", "messages": [{"role": "user", "content": "x"}],
                 "chat_template_kwargs": {"enable_thinking": True}})
            self.assertEqual(kwargs, {})
        finally:
            frontend.use_family(None)


if __name__ == "__main__":
    unittest.main(verbosity=2)

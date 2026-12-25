"""Qwen3.6 runs its own engine main, so the LoRA door has to be wired there too.

Why this test exists at all (2026-12-25, a delivered feature that did nothing):

The two-door LoRA feature registers its load-time fold in
``engine/src/program/generate.cpp``.  Qwen3.6 never runs there -- the family has its
own entry point ``strata::qwen35::run`` in ``engine/src/qwen35/q36_engine.cu``, which
re-parses the same argv with its own chain and a serve-mode catch-all that says and
skips a flag it does not know.  So ``serve`` passed ``--lora`` through, the engine's
command line carried it, the server answered health 200 ... and the model ran without
the adapter.  Nothing failed.

A help-text check would not have caught it either: the generic ``strata --help`` prints
``--lora`` from the normal engine, which is precisely the misleading part -- the flag
exists, the family's engine does not read it.  A serve-side passthrough test
(``serve/test_lora_passthrough.py``) would not have caught it either: it proves the
argument reaches the engine's command line, which was true.

The only check that catches it is the one made here: look inside the family's main and
require that it (a) parses the flag before its catch-all, (b) registers the adapter
before any model file is opened, and (c) refuses to run when the fold found nothing.
"""

import re
import unittest
from pathlib import Path

ENGINE = Path(__file__).resolve().parents[2]
Q36_MAIN = ENGINE / "engine" / "src" / "qwen35" / "q36_engine.cu"
NORMAL_MAIN = ENGINE / "engine" / "src" / "program" / "generate.cpp"

# the exact phrase the normal engine prints; serve and the delivery harness grep for it,
# so both entries must say the same thing or a green run means nothing
FOLD_PROOF = "load-time fold registered"
# the q36 entry's serve catch-all: unknown flags are said and skipped, not fatal
CATCH_ALL = "not an option of this engine"


def main_body(text: str) -> str:
    """The body of ``strata::qwen35::run`` -- brace matched from its signature."""
    start = text.find("int strata::qwen35::run(int argc, char** argv)")
    assert start >= 0, "strata::qwen35::run not found: did the family's entry point move?"
    brace = text.index("{", start)
    depth = 0
    for i in range(brace, len(text)):
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
            if depth == 0:
                return text[start:i + 1]
    raise AssertionError("unbalanced braces in the q36 engine's run()")


class TheQ36EngineTakesTheLoraDoor(unittest.TestCase):
    def setUp(self):
        self.assertTrue(Q36_MAIN.is_file(), f"missing {Q36_MAIN}")
        self.body = main_body(Q36_MAIN.read_text(encoding="utf-8"))

    def test_the_flag_is_parsed_not_skipped(self):
        """``--lora`` has its own branch, and that branch comes BEFORE the catch-all.

        A branch after the catch-all is dead code: the catch-all matches every
        ``--flag`` in serve mode, so the flag would still be silently ignored.
        """
        catch = self.body.find(CATCH_ALL)
        self.assertGreater(catch, 0, "the serve catch-all moved; re-check where flags die quietly")
        parse = re.search(r'a\s*==\s*"--lora"', self.body)
        self.assertIsNotNone(
            parse,
            'the q36 engine never parses --lora: serve passes it, the engine skips it, '
            'and the model runs without the adapter (this is the 2026-12-25 defect)',
        )
        self.assertLess(parse.start(), catch,
                        '--lora is parsed after the catch-all, which means it is never reached')

    def test_the_adapter_is_registered_before_any_model_is_opened(self):
        """No opened GgufFile can fold an adapter registered after it.

        ``strata::GgufFile`` folds whatever adapter is registered at open time, so the
        call has to precede the model's own ``load(...)`` call site inside run().
        """
        register = self.body.find("set_lora_adapter(")
        self.assertGreater(register, 0, "the q36 engine never calls strata::GgufFile::set_lora_adapter")
        open_model = self.body.find("load(model, m, err,")
        self.assertGreater(open_model, 0, "the model's load(...) call site moved; re-anchor this test")
        self.assertLess(register, open_model,
                        "the adapter is registered after the model was opened -- the fold would miss it")

    def test_a_useless_adapter_is_a_failure_not_a_silent_run(self):
        """An adapter that folds nothing must stop the engine, like the normal main does.

        Without this, a wrong adapter (foreign architecture, wrong module names) gives a
        perfectly healthy, perfectly unadapted server.
        """
        self.assertGreater(
            self.body.find("lora_fold_count()"), 0,
            "the q36 engine never asks how many tensors it folded, so 'LoRA on' is unprovable",
        )
        gate = re.search(r"lora_fold_count\(\)\s*==\s*0[\s\S]{0,400}?return\s+1\s*;", self.body)
        self.assertIsNotNone(gate, "the fold-count check exists but does not stop the engine")

    def test_the_proof_line_is_the_same_one_every_gate_greps_for(self):
        self.assertIn(FOLD_PROOF, NORMAL_MAIN.read_text(encoding="utf-8"))
        self.assertTrue(
            FOLD_PROOF in self.body,
            f"the q36 entry must print the same proof line ({FOLD_PROOF!r}) the serve and "
            "delivery gates grep for; a different wording makes a green delivery run meaningless",
        )

    def test_the_fold_reports_its_count(self):
        """Not enough that the flag was taken -- the log has to carry how many pairs were folded.

        The real test asks for 120 pairs (30 linear-attention layers x 4 modules); a run that only
        says "registered" cannot tell a full fold from a fold of one stray tensor.
        """
        self.assertRegex(
            self.body, r"tensor pair\(s\) folded[\s\S]{0,160}lora_fold_count\(\)",
            "the q36 entry registers the door but never reports the fold count it ended up with",
        )


if __name__ == "__main__":
    unittest.main()

"""A git-only tree update must not leave an old staged wrapper running (24.12.2026, live):
the tree was updated with plain git pull, the JSON still said `component:strata-minicpm5`,
and serve happily started the OLD staged wrapper from ~/.local/share/strata/components -
the fix that was pushed minutes earlier never reached the engine, and the live test measured
the old bug while the checkout looked fixed.  serve now refuses loudly instead.

    python -m pytest serve/test_wrapper_freshness.py
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from serve.server import wrapper_is_fresh  # noqa: E402


class TheStagedWrapperMustMatchTheCheckout(unittest.TestCase):
    def source(self) -> Path:
        return ROOT / "tools" / "strata-minicpm5"

    def test_a_different_staged_wrapper_is_named_as_the_complaint(self):
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            old = Path(d) / "strata-minicpm5"
            old.write_text("# an older wrapper\n")
            complaint = wrapper_is_fresh(old)
            self.assertIsNotNone(complaint)
            self.assertIn(str(old), complaint)
            self.assertIn(str(self.source()), complaint)

    def test_the_checkout_itself_is_always_fresh(self):
        self.assertIsNone(wrapper_is_fresh(self.source()))

    def test_other_engines_are_left_alone(self):
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            other = Path(d) / "strata-q4-lite"
            other.write_text("# not the wrapper\n")
            self.assertIsNone(wrapper_is_fresh(other))


class ServeRefusesToStartOnAStaleWrapper(unittest.TestCase):
    def test_the_main_gate_exists(self):
        # the start path calls the check after resolving `component:` and exits with its text
        import inspect
        from serve import server
        src = inspect.getsource(server)
        self.assertIn("wrapper_is_fresh(exe)", src)


if __name__ == "__main__":
    unittest.main()

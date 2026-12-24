"""Every golden delivery recipe must reach llama.cpp through the protocol wrapper unchanged.

The 0.2.37 night's second bug class: setup wrote the measured flags, but the wrapper appended its own
defaults in front of them (KV, thinking budget) and llama.cpp kept only one of the two values. The
golden recipes (terminal/recipes/*.json) pin what setup writes; this test pins what the ENGINE receives:
parse the golden exactly as serve hands it over, build the command, and demand that every flag the
recipe names appears exactly once with the recipe's value. A wrapper default that fights a measured
flag fails here — on CPU, before any GPU is touched."""
from __future__ import annotations

import json
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
RECIPES = HERE.parent / "recipes"

# golden flag -> the flag the wrapper re-names it to (argparse consumes these and emits its own spelling)
RENAMED = {"--model": "-m", "--max-context": "-c", "--fit": "-fit"}
# flags whose value llama.cpp takes as the following token; bare switches are checked as count-only
BARE = {"--cpu-moe", "--jinja"}


def load_wrapper():
    import importlib.machinery
    import importlib.util
    spec = importlib.util.spec_from_loader(
        "strata_minicpm5",
        loader=importlib.machinery.SourceFileLoader("strata_minicpm5", str(HERE / "strata-minicpm5")))
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def wrapper_command(mod, argv: list[str]) -> tuple[list[str], object]:
    """The llama.cpp command line the wrapper would start for these serve args (and its own parsed args),
    without starting it."""
    a, extras = mod.build_parser().parse_known_args(["--serve"] + argv)
    a.extra_llama = extras
    seen = {}

    class NoStart:
        def __init__(self, cmd, **kw):
            seen["cmd"] = list(cmd)
            self.returncode = None

        def poll(self):
            return 0

    real_popen, real_moe = mod.subprocess.Popen, mod.gguf_is_moe
    mod.subprocess.Popen, mod.gguf_is_moe = NoStart, lambda path: True
    try:
        mod.Engine(a)
    finally:
        mod.subprocess.Popen, mod.gguf_is_moe = real_popen, real_moe
    return seen["cmd"], a


class WrapperPassthrough(unittest.TestCase):
    def check_family(self, name: str) -> None:
        golden = json.loads((RECIPES / f"{name}.json").read_text(encoding="utf-8"))
        recipe = golden["args"]
        cmd, wargs = wrapper_command(load_wrapper(), recipe)
        want_stops, want_chat = [], False
        i = 0
        while i < len(recipe):
            flag = recipe[i]
            if not flag.startswith("-"):
                i += 1
                continue
            value = None
            if i + 1 < len(recipe) and not recipe[i + 1].startswith("-") and flag not in BARE:
                value = recipe[i + 1]
            if flag == "--draft-model":
                # the wrapper re-names the draft file (-md / --spec-draft-model by spec type):
                # check the path itself reaches the engine exactly once
                self.assertEqual(cmd.count(value), 1,
                                 f"{name}: the draft file reaches llama.cpp {cmd.count(value)} times: {cmd}")
                i += 2
                continue
            if flag == "--chat":
                # wrapper-owned: it selects /chat/completions instead of the raw /completion;
                # nothing reaches the llama.cpp command line for it
                want_chat = True
                i += 1
                continue
            if flag == "--stop":
                # wrapper-owned: it goes into the /completion REQUEST's "stop" list (and "preserved_tokens"),
                # not the llama.cpp command line (serve renders the prompt itself, so the engine never learns
                # the family's turn endings from the template) - collect and check once below
                want_stops.append(value)
                i += 2
                continue
            want = RENAMED.get(flag, flag)
            hits = [j for j, tok in enumerate(cmd) if tok == want]
            self.assertEqual(len(hits), 1, f"{name}: {want} appears {len(hits)} times in the engine command: {cmd}")
            if value is not None:
                self.assertEqual(cmd[hits[0] + 1], value,
                                 f"{name}: {want} reaches llama.cpp as {cmd[hits[0] + 1]!r}, the recipe said {value!r}")
            i += 2 if value is not None else 1
        self.assertEqual(list(wargs.stop), want_stops,
                         f"{name}: wrapper parsed --stop as {list(wargs.stop)}, the recipe named {want_stops}")
        self.assertEqual(bool(wargs.chat), want_chat,
                         f"{name}: wrapper parsed --chat as {wargs.chat}, the recipe named {want_chat}")

    def test_bienenelfe_reaches_the_engine_unchanged(self):
        self.check_family("bienenelfe")

    def test_cascade3_reaches_the_engine_unchanged(self):
        self.check_family("cascade3")

    def test_northmini_reaches_the_engine_unchanged(self):
        self.check_family("northmini")

    def test_nanbeige_reaches_the_engine_unchanged(self):
        self.check_family("nanbeige")

    def test_minicpm5_reaches_the_engine_unchanged(self):
        self.check_family("minicpm5")


if __name__ == "__main__":
    unittest.main()

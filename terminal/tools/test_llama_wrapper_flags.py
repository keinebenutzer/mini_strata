"""The protocol wrapper must not fight the caller over llama.cpp's flags.

Measured on a 4 GB card 13.12.2026 with the Bienenelfe config: the wrapper appended its own `-fa on -ctk q4_0
-ctv q4_0` and `--reasoning-budget 128` in front of the family's arguments, and llama.cpp answered
"DEPRECATED: argument specified multiple times ... only last value will be used".  The KV choice survived only
because the caller's arguments happen to come last, and the config's thinking budget of 512 was cut to 128 by
the wrapper's default - a number nobody chose.  A flag the caller names is now left to the caller; the defaults
stay for the families that name nothing (MiniCPM5, Nanbeige).
"""
import importlib.machinery
import importlib.util
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent


def load_wrapper():
    spec = importlib.util.spec_from_loader("strata_minicpm5",
                                          loader=importlib.machinery.SourceFileLoader(
                                              "strata_minicpm5", str(HERE / "strata-minicpm5")))
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def args_with(**over):
    base = dict(max_context=65536, model="model.gguf", n_cpu_moe=31, moe_cache_mib=0,
                reasoning_effort="low", reasoning_budget=128, draft_model=None, spec_type="none",
                spec_draft_n_max=5, spec_draft_n_min=None, fit="off",
                llama_arg=[], extra_llama=[])
    base.update(over)
    return SimpleNamespace(**base)


def command(mod, args) -> list[str]:
    """The llama.cpp command line the wrapper would start, without starting anything."""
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
        mod.Engine(args)
    finally:
        mod.subprocess.Popen, mod.gguf_is_moe = real_popen, real_moe
    return seen["cmd"]


def count(cmd, flag) -> int:
    return sum(1 for tok in cmd if tok == flag)


class WrapperFlagTest(unittest.TestCase):
    def setUp(self):
        self.mod = load_wrapper()

    def test_a_named_flag_is_not_repeated(self):
        cmd = command(self.mod, args_with(llama_arg=["--n-cpu-moe", "31", "--moe-cache-mib", "0",
                                                     "--reasoning-budget", "512",
                                                     "-ctk", "q8_0", "-ctv", "q8_0", "-fa", "on"]))
        for flag in ("-ctk", "-ctv", "-fa", "--reasoning-budget", "--moe-cache-mib", "--n-cpu-moe"):
            self.assertEqual(count(cmd, flag), 1, f"{flag} appears twice: {cmd}")
        self.assertEqual(cmd[cmd.index("-ctk") + 1], "q8_0")
        self.assertEqual(cmd[cmd.index("--reasoning-budget") + 1], "512")

    def test_the_defaults_stay_for_a_caller_that_names_nothing(self):
        cmd = command(self.mod, args_with(n_cpu_moe=None))
        self.assertEqual(cmd[cmd.index("-ctk") + 1], "q4_0")
        self.assertEqual(cmd[cmd.index("--reasoning-budget") + 1], "128")
        self.assertIn("--cpu-moe", cmd)                       # the blanket flag when no layer split is asked
        self.assertNotIn("--n-cpu-moe", cmd)

    def test_the_layer_split_still_replaces_the_blanket_flag(self):
        cmd = command(self.mod, args_with())
        self.assertNotIn("--cpu-moe", cmd)                    # n_cpu_moe=31 is set in args_with
        self.assertEqual(cmd[cmd.index("--n-cpu-moe") + 1], "31")

    def test_caller_sampling_is_left_alone(self):
        # the bienenelfe recipe ships model-card sampling (--temp 0.6 --top-p 0.99 --top-k 128) as plain
        # config arguments; the wrapper's neutral defaults (temp 0.0, top_k 0) must not double the flags.
        # Greedy sampling on that small MoE is what made prose repetitive and short (measured 18.12.2026).
        cmd = command(self.mod, args_with(extra_llama=["--temp", "0.6", "--top-p", "0.99", "--top-k", "128",
                                                       "--reasoning-budget-message", "ENDE"]))
        for flag in ("--temp", "--top-p", "--top-k"):
            self.assertEqual(count(cmd, flag), 1, f"{flag} appears twice: {cmd}")
        self.assertEqual(cmd[cmd.index("--temp") + 1], "0.6")
        self.assertEqual(cmd[cmd.index("--top-k") + 1], "128")
        self.assertIn("--reasoning-budget-message", cmd)      # unknown to the wrapper: forwarded whole

    def test_the_neutral_sampling_stays_for_a_caller_that_names_none(self):
        cmd = command(self.mod, args_with())
        for flag in ("--temp", "--top-p", "--top-k", "--min-p", "--repeat-penalty"):
            self.assertEqual(count(cmd, flag), 1, f"{flag} appears twice: {cmd}")
        self.assertEqual(cmd[cmd.index("--temp") + 1], "0.0")


    def test_fit_follows_the_caller(self):
        # the wrapper's -fit off protects the calibrated --cpu-moe lines; a family that measured its run
        # with llama.cpp fitting on its own (North-Mini-Code) must get exactly one -fit, with its value
        cmd = command(self.mod, args_with())
        self.assertEqual(count(cmd, "-fit"), 1)
        self.assertEqual(cmd[cmd.index("-fit") + 1], "off")
        cmd = command(self.mod, args_with(fit="on"))
        self.assertEqual(count(cmd, "-fit"), 1)
        self.assertEqual(cmd[cmd.index("-fit") + 1], "on")

    def test_the_ngram_drafter_needs_no_draft_file(self):
        # ngram-map-k4v drafts from the prompt's own n-gram map: no -md, no draft layers, but the spec
        # and its two bounds must reach llama.cpp
        cmd = command(self.mod, args_with(spec_type="ngram-map-k4v", spec_draft_n_max=8,
                                          spec_draft_n_min=2))
        self.assertEqual(cmd[cmd.index("--spec-type") + 1], "ngram-map-k4v")
        self.assertEqual(cmd[cmd.index("--spec-draft-n-max") + 1], "8")
        self.assertEqual(cmd[cmd.index("--spec-draft-n-min") + 1], "2")
        self.assertNotIn("-md", cmd)
        self.assertNotIn("--n-gpu-layers-draft", cmd)


class TheStopReachesTheRequest(unittest.TestCase):
    """The raw /completion path learns no turn end from the chat template (serve renders the prompt itself),
    and a GGUF whose eos is not in its eog list stops nowhere on its own: the family's --stop markers must
    go INTO the request.  Without them llama.cpp writes past the finished answer until n_predict and serve
    can only drain the junk (4 GB card, 24.12.2026: 1474 answer + 2731 junk tokens = 111 s wall)."""

    def payload_for(self, stops):
        mod = load_wrapper()
        captured = {}

        class FakeEng:
            def __init__(self, stops):
                self.stops = list(stops)

            def _call(self, method, path, body):
                return 200, '{"content": "p"}'

            def post_completion_stream(self, payload):
                captured.update(payload)
                return iter([])

        mod.request(FakeEng(stops), 10, {}, [1, 2, 3])
        return captured

    def test_named_stops_reach_the_completion_request(self):
        p = self.payload_for(["<|END_OF_TURN_TOKEN|>"])
        self.assertEqual(p.get("stop"), ["<|END_OF_TURN_TOKEN|>"])
        # the stop string is matched against the engine's DETOKENIZED text, and a special token contributes
        # an EMPTY piece unless the request preserves it (server-schema.cpp "preserved_tokens" ->
        # common_sampling_add_preserved_tokens; accept_special_token in server-context.cpp). without this
        # field the stop above can never match - the 24.12. first fix failed exactly here, live on the card
        self.assertEqual(p.get("preserved_tokens"), ["<|END_OF_TURN_TOKEN|>"])

    def test_a_word_stop_finishes_as_stop(self):
        # the pinned llama.cpp reports a matched stop string as stop_type "word" (stop_type_to_str in
        # server-task.cpp) - the wrapper must translate it to serve's "stop", not pass "word" through
        import io
        from contextlib import redirect_stdout
        mod = load_wrapper()

        class FakeEng:
            stops = ["<|END_OF_TURN_TOKEN|>"]

            def _call(self, method, path, body):
                return 200, '{"content": "p"}'

            def post_completion_stream(self, payload):
                yield {"tokens": [5], "content": "x"}
                yield {"stop_type": "word", "timing": True}

        buf = io.StringIO()
        with redirect_stdout(buf):
            mod.request(FakeEng(), 10, {}, [1, 2, 3])
        done = [ln for ln in buf.getvalue().splitlines() if ln.startswith("DONE")]
        self.assertEqual(len(done), 1, buf.getvalue())
        self.assertEqual(done[0].split()[5], "stop", done[0])

    def test_a_family_without_stops_names_no_stop_field(self):
        p = self.payload_for([])
        self.assertNotIn("stop", p)

    def test_the_parser_accepts_repeatable_stop(self):
        a = load_wrapper().build_parser().parse_args(["--serve", "--stop", "<|END_OF_TURN_TOKEN|>",
                                                      "--stop", "<|END_STEP|>"])
        self.assertEqual(a.stop, ["<|END_OF_TURN_TOKEN|>", "<|END_STEP|>"])


if __name__ == "__main__":
    unittest.main()

"""--lora passthrough pin (qwen36, generic engine path): serve hands the config's --lora to the
engine exactly once — plain, after a user_args merge that names it by hand, and on the MTP retry
path.  Without the flag no trace appears.  The generic path must keep working without knowing
LoRA at all; this test is the gate that proves it, so a later flag-rewriting step cannot quietly
drop or double the adapter.

    python -m unittest serve.test_lora_passthrough
"""
import unittest

from serve.server import engine_args, mtp_retry_args

Q36_ARGS = ["--native", "/m/Qwen3.6-35B-A3B-UD-IQ2_XXS.gguf", "--max-context", "65536", "--prefill", "128",
            "--draft", "dflash2", "--draft-model", "/m/draft.gguf", "--draft-conf", "0.35",
            "--draft-fallback", "none", "--no-mtp-block", "--kv", "q4_0", "--expert-vram", "0.0"]
ADAPTER = "/m/qwen36-testadapter.gguf"


def q36_cfg(extra=None, user=None):
    cfg = {"exe": "/e/strata-native", "args": list(Q36_ARGS), "arch": "qwen35moe",
           "model_name": "qwen36-ud-iq2_xxs", "port": 11435, "drafting": "auto"}
    if extra:
        cfg["args"] += extra
    if user is not None:
        cfg["user_args"] = list(user)
    return cfg


class LoraPassthrough(unittest.TestCase):
    def test_without_lora_no_trace(self):
        out = engine_args(q36_cfg(), "/e/strata-native", announce=False)
        self.assertEqual(out.count("--lora"), 0)

    def test_lora_reaches_the_engine_exactly_once(self):
        out = engine_args(q36_cfg(["--lora", ADAPTER]), "/e/strata-native", announce=False)
        self.assertEqual(out.count("--lora"), 1)
        self.assertEqual(out[out.index("--lora") + 1], ADAPTER)

    def test_user_args_naming_lora_does_not_duplicate(self):
        cfg = q36_cfg(["--lora", ADAPTER], user=["--lora", ADAPTER])
        out = engine_args(cfg, "/e/strata-native", announce=False)
        self.assertEqual(out.count("--lora"), 1)
        self.assertEqual(out[out.index("--lora") + 1], ADAPTER)

    def test_mtp_retry_path_keeps_lora_exactly_once(self):
        # qwen36's drafting is argument-owned: drafting.apply names Qwen3.6 among the models it does
        # not rewrite, so mtp_retry_args computes None (the MTP arguments are the same).  The pin:
        # whatever the retry hands out (None or a list), --lora is never doubled or dropped, and the
        # exact argument set the retry would build — engine_args with drafting "mtp" — keeps it once.
        cfg = q36_cfg(["--lora", ADAPTER])
        alt = mtp_retry_args(cfg, "/e/strata-native")
        if alt is not None:
            self.assertEqual(alt.count("--lora"), 1)
            self.assertEqual(alt[alt.index("--lora") + 1], ADAPTER)
        mtp = engine_args({**cfg, "drafting": "mtp"}, "/e/strata-native", announce=False)
        self.assertEqual(mtp.count("--lora"), 1)
        self.assertEqual(mtp[mtp.index("--lora") + 1], ADAPTER)
        off = engine_args({**cfg, "drafting": "off"}, "/e/strata-native", announce=False)
        self.assertEqual(off.count("--lora"), 1)


if __name__ == "__main__":
    unittest.main()

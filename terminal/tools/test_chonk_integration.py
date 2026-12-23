"""test_chonk_integration.py: the chonk.cpp patch series as an opt-in layer under the llama lane (20.12.2026).

CHONK is not a family — three vendored llama.cpp patches (VRAM-hot expert cache, async PCIe prefetch, MTP-2
rollback) ride on top of the pinned commit.  The promises these tests pin down:

* the manifest hashes match the vendored files (drift is loud, never silent);
* a chonk pack and a stock pack of the same commit never answer for each other (folder suffix + BUILD.json stamp);
* the clean-apply gate stops a dirty series before anything compiles and writes its verdict to the data folder;
* the apply is idempotent per run (a previous run's applied series never breaks the next gate);
* model-support commits made on top of the base survive the apply step's tree cleanup.

The real-pin gate against llama.cpp itself needs the network and runs only with STRATA_CHONK_NET_TEST=1.

    python -m unittest tools.test_chonk_integration -v        (from terminal/)
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))                       # terminal/

from strata_control import engine_component as ec          # noqa: E402
from strata_control import llama_engine as le              # noqa: E402
from strata_control import shape_engine as se              # noqa: E402

SHA = "6790357d4f99d81e3ead72b4e7f64e33467d6066"


class ChonkSeries(unittest.TestCase):
    """The vendored files and their manifest, no git needed."""

    def test_the_vendored_series_hashes_to_its_manifest(self):
        from tools import llama_commit_build as tool
        series = tool.chonk_series()
        self.assertEqual([e["name"] for e in series],
                         ["chonk-v1.1", "chonk-v2-broadening", "chonk-v2-sniper"],
                         "the apply order is part of the contract")

    def test_a_changed_vendored_patch_is_loud(self):
        from tools import llama_commit_build as tool
        real = tool.chonk_series()[0]["path"]
        with tempfile.TemporaryDirectory() as td:
            quiet = dict(tool.chonk_series()[0])
            quiet["path"] = Path(td) / "tampered.patch"
            quiet["path"].write_text("not the vendored bytes\n", encoding="utf-8")
            # chonk_series reads from CHONK_DIR; simulate drift by pointing the dir at the tampered copy
            with mock.patch.object(tool, "CHONK_DIR", Path(td)):
                (Path(td) / "chonk_patches.json").write_text(json.dumps(
                    {"series": [{"name": "x", "file": "tampered.patch", "sha256": "0" * 64}]}), encoding="utf-8")
                with self.assertRaises(tool.BuildError) as got:
                    tool.chonk_series()
        self.assertIn("hashes to", str(got.exception))
        _ = real  # the real file stays untouched

    def test_folder_name_and_rule_carry_the_chonk_suffix(self):
        name = le.folder_name(13235, "12", chonk=True)
        self.assertEqual(name, "13235-chonk1-linux-x86_64-cuda12")
        m = re.fullmatch(le.FOLDER_RE, name)
        self.assertIsNotNone(m)
        self.assertEqual((m.group(1), m.group(2)), ("13235", "12"))   # group indices must not move
        self.assertTrue(re.fullmatch(le.FOLDER_RE, le.folder_name(13235, "12")))

    def test_chonk_requested_reads_the_environment(self):
        self.assertTrue(le.chonk_requested({"STRATA_CHONK": "1"}))
        self.assertTrue(le.chonk_requested({"STRATA_CHONK": "true"}))
        self.assertFalse(le.chonk_requested({}))
        self.assertFalse(le.chonk_requested({"STRATA_CHONK": "0"}))


class ChonkPacks(unittest.TestCase):
    """Installed packs: a chonk pack of the pin is not the stock pack of the pin."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        mock.patch.dict(os.environ, {ec.ENV_DIR: str(Path(self.tmp.name) / "components")}).start()
        self.addCleanup(mock.patch.stopall)
        self.engine = se.root(se.MINICPM5_SHAPE) / "engine"
        self.engine.mkdir(parents=True)

    def pack(self, name: str, *, commit: str | None = None, chonk: list[str] | None = None) -> Path:
        folder = self.engine / name
        folder.mkdir(parents=True)
        (folder / "llama-server").write_text("binary")
        (folder / se.exe_name(se.MINICPM5_SHAPE)).write_bytes(le._wrapper_source().read_bytes())
        (folder / se.exe_name(se.MINICPM5_SHAPE)).chmod(0o755)
        m = re.fullmatch(le.FOLDER_RE, name)
        self.assertIsNotNone(m, f"{name} does not match FOLDER_RE")
        files = [{"path": p.name, "sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
                  "bytes": p.stat().st_size} for p in sorted(folder.iterdir())]
        (folder / ec.MANIFEST).write_text(json.dumps(
            le.manifest_dict(se.MINICPM5_SHAPE, int(m.group(1)), m.group(2), files, archs=["sm_86"])), encoding="utf-8")
        stamp = {"version": m.group(1), "shape": se.MINICPM5_SHAPE, "source": f"llama.cpp b{m.group(1)}",
                 "cuda": m.group(2), "archs": ["sm_86"], "portable": bool(commit)}
        if commit:
            stamp.update({"commit": commit, "ref": commit})
        if chonk:
            stamp["chonk"] = chonk
        (folder / "BUILD.json").write_text(json.dumps(stamp), encoding="utf-8")
        return folder

    def test_installed_commit_demands_the_requested_variant(self):
        stock = self.pack("13235-linux-x86_64-cuda12", commit=SHA)
        chonk = self.pack("13235-chonk1-linux-x86_64-cuda12", commit=SHA, chonk=["chonk-v1.1"])
        self.assertEqual(le.installed_commit(se.MINICPM5_SHAPE, SHA, chonk=True)[2], chonk)
        self.assertEqual(le.installed_commit(se.MINICPM5_SHAPE, SHA, chonk=False)[2], stock)

    def test_a_lone_chonk_pack_never_answers_a_stock_request(self):
        self.pack("13235-chonk1-linux-x86_64-cuda12", commit=SHA, chonk=["chonk-v1.1"])
        self.assertIsNone(le.installed_commit(se.MINICPM5_SHAPE, SHA, chonk=False))

    def test_old_packs_without_a_chonk_member_answer_stock_requests(self):
        """BUILD.json of 0.2.34 has no chonk member at all — stock requests must still find them."""
        stock = self.pack("13235-linux-x86_64-cuda12", commit=SHA)
        self.assertEqual(le.installed_commit(se.MINICPM5_SHAPE, SHA, chonk=False)[2], stock)

    def test_completeness_names_the_chonk_stamp_as_the_reason(self):
        from tools import llama_commit_build as tool
        chonk = self.pack("13235-chonk1-linux-x86_64-cuda12", commit=SHA, chonk=["chonk-v1.1"])
        why = tool.completeness(chonk, se.MINICPM5_SHAPE, SHA, ["sm_86"], chonk=False)
        self.assertIn("chonk", why)
        stock = self.pack("13236-linux-x86_64-cuda12", commit=SHA)
        why = tool.completeness(stock, se.MINICPM5_SHAPE, SHA, ["sm_86"], chonk=True)
        self.assertIn("chonk", why)

    def test_ensure_commit_reuses_the_matching_chonk_pack_only(self):
        chonk = self.pack("13235-chonk1-linux-x86_64-cuda12", commit=SHA, chonk=["chonk-v1.1"])
        with mock.patch.object(le, "_verify", return_value="version ok"), \
                mock.patch.object(le.subprocess, "Popen", side_effect=AssertionError("must not rebuild")):
            got = le.ensure_commit(se.MINICPM5_SHAPE, SHA, say=lambda _m: None, archs=("86",), chonk=True)
        self.assertEqual(got, chonk)

    def test_ensure_commit_asks_the_tool_for_chonk_when_only_a_stock_pack_exists(self):
        self.pack("13235-linux-x86_64-cuda12", commit=SHA)
        seen: list[list[str]] = []

        class P:
            stdout = iter([])

            def wait(self):
                return 0

        def fake(cmd, *a, **kw):
            seen.append(list(cmd))
            return P()

        with mock.patch.object(le.subprocess, "Popen", side_effect=fake), \
                mock.patch.object(le, "_verify", return_value="version ok"):
            with self.assertRaises(OSError):        # the fake built nothing — the point is the command
                le.ensure_commit(se.MINICPM5_SHAPE, SHA, say=lambda _m: None, archs=("86",), chonk=True)
        self.assertEqual(len(seen), 1)
        self.assertIn("--chonk", seen[0])


class ChonkApplyGate(unittest.TestCase):
    """A synthetic git tree: the gate, the apply, the verdict file, and idempotency."""

    def setUp(self):
        from tools import llama_commit_build as tool
        self.tool = tool
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.repo = Path(self.tmp.name) / "src"
        self.data = Path(self.tmp.name) / "data"
        self.repo.mkdir()
        self.git("init", "-q")
        (self.repo / "a.txt").write_text("one\n", encoding="utf-8")
        self.git("add", "a.txt")
        self.git("-c", "user.email=t@local", "-c", "user.name=t", "commit", "-q", "-m", "base")

    def git(self, *args):
        subprocess.run(["git", "-C", str(self.repo), *args], check=True, capture_output=True, text=True)

    def git_out(self, *args):
        return subprocess.run(["git", "-C", str(self.repo), *args], check=True, capture_output=True, text=True).stdout

    def patch_file(self, name: str, body: str) -> dict:
        path = Path(self.tmp.name) / name
        path.write_text(body, encoding="utf-8")
        return {"name": name, "path": path}

    TOUCH_A = ("diff --git a/a.txt b/a.txt\n--- a/a.txt\n+++ b/a.txt\n@@ -1 +1 @@\n-one\n+two\n")
    ADD_B = ("diff --git a/b.txt b/b.txt\nnew file mode 100644\n--- /dev/null\n+++ b/b.txt\n@@ -0,0 +1 @@\n+chonk\n")
    BROKEN = "diff --git a/a.txt b/a.txt\n--- a/a.txt\n+++ b/a.txt\n@@ -1 +1 @@\n-three\n+four\n"

    def test_gate_then_apply_and_idempotent_rerun(self):
        series = [self.patch_file("p1.patch", self.TOUCH_A), self.patch_file("p2.patch", self.ADD_B)]
        names = self.tool.apply_chonk(self.repo, lambda _m: None, data_dir=self.data, series=series)
        self.assertEqual(names, ["p1.patch", "p2.patch"])
        self.assertEqual((self.repo / "a.txt").read_text(), "two\n")
        self.assertTrue((self.repo / "b.txt").is_file())
        # second run: the first run's applied bytes must not break the gate
        names = self.tool.apply_chonk(self.repo, lambda _m: None, data_dir=self.data, series=series)
        self.assertEqual(names, ["p1.patch", "p2.patch"])
        verdicts = sorted(self.data.glob("chonk-apply-*.json"))
        self.assertTrue(verdicts)
        self.assertEqual(json.loads(verdicts[-1].read_text())["verdict"], "clean")

    def test_a_dirty_series_stops_loudly_and_writes_the_failed_verdict(self):
        series = [self.patch_file("bad.patch", self.BROKEN)]
        with self.assertRaises(self.tool.BuildError) as got:
            self.tool.apply_chonk(self.repo, lambda _m: None, data_dir=self.data, series=series)
        self.assertIn("chonk gate", str(got.exception))
        self.assertIn("no stock build is substituted", str(got.exception))
        verdicts = list(self.data.glob("chonk-apply-*.json"))
        self.assertEqual(len(verdicts), 1)
        doc = json.loads(verdicts[0].read_text())
        self.assertEqual(doc["verdict"], "failed")
        self.assertEqual(doc["patch"], "bad.patch")
        self.assertEqual((self.repo / "a.txt").read_text(), "one\n")   # nothing was touched

    def test_a_late_bad_patch_rolls_the_earlier_ones_back(self):
        """The series is incremental; a failing patch must leave NO residue for a later stock build."""
        series = [self.patch_file("p1.patch", self.TOUCH_A), self.patch_file("p2.patch", self.ADD_B),
                  self.patch_file("bad.patch", self.BROKEN)]
        with self.assertRaises(self.tool.BuildError):
            self.tool.apply_chonk(self.repo, lambda _m: None, data_dir=self.data, series=series)
        self.assertEqual((self.repo / "a.txt").read_text(), "one\n")   # p1's change rolled back
        self.assertFalse((self.repo / "b.txt").exists())               # p2's new file removed
        self.assertEqual(self.git_out("status", "--porcelain").strip(), "")

    def test_model_support_commits_survive_the_apply_cleanup(self):
        # a model-support commit on top of base (what llama_builder's table does)
        (self.repo / "model.cpp").write_text("support\n", encoding="utf-8")
        self.git("add", "model.cpp")
        self.git("-c", "user.email=t@local", "-c", "user.name=t", "commit", "-q", "-m", "model support")
        # plus uncommitted dirt from an interrupted earlier apply
        (self.repo / "leftover.txt").write_text("dirt\n", encoding="utf-8")
        series = [self.patch_file("p1.patch", self.TOUCH_A)]
        self.tool.apply_chonk(self.repo, lambda _m: None, data_dir=self.data, series=series)
        self.assertEqual((self.repo / "model.cpp").read_text(), "support\n")   # the commit is intact
        self.assertFalse((self.repo / "leftover.txt").exists())                # the dirt is gone
        self.assertEqual((self.repo / "a.txt").read_text(), "two\n")


class ChonkRealPinGate(unittest.TestCase):
    """The proof against llama.cpp itself: the vendored series matches the manifest's verdict for the lane's pin.

    The manifest carries applies_to_current_pin (true = the series must apply clean; false = upstream chonk
    has not caught up with our pin and the first check MUST fail loudly). Needs the network; runs only with
    STRATA_CHONK_NET_TEST=1 (the battery stays offline-safe)."""

    def test_the_series_applies_clean_onto_the_lane_pin(self):
        if os.environ.get("STRATA_CHONK_NET_TEST") != "1":
            self.skipTest("set STRATA_CHONK_NET_TEST=1 to check the vendored series against the real pin")
        from tools import llama_commit_build as tool
        pin = le.LLAMA_PIN["ref"]
        self.assertTrue(pin, "the lane must carry a pin for this proof")
        with tempfile.TemporaryDirectory() as td:
            repo = Path(td) / "llama"
            repo.mkdir()
            run = lambda *a: subprocess.run(["git", "-C", str(repo), *a], check=True, capture_output=True, text=True)
            run("init", "-q")
            run("remote", "add", "origin", "https://github.com/ggml-org/llama.cpp.git")
            run("fetch", "-q", "--depth", "1", "origin", pin)
            run("checkout", "-q", "FETCH_HEAD")
            manifest = json.loads((tool.CHONK_DIR / "chonk_patches.json").read_text(encoding="utf-8"))
            expect_clean = bool(manifest.get("applies_to_current_pin", True))
            for entry in tool.chonk_series():
                # the series is incremental: each patch is checked against the tree its predecessors produced
                check = subprocess.run(["git", "-C", str(repo), "apply", "--check", str(entry["path"])],
                                       capture_output=True, text=True)
                if not expect_clean:
                    self.assertNotEqual(check.returncode, 0,
                                        f"manifest says the series is incompatible with pin {pin[:9]}, yet "
                                        f"{entry['name']} applies — upstream rebased? re-vendor and flip the flag")
                    return
                self.assertEqual(check.returncode, 0,
                                 f"{entry['name']} does not apply to pin {pin[:9]}: {check.stderr[:400]}")
                subprocess.run(["git", "-C", str(repo), "apply", str(entry["path"])], check=True,
                               capture_output=True, text=True)


if __name__ == "__main__":
    unittest.main()

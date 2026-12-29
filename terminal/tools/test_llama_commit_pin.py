"""test_llama_commit_pin.py: the llama.cpp lane pinned to ONE commit (13.12.2026, Bienenelfe1).

A family whose model support is in llama.cpp's master but in no release runs on a compiled commit pack. The three
things that keep that pack alive next to the daily release fetches, and the two things that must stay as they were:

    python -m unittest tools.test_llama_commit_pin -v        (from terminal/)
"""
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

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from strata_control import engine_component as ec            # noqa: E402
from strata_control import llama_engine as le                # noqa: E402
from strata_control import shape_engine as se                # noqa: E402

SHA = "6790357d4f99d81e3ead72b4e7f64e33467d6066"


class PinnedLane(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        mock.patch.dict(os.environ, {ec.ENV_DIR: str(Path(self.tmp.name) / "components")}).start()
        self.addCleanup(mock.patch.stopall)
        self.engine = se.root(se.MINICPM5_SHAPE) / "engine"
        self.engine.mkdir(parents=True)

    def pack(self, name: str, *, commit: str | None = None, ref: str | None = None) -> Path:
        """An installed package of the shape, shaped like the real ones: manifest over every file, BUILD.json stamp."""
        folder = self.engine / name
        folder.mkdir(parents=True)
        (folder / "llama-server").write_text("binary")
        (folder / se.exe_name(se.MINICPM5_SHAPE)).write_bytes(le._wrapper_source().read_bytes())   # the checkout's own wrapper
        (folder / se.exe_name(se.MINICPM5_SHAPE)).chmod(0o755)      # verify() wants the entrypoint executable
        m = re.fullmatch(le.FOLDER_RE, name)
        self.assertIsNotNone(m, f"{name} does not match FOLDER_RE")
        files = [{"path": p.name, "sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
                  "bytes": p.stat().st_size} for p in sorted(folder.iterdir())]
        (folder / ec.MANIFEST).write_text(json.dumps(
            le.manifest_dict(se.MINICPM5_SHAPE, int(m.group(1)), m.group(2), files, archs=["sm_86"])), encoding="utf-8")
        stamp = {"version": m.group(1), "shape": se.MINICPM5_SHAPE, "source": f"llama.cpp b{m.group(1)}",
                 "cuda": m.group(2), "archs": ["sm_86"], "portable": False}
        if commit:
            stamp.update({"commit": commit, "ref": ref or commit, "portable": True})
        (folder / "BUILD.json").write_text(json.dumps(stamp), encoding="utf-8")
        return folder

    # ---------------------------------------------------------------- the release path stays as it was

    def test_prune_still_keeps_the_two_newest_packs(self):
        kept = [self.pack("300-linux-x86_64-cuda12"), self.pack("400-linux-x86_64-cuda12")]
        gone = [self.pack("100-linux-x86_64-cuda12"), self.pack("200-linux-x86_64-cuda12")]
        le.prune(se.MINICPM5_SHAPE, say=lambda _m: None)
        for folder in kept:
            self.assertTrue(folder.is_dir(), f"{folder.name} was dropped")
        for folder in gone:
            self.assertFalse(folder.exists(), f"{folder.name} survived the KEEP rule")

    def test_ensure_without_a_pin_fetches_the_newest_release(self):
        """No pin, no installed pack: the release path runs exactly as before (the network is mocked, nothing fetched)."""
        assets = {"llama-b13171-bin-ubuntu-cuda-12.8-x64.tar.gz": "https://example.invalid/a.tar.gz",
                  "cudart-llama-b13171-bin-ubuntu-cuda-12.8-x64.tar.gz": "https://example.invalid/b.tar.gz"}
        with mock.patch.object(le, "LLAMA_PIN", {"ref": None}), \
                mock.patch.object(le, "newest_release", return_value=("b13171", assets)) as newest, \
                mock.patch.object(le, "_extract") as extract, \
                mock.patch.object(le, "_verify", return_value="version: 1.1.1-dev (build 13171)"):
            folder = le.ensure(se.MINICPM5_SHAPE, say=lambda _m: None)
        newest.assert_called_once()
        self.assertEqual(folder.name, "13171-linux-x86_64-cuda12")
        self.assertTrue(extract.called)

    # ---------------------------------------------------------------- the pin

    def test_installed_commit_finds_the_pack_and_ignores_release_packs(self):
        self.pack("13171-linux-x86_64-cuda12")                       # a fetched release: no commit member
        commit_pack = self.pack("13235-linux-x86_64-cuda12", commit=SHA)
        self.assertEqual(le.installed_commit(se.MINICPM5_SHAPE, "6790357")[2], commit_pack)
        self.assertEqual(le.installed_commit(se.MINICPM5_SHAPE, SHA)[2], commit_pack)
        self.assertIsNone(le.installed_commit(se.MINICPM5_SHAPE, "deadbee"))
        self.assertIsNone(le.installed_commit(se.MINICPM5_SHAPE, "6790357", cuda_major="13"))

    def test_prune_never_drops_a_commit_pack_holding_the_lane(self):
        """A newer release pack must not remove the compiled commit the pinned family needs."""
        commit_pack = self.pack("13235-linux-x86_64-cuda12", commit=SHA)
        releases = [self.pack(f"{n}-linux-x86_64-cuda12") for n in (13100, 13200, 13300)]
        le.prune(se.MINICPM5_SHAPE, say=lambda _m: None)
        self.assertTrue(commit_pack.is_dir(), "the commit pack was pruned")
        self.assertTrue(releases[2].is_dir() and releases[1].is_dir(), "the two newest releases must stay")
        self.assertFalse(releases[0].exists(), "the oldest release should still go")

    def test_prune_never_drops_the_pinned_folder(self):
        pinned = self.pack("13171-linux-x86_64-cuda12")
        le._pin(se.root(se.MINICPM5_SHAPE), pinned.name)
        for n in (13200, 13300, 13400):
            self.pack(f"{n}-linux-x86_64-cuda12")
        le.prune(se.MINICPM5_SHAPE, say=lambda _m: None)
        self.assertTrue(pinned.is_dir(), "the pinned pack was pruned")
        self.assertEqual(le.pinned_build(se.MINICPM5_SHAPE)[2], pinned)

    def test_ensure_answers_with_the_pinned_pack_and_never_asks_github(self):
        """The release path used by MiniCPM5 and Nanbeige leaves a pinned lane alone: no fetch, no re-pin, no prune.
        Tested as the plain (non-live) pin: a live pin is the LivePin class below."""
        commit_pack = self.pack("13235-linux-x86_64-cuda12", commit=SHA)
        le._pin(se.root(se.MINICPM5_SHAPE), commit_pack.name)
        with mock.patch.dict(le.LLAMA_PIN, {"ref": SHA, "live": False}), \
                mock.patch.object(le, "newest_release", side_effect=AssertionError("the release path must not run")), \
                mock.patch.object(le, "_extract", side_effect=AssertionError("nothing may be downloaded")):
            folder = le.ensure(se.MINICPM5_SHAPE, say=lambda _m: None)
        self.assertEqual(folder, commit_pack)

    def test_ensure_commit_reuses_the_installed_pack_without_building(self):
        commit_pack = self.pack("13235-linux-x86_64-cuda12", commit=SHA)
        with mock.patch.object(le.subprocess, "Popen", side_effect=AssertionError("nothing may be compiled")), \
                mock.patch.object(le, "_verify", return_value="version: 1.1.1-dev (build 92, commit 6790357)") as verify:
            folder = le.ensure_commit(se.MINICPM5_SHAPE, "6790357", say=lambda _m: None, archs=("86",))
        self.assertEqual(folder, commit_pack)
        verify.assert_called_once()
        self.assertEqual(ec.pinned_folder(se.root(se.MINICPM5_SHAPE)), commit_pack.name)

    def test_ensure_commit_fails_loudly_and_keeps_the_release_path_closed(self):
        """A failed compile is an OSError with the tool's own line: no silent fallback to a release pack."""
        def fake(cmd, **_kw):
            class P:
                stdout = iter(["cmake: error: no CUDA toolkit"])
                def wait(self):
                    return 1
            return P()
        with mock.patch.object(le.subprocess, "Popen", side_effect=fake), \
                mock.patch.object(le, "newest_release", side_effect=AssertionError("no fallback to a release")):
            with self.assertRaises(OSError) as got:
                le.ensure_commit(se.MINICPM5_SHAPE, "6790357", say=lambda _m: None, archs=("86",))
        self.assertIn("no CUDA toolkit", str(got.exception))
        self.assertEqual([], [f.name for f in self.engine.iterdir()])

    def test_folder_name_matches_the_folder_rule(self):
        self.assertTrue(re.fullmatch(le.FOLDER_RE, le.folder_name(13235, "12")))

    def test_the_idempotency_gate_notices_a_wrapper_that_is_no_longer_the_checkout_s(self):
        """The pack hashes its protocol wrapper; when the checkout's wrapper has moved on, the pack is re-staged
        (the compile is a no-op) instead of serving the fork's old glue.  terminal/tools/strata-minicpm5 is edited
        on its own lane, so this is the path that keeps a compiled pack in step with it."""
        from tools import llama_commit_build as tool
        folder = self.pack("13235-linux-x86_64-cuda12", commit=SHA)
        self.assertEqual(tool.completeness(folder, se.MINICPM5_SHAPE, SHA, ["sm_86"]), "")
        newer = Path(self.tmp.name) / "wrapper-of-a-later-checkout"
        newer.write_text("#!/usr/bin/env python3\n# a newer wrapper\n", encoding="utf-8")
        with mock.patch.object(le, "_wrapper_source", return_value=newer):
            why = tool.completeness(folder, se.MINICPM5_SHAPE, SHA, ["sm_86"])
        self.assertIn("protocol wrapper", why)

    def test_ensure_commit_re_stages_the_glue_without_touching_llama_cpp(self):
        """A pack whose protocol wrapper predates the checkout must not drag llama.cpp through a recompile.
        22.12.2026, on a 4 GB laptop: that repackage died on
        "the pack needs libraries that are nowhere: libcublas.so.12,
        libcublasLt.so.12, libcudart.so.12" although the installed pack of that very commit was complete and had
        served the family the day before - the toolkit is not on that PC's loader path, so ldd cannot resolve what
        the pack already carries.  ensure_commit copies the checkout's wrapper in and re-hashes the manifest (the
        start path verifies every file with full=True); the build tool stays shut."""
        folder = self.pack("13235-linux-x86_64-cuda12", commit=SHA)
        newer = Path(self.tmp.name) / "wrapper-of-a-later-checkout"
        newer.write_text("#!/usr/bin/env python3\n# a newer wrapper\n", encoding="utf-8")
        called = []

        def fake_popen(cmd, **_kw):
            called.append(cmd)
            raise AssertionError("the build tool must not run when only the wrapper moved")

        with mock.patch.object(le, "_wrapper_source", return_value=newer), \
                mock.patch.object(le.subprocess, "Popen", side_effect=fake_popen), \
                mock.patch.object(le, "_verify", return_value=""):
            got = le.ensure_commit(se.MINICPM5_SHAPE, "6790357", say=lambda _m: None, archs=("86",))
        self.assertEqual(folder, got)
        self.assertEqual([], called, "no compile, no repackage")
        exe = folder / se.exe_name(se.MINICPM5_SHAPE)
        self.assertEqual(newer.read_bytes(), exe.read_bytes())
        entries = {str(i.get("path")): i for i in json.loads((folder / ec.MANIFEST).read_text())["files"]}
        self.assertEqual(entries[str(exe.name)]["sha256"], le._sha256(exe))
        self.assertTrue(os.access(exe, os.X_OK))

    def test_wrapper_is_current_compares_bytes(self):
        folder = self.pack("13235-linux-x86_64-cuda12", commit=SHA)
        self.assertTrue(le.wrapper_is_current(folder, se.MINICPM5_SHAPE))
        (folder / se.exe_name(se.MINICPM5_SHAPE)).write_text("# older\n", encoding="utf-8")
        self.assertFalse(le.wrapper_is_current(folder, se.MINICPM5_SHAPE))
        self.assertFalse(le.wrapper_is_current(Path(self.tmp.name) / "missing", se.MINICPM5_SHAPE))


class RefResolution(unittest.TestCase):
    """What the one argument of build_commit may name (13.12.2026): a llama.cpp build NUMBER, a pull request,
    or any ordinary SHA/tag/branch.  A PR head lives under refs/pull/<n>/head, which an ordinary clone never
    fetches, so the tool has to fetch it by name - and a number has to be walked on master, because only release
    points carry a b<n> tag."""

    def setUp(self):
        from tools import llama_commit_build as lcb
        self.lcb = lcb
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        root = Path(self.tmp.name)
        self.env = dict(os.environ, GIT_AUTHOR_NAME="t", GIT_AUTHOR_EMAIL="t@t",
                        GIT_COMMITTER_NAME="t", GIT_COMMITTER_EMAIL="t@t")

        def g(*args, cwd=None):
            return subprocess.run(["git", *args], cwd=str(cwd or root), env=self.env,
                                  capture_output=True, text=True, errors="replace")

        self.g = g
        origin = root / "origin.git"
        g("init", "-q", "--bare", "-b", "master", str(origin))
        work = root / "work"
        g("init", "-q", "-b", "master", str(work))
        g("remote", "add", "origin", str(origin), cwd=work)
        self.shas = []
        for i in range(5):
            (work / f"f{i}").write_text(str(i), encoding="utf-8")
            g("add", "-A", cwd=work)
            g("commit", "-qm", f"c{i}", cwd=work)
            self.shas.append(g("rev-parse", "HEAD", cwd=work).stdout.strip())
        g("push", "-q", "origin", "master", cwd=work)
        # a pull request head, the way GitHub serves one
        (work / "pr").write_text("pr", encoding="utf-8")
        g("add", "-A", cwd=work)
        g("commit", "-qm", "the pr head", cwd=work)
        self.pr_sha = g("rev-parse", "HEAD", cwd=work).stdout.strip()
        g("push", "-q", "origin", f"HEAD:refs/pull/9/head", cwd=work)
        self.src = root / "src"
        g("clone", "-q", str(origin), str(self.src))
        self.silent = lambda _m: None

    def test_a_bare_number_is_the_master_commit_with_that_count(self):
        sha = self.lcb.commit_by_number(self.src, 3, self.silent)
        self.assertEqual(self.shas[2], sha, "build 3 must be the third commit of master")
        self.assertEqual("3", self.g("rev-list", "--count", sha, cwd=self.src).stdout.strip())

    def test_a_release_tag_shortens_the_walk(self):
        self.g("tag", "b4", self.shas[3], cwd=self.src)
        self.assertEqual(self.shas[3], self.lcb.commit_by_number(self.src, 4, self.silent))

    def test_a_number_past_the_end_is_refused_not_guessed(self):
        with self.assertRaises(self.lcb.BuildError):
            self.lcb.commit_by_number(self.src, 999, self.silent)

    def test_a_pull_request_head_is_fetched_by_name(self):
        for spelling in ("#9", "pr:9", "pull/9/head"):
            self.assertEqual(self.pr_sha, self.lcb.resolve_ref(self.src, spelling, self.silent),
                             f"{spelling} must reach the PR head")

    def test_a_reused_tree_is_checked_out_to_the_resolved_commit(self):
        """The bug the daily build exposed (17.12.2026): the docstring promised 'fetch + checkout' but the
        reused tree only fetched - the second build compiled the commit the tree happened to sit on, not the
        resolved one. A real git fixture, because a mock would have repeated the promise instead of the work."""
        self.g("checkout", "-q", self.shas[1], cwd=self.src)
        self.lcb.checkout(self.src, self.shas[4], self.silent)
        self.assertEqual(self.shas[4], self.g("rev-parse", "HEAD", cwd=self.src).stdout.strip(),
                         "the tree must end on the resolved commit, not where it was left")

    def test_a_stale_local_branch_is_refreshed_before_it_is_answered(self):
        """The stale-cache bug (17.12.2026): the build cache held a master ref from days ago; probe() answered
        from it, the fetch never ran, and the 'live pin' built the OLD tip (llama-server 1.1.1-dev instead
        of the current master).  A ref that can move must be fetched before it is answered — loud, never
        quietly from the cache."""
        work2 = Path(self.tmp.name) / "work2"
        self.g("clone", "-q", str(Path(self.tmp.name) / "origin.git"), str(work2))
        (work2 / "new").write_text("n", encoding="utf-8")
        self.g("add", "-A", cwd=work2)
        self.g("commit", "-qm", "moved on", cwd=work2)
        new_tip = self.g("rev-parse", "HEAD", cwd=work2).stdout.strip()
        self.g("push", "-q", "origin", "master", cwd=work2)
        # the clone's local master is still where the fixture left it
        sha = self.lcb.resolve_ref(self.src, "master", self.silent)
        self.assertEqual(new_tip, sha, "master must be the FETCHED tip, not the stale cache ref")

    def test_ordinary_refs_still_work_next_to_the_new_spellings(self):
        self.assertEqual(self.shas[4], self.lcb.resolve_ref(self.src, "master", self.silent))
        self.assertEqual(self.shas[1], self.lcb.resolve_ref(self.src, self.shas[1], self.silent))
        with self.assertRaises(self.lcb.BuildError):
            self.lcb.resolve_ref(self.src, "no-such-branch-anywhere", self.silent)

    def test_resolve_mode_prints_the_commit_and_builds_nothing(self):
        """The engine's resolver call (17.12.2026): --resolve answers with the current commit of the ref and
    builds nothing — the engine needs the number before it decides whether a build is due at all."""
        import io
        from contextlib import redirect_stdout
        out = io.StringIO()
        with redirect_stdout(out):
            rc = self.lcb.main(["--ref", "master", "--resolve", "--source-dir", str(self.src),
                                "--work-dir", str(Path(self.tmp.name) / "cache")])
        self.assertEqual(0, rc)
        self.assertEqual(self.shas[4], out.getvalue().strip(), "--resolve must print only the commit SHA")
        self.assertFalse((Path(self.tmp.name) / "cache").exists(), "a resolver run creates no build tree")


class LivePin(unittest.TestCase):
    """The daily spelling of the pin (17.12.2026, user order): a live pin names a moving ref and is RESOLVED
    before anything is answered, so a stale pack recorded under that ref can never quietly serve the lane.
    Without the "live" flag every path behaves exactly as the pinned-commit path did before."""

    NEW = "7b923e6f0a1b2c3d4e5f60718293a4b5c6d7e8f9"   # a stand-in for the current tip of master

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        mock.patch.dict(os.environ, {ec.ENV_DIR: str(Path(self.tmp.name) / "components")}).start()
        self.addCleanup(mock.patch.stopall)
        self.engine = se.root(se.MINICPM5_SHAPE) / "engine"
        self.engine.mkdir(parents=True)
        self.calls = []

    def pack(self, name, commit, ref):
        folder = self.engine / name
        folder.mkdir(parents=True)
        (folder / "llama-server").write_text("binary")
        (folder / se.exe_name(se.MINICPM5_SHAPE)).write_bytes(le._wrapper_source().read_bytes())
        (folder / se.exe_name(se.MINICPM5_SHAPE)).chmod(0o755)
        files = [{"path": p.name, "sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
                  "bytes": p.stat().st_size} for p in sorted(folder.iterdir())]
        m = re.fullmatch(le.FOLDER_RE, name)
        (folder / ec.MANIFEST).write_text(json.dumps(
            le.manifest_dict(se.MINICPM5_SHAPE, int(m.group(1)), m.group(2), files, archs=["sm_86"])), encoding="utf-8")
        (folder / "BUILD.json").write_text(json.dumps(
            {"version": m.group(1), "shape": se.MINICPM5_SHAPE, "source": f"llama.cpp b{m.group(1)}",
             "cuda": m.group(2), "archs": ["sm_86"], "portable": True,
             "commit": commit, "ref": ref}), encoding="utf-8")
        return folder

    def fake_popen(self, build_side_effect=None):
        def fake(cmd, **_kw):
            self.calls.append(cmd)
            lines = list(cmd)
            if "--resolve" in cmd:
                out = iter([self.NEW])
            else:
                if build_side_effect:
                    build_side_effect()
                out = iter([self.NEW, "built"])
            class P:
                stdout = out
                def wait(self):
                    return 0
            return P()
        return fake

    def test_a_live_pin_resolves_the_branch_before_answering_and_a_stale_pack_loses(self):
        stale = self.pack("13235-linux-x86_64-cuda12", SHA, "master")

        def build():
            self.pack("13396-linux-x86_64-cuda12", self.NEW, self.NEW)

        with mock.patch.dict(le.LLAMA_PIN, {"ref": "master", "live": True}), \
                mock.patch.object(le.subprocess, "Popen", side_effect=self.fake_popen(build)), \
                mock.patch.object(le, "_verify", return_value=""):
            got = le.ensure_commit(se.MINICPM5_SHAPE, None, say=lambda _m: None, archs=("86",))
        self.assertIn("--resolve", self.calls[0], "a live pin must be resolved before anything is answered")
        self.assertIn(self.NEW, self.calls[1], "the build must be asked for the resolved tip, not for the word 'master'")
        self.assertEqual("13396-linux-x86_64-cuda12", got.name, "the stale pack recorded as 'master' must not answer")
        self.assertFalse((stale / ec.MANIFEST).is_file() and ec.pinned_folder(se.root(se.MINICPM5_SHAPE)) == stale.name,
                         "state.json must pin the current tip, not the stale pack")

    def test_a_live_pin_in_its_steady_state_answers_from_the_current_pack_without_building(self):
        current = self.pack("13396-linux-x86_64-cuda12", self.NEW, self.NEW)
        with mock.patch.dict(le.LLAMA_PIN, {"ref": "master", "live": True}), \
                mock.patch.object(le.subprocess, "Popen", side_effect=self.fake_popen()), \
                mock.patch.object(le, "_verify", return_value=""):
            got = le.ensure_commit(se.MINICPM5_SHAPE, None, say=lambda _m: None, archs=("86",))
        self.assertEqual(1, len(self.calls), "the day nothing moved: resolve once, build nothing")
        self.assertEqual(current, got)

    def test_a_plain_pin_never_calls_the_resolver_and_answers_exactly_as_before(self):
        folder = self.pack("13235-linux-x86_64-cuda12", SHA, SHA)
        with mock.patch.object(le.subprocess, "Popen", side_effect=AssertionError("a plain pin must not resolve")), \
                mock.patch.object(le, "_verify", return_value=""):
            got = le.ensure_commit(se.MINICPM5_SHAPE, SHA, say=lambda _m: None, archs=("86",))
        self.assertEqual(folder, got)

    def test_a_live_ref_that_no_resolver_can_answer_is_refused_loudly(self):
        def fake(cmd, **_kw):
            self.calls.append(cmd)
            class P:
                stdout = iter(["no-such-branch-anywhere is no commit, tag or branch"])
                def wait(self):
                    return 1
            return P()
        with mock.patch.dict(le.LLAMA_PIN, {"ref": "no-such-branch-anywhere", "live": True}), \
                mock.patch.object(le.subprocess, "Popen", side_effect=fake):
            with self.assertRaises(OSError) as got:
                le.ensure_commit(se.MINICPM5_SHAPE, None, say=lambda _m: None, archs=("86",))
        self.assertIn("no commit, tag or branch", str(got.exception))
        self.assertEqual([], [f.name for f in self.engine.iterdir()])


class DeliveryPin(unittest.TestCase):
    """0.2.34 (owner decision 18.12.2026): the delivery pin is a FIXED commit — the same version always builds
    the same llama.cpp.  The daily lane of 0.2.33 survives as the explicit override STRATA_LLAMA_LIVE."""

    def test_the_table_pin_is_a_fixed_commit_without_the_live_flag(self):
        ref, live = le.effective_pin()
        self.assertFalse(live, "the shipped pin must not be live: reproducibility per version")
        self.assertRegex(str(ref), r"^[0-9a-f]{40}$")

    def test_the_v0_2_45_delivery_pin_is_the_fresher_fixed_master(self):
        self.assertEqual(le.LLAMA_PIN["ref"], "08a6a337a7979aa632ce4720b2b9c4a7044fa3f1")
        self.assertFalse(le.LLAMA_PIN["live"])

    def test_the_environment_restores_the_live_lane(self):
        with mock.patch.dict(os.environ, {"STRATA_LLAMA_LIVE": "master"}):
            ref, live = le.effective_pin()
        self.assertEqual(ref, "master")
        self.assertTrue(live)

    def test_without_the_environment_the_table_answers(self):
        env = {k: v for k, v in os.environ.items() if k != "STRATA_LLAMA_LIVE"}
        with mock.patch.dict(os.environ, env, clear=True):
            ref, live = le.effective_pin()
        self.assertEqual(ref, le.LLAMA_PIN["ref"])
        self.assertEqual(live, bool(le.LLAMA_PIN.get("live")))


class NvccSearch(unittest.TestCase):
    """The build tool must find nvcc the way setup.py does: a machine whose CUDA toolkit lives under
    /usr/local/cuda (or CUDA_HOME) but NOT on PATH is normal here — the live pin's source build died on
    exactly that machine ('No CMAKE_CUDA_COMPILER could be found', 17.12.2026, fresh clone)."""

    def test_nvcc_under_cuda_home_is_found_off_path(self):
        from tools import llama_commit_build as lcb
        with tempfile.TemporaryDirectory() as tmp:
            toolkit = Path(tmp) / "cuda-12.8"
            (toolkit / "bin").mkdir(parents=True)
            nvcc = toolkit / "bin" / "nvcc"
            nvcc.write_text("#!/bin/sh\n")
            nvcc.chmod(0o755)
            env = {"PATH": "/nonexistent-dir", "CUDA_HOME": str(toolkit)}
            self.assertEqual(str(nvcc), lcb.find_nvcc(env))

    def test_nvcc_on_path_wins_over_cuda_home(self):
        from tools import llama_commit_build as lcb
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bindir = root / "bin"
            bindir.mkdir()
            on_path = bindir / "nvcc"
            on_path.write_text("#!/bin/sh\n")
            on_path.chmod(0o755)
            toolkit = root / "cuda-12.8"
            (toolkit / "bin").mkdir(parents=True)
            env = {"PATH": str(bindir), "CUDA_HOME": str(toolkit)}
            self.assertEqual(str(on_path), lcb.find_nvcc(env))

    def test_strata_nvcc_override_is_honoured(self):
        from tools import llama_commit_build as lcb
        with tempfile.TemporaryDirectory() as tmp:
            pick = Path(tmp) / "nvcc-explicit"
            pick.write_text("#!/bin/sh\n")
            pick.chmod(0o755)
            env = {"PATH": "/nonexistent-dir", "STRATA_NVCC": str(pick)}
            self.assertEqual(str(pick), lcb.find_nvcc(env))

    def test_no_toolkit_at_all_is_none_not_a_crash(self):
        from tools import llama_commit_build as lcb
        with mock.patch.object(lcb.shutil, "which", return_value=None), \
                mock.patch.object(lcb.Path, "glob", return_value=[]):
            env = {"PATH": "/nonexistent-dir"}
            self.assertIsNone(lcb.find_nvcc(env))

    def test_build_tree_names_the_cuda_compiler_when_nvcc_is_off_path(self):
        from tools import llama_commit_build as lcb
        calls = []
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src, build = root / "src", root / "build"
            src.mkdir()
            def fake_run(cmd, say=None, echo=True):
                calls.append(cmd)
            with mock.patch.object(lcb, "find_nvcc", return_value="/opt/cuda/bin/nvcc"), \
                    mock.patch.object(lcb, "run", side_effect=fake_run):
                lcb.build_tree(src, build, ["86"], say=lambda _m: None)
        self.assertTrue(any("-DCMAKE_CUDA_COMPILER=/opt/cuda/bin/nvcc" in c for c in calls),
                        f"cmake was called without the compiler: {calls}")
        self.assertFalse(any("-DCMAKE_CUDA_COMPILER" in c for c in calls if "/opt/cuda/bin/nvcc" not in " ".join(c)))


if __name__ == "__main__":
    unittest.main()

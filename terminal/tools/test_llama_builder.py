#!/usr/bin/env python3
# /// script
# requires-python = ">=3.12"
# dependencies = []
# ///
"""test_llama_builder.py — die gerätefreie Klasse der llama-Lane (Design 18.12.2026).

Diese Tests laufen ohne jede GPU und ohne Netzwerk: sie bauen einen Fixture-Git-Baum
(ein Mini-„llama.cpp" mit src/models/ und src/llama-arch.cpp), beantworten PR-Nummern
gegen einen lokalen Klon (refs/pull/<n>/head) und die GitHub-Merge-Status-Frage gegen
die Testnaht LLAMA_BUILDER_PR_JSON_CMD.  Die Plattform-Klasse (echtes Bauen auf einer
Vulkan-/CUDA-Karte) lebt getrennt und läuft nur, wenn die Karte da ist — ohne dieses
Gate wären Gerätefall und Logik nicht wiederholbar trennbar.

Run:  cd terminal && uv run --with pytest python -m pytest tools/test_llama_builder.py -q
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))                       # terminal/

from tools import llama_builder as LB                      # noqa: E402


def sh(cwd: Path, *cmd: str) -> str:
    proc = subprocess.run(cmd, cwd=str(cwd), capture_output=True, text=True, errors="replace")
    assert proc.returncode == 0, f"{' '.join(cmd)}: {proc.stderr.strip()}"
    return proc.stdout.strip()


def make_upstream(root: Path) -> tuple[Path, dict]:
    """A mini llama.cpp: an arch registry, one model file, a support commit M
    (adds src/models/bienenelfe1.cpp), a later commit, and a PR branch served
    under refs/pull/42/head (adds src/models/gigachat.cpp)."""
    up = root / "upstream"
    up.mkdir()
    sh(up, "git", "init", "-q", "-b", "master")
    sh(up, "git", "config", "user.email", "fixture@local")
    sh(up, "git", "config", "user.name", "fixture")
    (up / "src").mkdir()
    (up / "src" / "llama-arch.cpp").write_text('enum LLAMA_TYPE { LLAMA_TYPE_LLAMA };\n', encoding="utf-8")
    (up / "src" / "models").mkdir()
    (up / "src" / "models" / "llama.cpp").write_text("// llama\n", encoding="utf-8")
    sh(up, "git", "add", "-A")
    sh(up, "git", "commit", "-q", "-m", "init")
    (up / "src" / "models" / "bienenelfe1.cpp").write_text("// bienenelfe support\n", encoding="utf-8")
    sh(up, "git", "add", "-A")
    sh(up, "git", "commit", "-q", "-m", "model: add Bienenelfe1")
    m = sh(up, "git", "rev-parse", "HEAD")
    (up / "src" / "models" / "llama.cpp").write_text("// llama touched later\n", encoding="utf-8")
    sh(up, "git", "add", "-A")
    sh(up, "git", "commit", "-q", "-m", "later work")
    # the PR branch: forks BEFORE M, adds another model file -> merging it onto a tree
    # that also carries M is clean; a conflicting PR forks after M and edits the same file.
    sh(up, "git", "checkout", "-q", "master~2")
    (up / "src" / "models" / "gigachat.cpp").write_text("// gigachat support\n", encoding="utf-8")
    sh(up, "git", "add", "-A")
    sh(up, "git", "commit", "-q", "-m", "model: add GigaChat4")
    pr_head = sh(up, "git", "rev-parse", "HEAD")
    sh(up, "git", "update-ref", "refs/pull/42/head", pr_head)   # GitHub serves PR heads under this ref
    sh(up, "git", "checkout", "-q", "master")
    # a support commit that MODIFIES an existing file (no added file -> the marker branch stays
    # empty and the cherry-pick can genuinely conflict) and a branch that edits the same line
    (up / "src" / "models" / "llama.cpp").write_text("// llama + support A\n", encoding="utf-8")
    sh(up, "git", "add", "-A")
    sh(up, "git", "commit", "-q", "-m", "model: support A")
    support = sh(up, "git", "rev-parse", "HEAD")
    sh(up, "git", "checkout", "-q", "-b", "conflictline", "master~1")   # fork BEFORE support A
    (up / "src" / "models" / "llama.cpp").write_text("// llama + support B (different hand)\n", encoding="utf-8")
    sh(up, "git", "add", "-A")
    sh(up, "git", "commit", "-q", "-m", "clash")
    sh(up, "git", "checkout", "-q", "master")
    return up, {"m": m, "pr_head": pr_head, "support": support}


def make_work(root: Path, up: Path) -> Path:
    work = root / "work"
    sh(root, "git", "clone", "-q", str(up), str(work))
    sh(work, "git", "config", "user.email", "fixture@local")
    sh(work, "git", "config", "user.name", "fixture")
    return work


class Fixture(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.up, self.ids = make_upstream(self.root)
        self.work = make_work(self.root, self.up)
        self.silent = lambda _m: None

    def tearDown(self):
        self._tmp.cleanup()


class RefResolution(Fixture):
    def test_a_pr_number_resolves_through_refs_pull_head(self):
        # a plain clone does not carry refs/pull/*; the resolver fetches it by name and answers its head
        sha = LB.resolve_ref(self.work, "#42", self.silent)
        self.assertEqual(sha, self.ids["pr_head"])

    def test_a_hex_ref_resolves_to_its_commit(self):
        sha = LB.resolve_ref(self.work, self.ids["m"][:9], self.silent)
        self.assertEqual(sha, self.ids["m"])


class MarkerFiles(Fixture):
    def test_the_support_commit_marks_its_new_model_file(self):
        self.assertEqual(LB.marker_files(self.work, self.ids["m"]), ["src/models/bienenelfe1.cpp"])

    def test_a_rename_commit_shows_the_new_name_not_a_modification(self):
        # --no-renames is the whole point: a9760f820 renamed Kolibri to Bienenelfe and must
        # still answer the NEW file as the marker
        (self.up / "src" / "models" / "kolibri.cpp").write_text("// old\n", encoding="utf-8")
        sh(self.up, "git", "add", "-A")
        sh(self.up, "git", "commit", "-q", "-m", "add kolibri")
        sh(self.up, "git", "mv", "src/models/kolibri.cpp", "src/models/bienenelfe9.cpp")
        sh(self.up, "git", "commit", "-q", "-m", "rename Kolibri to Bienenelfe9")
        rename = sh(self.up, "git", "rev-parse", "HEAD")
        sh(self.work, "git", "fetch", "-q", "origin")
        self.assertEqual(LB.marker_files(self.work, rename), ["src/models/bienenelfe9.cpp"])

    def test_a_commit_without_added_files_answers_empty_not_loud(self):
        # modification-only commits leave the decision to the arch registry / ancestry branch
        (self.up / "src" / "llama-arch.cpp").write_text('enum LLAMA_TYPE { LLAMA_TYPE_LLAMA, LLAMA_TYPE_X };\n', encoding="utf-8")
        sh(self.up, "git", "add", "-A")
        sh(self.up, "git", "commit", "-q", "-m", "registry only")
        mod = sh(self.up, "git", "rev-parse", "HEAD")
        sh(self.work, "git", "fetch", "-q", "origin")
        self.assertEqual(LB.marker_files(self.work, mod), [])


class NativeCheck(Fixture):
    def test_ancestor_branch_a_support_commit_inside_history_is_native(self):
        self.assertTrue(LB.is_native(self.work, "bienenelfe", self.ids["m"], self.silent))

    def test_marker_branch_a_file_on_disk_is_native_even_off_history(self):
        # move the work tree BEFORE the support commit, then plant the marker file by hand:
        # the file check sees it although the ancestry check would not
        sh(self.work, "git", "checkout", "-q", self.ids["m"] + "^")
        self.assertFalse(LB.is_native(self.work, "bienenelfe", self.ids["m"], self.silent))
        (self.work / "src" / "models" / "bienenelfe1.cpp").write_text("// planted\n", encoding="utf-8")
        self.assertTrue(LB.is_native(self.work, "bienenelfe", self.ids["m"], self.silent))

    def test_registry_branch_a_name_in_the_arch_registry_is_native(self):
        # no marker file, no ancestry: the name alone in src/llama-arch.cpp answers native
        sh(self.work, "git", "checkout", "-q", self.ids["m"] + "^")
        (self.work / "src" / "llama-arch.cpp").write_text(
            'enum LLAMA_TYPE { LLAMA_TYPE_LLAMA, LLAMA_TYPE_BIENENELFE1 };\n', encoding="utf-8")
        self.assertTrue(LB.is_native(self.work, "bienenelfe1", self.ids["m"], self.silent))

    def test_the_check_is_relative_to_the_checked_out_tree(self):
        # the same commit answers native on a tree that carries it and not-native on one that does not:
        # the verdict belongs to the BASE, never to the entry
        sh(self.work, "git", "checkout", "-q", self.ids["m"] + "^")
        self.assertFalse(LB.is_native(self.work, "bienenelfe", self.ids["m"], self.silent))
        sh(self.work, "git", "checkout", "-q", self.ids["m"])
        self.assertTrue(LB.is_native(self.work, "bienenelfe", self.ids["m"], self.silent))


class ApplyModel(Fixture):
    def test_a_native_entry_is_skipped_without_touching_the_tree(self):
        before = sh(self.work, "git", "rev-parse", "HEAD")
        verdict = LB.apply_model(self.work, "bienenelfe", self.ids["m"], self.silent)
        self.assertEqual(verdict["action"], "native")
        self.assertEqual(sh(self.work, "git", "rev-parse", "HEAD"), before)

    def test_a_missing_commit_is_cherry_picked(self):
        sh(self.work, "git", "checkout", "-q", self.ids["m"] + "^")
        verdict = LB.apply_model(self.work, "bienenelfe", self.ids["m"], self.silent)
        self.assertEqual(verdict["action"], "cherry-pick")
        self.assertTrue((self.work / "src" / "models" / "bienenelfe1.cpp").is_file())

    def test_a_cherry_pick_conflict_aborts_loudly_and_keeps_the_tree(self):
        # the support commit modifies a line that conflictline edited differently: no marker file,
        # no registry name, no ancestry -> the cherry-pick itself clashes -> loud, tree stays
        sh(self.work, "git", "checkout", "-q", "-b", "conflictline", "origin/conflictline")
        head_before = sh(self.work, "git", "rev-parse", "HEAD")
        with self.assertRaises(LB.ConflictError):
            LB.apply_model(self.work, "supmodel", self.ids["support"], self.silent)
        self.assertEqual(sh(self.work, "git", "rev-parse", "HEAD"), head_before)
        self.assertEqual(sh(self.work, "git", "status", "--porcelain"), "")   # no half-applied state

    def test_a_pr_merges_the_whole_branch_not_just_its_head(self):
        # the PR carries one commit here; the merge must be a merge (two parents), because a
        # multi-commit PR cherry-picked at its head alone would be cut short
        sh(self.work, "git", "checkout", "-q", "master")
        seam = self.root / "propen.sh"
        seam.write_text('#!/bin/sh\ncat <<\'EOF\'\n{"merged": false, "state": "open"}\nEOF\n', encoding="utf-8")
        seam.chmod(0o755)
        os.environ["LLAMA_BUILDER_PR_JSON_CMD"] = str(seam)
        try:
            verdict = LB.apply_model(self.work, "gigachat", "#42", self.silent)
        finally:
            del os.environ["LLAMA_BUILDER_PR_JSON_CMD"]
        self.assertEqual(verdict["action"], "merge-pr")
        parents = sh(self.work, "git", "rev-list", "--parents", "-n", "1", "HEAD").split()
        self.assertEqual(len(parents), 3)
        self.assertTrue((self.work / "src" / "models" / "gigachat.cpp").is_file())

    def test_a_merged_pr_is_a_loud_noop_naming_the_merge_commit(self):
        # the user's finding 18.12: PR #31306 was squash-merged; the raw PR head is not what
        # landed, so the GitHub merge status is asked BEFORE any merge attempt
        payload = json.dumps({"merged": True, "merged_at": "2026-12-10T00:00:00Z",
                              "merge_commit_sha": "cafe0000cafe0000cafe0000cafe0000cafe0000", "state": "closed"})
        seam = self.root / "prjson.sh"
        seam.write_text(f"#!/bin/sh\ncat <<'EOF'\n{payload}\nEOF\n", encoding="utf-8")
        seam.chmod(0o755)
        os.environ["LLAMA_BUILDER_PR_JSON_CMD"] = str(seam)
        try:
            verdict = LB.apply_model(self.work, "gigachat", "#42", self.silent)
        finally:
            del os.environ["LLAMA_BUILDER_PR_JSON_CMD"]
        self.assertEqual(verdict["action"], "already-merged")
        self.assertIn("cafe0000", verdict["why"])
        self.assertEqual(sh(self.work, "git", "rev-parse", "HEAD"), sh(self.up, "git", "rev-parse", "master"))

    def test_an_unreachable_api_is_named_and_the_normal_path_continues(self):
        # no silent fallback: the seam fails, the tool says so and still merges the branch
        seam = self.root / "prfail.sh"
        seam.write_text("#!/bin/sh\nexit 1\n", encoding="utf-8")
        seam.chmod(0o755)
        os.environ["LLAMA_BUILDER_PR_JSON_CMD"] = str(seam)
        try:
            verdict = LB.apply_model(self.work, "gigachat", "#42", self.silent)
        finally:
            del os.environ["LLAMA_BUILDER_PR_JSON_CMD"]
        self.assertEqual(verdict["action"], "merge-pr")
        self.assertIn("api", verdict["why"].lower())


class DestinationMapping(unittest.TestCase):
    def test_every_backend_is_written_explicitly_on_every_configure(self):
        # a target switch must never inherit a flag from the cmake cache (review finding:
        # GPU-CUDA -> GPU-VULKAN left GGML_CUDA=ON standing)
        self.assertEqual(LB.destination_flags("CPU", ["86"]), ["-DGGML_CUDA=OFF", "-DGGML_VULKAN=OFF"])
        self.assertEqual(LB.destination_flags("GPU-VULKAN", ["86"]), ["-DGGML_CUDA=OFF", "-DGGML_VULKAN=ON"])
        cuda = LB.destination_flags("GPU-CUDA", ["86", "120"])
        self.assertIn("-DGGML_CUDA=ON", cuda)
        self.assertIn("-DGGML_VULKAN=OFF", cuda)
        self.assertIn("-DCMAKE_CUDA_ARCHITECTURES=86;120", cuda)

    def test_an_unknown_destination_is_usage_exit_2(self):
        with self.assertRaises(LB.UsageError):
            LB.destination_flags("GPU-AMD", [])


class IniTable(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def test_comments_and_inline_notes_survive_the_parse(self):
        ini = self.root / "t.ini"
        ini.write_text(
            "[build]\nbase_ref = master   ; the delivery base\ndestination = CPU\n"
            "[models]\nbienenelfe = a9760f8203f648e68aa1abcbcad3529857278070   ; already standard (base d7461c9a3, 2026-12-17)\n"
            "gigachat = 32767\n", encoding="utf-8")
        table = LB.read_ini(ini)
        self.assertEqual(table["destination"], "CPU")
        self.assertEqual(table["models"]["bienenelfe"], "a9760f8203f648e68aa1abcbcad3529857278070")
        self.assertEqual(table["models"]["gigachat"], "32767")

    def test_a_bad_model_name_is_usage(self):
        ini = self.root / "bad.ini"
        ini.write_text("[models]\nBad Name = abc1234\n", encoding="utf-8")
        with self.assertRaises(LB.UsageError):
            LB.read_ini(ini)


class Verdicts(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def test_verdicts_live_outside_the_table_per_base_with_hash_and_date(self):
        # the repo table is never written by the tool (a self-healing write there would
        # block setup.sh --update's git pull --ff-only); verdicts go to the data folder
        entries = {"bienenelfe": {"ref": "a9760f820", "action": "native", "why": "ancestor of base"}}
        path = LB.write_verdicts(self.root, "d7461c9a3" * 5, entries)
        data = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(data["base"], "d7461c9a3" * 5)
        self.assertIn("date", data)
        self.assertEqual(data["entries"]["bienenelfe"]["action"], "native")
        self.assertIn("d7461c9a3", path.name)      # one verdict file per base ref


if __name__ == "__main__":
    unittest.main()

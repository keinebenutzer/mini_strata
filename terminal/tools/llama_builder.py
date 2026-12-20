#!/usr/bin/env python3
# /// script
# requires-python = ">=3.12"
# dependencies = []
# ///
"""llama_builder.py — the llama.cpp lane of mini_strata as DATA: a model table plus a self-healing check.

Why this exists (design 18.12.2026, `docs` of the llama-builder project): until now one llama.cpp ref was one
code change in the lane.  The durable form is a table — `name = commit-or-PR-number` — plus a check that asks,
relative to the ACTUAL checked-out base, whether a model is already standard upstream.  A new model support is
one line; an entry upstream has long carried heals itself (verdict `native`, nothing applied).

The proven semantics are the llama-builder bash core's (measured on a CPU box, 17./18.12.2026), ported to Python because mini_strata
is the delivered product (one clone on every target machine):
  * a pure number is a GitHub pull request (`refs/pull/<n>/head`), hex >= 7 is a commit;
  * a PR merges as the WHOLE branch (a head-only cherry-pick cuts multi-commit PRs short); its GitHub merge
    status is asked BEFORE any merge attempt (finding 18.12: a squash-merged PR's raw head is not what landed);
  * a missing commit is cherry-picked; a conflict aborts LOUDLY and the tree stays as it was;
  * every cmake configure writes ALL backend flags explicitly (a target switch must not inherit GGML_CUDA=ON
    from the cmake cache);
  * exit codes: 0 ok · 1 general · 2 usage · 3 resolve/cherry-pick conflict · 4 build · 5 verification.

State is split on purpose: the table lives in the repo and the tool NEVER writes it (a self-healing write into a
tracked file would block `setup.sh --update`, which pulls with --ff-only); the verdicts go to the data folder, one
file per base ref, carrying the base hash and the date.

Ref resolution, the fetch-before-answer rule, the source cache and the component pack are the proven
`llama_commit_build.py` machinery — this module drives it, it does not duplicate it.

Run it with uv (house convention):
    uv run terminal/tools/llama_builder.py --base <ref> [--destination CPU|GPU-CUDA|GPU-VULKAN] [--pack PATH]
The GPU-CUDA destination installs the shape's engine component exactly like llama_commit_build does (manifest,
BUILD.json, state.json pin, `--version` check); CPU and GPU-VULKAN build and verify in the build folder and can
ship a tar.gz — the component scheme (BIN_RE/FOLDER_RE) is a CUDA scheme, and no AMD path has been measured.
This tool only builds.  It never starts a serve (oberstes Gesetz).
"""

from __future__ import annotations

import argparse
import configparser
import json
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent                      # terminal/tools
sys.path.insert(0, str(HERE.parent))                        # terminal/

from strata_control import llama_engine, shape_engine      # noqa: E402
from tools import llama_commit_build as LCB                # noqa: E402

URL = LCB.URL
DEFAULT_INI = HERE / "llama_builder.ini"
DEFAULT_DATA = Path(os.path.expanduser("~/.cache/strata/llama_builder"))
#: the arch registry files a model name may already be listed in (the second native branch)
ARCH_REGISTRY = ("src/llama-arch.cpp", "include/llama-arch.h")
NAME_RE = re.compile(r"^[a-z0-9_-]+$")
HEX_RE = re.compile(r"^[0-9a-f]{7,40}$")
PR_RE = re.compile(r"^(?:#|pr[:/]?|pull/)?(\d+)(?:/head)?$")
DESTINATIONS = ("CPU", "GPU-CUDA", "GPU-VULKAN")


class BuilderError(Exception):
    """Loud by contract: every failure names itself and carries its exit code."""
    exit_code = 1


class UsageError(BuilderError):
    exit_code = 2


class ConflictError(BuilderError):
    """A ref could not be resolved, or a merge/cherry-pick clashed: the tree stays as it was."""
    exit_code = 3


class BuildFail(BuilderError):
    exit_code = 4


class VerifyFail(BuilderError):
    exit_code = 5


def say_default(msg: str) -> None:
    print(msg, flush=True)


def git(src: Path, *args: str, say=say_default, echo: bool = False) -> str:
    return LCB.run(["git", *args], cwd=src, say=say, echo=echo)


# ---------------------------------------------------------------------------------------------- the table

def read_ini(path: Path) -> dict:
    """The model table: [build] base_ref/destination/repo_url, [models] name = commit-or-PR.
    Inline `;` notes (the healed entries) survive the parse; the tool never writes this file."""
    if not path.is_file():
        raise UsageError(f"{path} does not exist (pass --ini or keep the table next to the tool)")
    cp = configparser.ConfigParser(inline_comment_prefixes=(";",), comment_prefixes=("#", ";"))
    try:
        cp.read(path, encoding="utf-8")
    except configparser.Error as exc:
        raise UsageError(f"{path}: {exc}") from exc
    models: dict[str, str] = {}
    for name, ref in cp["models"].items() if cp.has_section("models") else []:
        if not NAME_RE.fullmatch(name):
            raise UsageError(f"{path}: model name {name!r} wants [a-z0-9_-]")
        ref = str(ref).strip()
        if not ref:
            raise UsageError(f"{path}: model {name!r} has no commit or PR number")
        models[name] = ref
    build = cp["build"] if cp.has_section("build") else {}
    return {"base_ref": (build.get("base_ref") or "").strip() or None,
            "destination": (build.get("destination") or "").strip() or None,
            "repo_url": (build.get("repo_url") or "").strip() or URL,
            "models": models}


# ---------------------------------------------------------------------------------------------- refs

def resolve_ref(src: Path, ref: str, say) -> str:
    """The full commit SHA of a table entry: hex >= 7 is a commit, a pure number is GitHub pull request n
    (`#42`, `pr:42`, `pull/42/head` accepted too).  The machinery is llama_commit_build's — including the
    fetch-before-answer rule for moving refs.  A short hex is answered from the clone; when the clone does
    not know it yet, master is fetched once and the probe repeats (a commit cannot move, so no per-ref fetch)."""
    pr = LCB.PR_RE.match(ref)
    if pr and not re.fullmatch(r"[0-9a-f]{7,40}", ref):
        return LCB.resolve_ref(src, f"#{pr.group(1)}", say)
    if re.fullmatch(r"\d+", ref):
        return LCB.resolve_ref(src, f"#{ref}", say)
    if re.fullmatch(r"[0-9a-f]{7,39}", ref):
        probe = subprocess.run(["git", "rev-parse", "--verify", f"{ref}^{{commit}}"], cwd=str(src),
                               capture_output=True, text=True, errors="replace")
        if probe.returncode == 0:
            return probe.stdout.strip()
        say(f"short commit {ref} unknown in the clone: fetching master once")
        git(src, "fetch", "--force", "origin", "master", say=say)
        probe = subprocess.run(["git", "rev-parse", "--verify", f"{ref}^{{commit}}"], cwd=str(src),
                               capture_output=True, text=True, errors="replace")
        if probe.returncode != 0:
            raise ConflictError(f"{ref!r} is no commit of the clone (even after fetching master)")
        return probe.stdout.strip()
    return LCB.resolve_ref(src, ref, say)


def is_pr_ref(ref: str) -> bool:
    """A table entry asking for a pull request: a pure number (the table's rule) or a written PR form."""
    return bool(re.fullmatch(r"\d+", ref)) or bool(LCB.PR_RE.match(ref) and not re.fullmatch(r"[0-9a-f]{7,40}", ref))


# ---------------------------------------------------------------------------------------------- self-healing check

def marker_files(src: Path, commit: str) -> list[str]:
    """The paths the support commit ADDED (``--no-renames``: a rename like a9760f820 'rename Kolibri to
    Bienenelfe' still answers the NEW file).  src/models/* first; a modification-only commit answers the
    empty list — then the registry and ancestry branches decide."""
    try:
        out = git(src, "show", "--no-renames", "--name-only", "--diff-filter=A", "--format=", commit)
    except LCB.BuildError as exc:
        raise ConflictError(f"support commit {commit[:9]} is not readable in the clone: {exc}") from exc
    added = [line.strip() for line in out.splitlines() if line.strip()]
    models = [p for p in added if p.startswith("src/models/")]
    return models or added[:1]


def is_native(src: Path, name: str, commit: str, say) -> bool:
    """Is this model already carried by the CURRENTLY CHECKED-OUT tree (not by the entry)?
    Three branches, proven in the bash core: a marker file of the support commit exists on disk, OR the
    name appears in the arch registry, OR the support commit is an ancestor of HEAD."""
    for marker in marker_files(src, commit):
        if (src / marker).is_file():
            return True
    for reg in ARCH_REGISTRY:
        f = src / reg
        if f.is_file():
            try:
                if re.search(re.escape(name), f.read_text(encoding="utf-8", errors="replace"), re.IGNORECASE):
                    return True
            except OSError:
                continue
    proc = subprocess.run(["git", "merge-base", "--is-ancestor", commit, "HEAD"], cwd=str(src),
                          capture_output=True, text=True, errors="replace")
    return proc.returncode == 0


# ---------------------------------------------------------------------------------------------- PR merge status

def pr_json(nr: int) -> dict | None:
    """GitHub's PR record (merge status BEFORE any merge attempt — finding 18.12: a squash-merged PR's raw
    head is not what landed).  Test seam: LLAMA_BUILDER_PR_JSON_CMD <nr> answers the JSON.  Unreachable ->
    None (the caller says so loudly; no silent fallback)."""
    cmd = os.environ.get("LLAMA_BUILDER_PR_JSON_CMD")
    if cmd:
        proc = subprocess.run(f"{cmd} {nr}", shell=True, capture_output=True, text=True, errors="replace")
        raw = proc.stdout.strip()
    else:
        try:
            req = urllib.request.Request(f"https://api.github.com/repos/ggml-org/llama.cpp/pulls/{nr}",
                                         headers={"User-Agent": "mini-strata-llama-builder"})
            raw = urllib.request.urlopen(req, timeout=20).read().decode("utf-8", "replace")
        except Exception:                                      # noqa: BLE001 - unreachable is a named state, not a crash
            return None
    if not raw:
        return None
    try:
        data = json.loads(raw)
    except ValueError:
        return None
    return data if isinstance(data, dict) else None


# ---------------------------------------------------------------------------------------------- applying entries

def checkout_guaranteed(src: Path, sha: str, say) -> None:
    """Checkout plus the HEAD guarantee (the 13.12. llama_commit_build bug: a reused tree compiled its old
    HEAD while the pack claimed another commit): after the checkout, rev-parse HEAD must BE the sha."""
    git(src, "checkout", "--force", "-q", sha, say=say)
    head = git(src, "rev-parse", "HEAD").strip()
    if head != sha:
        raise VerifyFail(f"HEAD is {head} after checking out {sha[:9]}: the build-commit guarantee is broken")


def apply_model(src: Path, name: str, ref: str, say, tree_dirty: bool = False) -> dict:
    """One table entry against the checked-out base.  Returns the verdict {ref, action, why}; a clash raises
    ConflictError and leaves the tree exactly as it was (cherry-pick/merge aborted)."""
    is_pr = is_pr_ref(ref)
    pr_nr = int(LCB.PR_RE.match(ref).group(1)) if is_pr else None
    api_note = ""
    if is_pr:
        info = pr_json(pr_nr)
        if info is None:
            api_note = "github api unreachable: the normal merge path continues"
            say(f"  PR #{pr_nr}: merge status not obtainable (API unreachable) — going on with the normal merge attempt")
        elif info.get("merged"):
            sha_merged = str(info.get("merge_commit_sha") or "?")
            say(f"  PR #{pr_nr} IS MERGED ({info.get('merged_at')}, GitHub merge {sha_merged}) — the content is in master; "
                f"nothing to do. Use a model NAME in the table so the 'already contained' check can see it.")
            return {"ref": ref, "action": "already-merged", "why": f"GitHub merge {sha_merged}"}
        else:
            say(f"  PR #{pr_nr}: not merged (GitHub state {info.get('state')}) — regular merge attempt")
    sha = resolve_ref(src, ref, say)
    if is_native(src, name, sha, say):
        say(f"  {name}: already native in this base — skipped (self-healed)")
        return {"ref": sha, "action": "native", "why": "marker file, arch registry, or ancestor of the checked-out base"}
    if is_pr:
        prref = f"refs/remotes/origin/pr-{pr_nr}"
        proc = subprocess.run(["git", "merge", "--no-edit", "-q", prref], cwd=str(src),
                              capture_output=True, text=True, errors="replace")
        if proc.returncode == 0:
            say(f"  {name}: merged pull request #{ref} (the whole branch, head {sha[:9]})")
            return {"ref": sha, "action": "merge-pr", "why": api_note or "merged the full PR branch"}
        subprocess.run(["git", "merge", "--abort"], cwd=str(src), capture_output=True)
        if not tree_dirty:
            say(f"  {name}: merge conflict of PR #{pr_nr} against the base — building the PR branch itself "
                f"(head {sha[:9]}): the branch is consistent on its own; newer base work is NOT in it")
            checkout_guaranteed(src, sha, say)
            return {"ref": sha, "action": "pr-head", "why": "merge conflicted on a clean tree: the PR branch is the base now"}
        # the tree already carries other work: jumping to the PR branch would silently lose it
        # (user finding 17.12: two conflicting PRs do not stack). Cherry-pick the PR's commits instead.
        say(f"  {name}: PR #{pr_nr} conflicts, and the tree already carries work — cherry-picking the PR commits")
        for pc in git(src, "rev-list", "--reverse", prref).split():
            anc = subprocess.run(["git", "merge-base", "--is-ancestor", pc, "HEAD"], cwd=str(src),
                                 capture_output=True)
            if anc.returncode == 0:
                continue
            cp = subprocess.run(["git", "cherry-pick", "--no-edit", pc], cwd=str(src),
                                capture_output=True, text=True, errors="replace")
            if cp.returncode != 0:
                subprocess.run(["git", "cherry-pick", "--abort"], cwd=str(src), capture_output=True)
                raise ConflictError(
                    f"PR #{pr_nr} is incompatible with the work already applied (cherry-pick conflict at {pc[:9]}). "
                    f"The tree stays as it is — PR #{pr_nr} was NOT taken. Fix or comment out the entry {name!r} in the "
                    f"table; this clash cannot be resolved automatically.")
        return {"ref": sha, "action": "cherry-pr", "why": "PR commits cherry-picked onto the existing work"}
    proc = subprocess.run(["git", "cherry-pick", "--no-edit", sha], cwd=str(src),
                          capture_output=True, text=True, errors="replace")
    if proc.returncode != 0:
        subprocess.run(["git", "cherry-pick", "--abort"], cwd=str(src), capture_output=True)
        raise ConflictError(f"cherry-pick conflict for model {name!r} (commit {sha[:9]}) — the clone was reset. "
                            f"Fix or comment out the entry {name!r} in the table, or every run repeats the conflict.")
    say(f"  {name}: cherry-picked support commit {sha[:9]}")
    return {"ref": sha, "action": "cherry-pick", "why": "support commit applied onto the base"}


# ---------------------------------------------------------------------------------------------- destination

def destination_flags(dest: str, archs: list[str]) -> list[str]:
    """The cmake flags of a target — EVERY backend written explicitly, every configure, so a target switch
    can never inherit a flag from the cmake cache (review finding: GPU-CUDA -> GPU-VULKAN left CUDA=ON)."""
    if dest == "CPU":
        return ["-DGGML_CUDA=OFF", "-DGGML_VULKAN=OFF"]
    if dest == "GPU-CUDA":
        return ["-DGGML_CUDA=ON", "-DGGML_VULKAN=OFF", "-DCMAKE_CUDA_ARCHITECTURES=" + ";".join(archs)]
    if dest == "GPU-VULKAN":
        return ["-DGGML_CUDA=OFF", "-DGGML_VULKAN=ON"]
    raise UsageError(f"unknown destination {dest!r} (CPU | GPU-CUDA | GPU-VULKAN)")


def build_tree(src: Path, build: Path, dest: str, archs: list[str], say, jobs: int | None = None) -> None:
    """cmake + ninja for llama-server at one destination.  The configure is llama_commit_build's; the backend
    flags come from destination_flags (explicit ON/OFF for every backend)."""
    build.mkdir(parents=True, exist_ok=True)
    cmake = ["cmake", "-S", str(src), "-B", str(build), "-G", "Ninja", "-DCMAKE_BUILD_TYPE=Release",
             "-DLLAMA_CURL=OFF", *destination_flags(dest, archs)]
    if dest == "GPU-CUDA":
        nvcc = LCB.find_nvcc()
        if nvcc:
            say(f"  CUDA compiler: {nvcc}")
            cmake.append("-DCMAKE_CUDA_COMPILER=" + nvcc)
        else:
            say("  no nvcc found (PATH, STRATA_NVCC, CUDA_HOME, /usr/local/cuda*): cmake looks for it itself")
    try:
        LCB.run(cmake, say=say)
    except LCB.BuildError as exc:
        raise BuildFail(f"cmake configure failed ({dest}): {exc}") from exc
    jobs = jobs or os.cpu_count() or 4
    say(f"compiling llama-server for {dest} with {jobs} jobs (this takes several minutes)")
    try:
        LCB.run(["cmake", "--build", str(build), "-j", str(jobs), "--", "llama-server"], say=say, echo=False)
    except LCB.BuildError as exc:
        raise BuildFail(f"compilation failed ({dest}): {exc}") from exc


def verify_binary(build: Path, expect_prefix: str, say) -> Path:
    """`llama-server --version` must name the built commit (the bash core's verify_build rule: never trust
    the folder, read the binary).  Both real layouts are probed (build/bin and build)."""
    cand = [build / "bin" / "llama-server", build / "llama-server"]
    binary = next((p for p in cand if p.is_file()), None)
    if binary is None:
        raise VerifyFail("no llama-server found (build/bin/llama-server or build/llama-server)")
    out = subprocess.run([str(binary), "--version"], capture_output=True, text=True, errors="replace").stdout
    line = next((ln.strip() for ln in out.splitlines() if "commit" in ln), out.strip().splitlines()[-1] if out.strip() else "")
    if expect_prefix[:7] not in line:
        raise VerifyFail(f"the built llama-server reports {line!r}, not the checked-out commit {expect_prefix[:9]}")
    say(f"  verified: {line}")
    return binary


# ---------------------------------------------------------------------------------------------- verdicts

def write_verdicts(data_dir: Path, base_sha: str, entries: dict) -> Path:
    """One verdict file per base ref, carrying the base hash and the date.  The repo table is never written."""
    data_dir.mkdir(parents=True, exist_ok=True)
    path = data_dir / f"verdicts-{base_sha[:12]}.json"
    path.write_text(json.dumps({"base": base_sha, "date": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                                "entries": entries}, indent=1) + "\n", encoding="utf-8")
    return path


# ---------------------------------------------------------------------------------------------- main

def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="build llama.cpp from a fixed base plus the model table (self-healing)")
    ap.add_argument("--ini", default=None, help=f"the model table (default {DEFAULT_INI.name} next to this tool)")
    ap.add_argument("--base", default=None, help="the base ref of llama.cpp (default: INI [build] base_ref, else llama_engine.LLAMA_PIN)")
    ap.add_argument("--destination", default=None, help=f"one of {' | '.join(DESTINATIONS)} (default: env LLAMA_DEST, else INI)")
    ap.add_argument("--archs", default="86", help="CUDA architectures, comma separated, without sm_ (GPU-CUDA only; default 86)")
    ap.add_argument("--cuda-major", default="12", help="CUDA major of the toolkit (GPU-CUDA; default 12)")
    ap.add_argument("--shape", default=shape_engine.MINICPM5_SHAPE, help="engine component shape to install into (GPU-CUDA)")
    ap.add_argument("--work-dir", default=None, help=f"source/build cache (default {LCB.DEFAULT_WORK}); several GB on a real disk")
    ap.add_argument("--data-dir", default=None, help=f"where the verdict files go (default {DEFAULT_DATA})")
    ap.add_argument("--pack", default=None, metavar="PATH", help="also write a tar.gz (component folder on GPU-CUDA, build/bin elsewhere)")
    ap.add_argument("--check-only", action="store_true", help="answer the native verdicts and build nothing")
    ap.add_argument("--force", action="store_true", help="compile again even when the exact component pack is installed")
    ap.add_argument("--chonk", action="store_true",
                    help="apply the vendored chonk.cpp series (terminal/tools/chonk_patches) after the model table and "
                         "before compiling; clean-apply gate first, loud stop on failure. STRATA_CHONK=1 sets this.")
    ap.add_argument("--no-pin", action="store_true", help="do not make the pack the shape's chosen engine in state.json")
    ap.add_argument("--jobs", type=int, default=None, help="compile jobs (default: every core)")
    a = ap.parse_args(argv)
    say = say_default

    table = read_ini(Path(a.ini) if a.ini else DEFAULT_INI)
    base = a.base or os.environ.get("LLAMA_BASE") or table["base_ref"] or llama_engine.LLAMA_PIN.get("ref")
    if not base:
        raise UsageError("no base ref: pass --base, set LLAMA_BASE, fill [build] base_ref, or set llama_engine.LLAMA_PIN")
    dest = a.destination or os.environ.get("LLAMA_DEST") or table["destination"] or "GPU-CUDA"
    destination_flags(dest, [])                                   # validates the word before any work
    archs = [x.strip() for x in str(a.archs).split(",") if x.strip()]
    if dest == "GPU-CUDA" and (not archs or not all(re.fullmatch(r"\d{2,3}[a-f]?", x) for x in archs)):
        raise UsageError(f"--archs wants digits like 86 or 86,120 (got {a.archs!r})")
    if not shape_engine.valid(a.shape):
        raise UsageError(f"{a.shape!r} is not a model shape name")
    work = Path(a.work_dir) if a.work_dir else LCB.DEFAULT_WORK
    data = Path(a.data_dir) if a.data_dir else DEFAULT_DATA

    quiet = lambda _m: None                                       # noqa: E731
    src = LCB.source_tree(work, None, base, say)
    base_sha = LCB.resolve_ref(src, base, say)
    checkout_guaranteed(src, base_sha, say)
    say(f"base {base} -> {base_sha[:9]}; destination {dest}; {len(table['models'])} table entries")

    verdicts: dict[str, dict] = {}
    for name, ref in table["models"].items():
        dirty = bool(git(src, "status", "--porcelain").strip()) or git(src, "rev-parse", "HEAD").strip() != base_sha
        verdicts[name] = apply_model(src, name, ref, say, tree_dirty=dirty)
    head = git(src, "rev-parse", "HEAD").strip()
    verdict_path = write_verdicts(data, base_sha, verdicts)
    say(f"verdicts: {verdict_path}")
    if a.check_only:
        for name, v in verdicts.items():
            say(f"  {name}: {v['action']}")
        return 0

    # chonk after the model table: the series rides on top of every model-support commit, never under it
    chonk = bool(a.chonk) or llama_engine.chonk_requested()
    chonk_names: tuple[str, ...] = ()
    if chonk:
        chonk_names = tuple(LCB.apply_chonk(src, say, data_dir=data))

    build = work / f"build-{dest.lower()}-{'-'.join(archs) if dest == 'GPU-CUDA' else 'generic'}"
    build_tree(src, build, dest, archs, say, jobs=a.jobs)
    verify_binary(build, head, say)

    if dest != "GPU-CUDA":
        say(f"{dest}: built and verified in {build} (the component scheme is CUDA-only; "
            f"the llama lane has measured no AMD path)")
        if a.pack:
            LCB.pack_tar(build / "bin", Path(a.pack), say)
        return 0

    version = LCB.commit_count(src, head)
    engine_dir = shape_engine.root(a.shape) / "engine"
    folder = engine_dir / llama_engine.folder_name(version, a.cuda_major, chonk=chonk)
    reason = LCB.completeness(folder, a.shape, head, [f"sm_{x}" for x in archs], chonk=chonk)
    if not reason and not a.force:
        say(f"already built and installed: {folder.name} (same commit, same archs, every hash right)")
        if not a.no_pin:
            llama_engine._pin(shape_engine.root(a.shape), folder.name)
        llama_engine._verify(folder, say)
        print(folder)
        return 0
    staging = engine_dir / f".{folder.name}.part"
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True)
    try:
        LCB.collect_exe(build, staging, say)
        LCB.collect_libs(build, staging, say)
        cuda_lib = LCB.cuda_lib_dir(build, None, say)
        LCB.collect_cuda(staging, cuda_lib, say)
        wrapper = shape_engine.exe_name(a.shape)
        wsrc = llama_engine._wrapper_source()
        if not wsrc.is_file():
            raise BuildFail(f"the protocol wrapper {wsrc} is missing in this checkout")
        shutil.copy2(wsrc, staging / wrapper)
        staging.joinpath(wrapper).chmod(0o755)
        LCB.write_manifests(staging, shape=a.shape, version=version, cuda_major=a.cuda_major,
                            archs=[f"sm_{x}" for x in archs], sha=head, ref=base, toolkit=str(cuda_lib), say=say,
                            chonk_names=chonk_names)
        if folder.exists():
            shutil.rmtree(folder)
        staging.rename(folder)
    except (OSError, LCB.BuildError) as exc:
        shutil.rmtree(staging, ignore_errors=True)
        raise BuildFail(f"packing failed: {exc}") from exc
    if not a.no_pin:
        llama_engine._pin(shape_engine.root(a.shape), folder.name)
    try:
        line = llama_engine._verify(folder, say)
    except Exception as exc:                                       # noqa: BLE001 - the start check is exit 5 by contract
        raise VerifyFail(f"the installed pack does not start: {exc}") from exc
    say(f"  engine answers: {line}")
    if a.pack:
        LCB.pack_tar(folder, Path(a.pack), say)
    print(folder)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except BuilderError as exc:
        print(f"llama_builder: {exc}", file=sys.stderr)
        raise SystemExit(exc.exit_code)
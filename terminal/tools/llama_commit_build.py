#!/usr/bin/env python3
# /// script
# requires-python = ">=3.12"
# dependencies = []
# ///
"""llama_commit_build.py: llama.cpp at an exact commit/tag/branch, compiled with CUDA, installed as a mini_strata engine component.

Why this exists (13.12.2026): the Bienenelfe1 model support is in llama.cpp's master at commit 6790357
(`src/models/bienenelfe1.cpp`), and no llama.cpp release contains it - the newest release at that moment, b13171
(11.12.2026), predates it.  `strata_control/llama_engine.py`'s normal path fetches a release pack, so a family that
needs one exact commit needs a source build.  This tool compiles it and installs it in exactly the shape llama_engine
installs a release pack in (same folder rule, same manifest, same BUILD.json, same pin, same `--version` check), so
serve, the integrity check and `strata components` treat both kinds the same.

THE VERSION NUMBER (the digits FOLDER_RE wants at the front of the folder name):
    llama.cpp's release number IS its commit count.  Measured on a fresh clone on 13.12.2026:
        git rev-list --count b13171   -> 13171
        git rev-list --count 6790357  -> 13235, and that very commit carries the tag b13235
    So `git rev-list --count <ref>` is the same scale as every release, monotonic, and unique per commit on master.
    A source build of 6790357 becomes `13235-linux-x86_64-cuda12` and outranks every release installed today.
    The number is NOT what protects such a pack: a later release (b13300) would outrank it in `installed()`.  What
    protects it is the commit pin - BUILD.json names the commit, `llama_engine.prune()` never drops a commit pack or
    the pinned folder, and `llama_engine.ensure()` hands a pinned shape its pinned pack instead of a release.
    (`llama-server --version` here prints "build 92"; a folder named 92 would sit below every release, be the first
    thing prune() drops and be replaced by a pack without the family's model - which is why the commit count is used.)

Run it with uv (house convention):  uv run terminal/tools/llama_commit_build.py --ref 6790357
setup.py does not call this tool: a family asks for its commit through `llama_engine.ensure_commit()`, which calls it.
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent                      # terminal/tools
sys.path.insert(0, str(HERE.parent))                        # terminal/

from strata_control import engine_component as ec          # noqa: E402
from strata_control import llama_engine, shape_engine      # noqa: E402

URL = "https://github.com/ggml-org/llama.cpp.git"
#: The build cache (source clone + cmake build folder).  Not under /work on this LAN: /work is a tmpfs of a few GB
#: and a CUDA build of llama.cpp needs several GB of it; pass --work-dir on a real disk.
DEFAULT_WORK = Path(os.path.expanduser("~/.cache/strata/llama_commit_build"))
#: CUDA libraries the NVIDIA driver provides and no pack may carry.
DRIVER_LIBS = ("libcuda.so", "libnvidia-ml.so", "libnvoptix.so", "libGL.so", "libEGL.so", "libnvidia-ptxjitcompiler.so")


class BuildError(OSError):
    """git, cmake, ninja, the packaging or the started binary failed.  Loud, with the tool's own message."""


def say_default(msg: str) -> None:
    print(msg, flush=True)


def run(cmd: list[str], *, cwd: Path | None = None, say=say_default, echo: bool = True, env: dict | None = None) -> str:
    """Run one command and return its stdout.  Its own output is streamed (echo) so a long build is readable live;
    a failing command is reported exactly as it said, never papered over."""
    say("$ " + " ".join(cmd)) if echo else None
    proc = subprocess.run(cmd, cwd=str(cwd) if cwd else None, env=env, capture_output=True, text=True, errors="replace")
    if echo:
        for line in (proc.stdout or "").splitlines():
            print("  " + line, flush=True)
    if proc.returncode != 0:
        tail = ((proc.stderr or proc.stdout or "").strip().splitlines() or [f"exit {proc.returncode}"])[-8:]
        raise BuildError(f"{cmd[0]} failed (exit {proc.returncode}): " + " | ".join(tail))
    return proc.stdout


# ---------------------------------------------------------------------------------------------- the source tree

def git(src: Path, *args: str, say=say_default, echo: bool = True) -> str:
    return run(["git", *args], cwd=src, say=say, echo=echo)


def source_tree(work: Path, source_dir: Path | None, ref: str, say) -> Path:
    """The llama.cpp checkout to build: clone it into the cache, or reuse an existing tree and only fetch + checkout."""
    src = Path(source_dir) if source_dir else work / "src"
    if not (src / ".git").is_dir():
        if source_dir:
            raise BuildError(f"--source-dir {src} is not a git checkout of llama.cpp (no .git); nothing was cloned into it")
        say(f"cloning {URL} -> {src} (once; later runs only fetch)")
        src.parent.mkdir(parents=True, exist_ok=True)
        run(["git", "clone", URL, str(src)], say=say)
    else:
        say(f"reusing {src}: git fetch --tags")
        git(src, "fetch", "--tags", "--force", "origin", say=say, echo=False)
    return src


#: What --ref/build_commit accepts beyond a SHA, tag or branch: a bare llama.cpp build number (13235), or a pull
#: request written as #32891, pr:32891 or pull/32891/head.  GitHub serves PR heads under refs/pull/<n>/head, which
#: an ordinary clone does not fetch - so the tool fetches it by name and keeps it in the cache.
NUMBER_RE = re.compile(r"^\d{3,6}$")
PR_RE = re.compile(r"^(?:#|pr[:/]?|pull/)(\d+)(?:/head)?$")
SHA_RE = re.compile(r"[0-9a-f]{40}")


def commit_by_number(src: Path, n: int, say) -> str:
    """The master commit whose commit count is exactly `n` - what a llama.cpp release number names.

    Release points carry a `b<n>` tag, but the commits between them do not (measured 13.12.2026: b13235 exists,
    b13234 does not), so the tag is tried first and the walk of master is the general answer."""
    tag = f"b{n}"
    proc = subprocess.run(["git", "rev-parse", "--verify", f"{tag}^{{commit}}"], cwd=str(src),
                          capture_output=True, text=True, errors="replace")
    if proc.returncode == 0:
        return proc.stdout.strip()
    say(f"{tag} is no tag (only release points are tagged): walking master for commit #{n}")
    out = git(src, "rev-list", "--reverse", "origin/master", echo=False).split()
    if n > len(out):
        raise BuildError(f"master has {len(out)} commits, so there is no build {n} to build")
    return out[n - 1]


def fetch_pull(src: Path, n: int, say) -> str:
    """The head commit of pull request `n`, fetched from GitHub's refs/pull/<n>/head and kept in the cache."""
    remote_ref = f"refs/pull/{n}/head"
    local_ref = f"refs/remotes/origin/pr-{n}"
    say(f"fetching pull request #{n}: git fetch origin {remote_ref}:{local_ref}")
    git(src, "fetch", "--force", "origin", f"{remote_ref}:{local_ref}", say=say, echo=False)
    sha = git(src, "rev-parse", "--verify", f"{local_ref}^{{commit}}", echo=False).strip()
    if not sha:
        raise BuildError(f"pull request #{n} has no head on {URL} (git fetch origin {remote_ref})")
    return sha


def checkout(src: Path, sha: str, say) -> None:
    """Put the tree on the resolved commit — the promise source_tree's docstring makes ('fetch + checkout').
    Without it a reused tree compiles wherever it was last left, not the commit the pack then claims."""
    git(src, "checkout", "-q", sha, say=say, echo=False)


def resolve_ref(src: Path, ref: str, say) -> str:
    """The full commit SHA of --ref: a SHA, a tag, a branch, a bare build number (13235), or a pull request
    (#32891 / pr:32891 / pull/32891/head).  A ref that can move (branch, tag, build number) is ALWAYS fetched
    from origin before it is answered — a cache ref from days ago must not quietly become today's build
    (17.12.2026: the live pin resolved a stale cached master and built 1.1.1-dev instead of the
    current master).  Only a raw SHA is answered from the cache alone; a failed fetch is loud, never a
    quiet fallback to the stale ref."""
    def probe(what: str) -> str | None:
        proc = subprocess.run(["git", "rev-parse", "--verify", f"{what}^{{commit}}"], cwd=str(src),
                              capture_output=True, text=True, errors="replace")
        return proc.stdout.strip() if proc.returncode == 0 else None

    pr = PR_RE.match(ref)
    if pr:
        return fetch_pull(src, int(pr.group(1)), say)
    if not SHA_RE.fullmatch(ref):
        say(f"refreshing {ref!r} from origin before resolving (a stale cache must not build an old tip)")
        git(src, "fetch", "--force", "origin", ref, say=say, echo=False)
    if NUMBER_RE.match(ref):
        sha = commit_by_number(src, int(ref), say)
        say(f"build {ref} is commit {sha[:9]}")
        return sha

    for candidate in (f"origin/{ref}", ref):
        sha = probe(candidate)
        if sha is not None:
            return sha
    raise BuildError(f"{ref!r} is no commit, tag or branch of {URL} (after git fetch origin {ref})")


def commit_count(src: Path, sha: str) -> int:
    """`git rev-list --count <sha>`: llama.cpp's own release number for that commit (see the module docstring)."""
    out = git(src, "rev-list", "--count", sha, echo=False).strip()
    if not out.isdigit():
        raise BuildError(f"git rev-list --count {sha} answered {out!r}")
    return int(out)


# ---------------------------------------------------------------------------------------------- the compile

def cuda_lib_dir(build: Path, explicit: str | None, say) -> Path:
    """The CUDA library folder this build linked against.

    `FindCUDAToolkit` keeps CUDAToolkit_LIBRARY_DIR inside cmake and writes only CUDAToolkit_BIN_DIR to the cache, so
    the answer is read where it is certain: what the built CUDA backend's own `ldd` resolves libcudart to.  That is
    also the exact version the pack has to carry, wherever the toolkit happens to live."""
    if explicit:
        return Path(explicit)
    out = build / "bin"
    probes = [out / "llama-server"] + sorted(out.glob("libggml-cuda.so*"))
    for probe in probes:
        if not probe.is_file():
            continue
        for name, target in _ldd(probe, out).items():
            if target and name.startswith("libcudart"):
                say(f"  CUDA runtime folder (from ldd): {Path(target).parent}")
                return Path(target).parent
    cache = (build / "CMakeCache.txt").read_text(encoding="utf-8", errors="replace")
    m = re.search(r"^CUDAToolkit_BIN_DIR:PATH=(.+)$", cache, re.MULTILINE)
    if m:
        guess = Path(m.group(1).strip()).parent / "lib64"
        if (guess / "libcudart.so.12").is_file() or list(guess.glob("libcudart.so*")):
            say(f"  CUDA runtime folder (from the cmake cache): {guess}")
            return guess
    raise BuildError("cannot tell which CUDA library folder this build links (ldd names no libcudart, the cache no toolkit); "
                     "pass --cuda-lib-dir")


def find_nvcc(env: Mapping[str, str] | None = None) -> str | None:
    """nvcc the way setup.py's find_nvcc looks for it — STRATA_NVCC, then PATH, then CUDA_PATH/CUDA_HOME,
    then the newest /usr/local/cuda* (2026-12-17: a fresh clone died with 'No CMAKE_CUDA_COMPILER could
    be found' because the machine keeps the toolkit off PATH; a source build must not depend on PATH)."""
    env = os.environ if env is None else env
    pick = env.get("STRATA_NVCC")
    if pick and Path(pick).is_file():
        return pick
    on_path = shutil.which("nvcc", path=env.get("PATH"))
    if on_path:
        return on_path
    for var in ("CUDA_PATH", "CUDA_HOME"):
        if env.get(var):
            cand = Path(env[var]) / "bin" / "nvcc"
            if cand.is_file():
                return str(cand)
    try:
        for p in sorted(Path("/usr/local").glob("cuda*"), reverse=True):
            cand = p / "bin" / "nvcc"
            if cand.is_file():
                return str(cand)
    except OSError:
        pass
    return None


# ---------------------------------------------------------------------------------------------- chonk.cpp patch series

#: The vendored chonk.cpp series (github.com/V3sr/chonk.cpp, MIT): VRAM-hot expert cache, async PCIe prefetch,
#: MTP-2 rollback.  Opt-in per build (STRATA_CHONK=1 or --chonk); the manifest pins every file's SHA-256 and the
#: order.  The gate is the whole point: `git apply --check` of the series on the exact pin BEFORE anything
#: compiles — a failing gate is a loud error, never a silent stock build (a silent non-apply would break the
#: reproducibility the pin exists for).  Verdicts go to the data folder, never into a tracked file.
CHONK_DIR = Path(__file__).resolve().parent / "chonk_patches"
CHONK_DATA = Path(os.path.expanduser("~/.cache/strata/llama_builder"))


def chonk_series() -> list[dict]:
    """The vendored series in apply order, every file's SHA-256 verified against the manifest (loud on drift)."""
    manifest = CHONK_DIR / "chonk_patches.json"
    if not manifest.is_file():
        raise BuildError(f"chonk: no manifest at {manifest}")
    doc = json.loads(manifest.read_text(encoding="utf-8"))
    series = []
    for entry in doc.get("series") or []:
        path = CHONK_DIR / str(entry.get("file") or "")
        if not path.is_file():
            raise BuildError(f"chonk: vendored patch {entry.get('file')!r} is missing in {CHONK_DIR}")
        want = str(entry.get("sha256") or "")
        got = _sha256(path)
        if got != want:
            raise BuildError(f"chonk: {entry.get('file')} hashes to {got[:12]}, the manifest pins {want[:12]} — "
                             "a vendored patch changed; re-vendor deliberately, never silently")
        series.append({"name": str(entry.get("name") or entry.get("file")), "path": path})
    if not series:
        raise BuildError("chonk: the manifest lists an empty series")
    return series


def apply_chonk(src: Path, say, data_dir: Path | None = None, series: list[dict] | None = None) -> list[str]:
    """Gate then apply the vendored series onto the checked-out tree.  Returns the applied patch names.

    Idempotent per run: the tree is reset to HEAD (tracked) and cleaned (untracked) first, so a previous run's
    applied series never makes the gate fail on 'already applied'.  Only working-tree state is touched — model
    support commits made on top of the base survive.  `series` lets a test bring its own patches."""
    if series is None:
        series = chonk_series()
    git(src, "checkout", "--", ".", say=say, echo=False)
    git(src, "clean", "-fdq", say=say, echo=False)
    base = git(src, "rev-parse", "HEAD", say=say, echo=False).strip()
    verdict = {"base": base, "series": [e["name"] for e in series],
               "date": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    # the series is INCREMENTAL (the v2 patches are diffs over the trees their predecessors create), so the gate
    # checks each patch right before applying it; a failing patch rolls the whole series back before raising.
    for entry in series:
        try:
            git(src, "apply", "--check", str(entry["path"]), say=say, echo=False)
        except BuildError as exc:
            git(src, "checkout", "--", ".", say=say, echo=False)
            git(src, "clean", "-fdq", say=say, echo=False)
            verdict.update({"verdict": "failed", "patch": entry["name"], "why": str(exc)[:500]})
            path = _write_chonk_verdict(data_dir, base, verdict)
            raise BuildError(
                f"chonk gate: {entry['name']} does not apply cleanly to llama.cpp {base[:9]} — the pin moved past "
                f"what chonk.cpp was proven on. Nothing was built and no stock build is substituted; the tree was "
                f"rolled back (verdict: {path})") from exc
        git(src, "apply", str(entry["path"]), say=say, echo=False)
    verdict["verdict"] = "clean"
    path = _write_chonk_verdict(data_dir, base, verdict)
    say(f"chonk: {len(series)} patches applied to {base[:9]} (gate clean; verdict: {path})")
    return [e["name"] for e in series]


def _write_chonk_verdict(data_dir: Path | None, base: str, verdict: dict) -> Path:
    out = (data_dir or CHONK_DATA) / f"chonk-apply-{base[:12]}.json"
    try:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(verdict, indent=1) + "\n", encoding="utf-8")
    except OSError:
        return Path("(verdict file unwritable)")
    return out


def build_tree(src: Path, build: Path, archs: list[str], say, jobs: int | None = None) -> None:
    """cmake + ninja for the CUDA back end, only the `llama-server` target (that is what the component runs).
    `jobs` defaults to every core; pass fewer on a machine that is serving a model while this compiles."""
    build.mkdir(parents=True, exist_ok=True)
    cmake = ["cmake", "-S", str(src), "-B", str(build), "-G", "Ninja",
             "-DCMAKE_BUILD_TYPE=Release",
             "-DGGML_CUDA=ON",
             "-DLLAMA_CURL=OFF",
             "-DCMAKE_CUDA_ARCHITECTURES=" + ";".join(archs)]
    nvcc = find_nvcc()
    if nvcc:
        say(f"  CUDA compiler: {nvcc}")
        cmake.append("-DCMAKE_CUDA_COMPILER=" + nvcc)
    else:
        say("  no nvcc found (PATH, STRATA_NVCC, CUDA_HOME, /usr/local/cuda*): cmake looks for it itself")
    run(cmake, say=say)
    jobs = jobs or os.cpu_count() or 4
    say(f"compiling llama-server for sm_{' sm_'.join(archs)} with {jobs} jobs (this takes several minutes)")
    run(["cmake", "--build", str(build), "-j", str(jobs), "--", "llama-server"], say=say, echo=False)


# ---------------------------------------------------------------------------------------------- the flat package

def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _ldd(path: Path, lib_dir: Path) -> dict[str, str | None]:
    """{library name: resolved path or None} of one file, looking inside `lib_dir` first."""
    env = dict(os.environ)
    env["LD_LIBRARY_PATH"] = str(lib_dir) + os.pathsep + env.get("LD_LIBRARY_PATH", "")
    proc = subprocess.run(["ldd", str(path)], env=env, capture_output=True, text=True, errors="replace")
    if proc.returncode != 0:
        raise BuildError(f"ldd {path.name} failed: {(proc.stderr or proc.stdout).strip()[:200]}")
    out: dict[str, str | None] = {}
    for line in proc.stdout.splitlines():
        line = line.strip()
        if "=>" not in line:
            continue                                        # the interpreter line, "statically linked", "not a dynamic executable"
        name, _, rest = line.partition("=>")
        name = name.strip()
        rest = rest.split("(")[0].strip()
        out[name] = None if (not rest or rest == "not found") else rest
    return out


def collect_exe(build: Path, into: Path, say) -> Path:
    """llama-server, flat at the component root (the build's bin/ level is dropped, as the release tar's top folder is)."""
    cand = build / "bin" / "llama-server"
    if not cand.is_file():
        found = sorted(build.rglob("llama-server"))
        if not found:
            raise BuildError("the build produced no llama-server")
        cand = found[-1]
    shutil.copy2(cand, into / "llama-server")
    say(f"  {cand.relative_to(build)} -> llama-server ({cand.stat().st_size // 1024} KiB)")
    return into / "llama-server"


def collect_libs(build: Path, into: Path, say) -> list[str]:
    """Every shared library the build produced, flat, with the SONAME names as hardlinks on the same bytes.
    The integrity check (`engine_component.verify`) accepts regular files only, so a symlink is never kept:
    a hardlink is a regular file that costs no second copy."""
    names = []
    for path in sorted(build.rglob("*.so*")):
        if path.is_symlink() or not path.is_file():
            continue
        shutil.copy2(path, into / path.name)
        names.append(path.name)
    linked = []
    # a SONAME chain (libggml.so -> libggml.so.1 -> libggml.so.1.2.0) needs the inner link before the outer one:
    # several passes, each creating what its target already allows, until nothing new appears
    pending = [p for p in sorted(build.rglob("*.so*")) if p.is_symlink()]
    while pending:
        rest = []
        for path in pending:
            real = into / Path(os.readlink(path)).name      # the link points at a file we already placed
            if not real.is_file():
                rest.append(path)
                continue
            try:
                os.link(real, into / path.name)
            except OSError:
                shutil.copyfile(real, into / path.name)
            linked.append(path.name)
        if len(rest) == len(pending):
            break                                           # a link to something outside the build output
        pending = rest
    say(f"  {len(names)} libraries, {len(linked)} SONAME names as hard links")
    return names


def collect_cuda(into: Path, cuda_lib: Path, say) -> list[str]:
    """The CUDA runtime the pack needs, copied out of the toolkit: the closure of `ldd`, so exactly what is used.
    llama.cpp's own release path does the same with its `cudart-llama-bNNN` companion pack; without this the pack
    only runs on a machine that has the CUDA toolkit installed."""
    queue = [into / "llama-server"] + sorted(into.glob("*.so*"))
    seen: set[str] = set()
    copied: list[str] = []
    missing: list[str] = []
    while queue:
        item = queue.pop(0)
        for name, target in _ldd(item, into).items():
            if name in seen:
                continue
            seen.add(name)
            if target is None:
                if name.split(".so")[0] + ".so" in DRIVER_LIBS or name.startswith("libnvidia-"):
                    continue                                # the NVIDIA driver's own libraries: never shipped
                missing.append(name)
                continue
            tp = Path(target)
            if not str(tp).startswith(str(cuda_lib)):
                continue                                    # a system library (libc, libstdc++, ...) - not ours to ship
            real = tp.resolve()
            if not real.is_file():
                missing.append(name)
                continue
            shutil.copy2(real, into / name)
            copied.append(name)
            queue.append(into / name)
    if missing:
        raise BuildError("the pack needs libraries that are nowhere: " + ", ".join(sorted(missing))
                         + f" (CUDA toolkit: {cuda_lib})")
    say(f"  CUDA runtime from {cuda_lib}: {', '.join(sorted(copied)) or 'nothing extra needed'}")
    return copied


def write_manifests(into: Path, *, shape: str, version: int, cuda_major: str, archs: list[str],
                    sha: str, ref: str, toolkit: str, say, chonk_names: tuple[str, ...] = ()) -> None:
    """engine-component.json (every file, sha256 and size) and BUILD.json (which commit this pack is)."""
    files = []
    for path in sorted(into.rglob("*")):
        if not path.is_file():
            continue
        files.append({"path": path.relative_to(into).as_posix(), "sha256": _sha256(path), "bytes": path.stat().st_size})
    manifest = llama_engine.manifest_dict(
        shape, version, cuda_major, files, archs=archs,
        build_id=f"llama.cpp {sha[:9]} (source build by terminal/tools/llama_commit_build.py, CUDA toolkit {toolkit})"
                 + (f" + chonk {'+'.join(chonk_names)}" if chonk_names else ""),
        notes="llama.cpp's llama-server behind the strata protocol wrapper, compiled from the source of one commit; "
              "the signed feed carries no llama.cpp package, so this package is local and unsigned.")
    (into / ec.MANIFEST).write_text(json.dumps(manifest, indent=1) + "\n", encoding="utf-8")
    (into / "BUILD.json").write_text(json.dumps(
        {"version": str(version), "shape": shape, "source": f"llama.cpp {sha[:9]}", "commit": sha, "ref": ref,
         "cuda": cuda_major, "archs": list(archs), "portable": True, "built": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
         "cuda_toolkit": toolkit, "chonk": list(chonk_names)}, indent=1) + "\n", encoding="utf-8")
    say(f"  {ec.MANIFEST}: {len(files)} files, BUILD.json names commit {sha[:9]}"
        + (f" with chonk {'+'.join(chonk_names)}" if chonk_names else ""))


def pack_tar(folder: Path, out: Path, say) -> None:
    """A tar.gz of the finished component folder for another machine: unpacking it in <shape>/engine/ is enough."""
    out.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(out, "w:gz") as tf:
        tf.add(folder, arcname=folder.name)
    say(f"  delivery pack: {out} ({out.stat().st_size // (1 << 20)} MiB)")


def completeness(folder: Path, shape: str, sha: str, archs: list[str], chonk: bool = False) -> str:
    """Why the installed folder is NOT this exact build ("" when it is: manifest readable, same commit, same archs,
    every file's SHA-256 right, and the protocol wrapper of this checkout).  That is the idempotency gate: same
    commit + same archs never compiles twice.  A changed wrapper does re-stage the pack (the compile is a no-op),
    because the wrapper is this fork's glue and the manifest hashes it.  The chonk stamp must match the request:
    a stock pack of the pin is not the chonk pack of the pin."""
    if not folder.is_dir():
        return "no such folder"
    try:
        comp = ec.read_manifest(folder, shape_engine.component_id(shape))
    except ec.ComponentProblem as exc:
        return f"its manifest cannot be read ({exc})"
    stamp = llama_engine.build_stamp(folder)
    if stamp.get("commit") != sha:
        return f"it holds commit {str(stamp.get('commit') or '?')[:9]}, not {sha[:9]}"
    if [str(a) for a in (stamp.get("archs") or [])] != list(archs):
        return f"it was built for {stamp.get('archs')}, not {archs}"
    if bool(stamp.get("chonk")) != bool(chonk):
        return (f"it was built {'with the chonk series' if stamp.get('chonk') else 'without chonk'}, "
                f"this request wants {'the chonk series' if chonk else 'no chonk'}")
    try:
        ec.verify(comp, full=True)
    except ec.ComponentProblem as exc:
        return f"its files do not match the manifest ({exc})"
    source = llama_engine._wrapper_source()
    if not source.is_file():
        return f"this checkout has no protocol wrapper ({source})"
    packed = folder / shape_engine.exe_name(shape)
    if not packed.is_file():
        return f"the protocol wrapper {shape_engine.exe_name(shape)} is missing in the pack"
    if _sha256(packed) != _sha256(source):
        return "its protocol wrapper is not this checkout's (re-staging the pack, nothing recompiles)"
    return ""


# ---------------------------------------------------------------------------------------------- main

def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="build llama.cpp at one commit and install it as a shape's engine component")
    ap.add_argument("--ref", required=True, help="commit, tag or branch of llama.cpp to build (fetched from origin when unknown)")
    ap.add_argument("--shape", default=shape_engine.MINICPM5_SHAPE,
                    help=f"which model shape's engine component to install into (default {shape_engine.MINICPM5_SHAPE}; "
                         "MiniCPM5, Nanbeige and Bienenelfe share that one component, so one binary serves all three)")
    ap.add_argument("--archs", default="86", help="CUDA architectures, comma separated, without sm_ (default 86)")
    ap.add_argument("--cuda-major", default="12", help="CUDA major of the toolkit to build with (default 12)")
    ap.add_argument("--cuda-lib-dir", default=None, help="the CUDA library folder to copy the runtime from (default: what the build's own ldd resolves)")
    ap.add_argument("--source-dir", default=None, help="an existing llama.cpp checkout instead of the cache clone")
    ap.add_argument("--work-dir", default=None, help=f"build cache (default {DEFAULT_WORK}); needs several GB on a real disk")
    ap.add_argument("--pack", default=None, metavar="PATH", help="also write a tar.gz of the component folder for other machines")
    ap.add_argument("--no-pin", action="store_true", help="do not make this pack the shape's chosen engine in state.json")
    ap.add_argument("--force", action="store_true", help="compile again even when the exact pack is installed and valid")
    ap.add_argument("--chonk", action="store_true",
                    help="apply the vendored chonk.cpp patch series (terminal/tools/chonk_patches) onto the checked-out "
                         "commit before compiling; the clean-apply gate runs first and a failing gate stops the build. "
                         "STRATA_CHONK=1 sets this for every build. The pack lands in a '-chonk1' folder of its own.")
    ap.add_argument("--jobs", type=int, default=None, help="compile jobs (default: every core; lower it while the machine serves a model)")
    ap.add_argument("--verify-only", action="store_true", help="check the installed pack of this ref and build nothing")
    ap.add_argument("--resolve", action="store_true", help="print ONLY the commit this ref resolves to (fetching first) and build nothing — the engine uses this to answer a live pin")
    a = ap.parse_args(argv)
    say = say_default

    if not shape_engine.valid(a.shape):
        print(f"llama_commit_build: {a.shape!r} is not a model shape name", file=sys.stderr)
        return 1
    archs = [x.strip() for x in str(a.archs).split(",") if x.strip()]
    if not archs or not all(re.fullmatch(r"\d{2,3}[a-f]?", x) for x in archs):
        print(f"llama_commit_build: --archs wants digits like 86 or 86,120 (got {a.archs!r})", file=sys.stderr)
        return 1
    if not re.fullmatch(r"\d+", str(a.cuda_major)):
        print(f"llama_commit_build: --cuda-major wants a number like 12 (got {a.cuda_major!r})", file=sys.stderr)
        return 1
    arch_names = [f"sm_{x}" for x in archs]
    work = Path(a.work_dir) if a.work_dir else DEFAULT_WORK

    if a.resolve:
        quiet = lambda _m: None
        print(resolve_ref(source_tree(work, a.source_dir, a.ref, quiet), a.ref, quiet))
        return 0

    try:
        src = source_tree(work, a.source_dir, a.ref, say)
        sha = resolve_ref(src, a.ref, say)
        checkout(src, sha, say)
        version = commit_count(src, sha)
        shown = git(src, "log", "-1", "--format=%h %ci %s", sha, echo=False).strip()
        say(f"ref {a.ref} -> commit {sha[:9]} (rev-list count {version}, llama.cpp's own number for it)")
        say(f"  {shown}")

        engine_dir = shape_engine.root(a.shape) / "engine"
        chonk = bool(a.chonk) or llama_engine.chonk_requested()
        folder = engine_dir / llama_engine.folder_name(version, a.cuda_major, chonk=chonk)
        reason = completeness(folder, a.shape, sha, arch_names, chonk=chonk)

        if a.verify_only:
            if reason:
                print(f"llama_commit_build: {folder.name} is not a complete build of {sha[:9]}: {reason}", file=sys.stderr)
                return 1
            line = llama_engine._verify(folder, say)
            say(f"llama_commit_build: {folder.name} is complete and starts")
            say(f"  {line}")
            return 0
        if not reason and not a.force:
            say(f"already built and installed: {folder.name} (same commit, same archs, every hash right) - nothing compiled")
            if not a.no_pin:
                llama_engine._pin(shape_engine.root(a.shape), folder.name)
            llama_engine._verify(folder, say)
            print(folder)
            return 0

        if reason:
            say(f"{folder.name}: {reason} -> building")
        else:
            say(f"--force: building {sha[:9]} again")

        chonk_names: tuple[str, ...] = ()
        if chonk:
            chonk_names = tuple(apply_chonk(src, say))
        build = work / f"build-cuda{a.cuda_major}-{'-'.join(arch_names)}"
        build_tree(src, build, archs, say, jobs=a.jobs)
        cuda_lib = cuda_lib_dir(build, a.cuda_lib_dir, say)

        staging = engine_dir / f".{folder.name}.part"
        if staging.exists():
            shutil.rmtree(staging)
        staging.mkdir(parents=True)
        try:
            collect_exe(build, staging, say)
            collect_libs(build, staging, say)
            collect_cuda(staging, cuda_lib, say)
            wrapper = shape_engine.exe_name(a.shape)
            wsrc = llama_engine._wrapper_source()
            if not wsrc.is_file():
                raise BuildError(f"the protocol wrapper {wsrc} is missing in this checkout")
            shutil.copy2(wsrc, staging / wrapper)
            staging.joinpath(wrapper).chmod(0o755)
            write_manifests(staging, shape=a.shape, version=version, cuda_major=a.cuda_major, archs=arch_names,
                            sha=sha, ref=a.ref, toolkit=str(cuda_lib), say=say, chonk_names=chonk_names)
            if folder.exists():
                shutil.rmtree(folder)
            staging.rename(folder)
        except (OSError, BuildError):
            shutil.rmtree(staging, ignore_errors=True)
            raise

        if not a.no_pin:
            llama_engine._pin(shape_engine.root(a.shape), folder.name)
        line = llama_engine._verify(folder, say)
        say(f"  engine answers: {line}")
        if a.pack:
            pack_tar(folder, Path(a.pack), say)
    except BuildError as exc:
        print(f"llama_commit_build: {exc}", file=sys.stderr)
        return 1
    print(folder)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

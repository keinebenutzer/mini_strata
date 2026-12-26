"""llama.cpp as the engine of a model shape (MiniCPM5): the daily CUDA binary pack, installed as a LOCAL component.

The signed feed carries no llama.cpp package, so this module fetches the newest `llama-bNNNN` release from GitHub
(the same rule as the owner's `~/.priv_bin/llama_update.sh`) into the shape's component folder
(`~/.local/share/strata/components/shapes/minicpm5/engine/<build>-linux-x86_64-cuda<NN>/`) and writes the
manifest by hand: `local: true`, `signature: null`.  engine_component reads an unsigned local package only when
it is the chosen one, so this module also pins the folder in the shape's `.updates/state.json` (the same file
`strata components use` writes for the main engine).

Nothing here compiles: the release pack is the engine.  The protocol wrapper that speaks serve's
READY / GEN / T / DONE lines against llama-server's HTTP API is `terminal/tools/strata-minicpm5`; this module
copies it into the package as the manifest's entrypoint.

The second path (13.12.2026): a model family whose support is in llama.cpp's master but in no release yet cannot run
on a fetched pack.  `LLAMA_PIN` names one commit for the whole llama.cpp lane and `ensure_commit()` installs exactly
that commit, compiled by `terminal/tools/llama_commit_build.py` into the same package shape as a release pack.
Without a pin every path below behaves exactly as it did before.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import urllib.request
from pathlib import Path
from typing import Mapping

from strata_control import engine_component as ec
from strata_control import shape_engine

API = "https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=3"
#: CUDA major versions the releases carry an ubuntu x64 pack for, newest first. a 595.x driver runs both;
#: 12 is the default because it is what the owner's llama_update.sh has always fetched.
CUDA_MAJORS = ("12", "13")
KEEP = 2                                        # llama.cpp moves daily: keep the newest two packs, drop the rest
BIN_RE = r"^llama-b(\d+)-bin-ubuntu-cuda-%s[.\d]*-x64\.tar\.gz$"
CUDART_RE = r"^cudart-llama-b\d+-bin-ubuntu-cuda-%s[.\d]*-x64\.tar\.gz$"
FOLDER_RE = r"^(\d+)(?:-chonk1)?-linux-x86_64-cuda(\d+)$"
#: llama.cpp's ubuntu CUDA packs are built for these cards (the release notes' list; sm_86 is an A2000 4 GB card).
ARCHS = ("sm_75", "sm_80", "sm_86", "sm_89", "sm_90")

#: The llama.cpp lane of this fork, pinned to ONE commit instead of "the newest release" (13.12.2026).
#: Bienenelfe1's model support is in llama.cpp's master at 6790357 (`src/models/bienenelfe1.cpp`), and no release
#: contains it: the newest release at that moment, b13171 of 11.12.2026, predates it.  MiniCPM5, Nanbeige and
#: Bienenelfe all run on the SAME engine component (setup.py puts every one of them on shape `minicpm5`), so this
#: pin holds the whole lane: `ensure()` hands back the pinned pack instead of fetching a release over it, and
#: `prune()` never drops it.  Set "ref" to None to give the lane back to the release path.
#: 0.2.34 (owner decision 18.12.2026): the delivery pin is a FIXED commit — the same mini_strata version always
#: builds the same llama.cpp, and an update of the base is a deliberate release step, not a side effect of the
#: day.  The live-master mode of 0.2.33 stays as an explicit override: set the environment STRATA_LLAMA_LIVE to a
#: moving ref (e.g. `master`) and every ensure resolves it to the current tip before anything is answered.
#: The lane's origin: Bienenelfe1 (src/models/bienenelfe1.cpp, landed at a9760f820 'rename Kolibri to Bienenelfe'
#: on 10.12.2026) — first carried by release v1.2.0 of 16.12.2026, which also added the MoE-cache work.
LLAMA_PIN = {
    "ref": "50283ac0e2d0eb3ff3b7b12cbf24cb46ffad9abb",   # llama.cpp master, build 13581; owner's own binary on the
                                                        # 4 GB card ran northmini clean on this commit (23.12.2026),
                                                        # our previous pin 2af3213395db (build 13463) thrashed/OOM'd
    "live": False,
    "reason": "the fixed base of the 0.2.34 delivery: reproducible per version; STRATA_LLAMA_LIVE=<ref> restores "
              "the daily-lane behaviour of 0.2.33 as an explicit override.",
}


def effective_pin() -> tuple:
    """(ref, live) of the lane: the environment override STRATA_LLAMA_LIVE wins over the table pin."""
    live_ref = os.environ.get("STRATA_LLAMA_LIVE")
    if live_ref:
        return live_ref.strip(), True
    return LLAMA_PIN.get("ref"), bool(LLAMA_PIN.get("live"))


#: The vendored moe-cache plugin (github.com/IbrahimSiddiqui007/moe-cache, MIT): an out-of-tree
#: ggml backend ("ACCEL" device) that keeps hot MoE experts in RAM and streams the rest O_DIRECT
#: from disk.  Plugin source only — the author's patch series, launcher and planner are NOT
#: integrated; provenance lives in tools/moe_cache_plugin/UPSTREAM.sha256 (tag + per-file hashes).
MOE_CACHE_SRC_DIR = Path(__file__).resolve().parents[1] / "tools" / "moe_cache_plugin"
#: Where the llama.cpp pin checkout lives (the commit builder's cache, same path as tools/llama_commit_build.py):
#: the plugin compiles against THIS tree's ggml headers.
MOE_CACHE_BUILDER_SRC = Path(os.path.expanduser("~/.cache/strata/llama_commit_build")) / "src"


def moe_cache_pin_ok() -> bool:
    """True when the vendored plugin's BUILD_COMMIT equals the tag commit recorded in UPSTREAM.sha256.

    The plugin stamps BUILD_COMMIT into its start-up log line; matching it to the pinned tag is
    what proves a running server carries the source we reviewed — the same identity discipline as
    the llama pack's --version check."""
    pin_file = MOE_CACHE_SRC_DIR / "UPSTREAM.sha256"
    build_commit = MOE_CACHE_SRC_DIR / "BUILD_COMMIT"
    if not (pin_file.is_file() and build_commit.is_file()):
        return False
    tag_sha = None
    for line in pin_file.read_text().splitlines():
        m = re.search(r"commit ([0-9a-f]{40})", line)
        if m:
            tag_sha = m.group(1)
            break
    if not tag_sha:
        return False
    commit = build_commit.read_text().strip()
    if commit == tag_sha[:9]:
        return True
    # documented patch on the tag (PATCHES.md + patch file must exist): identity is <tag9>+<patch id>
    if commit.startswith(tag_sha[:9] + "+"):
        return (MOE_CACHE_SRC_DIR / "PATCHES.md").is_file() and (MOE_CACHE_SRC_DIR / "dev_fixes").is_dir()
    return False


class MoeCacheBuildError(OSError):
    """The plugin build failed (compiler, headers or g++ itself). Loud, with the compiler's own tail."""


def ensure_moe_cache_plugin(llama_src: Path, *, work: Path | None = None, say=None) -> Path:
    """Compile the vendored moe-cache plugin against the ggml headers of `llama_src` (the pinned checkout).

    Never against the author's vendored third_party headers: op numbers moved at ggml 1.0 and his
    API4 headers sit on b12969, while the pin is hundreds of commits newer — compiling against the
    pin's own headers turns any API drift into a compile error instead of silent misrouting.
    Portable build (no link to libggml-base; the loading llama-server resolves the symbols).
    Cache key (plugin BUILD_COMMIT, pin ref[:9]): moving LLAMA_PIN forces a rebuild, the same
    identity discipline as the wrapper's hash re-stage. Missing pieces raise; nothing falls back.
    """
    say = say or (lambda msg: print(msg, flush=True))
    if not moe_cache_pin_ok():
        raise MoeCacheBuildError("moe-cache vendor pin is broken (test tools.test_moe_cache_pin first)")
    commit = (MOE_CACHE_SRC_DIR / "BUILD_COMMIT").read_text().strip()
    ref, _ = effective_pin()
    if not ref:
        raise MoeCacheBuildError("no LLAMA_PIN ref set — the plugin must name the pin it was built against")
    out_dir = (work or Path(os.path.expanduser("~/.cache/strata/llama_commit_build")) / "moe_cache") / f"{commit}-{ref[:9]}"
    so = out_dir / "libggml-moe-cache.so"
    if so.is_file():
        return so
    ggml = Path(llama_src) / "ggml"
    if not (ggml / "include" / "ggml.h").is_file() or not (ggml / "src" / "ggml-backend-impl.h").is_file():
        raise MoeCacheBuildError(f"{llama_src} is not a llama.cpp checkout: ggml/include/ggml.h or "
                                 f"ggml/src/ggml-backend-impl.h missing — build the pin source first")
    cxx = os.environ.get("CXX", "g++")
    cmd = [cxx, "-O2", "-fPIC", "-shared", "-std=c++17", "-Wall", "-Wno-unused-function",
           "-DMC_API_TAG=4", f"-DMC_BUILD_COMMIT={commit}",
           "-I", str(ggml / "include"), "-I", str(ggml / "src"),
           str(MOE_CACHE_SRC_DIR / "src" / "moe_cache_plugin.cpp"),
           "-o", str(so), "-lpthread", "-ldl", "-Wl,-z,undefs"]
    out_dir.mkdir(parents=True, exist_ok=True)
    say(f"building moe-cache plugin {commit} against pin {ref[:9]} ggml headers")
    proc = subprocess.run(cmd, capture_output=True, text=True, errors="replace")
    if proc.returncode != 0:
        tail = ((proc.stderr or proc.stdout or "").strip().splitlines() or [f"exit {proc.returncode}"])[-8:]
        raise MoeCacheBuildError(f"{cxx} failed (exit {proc.returncode}): " + " | ".join(tail))
    return so


def plugin_load_mode(llama_server: Path) -> str:
    """How the plugin can enter THIS llama-server build — probed, never assumed.

    'preload': the build links its backends directly (libggml-cpu/cuda are NEEDED); the registry
    then never runs its dlopen pass at start-up, so the plugin enters via LD_PRELOAD and its
    constructor calls ggml_backend_register (our pack — proven by --list-devices showing MOE_CACHE).
    'backend_path': a GGML_BACKEND_DL build (no linked backends) reads GGML_BACKEND_PATH itself.
    'unsupported': ggml_backend_register resolves nowhere in the process — the plugin cannot enter;
    setup must say so loudly, not try the other mode (no hidden fallback chains)."""
    server = Path(llama_server)
    if not server.is_file():
        raise FileNotFoundError(f"plugin_load_mode: no llama-server binary at {server}")
    ldd = subprocess.run(["ldd", str(server)], capture_output=True, text=True, errors="replace")
    libs = [server]
    linked_backends = False
    for line in ldd.stdout.splitlines():
        w = line.split()
        if len(w) >= 3 and w[0].startswith("libggml") and w[2].startswith("/"):
            libs.append(Path(w[2]))
            if re.search(r"libggml-(cpu|cuda|hip|vulkan|metal|sycl|opencl)\.so", w[0]):
                linked_backends = True
    syms = "".join(subprocess.run(["nm", "-D", str(p)], capture_output=True, text=True,
                                  errors="replace").stdout for p in libs)
    if linked_backends and "ggml_backend_register" in syms:
        return "preload"
    if "ggml_backend_load_all_from_path" in syms and not linked_backends:
        return "backend_path"
    if "ggml_backend_register" in syms:
        return "preload"
    return "unsupported"


def plugin_env(plugin_path: Path, mode: str, *, enabled: bool = True) -> dict:
    """The environment the generated start script must carry for the plugin (mode from plugin_load_mode).

    enabled=False adds MOE_CACHE_DISABLE=1: the .so still loads (proving symbol resolution) but the
    constructor registers nothing — the inertness arm of the load gate."""
    if mode == "backend_path":
        env = {"GGML_BACKEND_PATH": str(plugin_path)}
    elif mode == "preload":
        env = {"LD_PRELOAD": str(plugin_path), "MOE_CACHE_PRELOAD": "1"}
    else:
        raise MoeCacheBuildError(f"plugin_env: load mode '{mode}' cannot carry the plugin — "
                                 "refusing to guess another one")
    if not enabled:
        env["MOE_CACHE_DISABLE"] = "1"
    return env

#: The archs a pinned source build compiles for when this PC's cards cannot be read (nvidia-smi silent).
DEFAULT_COMMIT_ARCHS = ("86",)


def folder_name(version: int, cuda_major: str, chonk: bool = False) -> str:
    """The package folder name both paths write.  It has to match FOLDER_RE or installed()/prune() never see it.
    A chonk-patched build gets the `-chonk1` suffix: same commit, different binary — a stock pack of the pin must
    never answer a chonk request (or the other way round) and a silent non-apply would break the delivery."""
    return f"{version}{'-chonk1' if chonk else ''}-linux-x86_64-cuda{cuda_major}"


def chonk_requested(env: Mapping[str, str] | None = None) -> bool:
    """The lane's opt-in for the chonk.cpp patch series (terminal/tools/chonk_patches): STRATA_CHONK=1."""
    return str((env or os.environ).get("STRATA_CHONK", "")).strip().lower() in ("1", "true", "yes", "on")


def build_stamp(folder: Path) -> dict:
    """BUILD.json of an installed package ({} when it has none or it cannot be read).  Its "commit" member is what
    tells a source build apart from a fetched release pack, and is what prune() and the idempotency check compare."""
    try:
        data = json.loads((folder / "BUILD.json").read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def same_commit(stored, ref) -> bool:
    """Does an installed package's recorded commit answer to `ref`?  A hex ref matches the recorded SHA's front;
    any other ref (a branch, a tag) matches the ref the build was originally asked for."""
    stored, ref = str(stored or ""), str(ref or "").strip()
    if not stored or not ref:
        return False
    if re.fullmatch(r"[0-9a-f]{4,40}", ref):
        return stored.startswith(ref)
    return False


def installed_commit(shape: str = shape_engine.MINICPM5_SHAPE, ref: str = "", *,
                     cuda_major: str | None = None, chonk: bool | None = None) -> tuple[int, str, Path] | None:
    """The installed source-build package of exactly this commit: (number, cuda major, folder); None when there is none.
    Never hashes, never downloads: it reads folder names and BUILD.json.  `cuda_major` None accepts either CUDA build.
    `chonk` None accepts either variant; True/False demands the pack's BUILD.json chonk stamp to match — a stock pack
    of the pin is NOT the chonk pack of the pin (different binary, same commit)."""
    best = None
    try:
        entries = list((shape_engine.root(shape) / "engine").iterdir())
    except OSError:
        return None
    for folder in entries:
        m = re.fullmatch(FOLDER_RE, folder.name)
        if not m or not (folder / ec.MANIFEST).is_file():
            continue
        if cuda_major and m.group(2) != str(cuda_major):
            continue
        stamp = build_stamp(folder)
        if not stamp.get("commit"):
            continue                                        # a fetched release pack is never "this commit"
        if chonk is not None and bool(stamp.get("chonk")) != bool(chonk):
            continue
        if same_commit(stamp.get("commit"), ref) or str(stamp.get("ref") or "") == str(ref).strip():
            item = (int(m.group(1)), m.group(2), folder)
            if best is None or item[0] > best[0]:
                best = item
    return best


def pinned_build(shape: str = shape_engine.MINICPM5_SHAPE) -> tuple[int, str, Path] | None:
    """The package this shape's `.updates/state.json` pins (the same file `strata components use` writes):
    (number, cuda major, folder); None when nothing is pinned or that folder is gone."""
    name = ec.pinned_folder(shape_engine.root(shape))
    if not name:
        return None
    m = re.fullmatch(FOLDER_RE, name)
    folder = shape_engine.root(shape) / "engine" / name
    if not m or not (folder / ec.MANIFEST).is_file():
        return None
    return int(m.group(1)), m.group(2), folder


def local_archs() -> tuple[str, ...]:
    """The CUDA archs of the cards in this PC as llama_commit_build wants them ("86"); () when nothing answers."""
    try:
        present = ec.cuda_archs_present()
    except Exception:                                       # noqa: BLE001 - a PC whose driver says nothing is not an error here
        return ()
    out: list[str] = []
    for arch in present or ():
        n = str(arch)[3:] if str(arch).startswith("sm_") else str(arch)
        if n.isdigit() and n not in out:
            out.append(n)
    return tuple(out)



def _get(url: str, timeout: float = 30.0):
    req = urllib.request.Request(url, headers={"User-Agent": "strata-llama-engine", "Accept": "application/vnd.github+json"})
    return urllib.request.urlopen(req, timeout=timeout)


def newest_release() -> tuple[str, dict]:
    """(tag, {asset name: download url}) of the newest `llama-bNNNN` release. Raises OSError when GitHub answers nothing."""
    data = json.loads(_get(API).read().decode("utf-8"))
    best_tag, best_build, best_assets = None, -1, {}
    for rel in data:
        m = re.fullmatch(r"b(\d+)", str(rel.get("tag_name") or ""))
        if not m:
            continue
        assets = {str(a.get("name")): str(a.get("browser_download_url") or "")
                  for a in (rel.get("assets") or []) if a.get("name") and a.get("browser_download_url")}
        if int(m.group(1)) > best_build:
            best_tag, best_build, best_assets = rel["tag_name"], int(m.group(1)), assets
    if best_tag is None:
        raise OSError("GitHub's llama.cpp releases name no llama-bNNNN release")
    return best_tag, best_assets


def pick(assets: dict, cuda_major: str) -> tuple[str, str, str | None, str | None]:
    """(binary asset, url, cudart asset, url) for one CUDA major. The cudart pair may be absent (a release without it)."""
    bin_re, cud_re = re.compile(BIN_RE % re.escape(cuda_major)), re.compile(CUDART_RE % re.escape(cuda_major))
    name = next((n for n in assets if bin_re.fullmatch(n)), None)
    if name is None:
        raise OSError(f"the llama.cpp release has no ubuntu x64 CUDA {cuda_major} pack")
    cud = next((n for n in assets if cud_re.fullmatch(n)), None)
    return name, assets[name], cud, (assets[cud] if cud else None)


def installed(shape: str = shape_engine.MINICPM5_SHAPE) -> tuple[int, str, Path] | None:
    """The newest installed pack: (build, cuda major, folder); None when none is installed. Never hashes."""
    best = None
    try:
        entries = list((shape_engine.root(shape) / "engine").iterdir())
    except OSError:
        return None
    for folder in entries:
        m = re.fullmatch(FOLDER_RE, folder.name)
        if not m or not (folder / ec.MANIFEST).is_file():
            continue
        item = (int(m.group(1)), m.group(2), folder)
        if best is None or item[0] > best[0]:
            best = item
    return best


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _extract(url: str, into: Path, say) -> None:
    """Download one tar.gz and unpack it into `into`.  Both packs hold one top folder (`llama-bNNNN/`,
    `cudart-llama-bNNNN-.../`): it is flattened away so llama-server and the .so files sit at the component root."""
    say(f"  downloading {url.rsplit('/', 1)[-1]} ...")
    tmp = Path(tempfile.mkdtemp(prefix="llama-dl-", dir=str(into.parent)))
    try:
        with _get(url, timeout=120.0) as resp, (tmp / "pack.tar.gz").open("wb") as out:
            shutil.copyfileobj(resp, out, 1 << 20)
        with tarfile.open(tmp / "pack.tar.gz") as tf:
            tf.extractall(tmp / "x")     # plain files under one top folder; no links, no absolute paths
        root = tmp / "x"
        entries = list(root.iterdir())
        if len(entries) == 1 and entries[0].is_dir():
            root = entries[0]
        for child in root.iterdir():
            shutil.move(str(child), str(into / child.name))
        # the packs ship SONAME symlinks (libggml-base.so -> ...so.1.2.0); serve's integrity check only accepts
        # regular files, and a hardlink is one with the same bytes on the same filesystem
        for path in into.rglob("*"):
            if path.is_symlink():
                target = path.resolve()
                path.unlink()
                try:
                    os.link(target, path)
                except OSError:
                    shutil.copyfile(target, path)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def _pin(root: Path, folder_name: str) -> None:
    """Pin the local pack as this shape's chosen engine (the file `strata components use` writes; resolve() reads it)."""
    state = root / ec.UPDATE_STATE
    data = {}
    try:
        data = json.loads(state.read_text(encoding="utf-8-sig"))
        if not isinstance(data, dict):
            data = {}
    except (OSError, ValueError):
        pass
    eng = data.get("engine")
    if not isinstance(eng, dict):
        eng = {}
    eng["pinned"] = folder_name
    data["engine"] = eng
    state.parent.mkdir(parents=True, exist_ok=True)
    state.write_text(json.dumps(data, indent=1) + "\n", encoding="utf-8")


def _wrapper_source() -> Path:
    """The protocol wrapper inside this checkout (terminal/tools/strata-minicpm5)."""
    return Path(__file__).resolve().parent.parent / "tools" / "strata-minicpm5"


def restage_wrapper(folder: Path, shape: str, *, say=print) -> None:
    """Put this checkout's protocol wrapper into an installed pack and re-hash it in the manifest.

    The wrapper is this fork's glue, not llama.cpp.  When ONLY it changed, recompiling is both wrong and — on a
    PC whose CUDA toolkit is not on the loader path — impossible: 22.12.2026, a 4 GB laptop died in the repackage
    on "the pack needs libraries that are nowhere: libcublas.so.12, libcublasLt.so.12, libcudart.so.12" although
    the installed pack of that very commit was complete and had served the family the day before.  The manifest
    must follow the file: the start path verifies every file (full=True), so a copied wrapper without a re-hash
    would be an integrity failure at the next start.
    """
    name = shape_engine.exe_name(shape)
    source = _wrapper_source()
    target = folder / name
    if not source.is_file():
        raise OSError(f"the protocol wrapper {source} is missing in this checkout")
    shutil.copy2(source, target)
    target.chmod(0o755)
    manifest = folder / ec.MANIFEST
    data = json.loads(manifest.read_text(encoding="utf-8"))
    entry = {"path": name, "sha256": _sha256(target), "bytes": target.stat().st_size}
    files = data.setdefault("files", [])
    for item in files:
        if str(item.get("path")) == name:
            item.update(entry)
            break
    else:
        files.append(entry)
    manifest.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    say(f"  protocol wrapper re-staged into {folder.name} ({entry['bytes']} B), manifest re-hashed")


def wrapper_is_current(folder: Path, shape: str) -> bool:
    """Whether the pack's protocol wrapper is byte-identical to this checkout's.

    The wrapper is this fork's glue — it is what decides which MoE flags a family gets — and the manifest hashes
    it, so a pack built before a wrapper fix must be re-staged.  Nothing recompiles: ninja finds the tree unchanged
    and only the packaging runs again."""
    packed = folder / shape_engine.exe_name(shape)
    source = _wrapper_source()
    return packed.is_file() and source.is_file() and _sha256(packed) == _sha256(source)


def manifest_dict(shape: str, build: int, cuda_major: str, files: list, *, archs=ARCHS,
                  build_id: str | None = None, notes: str | None = None) -> dict:
    """The manifest of a locally installed llama.cpp package: unsigned, `local: true`, every file hashed.
    This is the schema `strata components` and the start path read; both the release path and the source-build tool
    (terminal/tools/llama_commit_build.py) write it through here, so a compiled pack is shaped exactly like a fetched one."""
    component = shape_engine.component_id(shape)
    return {
        "schema_version": 2,
        "id": component, "name": component,
        "shape": shape,
        "version": str(build),
        "platform": "linux-x86_64",
        "backend": "cuda",
        "archs": list(archs),
        "min_driver": {},
        "build_id": build_id or f"llama.cpp b{build} (fetched {__import__('time').strftime('%Y-%m-%d')})",
        "variant": f"cuda{cuda_major}",
        "entrypoint": shape_engine.exe_name(shape),
        "files": files,
        "signature": None,
        "local": True,
        "notes": notes or "llama.cpp's llama-server behind the strata-minicpm5 protocol wrapper; fetched from the llama.cpp GitHub releases.",
    }


def _manifest_dict(build: int, cuda_major: str, files: list) -> dict:
    """The release path's manifest (the MiniCPM5 shape, the fetched pack's words)."""
    return manifest_dict(shape_engine.MINICPM5_SHAPE, build, cuda_major, files)



def _verify(folder: Path, say) -> str:
    """`llama-server --version` with the pack's own libraries; returns the version line (raises when it will not start)."""
    env = dict(os.environ)
    env["LD_LIBRARY_PATH"] = str(folder) + os.pathsep + env.get("LD_LIBRARY_PATH", "")
    r = subprocess.run([str(folder / "llama-server"), "--version"], env=env, capture_output=True, text=True, timeout=60)
    line = (r.stdout or r.stderr).strip().splitlines()
    if r.returncode != 0 or not line:
        raise OSError(f"the fetched llama-server does not start: {(r.stderr or r.stdout).strip()[:200]}")
    say(f"  engine answers: {line[0]}")
    return line[0]


SHA_RE = re.compile(r"[0-9a-f]{40}")


def _resolve_live(ref: str, say) -> str:
    """The current commit behind a live pin: the build tool is called in resolver mode (--resolve), which fetches,
    prints the commit of the ref and builds nothing.  A live pin is only ever answered through this function, so a
    pack recorded under the pin's word can never quietly serve an older day.  Raises OSError when the resolver, git
    or its answer fails — no quiet fallback to a stale pack."""
    tool = _build_tool()
    if not tool.is_file():
        raise OSError(f"the llama.cpp build tool {tool} is missing in this checkout")
    proc = subprocess.Popen([sys.executable, str(tool), "--ref", str(ref), "--resolve"],
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace")
    lines: list[str] = []
    for line in (proc.stdout or ()):
        line = line.rstrip()
        lines.append(line)
    if proc.wait() != 0:
        raise OSError(f"the live pin {ref!r} could not be resolved: " + " | ".join((lines or [f"exit {proc.returncode}"])[-6:]))
    sha = next((ln for ln in lines if SHA_RE.fullmatch(ln)), None)
    if not sha:
        raise OSError(f"the resolver answered for {ref!r} but no commit SHA is in its output: " + " | ".join(lines[-6:]))
    say(f"live pin {ref!r} resolves to {sha[:9]}")
    return sha


def ensure(shape: str = shape_engine.MINICPM5_SHAPE, *, say=print, cuda_major: str | None = None,
           force: bool = False) -> Path:
    """The shape's llama.cpp package folder, fetched when missing or older than the newest release.

    Returns the folder of the pack to start. Raises OSError when GitHub, the download or the started binary fails.
    """
    root = shape_engine.root(shape)
    majors = (cuda_major,) if cuda_major else CUDA_MAJORS
    pin_ref, pin_live = effective_pin()
    pin = pin_ref
    if pin:
        # The whole llama.cpp lane is pinned to one commit (see LLAMA_PIN): MiniCPM5, Nanbeige and Bienenelfe run on
        # this one component, so fetching a release here would replace the pack the pinned family needs and, through
        # prune(), remove it.  The pinned pack answers; when it is not installed yet, that commit is compiled rather
        # than quietly served by a release that lacks the family's model.
        if pin_live:
            pin = _resolve_live(pin, say)
        have = installed_commit(shape, pin, cuda_major=cuda_major)
        if have and not force and wrapper_is_current(have[2], shape):
            say(f"llama.cpp engine is pinned to commit {pin}: {have[2].name} (a source build; the release path leaves it alone)")
            return have[2]
        if have:
            say(f"the pinned pack {have[2].name} carries an older protocol wrapper: re-staging it from this checkout")
        archs = local_archs() or DEFAULT_COMMIT_ARCHS
        say(f"llama.cpp engine is pinned to commit {pin} (LLAMA_PIN): compiling that commit for sm_{' sm_'.join(archs)} instead of fetching a release")
        return ensure_commit(shape, pin, say=say, archs=archs, cuda_major=cuda_major or CUDA_MAJORS[0])
    tag, assets = newest_release()
    build = int(tag[1:])
    have = installed(shape)
    if have and not force and have[0] >= build:
        say(f"llama.cpp engine is current: b{have[0]} (cuda{have[1]})")
        return have[2]
    last_error = None
    for major in majors:
        try:
            bin_name, bin_url, cud_name, cud_url = pick(assets, major)
        except OSError as exc:
            last_error = exc
            continue
        folder = root / "engine" / f"{build}-linux-x86_64-cuda{major}"
        say(f"llama.cpp engine: {tag} (CUDA {major}) -> {folder}")
        if folder.exists():
            shutil.rmtree(folder)                       # a half-fetched earlier attempt: start clean
        staging = root / "engine" / f".{folder.name}.part"
        if staging.exists():
            shutil.rmtree(staging)
        staging.mkdir(parents=True)
        try:
            _extract(bin_url, staging, say)
            if cud_url and not list(staging.glob("libcudart.so.*")):
                _extract(cud_url, staging, say)         # the CUDA runtime libraries the pack needs (no system CUDA assumed)
            wrapper = shape_engine.exe_name(shape)
            shutil.copy2(_wrapper_source(), staging / wrapper)
            staging.joinpath(wrapper).chmod(0o755)
            files = []
            for path in sorted(staging.rglob("*")):
                if not path.is_file():
                    continue
                rel = path.relative_to(staging).as_posix()
                files.append({"path": rel, "sha256": _sha256(path), "bytes": path.stat().st_size})
            (staging / ec.MANIFEST).write_text(json.dumps(_manifest_dict(build, major, files), indent=1) + "\n",
                                               encoding="utf-8")
            (staging / "BUILD.json").write_text(json.dumps(
                {"version": str(build), "shape": shape, "source": f"llama.cpp {tag}", "cuda": major,
                 "archs": list(ARCHS), "portable": False}, indent=1) + "\n", encoding="utf-8")
            staging.rename(folder)
        except OSError as exc:
            shutil.rmtree(staging, ignore_errors=True)
            shutil.rmtree(folder, ignore_errors=True)
            last_error = exc
            say(f"  CUDA {major} pack failed: {exc}")
            continue
        _pin(root, folder.name)
        _verify(folder, say)
        prune(shape, say=say)
        return folder
    raise OSError(f"no llama.cpp CUDA pack could be installed: {last_error}")


def _build_tool() -> Path:
    """The tool that compiles one llama.cpp commit into a package of this shape (terminal/tools/llama_commit_build.py)."""
    return Path(__file__).resolve().parent.parent / "tools" / "llama_commit_build.py"


def ensure_commit(shape: str = shape_engine.MINICPM5_SHAPE, ref: str | None = None, *, say=print,
                  archs: tuple[str, ...] | None = DEFAULT_COMMIT_ARCHS, cuda_major: str = "12", force: bool = False,
                  chonk: bool | None = None) -> Path:
    """The shape's llama.cpp package of exactly ONE llama.cpp commit — the same component folder, manifest, pin and
    start check as a fetched release pack, only compiled from that commit's source instead of downloaded.

    An installed pack of that commit is reused (same commit + same archs never compiles twice), pinned in the shape's
    `.updates/state.json`, and started once with `llama-server --version`.  When it is missing, the build tool runs.
    `archs` defaults to ("86",) — the Ampere cards of this LAN; pass None to take this PC's cards (`local_archs()`).
    Raises OSError when git, the compile, the packaging or the started binary fails — never a quiet fallback to a
    release pack, which is exactly the pack that lacks the pinned family's model.
    """
    ref = ref or effective_pin()[0]
    if not ref:
        raise OSError("no llama.cpp commit to build: pass a ref or set llama_engine.LLAMA_PIN['ref']")
    if chonk is None:
        chonk = chonk_requested()
    pin_ref, pin_live = effective_pin()
    if pin_live and str(ref) == str(pin_ref):
        ref = _resolve_live(ref, say)
    have = installed_commit(shape, ref, cuda_major=cuda_major, chonk=chonk)
    if have and not force:
        if wrapper_is_current(have[2], shape):
            say(f"llama.cpp engine for commit {ref} is installed: {have[2].name}")
        else:
            say(f"the pack of {ref} is installed; only its protocol wrapper is older than this checkout: "
                f"re-staging the wrapper, llama.cpp itself is not touched")
            restage_wrapper(have[2], shape, say=say)
        _pin(shape_engine.root(shape), have[2].name)
        _verify(have[2], say)
        return have[2]
    if have:
        say(f"the pack of {ref} is installed, but a rebuild was asked for")
    tool = _build_tool()
    if not tool.is_file():
        raise OSError(f"the llama.cpp build tool {tool} is missing in this checkout")
    chosen = tuple(str(a) for a in (archs or local_archs() or DEFAULT_COMMIT_ARCHS))
    say(f"llama.cpp {ref}: compiling for sm_{' sm_'.join(chosen)} with CUDA {cuda_major} (several minutes the first time)")
    if chonk:
        say("chonk: the chonk.cpp patch series is requested (STRATA_CHONK) — the clean-apply gate runs before anything compiles")
    cmd = [sys.executable, str(tool), "--ref", str(ref), "--shape", shape,
           "--archs", ",".join(chosen), "--cuda-major", str(cuda_major)]
    if chonk:
        cmd.append("--chonk")
    if force:
        cmd.append("--force")
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace")
    lines: list[str] = []
    for line in (proc.stdout or ()):
        line = line.rstrip()
        lines.append(line)
        say(line)
    if proc.wait() != 0:
        raise OSError(f"the llama.cpp source build of {ref} failed: " + " | ".join((lines or [f"exit {proc.returncode}"])[-6:]))
    have = installed_commit(shape, ref, cuda_major=cuda_major, chonk=chonk)
    if have is None:
        raise OSError(f"the llama.cpp source build of {ref} finished but left no package for shape {shape}")
    _pin(shape_engine.root(shape), have[2].name)
    _verify(have[2], say)
    return have[2]


def prune(shape: str = shape_engine.MINICPM5_SHAPE, *, say=print) -> None:
    """Keep the newest KEEP packs; drop older ones (llama.cpp moves daily).

    Two packages are never dropped: the one the shape's state.json pins, and any source build (its BUILD.json names a
    commit).  A compiled commit is what a family whose model is in no release yet runs on; a newer release pack must
    not be the reason that pack disappears (13.12.2026: the lane pinned to llama.cpp 6790357)."""
    root = shape_engine.root(shape)
    try:
        entries = [f for f in (root / "engine").iterdir() if re.fullmatch(FOLDER_RE, f.name)]
    except OSError:
        return

    def build_of(folder: Path) -> int:
        m = re.fullmatch(FOLDER_RE, folder.name)
        return int(m.group(1)) if m else -1

    entries.sort(key=build_of, reverse=True)
    pin = ec.pinned_folder(root)
    kept = 0
    for folder in entries:
        if folder.name == pin:
            continue
        if build_stamp(folder).get("commit"):
            continue                                        # a compiled commit: only its own tool replaces it
        if kept < KEEP:
            kept += 1
            continue
        say(f"  dropping the older llama.cpp pack {folder.name}")
        shutil.rmtree(folder, ignore_errors=True)


def main(argv=None) -> int:
    import argparse
    ap = argparse.ArgumentParser(description="fetch/refresh the llama.cpp engine component of a model shape")
    ap.add_argument("--shape", default=shape_engine.MINICPM5_SHAPE)
    ap.add_argument("--cuda", default=None, help="CUDA major to fetch (default: try 12, then 13)")
    ap.add_argument("--force", action="store_true", help="refetch even when the newest release is already installed")
    ap.add_argument("--commit", default=None,
                    help="build this llama.cpp commit/tag/branch instead of fetching a release (a pinned lane does that by itself)")
    ap.add_argument("--archs", default=None, help='CUDA archs for --commit, comma separated (default: this PC\'s cards, else 86)')
    a = ap.parse_args(argv)
    try:
        if a.commit:
            folder = ensure_commit(a.shape, a.commit, cuda_major=a.cuda or "12", force=a.force,
                                   archs=tuple(x.strip() for x in a.archs.split(",")) if a.archs else None)
        else:
            folder = ensure(a.shape, cuda_major=a.cuda, force=a.force)
    except OSError as exc:
        print(f"llama_engine: {exc}", file=sys.stderr)
        return 1
    print(folder)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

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

from strata_control import engine_component as ec
from strata_control import shape_engine

API = "https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=3"
#: CUDA major versions the releases carry an ubuntu x64 pack for, newest first. klapp's driver (595.x) runs both;
#: 12 is the default because it is what the owner's llama_update.sh has always fetched.
CUDA_MAJORS = ("12", "13")
KEEP = 2                                        # llama.cpp moves daily: keep the newest two packs, drop the rest
BIN_RE = r"^llama-b(\d+)-bin-ubuntu-cuda-%s[.\d]*-x64\.tar\.gz$"
CUDART_RE = r"^cudart-llama-b\d+-bin-ubuntu-cuda-%s[.\d]*-x64\.tar\.gz$"
FOLDER_RE = r"^(\d+)-linux-x86_64-cuda(\d+)$"
#: llama.cpp's ubuntu CUDA packs are built for these cards (the release notes' list; sm_86 is klapp's A2000).
ARCHS = ("sm_75", "sm_80", "sm_86", "sm_89", "sm_90")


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


def _manifest_dict(build: int, cuda_major: str, files: list) -> dict:
    component = shape_engine.component_id(shape_engine.MINICPM5_SHAPE)
    return {
        "schema_version": 2,
        "id": component, "name": component,
        "shape": shape_engine.MINICPM5_SHAPE,
        "version": str(build),
        "platform": "linux-x86_64",
        "backend": "cuda",
        "archs": list(ARCHS),
        "min_driver": {},
        "build_id": f"llama.cpp b{build} (fetched {__import__('time').strftime('%Y-%m-%d')})",
        "variant": f"cuda{cuda_major}",
        "entrypoint": shape_engine.exe_name(shape_engine.MINICPM5_SHAPE),
        "files": files,
        "signature": None,
        "local": True,
        "notes": "llama.cpp's llama-server behind the strata-minicpm5 protocol wrapper; fetched from the llama.cpp GitHub releases.",
    }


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


def ensure(shape: str = shape_engine.MINICPM5_SHAPE, *, say=print, cuda_major: str | None = None,
           force: bool = False) -> Path:
    """The shape's llama.cpp package folder, fetched when missing or older than the newest release.

    Returns the folder of the pack to start. Raises OSError when GitHub, the download or the started binary fails.
    """
    root = shape_engine.root(shape)
    majors = (cuda_major,) if cuda_major else CUDA_MAJORS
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


def prune(shape: str = shape_engine.MINICPM5_SHAPE, *, say=print) -> None:
    """Keep the newest KEEP packs; drop older ones (llama.cpp moves daily)."""
    try:
        entries = [f for f in (shape_engine.root(shape) / "engine").iterdir() if re.fullmatch(FOLDER_RE, f.name)]
    except OSError:
        return
    def build_of(folder: Path) -> int:
        m = re.fullmatch(FOLDER_RE, folder.name)
        return int(m.group(1)) if m else -1
    entries.sort(key=build_of, reverse=True)
    for folder in entries[KEEP:]:
        say(f"  dropping the older llama.cpp pack {folder.name}")
        shutil.rmtree(folder, ignore_errors=True)


def main(argv=None) -> int:
    import argparse
    ap = argparse.ArgumentParser(description="fetch/refresh the llama.cpp engine component of a model shape")
    ap.add_argument("--shape", default=shape_engine.MINICPM5_SHAPE)
    ap.add_argument("--cuda", default=None, help="CUDA major to fetch (default: try 12, then 13)")
    ap.add_argument("--force", action="store_true", help="refetch even when the newest release is already installed")
    a = ap.parse_args(argv)
    try:
        folder = ensure(a.shape, cuda_major=a.cuda, force=a.force)
    except OSError as exc:
        print(f"llama_engine: {exc}", file=sys.stderr)
        return 1
    print(folder)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

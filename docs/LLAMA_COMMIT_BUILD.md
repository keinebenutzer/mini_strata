# llama.cpp at an exact commit: the pinned source build

The llama.cpp lane of this fork (MiniCPM5, Nanbeige and — from 13.12.2026 — Bienenelfe-Mini) normally gets its
engine as a **downloaded release pack**: `strata_control/llama_engine.py` fetches the newest `llama-bNNNN`
ubuntu CUDA pack from GitHub and installs it as the shape's engine component.

A model family whose support is only in llama.cpp's **master** cannot run on that pack. Bienenelfe1 is the case
that started this: its model file `src/models/bienenelfe1.cpp` landed in master at commit **6790357** (12.12.2026),
and the newest release at that moment, **b13171** (11.12.2026), predates it. No release pack contains the family,
so the lane has to be compiled from one commit.

`terminal/tools/llama_commit_build.py` does that, and `llama_engine.ensure_commit()` is what setup calls.

## What gets installed

Exactly the package shape the release path produces, so serve, the integrity check and `strata components` treat
both kinds the same:

```
<components>/shapes/<shape>/engine/<version>-linux-x86_64-cuda<NN>/     # folder name must match FOLDER_RE
    llama-server                     # the compiled program (the release tar's top folder is flattened away)
    libggml*.so, libllama*.so, ...   # every library the build produced, flat
    libcudart.so.12, libcublas*.so   # the CUDA runtime the pack actually needs (ldd closure, from the toolkit)
    strata-minicpm5                  # the protocol wrapper = the manifest's entrypoint, chmod 755
    engine-component.json            # every file with sha256 + bytes, local: true, signature: null
    BUILD.json                       # version, shape, source, commit, ref, cuda, archs, portable
```

SONAME symlinks (`libggml-base.so -> libggml-base.so.1.2.0`) become **hard links**: `engine_component.verify()`
accepts regular files only, and a hard link is a regular file that costs no second copy.

The pack is written into a `.<folder>.part` staging folder and renamed in one step, then pinned in
`<shape-root>/.updates/state.json` (`engine.pinned`) and started once with `llama-server --version`.

## The version number

`FOLDER_RE` wants leading digits, `installed()` picks the highest, `prune()` keeps the newest `KEEP = 2`, and
`ensure()` compares `have >= build`. A source build has no release tag, and `llama-server --version` prints
`build 92` for it — a folder named `92` would sit below every release, be the first thing `prune()` drops, and be
replaced by a pack without the family's model.

The measurement that settles it (13.12.2026, fresh clone of `ggml-org/llama.cpp`):

```
git rev-list --count b13171    -> 13171
git rev-list --count 6790357   -> 13235      # and that very commit carries the tag b13235
```

**llama.cpp's release number is its commit count.** So the tool numbers a source build with
`git rev-list --count <ref>`: the same scale as every release, monotonic, unique per commit on master.
Commit 6790357 becomes `13235-linux-x86_64-cuda12` and outranks every release installed today.

The compiled binary agrees by itself: a full clone knows its own history, and `llama-server --version` then prints
`version: 1.1.1-dev (build 13235, commit 6790357d4)` — llama.cpp derives its `build` from the same commit count.
(The reference build of 13.12.2026 printed `build 92` because it was compiled where that count was not available;
a folder named `92` would have been pruned by the first newer release.)

The number is *not* the protection. A later release (b13300) would outrank 13235 in `installed()`. What protects
the pack is the commit pin:

* `BUILD.json` names the full commit SHA — that is what tells a source build from a fetched release pack;
* `llama_engine.prune()` never drops the pinned folder, and never drops any pack whose `BUILD.json` names a commit;
* `llama_engine.ensure()` (the release path) hands a pinned shape its pinned pack instead of fetching a release
  over it.

## How a family asks for a commit

`llama_engine.LLAMA_PIN` pins the whole llama.cpp lane:

```python
LLAMA_PIN = {"ref": "6790357", "reason": "Bienenelfe1 model support ... no llama.cpp release has it yet"}
```

setup asks for the engine the normal way and gets the pinned pack:

```python
eng = llama_engine.ensure_commit(shape_engine.MINICPM5_SHAPE, llama_engine.LLAMA_PIN["ref"], say=say)
```

`ensure_commit()` reuses an installed pack of that commit (same commit + same archs never compiles twice), pins it,
starts it once, and raises `OSError` when git, the compile, the packaging or the started binary fails — there is no
quiet fallback to a release pack, because a release pack is exactly the pack that lacks the family.

With `LLAMA_PIN["ref"]` set, the plain release path `ensure()` also respects it: it returns the pinned pack when it
is installed, and compiles the pinned commit when it is not. With the pin set to `None`, every path behaves exactly
as it did before this feature.

## Building by hand

```sh
uv run terminal/tools/llama_commit_build.py --ref 6790357 --archs 86 --cuda-major 12 \
    --work-dir /srv/llama_builds --pack /srv/llama_builds/13235-linux-x86_64-cuda12.tar.gz
```

| switch | meaning |
| --- | --- |
| `--ref` | commit, tag or branch of llama.cpp (a ref the cache does not know is fetched from origin) |
| `--shape` | which shape's engine component to install into (default `minicpm5` — MiniCPM5, Nanbeige and Bienenelfe share that one component, so one binary serves all three) |
| `--archs` | CUDA architectures without `sm_`, comma separated (default `86`) |
| `--cuda-major` | CUDA major of the toolkit to compile with (default `12`) |
| `--source-dir` | an existing llama.cpp checkout instead of the cache clone |
| `--work-dir` | build cache: the source clone plus `build-cuda<NN>-sm<archs>`; needs several GB on a real disk |
| `--pack PATH` | also write a tar.gz of the finished component folder; unpacking it in `<shape>/engine/` installs it on another machine |
| `--force` | compile again even when the exact pack is installed and valid |
| `--no-pin` | install without making it the shape's chosen engine |
| `--verify-only` | check the installed pack of that ref (manifest, hashes, start) and build nothing |

Requirements on the build machine: `git`, `cmake` ≥ 3.18, `ninja`, and a CUDA toolkit matching `--cuda-major`
(`nvcc`). The build only compiles the `llama-server` target.

The cache is not under `/work` on this LAN by default: `/work` is a tmpfs of a few GB and a CUDA build of llama.cpp
wants several GB of it — pass `--work-dir` on a real disk.

**Idempotency.** The gate is: same commit, same archs, every file's SHA-256 right, and the pack carries this
checkout's protocol wrapper. Then nothing compiles and the pack is only pinned and started. A changed
`terminal/tools/strata-minicpm5` (the fork's glue, edited on its own lane) therefore re-stages the pack — the ninja
build is a no-op — instead of leaving an old wrapper hashed into a "current" package.

## What the run of 13.12.2026 proved

`--ref 6790357 --archs 86 --cuda-major 12` in the container (CUDA 12.8.93, cmake 3.28.3, ninja 1.11.1, 12 jobs):

| check | result |
| --- | --- |
| `LD_LIBRARY_PATH=<pack> llama-server --version` | `version: 1.1.1-dev (build 13235, commit 6790357d4)` |
| `cuobjdump -lelf libggml-cuda.so.1.2.0 \| grep -c sm_86` | 153 (the reference build's number) |
| `strings libllama.so.1 \| grep -c` bienenelfe / nanbeige / minicpm5 | 41 / 42 / 41 (the reference build's numbers) |
| `llama-server --list-devices` | `CUDA0: NVIDIA RTX A4000` — the CUDA backend loads from the pack |
| pack | 27 hashed files + the two metadata files, 0 symlinks (SONAME names are hard links), 932 MB |
| `engine_component.verify(full=True)` | every SHA-256 matches |
| `llama_engine.installed()` / `pinned_build()` | `(13235, '12', 13235-linux-x86_64-cuda12)`, pinned in `.updates/state.json` |
| `shape_engine.find('minicpm5')` | picks that folder, entrypoint `strata-minicpm5` |
| second run without `--force` | `already built and installed ... nothing compiled` |
| `--verify-only` | `13235-linux-x86_64-cuda12 is complete and starts` |


## Moving the pack to another machine

`--pack` writes the component folder as one tar.gz. On the other machine:

```sh
tar xzf 13235-linux-x86_64-cuda12.tar.gz -C ~/.local/share/strata/components/shapes/minicpm5/engine/
```

`BUILD.json` names the commit, so `installed_commit()` finds it, `prune()` keeps it, and
`llama_engine.ensure_commit()` reuses it without compiling. The CUDA runtime libraries are inside the pack, so the
target machine needs an NVIDIA driver but no CUDA toolkit.

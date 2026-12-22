#!/usr/bin/env bash
set -Eeuo pipefail
cd "$(dirname "$0")/../../.."
mkdir -p engine/build-tools
for t in lora_check lora_gguf_patch; do
  g++ -O2 -std=c++17 -DFNX_27B=0 -I engine/src/split/src -I engine/include "engine/src/split/tools/$t.cpp" engine/src/split/src/gguf.cpp -o "engine/build-tools/$t"
done
g++ -O2 -std=c++20 -I engine/include engine/src/split/tools/lora_native_check.cpp -o engine/build-tools/lora_native_check
# The artifact reader's load-time LoRA fold (GgufFile::apply_lora): lora_reader_test dumps the folded
# bytes for lora_normal.py's comparison against the offline fold, and the reader's own unit test
# keeps the pre-fold path honest.
g++ -O2 -std=c++20 -I engine/include engine/src/artifact/lora_reader_test.cpp -o engine/build-tools/lora_reader_test
g++ -O2 -std=c++20 -I engine/include engine/src/artifact/gguf_reader_test.cpp -o engine/build-tools/gguf_reader_test
./engine/build-tools/gguf_reader_test
# The shared fold helper's unit test (engine/include/strata/artifact/lora_fold.hpp): built and run
# here so drift in the helper is caught by the battery, not only by the four Python suites.
g++ -O2 -std=c++17 -I engine/include engine/tests/split/lora_fold_test.cpp -o engine/build-tools/lora_fold_test
./engine/build-tools/lora_fold_test
uv run --with numpy python engine/tests/split/lora_synth.py engine/build-tools/lora_check
uv run --with numpy python engine/tests/split/lora_roundtrip.py engine/build-tools/lora_gguf_patch
uv run --with numpy python engine/tests/split/lora_hardening.py engine/build-tools/lora_gguf_patch
uv run --with numpy python engine/tests/split/lora_normal.py engine/build-tools/lora_gguf_patch engine/build-tools/lora_native_check engine/build-tools/lora_reader_test
# The registered adapter's door (the engine's --lora flag): dump equality against the eager door,
# native_dense's span checks over the re-laid-out directory, the double-apply guard, the door's
# refusals and the skip rule for files carrying none of the adapter's tensors.
uv run --with numpy python engine/tests/split/lora_door.py engine/build-tools/lora_reader_test
# The flag-off byte-identity gate (docs/LORA-TWO-DOOR.md): the fixed file's reader dump, hashed
# against the pinned task-3 value, plus the native reader's OK line - a reader change that moves
# flag-off bytes fails here.  The fixture is deterministic (seed 1234) and the dump carries no
# paths, so the hash reproduces everywhere the suite runs.
gate_dir=$(mktemp -d)
trap 'rm -rf "$gate_dir"' EXIT
uv run --with numpy python engine/tests/split/task3_fixed.py "$gate_dir/fixed.gguf" > /dev/null
engine/build-tools/lora_reader_test --dump "$gate_dir/fixed.gguf" "$gate_dir/dump.bin"
gate_sha=$(sha256sum "$gate_dir/dump.bin" | cut -d' ' -f1)
if [ "$gate_sha" != "4c19fb6c75ddb3ec4174c35073253e11e1863f7fc10ec258ab95481e5925b4f4" ]; then
  echo "flag-off gate: dump sha256 $gate_sha != pinned 4c19fb6c75ddb3ec..." >&2
  exit 1
fi
engine/build-tools/lora_native_check "$gate_dir/fixed.gguf" > "$gate_dir/native.txt" 2>&1
grep -q 'native reader: OK' "$gate_dir/native.txt" || { echo "flag-off gate: native reader failed" >&2; exit 1; }
echo "flag-off gate: OK (dump $gate_sha, native reader OK)"

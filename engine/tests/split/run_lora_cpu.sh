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

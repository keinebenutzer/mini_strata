#!/usr/bin/env bash
set -Eeuo pipefail
cd "$(dirname "$0")/../../.."
mkdir -p engine/build-tools
for t in lora_check lora_gguf_patch; do
  g++ -O2 -std=c++17 -DFNX_27B=0 -I engine/src/split/src -I engine/include "engine/src/split/tools/$t.cpp" engine/src/split/src/gguf.cpp -o "engine/build-tools/$t"
done
g++ -O2 -std=c++20 -I engine/include engine/src/split/tools/lora_native_check.cpp -o engine/build-tools/lora_native_check
uv run --with numpy python engine/tests/split/lora_synth.py engine/build-tools/lora_check
uv run --with numpy python engine/tests/split/lora_roundtrip.py engine/build-tools/lora_gguf_patch
uv run --with numpy python engine/tests/split/lora_hardening.py engine/build-tools/lora_gguf_patch
uv run --with numpy python engine/tests/split/lora_normal.py engine/build-tools/lora_gguf_patch engine/build-tools/lora_native_check

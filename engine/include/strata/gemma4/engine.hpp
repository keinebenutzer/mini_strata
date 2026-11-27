// include/strata/gemma4/engine.hpp - the Gemma 4 (GGUF architecture "gemma4") engine path as a library:
// `strata` hands a gemma4 model to it at the top of main() (the family switch), and strata-gemma4 is a thin
// wrapper around the same entry point.  See src/gemma4/gemma4_main.cpp.
//
// Phase 1 is the load side only: metadata, per-layer geometry, the layout table, the experts' placement across
// Host-RAM and the VRAM slots, and the summary.  No forward pass yet.
#pragma once

namespace strata::gemma4 {

/// The engine's command line (strata's own flag names where they mean the same thing: --native / --model,
/// --max-context, --prefill; the family's own: --expert-vram, --expert-slots, --kv, --cpu-threads, --no-place,
/// --list-tensors).  Returns the process exit code: 0 when the model was read, placed and summarised, 2 for a
/// bad command line, 3 when the file is not a readable gemma4 model.
int run(int argc, char** argv);

}  // namespace strata::gemma4

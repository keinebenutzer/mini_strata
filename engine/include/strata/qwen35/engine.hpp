// include/strata/qwen35/engine.hpp - the Qwen3.6-35B-A3B (GGUF architecture qwen35moe) engine path as a library:
// `strata` hands a qwen35moe model to it at the top of main() (the family switch), and strata-q36 is a thin wrapper
// around the same entry point.  See src/qwen35/q36_engine.cu.
#pragma once

namespace strata::qwen35 {

/// The engine's command line (strata's own flag names where they mean the same thing: --native / --model,
/// --max-context, --prefill / --chunk, --serve, --mtp N, --pool-workers, --tokens, --max-new, --no-token-graph; the
/// family's own: --expert-vram, --expert-slots, --hybrid-rows, --cpu-threads).
/// Drafting: --mtp N runs the GGUF's own MTP block (N drafts, greedy requests only).  --draft dflash2 together with
/// --draft-model PATH (a .df2p pack, terminal/tools/dflash2_pack_q36.py) replaces the MTP chain in the speculative
/// step with the DFlash2 drafter: forward() captures the normed hidden after the pack's tap layers into a landing
/// buffer, spec_step drafts the verify window from it (window width: --draft-conf P, clamped 0..1, default 0.35,
/// cuts where the selector probabilities' product falls below P), and only committed rows reach the drafter's ring.
/// --draft auto uses DFlash2 when --draft-model is given, the MTP otherwise; --draft-fallback mtp (the default)
/// keeps the MTP drafts when the drafter cannot load.  --no-mtp-block does not load the GGUF's MTP block at all
/// (its ~0.9 GiB of VRAM then goes to a solo DFlash2 drafter, which is what a 4 GB card needs at long context);
/// it cannot be combined with --mtp N or --draft-fallback mtp, and it changes the hybrid slot tables, so the greedy
/// text is not identical to a run that keeps the block.  Returns the process exit code.
int run(int argc, char** argv);

}  // namespace strata::qwen35

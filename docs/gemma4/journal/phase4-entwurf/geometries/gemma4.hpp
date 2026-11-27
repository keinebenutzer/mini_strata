// include/strata/core/geometries/gemma4.hpp - Gemma 4 26B-A4B (GGUF arch "gemma4"), the shape the engine compiles for.
//
// Pattern: see include/strata/core/geometries/flash_next.hpp.  kGeometryName names the shape for the build-time
// geometry_selected.hpp glue and the --help / family title; kCompiledGeometry carries every number a CUDA/HIP kernel
// pins at compile time, so a kernel and this file cannot drift apart without the build failing (geometry_checks.hpp
// holds the constraints every shape must meet).  A model file of another shape is refused at load with the metadata
// key that differs (strata::geometry_unsupported) instead of mis-running.
//
// Per-layer arrays (sliding_window_pattern, head_count_kv, feed_forward_length, rope base/rot) come from the GGUF
// metadata (gemma4.attention.sliding_window_pattern, .head_count_kv, .expert_feed_forward_length, .rope.freq_base[_swa],
// .rope.dimension_count[_swa]) and are validated at load in read_gemma4_geometry(); the compile-time defaults below are
// the vendored upstream pattern for 30 layers (full attention every 4th layer, starting layer 0).

#pragma once

#include "strata/artifact/model_family.hpp"

#include <array>

namespace strata::core {

inline constexpr const char* kGeometryName = "gemma4";

// Compile-time shape: the numbers a kernel fixes.  Full vs SWA dims are the full-attention values; SWA dims are the
// sliding-window values.  Per-layer arrays are loaded from metadata at load time (see read_gemma4_geometry).
inline constexpr ModelGeometry kCompiledGeometry{
    /* embedding_length            */ 2816ULL,
    /* block_count                 */ 30ULL,
    /* full_attention_interval     */ 4ULL,        /* full layers: layer % 4 == 0  → 0,4,8,12,16,20,24,28 */
    /* tokenizer.ggml.tokens       */ 262144ULL,
    /* attention.layer_norm_rms_epsilon */ 1e-6,
    /* attention.head_count        */ 16ULL,
    /* attention.head_count_kv     */ 8ULL,         /* full layers */
    /* attention.key_length        */ 512ULL,       /* full: n_embd_head_k */
    /* attention.value_length      */ 512ULL,       /* full: n_embd_head_v */
    /* attention.key_length_swa    */ 256ULL,       /* SWA: n_embd_head_k_swa */
    /* attention.value_length_swa  */ 256ULL,       /* SWA: n_embd_head_v_swa */
    /* attention.rope.dimension_count   */ 512ULL,  /* full: n_rot */
    /* attention.rope.dimension_count_swa */ 256ULL,/* SWA: n_rot */
    /* attention.sliding_window    */ 1024ULL,
    /* attention.shared_kv_layers  */ 0ULL,         /* every layer has its own KV cache */
    /* final_logit_softcapping     */ 30.0,
    /* gemma4.expert_feed_forward_length */ 704ULL, /* n_ff_exp */
    /* gemma4.expert_count         */ 128ULL,       /* n_expert */
    /* gemma4.expert_used_count    */ 8ULL,         /* n_expert_used */
    /* shared dense FFN width      */ 2112ULL,      /* n_ff_shared */
    /* RoPE full base              */ 1e6,
    /* RoPE SWA base               */ 1e4,
    /* RoPE full n_rot             */ 512,
    /* RoPE SWA n_rot              */ 256,
    /* RMS-eps                     */ 1e-6,
    /* per-layer residual scale    */ 1ULL,         /* layer_output_scale: [1] per layer */
};

// Which layers are full attention (false ⇒ sliding-window).  Loaded from gemma4.attention.sliding_window_pattern
// (bool array, 30 entries; 1 = SWA).  Default = vendored upstream pattern: full at 0,4,8,12,16,20,24,28.
inline constexpr std::array<bool, 30> kFullAttentionLayers = {
    true,  false, false, false, true,
    false, false, false, true, false,
    false, false, false, true, false,
    false, false, false, true, false,
    false, false, false, true, false,
    false, false, false, true, false,
};

// Per-layer KV-head count (n_head_kv): full layers 8, SWA layers 2.  Loaded from .head_count_kv array.
inline constexpr std::array<int64_t, 30> kHeadCountKv = {
    8, 2, 2, 2, 8,
    2, 2, 2, 8, 2,
    2, 2, 2, 8, 2,
    2, 2, 2, 8, 2,
    2, 2, 2, 8, 2,
    2, 2, 2, 8, 2,
};

// Per-layer head_dim (512 full / 256 SWA).  Loaded from .key_length[.swa].
inline constexpr std::array<int64_t, 30> kHeadDim = {
    512, 256, 256, 256, 512,
    256, 256, 256, 512, 256,
    256, 256, 256, 512, 256,
    256, 256, 256, 512, 256,
    256, 256, 256, 512, 256,
    256, 256, 256, 512, 256,
};

// Per-layer n_rot (512 full / 256 SWA).  Loaded from .rope.dimension_count[.swa].
inline constexpr std::array<int64_t, 30> kNRot = {
    512, 256, 256, 256, 512,
    256, 256, 256, 512, 256,
    256, 256, 256, 512, 256,
    256, 256, 256, 512, 256,
    256, 256, 256, 512, 256,
    256, 256, 256, 512, 256,
};

// Per-layer RoPE base (1e6 full / 1e4 SWA).  Loaded from .rope.freq_base[.swa].
inline constexpr std::array<double, 30> kRopeBase = {
    1e6, 1e4, 1e4, 1e4, 1e6,
    1e4, 1e4, 1e4, 1e6, 1e4,
    1e4, 1e4, 1e6, 1e4, 1e4,
    1e4, 1e4, 1e4, 1e6, 1e4,
    1e4, 1e4, 1e4, 1e6, 1e4,
    1e4, 1e4, 1e4, 1e6, 1e4,
};

// Per-layer shared FFN width (2112 on every layer; n_ff_shared).  Loaded from .expert_feed_forward_length.
inline constexpr std::array<int64_t, 30> kNfFShared = {
    2112, 2112, 2112, 2112, 2112,
    2112, 2112, 2112, 2112, 2112,
    2112, 2112, 2112, 2112, 2112,
    2112, 2112, 2112, 2112, 2112,
    2112, 2112, 2112, 2112, 2112,
    2112, 2112, 2112, 2112, 2112,
};

// Per-layer expert count (128 on every layer; n_expert).  Loaded from .expert_count.
inline constexpr std::array<int64_t, 30> kNExpert = {
    128, 128, 128, 128, 128,
    128, 128, 128, 128, 128,
    128, 128, 128, 128, 128,
    128, 128, 128, 128, 128,
    128, 128, 128, 128, 128,
    128, 128, 128, 128, 128,
};

// Whether this layer carries an attn_v tensor (full layers have it; SWA layers do not in the target GGUF).
inline constexpr std::array<bool, 30> kHasAttnV = {
    true, false, false, false, true,
    false, false, false, true, false,
    false, false, false, true, false,
    false, false, false, true, false,
    false, false, false, true, false,
    false, false, false, true, false,
};

}  // namespace strata::core

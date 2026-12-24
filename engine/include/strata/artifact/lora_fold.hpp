// engine/include/strata/artifact/lora_fold.hpp - the LoRA fold both engine doors share.
//
// A llama.cpp GGUF adapter carries, per folded target, "<tensor>.lora_a" (ne = {n_in, r}) and
// "<tensor>.lora_b" (ne = {r, n_out}), both F32 row-major along ne[0]; folding adds (alpha / r) * B @ A
// to the named model tensor after the load-time conversion. Both doors fold the same way: the split's
// Gguf::apply_lora (engine/src/split/src/gguf.cpp) and the normal engine's artifact reader. Each reader
// keeps its own file-format paragraph - general.type, adapter.type, the alpha KV - and hands the two
// name -> view maps here; what an adapter may name, what a target may be and the fold arithmetic live in
// this header, so the doors cannot drift apart.
//
// Self-contained by design: no ggml, no split-local headers (engine/src/split/src/tensor_convert.hpp and
// engine/src/split/src/gguf.hpp are split-local; strata/quant's act.hpp and dequant.hpp only declare the
// engine's implementations, which the standalone split tools do not link). The Q8_0 codec below is
// byte-identical to conv::quantize_q8_0 and conv::dequantize's Q8_0 case (ggml's reference rounding: per
// 32 values d = amax / 127 stored as f16, q = lround(x / d), half away from zero), and the type ids are
// the GGUF file format's, as fnx::GgmlType and strata::quant::Type carry them.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

namespace strata::lora {

// ---- the GGUF file-format ids the fold works with -----------------------------------------------
enum FoldTypes : uint32_t {
    kFoldF32 = 0,    // ggml T_F32
    kFoldQ4_0 = 2,   // ggml T_Q4_0 (the export repack path mentions it)
    kFoldQ8_0 = 8,   // ggml T_Q8_0
    kFoldQ2_0 = 42,  // Strata's 64-value 2-bit type (not a llama.cpp type)
};

/// One tensor as both doors see it: bytes, GGUF type id, shape. The name is the map key.
struct TensorView {
    const uint8_t* data = nullptr;
    uint32_t type = 0;
    int64_t ne[4] = {1, 1, 1, 1};
    size_t nbytes = 0;
};

/// name -> view. The split door fills these from Gguf's tensor map, the artifact reader from its own.
using TensorMap = std::map<std::string, TensorView>;
using AdapterTensors = TensorMap;
using ModelTensors = TensorMap;

/// One validated adapter pair: the model tensor to fold into, its target type, the scale's alpha.
struct FoldPlan {
    std::string base;
    uint32_t target_type;
    float alpha;
};

/// What validate_adapter needs beyond the two maps; the caller's file-format paragraph fills it in.
struct FoldContext {
    bool normal_engine = false;  // the normal engine's door: projection whitelist, no conversion mirror
    bool for_export = false;     // the split's export mode
    bool iq_experts = false;     // the split: routed experts in the IQ / 2-bit types
    std::string model_arch;      // the model's general.architecture, "" when the file carries none
    std::string adapter_arch;    // the adapter's general.architecture, "" when it carries none
    double alpha = 0;            // adapter.lora.alpha as the reader parsed it from the KV
    // The type the engine reads a tensor of this name as at load, or 0xFFFFFFFF for "left alone"
    // (the split passes conv::wanted_type; the artifact reader passes its own or leaves this null).
    std::function<uint32_t(const std::string&)> wanted_type;
};

// ---- the codecs the fold needs, byte-identical to the split's conv:: ------------------------------

inline float f16_to_f32(uint16_t h) {
    const uint32_t s = (h >> 15) & 1, e = (h >> 10) & 31, m = h & 1023;
    float f;
    if (e == 0) f = std::ldexp((float) m, -24);
    else if (e == 31) f = m ? NAN : INFINITY;
    else f = std::ldexp((float) (m + 1024), (int) e - 25);
    return s ? -f : f;
}
inline uint16_t f32_to_f16(float x) {   // round to nearest even, as ggml's GGML_FP32_TO_FP16
    uint32_t b;
    std::memcpy(&b, &x, 4);
    const uint32_t s = (b >> 16) & 0x8000, e = (b >> 23) & 0xFF, m = b & 0x7FFFFF;
    if (e == 0xFF) return (uint16_t) (s | 0x7C00 | (m ? 0x200 : 0));
    int ne = (int) e - 127 + 15;
    if (ne >= 31) return (uint16_t) (s | 0x7C00);
    if (ne <= 0) {
        if (ne < -10) return (uint16_t) s;
        const uint32_t mm = (m | 0x800000) >> (1 - ne);
        uint32_t r = mm >> 13;
        const uint32_t rem = mm & 0x1FFF;
        if (rem > 0x1000 || (rem == 0x1000 && (r & 1))) ++r;
        return (uint16_t) (s | r);
    }
    uint32_t r = ((uint32_t) ne << 10) | (m >> 13);
    const uint32_t rem = m & 0x1FFF;
    if (rem > 0x1000 || (rem == 0x1000 && (r & 1))) ++r;
    return (uint16_t) (s | r);
}

// Q8_0 dequantization: n values (a whole number of blocks), d * (int8_t) q per value
inline void q8_dequantize(const uint8_t* src, size_t n, float* y) {
    for (size_t b = 0; b < n / 32; ++b) {
        const uint8_t* p = src + b * 34;
        uint16_t dh;
        std::memcpy(&dh, p, 2);
        const float d = f16_to_f32(dh);
        for (int j = 0; j < 32; ++j) y[b * 32 + j] = d * (float) (int8_t) p[2 + j];
    }
}

// Q8_0 as ggml's quantize_row_q8_0_ref: per 32 values d = amax / 127 (stored as f16), q = round(x / d)
inline void q8_quantize(const float* x, size_t n, uint8_t* dst) {
    for (size_t b = 0; b < n / 32; ++b) {
        float amax = 0.f;
        for (int j = 0; j < 32; ++j) amax = std::fmax(amax, std::fabs(x[b * 32 + j]));
        const float d = amax / 127.0f, id = d != 0.f ? 1.0f / d : 0.f;
        const uint16_t dh = f32_to_f16(d);
        std::memcpy(dst + b * 34, &dh, 2);
        for (int j = 0; j < 32; ++j) dst[b * 34 + 2 + j] = (uint8_t) (int8_t) std::lround(x[b * 32 + j] * id);
    }
}

// ---- the fold ----------------------------------------------------------------------------------

/// The value checks every fold runs: finite everywhere, inside the Q8_0 range when the target is
/// Q8_0, and no Q8_0 block whose scale underflows the reciprocal (which would overflow the reference
/// quantizer's 1 / d). `name` only identifies the tensor in the error.
inline void check_fold_values(const float* values, size_t n, bool q8, const std::string& name) {
    for (size_t i = 0; i < n; ++i) {
        const float v = values[i];
        if (!std::isfinite(v) || (q8 && std::fabs(v) > 65504.f * 127.f))
            throw std::runtime_error("apply_lora: non-finite or out-of-range weight: " + name);
    }
    // Avoid an overflowing reciprocal inside the reference Q8_0 quantizer on extreme subnormal blocks.
    if (q8) for (size_t j = 0; j < n; j += 32) {
        float amax = 0.f;
        for (size_t k = 0; k < 32; ++k) amax = std::max(amax, std::fabs(values[j + k]));
        const float d = amax / 127.f;
        if (d != 0.f && !std::isfinite(1.f / d))
            throw std::runtime_error("apply_lora: Q8_0 scale underflow: " + name);
    }
}

/// Every check an adapter must pass, in the order apply_lora ran them, plus the target-type choice for
/// each door. Throws like apply_lora always threw: architecture mismatch, non-F32, alpha errors, frozen
/// targets. Returns one FoldPlan per .lora_a / .lora_b pair, in adapter (map) order.
inline std::vector<FoldPlan> validate_adapter(const AdapterTensors& adapter, const ModelTensors& model,
                                              const FoldContext& ctx) {
    // The normal engine's door: a qwen35moe or qwen4exp export with the adapter naming its architecture.
    if (ctx.normal_engine && (!ctx.for_export || ctx.model_arch.empty() || ctx.adapter_arch.empty() ||
        (ctx.model_arch != "qwen35moe" && ctx.model_arch != "qwen4exp")))
        throw std::runtime_error("normal LoRA: expected qwen35moe or qwen4exp export with explicit adapter architecture");
    if (!std::isfinite(ctx.alpha) || ctx.alpha <= 0 || ctx.alpha > std::numeric_limits<float>::max())
        throw std::runtime_error("apply_lora: adapter.lora.alpha must be finite and positive");
    const float alpha = (float) ctx.alpha;
    if (alpha == 0.f) throw std::runtime_error("apply_lora: alpha underflows F32");
    if (!ctx.model_arch.empty() && !ctx.adapter_arch.empty() && ctx.model_arch != ctx.adapter_arch)
        throw std::runtime_error("apply_lora: model/adapter architecture mismatch");
    auto suffix = [](const std::string& name, const char* tail) {
        return name.size() > 7 && name.compare(name.size() - 7, 7, tail) == 0;
    };
    for (const auto& kv : adapter) {
        const std::string& name = kv.first;
        if (!suffix(name, ".lora_a") && !suffix(name, ".lora_b"))
            throw std::runtime_error("apply_lora: unsupported adapter tensor " + name);
        if (suffix(name, ".lora_b") && !adapter.count(name.substr(0, name.size() - 7) + ".lora_a"))
            throw std::runtime_error("apply_lora: '" + name + "' has no lora_a");
    }
    std::vector<FoldPlan> plans;
    for (const auto& kv : adapter) {
        const std::string& an = kv.first;
        if (!suffix(an, ".lora_a")) continue;
        const std::string base = an.substr(0, an.size() - 7);
        const TensorView& a = kv.second;
        auto b_it = adapter.find(base + ".lora_b");
        if (b_it == adapter.end())
            throw std::runtime_error("apply_lora: '" + base + "' has a lora_a but no lora_b");
        const TensorView& b = b_it->second;
        if (a.type != kFoldF32 || b.type != kFoldF32)
            throw std::runtime_error("apply_lora: adapter tensor '" + an + "' is not F32");
        auto m_it = model.find(base);
        if (m_it == model.end())
            throw std::runtime_error("apply_lora: adapter names '" + base + "', the model has no such tensor");
        const TensorView& t = m_it->second;
        if (base == "token_embd.weight" || base == "per_layer_token_embd.weight" || base == "output.weight" ||
            (base.size() >= 12 && base.compare(base.size() - 12, 12, "_exps.weight") == 0))
            throw std::runtime_error("apply_lora: '" + base +
                                     "' is frozen (embeddings are stored transposed, experts stay as they are)");
        const uint32_t want = ctx.wanted_type ? ctx.wanted_type(base) : 0xFFFFFFFFu;
        uint32_t type = t.type;
        if (ctx.normal_engine) {
            // Only projections served by both native loaders, plus Qwen3.6 float-side matrices.
            static const char* projections[] = {".attn_q.weight", ".attn_k.weight", ".attn_v.weight",
                ".attn_output.weight", ".attn_qkv.weight", ".attn_gate.weight", ".ssm_out.weight",
                ".ffn_gate_shexp.weight", ".ffn_up_shexp.weight", ".ffn_down_shexp.weight"};
            bool supported = false;
            if (base.rfind("blk.", 0) == 0) for (const char* tail : projections) {
                const size_t len = std::strlen(tail);
                supported |= base.size() >= len && base.compare(base.size() - len, len, tail) == 0;
            }
            const bool float_side = base.rfind("blk.", 0) == 0 && ctx.model_arch == "qwen35moe" &&
                want == kFoldF32 && (base.find(".ssm_alpha.weight") != std::string::npos ||
                base.find(".ssm_beta.weight") != std::string::npos || base.find(".ffn_gate_inp") != std::string::npos);
            if (!supported && !float_side) throw std::runtime_error("normal LoRA: unsupported native projection " + base);
            type = float_side ? kFoldF32 : kFoldQ8_0;
        } else if (ctx.for_export && ctx.iq_experts) {
            if (t.type == kFoldQ2_0) type = kFoldQ4_0;
            else if (want != 0xFFFFFFFFu) type = want;
        }
        if (type != kFoldQ8_0 && type != kFoldF32)
            throw std::runtime_error("apply_lora: '" + base + "' is ggml type " + std::to_string(type) +
                                     " at load, only Q8_0 and F32 fold");
        // The fold is a 2D operation (n_in x n_out); a genuinely 4D tensor (ne[2] or ne[3] > 1) would be
        // half-covered by n = n_in * n_out and written back corrupted - refuse instead (review finding W2)
        if (t.ne[2] > 1 || t.ne[3] > 1 || a.ne[2] > 1 || a.ne[3] > 1 || b.ne[2] > 1 || b.ne[3] > 1)
            throw std::runtime_error("apply_lora: '" + base +
                                     "' or its adapter is more than 2D, folding supports rows x columns only");
        const int64_t n_in = t.ne[0], n_out = t.ne[1], r = a.ne[1];
        if (a.ne[0] != n_in || b.ne[0] != r || b.ne[1] != n_out)
            throw std::runtime_error("apply_lora: shape mismatch on '" + base + "' (model " + std::to_string(n_in) + "x" +
                                     std::to_string(n_out) + ", adapter " + std::to_string(a.ne[0]) + "x" + std::to_string(a.ne[1]) +
                                     " / " + std::to_string(b.ne[0]) + "x" + std::to_string(b.ne[1]) + ")");
        if (type == kFoldQ8_0 && n_in % 32)
            throw std::runtime_error("apply_lora: Q8_0 row is not a whole block: " + base);
        if (alpha / (float) r == 0.f)
            throw std::runtime_error("apply_lora: scale underflows F32: " + base);
        for (const auto& ab : {std::make_pair(an, &a), std::make_pair(base + ".lora_b", &b)}) {
            const TensorView* v = ab.second;
            if (reinterpret_cast<uintptr_t>(v->data) % alignof(float))
                throw std::runtime_error("apply_lora: unaligned F32 adapter tensor " + ab.first);
            const float* values = (const float*) v->data;
            for (size_t i = 0; i < v->nbytes / sizeof(float); ++i)
                if (!std::isfinite(values[i])) throw std::runtime_error("apply_lora: non-finite adapter value in " + ab.first);
        }
        plans.push_back(FoldPlan{base, type, alpha});
    }
    if (plans.empty()) throw std::runtime_error("apply_lora: no LoRA tensor pairs");
    return plans;
}

/// Folds (alpha / r) * B @ A into one tensor. `work` holds the target's n_in * n_out floats (the
/// dequantized source, optionally pre-rounded by the caller's conversion mirror) and receives the folded
/// floats; the folded tensor is written to `target_mem` at `type` (room for n_in * n_out of them: n * 4
/// bytes for F32, n / 32 * 34 for Q8_0). A is r rows of n_in floats row-major, B is n_out rows of r.
/// The value checks run before and after the delta; the Q8_0 requantization is ggml's reference
/// rounding (lround, half away from zero, f16 scale).
inline void fold_tensor(float* work, void* target_mem, uint32_t type, const float* A, const float* B,
                        int n_in, int r, int n_out, float alpha, const std::string& name = "") {
    const size_t n = (size_t) n_in * (size_t) n_out;
    check_fold_values(work, n, type == kFoldQ8_0, name);
    const float scale = alpha / (float) r;
    for (int64_t o = 0; o < n_out; ++o) {
        float* wr = work + (size_t) o * (size_t) n_in;
        for (int64_t k = 0; k < r; ++k) {
            const float bv = B[o * r + k] * scale;
            if (bv == 0.f) continue;
            const float* ar = A + (size_t) k * (size_t) n_in;
            for (int64_t i = 0; i < n_in; ++i) wr[i] += bv * ar[i];
        }
    }
    check_fold_values(work, n, type == kFoldQ8_0, name);
    if (type == kFoldF32) {
        std::memcpy(target_mem, work, n * sizeof(float));
    } else if (type == kFoldQ8_0) {
        q8_quantize(work, n, (uint8_t*) target_mem);
    } else {
        throw std::runtime_error("lora_fold: fold target type " + std::to_string(type));
    }
}

}  // namespace strata::lora

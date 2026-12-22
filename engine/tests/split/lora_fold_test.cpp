// engine/tests/split/lora_fold_test.cpp
// Unit test for the LoRA fold helper both engine doors share (engine/include/strata/artifact/lora_fold.hpp).
// Standalone g++ build like tools/vram_policy_test.cpp - no engine, no GGUF file:
//   g++ -O2 -std=c++17 -I engine/include engine/tests/split/lora_fold_test.cpp -o engine/build-tools/lora_fold_test
// Covers the validation refusals (alpha 0/negative/NaN/underflow, a lora_a without its lora_b, a frozen
// embedding target, the normal-engine projection whitelist) and the fold arithmetic itself: a 4x4 rank-1
// F32 fold against the hand computation bit for bit, and a Q8_0 fold against the same hand fold
// requantized byte for byte.
#include "strata/artifact/lora_fold.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

using namespace strata::lora;

static void check(bool ok, const char* what) {
    if (!ok) throw std::runtime_error(std::string("lora fold test: ") + what);
}

// Runs f and requires a runtime_error whose message contains `needle`.
template<class F>
void rejects(F f, const char* needle, const char* what) {
    try {
        f();
    } catch (const std::runtime_error& e) {
        check(std::string(e.what()).find(needle) != std::string::npos, what);
        return;
    }
    throw std::runtime_error(std::string("lora fold test: ") + what + ": nothing was refused");
}

// Views over caller-owned storage: f32_view is ne = {n, 1}, f32_view2 the explicit 2D shape.
static TensorView f32_view(const std::vector<float>& v) {
    TensorView t;
    t.type = kFoldF32;
    t.ne[0] = (int64_t) v.size();
    t.ne[1] = 1;
    t.data = (const uint8_t*) v.data();
    t.nbytes = v.size() * sizeof(float);
    return t;
}
static TensorView f32_view2(const std::vector<float>& v, int64_t d0, int64_t d1) {
    TensorView t = f32_view(v);
    t.ne[0] = d0;
    t.ne[1] = d1;
    return t;
}
static TensorView q8_view(const std::vector<uint8_t>& v, int64_t d0, int64_t d1) {
    TensorView t;
    t.type = kFoldQ8_0;
    t.ne[0] = d0;
    t.ne[1] = d1;
    t.data = v.data();
    t.nbytes = v.size();
    return t;
}

// The fold kernel's loops written out by hand: w + (alpha / r) * B @ A, row-major.
static std::vector<float> hand_fold(const std::vector<float>& w, const std::vector<float>& A,
                                    const std::vector<float>& B, int n_in, int r, int n_out, float alpha) {
    std::vector<float> out = w;
    const float scale = alpha / (float) r;
    for (int o = 0; o < n_out; ++o)
        for (int k = 0; k < r; ++k) {
            const float bv = B[(size_t) o * (size_t) r + (size_t) k] * scale;
            if (bv == 0.f) continue;
            for (int i = 0; i < n_in; ++i)
                out[(size_t) o * (size_t) n_in + (size_t) i] += bv * A[(size_t) k * (size_t) n_in + (size_t) i];
        }
    return out;
}

int main() {
    // (a) alpha: zero, negative, NaN, infinity and an F32 underflow are all refused before any tensor is read
    {
        ModelTensors model;
        AdapterTensors adapter;
        const std::vector<float> w(16, 0.5f), A(16, 0.1f), B(1, 0.2f);
        model["blk.0.attn_q.weight"] = f32_view(w);
        adapter["blk.0.attn_q.weight.lora_a"] = f32_view(A);
        adapter["blk.0.attn_q.weight.lora_b"] = f32_view(B);
        struct { double alpha; const char* needle; } cases[] = {
            {0.0, "finite and positive"}, {-1.0, "finite and positive"},
            {std::numeric_limits<double>::quiet_NaN(), "finite and positive"},
            {std::numeric_limits<double>::infinity(), "finite and positive"},
            {1e-100, "underflows"},
        };
        for (const auto& c : cases) {
            FoldContext ctx;
            ctx.alpha = c.alpha;
            rejects([&] { validate_adapter(adapter, model, ctx); }, c.needle, "alpha refusal");
        }
    }
    // (b) a lora_a without its lora_b
    {
        ModelTensors model;
        AdapterTensors adapter;
        const std::vector<float> w(16, 0.5f), A(16, 0.1f);
        model["blk.0.attn_q.weight"] = f32_view(w);
        adapter["blk.0.attn_q.weight.lora_a"] = f32_view(A);
        FoldContext ctx;
        ctx.alpha = 4.0;
        rejects([&] { validate_adapter(adapter, model, ctx); }, "no lora_b", "orphan lora_a refusal");
    }
    // (c) a frozen embedding target
    {
        ModelTensors model;
        AdapterTensors adapter;
        const std::vector<float> emb(128, 0.1f), A(128, 0.1f), B(1, 0.2f);
        model["token_embd.weight"] = f32_view(emb);
        adapter["token_embd.weight.lora_a"] = f32_view(A);
        adapter["token_embd.weight.lora_b"] = f32_view(B);
        FoldContext ctx;
        ctx.alpha = 4.0;
        rejects([&] { validate_adapter(adapter, model, ctx); }, "frozen", "frozen embedding refusal");
    }
    // (d) the 4x4 rank-1 fold against the hand computation: F32 bit-exact, Q8_0 byte-exact after requantization
    {
        const int n_in = 4, r = 1, n_out = 4;
        const std::vector<float> w = {0.11f, -0.23f, 0.37f, 0.05f, -0.41f, 0.19f, -0.07f, 0.29f,
                                      0.13f, 0.47f, -0.31f, 0.21f, -0.17f, 0.43f, 0.03f, -0.39f};
        const std::vector<float> A = {0.61f, -0.12f, 0.35f, 0.08f};
        const std::vector<float> B = {-0.27f, 0.44f, 0.16f, -0.33f};
        // F32: the fold is exact arithmetic; the written buffer must equal the hand computation
        {
            std::vector<float> work = w;
            std::vector<uint8_t> out(16 * sizeof(float));
            fold_tensor(work.data(), out.data(), kFoldF32, A.data(), B.data(), n_in, r, n_out, 2.f);
            const std::vector<float> want = hand_fold(w, A, B, n_in, r, n_out, 2.f);
            for (int i = 0; i < 16; ++i)
                check(work[i] == want[i], "F32 4x4 rank-1 fold matches the hand computation");
            std::vector<float> written(16);
            std::memcpy(written.data(), out.data(), written.size() * sizeof(float));
            for (int i = 0; i < 16; ++i)
                check(written[i] == want[i], "F32 4x4 rank-1 written buffer matches");
        }
        // a non-finite target weight is refused before the fold
        {
            std::vector<float> bad = w;
            bad[5] = std::numeric_limits<float>::quiet_NaN();
            std::vector<uint8_t> out(16 * sizeof(float));
            rejects([&] { fold_tensor(bad.data(), out.data(), kFoldF32, A.data(), B.data(), n_in, r, n_out, 2.f); },
                    "non-finite", "non-finite target refusal");
        }
        // Q8_0: the folded bytes must equal the hand fold requantized, and the dequantized result must sit
        // within the rounding tolerance of the hand fold
        {
            const int q_in = 32, q_r = 2, q_out = 4;
            std::vector<float> qw(128), qA(64), qB(8);
            for (int i = 0; i < 128; ++i) qw[i] = 0.6f * std::sin(0.7f * i) - 0.1f;
            for (int i = 0; i < 64; ++i) qA[i] = 0.25f * std::cos(1.3f * i);
            for (int i = 0; i < 8; ++i) qB[i] = 0.25f * std::sin(2.1f * i);
            std::vector<float> work = qw;
            std::vector<uint8_t> out(128 / 32 * 34);
            fold_tensor(work.data(), out.data(), kFoldQ8_0, qA.data(), qB.data(), q_in, q_r, q_out, 4.f);
            const std::vector<float> want = hand_fold(qw, qA, qB, q_in, q_r, q_out, 4.f);
            std::vector<uint8_t> expected(out.size());
            q8_quantize(want.data(), want.size(), expected.data());
            check(std::memcmp(out.data(), expected.data(), out.size()) == 0,
                  "Q8_0 fold equals the hand fold requantized, byte for byte");
            std::vector<float> got(128);
            q8_dequantize(out.data(), 128, got.data());
            float dmax = 0.f;
            for (size_t b = 0; b < out.size() / 34; ++b) {
                uint16_t dh;
                std::memcpy(&dh, out.data() + b * 34, 2);
                dmax = std::max(dmax, f16_to_f32(dh));
            }
            for (int i = 0; i < 128; ++i)
                check(std::fabs(got[i] - want[i]) <= dmax * 0.6f, "Q8_0 fold within the rounding tolerance");
        }
    }
    // (e) the happy path and the normal-engine door: a projection folds to its target type, anything the
    // native loaders do not serve is refused
    {
        ModelTensors model;
        AdapterTensors adapter;
        const std::vector<uint8_t> q8(128 / 32 * 34, 0);
        const std::vector<float> A(64, 0.1f), B(8, 0.2f);
        model["blk.0.attn_q.weight"] = q8_view(q8, 32, 4);
        adapter["blk.0.attn_q.weight.lora_a"] = f32_view2(A, 32, 2);
        adapter["blk.0.attn_q.weight.lora_b"] = f32_view2(B, 2, 4);
        FoldContext ctx;
        ctx.alpha = 4.0;
        std::vector<FoldPlan> plans = validate_adapter(adapter, model, ctx);
        check(plans.size() == 1, "one fold plan");
        check(plans[0].base == "blk.0.attn_q.weight", "plan names the target");
        check(plans[0].target_type == kFoldQ8_0, "plan keeps the Q8_0 target type");
        check(plans[0].alpha == 4.f, "plan carries the alpha");
        // normal engine: the same projection is served; an hc projection is not
        FoldContext nctx;
        nctx.alpha = 4.0;
        nctx.normal_engine = true;
        nctx.for_export = true;
        nctx.model_arch = "qwen4exp";
        nctx.adapter_arch = "qwen4exp";
        plans = validate_adapter(adapter, model, nctx);
        check(plans.size() == 1 && plans[0].target_type == kFoldQ8_0, "normal engine serves the projection");
        model["blk.0.hc_attn_down.weight"] = q8_view(q8, 32, 4);
        adapter["blk.0.hc_attn_down.weight.lora_a"] = f32_view2(A, 32, 2);
        adapter["blk.0.hc_attn_down.weight.lora_b"] = f32_view2(B, 2, 4);
        rejects([&] { validate_adapter(adapter, model, nctx); }, "unsupported native projection",
                "normal engine refuses an unserved projection");
    }
    std::puts("lora fold tests passed");
    return 0;
}

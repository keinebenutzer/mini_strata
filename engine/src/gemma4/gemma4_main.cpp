// src/gemma4/gemma4_main.cpp - the Gemma 4 engine path (GGUF architecture "gemma4"): phase 1, the load side.
//
// What runs here: the file's metadata through strata's own GGUF reader (strata::check_architecture_gemma4), the
// per-layer geometry (core::Gemma4Geometry: head_dim 512 on the full-attention layers and 256 on the
// sliding-window ones, the per-layer KV-head count, the RoPE base and rotated width of each kind), the tensor
// directory checked against the gemma4 layout table (core::check_gemma4_layout - the fused gate_up experts, the
// per-expert .scale companions, the extra norms, the optional attn_v of the full layers), the routed experts
// placed across the two tiers the way the qwen35 path places them (a host-RAM arena plus the VRAM slots the card
// has room for), and a geometry/memory summary.  Exit 0 when all of that worked.
//
// The forward pass runs here since phase 2 as the reference bridge (src/gemma4/gemma4_fwd.hpp, the arithmetic
// copied from gemma4_ref.cpp): --tokens IDS... [--decode N] walks the layers over the weights this file loaded
// and the experts it placed and prints the argmax token plus the top-5 per position.  Since Welle 4c a CUDA
// build runs the same decode on the card (src/gemma4/kernels/gemma4_gpu.cu, the 4b parity kernels): the dense
// side and token_embd sit on the device, the experts stay in the host arena and the 8 per layer the router
// picks are uploaded slice by slice.  --cpu-forward (or GEMMA4_CPU=1) keeps the CPU reference path.
//
// The qwen35 path (src/qwen35) is not touched by this file: the placement below is its own reading of the same
// idea (budget from the card, whole experts per layer in VRAM, the rest on the host), not a shared helper.
#include "strata/gemma4/engine.hpp"

#include "gemma4_fwd.hpp"   // the phase-2 bridge: the reference forward over this file's weights and placement

#include "strata/artifact/gguf_reader.hpp"
#include "strata/core/family_layout.hpp"
#include "strata/quant/dequant.hpp"
#include "strata/quant/types.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#if defined(STRATA_GEMMA4_CUDA)
#include <cuda_runtime.h>
#include <chrono>
// Stufe 1b: the serve loop's plumbing (the reader thread, the line queue, the wait, the stop flag).  Only
// the GPU path has a loop, so these stay inside the CUDA guard and the non-CUDA translation unit is the
// same one it was.
#include <atomic>
#include <condition_variable>
#include <deque>
#include <map>      // Stufe 3: apply_penalties counts the window in a std::map, as q36 does (sampling.hpp:26)
#include <mutex>
#include <random>   // Stufe 2: std::mt19937_64 + uniform_real_distribution for the serve sampler
#include <thread>
#include "kernels/gemma4_gpu.hpp"   // Welle 4c: the GPU decode side (implemented in kernels/gemma4_gpu.cu)
#endif

namespace strata::gemma4 {
namespace {

constexpr const char* kUsage =
    "usage: strata --native MODEL.gguf [--max-context N] [--prefill N] [--kv fp16|fp32]\n"
    "               [--expert-vram GiB | --expert-slots N] [--cpu-threads N] [--no-place] [--list-tensors]\n"
    "               [--tokens IDS... | --tokens-file PATH] [--decode N]   (N <= 4, outside --serve)\n"
    "               [--serve] [--max-new N]   (serve: requests on stdin, answers with the q36 protocol lines)\n"
    "               [--cpu-forward] [--gpu LIST]   (CUDA builds decode on the card unless --cpu-forward)\n"
    "  (phase 1 reads, checks and places the model; --tokens then runs the forward and prints the\n"
    "   argmax token plus the top-5 with logit/logprob per position)\n";

struct Options {
    std::string model;
    int64_t max_context = 8192;
    int64_t prefill = 512;
    std::string kv = "fp16";   // the KV cell's element: fp16 (2 B) or fp32 (4 B)
    double expert_vram = -1;   // GiB the routed experts may take; -1 = what the card has left after the reserve
    int64_t expert_slots = 0;  // experts per layer in VRAM; 0 = derived from the budget
    int cpu_threads = 0;
    bool no_place = false;
    bool list_tensors = false;
    std::vector<int64_t> tokens;   // --tokens / --tokens-file: the prompt ids; non-empty = run the phase-2 forward
    int64_t decode = 0;            // --decode: greedy continuations after the prompt (capped at 4)
    bool cpu_forward = false;      // --cpu-forward: keep the CPU reference forward even in a CUDA build
    bool serve = false;            // --serve: persistent request loop (Stufe 1b), q36 protocol lines on stdout
    int64_t max_new = 0;           // --max-new: default steps per request; a request's own count wins
    int batch = 1;                 // PP window per request (used from 1b on)
};

bool parse_args(int argc, char** argv, Options& o, std::string& err) {
    for (int i = 1; i < argc; ++i) {
        const char* a = argv[i];
        auto need_value = [&](const char* name, std::string& dst) {
            if (i + 1 >= argc) {
                err = std::string(name) + " needs a value";
                return false;
            }
            dst = argv[++i];
            return true;
        };
        if (!std::strcmp(a, "--native") || !std::strcmp(a, "--model")) {
            if (!need_value(a, o.model)) return false;
        } else if (!std::strcmp(a, "--max-context")) {
            std::string v;
            if (!need_value(a, v)) return false;
            o.max_context = std::strtoll(v.c_str(), nullptr, 10);
        } else if (!std::strcmp(a, "--prefill") || !std::strcmp(a, "--chunk")) {
            std::string v;
            if (!need_value(a, v)) return false;
            o.prefill = std::strtoll(v.c_str(), nullptr, 10);
        } else if (!std::strcmp(a, "--kv")) {
            if (!need_value(a, o.kv)) return false;
        } else if (!std::strcmp(a, "--expert-vram")) {
            std::string v;
            if (!need_value(a, v)) return false;
            o.expert_vram = std::strtod(v.c_str(), nullptr);
        } else if (!std::strcmp(a, "--expert-slots")) {
            std::string v;
            if (!need_value(a, v)) return false;
            o.expert_slots = std::strtoll(v.c_str(), nullptr, 10);
        } else if (!std::strcmp(a, "--cpu-threads")) {
            std::string v;
            if (!need_value(a, v)) return false;
            o.cpu_threads = (int) std::strtol(v.c_str(), nullptr, 10);
        } else if (!std::strcmp(a, "--tokens")) {
            // consume every following plain integer as a prompt token id (e.g. --tokens 2 45890 30335)
            while (i + 1 < argc) {
                const char* v = argv[i + 1];
                char* end = nullptr;
                long t = std::strtol(v, &end, 10);
                if (end == v || *end != '\0') break;   // not a plain integer: the list ends here
                o.tokens.push_back((int64_t) t);
                ++i;
            }
            if (o.tokens.empty()) {
                err = "--tokens needs at least one token id";
                return false;
            }
        } else if (!std::strcmp(a, "--tokens-file")) {
            // pretokenized prompt ids from a file, commas or whitespace between them (same contract as
            // generate.cpp's --tokens-file, which the family switch never reaches for gemma4)
            std::string path;
            if (!need_value(a, path)) return false;
            FILE* f = std::fopen(path.c_str(), "rb");
            if (!f) { err = "cannot open --tokens-file " + path; return false; }
            std::string all;
            char buf[4096];
            size_t got;
            while ((got = std::fread(buf, 1, sizeof buf, f)) > 0) all.append(buf, got);
            std::fclose(f);
            const char* p = all.c_str();
            while (*p) {
                while (*p == ' ' || *p == ',' || *p == '\n' || *p == '\r' || *p == '\t') ++p;
                if (!*p) break;
                char* end = nullptr;
                long t = std::strtol(p, &end, 10);
                if (end == p) { err = "--tokens-file: not a number near '" + std::string(p, 24) + "'"; return false; }
                o.tokens.push_back((int64_t) t);
                p = end;
            }
            if (o.tokens.empty()) { err = "--tokens-file has no token ids"; return false; }
        } else if (!std::strcmp(a, "--decode")) {
            std::string v;
            if (!need_value(a, v)) return false;
            o.decode = std::strtoll(v.c_str(), nullptr, 10);
            if (!o.serve && (o.decode < 0 || o.decode > 4)) {   // the cap is one-shot only; serve takes the count from the request
                err = "--decode is capped at 4";
                return false;
            }
        } else if (!std::strcmp(a, "--cpu-forward")) {
            o.cpu_forward = true;
        } else if (!std::strcmp(a, "--gpu")) {
            // generate.cpp exports CUDA_VISIBLE_DEVICES before the first CUDA call and switches to this
            // main() with the full argv; for a direct strata-gemma4 call do the same here
            std::string v;
            if (!need_value(a, v)) return false;
            if (!std::getenv("CUDA_VISIBLE_DEVICES")) setenv("CUDA_VISIBLE_DEVICES", v.c_str(), 1);
        } else if (!std::strcmp(a, "--no-place")) {
            o.no_place = true;
        } else if (!std::strcmp(a, "--list-tensors")) {
            o.list_tensors = true;
        } else if (!std::strcmp(a, "--serve")) {
            o.serve = true;
        } else if (!std::strcmp(a, "--max-new")) {
            std::string v;
            if (!need_value(a, v)) return false;
            o.max_new = std::strtoll(v.c_str(), nullptr, 10);
        } else if (!std::strcmp(a, "--help") || !std::strcmp(a, "-h")) {
            std::printf("%s", kUsage);
            return false;
        } else if (o.serve && !std::strncmp(a, "--", 2)) {
            // serve passes the config's args plus a few of its own: one this engine does not have is said
            // and skipped (with its value), not fatal  (form: q36_engine.cu:5405-5411)
            const bool val = i + 1 < argc && std::strncmp(argv[i + 1], "--", 2) != 0;
            std::fprintf(stderr, "strata-gemma4: ignoring %s%s%s (not an option of this engine)\n", a,
                         val ? " " : "", val ? argv[i + 1] : "");
            if (val) ++i;
        } else {
            err = std::string("unknown argument ") + a;
            return false;
        }
    }
    if (o.model.empty()) {
        err = "no model given (--native MODEL.gguf)";
        return false;
    }
    if (o.max_context <= 0) o.max_context = 8192;
    if (o.prefill <= 0) o.prefill = 512;
    if (o.kv != "fp16" && o.kv != "fp32") {
        err = "--kv is fp16 or fp32";
        return false;
    }
    if (!o.serve && o.decode > 0 && o.tokens.empty()) {   // serve requests bring their own tokens (generate.cpp:5008)
        err = "--decode needs --tokens";
        return false;
    }
    return true;
}

double gib(size_t bytes) { return (double) bytes / (double) (1ull << 30); }

/// One expert's slice inside a 3D tensor [ne0, ne1, ne2] (dim 0 contiguous): ggml lays a quantized tensor out in
/// whole blocks, so the slice is ne1 rows of (ne0 / elems_per_block) blocks.  Both of gemma4's expert tensors
/// divide exactly (2816 = 11 * 256, 704 = 22 * 32), so the slice is the tensor's payload / ne2.
size_t expert_slice_bytes(const strata::TensorInfo& t, int64_t ne0, int64_t ne1) {
    int elems = 0, bytes = 0;
    if (!strata::block_geometry(t.type, elems, bytes)) return 0;
    if (ne0 <= 0 || ne1 <= 0 || ne0 % elems) return 0;
    return (size_t) (ne0 / elems) * (size_t) bytes * (size_t) ne1;
}

/// One layer of the load plan: its attention shape (from the SWA/full pattern), the bytes of its dense tensors,
/// and the routed experts' blob geometry (the fused gate_up slice, the down slice, their sum = one expert).
struct LayerPlan {
    bool swa = false;
    int64_t head_dim = 0, head_kv = 0, n_rot = 0;
    double rope_base = 0;
    size_t dense_bytes = 0;   // everything of the layer except the two routed expert tensors
    size_t gu_slice = 0, dn_slice = 0, stride = 0;
    const strata::TensorInfo* gu = nullptr;
    const strata::TensorInfo* dn = nullptr;
    size_t gu_shard = 0, dn_shard = 0;
    int64_t slots = 0;        // experts of this layer placed in VRAM
    size_t host_off = 0;      // where its host-tier experts begin in the arena
    bool unplaced = false;    // the card refused this layer: its experts stay where the file has them
};

/// The bytes a KV cache needs for `ctx` tokens: K and V of every layer's KV heads.  The sliding-window layers
/// keep only `sliding_window` positions, so `windowed` says what a running model actually holds.
struct KvBudget {
    size_t flat = 0;      // every layer keeps the whole context
    size_t windowed = 0;  // the SWA layers keep their window
};

KvBudget kv_budget(const strata::core::Gemma4Geometry& g, int64_t ctx, size_t cell_bytes) {
    KvBudget k;
    for (int64_t l = 0; l < g.n_layers; ++l) {
        const size_t per_token = (size_t) g.n_head_kv(l) * (size_t) g.head_dim(l) * 2 /*K,V*/ * cell_bytes;
        k.flat += per_token * (size_t) ctx;
        const int64_t span = g.is_swa_layer(l) ? std::min<int64_t>(ctx, g.sliding_window) : ctx;
        k.windowed += per_token * (size_t) span;
    }
    return k;
}

/// Serve protocol output (Stufe 1a: only the helpers and the READY line, the request loop comes in 1b).
/// In serve mode the per-position human line is replaced by these q36 protocol lines, the forms kept one
/// to one from q36_engine.cu: READY :5284, T :5227, PP :5137-5138, DONE :5266-5267.  Outside serve mode
/// none of them is called and every human line stays exactly as it is today.  Gemma has no MTP, so the
/// DONE line's accepted/offered fields are the literal 0 the q36 line already prints for them.
void say_ready(int64_t ctx) {   // q36_engine.cu:5284
    std::printf("READY %lld stop\n", (long long) ctx);
    std::fflush(stdout);
}
[[maybe_unused]] void say_token(int64_t id) {   // q36_engine.cu:5227
    std::printf("T %lld\n", (long long) id);
    std::fflush(stdout);
}
[[maybe_unused]] void say_pp(int64_t done, int64_t fresh, double ms, double tps) {   // q36_engine.cu:5137-5138
    std::printf("PP %lld %lld %.0f %.1f\n", (long long) done, (long long) fresh, ms, tps);
    std::fflush(stdout);
}
[[maybe_unused]] void say_done(int64_t produced, size_t prompt_len, double prompt_ms, double decode_ms,
                               const char* finish, size_t reuse, int64_t fresh) {   // q36_engine.cu:5266-5267
    std::printf("DONE %lld %zu %.1f %.1f %s 0 0 %zu 0 0 0 0 0.0 %lld 0\n",
                (long long) produced, prompt_len, prompt_ms, decode_ms, finish, reuse, (long long) fresh);
    std::fflush(stdout);
}

}  // namespace

#if defined(STRATA_GEMMA4_CUDA)
/// Milliseconds since a point in time (the q36 loop's ms_since, the same clock its t0 / d0 use).
double ms_since(std::chrono::steady_clock::time_point t) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count();
}

/// Stufe 1b: the GPU side of one process, moved out of run_gpu_forward so the serve loop can run the same
/// forward again and again while the card, the weights, the KV buffer and the pinned arena stay where they
/// are (plan 3.1 points 7 and 8: create before the serve branch, destroy only at the loop's end).  No
/// arithmetic changed: load() is the upload block that used to sit inside run_gpu_forward (1a's lines
/// 289-378, its printf lines and formats kept), step() is one turn of that loop (1a's 393-449) with the
/// same calls and the same stderr messages.  Only the log_softmax pass and the human `pos ...` line are
/// gated on want_top5, so a serve request skips them and a one-shot run prints what it printed before.
struct Runtime {
    gpu::State* S = nullptr;
    strata::core::Gemma4Geometry g;
    std::vector<gpu::ExpertHost> ex;      // the expert views per layer: the arena's blobs, else the file
    const uint8_t* embd_data = nullptr;   // token_embd's payload, still in the file's mapping
    int embd_type = 0;                    // its ggml type, one row's bytes in the file's layout, its scale
    size_t rb = 0;
    const float* outn = nullptr;          // output_norm: head_logits reads it from the host every position
    float escale = 1.0f;
    int64_t ctx = 0;                      // the cap the card gave us: the KV holds exactly this many positions
    int64_t NE = 0, NL = 0, n_vocab = 0;
    std::vector<float> logits, row;       // scratch, reused by every position
    std::vector<int> top_ids;
    std::vector<float> top_wts;
    std::string err;

    /// The upload.  A failure frees the State here, leaves the message in `err` and returns false: the
    /// caller prints `strata-gemma4: %s` and exits 3, exactly as run_gpu_forward did, and nothing is left
    /// behind - so serve() only ever sees a fully loaded Runtime and the loop's one destroy is the only one.
    bool load(strata::GgufModel& model, const strata::core::Gemma4Geometry& geom,
              const std::vector<LayerPlan>& plans, const std::vector<uint8_t>& arena,
              const Options& o, int cap) {
        g = geom;
        NE = g.n_embd; NL = g.n_layers; n_vocab = g.n_vocab;
        S = gpu::create(g, cap, err);
        if (!S) return false;
        ctx = cap;
        // the scratch step() writes into: the vocabulary's logits, the embedding row, the router's top-8.
        // 1a sized these inside run_gpu_forward; they belong to the Runtime now, so they are sized here -
        // an empty row would make step()'s memcpy and its `row[i] *= escale` write through a null pointer.
        logits.assign((size_t) n_vocab, 0.0f);
        row.assign((size_t) NE, 0.0f);
        top_ids.assign((size_t) g.n_expert_used, 0);
        top_wts.assign((size_t) g.n_expert_used, 0.0f);

        size_t sh = 0;
        const strata::TensorInfo* t_embd = model.find("token_embd.weight", &sh);
        const strata::TensorInfo* t_rope = model.find("rope_freqs.weight", &sh);
        const strata::TensorInfo* t_outn = model.find("output_norm.weight", &sh);
        if (!t_embd || !t_rope || !t_outn) {
            err = "token_embd / rope_freqs / output_norm missing";
            gpu::destroy(S); S = nullptr;
            return false;
        }
        embd_data = model.shard(sh).tensor_data(*t_embd);
        outn = (const float*) model.shard(sh).tensor_data(*t_outn);
        embd_type = (int) t_embd->type;
        rb = (size_t) strata::tensor_payload_bytes(*t_embd) / (size_t) n_vocab;
        escale = sqrtf((float) NE);

        const auto t_load0 = std::chrono::steady_clock::now();
        if (!gpu::load_rope_freqs(S, (const float*) model.shard(sh).tensor_data(*t_rope), (int) t_rope->shape[0], err) ||
            !gpu::load_token_embd(S, embd_data, (size_t) strata::tensor_payload_bytes(*t_embd), err)) {
            gpu::destroy(S); S = nullptr;
            return false;
        }
        ex.resize((size_t) NL);
        for (int64_t l = 0; l < NL; ++l) {
            const LayerPlan& p = plans[(size_t) l];
            const std::string pre = "blk." + std::to_string(l) + ".";
            gpu::DenseHost th;
            size_t s2 = 0;
            auto pick = [&](const char* name, const uint8_t** dst, int* typevar = nullptr) {
                const strata::TensorInfo* t = model.find(pre + name, &s2);
                if (!t) { err = pre + name + ": missing"; return false; }
                *dst = model.shard(s2).tensor_data(*t);
                if (typevar) *typevar = (int) t->type;
                return true;
            };
            if (!pick("attn_norm.weight", &th.attn_norm) ||
                !pick("attn_q.weight", &th.attn_q, &th.attn_q_type) ||
                !pick("attn_q_norm.weight", &th.attn_q_norm) ||
                !pick("attn_k.weight", &th.attn_k) ||
                !pick("attn_k_norm.weight", &th.attn_k_norm) ||
                !pick("attn_output.weight", &th.attn_output, &th.attn_output_type) ||
                !pick("ffn_norm.weight", &th.ffn_norm) ||
                !pick("ffn_gate.weight", &th.ffn_gate) ||
                !pick("ffn_up.weight", &th.ffn_up) ||
                !pick("ffn_down.weight", &th.ffn_down) ||
                !pick("post_attention_norm.weight", &th.post_attention_norm) ||
                !pick("post_ffw_norm.weight", &th.post_ffw_norm) ||
                !pick("post_ffw_norm_1.weight", &th.post_ffw_norm_1) ||
                !pick("post_ffw_norm_2.weight", &th.post_ffw_norm_2) ||
                !pick("pre_ffw_norm_2.weight", &th.pre_ffw_norm_2) ||
                !pick("layer_output_scale.weight", &th.out_scale) ||
                !pick("ffn_gate_inp.weight", &th.gate_inp) ||
                !pick("ffn_gate_inp.scale", &th.gate_inp_scale) ||
                !pick("ffn_down_exps.scale", &th.dn_scale)) {
                gpu::destroy(S); S = nullptr;
                return false;
            }
            const strata::TensorInfo* tv = model.find(pre + "attn_v.weight", &s2);
            th.attn_v = tv ? model.shard(s2).tensor_data(*tv) : nullptr;   // full layers: V = the raw K projection
            if (!gpu::load_layer_dense(S, (int) l, th, err)) {
                err = "layer " + std::to_string(l) + ": " + err;
                gpu::destroy(S); S = nullptr;
                return false;
            }
            // the expert view follows the placement: slots == 0 means the arena holds all 128 experts of the
            // layer back to back ([gate_up|down]); --no-place or a refused layer keeps the file's own layout
            if (!o.no_place && !p.unplaced && !arena.empty()) {
                ex[(size_t) l].gu = arena.data() + p.host_off;
                ex[(size_t) l].dn = ex[(size_t) l].gu + p.gu_slice;
                ex[(size_t) l].gu_stride = p.stride;
                ex[(size_t) l].dn_stride = p.stride;
            } else {
                ex[(size_t) l].gu = model.shard(p.gu_shard).tensor_data(*p.gu);
                ex[(size_t) l].dn = model.shard(p.dn_shard).tensor_data(*p.dn);
                ex[(size_t) l].gu_stride = p.gu_slice;
                ex[(size_t) l].dn_stride = p.dn_slice;
            }
        }
        // Welle 4d M2: die Host-Arena pinnen (ohne Pin ist cudaMemcpyAsync faktisch synchron) und den
        // Experten-Cache in VRAM einrichten.  Beides darf fehlschlagen - dann laeuft der 4c-Pfad weiter.
        std::string perr;
        const bool pinned = gpu::pin_host_arena(arena.data(), arena.size(), perr);
        std::printf("  arena pin    : %s (%zu B)%s\n", pinned ? "cudaHostRegister ok" : "nicht gepinnt",
                    arena.size(), pinned ? "" : (" - " + perr).c_str());
        perr.clear();
        if (std::getenv("GEMMA4_DBG")) std::fprintf(stderr, "[main] vor enable_expert_cache NL=%lld\n", (long long) NL), std::fflush(stderr);
        if (!gpu::enable_expert_cache(S, ex.data(), NL, -1, perr) && !perr.empty())
            std::printf("  expert cache : AUS (%s)\n", perr.c_str());
        const double load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_load0).count();
        std::printf("  gpu load   : rope + token_embd + dense side onto the card in %.2f s\n", load_s);
        std::printf("  gpu experts: host arena, %lld slices uploaded per layer step (top-%lld)\n",
                    (long long) g.n_expert_used, (long long) g.n_expert_used);
        return true;
    }

    /// One position: the token's embedding row dequantized on the host and uploaded, the layers (each
    /// writes this token's K/V into cell `pos` and attends 0..pos), the head, and one scan over the
    /// vocabulary for the argmax and the 5-best heap.  false on the paths that set rc = 3 before, with
    /// the same message on stderr.
    bool step(int64_t pos, int64_t tok, double& max_logit, double& log_lse, float& max_abs,
              int64_t& max_id, std::vector<std::pair<float, int64_t>>& top, bool want_top5) {
        const auto te0 = std::chrono::steady_clock::now();
        const uint8_t* r = embd_data + (size_t) tok * rb;
        if (embd_type == (int) strata::quant::Type::F32) {
            std::memcpy(row.data(), r, sizeof(float) * (size_t) NE);
        } else if (!strata::quant::dequant_row((strata::quant::Type) embd_type, r, row.data(), NE)) {
            std::fprintf(stderr, "strata-gemma4: no reference dequantizer for token_embd type %d\n", embd_type);
            return false;
        }
        for (int64_t i = 0; i < NE; ++i) row[i] *= escale;   // embedding scaled by sqrt(n_embd) (gemma4.cpp:1141)
        if (!gpu::set_embedding(S, row.data(), err)) { std::fprintf(stderr, "strata-gemma4: %s\n", err.c_str()); return false; }
        if (gpu::prof_on())
            gpu::prof_host("embedding (dequant+upload)",
                           std::chrono::duration<double>(std::chrono::steady_clock::now() - te0).count() * 1e3);
        const auto tv0 = std::chrono::steady_clock::now();
        for (int64_t l = 0; l < NL; ++l) {
            if (!gpu::forward_layer(S, (int) l, (int) pos, ex[(size_t) l], top_ids.data(), top_wts.data(), err)) {
                std::fprintf(stderr, "strata-gemma4: layer %lld pos %lld: %s\n", (long long) l, (long long) pos, err.c_str());
                return false;
            }
        }
        if (!gpu::head_logits(S, outn, logits.data(), err)) { std::fprintf(stderr, "strata-gemma4: %s\n", err.c_str()); return false; }
        if (gpu::prof_on())
            gpu::prof_host("30 Schichten (wall)",
                           std::chrono::duration<double>(std::chrono::steady_clock::now() - tv0).count() * 1e3);

        // top-k of this position (the reference driver's min-heap), argmax, log_softmax
        const auto ts0 = std::chrono::steady_clock::now();
        auto less_val = [](const std::pair<float, int64_t>& a, const std::pair<float, int64_t>& b) { return a.first < b.first; };
        top.clear();
        top.reserve(6);
        max_logit = -INFINITY; max_abs = 0.0f; max_id = -1;
        for (int64_t i = 0; i < n_vocab; ++i) {
            const float v = logits[(size_t) i];
            if (!(v == v)) { std::fprintf(stderr, "strata-gemma4: NaN in logits at pos %lld vocab %lld\n", (long long) pos, (long long) i); return false; }
            if (fabsf(v) > max_abs) max_abs = fabsf(v);
            if ((int) top.size() < 5) { top.push_back({ v, i }); std::push_heap(top.begin(), top.end(), less_val); }
            else if (v > top[0].first) { std::pop_heap(top.begin(), top.end(), less_val); top.back() = { v, i }; std::push_heap(top.begin(), top.end(), less_val); }
            if (v > max_logit) { max_logit = v; max_id = i; }
        }
        if (want_top5) {   // the human per-position line, and the log_softmax pass only it needs
            std::sort(top.begin(), top.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
            double lse = 0.0;
            for (int64_t i = 0; i < n_vocab; ++i) lse += exp((double) logits[(size_t) i] - (double) max_logit);
            log_lse = log(lse) + (double) max_logit;
            std::printf("pos %lld tok %lld logit %.6f logprob %.6f maxabs %.4f | top5:",
                        (long long) pos, (long long) max_id, max_logit, max_logit - log_lse, max_abs);
            for (auto& t : top) std::printf(" %lld:%.4f(%.4f)", (long long) t.second, t.first, t.first - log_lse);
            std::printf("\n");
            fflush(stdout);
        }
        if (gpu::prof_on())
            gpu::prof_host("vokabel-scan+lse (host)",
                           std::chrono::duration<double>(std::chrono::steady_clock::now() - ts0).count() * 1e3);
        return true;
    }
};

/// Welle 4c: the one-shot GPU forward (no --serve): the same loop over a Runtime load_phase1 loaded, the
/// same human lines, and the destroy at its end - this path has no loop that could outlive the State.
/// The output lines are fwd::generate_tokens' format one to one, so a CPU and a GPU run diff directly.
int run_gpu_forward(Runtime& R, const Options& o) {
    std::vector<int64_t> seq = o.tokens;
    const int64_t n_prompt = (int64_t) o.tokens.size();   // seq grows while decoding - the bound must not follow it
    std::vector<std::pair<float, int64_t>> top;
    const auto t_dec0 = std::chrono::steady_clock::now();
    int64_t pos = 0;
    int rc = 0;
    for (int64_t step = 0; step < n_prompt + o.decode; ++step) {
        const int64_t tok = step < n_prompt ? seq[(size_t) step] : seq.back();
        double max_logit = 0, log_lse = 0;
        float max_abs = 0;
        int64_t max_id = -1;
        if (!R.step(pos, tok, max_logit, log_lse, max_abs, max_id, top, true)) { rc = 3; break; }
        if (step + 1 >= n_prompt + o.decode) break;
        seq.push_back(max_id);   // greedy
        ++pos;
    }
    const double dec_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_dec0).count();
    if (!rc)
        std::printf("  gpu decode   : %lld positions in %.2f s = %.1f tokens/s\n",
                    (long long) (n_prompt + o.decode), dec_s, (double) (n_prompt + o.decode) / dec_s);
    if (R.S->cache_k > 0)
        std::printf("  cache        : K=%d je Schicht, %ld Uploads, %ld Hits (%.1f%% Wiederverwendung)\n",
                    R.S->cache_k, R.S->cache_uploads, R.S->cache_hits,
                    100.0 * (double) R.S->cache_hits / (double) (R.S->cache_hits + R.S->cache_uploads + 1));
    gpu::prof_report();
    gpu::destroy(R.S);
    R.S = nullptr;
    return rc;
}

/// A batch slot: a session decoding in it (q36_engine.cu:4707-4718).  What survives here without a
/// sampler and without MTP: the token to feed next, how many it has produced, its budget and its clock.
struct Slot {
    bool active = false, stop = false;
    int64_t x = 0;
    int64_t produced = 0, max_new = 0;
    std::chrono::steady_clock::time_point t0{};
};

/// One conversation this process can resume: the q36 Sess fields that mean something for Gemma - live
/// (:1758), pos (:1756), used (:1761), active (:1760).  There is no per-session KV: the kernels keep ONE
/// contiguous cache per State (gemma4_gpu.hpp:93, allocated at gemma4_gpu.cu:292), so one State holds one
/// session and that session owns the whole cache.  Cell i holds live[i] - forward_layer writes a token's
/// K/V at cell `pos` and attends 0..pos - so pos == live.size() and every cell above it is stale and
/// never read.  Starting over needs no reset: the cells are simply rewritten from 0.
struct Sess {
    std::vector<int32_t> live;
    int64_t pos = 0;
    uint64_t used = 0;
    bool active = false;
};

/// A request's prompt ids, commas or spaces between them (q36_engine.cu:4604-4616; the tolerant scan is
/// the same one, Gemma's ids fit in int64_t).
std::vector<int64_t> parse_ids(const char* s) {
    std::vector<int64_t> v;
    while (*s) {
        while (*s == ',' || *s == ' ') ++s;
        if (!*s) break;
        char* e = nullptr;
        const long long x = std::strtoll(s, &e, 10);
        if (e == s) break;
        v.push_back(x);
        s = e;
    }
    return v;
}

/// Stufe 2: one request's sampler settings - the keys the frontend sends (q36_engine.cu:5037-5045),
/// with q36's defaults (engine/include/strata/qwen35/sampling.hpp:14-16): temperature 0 = greedy, top_p 1
/// = no cut, top_k 0 = no cut (a sampled request then uses q36's 64, q36_engine.cu:4577), seed 0 = the
/// documented stable default (q36 seeds its rng with smp.seed at :5169 and its own default is 0).
/// Stufe 3 adds q36's min_p and its three penalties (sampling.hpp:14-15): min_p 0 = no cut, repeat 1 /
/// freq 0 / present 0 = no penalty.  last_n is q36's window width (sampling.hpp:15: 0 switches the
/// penalties off, < 0 counts the whole history); q36's own default is 0, this engine defaults to 64
/// because that is what the frontend sends whenever a penalty is set (serve/server.py sampling_keys
/// :1336-1372), so a penalty without penalty_last_n still works.
/// active() stays the temperature test ALONE (hard rule of this wave): a request without temperature - or
/// with temperature 0 - runs the untouched argmax path, not even the penalty pass.  q36 would penalise a
/// temperature-0 request too (apply_penalties sits before its argmax, q36_engine.cu:4575-4576); the Gemma
/// line deliberately does not, so a penalty-only request stays greedy.
struct GemmaSampling {
    float temperature = 0.f;
    float top_p = 1.f;
    float min_p = 0.f;                                  // sampling.hpp:14: 0 = no min_p cut
    float repeat = 1.f, freq = 0.f, present = 0.f;     // sampling.hpp:14: 1 / 0 / 0 = no penalty
    int top_k = 0;
    int last_n = 64;                                    // sampling.hpp:15, here the frontend's 64
    unsigned long long seed = 0;
    bool active() const { return temperature > 0.f; }   // absent or 0: the argmax path, untouched
    bool penalties() const { return repeat != 1.f || freq != 0.f || present != 0.f; }   // sampling.hpp:17 shape
};

/// Stufe 3: q36's penalty pass on the host row - the same math as
/// engine/include/strata/qwen35/sampling.hpp:24-35, copied because this file may not include that header:
/// the last `last_n` history tokens are counted (all of them when last_n < 0, none when last_n == 0), a
/// repeat > 1 divides a positive logit and multiplies a negative one, freq scales the count, present is
/// flat.  A history token outside the row takes no penalty (sampling.hpp:29).  No GPU work and no new
/// allocation: `lg` is R.logits, the host vector gpu::head_logits downloads whole every step
/// (kernels/gemma4_gpu.cu:702, cudaMemcpy of n_vocab floats), so the next step overwrites every change.
void apply_penalties(std::vector<float>& lg, const GemmaSampling& s, const std::vector<int32_t>& hist) {
    if (s.last_n != 0 && s.penalties()) {                    // sampling.hpp:25
        std::map<int, int> cnt;                              // sampling.hpp:26
        const size_t from = s.last_n < 0 || (size_t) s.last_n >= hist.size()
                                ? 0 : hist.size() - (size_t) s.last_n;   // sampling.hpp:27
        for (size_t i = from; i < hist.size(); ++i) ++cnt[hist[i]];      // sampling.hpp:28
        for (const auto& [id, c] : cnt) {                    // sampling.hpp:29-33
            if (id < 0 || (size_t) id >= lg.size()) continue;
            float& v = lg[(size_t) id];
            if (s.repeat != 1.f) v = v > 0 ? v / s.repeat : v * s.repeat;
            v -= (float) c * s.freq + s.present;
        }
    }
}

/// Stufe 3: the history the penalties count - q36's #4590 rule (sampling.hpp:38-45): only the reply's own
/// tokens, seeded with the last prompt token (the one the first decode step feeds back), so the prompt's
/// numbers and a quoted earlier answer are not penalised.  Grows with every emitted token, as q36 grows
/// it inside emit (q36_engine.cu:5173 seeds, :5229 pushes).  The STRATA_PENALTY_PROMPT toggle
/// (sampling.hpp:43, via strata::kernels::penalty_counts_prompt) is NOT wired here - open point.
std::vector<int32_t> penalty_hist_start(const std::vector<int64_t>& ids) {
    if (ids.empty()) return {};
    return std::vector<int32_t>(1, (int32_t) ids.back());
}

/// One token out of the logits row `lg` - the row step() left in R.logits, which is ALREADY softcapped:
/// kernels/gemma4_gpu.cu:696 runs softcap_k (cap * tanh(x / cap), cap = g.softcap = 30) before the copy
/// to the host, so the softcap sits in front of everything below, as it does in the reference forward
/// (gemma4_ref.cpp:354 "logits [n_vocab], softcapped").  The order is q36's sample() (q36_engine.cu:4574-
/// 4600) in full: the penalties on the row (apply_penalties, :4575), the top_k cut (:4577-4581), the
/// temperature's softmax over the survivors (:4582-4585), then min_p and top_p over that distribution in
/// q36's single scan (:4586-4591: a candidate below min_p of the best one's probability ends the run there,
/// the top_p cut keeps one more), one uniform draw over the survivors (:4593-4600).  `lg` is taken by
/// reference and the penalties rewrite it in place, exactly as q36 rewrites its host row; the next step's
/// head_logits downloads the whole row again (kernels/gemma4_gpu.cu:702), so nothing stale survives.
/// Same row, same history and same rng state -> the same token; no GPU allocation, the row is the host
/// vector step() filled (gpu::head_logits writes logits_host, kernels/gemma4_gpu.hpp:138).
int sample_row(std::vector<float>& lg, const GemmaSampling& s, const std::vector<int32_t>& hist,
               std::mt19937_64& rng) {
    apply_penalties(lg, s, hist);                          // :4575: penalties first, before any ranking
    const int kk = std::max(1, std::min(s.top_k > 0 ? s.top_k : 64, (int) lg.size()));   // :4577
    std::vector<int> idx(lg.size());                       // :4578-4580
    for (size_t i = 0; i < idx.size(); ++i) idx[i] = (int) i;
    std::partial_sort(idx.begin(), idx.begin() + kk, idx.end(), [&](int a, int b) { return lg[a] > lg[b]; });
    idx.resize((size_t) kk);                               // :4581
    std::vector<double> p(idx.size());
    const double mx = lg[(size_t) idx[0]];
    double sum = 0;                                        // :4582-4585
    for (size_t i = 0; i < idx.size(); ++i) sum += (p[i] = std::exp((lg[(size_t) idx[i]] - mx) / s.temperature));
    size_t keep = idx.size();                              // :4586-4591, min_p and top_p over the normalised row
    double cum = 0;
    for (size_t i = 0; i < idx.size(); ++i) {
        if (p[i] / sum < s.min_p * (p[0] / sum)) { keep = i; break; }   // :4589: below min_p of the best -> cut here
        cum += p[i] / sum;
        if (cum >= s.top_p) { keep = i + 1; break; }
    }
    keep = std::max<size_t>(1, keep);                      // :4592: the best candidate always survives
    double tot = 0;
    for (size_t i = 0; i < keep; ++i) tot += p[i];        // :4593-4595
    std::uniform_real_distribution<double> u(0.0, tot);
    double r = u(rng);
    for (size_t i = 0; i < keep; ++i) {                   // :4596-4600: the token whose slice covers the draw
        if ((r -= p[i]) <= 0) return idx[i];
    }
    return idx[keep - 1];
}

/// The request loop (serve/server.py), the q36 shape (struct :4725-4741, run() :5300-5313) with one
/// session and no batch: GEN lines in, T / PP / DONE out, STOP on the control lines.  Model, KV and the
/// pinned arena stay resident for the whole loop - that is the point of Stufe 1 - and READY was already
/// printed by load_phase1, where the load happened.
struct Serve {
    Runtime& R;
    const Options& o;
    std::mutex mu;
    std::condition_variable cv;
    std::deque<std::string> lines;
    bool eof = false;
    std::atomic<bool> stop{false};
    std::vector<Slot> slots;
    int n_active = 0;
    std::vector<Sess> sess;   // one session, and the KV itself is R.S's buffer (see Sess)
    uint64_t use_clock = 0;

    explicit Serve(Runtime& r, const Options& opt) : R(r), o(opt), slots(1), sess(1) {}

    /// BSTOP / BYIELD lines among the queued ones: applied now, a window is a moment away at most
    /// (q36_engine.cu:4744-4757).
    void poll_control() {
        std::lock_guard<std::mutex> lk(mu);
        for (auto it = lines.begin(); it != lines.end();) {
            if (it->rfind("BSTOP ", 0) == 0) {
                const int b = std::atoi(it->c_str() + 6);
                if (b >= 0 && b < (int) slots.size()) slots[(size_t) b].stop = true;
                it = lines.erase(it);
            } else if (it->rfind("BYIELD", 0) == 0) {   // (a read here does not give way: the server then goes on)
                it = lines.erase(it);
            } else {
                ++it;
            }
        }
    }

    /// One token of every active slot, no proposals (q36_engine.cu:4913-4950).  This wave has one session
    /// and request() decodes its answer inline, so no slot is ever registered and this is the batch hook
    /// that stays unused while there is one session - but it is the shape run() calls, so it stays real,
    /// and it terminates: one forward per active slot per call, and a slot that ends leaves n_active,
    /// which is what lets run() go back to waiting instead of spinning.
    void window_plain() {
        bool any = false;
        for (const Slot& sl : slots)
            if (sl.active) any = true;
        if (!any) return;
        for (size_t b = 0; b < slots.size(); ++b) {
            Slot& sl = slots[b];
            if (!sl.active) continue;
            Sess& ss = sess[b];   // slot and session are the same thing while there is one of each
            double max_logit = 0, log_lse = 0;
            float max_abs = 0;
            int64_t y = -1;
            std::vector<std::pair<float, int64_t>> top;
            const bool ok = R.step(ss.pos, sl.x, max_logit, log_lse, max_abs, y, top, false);
            ss.live.push_back((int32_t) sl.x);
            ++ss.pos;
            if (!ok) y = sl.x;   // no logits this window: repeat the token we fed, the slot ends below anyway
            std::printf("BT %d %d\n", (int) b, (int) y);
            ++sl.produced;
            const char* fin = !ok ? "length" : y == 1 ? "stop" : sl.stop ? "cancel"
                              : sl.produced >= sl.max_new ? "length" : ss.pos + 1 > R.ctx ? "length" : nullptr;
            if (fin) {
                std::printf("BDONE %d %lld %s %.1f\n", (int) b, (long long) sl.produced, fin, ms_since(sl.t0));
                sl.active = false;
                ss.active = false;
                --n_active;
            } else {
                sl.x = y;
            }
        }
        std::fflush(stdout);
    }

    /// The longest common prefix of the held tokens and the arriving prompt (q36_engine.cu:4956-4958).
    /// Gemma has no pictures, so the image rules at :4959-4969 are gone.
    static size_t match_len(const Sess& ss, const std::vector<int64_t>& ids) {
        size_t L = 0;
        const size_t n = std::min(ss.live.size(), ids.size());
        while (L < n && (int64_t) ss.live[L] == ids[L]) ++L;
        return L;
    }

    /// The length a request can resume at: the held run, and only when it is a strict prefix of the
    /// prompt - the q36 rule with the checkpoint ring off (:4979-4980).  Anywhere else: read afresh.
    static size_t resume_len(const Sess& ss, const std::vector<int64_t>& ids) {
        const size_t L = match_len(ss, ids);
        if (L == 0 || ids.empty()) return 0;
        return (L == ss.live.size() && L < ids.size()) ? L : 0;
    }

    /// The session a request takes: the one that resumes furthest, else an empty one, else the least
    /// recently used, never a decoding one (q36_engine.cu:4990-5002).  With one session the loop
    /// degenerates to that session; the shape is what a later wave with more caches fills in.
    int pick_session(const std::vector<int64_t>& ids) const {
        int best = -1, free_empty = -1, lru = -1;
        size_t bl = 0;
        for (int i = 0; i < (int) sess.size(); ++i) {
            const Sess& ss = sess[(size_t) i];
            if (ss.active) continue;
            const size_t l = resume_len(ss, ids);
            if (l > bl) { bl = l; best = i; }
            if (ss.live.empty() && free_empty < 0) free_empty = i;
            if (lru < 0 || ss.used < sess[(size_t) lru].used) lru = i;
        }
        return best >= 0 ? best : free_empty >= 0 ? free_empty : (lru >= 0 ? lru : 0);
    }

    /// One GEN line: `GEN <max_new> [key=value ...] <id,id,...>` (q36_engine.cu:5004-5085 without the
    /// batch slots, the images and the sampler).  The answer is decoded here, inline, so no slot is ever
    /// registered and n_active stays 0 - that is what keeps run() waiting instead of spinning.
    void request(const std::string& line) {
        if (line.rfind("GEN ", 0) != 0) {   // :5008, without the GENI part: Gemma has no images
            std::printf("ERR expected: GEN <max_new> [key=value ...] <id,id,...>\n");
            std::fflush(stdout);
            return;
        }
        char* p = const_cast<char*>(line.c_str()) + 4;
        long long max_new = (long long) std::strtoll(p, &p, 10);   // the count comes from the line (:5025)
        if (max_new < 1) max_new = (long long) o.max_new;          // else --max-new, else the error below
        // the key=value block (:5028-5058, the same scan and the same keys as q36): temperature, top_p,
        // top_k and seed are APPLIED from Stufe 2 on, min_p and the four penalty keys from Stufe 3 on
        // (:5040-5044); every other key is said once on stderr per request and dropped - nothing here ends
        // a request
        GemmaSampling smp;
        std::vector<std::string> told;
        for (;;) {
            while (*p == ' ') ++p;
            const char* st0 = p;
            while (*p && *p != ' ') ++p;
            const std::string tk(st0, (size_t) (p - st0));
            const size_t eq = tk.find('=');
            if (tk.empty() || eq == std::string::npos) { p = const_cast<char*>(st0); break; }
            const std::string key = tk.substr(0, eq);
            const char* v = tk.c_str() + eq + 1;
            if (key == "temperature") smp.temperature = std::strtof(v, nullptr);          // q36 :5037
            else if (key == "top_p") smp.top_p = std::strtof(v, nullptr);                // q36 :5038
            else if (key == "top_k") smp.top_k = std::atoi(v);                            // q36 :5039
            else if (key == "min_p") smp.min_p = std::strtof(v, nullptr);                // q36 :5040
            else if (key == "penalty_last_n") smp.last_n = std::atoi(v);                 // q36 :5041
            else if (key == "penalty_repeat") smp.repeat = std::strtof(v, nullptr);      // q36 :5042
            else if (key == "penalty_freq") smp.freq = std::strtof(v, nullptr);          // q36 :5043
            else if (key == "penalty_present") smp.present = std::strtof(v, nullptr);    // q36 :5044
            else if (key == "seed") smp.seed = std::strtoull(v, nullptr, 10);            // q36 :5045
            else if (std::find(told.begin(), told.end(), key) == told.end()) {
                told.push_back(key);
                std::fprintf(stderr, "strata-gemma4: ignoring %s (%s)\n", tk.c_str(),
                             key == "img_keys" ? "this engine has no images"
                                               : "no such key for this engine");
            }
        }
        const std::vector<int64_t> ids = parse_ids(p);
        if (max_new < 1 || ids.empty()) {   // :5069
            std::printf("ERR bad request: max_new or the ids\n");
            std::fflush(stdout);
            return;
        }
        bool bad = false;   // :5085
        for (int64_t t : ids) bad |= t < 0 || t >= R.n_vocab;
        if (bad) { std::printf("ERR a token id is outside the vocabulary\n"); std::fflush(stdout); return; }
        if ((int64_t) ids.size() + max_new > R.ctx) {   // :5079, the ceiling is the cap the card gave us
            std::printf("ERR prompt (%zu tokens) + max_new (%lld) exceeds the context (%lld)\n",
                        ids.size(), max_new, (long long) R.ctx);
            std::fflush(stdout);
            return;
        }
        stop.store(false);
        // ---- the session: the held tokens continue the prompt when the prompt extends them (:4990-5002)
        const int s = pick_session(ids);
        Sess& ss = sess[(size_t) s];
        const size_t reuse = resume_len(ss, ids);
        ss.used = ++use_clock;
        if (reuse == 0) { ss.live.clear(); ss.pos = 0; }   // no prefix: the cells are rewritten from 0
        // reuse > 0: live stays as it is and the next token goes into cell `reuse`.  The prefix's K/V is
        // already in its cells, so there is nothing to copy, nothing to resize and nothing to reset.
        const int64_t fresh = (int64_t) (ids.size() - reuse);
        const int64_t win = std::max<int64_t>(1, o.batch > 1 ? o.batch : o.prefill);   // plan point 7
        const auto t0 = std::chrono::steady_clock::now();
        std::vector<std::pair<float, int64_t>> top;
        double max_logit = 0, log_lse = 0;
        float max_abs = 0;
        int64_t nx = -1;
        int64_t done = 0;
        bool cancelled = false;
        for (int64_t i = (int64_t) reuse; i < (int64_t) ids.size() && !cancelled; ) {
            const int64_t stop_at = std::min<int64_t>(i + win, (int64_t) ids.size());
            for (; i < stop_at; ++i) {
                if (!R.step(ss.pos, ids[(size_t) i], max_logit, log_lse, max_abs, nx, top, false)) { cancelled = true; break; }
                ss.live.push_back((int32_t) ids[(size_t) i]);
                ++ss.pos;
                ++done;
            }
            if (cancelled) break;
            say_pp(done, fresh, ms_since(t0), (double) done / std::max(1e-9, ms_since(t0) / 1000.0));   // :5137-5138
            poll_control();
            if (n_active > 0) window_plain();   // :5140-5143 (no other request in this wave)
            if (stop.load() && done < fresh) cancelled = true;   // :5147
        }
        const double prompt_ms = ms_since(t0);
        if (cancelled) {   // :5164: the session keeps what it holds - live and the cells still match
            say_done(0, ids.size(), prompt_ms, 0.0, "cancel", reuse, fresh);
            return;
        }
        // the prompt is in the cache now (live == ids, pos == live.size()) and the last prompt step's
        // argmax is the first candidate for the answer
        // Stufe 2: this request's draws, seeded per request (q36_engine.cu:5169): the same seed and the
        // same prompt give the same answer, and without a key the seed is 0 - q36's own default.  A greedy
        // request never touches the rng and never calls sample_row, so `nx` stays the argmax step() wrote.
        std::mt19937_64 rng(smp.seed);
        // Stufe 3: the tokens the penalties count - q36's #4590 window (sampling.hpp:38-45, seeded at
        // q36_engine.cu:5173): the reply's own tokens plus the last prompt token, the one whose row is
        // sampled first.  Built ONLY for a sampled request: a greedy one never fills it and never reads it.
        std::vector<int32_t> hist;
        if (smp.active()) hist = penalty_hist_start(ids);
        if (smp.active()) nx = sample_row(R.logits, smp, hist, rng);   // the first candidate: the last prompt row
        const auto d0 = std::chrono::steady_clock::now();
        int64_t produced = 0;
        const char* finish = "length";   // :5176
        auto emit = [&](int64_t t) {   // false: the answer ends here  (:5226-5235)
            say_token(t);
            ++produced;
            if (smp.active()) hist.push_back((int32_t) t);   // :5229: the emitted token joins the penalty window
            if (t == 1) { finish = "stop"; return false; }   // Gemma's EOS is 1 (tokenizer-gemma4.md:3)
            if (produced >= max_new) return false;
            if (stop.load()) { finish = "cancel"; return false; }   // :5233
            return true;
        };
        for (;;) {
            if (!emit(nx)) break;
            if (n_active > 0) window_plain();   // :5237
            if (ss.pos + 1 > R.ctx) break;      // :5257: the next cell is past the cache, finish stays "length"
            const int64_t feed = nx;
            if (!R.step(ss.pos, feed, max_logit, log_lse, max_abs, nx, top, false)) break;
            if (smp.active()) nx = sample_row(R.logits, smp, hist, rng);   // Stufe 2/3: the row step() just wrote
            ss.live.push_back((int32_t) feed);
            ++ss.pos;
        }
        const double decode_ms = ms_since(d0);
        say_done(produced, ids.size(), prompt_ms, decode_ms, finish, reuse, fresh);   // :5266-5267
        std::fprintf(stderr, "strata serve: session %d: prompt %zu tokens = %zu reused + %lld read in %.0f ms (%.1f tok/s), "
                     "%lld generated in %.0f ms (%.1f tok/s) (%s)\n", s, ids.size(), reuse, (long long) fresh, prompt_ms,
                     prompt_ms > 0 ? 1000.0 * (double) fresh / prompt_ms : 0.0, produced, decode_ms,
                     decode_ms > 0 ? 1000.0 * (double) produced / decode_ms : 0.0, finish);   // :5269-5273, no ckpt field
    }

    int run() {
        std::thread reader([&] {
            std::string l;
            char buf[4096];
            for (;;) {
                // q36_engine.cu:5288 reads with std::getline(std::cin, l); that needs <iostream>, which
                // this file's include chain does not have and this wave may not add, so the same line
                // reader here is fgets on stdin (continuing until the newline, so a long GEN line works)
                l.clear();
                bool got = false, eol = false;
                while (!eol) {
                    if (!std::fgets(buf, (int) sizeof buf, stdin)) break;
                    got = true;
                    const size_t n = std::strlen(buf);
                    if (n && buf[n - 1] == '\n') { eol = true; buf[n - 1] = '\0'; }
                    l.append(buf);
                    if (!eol && l.size() > (1u << 22)) break;   // a huge line with no newline ends here
                }
                if (!got) break;   // EOF (or stdin failed): the condition run() exits on
                if (!l.empty() && l.back() == '\r') l.pop_back();
                if (l == "STOP") { stop.store(true); continue; }   // never queued (:5290)
                std::lock_guard<std::mutex> lk(mu);
                lines.push_back(l);
                cv.notify_one();
            }
            std::lock_guard<std::mutex> lk(mu);
            eof = true;
            cv.notify_one();
        });
        reader.detach();   // :5299
        for (;;) {
            std::string line;
            bool have = false;
            {
                std::unique_lock<std::mutex> lk(mu);
                if (n_active == 0) cv.wait(lk, [&] { return eof || !lines.empty(); });   // :5305
                if (!lines.empty()) {
                    line = lines.front();
                    lines.pop_front();
                    have = true;
                } else if (n_active == 0) {
                    return 0;   // EOF and nothing decoding: the process ends (:5310-5312)
                }
            }
            if (!have) { window_plain(); continue; }   // no line but slots active: the next window
            if (line.empty()) continue;
            if (line.rfind("BSTOP ", 0) == 0) {
                const int b = std::atoi(line.c_str() + 6);
                if (b >= 0 && b < (int) slots.size()) slots[(size_t) b].stop = true;
            } else if (line.rfind("BYIELD", 0) == 0) {
                // (a read that has ended: with one session nothing was waiting for it)
            } else if (line.rfind("GEN", 0) == 0) {
                request(line);
            } else {
                std::printf("ERR expected: GEN <max_new> [key=value ...] <id,id,...>\n");   // :5324
                std::fflush(stdout);
            }
            if (n_active > 0) window_plain();
        }
    }
};

/// The loop's owner (q36_engine.cu:5332-5335).  The State lives as long as the loop does (plan 3.1 point
/// 8), so gpu::destroy happens here and only here: after EOF (run() returns 0) and after every other way
/// out of run().  A second request therefore costs one forward, not one load.
int serve(Runtime& R, const Options& o) {
    Serve sv(R, o);
    const int rc = sv.run();
    gpu::destroy(sv.R.S);
    return rc;
}
#endif

int load_phase1(int argc, char** argv) {
    Options o;
    std::string err;
    if (!parse_args(argc, argv, o, err)) {
        if (!err.empty()) std::fprintf(stderr, "strata-gemma4: %s\n", err.c_str());
        return err.empty() ? 0 : 2;
    }

    // ---- open the file (mmap: the metadata and the tensor directory, no weight copy yet).  A missing shard or a
    // directory that does not add up throws; the wrapper at the bottom of this file reports it as exit 3.
    strata::GgufModel model = strata::GgufModel::open(o.model);

    // ---- the architecture guard, then the geometry ----
    err = strata::check_architecture(model.meta());
    if (!err.empty()) {
        std::fprintf(stderr, "strata-gemma4: %s: %s\n", model.meta().path().c_str(), err.c_str());
        return 3;
    }
    strata::core::Gemma4Geometry g;
    if (!strata::core::read_gemma4_geometry(model.meta(), g, err)) {
        std::fprintf(stderr, "strata-gemma4: %s\n", err.c_str());
        return 3;
    }

    // ---- the tensor directory against the gemma4 layout table ----
    size_t checked = 0;
    if (!strata::core::check_gemma4_layout(model, g, err, &checked)) {
        std::fprintf(stderr, "strata-gemma4: %s\n", err.c_str());
        return 3;
    }

    // ---- per-layer geometry and bytes ----
    std::vector<LayerPlan> plans((size_t) g.n_layers);
    size_t dense_total = 0, expert_total = 0;
    int64_t n_swa = 0, n_full = 0, swa_kv = 0, full_kv = 0;
    for (int64_t l = 0; l < g.n_layers; ++l) {
        LayerPlan& p = plans[(size_t) l];
        p.swa = g.is_swa_layer(l);
        p.head_dim = g.head_dim(l);
        p.head_kv = g.n_head_kv(l);
        p.n_rot = g.n_rot(l);
        p.rope_base = g.rope_base(l);
        if (p.swa) { ++n_swa; if (!swa_kv) swa_kv = p.head_kv; }
        else { ++n_full; if (!full_kv) full_kv = p.head_kv; }
        const std::string pre = "blk." + std::to_string(l) + ".";
        p.gu = model.find(pre + "ffn_gate_up_exps.weight", &p.gu_shard);
        p.dn = model.find(pre + "ffn_down_exps.weight", &p.dn_shard);
        if (!p.gu || !p.dn) {
            std::fprintf(stderr, "strata-gemma4: %s is missing its routed expert tensors\n", pre.c_str());
            return 3;
        }
        p.gu_slice = expert_slice_bytes(*p.gu, g.n_embd, 2 * g.n_ff_expert);
        p.dn_slice = expert_slice_bytes(*p.dn, g.n_ff_expert, g.n_embd);
        if (p.gu_slice == 0 || p.dn_slice == 0) {
            std::fprintf(stderr, "strata-gemma4: %sffn_gate_up_exps.weight / ffn_down_exps.weight: no block "
                                 "geometry for %s / %s\n", pre.c_str(), p.gu->type_name(), p.dn->type_name());
            return 3;
        }
        if (p.gu_slice * (size_t) g.n_expert != strata::tensor_payload_bytes(*p.gu) ||
            p.dn_slice * (size_t) g.n_expert != strata::tensor_payload_bytes(*p.dn)) {
            std::fprintf(stderr, "strata-gemma4: %s: the expert slices do not add up to the tensors' sizes\n",
                         pre.c_str());
            return 3;
        }
        p.stride = p.gu_slice + p.dn_slice;
        for (const strata::core::TensorWant& w : strata::core::gemma4_layer_tensors(g, l)) {
            if (w.name == "ffn_gate_up_exps.weight" || w.name == "ffn_down_exps.weight") continue;
            size_t s = 0;
            const strata::TensorInfo* t = model.find(pre + w.name, &s);
            if (t) p.dense_bytes += (size_t) strata::tensor_payload_bytes(*t);
        }
        dense_total += p.dense_bytes;
        expert_total += p.stride * (size_t) g.n_expert;
    }

    // ---- the KV budget at the requested context ----
    const size_t cell = o.kv == "fp32" ? 4u : 2u;
    const KvBudget kv = kv_budget(g, o.max_context, cell);

    // ---- the two tiers (the qwen35 path's idea, read for gemma4): whole experts in VRAM, the rest on the host.
    // The reserve is what a forward pass needs beside the routed experts: the dense weights, the KV cache and
    // strata's own working room.  --expert-vram overrides it, --expert-slots sets the count directly.
    size_t vram_free = 0, vram_total = 0;
    bool have_gpu = false;
#if defined(STRATA_GEMMA4_CUDA)
    have_gpu = cudaMemGetInfo(&vram_free, &vram_total) == cudaSuccess;
#endif
    // Welle 4c: a CUDA build decodes on the card unless --cpu-forward / GEMMA4_CPU=1 asks for the reference.
    const bool cpu_forward = o.cpu_forward || (std::getenv("GEMMA4_CPU") && !std::strcmp(std::getenv("GEMMA4_CPU"), "1"));
    bool gpu_forward = false;
#if defined(STRATA_GEMMA4_CUDA)
    gpu_forward = !cpu_forward && (!o.tokens.empty() || o.serve) && have_gpu;   // 1b: a serve request brings its own tokens
#endif
    const size_t reserve = ((size_t) 768 << 20) + dense_total + kv.windowed;
    const size_t budget = o.expert_vram >= 0 ? (size_t) (o.expert_vram * (double) (1ull << 30))
                                             : (vram_free > reserve ? vram_free - reserve : 0);
    size_t max_stride = 0;
    for (const LayerPlan& p : plans) max_stride = std::max(max_stride, p.stride);
    int64_t slots = 0;
    if (o.expert_slots > 0) {
        slots = o.expert_slots;
    } else if (expert_total <= budget && max_stride > 0) {
        slots = g.n_expert;
    } else if (max_stride > 0) {
        slots = (int64_t) (budget / ((size_t) g.n_layers * max_stride));
    }
    slots = std::max<int64_t>(0, std::min<int64_t>(slots, g.n_expert));
    if (!have_gpu) slots = 0;   // no card in this build (or none reachable): everything goes to the host tier
    if (gpu_forward) slots = 0; // Welle 4c: the GPU forward keeps every expert in the host arena and uploads
                                // the 8 the router picks, per layer - VRAM slots would sit unused on the card
    size_t vram_bytes = 0, host_bytes = 0, host_off = 0;
    for (LayerPlan& p : plans) {
        p.slots = slots;
        p.host_off = host_off;
        host_off += (size_t) (g.n_expert - p.slots) * p.stride;
        vram_bytes += (size_t) p.slots * p.stride;
        host_bytes += (size_t) (g.n_expert - p.slots) * p.stride;
    }

    // ---- the summary ----
    std::printf("strata-gemma4: %s\n", model.meta().path().c_str());
    std::printf("  model      : %s (%s), %lld layers - %lld sliding-window + %lld full attention%s\n",
                strata::model_family_title(strata::ModelFamily::Gemma4), "gemma4", (long long) g.n_layers,
                (long long) n_swa, (long long) n_full,
                g.full_interval ? "" : " (not evenly spaced)");
    if (g.full_interval)
        std::printf("  pattern    : full attention every %lldth layer (layer %lld, %lld, ...)\n",
                    (long long) g.full_interval, (long long) (g.full_interval - 1),
                    (long long) (2 * g.full_interval - 1));
    std::printf("  embedding  : %lld wide, %lld vocabulary entries, the lm head is tied to token_embd\n",
                (long long) g.n_embd, (long long) g.n_vocab);
    std::printf("  attention  : %lld Q heads; head_dim %lld (SWA, %lld KV heads) / %lld (full, %lld KV heads);\n",
                (long long) g.n_head, (long long) g.head_dim_swa, (long long) swa_kv,
                (long long) g.head_dim_full, (long long) full_kv);
    std::printf("               sliding window %lld, shared_kv_layers %lld, RoPE base %g (n_rot %lld) full / "
                "%g (n_rot %lld) SWA\n",
                (long long) g.sliding_window, (long long) g.shared_kv_layers, g.rope_base_full,
                (long long) g.n_rot_full, g.rope_base_swa, (long long) g.n_rot_swa);
    std::printf("  MoE        : %lld experts, top-%lld; expert FFN %lld (fused gate_up %lld wide); dense branch "
                "%lld\n",
                (long long) g.n_expert, (long long) g.n_expert_used, (long long) g.n_ff_expert,
                (long long) (2 * g.n_ff_expert), (long long) g.n_ff_shared);
    std::printf("  norms      : rms_eps %g, per-layer residual scale (layer_output_scale), final logit softcap %g\n",
                g.rms_eps, g.softcap);
    std::printf("  PLE        : %s (embedding_length_per_layer_input = %lld)\n",
                g.ple_width ? "present" : "off", (long long) g.ple_width);
    std::printf("  layout     : %zu tensors checked against the gemma4 table (%lld layers x %zu + %zu global)\n",
                checked, (long long) g.n_layers, strata::core::gemma4_layer_tensors(g, 0).size(),
                strata::core::gemma4_global_tensors(g).size());
    std::printf("  weights    : %.2f GiB routed experts, %.2f GiB dense side, %.2f GiB file\n",
                gib(expert_total), gib(dense_total), gib((size_t) model.meta().file_size()));
    std::printf("  KV at %lld tokens (%s): %.2f GiB with the sliding-window caches, %.2f GiB if every layer kept "
                "the whole context\n",
                (long long) o.max_context, o.kv.c_str(), gib(kv.windowed), gib(kv.flat));
    std::printf("  tiers      : %lld experts per layer in VRAM (%.2f GiB), %lld on the host (%.2f GiB)\n",
                (long long) slots, gib(vram_bytes), (long long) (g.n_expert - slots), gib(host_bytes));
    if (have_gpu)
        std::printf("               (card: %.2f GiB free of %.2f GiB; the reserve for the dense side, the KV cache "
                    "and strata's working room is %.2f GiB)\n",
                    gib(vram_free), gib(vram_total), gib(reserve));
    else
        std::printf("               (no CUDA device in this build: the plan is arithmetic, nothing was uploaded)\n");

    if (o.list_tensors) {
        for (int64_t l = 0; l < g.n_layers; ++l) {
            const std::string pre = "blk." + std::to_string(l) + ".";
            for (const strata::core::TensorWant& w : strata::core::gemma4_layer_tensors(g, l)) {
                size_t s = 0;
                const strata::TensorInfo* t = model.find(pre + w.name, &s);
                std::string want;
                for (int64_t d : w.shape) want += (want.empty() ? "" : ", ") + std::to_string(d);
                std::printf("    %-34s %-20s [%s]\n", (pre + w.name).c_str(),
                           t ? t->type_name() : (w.optional ? "absent by design" : "MISSING"), want.c_str());
            }
        }
    }

    // ---- the placement: the host arena, then the card (--no-place keeps every expert in the file) ----
    std::vector<uint8_t> arena;
    std::vector<void*> blobs((size_t) g.n_layers, nullptr);
    if (o.no_place) {
        std::printf("  placement  : --no-place, the experts stay in the file\n");
    } else {
        try {
            if (host_bytes) arena.resize(host_bytes);
        } catch (const std::exception&) {
            std::fprintf(stderr, "strata-gemma4: the host tier needs %.2f GiB and the arena could not be allocated\n",
                         gib(host_bytes));
            return 3;
        }
        size_t placed_host = 0, placed_vram = 0, stayed_file = 0;
        for (int64_t l = 0; l < g.n_layers; ++l) {
            LayerPlan& p = plans[(size_t) l];
            const GgufFile& fg = model.shard(p.gu_shard);
            const GgufFile& fd = model.shard(p.dn_shard);
            const uint8_t* gu = fg.tensor_data(*p.gu);
            const uint8_t* dn = fd.tensor_data(*p.dn);
            // the VRAM tier: one blob per layer holding its `slots` experts back to back (gate_up slice + down slice)
#if defined(STRATA_GEMMA4_CUDA)
            if (p.slots > 0) {
                if (cudaMalloc(&blobs[(size_t) l], (size_t) p.slots * p.stride) != cudaSuccess) {
                    blobs[(size_t) l] = nullptr;
                    p.slots = 0;      // the card said no
                    p.unplaced = true;   // the arena was sized for the plan, so this layer's experts stay in the file
                }
            }
#endif
            for (int64_t e = 0; e < g.n_expert; ++e) {
                const bool in_vram = p.slots > 0 && e < p.slots;
                if (p.unplaced) {   // neither tier holds this layer: the file keeps it
                    ++stayed_file;
                    continue;
                }
                const uint8_t* src_gu = gu + (size_t) e * p.gu_slice;
                const uint8_t* src_dn = dn + (size_t) e * p.dn_slice;
                if (in_vram) {
                    // a device pointer: only cudaMemcpy may write it, a host memcpy would fault on the first byte
#if defined(STRATA_GEMMA4_CUDA)
                    uint8_t* dst = static_cast<uint8_t*>(blobs[(size_t) l]) + (size_t) e * p.stride;
                    if (cudaMemcpy(dst, src_gu, p.gu_slice, cudaMemcpyHostToDevice) != cudaSuccess ||
                        cudaMemcpy(dst + p.gu_slice, src_dn, p.dn_slice, cudaMemcpyHostToDevice) != cudaSuccess) {
                        std::fprintf(stderr, "strata-gemma4: layer %lld: the card refused expert %lld\n",
                                     (long long) l, (long long) e);
                        for (void* b : blobs)
                            if (b) cudaFree(b);
                        return 3;
                    }
                    ++placed_vram;
#endif
                } else {
                    uint8_t* dst = arena.data() + p.host_off + (size_t) (e - p.slots) * p.stride;
                    std::memcpy(dst, src_gu, p.gu_slice);
                    std::memcpy(dst + p.gu_slice, src_dn, p.dn_slice);
                    ++placed_host;
                }
            }
        }
        if (placed_vram) {
            std::printf("  placed     : %zu experts in VRAM (%.2f GiB), %zu in the host arena (%.2f GiB)\n",
                        placed_vram, gib((size_t) placed_vram * max_stride), placed_host,
                        gib((size_t) placed_host * max_stride));
        } else {
            std::printf("  placed     : %zu experts in the host arena (%.2f GiB)\n", placed_host,
                        gib((size_t) placed_host * max_stride));
        }
        if (stayed_file)
            std::printf("               %zu experts stayed in the file: the card refused their layer's blob\n", stayed_file);
    }
#if defined(STRATA_GEMMA4_CUDA)
    for (void* b : blobs)
        if (b) cudaFree(b);
#endif

#if defined(STRATA_GEMMA4_CUDA)
    // ---- Stufe 1b: the card's side is created here, before the serve branch, and it lives as long as
    // the process does (plan 3.1 points 7, 8 and 16: create before the branch, destroy only at the loop's
    // Stufe 1c: the kernels cap the KV at CAPMAX positions (kernels/gemma4_gpu.cu, the shared-memory
    // row table sm[CAPMAX*2] - 32 KiB at 4096), and --max-context is clamped to that, so READY
    // reports what the card actually got.  Welle 7b: the card's KV is cut per layer from the GGUF's
    // own fields (kv_layout in kernels/gemma4_gpu.hpp): SWA layers head_kv(8) x window(1024) x
    // head_dim(256), full layers head_kv(2) x cap x head_dim(512), K and V each.  At cap 4096 that
    // is ~1.87 GiB instead of the old uniform 8 x cap x 512 (~5 GiB) - exactly what kv_budget's
    // `windowed` number already counted, so the reserve and the allocation now agree.
    Runtime R;
    if (gpu_forward) {
        constexpr int64_t kGpuCapMax = 4096;   // CAPMAX, kernels/gemma4_gpu.cu:42
        const int64_t cap = o.serve ? std::min<int64_t>(o.max_context, kGpuCapMax)
                                    : (int64_t) o.tokens.size() + o.decode + 16;   // the KV room this run needs
        if (!R.load(model, g, plans, arena, o, (int) cap)) {
            std::fprintf(stderr, "strata-gemma4: %s\n", R.err.c_str());
            return 3;
        }
    }
#endif

    // serve: READY before the first read line, in the q36 form (q36_engine.cu:5284 reports E.ctx).  Load,
    // checks, placement and the upload to the card are done by now and model, KV and arena are resident -
    // exactly the spot the request loop branches off from (plan point 16).  This is the only READY point:
    // Serve::run() prints none.  On the card the context is the cap it gave us; the CPU path has no cap,
    // so it keeps reporting the number kv_budget was called with.  Non-serve paths print nothing here.
    int64_t ready_ctx = o.max_context;
#if defined(STRATA_GEMMA4_CUDA)
    if (gpu_forward) ready_ctx = R.ctx;
#endif
    if (o.serve) say_ready(ready_ctx);

    // ---- phase 2: --tokens runs the forward over the weights this file loaded and the experts it placed.
    // Welle 4c: a CUDA build takes the GPU path (run_gpu_forward above) unless --cpu-forward / GEMMA4_CPU=1
    // asks for the reference; --serve takes the request loop instead (serve() above), which keeps the State
    // alive between requests.  The expert views follow the placement either way: the host arena's blobs for
    // the placed experts, the file's own layout for everything else (--no-place, a layer the card refused,
    // and - for the CPU forward - the VRAM slots it cannot read).  One line per position: argmax plus top-5.
    // The CPU path stays one-shot in this wave: --cpu-forward --serve prints READY and ends after the
    // --tokens it was given (or right away), which is accepted and recorded in stufe1b_bericht.md.
#if defined(STRATA_GEMMA4_CUDA)
    if (gpu_forward) {
        if (o.serve) return serve(R, o);   // destroy happens there, at the loop's end
        return run_gpu_forward(R, o);
    }
#endif
    if (!o.tokens.empty()) {
        std::vector<fwd::ExpertPlacement> ep((size_t) g.n_layers);
        for (int64_t l = 0; l < g.n_layers; ++l) {
            const LayerPlan& p = plans[(size_t) l];
            fwd::ExpertPlacement& x = ep[(size_t) l];
            x.gu_file = model.shard(p.gu_shard).tensor_data(*p.gu);
            x.dn_file = model.shard(p.dn_shard).tensor_data(*p.dn);
            x.gu_type = (int) p.gu->type;
            x.dn_type = (int) p.dn->type;
            x.gu_slice = p.gu_slice;
            x.dn_slice = p.dn_slice;
            x.stride = p.stride;
            if (!o.no_place && !p.unplaced && p.slots < g.n_expert && !arena.empty()) {
                x.host = arena.data() + p.host_off;   // the arena holds this layer's experts [slots, n_expert)
                x.host_first = p.slots;
            }
        }
        fwd::Model M;
        const int64_t cap = (int64_t) o.tokens.size() + o.decode + 16;   // the KV room this run needs
        if (!fwd::build_model(model, g, ep, M, cap, err)) {
            std::fprintf(stderr, "strata-gemma4: %s\n", err.c_str());
            return 3;
        }
        return fwd::generate_tokens(M, o.tokens, o.decode, 5);
    }
    return 0;
}

/// The entry point `strata` switches to (and strata-gemma4 calls): the load phase, with the reader's exceptions
/// turned into the exit code 3 the family's contract promises.
int run(int argc, char** argv) {
    try {
        return load_phase1(argc, argv);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "strata-gemma4: %s\n", e.what());
        return 3;
    }
}

}  // namespace strata::gemma4

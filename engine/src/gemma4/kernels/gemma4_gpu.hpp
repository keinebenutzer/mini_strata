// gemma4_gpu.hpp - Welle 4c: die GPU-Decode-Seite des Gemma-4-Engine-Pfads.
//
// Die Kernel-Arithmetik ist dem bewaehrten Paritaets-Harness engine/src/gemma4/kernels/gemma4_lpar.cu
// (Welle 4b, cos >= 0.99992 pro Schicht, 6/7 Argmax-Match gegen die CPU-Referenz) entnommen; nur die
// Gewichtsbeschaffung ist anders: die dichte Seite und token_embd liegen einmal auf dem Geraet, die
// Experten bleiben in der Host-Arena und pro Schicht werden die 8 ausgewaehlten Scheiben hochgeladen.
//
// Reiner Host-Header (kein CUDA-Syntax-Anteil): gemma4_main.cpp (CXX) bindet ihn ein, die
// Implementierung liegt in gemma4_gpu.cu (nvcc, Ziel strata_gemma4 in cmake/strata_gpu_engine.cmake).
#pragma once

#include "strata/core/family_layout.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace strata::gemma4::gpu {

/// One layer's dense tensors as HOST pointers (GGUF mmap or arena); the types are the ggml ids the
/// matvec dispatch takes.  attn_v is null on the full-attention layers (there V = the raw K projection).
struct DenseHost {
    const uint8_t* attn_norm = nullptr;
    const uint8_t* attn_q = nullptr;        int attn_q_type = 0;
    const uint8_t* attn_q_norm = nullptr;
    const uint8_t* attn_k = nullptr;
    const uint8_t* attn_v = nullptr;
    const uint8_t* attn_k_norm = nullptr;
    const uint8_t* attn_output = nullptr;   int attn_output_type = 0;
    const uint8_t* ffn_norm = nullptr;
    const uint8_t* ffn_gate = nullptr;
    const uint8_t* ffn_up = nullptr;
    const uint8_t* ffn_down = nullptr;
    const uint8_t* post_attention_norm = nullptr;
    const uint8_t* post_ffw_norm = nullptr;
    const uint8_t* post_ffw_norm_1 = nullptr;
    const uint8_t* post_ffw_norm_2 = nullptr;
    const uint8_t* pre_ffw_norm_2 = nullptr;
    const uint8_t* out_scale = nullptr;        // F32[1]
    const uint8_t* gate_inp = nullptr;         // F32 [n_expert x n_embd]
    const uint8_t* gate_inp_scale = nullptr;   // F32[n_embd]
    const uint8_t* dn_scale = nullptr;         // F32[n_expert]
};

/// The routed experts of one layer as a host view: expert e's gate_up slice is at gu + e * gu_stride,
/// its down slice at dn + e * dn_stride.  The placement arena interleaves [gu|dn] per expert
/// (gu == dn - gu_slice, both strides == the blob stride); the file keeps the two tensors apart
/// (each stride == one expert's slice in its own tensor).
struct ExpertHost {
    const uint8_t* gu = nullptr;
    const uint8_t* dn = nullptr;
    size_t gu_stride = 0;
    size_t dn_stride = 0;
};

/// One layer's dense tensors on the device (raw GGUF blocks for the quantized ones, F32 for the rest).
/// The matvec types travel with them: attn_q is Q6_K on 14 layers and Q2_K on the rest (measured).
struct DenseDev {
    int attn_q_type = 0, attn_output_type = 0;
    void* attn_q = nullptr;
    void* attn_k = nullptr;
    void* attn_v = nullptr;
    void* attn_output = nullptr;
    void* ffn_gate = nullptr;
    void* ffn_up = nullptr;
    void* ffn_down = nullptr;
    float* attn_norm = nullptr;
    float* attn_q_norm = nullptr;
    float* attn_k_norm = nullptr;
    float* ffn_norm = nullptr;
    float* post_attention_norm = nullptr;
    float* post_ffw_norm = nullptr;
    float* post_ffw_norm_1 = nullptr;
    float* post_ffw_norm_2 = nullptr;
    float* pre_ffw_norm_2 = nullptr;
    float* out_scale = nullptr;
    float* gate_inp = nullptr;
    float* gate_inp_scale = nullptr;
    float* dn_scale = nullptr;
};

/// Welle 7b: the KV layout table (host-side, no CUDA - so a CPU unit test can verify the exact bytes).
/// The old allocation gave EVERY layer the same stride KV_HEADS_MAX(8) x cap x head_dim_full(512); the
/// GGUF's own per-layer fields (attention.head_count_kv: 8 on the 25 sliding-window layers, 2 on the 5
/// full layers; key_length_swa 256 / key_length 512) say what each layer really needs.  A sliding-window
/// layer never reads further back than `sliding_window` positions (forward_layer's lo = pos - window + 1),
/// so it keeps exactly that many cells and the kernels address them circularly (cell = pos % cap_l).
inline int kv_layer_capacity(const strata::core::Gemma4Geometry& g, int cap) {
    return (int) std::min<int64_t>(cap, g.sliding_window);
}

struct KvLayer {
    int64_t offset = 0;   // the layer's first float inside kvK / kvV
    int cap_l = 0;        // cells held: sliding-window layers min(cap, sliding_window), full layers cap
    int hd = 0;           // the layer's own head_dim (256 / 512)
    int nkv = 0;          // the layer's own head_count_kv from the GGUF (8 / 2)
    bool circular = false;  // true = SWA: the kernels index the cells as pos % cap_l
};

/// Builds the per-layer table and returns the total float count ONE of kvK / kvV needs.
inline int64_t kv_layout(const strata::core::Gemma4Geometry& g, int cap, std::vector<KvLayer>& out) {
    out.assign((size_t) g.n_layers, KvLayer{});
    int64_t total = 0;
    for (int64_t l = 0; l < g.n_layers; ++l) {
        KvLayer& k = out[(size_t) l];
        const bool swa = g.is_swa_layer(l);
        k.offset = total;
        k.cap_l = swa ? kv_layer_capacity(g, cap) : cap;
        k.hd = (int) g.head_dim(l);
        k.nkv = (int) g.n_head_kv(l);
        k.circular = swa;
        total += (int64_t) k.nkv * k.cap_l * k.hd;
    }
    return total;
}

/// The whole GPU side of one run: working buffers, the per-layer KV caches (PRO Schicht - Fallstrick
/// aus 4b), the dense weights and token_embd on device, and the persistent expert-slice buffers.
struct State {
    strata::core::Gemma4Geometry g;
    int cap = 0;                 // KV room per layer (positions 0..cap-1)

    // working vectors (device)
    float *inp = nullptr, *cur = nullptr, *tmp = nullptr, *acc = nullptr, *act = nullptr;
    float *router = nullptr, *scores = nullptr;
    float *q = nullptr, *kraw = nullptr, *vraw = nullptr, *attn = nullptr;
    float *kvK = nullptr, *kvV = nullptr;   // Welle 7b: per layer [head_kv(l)][cap_l][head_dim(l)] F32,
                                            // laid out by kv_layout() (SWA layers circular over their window)
    std::vector<KvLayer> kv;                 // [n_layers] - the offsets/strides kvK and kvV are cut by
    float *a2112 = nullptr, *b2112 = nullptr, *act2112 = nullptr;
    float *guout = nullptr, *eact = nullptr, *edown = nullptr;
    float *normw = nullptr, *scalew = nullptr, *ropeff = nullptr, *gatew = nullptr;
    uint8_t *xq = nullptr, *actq = nullptr, *eactq = nullptr, *attnq = nullptr, *act2112q = nullptr;
    float *logits = nullptr, *chunk = nullptr;
    uint8_t *dgu = nullptr, *ddn = nullptr;  // one expert slice each, reused for every selected expert

    // Welle 4d M2b: Experten-Cache in VRAM.  K Blobs je Schicht (ein Blob = [gate_up|down], genau die
    // Arena-Weite), dazu ein NICHT-blockierender Nebenstream, auf dem die H2D-Kopien der in dieser
    // Schicht fehlenden Experten laufen; je Experte ein Event, auf das der Compute-Stream wartet.
    // cache_k 0 = aus (der 4c-Pfad: zwei synchrone Einzelslices je Experte).
    int cache_k = 0;
    size_t blob_bytes = 0;                   // gu_slice + dn_slice
    uint8_t* cache = nullptr;                // [n_layers][cache_k][blob_bytes] - VRAM
    std::vector<int32_t> cache_id;           // [n_layers][cache_k], -1 = leer - HOST (die Slot-Wahl trifft der Host)
    std::vector<uint64_t> cache_stamp;       // LRU-Zeitstempel - HOST
    void* copy_stream = nullptr;             // cudaStream_t (cudaStreamNonBlocking)
    void* ev_copy[8] = {nullptr};            // cudaEvent_t je Experten der laufenden Schicht
    long cache_hits = 0, cache_uploads = 0;

    std::vector<DenseDev> dense;             // [n_layers]
    uint8_t* token_embd = nullptr;           // the whole Q8_0 table on device (tied lm head)
    void* stream = nullptr;                  // cudaStream_t (opaque here)
};

/// Allocates everything (working buffers + per-layer KV + expert slice buffers) and zeroes the KV.
State* create(const strata::core::Gemma4Geometry& g, int cap, std::string& err);
void destroy(State* S);

/// rope_freqs (F32[head_dim_full/2], the full layers' factor vector) onto the device.
bool load_rope_freqs(State* S, const float* host, int n, std::string& err);
/// The whole token_embd tensor (row_bytes(type, n_embd) * n_vocab bytes) onto the device.
bool load_token_embd(State* S, const uint8_t* host, size_t bytes, std::string& err);
/// One layer's dense side onto the device (quantized tensors as raw blocks, norms/scales as F32).
bool load_layer_dense(State* S, int l, const DenseHost& th, std::string& err);

/// One decode step of one layer at KV position `pos`: attention (SWA window / full), the dense FFN,
/// the router (softmax + top-8 renorm on host, as in the harness) and the 8 selected experts
/// (slice-by-slice H2D into the persistent buffers, freed by reuse).  D.inp carries the residual in,
/// the layer output lands back in D.inp (same contract as the CPU forward).
bool forward_layer(State* S, int l, int pos, const ExpertHost& ex, int* top_ids, float* top_wts, std::string& err);

/// output_norm + tied lm_head (token_embd on device, 8192-row chunks) + softcap; the full vocabulary's
/// logits land in `logits_host`.
bool head_logits(State* S, const float* output_norm_host, float* logits_host, std::string& err);

/// The embedding of one token: a dequantized token_embd row (host) times sqrt(n_embd), uploaded to D.inp.
bool set_embedding(State* S, const float* row_host, std::string& err);

/// Welle 4d M2: die Host-Arena pinnen (cudaHostRegister).  Ohne pinnte Quelle ist cudaMemcpyAsync
/// faktisch synchron - die Ueberlappung von Kopie und Compute braucht das Pin.  Ein Misserfolg ist
/// kein Fehler: der Pfad bleibt korrekt, nur langsamer (GEMMA4_PIN=0 schaltet es ab).
bool pin_host_arena(const void* host, size_t bytes, std::string& err);

/// Welle 4d M2b: Experten-Cache einrichten, nachdem dichte Seite und token_embd liegen.  `want` ist
/// die gewuenschte Zahl Slots je Schicht (GEMMA4_EXPERT_CACHE, Standard 128 = alle Experten der
/// Schicht); es wird so weit verkleinert, bis die Allokation passt (0 = Cache aus).  Setzt
/// S->cache_k, S->blob_bytes, S->cache, S->cache_id, S->cache_stamp, S->copy_stream, S->ev_copy.
bool enable_expert_cache(State* S, const ExpertHost* ex, int64_t n_layers, int want, std::string& err);

// Welle 4d M0: Profil der Decode-Abschnitte (GEMMA4_PROF=1).  prof_report() schreibt die Tabelle,
// prof_host() zaehlt reine Host-Abschnitte (Embedding, Vokabel-Scan), die im .cu nicht erreichbar sind.
bool prof_on();
void prof_report();
void prof_host(const char* name, double ms);

}  // namespace strata::gemma4::gpu

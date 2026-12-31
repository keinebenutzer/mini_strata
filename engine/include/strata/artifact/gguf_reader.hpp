// include/strata/artifact/gguf_reader.hpp - generated from src/artifact/gguf_reader.cpp by
// scripts/split_artifact.py.  Header-only on purpose: the reader is one translation unit's worth of
// code with no state to hide, and a header-only split cannot introduce a duplicate-symbol or
// missing-declaration bug in code that is already validated.
#pragma once
// src/artifact/gguf_reader.cpp - P1.S2: GGUF v3 reader, mmap, no ggml dependency.
//
// The C++ counterpart of tools/gguf_reader.py, which has been the reference since P0.S6 (written
// because gguf-py cannot represent type 42 / Q2_0). Per P1.S2 it must:
//   * mmap the file and parse header, metadata KV (ALL value types incl. arrays), tensor directory
//   * be multi-shard aware (split.* keys)
//   * carry an architecture guard: general.architecture == "qwen4exp" and the compiled-in constants
//     must match, refusing with a precise error otherwise
//   * have no ggml dependency
//
// This file is the reader plus a `--check` mode that validates it the way the Python one is
// validated: parse the tiny model AND both real shards, and report counts that other harnesses have
// already established independently (1,223 / 1 tensors; 202 Q2_0 in shard 1). Agreement with those
// numbers is the test.
//
// Build: scripts/build_artifact.bat        Run: gguf_reader.exe <file.gguf> [--check]

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <string>
#include <vector>
#include <map>
#include <set>
#include <stdexcept>
#include <algorithm>

#include "strata/artifact/gguf_split.hpp"
#include "strata/artifact/lora_fold.hpp"
#include "strata/core/geometry.hpp"
#include "strata/artifact/model_family.hpp"

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#ifndef NOMINMAX
#define NOMINMAX   // windows.h's min/max macros would break std::min/std::max in every file that includes this one
#endif
#include <windows.h>
#else
#include <cerrno>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace strata {

// ---- ggml type ids we care about. 42 = Q2_0, the PrismML ternary 2-bit encoding this engine targets.
inline const char* gguf_type_name(uint32_t t) {
    switch (t) {
    case 0:
        return "F32";
    case 1:
        return "F16";
    case 2:
        return "Q4_0";
    case 3:
        return "Q4_1";
    case 6:
        return "Q5_0";
    case 7:
        return "Q5_1";
    case 8:
        return "Q8_0";
    case 9:
        return "Q8_1";
    case 10:
        return "Q2_K";
    case 11:
        return "Q3_K";
    case 12:
        return "Q4_K";
    case 13:
        return "Q5_K";
    case 14:
        return "Q6_K";
    case 15:
        return "Q8_K";
    case 16:
        return "IQ2_XXS";
    case 17:
        return "IQ2_XS";
    case 18:
        return "IQ3_XXS";
    case 19:
        return "IQ1_S";
    case 20:
        return "IQ4_NL";
    case 21:
        return "IQ3_S";
    case 22:
        return "IQ2_S";
    case 23:
        return "IQ4_XS";
    case 24:
        return "I8";
    case 30:
        return "BF16";
    case 34:
        return "TQ1_0";
    case 35:
        return "TQ2_0";
    case 39:
        return "MXFP4";
    case 40:
        return "NVFP4";
    case 41:
        return "Q1_0";
    case 42:
        return "Q2_0";
    case 43:
        return "F8_E4M3";
    // Agention's llama.cpp fork: the APR trellis expert types (docs/GYRO.md)
    case 143:
        return "PTQ1_0";
    case 144:
        return "TQ2_T";
    case 145:
        return "TQK6";
    case 146:
        return "TQK7";
    case 147:
        return "TQP5";
    case 148:
        return "TQP6";
    case 149:
        return "TQP7";
    default:
        return "?";
    }
}

// Block geometry: (elements per block, bytes per block). Q2_0 is 64/18 - proven from this artifact's
// own offset brackets in P0.S6 and recorded in docs/q2_0-contract.md.
inline bool block_geometry(uint32_t t, int& elems, int& bytes) {
    switch (t) {
    case 0:
        elems = 1;
        bytes = 4;
        return true;
    case 1:
    case 30:
        elems = 1;
        bytes = 2;
        return true;
    case 2:
        elems = 32;
        bytes = 18;
        return true;
    case 3:
        elems = 32;
        bytes = 20;
        return true;
    case 6:
        elems = 32;
        bytes = 22;
        return true;
    case 7:
        elems = 32;
        bytes = 24;
        return true;
    case 8:
        elems = 32;
        bytes = 34;
        return true;
    case 9:
        elems = 32;
        bytes = 36;
        return true;
    case 10:
        elems = 256;
        bytes = 84;
        return true;
    case 11:
        elems = 256;
        bytes = 110;
        return true;
    case 12:
        elems = 256;
        bytes = 144;
        return true;
    case 13:
        elems = 256;
        bytes = 176;
        return true;
    case 14:
        elems = 256;
        bytes = 210;
        return true;
    case 16:
        elems = 256;
        bytes = 66;
        return true;
    case 17:
        elems = 256;
        bytes = 74;
        return true;
    case 18:
        elems = 256;
        bytes = 98;
        return true;
    case 19:   // IQ1_S
        elems = 256;
        bytes = 50;
        return true;
    case 20:
        elems = 32;
        bytes = 18;
        return true;
    case 21:   // IQ3_S
        elems = 256;
        bytes = 110;
        return true;
    case 22:   // IQ2_S
        elems = 256;
        bytes = 82;
        return true;
    case 23:
        elems = 256;
        bytes = 136;
        return true;
    case 29:   // IQ1_M
        elems = 256;
        bytes = 56;
        return true;
    case 43:   // F8_E4M3: one OCP FP8 value per byte (hy4-flash Engram table)
    case 24:   // I8: raw bytes (the FP8 PLE table of tools/ple_fp8_pack.py)
        elems = 1;
        bytes = 1;
        return true;
    case 40:   // NVFP4: 64 values = 4 UE4M3 sub-block scales + 32 bytes of E2M1 codes
        elems = 64;
        bytes = 36;
        return true;
    case 39:   // MXFP4: one E8M0 scale + 16 bytes of 4-bit values (Qwen3.6's MXFP4_MOE experts)
        elems = 32;
        bytes = 17;
        return true;
    case 41:   // Q1_0: 128 1-bit values + fp16 scale = 18 B (Hy4.1 GSQ-RCO experts)
        elems = 128;
        bytes = 18;
        return true;
    case 42:
        elems = 64;
        bytes = 18;
        return true;
    // APR trellis types: 128 values = fp16 scale + 32 steps of K bits (K = 8 TQ2_T, 6 TQK6, 7 TQK7);
    // PTQ1_0 = 26 B of base-3 digits + fp16 scale
    case 143:
        elems = 128;
        bytes = 28;
        return true;
    case 144:
        elems = 128;
        bytes = 34;
        return true;
    case 145:
        elems = 128;
        bytes = 26;
        return true;
    case 146:
        elems = 128;
        bytes = 30;
        return true;
    // Gyro-L pair trellis: 128 values = fp16 scale + 64 steps of K bits, 2 weights per step (8*K bytes)
    case 147:
        elems = 128;
        bytes = 42;
        return true;
    case 148:
        elems = 128;
        bytes = 50;
        return true;
    case 149:
        elems = 128;
        bytes = 58;
        return true;
    default:
        return false;
    }
}

struct TensorInfo {
    std::string name;
    std::vector<uint64_t> shape; // GGUF order: dim 0 varies fastest
    uint32_t type = 0;
    uint64_t offset = 0;
    uint64_t elements() const {
        uint64_t n = 1;
        for (auto d : shape) n *= d;
        return n;
    }
    const char* type_name() const { return gguf_type_name(type); }
};

inline uint64_t tensor_payload_bytes(const TensorInfo& t);   // defined below the reader class

// ---- the load-time LoRA fold's source side (GgufFile::apply_lora, below) ------------------------
// The dequantizers the fold needs and the wanted-type table, mirrored from the offline door's
// conv::dequantize / conv::wanted_type (engine/src/split/src/tensor_convert.hpp) line for line: the
// reader cannot include the split-local header, and both doors must dequantize bit-identically or
// the folded bytes drift. F16 and Q8_0 go through lora_fold.hpp's own codecs, which are the same
// formulas (byte-identical to conv's by construction); the rest are conv's cases verbatim. The
// battery's lora_normal.py exercises Q4_K/F16/Q8_0/F32 sources against the offline fold.

inline const int8_t* lora_kvalues_iq4nl() {
    static const int8_t k[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
    return k;
}
// the K-quants' 6-bit scale and min of sub-block j (ggml get_scale_min_k4)
inline void lora_scale_min_k4(int j, const uint8_t* q, uint8_t& d, uint8_t& m) {
    if (j < 4) {
        d = q[j] & 63;
        m = q[j + 4] & 63;
    } else {
        d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    }
}
inline float lora_bf2f(uint16_t b) {
    const uint32_t u = (uint32_t) b << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

// n values (a whole number of blocks) of ggml `type` at `src`, as floats; throws on a type it has no
// reader for. conv::dequantize's cases, verbatim (h2f is lora::f16_to_f32, line for line).
inline void lora_dequantize_source(uint32_t type, const uint8_t* src, size_t n, float* y) {
    switch (type) {
    case 0:   // F32
        std::memcpy(y, src, n * 4);
        return;
    case 1:   // F16
        for (size_t i = 0; i < n; ++i) {
            uint16_t h;
            std::memcpy(&h, src + 2 * i, 2);
            y[i] = lora::f16_to_f32(h);
        }
        return;
    case 30:  // BF16
        for (size_t i = 0; i < n; ++i) {
            uint16_t h;
            std::memcpy(&h, src + 2 * i, 2);
            y[i] = lora_bf2f(h);
        }
        return;
    case 8:   // Q8_0: lora_fold.hpp's codec, the same d * (int8_t) q per value
        lora::q8_dequantize(src, n, y);
        return;
    case 2:   // Q4_0
        for (size_t b = 0; b < n / 32; ++b) {
            const uint8_t* p = src + b * 18;
            uint16_t dh;
            std::memcpy(&dh, p, 2);
            const float d = lora::f16_to_f32(dh);
            for (int j = 0; j < 16; ++j) {
                y[b * 32 + j] = d * (float) ((int) (p[2 + j] & 0xF) - 8);
                y[b * 32 + j + 16] = d * (float) ((int) (p[2 + j] >> 4) - 8);
            }
        }
        return;
    case 42:  // Q2_0
        for (size_t b = 0; b < n / 64; ++b) {
            const uint8_t* p = src + b * 18;
            uint16_t dh;
            std::memcpy(&dh, p, 2);
            const float d = lora::f16_to_f32(dh);
            for (int j = 0; j < 64; ++j)
                y[b * 64 + j] = d * (float) ((int) ((p[2 + j / 4] >> (2 * (j % 4))) & 3) - 1);
        }
        return;
    case 20:  // IQ4_NL
        for (size_t b = 0; b < n / 32; ++b) {
            const uint8_t* p = src + b * 18;
            uint16_t dh;
            std::memcpy(&dh, p, 2);
            const float d = lora::f16_to_f32(dh);
            for (int j = 0; j < 16; ++j) {
                y[b * 32 + j] = d * (float) lora_kvalues_iq4nl()[p[2 + j] & 0xF];
                y[b * 32 + j + 16] = d * (float) lora_kvalues_iq4nl()[p[2 + j] >> 4];
            }
        }
        return;
    case 23:  // IQ4_XS
        for (size_t b = 0; b < n / 256; ++b) {
            const uint8_t* p = src + b * 136;
            uint16_t dh, sh;
            std::memcpy(&dh, p, 2);
            std::memcpy(&sh, p + 2, 2);
            const uint8_t* sl = p + 4;
            const uint8_t* qs = p + 8;
            const float d = lora::f16_to_f32(dh);
            float* o = y + b * 256;
            for (int ib = 0; ib < 8; ++ib) {
                const int ls = ((sl[ib / 2] >> (4 * (ib % 2))) & 0xF) | (((sh >> (2 * ib)) & 3) << 4);
                const float dl = d * (float) (ls - 32);
                for (int j = 0; j < 16; ++j) {
                    o[j] = dl * (float) lora_kvalues_iq4nl()[qs[j] & 0xF];
                    o[j + 16] = dl * (float) lora_kvalues_iq4nl()[qs[j] >> 4];
                }
                o += 32;
                qs += 16;
            }
        }
        return;
    case 12:  // Q4_K
        for (size_t b = 0; b < n / 256; ++b) {
            const uint8_t* p = src + b * 144;
            uint16_t dh, mh;
            std::memcpy(&dh, p, 2);
            std::memcpy(&mh, p + 2, 2);
            const float d = lora::f16_to_f32(dh), mn = lora::f16_to_f32(mh);
            const uint8_t* sc = p + 4;
            const uint8_t* q = p + 16;
            float* o = y + b * 256;
            int is = 0;
            for (int j = 0; j < 256; j += 64) {
                uint8_t s1, m1, s2, m2;
                lora_scale_min_k4(is, sc, s1, m1);
                lora_scale_min_k4(is + 1, sc, s2, m2);
                const float d1 = d * s1, mm1 = mn * m1, d2 = d * s2, mm2 = mn * m2;
                for (int l = 0; l < 32; ++l) *o++ = d1 * (float) (q[l] & 0xF) - mm1;
                for (int l = 0; l < 32; ++l) *o++ = d2 * (float) (q[l] >> 4) - mm2;
                q += 32;
                is += 2;
            }
        }
        return;
    case 13:  // Q5_K
        for (size_t b = 0; b < n / 256; ++b) {
            const uint8_t* p = src + b * 176;
            uint16_t dh, mh;
            std::memcpy(&dh, p, 2);
            std::memcpy(&mh, p + 2, 2);
            const float d = lora::f16_to_f32(dh), mn = lora::f16_to_f32(mh);
            const uint8_t* sc = p + 4;
            const uint8_t* qh = p + 16;
            const uint8_t* ql = p + 48;
            float* o = y + b * 256;
            int is = 0;
            uint8_t u1 = 1, u2 = 2;
            for (int j = 0; j < 256; j += 64) {
                uint8_t s1, m1, s2, m2;
                lora_scale_min_k4(is, sc, s1, m1);
                lora_scale_min_k4(is + 1, sc, s2, m2);
                const float d1 = d * s1, mm1 = mn * m1, d2 = d * s2, mm2 = mn * m2;
                for (int l = 0; l < 32; ++l) *o++ = d1 * (float) ((ql[l] & 0xF) + (qh[l] & u1 ? 16 : 0)) - mm1;
                for (int l = 0; l < 32; ++l) *o++ = d2 * (float) ((ql[l] >> 4) + (qh[l] & u2 ? 16 : 0)) - mm2;
                ql += 32;
                is += 2;
                u1 = (uint8_t) (u1 << 2);
                u2 = (uint8_t) (u2 << 2);
            }
        }
        return;
    case 14:  // Q6_K
        for (size_t b = 0; b < n / 256; ++b) {
            const uint8_t* p = src + b * 210;
            const uint8_t* ql = p;
            const uint8_t* qh = p + 128;
            const int8_t* sc = (const int8_t*) (p + 192);
            uint16_t dh;
            std::memcpy(&dh, p + 208, 2);
            const float d = lora::f16_to_f32(dh);
            float* o = y + b * 256;
            for (int h = 0; h < 256; h += 128) {
                for (int l = 0; l < 32; ++l) {
                    const int is = l / 16;
                    const int q1 = (int) ((ql[l] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
                    const int q2 = (int) ((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
                    const int q3 = (int) ((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
                    const int q4 = (int) ((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
                    o[l] = d * (float) sc[is] * (float) q1;
                    o[l + 32] = d * (float) sc[is + 2] * (float) q2;
                    o[l + 64] = d * (float) sc[is + 4] * (float) q3;
                    o[l + 96] = d * (float) sc[is + 6] * (float) q4;
                }
                o += 128;
                ql += 64;
                qh += 32;
                sc += 8;
            }
        }
        return;
    }
    throw std::runtime_error("apply_lora: no dequantizer for ggml type " + std::to_string(type));
}

// The type the engine reads a tensor of this name as at load, or 0xFFFFFFFF for "left alone" -
// conv::wanted_type's tables, the reader's own copy. validate_adapter consults it only for the
// float-side decision; the normal door's target type is chosen there (Q8_0, or F32 float-side).
inline uint32_t lora_wanted_type(const std::string& name) {
    auto ends = [&](const char* tail) {
        const size_t len = std::strlen(tail);
        return name.size() >= len && name.compare(name.size() - len, len, tail) == 0;
    };
    static const char* q8[] = {".attn_gate.weight", ".attn_k.weight", ".attn_output.weight", ".attn_q.weight",
                               ".attn_qkv.weight", ".attn_v.weight", ".ffn_gate_shexp.weight", ".ffn_up_shexp.weight",
                               ".ffn_down_shexp.weight", ".hc_attn_down.weight", ".hc_attn_up.weight", ".hc_ffn_down.weight",
                               ".hc_ffn_up.weight", ".ple_key.weight", ".ple_value.weight", ".ssm_out.weight"};
    static const char* f32[] = {".ffn_gate_inp.weight", ".ffn_gate_inp_shexp.weight", ".hc_attn_inject.weight",
                                ".hc_ffn_inject.weight", ".ssm_alpha.weight", ".ssm_beta.weight", ".ple_conv1d.weight"};
    for (const char* tail : q8)
        if (ends(tail)) return lora::kFoldQ8_0;
    for (const char* tail : f32)
        if (ends(tail)) return lora::kFoldF32;
    if (name == "output.weight" || name == "output_hc_down.weight" || name == "output_hc_up.weight" ||
        name == "token_embd.weight")
        return lora::kFoldQ8_0;
    return 0xFFFFFFFFu;
}

// A bounds-checked cursor over the mmapped header region. Every read is checked, so a truncated or
// corrupt file produces a precise error rather than a segfault.
class Cursor {
public:
    Cursor(const uint8_t* base, size_t size) : base_(base), size_(size) {}
    void need(size_t n) const {
        if (n > size_ - pos_) throw std::runtime_error("GGUF: unexpected end of file in header");   // pos_ + n could wrap
    }
    template <class T> T read() {
        need(sizeof(T));
        T v;
        std::memcpy(&v, base_ + pos_, sizeof(T));
        pos_ += sizeof(T);
        return v;
    }
    std::string str() {
        const uint64_t n = read<uint64_t>();
        need((size_t)n);
        std::string s(reinterpret_cast<const char*>(base_ + pos_), (size_t)n);
        pos_ += (size_t)n;
        return s;
    }
    size_t pos() const { return pos_; }

private:
    const uint8_t* base_;
    size_t size_;
    size_t pos_ = 0;
};

enum class MetaType : uint32_t { U8 = 0, I8, U16, I16, U32, I32, F32, BOOL, STRING, ARRAY, U64, I64, F64 };

struct MetaValue {
    MetaType type = MetaType::U32;
    uint64_t u = 0;                // integer payloads
    double f = 0;                  // float payloads
    std::string s;                 // string payloads
    MetaType elem = MetaType::U32; // arrays
    uint64_t count = 0;
    std::vector<MetaValue> items;
    bool is_num() const { return type != MetaType::STRING && type != MetaType::ARRAY; }
    double num() const { return (type == MetaType::F32 || type == MetaType::F64) ? f : (double)u; }
};

inline MetaValue read_value(Cursor& c, MetaType t, int depth = 0, std::vector<uint64_t>* end_ids = nullptr) {
    if (depth > 2) throw std::runtime_error("GGUF: array nesting too deep");
    MetaValue v;
    v.type = t;
    switch (t) {
    case MetaType::U8:
        v.u = c.read<uint8_t>();
        break;
    case MetaType::I8:
        v.u = (uint64_t)(int64_t)c.read<int8_t>();
        break;
    case MetaType::U16:
        v.u = c.read<uint16_t>();
        break;
    case MetaType::I16:
        v.u = (uint64_t)(int64_t)c.read<int16_t>();
        break;
    case MetaType::U32:
        v.u = c.read<uint32_t>();
        break;
    case MetaType::I32:
        v.u = (uint64_t)(int64_t)c.read<int32_t>();
        break;
    case MetaType::F32: {
        float x = c.read<float>();
        v.f = x;
        v.u = 0;
        break;
    }
    case MetaType::BOOL:
        v.u = c.read<uint8_t>() ? 1 : 0;
        break;
    case MetaType::STRING:
        v.s = c.str();
        break;
    case MetaType::U64:
        v.u = c.read<uint64_t>();
        break;
    case MetaType::I64:
        v.u = (uint64_t)c.read<int64_t>();
        break;
    case MetaType::F64:
        v.f = c.read<double>();
        break;
    case MetaType::ARRAY: {
        v.elem = (MetaType)c.read<uint32_t>();
        v.count = c.read<uint64_t>();
        if (v.count > (1u << 24)) throw std::runtime_error("GGUF: implausible array length");
        const uint64_t keep = (v.elem != MetaType::STRING && v.elem != MetaType::ARRAY && v.count <= 1024) ? v.count : 64;
        v.items.reserve((size_t)std::min<uint64_t>(v.count, keep));
        for (uint64_t i = 0; i < v.count; ++i) {
            MetaValue e = read_value(c, v.elem, depth + 1);
            if (end_ids && v.elem == MetaType::STRING && (e.s == "</s>" || e.s == "<|im_end|>")) end_ids->push_back(i);
            if (i < keep) v.items.push_back(std::move(e)); // keep full per-layer numeric arrays; sample huge arrays
        }
        break;
    }
    default:
        throw std::runtime_error("GGUF: unknown metadata value type");
    }
    return v;
}

class GgufFile;
/// The process-wide LoRA adapter slot (GgufFile::set_lora_adapter), defined below the class.
inline std::unique_ptr<GgufFile>& lora_adapter_slot();
/// The registered adapter's fold counter, defined below the class.
inline uint64_t& lora_fold_count();

class GgufFile {
public:
    explicit GgufFile(const std::string& path) : path_(path) {
        try {
            open();
            // The mapping's real byte count.  A re-layout records it before growing size_, so this
            // only fills it when no fold ran; size_ may have grown past the mapping by then.
            if (mapped_size_ == 0) mapped_size_ = size_;
        } catch (...) { close(); throw; }
    }
    ~GgufFile() { close(); }
    GgufFile(const GgufFile&) = delete;
    GgufFile& operator=(const GgufFile&) = delete;

    const std::vector<TensorInfo>& tensors() const { return tensors_; }
    const std::vector<uint64_t>& vocab_end_ids() const { return vocab_end_ids_; }
    const std::map<std::string, MetaValue>& metadata() const { return meta_; }
    uint32_t version() const { return version_; }
    uint64_t data_start() const { return data_start_; }
    uint64_t file_size() const { return size_; }
    /// How many tensors the file's own directory lists (before split_qwen4_merged).
    uint64_t listed_tensors() const { return listed_; }
    uint64_t alignment() const { return alignment_; }
    const std::string& path() const { return path_; }

    const TensorInfo* find(const std::string& name) const {
        for (const auto& t : tensors_)
            if (t.name == name) return &t;
        return nullptr;
    }
    /// Companion `<stem>.input_scale` lookup for calibrated NVFP4 tensors (strata/quant/nvfp4_recipe.hpp).
    const TensorInfo* find_input_scale_for(const std::string& weight_name) const {
        static constexpr const char* kSuf = ".weight";
        const size_t n = weight_name.size();
        const std::string scale_name = (n > 7 && weight_name.compare(n - 7, 7, kSuf) == 0)
                                           ? (weight_name.substr(0, n - 7) + ".input_scale")
                                           : (weight_name + ".input_scale");
        return find(scale_name);
    }
    uint64_t count_type(const char* tn) const {
        uint64_t n = 0;
        for (const auto& t : tensors_)
            if (std::strcmp(t.type_name(), tn) == 0) ++n;
        return n;
    }
    const MetaValue* get(const std::string& key) const {
        auto it = meta_.find(key);
        return it == meta_.end() ? nullptr : &it->second;
    }
    const uint8_t* tensor_data(const TensorInfo& t) const {
        const auto owned = lora_folded_.find(t.name);
        if (owned != lora_folded_.end()) return owned->second.data();   // a load-time LoRA fold
        const auto real = lora_real_offsets_.find(t.name);
        if (real != lora_real_offsets_.end()) return base_ + data_start_ + real->second;
        return base_ + data_start_ + t.offset;
    }
    /// A tensor's offset in the file's own bytes.  The directory's offset is the file's until a
    /// registered adapter re-lays the directory out (every span grows to the folded geometry, so
    /// native_dense's span checks see the new type's bytes inside their gaps); the raw readers -
    /// the PLE table's byte offset, the expert layout's gguf_off comparison - take their offsets
    /// through this, tensor_data() through the same map.
    uint64_t real_offset(const TensorInfo& t) const {
        const auto real = lora_real_offsets_.find(t.name);
        return real != lora_real_offsets_.end() ? real->second : t.offset;
    }

    // On POSIX read into the owning pool without faulting the model mapping into RSS.
    bool pread_at(uint64_t offset, void* dst, std::size_t bytes) const {
        if (offset > size_ || bytes > size_ - offset) return false;
#ifdef _WIN32
        std::memcpy(dst, base_ + offset, bytes);
#else
        auto* out = static_cast<uint8_t*>(dst);
        while (bytes) {
            const auto n = ::pread(fd_, out, std::min<std::size_t>(bytes, 1u << 30), offset);
            if (n < 0 && errno == EINTR) continue;
            if (n <= 0) return false;
            out += n;
            offset += n;
            bytes -= n;
        }
#endif
        return true;
    }

    /// Release mapped/cached file pages back to the OS (useful on unified-memory devices before large GPU allocations).
    void drop_pages() const {
#ifndef _WIN32
        // mapped_size_ is the mapping's real length - the re-layout records it before growing size_,
        // and the constructor fills it otherwise - so the length always fits the mapping and the
        // return value needs no check; an EINVAL here would be a wiring bug, pinned by that comment.
        if (base_ && mapped_size_ > 0) ::madvise(const_cast<uint8_t*>(base_), mapped_size_, MADV_DONTNEED);
#if defined(POSIX_FADV_DONTNEED)
        if (fd_ >= 0) ::posix_fadvise(fd_, 0, 0, POSIX_FADV_DONTNEED);
#endif
#endif
    }

    // ---- the load-time LoRA fold (the normal engine's door) ---------------------------------------
    // Fold every .lora_a/.lora_b pair the adapter names into the tensor of that name, before upload.
    // The adapter file's own paragraph is read here (general.type, adapter.type, the alpha KV); what
    // an adapter may name, what a target may be and the fold arithmetic come from strata::lora
    // (validate_adapter / fold_tensor), shared with the split's Gguf::apply_lora. The folded bytes
    // live in lora_folded_ - tensor_data() prefers them by name, and the TensorInfo's type is updated
    // so the engine reads the folded tensor as Q8_0 or F32. No conversion mirror runs: the normal
    // door folds the tensor as stored (that is what normal_engine means to the shared helper). Every
    // pair is staged until all have folded, so a throw partway leaves the reader untouched. Without
    // a call to apply_lora the map stays empty and tensor_data() answers from the mapping exactly as
    // before. Returns the number of folded tensors.
    //
    // The registered adapter's door (set_lora_adapter, the --lora flag) runs the same fold at every
    // open() and then re-lays the directory out: the folded geometry is denser than the file's, and
    // native_dense validates every span with the NEW type's block geometry, so the offsets are
    // rewritten cumulatively (every tensor's span becomes max(old, new)) and the file's real
    // offsets go to lora_real_offsets_. size_ grows with the directory - file_size() - data_start()
    // is the payload the span checks bound - while mapped_size_ keeps the mapping's real length.
    static void set_lora_adapter(const std::string& path);

    int apply_lora(const GgufFile& adapter) {
        if (!lora_folded_.empty())
            throw std::runtime_error("apply_lora: this file already carries a load-time LoRA fold");
        // The adapter file's own paragraph.
        const MetaValue* gt = adapter.get("general.type");
        if (!gt || gt->type != MetaType::STRING || gt->s != "adapter")
            throw std::runtime_error("apply_lora: the adapter file is not a llama.cpp lora adapter");
        const MetaValue* at = adapter.get("adapter.type");
        if (!at || at->type != MetaType::STRING || at->s != "lora")
            throw std::runtime_error("apply_lora: the adapter file is not a llama.cpp lora adapter");
        const MetaValue* akv = adapter.get("adapter.lora.alpha");
        if (!akv) throw std::runtime_error("apply_lora: missing numeric adapter.lora.alpha");
        // MetaValue::is_num() lets a BOOL through; the split refuses the raw types 7/8/9 the same way.
        if (akv->type == MetaType::BOOL || akv->type == MetaType::STRING || akv->type == MetaType::ARRAY)
            throw std::runtime_error("apply_lora: alpha must be a numeric scalar, not a bool or array");

        lora::FoldContext ctx;
        ctx.normal_engine = true;
        ctx.for_export = true;   // the gate reads the normal door as an export-shaped fold
        ctx.iq_experts = false;
        const MetaValue* arch = get("general.architecture");
        ctx.model_arch = (arch && arch->type == MetaType::STRING) ? arch->s : std::string();
        const MetaValue* aarch = adapter.get("general.architecture");
        ctx.adapter_arch = (aarch && aarch->type == MetaType::STRING) ? aarch->s : std::string();
        ctx.alpha = akv->num();
        ctx.wanted_type = lora_wanted_type;
        const std::vector<lora::FoldPlan> plans = lora::validate_adapter(lora_views(adapter), lora_views(*this), ctx);

        std::vector<LoraStaged> staged = lora_stage(adapter, plans);
        for (LoraStaged& s : staged) {
            for (TensorInfo& x : tensors_)
                if (x.name == s.name) {
                    // The type changes, the offset stays: native_dense's overlap check collects the
                    // tensor offsets and would see two zeros as a duplicate. tensor_data() prefers
                    // the fold map by name, so the stale offset is never dereferenced.
                    x.type = s.type;
                    break;
                }
            lora_folded_.emplace(s.name, std::move(s.bytes));
        }
        return (int) staged.size();
    }

    // ---- the fold's shared machinery (apply_lora and the registered adapter's open-time door) -----
    struct LoraStaged {
        std::string name;
        uint32_t type;
        std::vector<uint8_t> bytes;
    };

    static lora::TensorView lora_view_of(const GgufFile& g, const TensorInfo& t) {
        lora::TensorView v;   // field-wise: ne is an array member
        v.data = g.tensor_data(t);
        v.type = t.type;
        for (int d = 0; d < 4; ++d) v.ne[d] = d < t.shape.size() ? (int64_t) t.shape[d] : 1;
        v.nbytes = tensor_payload_bytes(t);
        return v;
    }

    /// Name -> view maps for the shared helper.
    static lora::TensorMap lora_views(const GgufFile& g) {
        lora::TensorMap m;
        for (const TensorInfo& t : g.tensors()) m.emplace(t.name, lora_view_of(g, t));
        return m;
    }

    /// Stage every fold; commit only once all of them have succeeded (the caller commits).
    std::vector<LoraStaged> lora_stage(const GgufFile& adapter, const std::vector<lora::FoldPlan>& plans) const {
        std::vector<LoraStaged> staged;
        staged.reserve(plans.size());
        for (const lora::FoldPlan& plan : plans) {
            const TensorInfo* t = nullptr;
            for (const TensorInfo& x : tensors_)
                if (x.name == plan.base) {
                    t = &x;
                    break;
                }
            const TensorInfo* a = adapter.find(plan.base + ".lora_a");
            const TensorInfo* b = adapter.find(plan.base + ".lora_b");
            if (!t || !a || !b)   // validate_adapter admitted the pair; a miss here would be a reader bug
                throw std::runtime_error("apply_lora: tensor bookkeeping lost '" + plan.base + "'");
            if (t->shape.size() < 2 || a->shape.size() < 2)
                throw std::runtime_error("apply_lora: '" + plan.base + "' is not 2D at load");
            const int64_t n_in = (int64_t) t->shape[0], n_out = (int64_t) t->shape[1], r = (int64_t) a->shape[1];
            size_t n;
            if (__builtin_mul_overflow((size_t) n_in, (size_t) n_out, &n) ||
                n > (std::numeric_limits<size_t>::max)() / sizeof(float) ||
                n_in > (int64_t) std::numeric_limits<int>::max() ||
                n_out > (int64_t) std::numeric_limits<int>::max() || r > (int64_t) std::numeric_limits<int>::max())
                throw std::runtime_error("apply_lora: tensor size overflow: " + plan.base);
            int be = 0, bb = 0;
            if (block_geometry(t->type, be, bb) && n % (size_t) be)
                throw std::runtime_error("apply_lora: '" + plan.base + "' is not a whole number of blocks at load");
            std::vector<float> f(n);
            lora_dequantize_source(t->type, tensor_data(*t), n, f.data());
            lora::check_fold_values(f.data(), n, plan.target_type == lora::kFoldQ8_0, plan.base);
            std::vector<uint8_t> out(plan.target_type == lora::kFoldF32 ? n * 4 : n / 32 * 34);
            lora::fold_tensor(f.data(), out.data(), plan.target_type, (const float*) adapter.tensor_data(*a),
                              (const float*) adapter.tensor_data(*b), (int) n_in, (int) r, (int) n_out, plan.alpha,
                              plan.base);
            staged.push_back(LoraStaged{plan.base, plan.target_type, std::move(out)});
        }
        return staged;
    }

    /// The registered adapter's door, run at the end of every open(): fold the adapter into this
    /// file's directory. A file that carries none of the adapter's tensors is left alone (a split
    /// model's later shards hold their share, the PLE table and the control vectors hold none);
    /// the adapter file itself is never folded into. What folds gets the same staging apply_lora
    /// runs, then the directory is re-laid out so every span fits the folded geometry.
    void lora_apply_registered() {
        const GgufFile& adapter = *lora_adapter_slot();
        if (const MetaValue* gt = get("general.type");
            gt && gt->type == MetaType::STRING && gt->s == "adapter")
            return;
        const MetaValue* at = adapter.get("adapter.type");
        if (!at || at->type != MetaType::STRING || at->s != "lora")
            throw std::runtime_error("apply_lora: the adapter file is not a llama.cpp lora adapter");
        const MetaValue* akv = adapter.get("adapter.lora.alpha");
        if (!akv) throw std::runtime_error("apply_lora: missing numeric adapter.lora.alpha");
        // MetaValue::is_num() lets a BOOL through; the split refuses the raw types 7/8/9 the same way.
        if (akv->type == MetaType::BOOL || akv->type == MetaType::STRING || akv->type == MetaType::ARRAY)
            throw std::runtime_error("apply_lora: alpha must be a numeric scalar, not a bool or array");
        // Structural guard: the file's own architecture - or the adapter's when the file carries
        // none, a split model's later shards declare split.count only - must be one of the fold's
        // two architectures.  A foreign-architecture file (hy4flash's model files read raw bytes at
        // directory offsets) is skipped by construction: no fold, no re-layout - not by the fold
        // whitelist's tensor names happening not to match.
        const MetaValue* aarch = adapter.get("general.architecture");
        const std::string adapter_arch = (aarch && aarch->type == MetaType::STRING) ? aarch->s : std::string();
        const MetaValue* arch = get("general.architecture");
        const std::string model_arch = (arch && arch->type == MetaType::STRING) ? arch->s : adapter_arch;
        if (model_arch != "qwen35moe" && model_arch != "qwen4exp") return;
        // The adapter's pairs, restricted to the tensors this file carries.
        lora::TensorMap am;
        for (const TensorInfo& t : adapter.tensors()) {
            const bool a = t.name.size() > 7 && t.name.compare(t.name.size() - 7, 7, ".lora_a") == 0;
            const bool b = t.name.size() > 7 && t.name.compare(t.name.size() - 7, 7, ".lora_b") == 0;
            if (!a && !b) continue;
            if (find(t.name.substr(0, t.name.size() - 7)) != nullptr) am.emplace(t.name, lora_view_of(adapter, t));
        }
        if (am.empty()) return;
        lora::FoldContext ctx;
        ctx.normal_engine = true;
        ctx.for_export = true;   // the gate reads the normal door as an export-shaped fold
        ctx.iq_experts = false;
        ctx.model_arch = model_arch;
        ctx.adapter_arch = adapter_arch;
        ctx.alpha = akv->num();
        ctx.wanted_type = lora_wanted_type;
        const std::vector<lora::FoldPlan> plans = lora::validate_adapter(am, lora_views(*this), ctx);
        std::vector<LoraStaged> staged = lora_stage(adapter, plans);
        for (LoraStaged& s : staged) {
            for (TensorInfo& x : tensors_)
                if (x.name == s.name) {
                    x.type = s.type;
                    break;
                }
            lora_folded_.emplace(s.name, s.bytes);
        }
        lora_relayout();
        lora_fold_count() += staged.size();
    }

    /// The directory re-layout: every tensor's span becomes max(the file's, the folded geometry's),
    /// so the offsets are rewritten cumulatively in offset order and the file's real offsets go to
    /// lora_real_offsets_ (tensor_data() reads unfolded tensors through it; the folded ones never
    /// leave lora_folded_). size_ grows with the directory - file_size() - data_start() is the
    /// payload the span checks bound - while the file's own bytes did not move.
    void lora_relayout() {
        mapped_size_ = size_;   // the mapping's real length, before the directory grows size_
        std::vector<size_t> order(tensors_.size());
        for (size_t i = 0; i < order.size(); ++i) order[i] = i;
        std::sort(order.begin(), order.end(),
                  [&](size_t a, size_t b) { return tensors_[a].offset < tensors_[b].offset; });
        uint64_t cursor = tensors_[order.front()].offset;
        for (size_t i : order) {
            TensorInfo& t = tensors_[i];
            lora_real_offsets_.emplace(t.name, t.offset);
            const uint64_t sz = tensor_payload_bytes(t);   // the folded type's geometry now
            if (sz == 0) throw std::runtime_error("apply_lora: re-layout lost the geometry of " + t.name);
            if (sz > (std::numeric_limits<uint64_t>::max)() - cursor)
                throw std::runtime_error("apply_lora: re-layout size overflow");
            t.offset = cursor;
            cursor += sz;
        }
        size_ = data_start_ + cursor;
    }

private:
    void open() {
#ifdef _WIN32
        HANDLE h = CreateFileA(path_.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                               FILE_ATTRIBUTE_NORMAL, nullptr);
        if (h == INVALID_HANDLE_VALUE) throw std::runtime_error("cannot open " + path_);
        LARGE_INTEGER li{};
        GetFileSizeEx(h, &li);
        size_ = (uint64_t)li.QuadPart;
        HANDLE m = CreateFileMappingA(h, nullptr, PAGE_READONLY, 0, 0, nullptr);
        if (!m) {
            CloseHandle(h);
            throw std::runtime_error("CreateFileMapping failed");
        }
        base_ = (const uint8_t*)MapViewOfFile(m, FILE_MAP_READ, 0, 0, 0);
        if (!base_) {
            CloseHandle(m);
            CloseHandle(h);
            throw std::runtime_error("MapViewOfFile failed");
        }
        map_ = m;
        file_ = h;
#else
        int fd = ::open(path_.c_str(), O_RDONLY);
        if (fd < 0) throw std::runtime_error("cannot open " + path_);
        fd_ = fd;
        struct stat st{};
        if (fstat(fd, &st) != 0) throw std::runtime_error("fstat failed");
        size_ = (uint64_t)st.st_size;
        void* p = mmap(nullptr, size_, PROT_READ, MAP_PRIVATE, fd, 0);
        if (p == MAP_FAILED) throw std::runtime_error("mmap failed");
        base_ = (const uint8_t*)p;
#endif
        parse();
    }
    void close() {
#ifdef _WIN32
        if (base_) UnmapViewOfFile(base_);
        if (map_) CloseHandle((HANDLE)map_);
        if (file_) CloseHandle((HANDLE)file_);
#else
        if (base_) munmap((void*)base_, size_);
        if (fd_ >= 0) ::close(fd_);
#endif
    }

    void parse() {
        Cursor c(base_, size_);
        const uint32_t magic = c.read<uint32_t>();
        if (magic != 0x46554747u) throw std::runtime_error("not a GGUF file (bad magic)");
        version_ = c.read<uint32_t>();
        if (version_ != 3)
            throw std::runtime_error("GGUF v" + std::to_string(version_) + ", this reader handles v3");
        const uint64_t n_tensors = c.read<uint64_t>();
        const uint64_t n_kv = c.read<uint64_t>();

        for (uint64_t i = 0; i < n_kv; ++i) {
            std::string key = c.str();
            MetaType t = (MetaType)c.read<uint32_t>();
            auto value = read_value(c, t, 0, key == "tokenizer.ggml.tokens" ? &vocab_end_ids_ : nullptr);
            meta_.emplace(std::move(key), std::move(value));
        }
        tensors_.reserve((size_t)n_tensors);
        // GGUF has no index to arbitrate between two tensors of one name: find() is first-match, so a
        // duplicate would silently win by position.  Refuse the file at open instead, naming both.
        std::set<std::string> names;
        for (uint64_t i = 0; i < n_tensors; ++i) {
            TensorInfo t;
            t.name = c.str();
            if (!names.insert(t.name).second)
                throw std::runtime_error("GGUF: duplicate tensor name '" + t.name + "' in " + path_);
            const uint32_t nd = c.read<uint32_t>();
            if (nd == 0 || nd > 4) throw std::runtime_error("GGUF: bad n_dims for " + t.name);
            t.shape.resize(nd);
            for (uint32_t d = 0; d < nd; ++d) t.shape[d] = c.read<uint64_t>();
            t.type = c.read<uint32_t>();
            t.offset = c.read<uint64_t>();
            tensors_.push_back(std::move(t));
        }
        uint64_t align = 32;
        if (const MetaValue* a = get("general.alignment")) {
            // The file's value, and it feeds the round-up below: near 2^64 the sum wraps and data_start_ lands inside
            // the header; a value that is not a power of two puts every tensor off its boundary.  gguf-py and the app
            // host's importer (app/host/server/gguf.mjs) refuse both.  No power of two wraps the round-up, and one that
            // puts the data start past the end meets the check below.  No 4096 cap here: metal_repack.py writes 16384.
            if (!a->is_num() || a->type == MetaType::F32 || a->type == MetaType::F64)
                throw std::runtime_error("GGUF: general.alignment is not an integer in " + path_);
            if (a->u == 0 || (a->u & (a->u - 1)) != 0)
                throw std::runtime_error("GGUF: general.alignment " + std::to_string(a->u) + " is not a power of two in " +
                                         path_);
            align = a->u;
        }
        alignment_ = align;
        data_start_ = (c.pos() + align - 1) / align * align;
        if (data_start_ > size_) {
            // A file with tensors needs its data section.  One without (a split model's metadata-only first
            // shard) may end at its header, before the aligned start - unsloth's UD-Q5_K_XL shard 1 ends 6 bytes
            // short, and llama.cpp's gguf-py reads it.  Nothing is read there; the clamp keeps
            // `file_size() - data_start()` (the payload checks downstream) at 0 instead of wrapping.
            if (n_tensors != 0) throw std::runtime_error("GGUF: data section starts past EOF");
            data_start_ = size_;
        }
        listed_ = n_tensors;
        split_qwen4_merged();
        // The registered adapter's door: every file opened after set_lora_adapter folds it here.
        if (lora_adapter_slot()) lora_apply_registered();
    }

    // A Qwen4 GGUF as llama.cpp publishes it merges some projections along the output rows (attn_qkv_gate, ssm_beta_alpha,
    // hc_*_down_inject) and counts its draft layer as a block.  A row is stored whole, so each part is a byte range of the
    // merged tensor: the directory is rewritten to name the parts, and no weight is copied.  The result is the directory
    // tools/qwen4_split_gguf.py writes into a trunk view (the draft layer's own tensors are left out; tools/qwen4_direct.py
    // maps them).  A file without merged tensors - a trunk view, every other model - is not touched.
    void split_qwen4_merged() {
        const MetaValue* arch = get("general.architecture");
        if (!arch || arch->s != "qwen4exp") return;
        const std::string p = "qwen4exp.";
        const auto num = [&](const char* k) -> uint64_t {
            const MetaValue* v = get(p + k);
            return v && v->is_num() ? v->u : 0;
        };
        const auto is_merged = [](const std::string& n) {
            for (const char* s : {".attn_qkv_gate.weight", ".ssm_beta_alpha.weight", ".hc_attn_down_inject.weight",
                                  ".hc_ffn_down_inject.weight"}) {
                const size_t k = std::strlen(s);
                if (n.size() > k && n.compare(n.size() - k, k, s) == 0) return true;
            }
            return false;
        };
        bool any = false;
        for (const auto& t : tensors_) any = any || is_merged(t.name);
        const uint64_t blocks = num("block_count"), mtp = num("nextn_predict_layers");
        if (!any || mtp >= blocks) return;
        const uint64_t trunk = blocks - mtp, inner = num("ssm.inner_size"), state = num("ssm.state_size"),
                       group = num("ssm.group_count"), hc = num("hyper_connection.count"), lr = num("hyper_connection.low_rank");
        if (!inner || !state || !group || !hc || !lr)
            throw std::runtime_error("GGUF: merged Qwen4 tensors without their shape keys in " + path_);
        std::vector<TensorInfo> out;
        out.reserve(tensors_.size() + 8 * (size_t)trunk);
        for (TensorInfo& t : tensors_) {
            if (t.name.rfind("blk.", 0) == 0 && std::strtoull(t.name.c_str() + 4, nullptr, 10) >= trunk) continue;
            if (!is_merged(t.name)) {
                out.push_back(std::move(t));
                continue;
            }
            const std::string blk = t.name.substr(0, t.name.find('.', 4) + 1), kind = t.name.substr(blk.size());
            std::vector<std::pair<std::string, uint64_t>> parts;
            if (kind == "attn_qkv_gate.weight") parts = {{"attn_qkv.weight", 2 * state * group + inner}, {"attn_gate.weight", inner}};
            else if (kind == "ssm_beta_alpha.weight") parts = {{"ssm_beta.weight", inner / state}, {"ssm_alpha.weight", inner / state}};
            else if (kind == "hc_attn_down_inject.weight") parts = {{"hc_attn_down.weight", lr}, {"hc_attn_inject.weight", hc}};
            else parts = {{"hc_ffn_down.weight", lr}, {"hc_ffn_inject.weight", hc}};
            int be = 0, bb = 0;
            if (t.shape.size() != 2 || t.shape[1] != parts[0].second + parts[1].second || !block_geometry(t.type, be, bb) ||
                t.shape[0] % (uint64_t)be)
                throw std::runtime_error("GGUF: " + t.name + " does not have the merged shape its metadata says, in " + path_);
            const uint64_t row = t.shape[0] / (uint64_t)be * (uint64_t)bb;
            uint64_t at = t.offset;
            for (const auto& part : parts) {
                TensorInfo s = t;
                s.name = blk + part.first;
                s.shape[1] = part.second;
                s.offset = at;
                at += part.second * row;
                out.push_back(std::move(s));
            }
        }
        tensors_ = std::move(out);
        meta_[p + "block_count"].u = trunk;
        meta_.erase(p + "nextn_predict_layers");
        for (const char* k : {"attention.compress_ratios", "attention.recurrent_layers"}) {
            const auto it = meta_.find(p + k);
            if (it == meta_.end() || it->second.type != MetaType::ARRAY || it->second.count <= trunk) continue;
            it->second.count = trunk;
            if (it->second.items.size() > trunk) it->second.items.resize((size_t)trunk);
        }
    }

    std::string path_;
    const uint8_t* base_ = nullptr;
    uint64_t size_ = 0, data_start_ = 0, alignment_ = 32, listed_ = 0;
    uint32_t version_ = 0;
#ifdef _WIN32
    void* file_ = nullptr;
    void* map_ = nullptr;
#else
    int fd_ = -1;
#endif
    std::vector<TensorInfo> tensors_;
    std::vector<uint64_t> vocab_end_ids_;
    std::map<std::string, MetaValue> meta_;
    // Load-time LoRA folds (apply_lora): tensor name -> folded bytes; tensor_data() prefers these by name.
    std::map<std::string, std::vector<uint8_t>> lora_folded_;
    // A re-laid-out directory's real (file) offsets by tensor name; empty until a registered adapter
    // folds. size_ grows with the re-layout, mapped_size_ keeps the mapping's real length.
    std::map<std::string, uint64_t> lora_real_offsets_;
    uint64_t mapped_size_ = 0;
};

// The process-wide LoRA adapter slot (GgufFile::set_lora_adapter): the opened adapter file every
// GgufFile opened afterwards folds into at open. Defined after the class because it holds one.
inline std::unique_ptr<GgufFile>& lora_adapter_slot() {
    static std::unique_ptr<GgufFile> slot;
    return slot;
}
// Tensors the registered adapter has folded across every file opened since its registration.  The
// engine's start path aborts on zero: an adapter whose names no opened file carries would fold
// nothing and run the base model silently.
inline uint64_t& lora_fold_count() {
    static uint64_t n = 0;
    return n;
}
inline void GgufFile::set_lora_adapter(const std::string& path) {
    lora_fold_count() = 0;
    lora_adapter_slot() = std::make_unique<GgufFile>(path);
}

// Bytes of a tensor's payload from its shape and block geometry; 0 when the type is unknown, a row is not whole
// blocks, or the count overflows.
inline uint64_t tensor_payload_bytes(const TensorInfo& t) {
    int be = 0, bb = 0;
    if (t.shape.empty() || !block_geometry(t.type, be, bb) || t.shape[0] % (uint64_t) be) return 0;
    uint64_t elements = 1;
    for (uint64_t d : t.shape) {
        if (d == 0 || elements > (std::numeric_limits<uint64_t>::max)() / d) return 0;
        elements *= d;
    }
    const uint64_t blocks = elements / (uint64_t) be;
    if (blocks > (std::numeric_limits<uint64_t>::max)() / (uint64_t) bb) return 0;
    return blocks * (uint64_t) bb;
}

// The shards of one model (strata::gguf_split_paths), opened together; tensors are looked up across all of them.
// From eddoursul/Strata 8029fa9, with the split-key validation of #255 (gopinath87607) made a property of the
// model rather than of one loader: a split GGUF carries the model's metadata (general.architecture and the
// qwen4exp keys) in its FIRST shard only, and the later shards just declare split.count / split.no /
// split.tensors.count.  Unsloth's UD-Q4_K_XL is the extreme case: shard 1 holds the metadata and no tensor at
// all, and output.weight, token_embd.weight and the PLE table live in shard 2.  So the architecture is checked
// on `meta()` and a tensor is read from the shard that holds it.
//
// Refused at construction: a later shard whose split keys disagree with shard 1's (another model's shard, or a
// shard renamed into the family), a split model whose tensor directories do not add up to split.tensors.count,
// and a tensor name present in two shards (GGUF has no index to say which one is meant).
class GgufModel {
public:
    explicit GgufModel(const std::vector<std::string>& paths) {
        if (paths.empty()) throw std::runtime_error("GGUF: a model needs at least one shard");
        for (const auto& p : paths) shards_.push_back(std::make_unique<GgufFile>(p));
        validate_split();
        for (size_t i = 0; i < shards_.size(); ++i)
            for (const auto& t : shards_[i]->tensors()) {
                const auto ins = index_.emplace(t.name, std::make_pair(i, &t));
                if (!ins.second)
                    throw std::runtime_error("GGUF: tensor " + t.name + " is in two shards (" +
                                             shards_[ins.first->second.first]->path() + " and " +
                                             shards_[i]->path() + ")");
            }
    }
    /// Opens every shard of the model that `any_shard` belongs to (throws when one is missing).
    static GgufModel open(const std::string& any_shard) { return GgufModel(gguf_split_paths(any_shard)); }

    size_t size() const { return shards_.size(); }
    const GgufFile& shard(size_t i) const { return *shards_[i]; }
    void drop_pages() const {
        for (const auto& s : shards_) s->drop_pages();
    }
    /// The metadata shard: general.architecture and the model's keys.
    const GgufFile& meta() const { return *shards_[0]; }
    /// The tensor named `name` (its shard index in `*shard`), or nullptr.
    const TensorInfo* find(const std::string& name, size_t* shard = nullptr) const {
        const auto it = index_.find(name);
        if (it == index_.end()) return nullptr;
        if (shard) *shard = it->second.first;
        return it->second.second;
    }
    /// Companion `<stem>.input_scale` lookup across split GGUF shards for calibrated NVFP4 tensors.
    const TensorInfo* find_input_scale_for(const std::string& weight_name, size_t* shard = nullptr) const {
        const size_t n = weight_name.size();
        const std::string scale_name = (n > 7 && weight_name.compare(n - 7, 7, ".weight") == 0)
                                           ? (weight_name.substr(0, n - 7) + ".input_scale")
                                           : (weight_name + ".input_scale");
        return find(scale_name, shard);
    }
    /// Whether `t` (a tensor of shard `s`) has a known byte count that lies inside its file.
    bool in_bounds(const TensorInfo& t, size_t s) const {
        const GgufFile& g = *shards_[s];
        const uint64_t bytes = tensor_payload_bytes(t);
        const uint64_t payload = g.file_size() - g.data_start();
        return bytes != 0 && t.offset <= payload && bytes <= payload - t.offset;
    }

private:
    void validate_split() const {
        const size_t n = shards_.size();
        const MetaValue* count0 = shards_[0]->get("split.count");
        if (n == 1) {
            if (count0 && count0->u > 1)
                throw std::runtime_error("GGUF: " + shards_[0]->path() + " is shard 1 of " + std::to_string(count0->u) +
                                         ", but it was opened as a whole model");
            return;
        }
        if (!shards_[0]->get("general.architecture"))
            throw std::runtime_error("GGUF: " + shards_[0]->path() + " has no general.architecture; the first shard "
                                     "of a split model carries the metadata");
        const MetaValue* total = shards_[0]->get("split.tensors.count");
        uint64_t tensors = 0;
        for (size_t i = 0; i < n; ++i) {
            const GgufFile& g = *shards_[i];
            const MetaValue* count = g.get("split.count");
            const MetaValue* no = g.get("split.no");
            // #12271: a replacement shard (e.g. Unsloth's BF16 engram shard updated by set_split.py) may
            // carry a stale per-shard split.tensors.count while its split.count/split.no and the summed
            // tensor count across all shards still match shard 0's split.tensors.count.
            if (!count || !no || count->u != n || no->u != i)
                throw std::runtime_error("GGUF: " + g.path() + " does not declare itself shard " + std::to_string(i + 1) +
                                         " of " + std::to_string(n) + " of this model (split.count / split.no)");
            tensors += g.listed_tensors();
        }
        if (total && tensors != total->u)
            throw std::runtime_error("GGUF: the " + std::to_string(n) + " shards hold " + std::to_string(tensors) +
                                     " tensors, but split.tensors.count is " + std::to_string(total->u));
    }

    std::vector<std::unique_ptr<GgufFile>> shards_;
    std::map<std::string, std::pair<size_t, const TensorInfo*>> index_;
};

/// The family of the model whose metadata shard is `g` (Unknown when it has no or another architecture).
inline ModelFamily model_family(const GgufFile& g) {
    const MetaValue* arch = g.get("general.architecture");
    return arch ? model_family_from_arch(arch->s) : ModelFamily::Unknown;
}

/// True when `t` is a GGUF integer scalar type (not string, array, float, or bool).
inline bool meta_is_int_type(MetaType t) {
    return t == MetaType::U8 || t == MetaType::I8 || t == MetaType::U16 || t == MetaType::I16 ||
           t == MetaType::U32 || t == MetaType::I32 || t == MetaType::U64 || t == MetaType::I64;
}

/// Reads a `qwen35moe` attention head-count key (`attention.head_count_kv`, `attention.head_count`) that may be stored
/// either as a positive integer scalar OR as a per-layer integer array of length `block_count` (Ollama / llama.cpp
/// convention for hybrid GDN + full-attention checkpoints, e.g. `[0, 0, 0, 2] x 10`, or a uniform array `[2, ...]`).
/// Validates length == `block_count`, checks that every trunk full-attention layer (`l % interval == interval - 1`) has
/// a positive entry, requires all non-zero entries to agree, and never blindly reads entry 0.
/// Returns "" on success (writing `out`), or a precise error message.
inline std::string read_qwen35moe_layer_int(const GgufFile& g, const char* key, int64_t block_count,
                                            int64_t n_mtp_layers, int64_t full_attn_interval, int64_t& out) {
    const MetaValue* v = g.get(key);
    if (!v) return std::string("missing ") + key;
    if (v->is_num()) {
        if (!meta_is_int_type(v->type)) return std::string(key) + " is not an integer";
        const int64_t val = (int64_t) v->u;
        if (val <= 0) return std::string(key) + " must be positive";
        out = val;
        return {};
    }
    if (v->type != MetaType::ARRAY) return std::string(key) + " is not a number or per-layer array";
    if (!meta_is_int_type(v->elem)) return std::string(key) + " array elements must be integers";
    if (block_count <= 0 || v->count != (uint64_t) block_count || v->items.size() != v->count) {
        return std::string(key) + " array length is " + std::to_string(v->count) + ", expected " +
               std::to_string(block_count) + " (qwen35moe.block_count)";
    }
    const int64_t n_trunk = block_count - n_mtp_layers;
    int64_t common = 0;
    for (int64_t l = 0; l < block_count; ++l) {
        const int64_t val = (int64_t) v->items[(size_t) l].u;
        if (val < 0)
            return std::string(key) + "[" + std::to_string(l) + "] = " + std::to_string(val) + " must be non-negative";
        const bool trunk_attn = l < n_trunk && full_attn_interval >= 2 && (l % full_attn_interval == full_attn_interval - 1);
        if (trunk_attn && val <= 0)
            return std::string(key) + "[" + std::to_string(l) + "] is 0 on a full-attention layer";
        if (val > 0) {
            if (common == 0) common = val;
            else if (val != common)
                return std::string(key) + "[" + std::to_string(l) + "] = " + std::to_string(val) +
                       " disagrees with full-attention value " + std::to_string(common);
        }
    }
    if (common <= 0) return std::string(key) + " has no positive full-attention entry";
    out = common;
    return {};
}

/// Qwen3.6-35B-A3B's guard: every key the geometry is read from must be present (core::geometry_from_gguf),
/// and the few that the layer pattern depends on must have the values the model has.
/// Accepts `qwen35moe.attention.head_count_kv` (and `attention.head_count`) as either a scalar or a per-layer array
/// of length `block_count` (#6522), tolerates `qwen35moe.feed_forward_length == 0` for MoE-only checkpoints, and treats
/// `qwen35moe.nextn_predict_layers` as optional (defaulting to 0 when absent).
inline std::string check_architecture_qwen35moe(const GgufFile& g) {
    static const char* const scalar_keys[] = {
        "qwen35moe.block_count", "qwen35moe.embedding_length",
        "qwen35moe.attention.key_length", "qwen35moe.attention.value_length",
        "qwen35moe.expert_count", "qwen35moe.expert_used_count", "qwen35moe.expert_feed_forward_length",
        "qwen35moe.expert_shared_feed_forward_length", "qwen35moe.ssm.conv_kernel", "qwen35moe.ssm.state_size",
        "qwen35moe.ssm.group_count", "qwen35moe.ssm.time_step_rank", "qwen35moe.ssm.inner_size",
        "qwen35moe.full_attention_interval",
    };
    for (const char* k : scalar_keys) {
        const MetaValue* v = g.get(k);
        if (!v) return std::string("missing ") + k;
        if (!v->is_num()) return std::string(k) + " is not a number";
    }
    const MetaValue* nl = g.get("qwen35moe.block_count");
    const int64_t block_count = (int64_t) nl->u;
    if (block_count <= 0) return "qwen35moe.block_count must be positive";
    int64_t n_mtp = 0;
    if (const MetaValue* mtp = g.get("qwen35moe.nextn_predict_layers")) {
        if (!mtp->is_num()) return "qwen35moe.nextn_predict_layers is not a number";
        if (mtp->u >= nl->u) return "qwen35moe.nextn_predict_layers is not smaller than qwen35moe.block_count";
        n_mtp = (int64_t) mtp->u;
    }
    const int64_t interval = (int64_t) g.get("qwen35moe.full_attention_interval")->u;
    if (interval < 2)
        return "qwen35moe.full_attention_interval must be at least 2 (the GDN / attention pattern)";
    // attention.head_count and attention.head_count_kv may be scalars or per-layer arrays of length block_count (#6522)
    int64_t hc = 0, hkv = 0;
    std::string err = read_qwen35moe_layer_int(g, "qwen35moe.attention.head_count", block_count, n_mtp, interval, hc);
    if (!err.empty()) return err;
    err = read_qwen35moe_layer_int(g, "qwen35moe.attention.head_count_kv", block_count, n_mtp, interval, hkv);
    if (!err.empty()) return err;
    // MoE-only checkpoints may carry feed_forward_length = 0 (scalar or zero array); tolerate it explicitly.
    return {};
}

/// Require the metadata keys used to construct the hy4-flash geometry.
inline std::string check_architecture_hy4_flash(const GgufFile& g) {
    static const char* const nums[] = {
        "hy_v4_flash.block_count", "hy_v4_flash.embedding_length", "hy_v4_flash.attention.head_count_kv",
        "hy_v4_flash.leading_dense_block_count", "hy_v4_flash.expert_count", "hy_v4_flash.expert_used_count",
        "hy_v4_flash.expert_latent_length", "hy_v4_flash.expert_feed_forward_length",
        "hy_v4_flash.expert_shared_count", "hy_v4_flash.expert_gating_func",
        "hy_v4_flash.rope.dimension_count",
        "hy_v4_flash.embedding_length_per_layer_input", "hy_v4_flash.ple.ngram_size",
        "hy_v4_flash.ple.heads_per_ngram",
    };
    for (const char* k : nums) {
        const MetaValue* v = g.get(k);
        if (!v) return std::string("missing ") + k;
        if (!v->is_num()) return std::string(k) + " is not a number";
    }
    // Read the full per-layer arrays. The metadata preview retains only the first 64 elements.
    static const char* const arrays[] = {
        "hy_v4_flash.attention.head_count", "hy_v4_flash.attention.sliding_window_pattern",
        "hy_v4_flash.attention.indexer.types", "hy_v4_flash.ple.layers", "hy_v4_flash.ple.head_offsets",
        "hy_v4_flash.ple.head_vocab_sizes", "hy_v4_flash.ple.layer_multipliers",
    };
    for (const char* k : arrays) {
        const MetaValue* v = g.get(k);
        if (!v) return std::string("missing ") + k;
        if (v->type != MetaType::ARRAY) return std::string(k) + " is not an array";
        if (v->count > v->items.size())
            return std::string(k) + " has " + std::to_string(v->count) + " entries but this reader keeps " +
                   std::to_string(v->items.size()) + "; raise the array sample cap in gguf_reader.hpp first";
    }

    // One attention head count per layer, including the draft block where present.
    const uint64_t blocks = g.get("hy_v4_flash.block_count")->u;
    const MetaValue* mtp_v = g.get("hy_v4_flash.nextn_predict_layers");
    if (mtp_v && !mtp_v->is_num()) return "hy_v4_flash.nextn_predict_layers is not a number";
    const uint64_t mtp = mtp_v ? mtp_v->u : 0;
    if (mtp >= blocks) return "hy_v4_flash.nextn_predict_layers is not smaller than hy_v4_flash.block_count";
    const uint64_t columns = (g.get("hy_v4_flash.ple.ngram_size")->u - 1) *
                             g.get("hy_v4_flash.ple.heads_per_ngram")->u;
    if (columns == 0)
        return "hy_v4_flash.ple.ngram_size and .heads_per_ngram give no lookup column (a hash needs a token, at "
               "least one predecessor and at least one head)";
    const uint64_t tables = g.get("hy_v4_flash.ple.layers")->count;
    const struct {
        const char* key;
        uint64_t want;
    } lengths[] = {
        // Per block, the draft block included: its attention kind and head count.
        {"hy_v4_flash.attention.head_count", blocks},
        {"hy_v4_flash.attention.sliding_window_pattern", blocks},
        // Compressed indexer flags cover trunk blocks only.
        {"hy_v4_flash.attention.indexer.types", blocks - mtp},
        {"hy_v4_flash.ple.head_vocab_sizes", tables * columns},
        {"hy_v4_flash.ple.head_offsets", tables * columns},
        {"hy_v4_flash.ple.layer_multipliers", tables * g.get("hy_v4_flash.ple.ngram_size")->u},
    };
    for (const auto& e : lengths)
        if (g.get(e.key)->count != e.want)
            return std::string(e.key) + " has " + std::to_string(g.get(e.key)->count) + " entries, not " +
                   std::to_string(e.want);

    // An Engram table on the MTP block would be a different hash contract (the draft block has no table).
    for (const MetaValue& layer : g.get("hy_v4_flash.ple.layers")->items)
        if (layer.u >= blocks - mtp)
            return "hy_v4_flash.ple.layers names block " + std::to_string(layer.u) + ", past the " +
                   std::to_string(blocks - mtp) + " trunk blocks";
    return {};
}

// ---- the model's geometry from its metadata, and the architecture guard (P1.S2).  The engine runs ONE
// architecture, qwen4exp.  Its dimensions are read from the file (llama.cpp's key names under the arch prefix)
// and then checked against the shape the kernels are compiled for (core/geometry.hpp), so a file of another
// shape is refused with the key that differs rather than silently mis-run.

/// Fills `g` from the metadata shard `f`.  Returns "" or the first problem.  Another architecture is refused by
/// name first: its keys carry another prefix, and "missing qwen4exp.block_count" would hide what is wrong.  The six
/// keys every qwen4exp file has carried since the first guard are required; any other key the file does not carry
/// keeps the compiled value.  The keys that describe one thing twice (the interval and `compress_ratios`, the key
/// and value head widths, the routed and shared expert widths) must agree.
inline std::string read_geometry(const GgufFile& f, core::ModelGeometry& g) {
    g = core::kCompiledGeometry;
    const MetaValue* arch = f.get("general.architecture");
    if (!arch) return "missing general.architecture";
    if (arch->s != "qwen4exp") return "architecture is '" + arch->s + "', this engine requires 'qwen4exp'";
    const std::string p = "qwen4exp.";
    std::string err;
    // an integer key into `out`: present and positive, or absent and not `required`
    auto read_int = [&](const char* key, int64_t& out, bool required) {
        const MetaValue* v = f.get(p + key);
        if (!v) {
            if (required) err = "missing " + p + key;
            return !required;
        }
        if (!v->is_num() || v->type == MetaType::F32 || v->type == MetaType::F64 || v->type == MetaType::BOOL) {
            err = p + key + " is not an integer";
            return false;
        }
        if ((int64_t) v->u <= 0) {
            err = p + key + " = " + std::to_string((int64_t) v->u) + ", it must be positive";
            return false;
        }
        out = (int64_t) v->u;
        return true;
    };
    struct Key {
        const char* key;
        int64_t core::ModelGeometry::*field;
        bool required;
    };
    const Key keys[] = {
        {"block_count", &core::ModelGeometry::n_layers, true},
        {"embedding_length", &core::ModelGeometry::n_embd, true},
        {"expert_count", &core::ModelGeometry::n_expert, true},
        {"expert_used_count", &core::ModelGeometry::n_expert_used, true},
        {"attention.head_count", &core::ModelGeometry::n_head, true},
        {"attention.head_count_kv", &core::ModelGeometry::n_head_kv, true},
        {"full_attention_interval", &core::ModelGeometry::qsa_interval, false},
        {"ssm.state_size", &core::ModelGeometry::ssm_state_size, false},
        {"ssm.group_count", &core::ModelGeometry::ssm_k_heads, false},
        {"ssm.time_step_rank", &core::ModelGeometry::ssm_v_heads, false},
        {"ssm.conv_kernel", &core::ModelGeometry::ssm_d_conv, false},
        {"ssm.inner_size", &core::ModelGeometry::ssm_value_dim, false},
        {"attention.key_length", &core::ModelGeometry::head_dim, false},
        {"rope.dimension_count", &core::ModelGeometry::n_rot, false},
        {"attention.indexer.head_count", &core::ModelGeometry::idx_q_heads, false},
        {"attention.indexer.key_length", &core::ModelGeometry::idx_key_dim, false},
        {"attention.indexer.top_k", &core::ModelGeometry::idx_top_k, false},
        {"hyper_connection.count", &core::ModelGeometry::hc, false},
        {"hyper_connection.low_rank", &core::ModelGeometry::hc_lr, false},
        {"expert_feed_forward_length", &core::ModelGeometry::n_ff, false},
    };
    for (const Key& k : keys)
        if (!read_int(k.key, g.*k.field, k.required)) return err;

    // An in-file MTP tail is not a trunk layer.  `qwen4exp` files may carry nextn_predict_layers (Qwen4-35B-A3B:
    // block_count 41 = 40 trunk + blk.40), as qwen35moe already does; the kernels and the layer split are the
    // trunk's.  Read it here so block_count, compress_ratios and the compiled shape are compared on the trunk.
    // Only a build whose compiled geometry has an in-file MTP block (q4_lite) reads it; the other shapes keep the
    // code they had (no key read, no trunk subtraction), so their binaries do not change.
    constexpr bool kMtpTail = core::kCompiledGeometry.n_mtp_layers > 0;
    if constexpr (kMtpTail) {
        int64_t n_mtp = 0;
        if (const MetaValue* v = f.get(p + "nextn_predict_layers")) {
            if (!v->is_num() || v->type == MetaType::F32 || v->type == MetaType::F64 || v->type == MetaType::BOOL)
                return p + "nextn_predict_layers is not an integer";
            n_mtp = (int64_t) v->u;
            if (n_mtp < 0) return p + "nextn_predict_layers = " + std::to_string(n_mtp) + ", it cannot be negative";
        }
        if (n_mtp >= g.n_layers)
            return p + "nextn_predict_layers = " + std::to_string(n_mtp) + " leaves no trunk in block_count = " +
                   std::to_string(g.n_layers);
        g.n_mtp_layers = n_mtp;
        g.n_layers -= n_mtp;
    }

    int64_t value_length = g.head_dim, ff_shexp = g.n_ff;
    if (!read_int("attention.value_length", value_length, false) ||
        !read_int("expert_shared_feed_forward_length", ff_shexp, false))
        return err;
    if (value_length != g.head_dim)
        return p + "attention.value_length = " + std::to_string(value_length) + " and attention.key_length = " +
               std::to_string(g.head_dim) + ": the attention kernels use one head width for both";
    if (ff_shexp != g.n_ff)
        return p + "expert_shared_feed_forward_length = " + std::to_string(ff_shexp) +
               " and expert_feed_forward_length = " + std::to_string(g.n_ff) +
               ": the shared expert is read with the routed experts' width";
    if (const MetaValue* v = f.get(p + "attention.layer_norm_rms_epsilon")) {
        if (!v->is_num() || !(v->num() > 0)) return p + "attention.layer_norm_rms_epsilon must be a positive number";
        g.rms_eps = v->num();
    }
    if (const MetaValue* v = f.get("tokenizer.ggml.tokens")) {
        if (v->type != MetaType::ARRAY || v->count == 0) return "tokenizer.ggml.tokens is not a list of tokens";
        g.n_vocab = (int64_t) v->count;
    }

    if (g.n_head % g.n_head_kv != 0)
        return p + "attention.head_count = " + std::to_string(g.n_head) + " is not a multiple of head_count_kv = " +
               std::to_string(g.n_head_kv);
    // GDN's value heads are as wide as its key heads (the state is square)
    if (g.ssm_value_dim != g.ssm_state_size * g.ssm_v_heads)
        return p + "ssm.inner_size = " + std::to_string(g.ssm_value_dim) + ", but ssm.state_size x ssm.time_step_rank = " +
               std::to_string(g.ssm_state_size * g.ssm_v_heads) + ": the GDN kernels take square heads";
    g.ssm_conv_channels = 2 * g.ssm_state_size * g.ssm_k_heads + g.ssm_value_dim;
    if (g.n_expert_used > g.n_expert || g.n_expert_used > 64)
        return p + "expert_used_count = " + std::to_string(g.n_expert_used) + ", the router takes 1.." +
               std::to_string(std::min<int64_t>(g.n_expert, 64)) + " of " + std::to_string(g.n_expert) + " experts";
    if (g.n_rot > g.head_dim || g.n_rot > g.idx_key_dim || g.n_rot % 2)
        return p + "rope.dimension_count = " + std::to_string(g.n_rot) + " is not an even slice of the head widths";

    // The layer split, twice over: the interval, and a ratio per layer that is non-zero (the indexer's pooling
    // block) exactly on the full-attention layers.
    if (const MetaValue* v = f.get(p + "attention.compress_ratios")) {
        // One entry per trunk layer; a file with an in-file MTP tail may list the tail too (Qwen4-35B-A3B lists 41
        // for 40 trunk layers).  Only the trunk entries are checked - the tail is not a trunk layer.
        // Only where the compiled shape has an in-file MTP block (q4_lite); every other shape accepts exactly the one entry per layer it always did.
        const uint64_t listed = kMtpTail ? (uint64_t) g.n_layers + (uint64_t) g.n_mtp_layers : (uint64_t) g.n_layers;
        if (v->type != MetaType::ARRAY || (v->count != (uint64_t) g.n_layers && v->count != listed) ||
            v->items.size() != v->count)
            return p + "attention.compress_ratios must list one entry for each of the " + std::to_string(g.n_layers) +
                   (kMtpTail ? " layers (or the " + std::to_string(listed) + " blocks with an in-file MTP tail)"
                             : std::string(" layers"));
        // A list of zeros only is a converter's placeholder, not a layer split (#2396: orcarouter's
        // Qwen3.8-Flash-Next-Uncensored GGUFs carry 48 zeros; 0.1.43 never read the key): it is treated as absent
        // and the compiled pooling block is used.  A list with any non-zero entry is checked in full below.
        bool given = false;
        for (int64_t l = 0; l < g.n_layers && !given; ++l) given = v->items[(size_t) l].u != 0;
        if (!given) {
            static bool said = false;   // the guard runs several times in one process: one line
            if (!said) {
                said = true;
                std::fprintf(stderr, "strata: %sattention.compress_ratios is all zeros (a converter's placeholder): "
                                     "using the compiled pooling block of %lld cells (#2396)\n",
                             p.c_str(), (long long) g.idx_block);
            }
            return {};
        }
        int64_t block = 0;
        for (int64_t l = 0; l < g.n_layers; ++l) {
            const int64_t r = (int64_t) v->items[(size_t) l].u;
            if ((r != 0) != core::is_qsa_layer(g, l) || r < 0 || (block && r && r != block))
                return p + "attention.compress_ratios[" + std::to_string(l) + "] = " + std::to_string(r) +
                       ", but full_attention_interval = " + std::to_string(g.qsa_interval) + " makes layer " +
                       std::to_string(l) + (core::is_qsa_layer(g, l) ? " full attention" : " linear attention") +
                       (block && r ? " (and the other full-attention layers pool " + std::to_string(block) + ")" : "");
            if (r) block = r;
        }
        if (block) g.idx_block = block;
    }
    return {};
}

/// Returns "" when the compiled kernels can run `g`, else the first metadata key whose value they are not
/// compiled for.  Only the expert count and the experts per token are free (the router and the expert paths
/// take them at run time); the vocabulary is free because the head and the embedding take their tensors' shapes.
inline std::string geometry_unsupported(const core::ModelGeometry& g) {
    const core::ModelGeometry& c = core::kCompiledGeometry;
    struct Pin {
        const char* key;
        int64_t core::ModelGeometry::*field;
    };
    const Pin pins[] = {
        {"block_count", &core::ModelGeometry::n_layers},
        {"embedding_length", &core::ModelGeometry::n_embd},
        {"full_attention_interval", &core::ModelGeometry::qsa_interval},
        {"ssm.state_size", &core::ModelGeometry::ssm_state_size},
        {"ssm.group_count", &core::ModelGeometry::ssm_k_heads},
        {"ssm.time_step_rank", &core::ModelGeometry::ssm_v_heads},
        {"ssm.conv_kernel", &core::ModelGeometry::ssm_d_conv},
        {"ssm.inner_size", &core::ModelGeometry::ssm_value_dim},
        {"attention.head_count", &core::ModelGeometry::n_head},
        {"attention.head_count_kv", &core::ModelGeometry::n_head_kv},
        {"attention.key_length", &core::ModelGeometry::head_dim},
        {"rope.dimension_count", &core::ModelGeometry::n_rot},
        {"attention.indexer.head_count", &core::ModelGeometry::idx_q_heads},
        {"attention.indexer.key_length", &core::ModelGeometry::idx_key_dim},
        {"attention.compress_ratios", &core::ModelGeometry::idx_block},
        {"attention.indexer.top_k", &core::ModelGeometry::idx_top_k},
        {"hyper_connection.count", &core::ModelGeometry::hc},
        {"hyper_connection.low_rank", &core::ModelGeometry::hc_lr},
        {"expert_feed_forward_length", &core::ModelGeometry::n_ff},
    };
    for (const Pin& pin : pins)
        if (g.*pin.field != c.*pin.field)
            return std::string("qwen4exp.") + pin.key + " = " + std::to_string(g.*pin.field) +
                   ", the kernels are compiled for " + std::to_string(c.*pin.field);
    // one constant in the norm kernels; the files carry it as an f32, so compare at f32 precision
    if (std::abs(g.rms_eps - c.rms_eps) > 1e-6 * c.rms_eps) {
        char buf[160];
        std::snprintf(buf, sizeof buf, "qwen4exp.attention.layer_norm_rms_epsilon = %g, the kernels are compiled for %g",
                      g.rms_eps, c.rms_eps);
        return buf;
    }
    return {};
}

/// Require the metadata keys Muse Glimmer's geometry is read from (dense 52-layer hybrid sliding/full attention).
inline std::string check_architecture_muse_glimmer(const GgufFile& g) {
    static const char* const scalar_keys[] = {
        "muse-glimmer.block_count", "muse-glimmer.embedding_length", "muse-glimmer.feed_forward_length",
        "muse-glimmer.attention.head_count", "muse-glimmer.attention.head_count_kv",
        "muse-glimmer.attention.key_length", "muse-glimmer.attention.value_length",
        "muse-glimmer.attention.layer_norm_rms_epsilon",
        "muse-glimmer.attention.sliding_window", "muse-glimmer.logit_scale",
    };
    for (const char* k : scalar_keys) {
        const MetaValue* v = g.get(k);
        if (!v) return std::string("missing ") + k;
        if (!v->is_num()) return std::string(k) + " is not a number";
    }
    if ((int64_t) g.get("muse-glimmer.block_count")->u <= 0) return "muse-glimmer.block_count must be positive";
    if ((int64_t) g.get("muse-glimmer.attention.sliding_window")->u <= 0)
        return "muse-glimmer.attention.sliding_window must be positive";
    return {};
}

/// The architecture guard: "" when the engine can read the model whose metadata shard is `f`.  Qwen3.8-Flash-Next
/// (qwen4exp) is read and checked against the shape the kernels are compiled for; Qwen3.6-35B-A3B (qwen35moe) and
/// hy4-flash (hy_v4_flash) must carry every key their own geometry is read from.
inline std::string check_architecture(const GgufFile& f) {
    const MetaValue* arch = f.get("general.architecture");
    if (!arch) return "missing general.architecture";
    const ModelFamily family = model_family_from_arch(arch->s);
    if (family == ModelFamily::Qwen35Moe) return check_architecture_qwen35moe(f);
    if (family == ModelFamily::Hy4Flash) return check_architecture_hy4_flash(f);
    if (family == ModelFamily::MuseGlimmer) return check_architecture_muse_glimmer(f);
    core::ModelGeometry g;   // anything else is refused by name by read_geometry
    std::string err = read_geometry(f, g);
    if (err.empty()) err = geometry_unsupported(g);
    return err;
}

/// The engine's guard: `check_architecture`, then a family this engine has a path for.  A recognised family
/// it does not run yet (Qwen3.6 on SYCL) is refused with a message that says so.
inline std::string check_engine_architecture(const GgufFile& g) {
    std::string err = check_architecture(g);
    if (!err.empty()) return err;
    return model_family_not_supported(model_family(g));
}

} // namespace strata

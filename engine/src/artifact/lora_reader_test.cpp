// engine/src/artifact/lora_reader_test.cpp - the artifact reader's load-time LoRA fold, dumped for
// comparison against the offline fold.
//
//   lora_reader_test BASE.gguf ADAPTER.gguf DUMP   open both with GgufFile, fold through
//                                                  GgufFile::apply_lora, dump every tensor
//   lora_reader_test --dump BASE.gguf DUMP         dump without folding - the byte-identity probe
//                                                  for "no apply_lora call changes the reader"
//   lora_reader_test --lora BASE.gguf ADAPTER.gguf DUMP
//                                                  register the adapter (the --lora flag's door),
//                                                  open BASE, dump - must equal the eager dump
//   lora_reader_test --spans BASE.gguf [ADAPTER.gguf]
//                                                  native_dense's directory checks (sorted offsets,
//                                                  no duplicates, every tensor's block-geometry
//                                                  bytes inside its gap and the payload) over the
//                                                  opened directory - with an adapter, over the
//                                                  re-laid-out one
//   lora_reader_test --twice BASE.gguf ADAPTER.gguf
//                                                  the double-apply guard: eager+eager and
//                                                  registered+explicit, the second apply_lora of
//                                                  each must be refused
//
// Dump format: one manifest line per tensor ("name type ne0 ne1 ne2 ne3 nbytes"), a "--" line,
// then the raw payload bytes of every tensor in manifest order.  The Python side (lora_normal.py)
// compares the folded bytes against the offline fold (lora_gguf_patch --normal) on the same base
// and adapter: exact for F32 targets, Q8_0 rounding tolerance otherwise.
//
// Built by engine/tests/split/run_lora_cpu.sh; errors go to stderr, exit code 1, undiluted.
#include "strata/artifact/gguf_reader.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace {

void dump(const strata::GgufFile& g, const char* path) {
    std::string manifest;
    for (const strata::TensorInfo& t : g.tensors()) {
        const uint64_t nbytes = strata::tensor_payload_bytes(t);
        if (nbytes == 0) throw std::runtime_error("lora_reader_test: no payload size for " + t.name);
        manifest += t.name + " " + std::to_string(t.type);
        for (int d = 0; d < 4; ++d)
            manifest += " " + std::to_string(d < t.shape.size() ? t.shape[d] : 1);
        manifest += " " + std::to_string(nbytes) + "\n";
    }
    FILE* f = std::fopen(path, "wb");
    if (!f) throw std::runtime_error(std::string("lora_reader_test: cannot write ") + path);
    std::fwrite(manifest.data(), 1, manifest.size(), f);
    std::fputs("--\n", f);
    for (const strata::TensorInfo& t : g.tensors()) {
        const uint64_t nbytes = strata::tensor_payload_bytes(t);
        const uint8_t* p = g.tensor_data(t);
        if (std::fwrite(p, 1, nbytes, f) != nbytes) {
            std::fclose(f);
            throw std::runtime_error("lora_reader_test: short write for " + t.name);
        }
    }
    std::fclose(f);
}

// native_dense.cpp's directory checks, verbatim in logic: the collected offsets are strictly
// increasing, and every tensor's block-geometry bytes fit its gap to the next tensor and the
// payload (file_size() - data_start()).  A re-laid-out directory must pass with its folded
// geometry; this is the CPU level of the engine's first span check.
void spans(const strata::GgufFile& g) {
    std::vector<uint64_t> offsets;
    for (const strata::TensorInfo& t : g.tensors()) offsets.push_back(t.offset);
    std::sort(offsets.begin(), offsets.end());
    if (std::adjacent_find(offsets.begin(), offsets.end()) != offsets.end())
        throw std::runtime_error("lora_reader_test: native dense: tensor payload offsets overlap");
    const uint64_t payload = g.file_size() - g.data_start();
    for (const strata::TensorInfo& t : g.tensors()) {
        if (t.shape.empty()) throw std::runtime_error("lora_reader_test: native dense: invalid block geometry " + t.name);
        int block_elements = 0, block_bytes = 0;
        if (!strata::block_geometry(t.type, block_elements, block_bytes))
            throw std::runtime_error("lora_reader_test: native dense: invalid block geometry " + t.name);
        uint64_t elements = 1;
        for (uint64_t d : t.shape) {
            if (d == 0) throw std::runtime_error("lora_reader_test: native dense: invalid block geometry " + t.name);
            if (elements > (std::numeric_limits<uint64_t>::max)() / d)
                throw std::runtime_error("lora_reader_test: native dense: tensor byte count overflow " + t.name);
            elements *= d;
        }
        if (elements % (uint64_t) block_elements)
            throw std::runtime_error("lora_reader_test: native dense: invalid block geometry " + t.name);
        const uint64_t bytes = elements / (uint64_t) block_elements * (uint64_t) block_bytes;
        if (t.offset > payload || bytes > payload - t.offset)
            throw std::runtime_error("lora_reader_test: native dense: truncated payload " + t.name);
        const auto next = std::upper_bound(offsets.begin(), offsets.end(), t.offset);
        if (next != offsets.end() && bytes > *next - t.offset)
            throw std::runtime_error("lora_reader_test: native dense: overlapping payload " + t.name);
    }
    std::printf("spans: OK (%zu tensors, payload %llu bytes)\n", g.tensors().size(),
                (unsigned long long) payload);
}

}  // namespace

int main(int argc, char** argv) {
    try {
        if (argc == 4 && std::strcmp(argv[1], "--dump") == 0) {
            const strata::GgufFile g(argv[2]);
            dump(g, argv[3]);
            return 0;
        }
        if (argc == 5 && std::strcmp(argv[1], "--lora") == 0) {
            strata::GgufFile::set_lora_adapter(argv[2]);
            const strata::GgufFile base(argv[3]);
            std::fprintf(stderr, "lora_reader_test: fold count %llu\n",
                         (unsigned long long) strata::lora_fold_count());
            dump(base, argv[4]);
            return 0;
        }
        if ((argc == 3 || argc == 4) && std::strcmp(argv[1], "--spans") == 0) {
            if (argc == 4) strata::GgufFile::set_lora_adapter(argv[3]);
            const strata::GgufFile g(argv[2]);
            spans(g);
            return 0;
        }
        if (argc == 4 && std::strcmp(argv[1], "--twice") == 0) {
            // The eager door, twice: the second apply_lora must be refused.
            strata::GgufFile base(argv[2]);
            const strata::GgufFile adapter(argv[3]);
            const int n = base.apply_lora(adapter);
            bool refused = false;
            std::string msg;
            try {
                base.apply_lora(adapter);
            } catch (const std::exception& e) {
                refused = true;
                msg = e.what();
            }
            if (!refused) {
                std::fprintf(stderr, "lora_reader_test: the second apply_lora went through (no guard)\n");
                return 1;
            }
            std::fprintf(stderr, "lora_reader_test: eager+eager: first folded %d, second refused: %s\n", n,
                         msg.c_str());
            // The registered door plus an explicit apply_lora: also refused (the fold map is full).
            strata::GgufFile::set_lora_adapter(argv[3]);
            strata::GgufFile base2(argv[2]);
            refused = false;
            try {
                base2.apply_lora(adapter);
            } catch (const std::exception& e) {
                refused = true;
            }
            if (!refused) {
                std::fprintf(stderr, "lora_reader_test: registered + explicit apply_lora went through (no guard)\n");
                return 1;
            }
            std::fprintf(stderr, "lora_reader_test: registered+explicit: refused\n");
            return 0;
        }
        if (argc == 4) {
            strata::GgufFile base(argv[1]);
            const strata::GgufFile adapter(argv[2]);
            const int n = base.apply_lora(adapter);
            std::fprintf(stderr, "lora_reader_test: folded %d\n", n);
            dump(base, argv[3]);
            return 0;
        }
        std::fprintf(stderr,
                     "usage: %s BASE.gguf ADAPTER.gguf DUMP | --dump BASE.gguf DUMP | --lora BASE.gguf ADAPTER.gguf DUMP\n"
                     "       %s --spans BASE.gguf [ADAPTER.gguf] | %s --twice BASE.gguf ADAPTER.gguf\n",
                     argv[0], argv[0], argv[0]);
        return 2;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "lora_reader_test: %s\n", e.what());
        return 1;
    }
}

// engine/src/artifact/lora_reader_test.cpp - the artifact reader's load-time LoRA fold, dumped for
// comparison against the offline fold.
//
//   lora_reader_test BASE.gguf ADAPTER.gguf DUMP   open both with GgufFile, fold through
//                                                  GgufFile::apply_lora, dump every tensor
//   lora_reader_test --dump BASE.gguf DUMP         dump without folding - the byte-identity probe
//                                                  for "no apply_lora call changes the reader"
//
// Dump format: one manifest line per tensor ("name type ne0 ne1 ne2 ne3 nbytes"), a "--" line,
// then the raw payload bytes of every tensor in manifest order.  The Python side (lora_normal.py)
// compares the folded bytes against the offline fold (lora_gguf_patch --normal) on the same base
// and adapter: exact for F32 targets, Q8_0 rounding tolerance otherwise.
//
// Built by engine/tests/split/run_lora_cpu.sh; errors go to stderr, exit code 1, undiluted.
#include "strata/artifact/gguf_reader.hpp"

#include <cstdio>
#include <cstring>
#include <string>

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

}  // namespace

int main(int argc, char** argv) {
    try {
        if (argc == 4 && std::strcmp(argv[1], "--dump") == 0) {
            const strata::GgufFile g(argv[2]);
            dump(g, argv[3]);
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
        std::fprintf(stderr, "usage: %s BASE.gguf ADAPTER.gguf DUMP | --dump BASE.gguf DUMP\n", argv[0]);
        return 2;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "lora_reader_test: %s\n", e.what());
        return 1;
    }
}

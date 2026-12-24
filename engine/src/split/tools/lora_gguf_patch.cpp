// LoRA-at-load patch tool for native Strata models (Spike B, 23.11.2026): reads a native GGUF (or the first
// shard of a "-0000N-of-0000M" set), folds a llama.cpp GGUF LoRA adapter into the dense tensors with
// Gguf::apply_lora, and writes the result as one GGUF file the engine serves with --native. The routed experts
// are untouched (apply_lora refuses adapters that name them).
//
//   lora_gguf_patch NATIVE_FIRST_SHARD ADAPTER.gguf OUT.gguf [MODEL_NAME]
// an optional MODEL_NAME becomes the written file's general.name: a dream version names itself
// (e.g. "<base>-night-3") so the engine's model-name check separates it from the base model.
#include "gguf.hpp"

#include <cstdio>
#include <filesystem>
#include <stdexcept>
#include <string>

int main(int argc, char** argv) {
    const bool normal = argc > 1 && std::string(argv[1]) == "--normal";
    if (normal) { --argc; ++argv; }
    if (argc < 4 || argc > 5) { std::fprintf(stderr, "usage: lora_gguf_patch [--normal] NATIVE_FIRST_SHARD ADAPTER.gguf OUT.gguf [MODEL_NAME]\n"); return 2; }
    try {
        if (std::filesystem::symlink_status(argv[3]).type() != std::filesystem::file_type::not_found)
            throw std::runtime_error("output already exists (will not overwrite): " + std::string(argv[3]));
        fnx::Gguf base(argv[1], true);
        std::fprintf(stderr, "lora_gguf_patch: base has %zu tensors; preserving untouched original bytes\n",
                     base.tensors().size());
        fnx::Gguf ad(argv[2], true);
        const int folded = base.apply_lora(ad, normal);
        std::fprintf(stderr, "lora_gguf_patch: folded %d tensors\n", folded);
        if (argc > 4) {
            base.set_str("general.name", argv[4]);
            std::fprintf(stderr, "lora_gguf_patch: general.name = %s\n", argv[4]);
        }
        const int written = base.write_gguf(argv[3]);
        std::printf("wrote %d tensors to %s\n", written, argv[3]);
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "lora_gguf_patch: %s\n", e.what());
        return 1;
    }
}

// CPU-only check using the ordinary engine's own multi-shard reader and layout table.
#include "strata/artifact/gguf_reader.hpp"
#include "strata/core/family_layout.hpp"
#include <cstdio>
#include <cstring>
int main(int argc, char** argv) {
    if (argc < 2 || argc > 3 || (argc == 3 && std::strcmp(argv[2], "--layout"))) {
        std::fprintf(stderr, "usage: lora_native_check MODEL.gguf [--layout]\n"); return 2;
    }
    try {
        auto model = strata::GgufModel::open(argv[1]);
        size_t n = 0;
        for (size_t s = 0; s < model.size(); ++s) for (const auto& t : model.shard(s).tensors()) {
            if (!model.in_bounds(t, s)) throw std::runtime_error("unknown size or out-of-bounds tensor: " + t.name);
            ++n;
        }
        if (argc == 3) {
            strata::core::ModelGeometry g;
            int64_t k = 0;
            std::string err;
            if (!strata::core::geometry_from_gguf(model.meta(), g, k, err) ||
                !strata::core::check_gguf_layout(model, g, err)) throw std::runtime_error(err);
        }
        std::printf("native reader: OK (%zu tensors, %zu shards%s)\n", n, model.size(), argc == 3 ? ", family layout checked" : "");
        return 0;
    } catch (const std::exception& e) { std::fprintf(stderr, "%s\n", e.what()); return 1; }
}

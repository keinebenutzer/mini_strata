// lora_check BASE.gguf ADAPTER.gguf|- OUT_DIR [name ...]: fold the llama.cpp adapter into the base model with the
// engine's own loader (Gguf::apply_lora), then write every folded tensor's values as float32 to OUT_DIR/<name>.f32
// and print "name type_after nbytes". tests/split/lora_synth.py compares those bytes with its own numpy fold of
// the same files: the C++ and the Python path must agree bit for bit. CPU only.
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "../src/gguf.hpp"
#include "../src/tensor_convert.hpp"

int main(int argc, char** argv) {
    if (argc < 4) {
        std::fprintf(stderr, "usage: lora_check BASE.gguf ADAPTER.gguf|- OUT_DIR [name ...] (use - with explicit names to inspect unfused weights)\n");
        return 2;
    }
    try {
        // Use the ordinary engine loader so the diagnostic reflects the actual inference weights.
        fnx::Gguf base(argv[1]);
        std::vector<std::string> names;
        for (int i = 4; i < argc; ++i) names.push_back(argv[i]);
        if (std::string(argv[2]) == "-") {
            if (names.empty()) throw std::runtime_error("unfused inspection requires explicit tensor names");
            std::printf("no adapter applied; inspecting engine-loaded weights\n");
        } else {
            fnx::Gguf ad(argv[2], true);
            const int n = base.apply_lora(ad);
            std::printf("folded %d tensors\n", n);
            if (names.empty())
                for (const auto& kv : ad.tensors())
                    if (kv.first.size() > 7 && kv.first.compare(kv.first.size() - 7, 7, ".lora_a") == 0)
                        names.push_back(kv.first.substr(0, kv.first.size() - 7));
        }
        for (const std::string& nm : names) {
            const fnx::Tensor& t = base.t(nm);
            size_t cnt = 1;
            for (int d = 0; d < 4; ++d) cnt *= (size_t) t.ne[d];
            std::vector<float> f(cnt);
            fnx::conv::dequantize(t.type, t.data, cnt, f.data());
            if (nm.empty() || nm.find_first_of("/\\:") != std::string::npos || nm == "." || nm == "..")
                throw std::runtime_error("unsafe tensor dump name: " + nm);
            const std::string path = std::string(argv[3]) + "/" + nm + ".f32";
            FILE* fp = std::fopen(path.c_str(), "wbx");
            if (!fp) throw std::runtime_error("cannot create new dump " + path);
            const bool wrote = std::fwrite(f.data(), 4, cnt, fp) == cnt;
            const bool closed = std::fclose(fp) == 0;
            if (!wrote || !closed) {
                std::remove(path.c_str());
                throw std::runtime_error("cannot finish dump " + path);
            }
            std::printf("%s %u %zu\n", nm.c_str(), t.type, t.nbytes);
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "lora_check: %s\n", e.what());
        return 1;
    }
    return 0;
}

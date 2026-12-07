#include "mcp5_ref.hpp"
#include "mcp5_run.hpp"
#include "mcp5_server.hpp"
#include <chrono>
#include <fstream>
#include <iostream>
#include <sstream>
#include <iomanip>

namespace mcp = strata::minicpm5;
namespace {
using Clock = std::chrono::steady_clock;
void usage() {
    std::cerr << "Native MiniCPM5 b2 CPU/CUDA with anchor-first DSpark (token-ID CLI)\n"
              << "  strata-minicpm5 --serve --native MODEL.gguf [run options, without --tokens/--gen]\n"
              << "  strata-minicpm5 info MODEL.gguf\n"
              << "  strata-minicpm5 dump MODEL-OR-DRAFT.gguf\n"
              << "  strata-minicpm5 draft-info MAIN.gguf DRAFT.gguf\n"
              << "  strata-minicpm5 run MODEL.gguf --tokens ID,ID,... [--gen N] [--ctx N] [--threads N] [--logits-out FILE]\n"
              << "    [--backend reference|cpu|cpu-fast|cuda] [--draft FILE] [--draft-max 1..7] [--draft-p-min 0..1]\n"
              << "    [--prefill-batch 1..8] [--kv f32|f16|q4_0] [--expert-cache-mib N] [--vram-headroom-mib N]\n"
              << "    [--gpu-device N] [--cpu-fast 0|1] [--mmvq 0|1] [--perf 0|1] [--expert-workers N] [--warp-gemv 0|1] [--kquant-gemv 0|1] [--stage4 0|1] [--stage5 0|1] [--native-experts 0|1] [--stage5-graph 0|1] [--cpu-x4 -1|0|1] [--trace-draft 0|1]\n"
              << "    [--stage9-verify serial|audit|batch] [--stage9-prefix-reuse 0|1]\n"
              << "    [--stage7-tc-min-rows 0..8] [--stage7-gpu-greedy 0|1] [--stage7-cache-frequency 0|1]\n"
              << "    [--stage8-attn-tile 0|128|256|512]\n";
}
int parse_int(const std::string& value, int lo, int hi) {
    size_t n = 0;
    const int v = std::stoi(value, &n);
    mcp::require(n == value.size() && v >= lo && v <= hi, "invalid argument: " + value);
    return v;
}
std::vector<int> parse_tokens(const std::string& s) {
    std::vector<int> tokens;
    std::istringstream input(s);
    std::string v;
    while (std::getline(input, v, ',')) tokens.push_back(parse_int(v, 0, 1999999));
    mcp::require(!tokens.empty() && s.back() != ',', "expected comma-separated token ids");
    return tokens;
}
void print_info(const mcp::Model& model) {
    const auto& g = model.g;
    uint64_t bytes = 0, expert_bytes = 0;
    for (size_t s = 0; s < model.file.size(); ++s) for (const auto& t : model.file.shard(s).tensors()) {
        const auto n = strata::tensor_payload_bytes(t);
        bytes += n;
        if (t.name.find("_exps.weight") != std::string::npos) expert_bytes += n;
    }
    std::cout << "arch=minicpm5_moe reference=1 layers=" << g.layers << " hidden=" << g.hidden << " vocab=" << g.vocab
              << " q_heads=" << g.heads << " kv_heads=" << g.kv_heads << " head_dim=" << g.head_dim << " dense_layers=" << g.dense_layers
              << " experts=" << g.experts << " topk=" << g.topk << " shared=" << g.shared << " context=" << g.ctx << '\n'
              << "rope_dim=" << g.rotary << " rope_theta=" << g.theta << " rope_factor=" << g.rope_factor << " rms_eps=" << g.eps
              << " route_norm=" << g.route_norm << " route_scale=" << g.route_scale << '\n'
              << "tensor_payload_mib=" << bytes/1048576.0 << " routed_expert_mib=" << expert_bytes/1048576.0 << '\n'
              << "eos=";
    for (int id : model.eos) std::cout << id << ',';
    std::cout << "\nweights: metadata, required tensor shapes, quantization and mapped bounds OK\n";
}
void dump(const std::string& path) {
    auto f = strata::GgufModel::open(path);
    std::cout << std::setprecision(10);
    for (const auto& [key, val] : f.meta().metadata()) {
        std::cout << key << " = ";
        if (val.type == strata::MetaType::STRING) {
            if (key.find("tokenizer.chat_template") == 0) std::cout << "[string length " << val.s.size() << ']';
            else std::cout << std::quoted(val.s);
        } else if (val.type == strata::MetaType::ARRAY) {
            std::cout << "[count=" << val.count;
            if (val.elem != strata::MetaType::STRING && val.elem != strata::MetaType::ARRAY && val.count <= 64) {
                std::cout << ", values=";
                for (const auto& i : val.items) std::cout << i.num() << ',';
            }
            std::cout << ']';
        } else std::cout << val.num();
        std::cout << '\n';
    }
    for (size_t s = 0; s < f.size(); ++s) for (const auto& t : f.shard(s).tensors()) {
        std::cout << "tensor " << t.name << " type=" << t.type_name() << '(' << t.type << ") shape=";
        for (auto d : t.shape) std::cout << d << ',';
        std::cout << " bytes=" << strata::tensor_payload_bytes(t) << " bounds=" << f.in_bounds(t, s) << '\n';
    }
}
void top_logits(const mcp::Vec& logits) {
    std::vector<size_t> ids(logits.size());
    std::iota(ids.begin(), ids.end(), 0);
    const size_t n = std::min<size_t>(10, ids.size());
    std::partial_sort(ids.begin(), ids.begin() + n, ids.end(), [&](size_t a, size_t b) {
        return logits[a] == logits[b] ? a < b : logits[a] > logits[b];
    });
    std::cout << "TOP";
    for (size_t i = 0; i < n; ++i) std::cout << ' ' << ids[i] << ':' << std::setprecision(8) << logits[ids[i]];
    std::cout << '\n';
}
}
int main(int argc, char** argv) {
    if (argc == 2 && std::string(argv[1]) == "--version") {
        std::cout << "strata-minicpm b2 (native MiniCPM5)\n";
        return 0;
    }
    if (argc == 2 && (std::string(argv[1]) == "--help" || std::string(argv[1]) == "-h")) {
        usage(); return 0;
    }
    if (argc < 3) { usage(); return 2; }
    try {
        const bool serve=std::string(argv[1])=="--serve" || std::string(argv[1])=="serve";
        int first_option=3;
        std::string command=argv[1],path=argv[2];
        if(serve && (path=="--native"||path=="--model")) {
            mcp::require(argc>=4,"--serve --native requires a model path");
            path=argv[3];first_option=4;
        }
        if (command == "dump") { mcp::require(argc == 3, "unexpected dump arguments"); dump(path); return 0; }
        if (command == "info") { mcp::require(argc == 3, "unexpected info arguments"); mcp::Model m(path); print_info(m); return 0; }
        if (command == "draft-info") { mcp::require(argc==4,"draft-info requires MAIN and DRAFT");mcp::Model m(path);mcp::DraftModel d(argv[3],m);mcp::print_draft_info(d);return 0; }
        if (command != "run" && !serve) { usage(); return 2; }
        int gen = 1, ctx = 128, threads = 8;
        std::vector<int> tokens;
        std::string logits_path,draft_path,backend;
        int draft_max=2,pp_batch=1;float draft_p_min=0;bool trace=false;
        mcp::CudaOptions options;bool gpu_option=false;
        for (int i = first_option; i < argc; ++i) {
            const std::string key = argv[i];
            mcp::require(i+1 < argc, "missing value for " + key);
            const std::string value = argv[++i];
            if (key == "--tokens") tokens = parse_tokens(value);
            else if (key == "--gen") gen = parse_int(value, 0, 1048576);
            else if (key == "--ctx" || key == "--max-context") ctx = parse_int(value, 1, 1048576);
            else if (key == "--threads") threads = parse_int(value, 1, 256);
            else if (key == "--logits-out") logits_path = value;
            else if (key == "--backend") backend=value;
            else if (key == "--draft") draft_path=value;
            else if (key == "--draft-max") draft_max=parse_int(value,1,7);
            else if (key == "--draft-p-min") {size_t n=0;draft_p_min=std::stof(value,&n);mcp::require(n==value.size()&&std::isfinite(draft_p_min)&&draft_p_min>=0&&draft_p_min<=1,"invalid draft probability");}
            else if (key == "--trace-draft") trace=parse_int(value,0,1)!=0;
            else if (key == "--prefill-batch") pp_batch=parse_int(value,1,8);
            else if (key == "--kv") {options.kv=value;gpu_option=true;}
            else if (key == "--expert-cache-mib") {options.expert_mib=parse_int(value,0,1048576);gpu_option=true;}
            else if (key == "--vram-headroom-mib") {options.headroom_mib=parse_int(value,0,1048576);gpu_option=true;}
            else if (key == "--gpu-device") {options.device=parse_int(value,0,63);gpu_option=true;}
            else if (key == "--cpu-fast") {options.fast_cpu=parse_int(value,0,1)!=0;gpu_option=true;}
            else if (key == "--mmvq") {options.mmvq=parse_int(value,0,1)!=0;gpu_option=true;}
            else if (key == "--perf") {options.perf=parse_int(value,0,1)!=0;gpu_option=true;}
            else if (key == "--expert-workers") {options.expert_workers=parse_int(value,0,256);gpu_option=true;}
            else if (key == "--warp-gemv") {options.warp_gemv=parse_int(value,0,1)!=0;gpu_option=true;}
            else if (key == "--kquant-gemv") {options.kquant_gemv=parse_int(value,0,1)!=0;gpu_option=true;}
            else if (key == "--stage4") {options.stage4=parse_int(value,0,1)!=0;gpu_option=true;}
            else if (key == "--stage5") {options.stage5=parse_int(value,0,1)!=0;gpu_option=true;}
            else if (key == "--native-experts") {options.native_experts=parse_int(value,0,1)!=0;gpu_option=true;}
            else if (key == "--stage5-graph") {options.stage5_graph=parse_int(value,0,1)!=0;gpu_option=true;}
            else if (key == "--stage7-tc-min-rows") {options.tc_min_rows=parse_int(value,0,8);gpu_option=true;}
            else if (key == "--stage7-gpu-greedy") {options.greedy_gpu=parse_int(value,0,1)!=0;gpu_option=true;}
            else if (key == "--stage7-cache-frequency") {options.cache_frequency=parse_int(value,0,1)!=0;gpu_option=true;}
            else if (key == "--stage8-attn-tile") {
                options.attention_tile=parse_int(value,0,512);
                mcp::require(options.attention_tile==0||options.attention_tile==128||options.attention_tile==256||options.attention_tile==512,"invalid Stage 8 attention tile");gpu_option=true;
            }
            else if (key == "--stage9-verify") {options.verify_mode=value;mcp::require(value=="serial"||value=="audit"||value=="batch","invalid verification mode");}
            else if (key == "--stage9-prefix-reuse") {options.prefix_reuse=parse_int(value,0,1)!=0;}
            else if (key == "--cpu-x4") {options.cpu_x4=parse_int(value,-1,1);gpu_option=true;}
            else throw std::runtime_error("unknown argument: " + key);
        }
        if(!serve) mcp::require(!tokens.empty() && tokens.size() + static_cast<size_t>(gen) <= static_cast<size_t>(ctx), "prompt + generation must fit context");
        else mcp::require(tokens.empty()&&logits_path.empty(),"--serve takes token IDs from stdin, not --tokens or --logits-out");
        mcp::Model m(path);
        if(!serve) print_info(m);
        mcp::require(ctx<=m.g.ctx,"requested context exceeds model context");
        std::unique_ptr<mcp::DraftModel> draft;
        if(!draft_path.empty()){draft=std::make_unique<mcp::DraftModel>(draft_path,m);if(!serve)mcp::print_draft_info(*draft);
            mcp::require(ctx<=draft->g.ctx&&draft_max<=draft->block,"draft context or block size exceeded");
            mcp::require(draft_p_min==0||draft->conf.present(),"draft confidence head required");}
        if(backend.empty())backend=serve||draft||pp_batch>1?"cpu":"reference";
        mcp::require(!gpu_option||backend=="cuda","CUDA options require --backend cuda");
        if(serve)return mcp::serve_native(m,draft.get(),ctx,threads,backend,pp_batch,draft_max,draft_p_min,trace,options);
        if(backend!="reference")return mcp::run_batched(m,draft.get(),tokens,gen,ctx,threads,backend,pp_batch,draft_max,draft_p_min,trace,logits_path,options);
        mcp::require(!draft&&pp_batch==1,"reference backend has no draft or batched prefill");
        std::unique_ptr<mcp::Matvec> mv;
        if (!mv) mv = std::make_unique<mcp::Matvec>(threads);
        std::cout << "backend=" << mv->name() << " threads=" << threads << " ctx=" << ctx << '\n';
        mcp::Session session(m, *mv, ctx);
        const auto start = Clock::now();
        mcp::Vec logits;
        for (size_t i = 0; i < tokens.size(); ++i) {
            logits = session.forward(tokens[i], i+1 == tokens.size());
            std::cerr << "prefill " << i+1 << '/' << tokens.size() << '\n';
        }
        const auto prefilled = Clock::now();
        top_logits(logits);
        if (!logits_path.empty()) {
            // File is intentionally only the final prompt position's raw float32 logits.
            std::ifstream existing(logits_path, std::ios::binary);
            mcp::require(!existing.good(), "refusing to overwrite logits file");
            std::ofstream out(logits_path, std::ios::binary);
            mcp::require(out.good(), "cannot open logits file");
            out.write(reinterpret_cast<const char*>(logits.data()), static_cast<std::streamsize>(logits.size()*sizeof(float)));
            mcp::require(out.good(), "cannot write logits file");
        }
        int generated = 0, forwarded = 0;
        const auto decode_start = Clock::now();
        for (int i = 0; i < gen; ++i) {
            const int id = static_cast<int>(std::max_element(logits.begin(), logits.end()) - logits.begin());
            std::cout << "TOKEN " << id << '\n' << std::flush;
            ++generated;
            if (m.is_eos(id)) break;
            if (i+1 < gen) { logits = session.forward(id); ++forwarded; }
        }
        const double pp = std::chrono::duration<double>(prefilled-start).count();
        const double tg = std::chrono::duration<double>(Clock::now()-decode_start).count();
        std::cerr << "prefill_tokens=" << tokens.size() << " prefill_seconds=" << pp << " prefill_tps=" << tokens.size()/pp
                  << " generated=" << generated << " decode_forward_calls=" << forwarded << " decode_seconds=" << tg
                  << " decode_forward_tps=" << (tg > 0 ? forwarded/tg : 0) << '\n';
        return 0;
    } catch (const std::exception& e) { std::cerr << "ERROR: " << e.what() << '\n'; return 1; }
}

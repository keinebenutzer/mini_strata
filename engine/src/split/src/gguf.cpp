#include "gguf.hpp"

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <malloc.h>
#include <io.h>
#include <fcntl.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

#if defined(_MSC_VER) && !defined(__clang__)
// MSVC has no __builtin_mul_overflow/__builtin_add_overflow (the checked arithmetic
// below; every call site is uint64_t). Same value and same overflow verdict as the
// GCC/clang builtins for the unsigned type.
inline bool __builtin_mul_overflow(uint64_t a, uint64_t b, uint64_t* r) {
    *r = a * b;
    return a != 0 && *r / a != b;
}
inline bool __builtin_add_overflow(uint64_t a, uint64_t b, uint64_t* r) {
    *r = a + b;
    return *r < a;
}
#endif

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <exception>
#include <mutex>
#include <thread>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <filesystem>
#include <limits>
#include <regex>
#include <stdexcept>

#include "tensor_convert.hpp"
// The shared LoRA fold (both engine doors). Relative path on purpose: split_convert_dump compiles this
// file without engine/include on its include path; every other consumer resolves the same header as
// "strata/artifact/lora_fold.hpp" via -I engine/include.
#include "../../../include/strata/artifact/lora_fold.hpp"

namespace fnx {

TypeInfo type_info(uint32_t t) {
    switch (t) {
        case T_F32: return {1, 4};
        case T_F16: return {1, 2};
        case T_BF16: return {1, 2};
        case T_Q4_0: return {32, 18};
        case T_Q4_1: return {32, 20};
        case T_Q5_0: return {32, 22};
        case T_Q5_1: return {32, 24};
        case T_Q8_0: return {32, 34};
        case T_Q8_1: return {32, 36};
        case T_Q2_K: return {256, 84};
        case T_Q3_K: return {256, 110};
        case T_Q4_K: return {256, 144};
        case T_Q5_K: return {256, 176};
        case T_Q6_K: return {256, 210};
        case T_IQ4_NL: return {32, 18};
        case T_IQ3_XXS: return {256, 98};
        case T_IQ3_S: return {256, 110};
        case T_IQ2_S: return {256, 82};
        case T_IQ4_XS: return {256, 136};
        case T_Q2_0: return {64, 18};
    }
    throw std::runtime_error("gguf: unknown ggml type " + std::to_string(t));
}

size_t Tensor::row_bytes() const {
    const TypeInfo ti = type_info(type);
    return (size_t) (ne[0] / ti.block) * ti.bytes;
}

namespace {
struct Cur {
    const uint8_t* p;
    const uint8_t* end;
    template <typename T> T get() {
        if (sizeof(T) > (size_t) (end - p)) throw std::runtime_error("gguf: truncated header");
        T v;
        std::memcpy(&v, p, sizeof(T));
        p += sizeof(T);
        return v;
    }
    void skip(uint64_t n) {
        if (n > (uint64_t) (end - p)) throw std::runtime_error("gguf: truncated value");
        p += n;
    }
    void skip_str() { skip(get<uint64_t>()); }
    std::string str() {
        const uint64_t n = get<uint64_t>();
        if (n > (uint64_t) (end - p)) throw std::runtime_error("gguf: truncated string");
        std::string s((const char*) p, n);
        p += n;
        return s;
    }
};

int scalar_size(uint32_t t) {
    switch (t) {
        case 0: case 1: case 7: return 1;
        case 2: case 3: return 2;
        case 4: case 5: case 6: return 4;
        case 10: case 11: case 12: return 8;
    }
    return -1;
}

int64_t read_int(Cur& c, uint32_t t) {
    switch (t) {
        case 0: return c.get<uint8_t>();
        case 1: return c.get<int8_t>();
        case 2: return c.get<uint16_t>();
        case 3: return c.get<int16_t>();
        case 4: return c.get<uint32_t>();
        case 5: return c.get<int32_t>();
        case 7: return c.get<uint8_t>();
        case 10: return (int64_t) c.get<uint64_t>();
        case 11: return c.get<int64_t>();
    }
    throw std::runtime_error("gguf: not an integer type");
}
}  // namespace

// Threads for the load-time conversion: STRATA_CONVERT_THREADS (1 = the single-threaded loop), else the machine's threads up to 8 (each holds one tensor as
// floats, 2 GB for the embedding table), never more than there are tensors to convert.
static int convert_threads(int jobs) {
    int n = 0;
    if (const char* v = std::getenv("STRATA_CONVERT_THREADS")) n = std::atoi(v);
    if (n <= 0) n = (int) std::min(8u, std::max(1u, std::thread::hardware_concurrency()));
    return std::max(1, std::min(n, jobs));
}

static bool is_mixed_type(uint32_t type) {
    return type == T_IQ2_S || type == T_IQ3_XXS || type == T_IQ3_S || type == T_Q2_0;
}

Gguf::Gguf(const std::string& first, bool for_export) : for_export_(for_export) {
    try {
        std::smatch m;
        static const std::regex split(R"((.*-)(\d{5})(-of-)(\d{5})(\.gguf)$)");
        if (std::regex_match(first, m, split)) {
            const int n = std::stoi(m[4]);
            if (n < 1 || std::stoi(m[2]) < 1 || std::stoi(m[2]) > n)
                throw std::runtime_error("gguf: invalid shard filename " + first);
            expected_shards_ = n;
            for (int i = 1; i <= n; ++i) {
                char num[12];
                std::snprintf(num, sizeof num, "%05d", i);
                load_shard(m[1].str() + num + m[3].str() + m[4].str() + m[5].str(), i == 1);
            }
        } else {
            load_shard(first, true);
        }
        if (for_export_) {
            if (expected_tensors_set_ && expected_tensors_ != tensors_.size())
                throw std::runtime_error("gguf: split.tensors.count does not match loaded tensors");
            for (const auto& kv : tensors_) iq_experts_ |= is_mixed_type(kv.second.type);
        } else {
            convert_small_tensors();
        }
    } catch (...) {
        close_maps();
        throw;
    }
}

// A file with routed experts in the IQ types or Strata's 2-bit type (the ISTA IQ3_S set) also keeps its dense matrices, routers,
// embeddings and projections in K-quants, IQ4_XS and BF16, which the engine does not read. Those are dequantized and written
// again as Q8_0 (F32 for the small ones), once, here; the routed experts are left as they are. A file without such experts
// (UD-Q4_K_XL, Q8_0) is not touched at all: the check below is the only difference for it.
void Gguf::convert_small_tensors() {
    bool mixed = false;
    for (const auto& kv : tensors_)
        mixed |= is_mixed_type(kv.second.type);
    iq_experts_ = mixed;
    if (!mixed) return;
    // #5800: every tensor is converted on its own (its own input, its own output vector), so the conversions run on several threads: one thread took 62 s of
    // a 122 s cold load of the ISTA IQ3_S set on a 12-core Xeon.  The jobs and their output slots are made in the map's order first, so owned_ holds
    // the same vectors in the same order as before and the bytes do not depend on the thread count.  STRATA_CONVERT_THREADS=1 is the old single-threaded loop.
    struct Job {
        Tensor* t;
        uint32_t want;   // the type to convert to
        bool repack;     // the routed Q2_0 -> Q4_0 repack instead (F32 is type 0: it cannot mark it)
        std::vector<uint8_t>* out;
    };
    std::vector<Job> jobs;
    for (auto& kv : tensors_) {
        Tensor& t = kv.second;
        if (t.type == T_Q2_0) {   // the routed down experts of some layers: the same values as Q4_0 blocks
            owned_.emplace_back();
            jobs.push_back({&t, 0, true, &owned_.back()});
            continue;
        }
        const uint32_t want = conv::wanted_type(t.name);
        if (want == 0xFFFFFFFFu || want == t.type) continue;
        owned_.emplace_back();
        jobs.push_back({&t, want, false, &owned_.back()});
    }
    const int n_threads = convert_threads((int) jobs.size());
    std::atomic<size_t> next{0};
    std::exception_ptr failed;
    std::mutex failed_mu;
    auto work = [&] {
        for (;;) {
            const size_t i = next.fetch_add(1);
            if (i >= jobs.size()) return;
            try {
                const Job& j = jobs[i];
                if (j.repack) conv::repack_q2_0_to_q4_0(*j.t, *j.out);
                else conv::convert(*j.t, j.want, *j.out);
            } catch (...) {
                std::lock_guard<std::mutex> lk(failed_mu);
                if (!failed) failed = std::current_exception();
                next.store(jobs.size());   // the others stop at their next tensor
                return;
            }
        }
    };
    if (n_threads <= 1) {
        work();
    } else {
        std::vector<std::thread> pool;
        for (int k = 0; k < n_threads; ++k) pool.emplace_back(work);
        for (std::thread& th : pool) th.join();
    }
    if (failed) std::rethrow_exception(failed);
    converted_ = (int) jobs.size();
    std::fprintf(stderr, "gguf: %d dense/small tensors converted to Q8_0/F32 at load (the file's routed experts keep their types)\n", converted_);
}

Gguf::~Gguf() { close_maps(); }

void Gguf::close_maps() noexcept {
    for (Map& mp : maps_) {
#ifdef _WIN32
        if (mp.base) UnmapViewOfFile(mp.base);
        if (mp.hmap) CloseHandle((HANDLE) mp.hmap);
        if (mp.hfile && mp.hfile != INVALID_HANDLE_VALUE) CloseHandle((HANDLE) mp.hfile);
#else
        if (mp.base) munmap(mp.base, mp.size);
        if (mp.fd >= 0) close(mp.fd);
#endif
    }
    maps_.clear();
}

void Gguf::load_shard(const std::string& path, bool meta) {
    Map mp;
    mp.path = path;
#ifdef _WIN32
    HANDLE hf = CreateFileA(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (hf == INVALID_HANDLE_VALUE) throw std::runtime_error("gguf: cannot open " + path);
    LARGE_INTEGER fsz{};
    if (!GetFileSizeEx(hf, &fsz) || fsz.QuadPart <= 0) {
        CloseHandle(hf);
        throw std::runtime_error("gguf: cannot stat " + path);
    }
    HANDLE hm = CreateFileMappingA(hf, nullptr, PAGE_READONLY, 0, 0, nullptr);
    if (!hm) {
        CloseHandle(hf);
        throw std::runtime_error("gguf: CreateFileMapping failed for " + path);
    }
    void* base = MapViewOfFile(hm, FILE_MAP_READ, 0, 0, 0);
    if (!base) {
        CloseHandle(hm);
        CloseHandle(hf);
        throw std::runtime_error("gguf: MapViewOfFile failed for " + path);
    }
    mp.hfile = (void*) hf;
    mp.hmap = (void*) hm;
    mp.size = (size_t) fsz.QuadPart;
    mp.base = base;
#else
    mp.fd = open(path.c_str(), O_RDONLY);
    if (mp.fd < 0) throw std::runtime_error("gguf: cannot open " + path);
    struct stat st;
    if (fstat(mp.fd, &st) != 0 || st.st_size <= 0 || (uint64_t) st.st_size > SIZE_MAX) {
        close(mp.fd);
        throw std::runtime_error("gguf: cannot stat " + path);
    }
    mp.size = (size_t) st.st_size;
    mp.base = mmap(nullptr, mp.size, PROT_READ, MAP_SHARED, mp.fd, 0);
    if (mp.base == MAP_FAILED) {
        close(mp.fd);
        throw std::runtime_error("gguf: mmap failed for " + path);
    }
#endif
    maps_.push_back(mp);
    Cur c{(const uint8_t*) mp.base, (const uint8_t*) mp.base + mp.size};
    if (c.get<uint32_t>() != 0x46554747u) throw std::runtime_error("gguf: bad magic in " + path);
    const uint32_t version = c.get<uint32_t>();
    if (for_export_ && version != 3)
        throw std::runtime_error("gguf: export supports little-endian GGUF v3 only: " + path);
    const uint64_t n_t = c.get<uint64_t>(), n_kv = c.get<uint64_t>();
    uint64_t align = 32;
    std::set<std::string> shard_keys;
    for (uint64_t i = 0; i < n_kv; ++i) {
        const std::string key = c.str();
        const bool split_key = key.compare(0, 6, "split.") == 0;
        if (for_export_ && !shard_keys.insert(key).second)
            throw std::runtime_error("gguf: duplicate metadata key " + key + " in " + path);
        const bool keep = meta || (for_export_ && !split_key && !keys_.count(key) && key != "general.alignment");
        if (keep) keys_.insert(key);
        const uint8_t* raw_begin = c.p;
        const uint32_t vt = c.get<uint32_t>();
        if (for_export_ && (key == "general.alignment" || key == "split.no" || key == "split.count" || key == "split.tensors.count") &&
            !(vt <= 5 || vt == 10 || vt == 11))
            throw std::runtime_error("gguf: expected integer metadata for " + key);
        if (vt == 8) {
            std::string v = c.str();
            if (keep) strs_[key] = std::move(v);
        } else if (vt == 9) {
            const uint32_t et = c.get<uint32_t>();
            const uint64_t n = c.get<uint64_t>();
            if (et == 8) {
                if (n > (uint64_t) (c.end - c.p) / 8)
                    throw std::runtime_error("gguf: truncated string array " + key);
#if FNX_27B
                if (meta && key == "tokenizer.ggml.tokens") {
                    std::vector<std::string> v(n);
                    for (uint64_t k = 0; k < n; ++k) v[k] = c.str();
                    str_arrays_[key] = std::move(v);
                } else
#endif
                for (uint64_t k = 0; k < n; ++k) c.skip_str();
            } else {
                const int sz = scalar_size(et);
                if (sz < 0) throw std::runtime_error("gguf: nested or unknown array in " + key);
                if (n > (uint64_t) (c.end - c.p) / (uint64_t) sz)
                    throw std::runtime_error("gguf: truncated array " + key);
                if (keep && et != 6 && et != 12) {
                    std::vector<int64_t> v(n);
                    for (uint64_t k = 0; k < n; ++k) v[k] = read_int(c, et);
                    int_arrays_[key] = std::move(v);
                } else {
                    c.skip(n * (uint64_t) sz);
                }
            }
        } else if (vt == 6) {
            const float v = c.get<float>();
            if (keep) floats_[key] = v;
        } else if (vt == 12) {
            const double v = c.get<double>();
            if (keep) floats_[key] = v;
        } else {
            const int64_t v = read_int(c, vt);
            if (keep) ints_[key] = v;
            if (key == "general.alignment") {
                if (v < 1 || (for_export_ && (v > 1048576 || v % 8)))
                    throw std::runtime_error("gguf: invalid general.alignment " + std::to_string(v) + " in " + path);
                align = (uint64_t) v;
            }
            if (for_export_) {
                if (key == "split.no" && v != (int64_t) maps_.size() - 1)
                    throw std::runtime_error("gguf: split.no does not match shard filename: " + path);
                if (key == "split.count" && v != expected_shards_)
                    throw std::runtime_error("gguf: split.count does not match shard filename: " + path);
                if (key == "split.tensors.count") {
                    if (v < 0 || (expected_tensors_set_ && expected_tensors_ != (uint64_t) v))
                        throw std::runtime_error("gguf: inconsistent split.tensors.count: " + path);
                    expected_tensors_ = (uint64_t) v;
                    expected_tensors_set_ = true;
                }
            }
        }
        // Preserve the exact type and bytes, including float arrays, uint64 and bool. The output uses
        // the first shard's alignment. Unique metadata on subsequent shards is retained as well.
        if (for_export_ && !split_key && (meta || key != "general.alignment")) {
            const RawKv raw{raw_begin, (size_t) (c.p - raw_begin)};
            auto ins = raw_kvs_.emplace(key, raw);
            if (!ins.second && (ins.first->second.size != raw.size ||
                                std::memcmp(ins.first->second.data, raw.data, raw.size) != 0))
                throw std::runtime_error("gguf: conflicting metadata across shards: " + key);
        }
    }
    if (meta && for_export_) export_align_ = align;
    std::vector<Tensor> ts;
    std::vector<uint64_t> offs;
    for (uint64_t i = 0; i < n_t; ++i) {
        Tensor t;
        t.name = c.str();
        const uint32_t n_dims = c.get<uint32_t>();
        if (n_dims < 1 || n_dims > 4)
            throw std::runtime_error("gguf: tensor " + t.name + " has " + std::to_string(n_dims) + " dimensions in " +
                                     path + " (1 to 4 allowed)");
        t.n_dims = (int) n_dims;
        for (int d = 0; d < t.n_dims; ++d) {
            const uint64_t ne = c.get<uint64_t>();
            if (ne < 1 || ne > (uint64_t) INT64_MAX)
                throw std::runtime_error("gguf: tensor " + t.name + " has size " + std::to_string(ne) +
                                         " in dimension " + std::to_string(d) + " in " + path);
            t.ne[d] = (int64_t) ne;
        }
        t.type = c.get<uint32_t>();
        offs.push_back(c.get<uint64_t>());
        ts.push_back(t);
    }
    const uint64_t data0 = ((uint64_t) (c.p - (const uint8_t*) mp.base) + align - 1) / align * align;
    std::vector<std::pair<uint64_t, uint64_t>> ranges;
    if (for_export_) ranges.reserve(ts.size());
    for (size_t i = 0; i < ts.size(); ++i) {
        Tensor& t = ts[i];
        const TypeInfo ti = type_info(t.type);
        // element count, byte count and end offset in checked arithmetic: a wrapped product would pass the end check
        uint64_t n_el = 1, nbytes = 0, end = 0;
        for (int d = 0; d < 4; ++d)
            if (__builtin_mul_overflow(n_el, (uint64_t) t.ne[d], &n_el))
                throw std::runtime_error("gguf: tensor " + t.name + "'s element count overflows in " + path);
        if (for_export_ && ((uint64_t) t.ne[0] % ti.block || offs[i] % align))
            throw std::runtime_error("gguf: invalid tensor block size or alignment: " + t.name);
        if (__builtin_mul_overflow(n_el / ti.block, (uint64_t) ti.bytes, &nbytes) ||
            __builtin_add_overflow(data0, offs[i], &end) || __builtin_add_overflow(end, nbytes, &end) ||
            end > mp.size)
            throw std::runtime_error("gguf: tensor " + t.name + " runs past the end of " + path);
        if (for_export_) ranges.emplace_back(data0 + offs[i], end);
        t.nbytes = (size_t) nbytes;
        t.data = (const uint8_t*) mp.base + data0 + offs[i];
        t.shard = (int) maps_.size() - 1;
        t.offset = data0 + offs[i];
        if (for_export_ && tensors_.count(t.name))
            throw std::runtime_error("gguf: duplicate tensor " + t.name + " in " + path);
        if (!tensors_.count(t.name)) order_.push_back(t.name);
        tensors_[t.name] = t;
    }
    if (for_export_) {
        std::sort(ranges.begin(), ranges.end());
        for (size_t i = 1; i < ranges.size(); ++i)
            if (ranges[i].first < ranges[i - 1].second)
                throw std::runtime_error("gguf: overlapping tensor payloads in " + path);
    }
}

const Tensor* Gguf::find(const std::string& name) const {
    auto it = tensors_.find(name);
    return it == tensors_.end() ? nullptr : &it->second;
}
const Tensor& Gguf::t(const std::string& name) const {
    if (const Tensor* p = find(name)) return *p;
    throw std::runtime_error("gguf: no tensor " + name);
}
bool Gguf::has(const std::string& key) const { return ints_.count(key) || floats_.count(key) || int_arrays_.count(key); }
int64_t Gguf::i(const std::string& key) const {
    auto it = ints_.find(key);
    if (it == ints_.end()) throw std::runtime_error("gguf: no integer key " + key);
    return it->second;
}
double Gguf::f(const std::string& key) const {
    auto it = floats_.find(key);
    if (it == floats_.end()) throw std::runtime_error("gguf: no float key " + key);
    return it->second;
}
const std::string& Gguf::s(const std::string& key) const {
    auto it = strs_.find(key);
    if (it == strs_.end()) throw std::runtime_error("gguf: no string key " + key);
    return it->second;
}
#if FNX_27B
const std::vector<std::string>& Gguf::tokens() const {
    auto it = str_arrays_.find("tokenizer.ggml.tokens");
    if (it == str_arrays_.end()) throw std::runtime_error("gguf: no tokenizer.ggml.tokens");
    return it->second;
}
#endif

std::vector<int64_t> Gguf::ia(const std::string& key) const {
    auto it = int_arrays_.find(key);
    if (it == int_arrays_.end()) throw std::runtime_error("gguf: no integer array " + key);
    return it->second;
}

// ---------------------------------------------------------------- Stager
namespace {
constexpr uint64_t PAGE = 4096;
constexpr uint64_t PIECE = 16ull << 20;   // 4 threads x 16 MiB: 3.4 GB/s from the NVMe; more of either did not read faster
constexpr int READERS = 4;
constexpr uint64_t MERGE_GAP = 1ull << 20;   // tensors closer than this in a file are read as one range
}  // namespace

Stager::Stager(const Gguf& g, std::vector<Group> groups, int consumers, int ahead) : g_(g), consumers_(consumers), ahead_(ahead) {
    if (consumers < 1 || ahead < 1) throw std::runtime_error("stager: needs a consumer and a group ahead");
#ifdef _WIN32
    for (int s = 0; s < g.shards(); ++s) {
        HANDLE hf = CreateFileA(g.shard_path(s).c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
        if (hf == INVALID_HANDLE_VALUE) {
            for (void* h : plain_handle_) CloseHandle((HANDLE) h);
            plain_handle_.clear();
            throw std::runtime_error("stager: cannot open " + g.shard_path(s));
        }
        plain_handle_.push_back((void*) hf);
    }
#else
    bool no_direct = false;
    for (int s = 0; s < g.shards(); ++s) {
        const int pf = ::open(g.shard_path(s).c_str(), O_RDONLY);
        if (pf < 0) throw std::runtime_error("stager: cannot open " + g.shard_path(s) + ": " + std::strerror(errno));
        plain_fd_.push_back(pf);
        // a file system without O_DIRECT (tmpfs) is read through the page cache: the same bytes, only slower
        const int df = ::open(g.shard_path(s).c_str(), O_RDONLY | O_DIRECT);
        if (df < 0 && errno != EINVAL) throw std::runtime_error("stager: cannot open " + g.shard_path(s) + ": " + std::strerror(errno));
        no_direct |= df < 0;
        direct_fd_.push_back(df);
    }
    if (no_direct) std::fprintf(stderr, "gguf: the model's file system refuses O_DIRECT: read through the page cache\n");
#endif
    groups_.resize(groups.size());
    for (size_t i = 0; i < groups.size(); ++i) {
        G& gr = groups_[i];
        gr.spec = std::move(groups[i]);
        gr.left = consumers;
        std::vector<const Tensor*> ts;
        for (const std::string& n : gr.spec.names) {
            const Tensor& t = g.t(n);
            if (t.shard < 0) {
                if (!t.data) throw std::runtime_error("stager: " + n + " is not in a file");
                gr.t[n] = t;   // converted at load: nothing to read
                gr.fixed.insert(n);
                continue;
            }
            ts.push_back(&t);
        }
        std::sort(ts.begin(), ts.end(), [](const Tensor* a, const Tensor* b) { return a->shard != b->shard ? a->shard < b->shard : a->offset < b->offset; });
        for (const Tensor* t : ts) {
            const uint64_t a = t->offset / PAGE * PAGE, e = (t->offset + t->nbytes + PAGE - 1) / PAGE * PAGE;
            Span* last = gr.spans.empty() ? nullptr : &gr.spans.back();
            if (last && last->shard == t->shard && a <= last->off + last->len + MERGE_GAP) {
                last->len = std::max(last->len, e - last->off);
            } else {
                if (last) gr.bytes += last->len;
                gr.spans.push_back(Span{t->shard, a, e - a, 0});
                gr.spans.back().at = gr.bytes;
            }
        }
        if (!gr.spans.empty()) gr.bytes += gr.spans.back().len;
        // each tensor's copy, its data an offset into the buffer until the buffer is there (read_group)
        for (const Tensor* t : ts) {
            const Span* sp = nullptr;
            for (const Span& s : gr.spans)
                if (s.shard == t->shard && t->offset >= s.off && t->offset + t->nbytes <= s.off + s.len) sp = &s;
            if (!sp) throw std::runtime_error("stager: " + t->name + " fell outside its group's ranges");
            Tensor c = *t;
            c.data = (const uint8_t*) (uintptr_t) (sp->at + (t->offset - sp->off));
            gr.t[t->name] = c;
        }
        buf_bytes_ = std::max(buf_bytes_, gr.bytes);
    }
    reader_ = std::thread([this] { run(); });
}

Stager::~Stager() {
    {
        std::lock_guard<std::mutex> lk(mu_);
        if (error_.empty()) error_ = "stager: closed";
    }
    cv_.notify_all();
    reader_.join();
#ifdef _WIN32
    for (G& gr : groups_) if (gr.buf) _aligned_free(gr.buf);
    for (uint8_t* b : free_) if (b) _aligned_free(b);
    for (void* h : plain_handle_) CloseHandle((HANDLE) h);
#else
    for (G& gr : groups_) std::free(gr.buf);
    for (uint8_t* b : free_) std::free(b);
    for (int fd : plain_fd_) ::close(fd);
    for (int fd : direct_fd_)
        if (fd >= 0) ::close(fd);
#endif
}

void Stager::run() {
    for (G& gr : groups_) {
        uint8_t* buf = nullptr;
        {
            std::unique_lock<std::mutex> lk(mu_);
            cv_.wait(lk, [&] { return held_ < ahead_ || !error_.empty(); });
            if (!error_.empty()) return;
            ++held_;
            if (!free_.empty()) buf = free_.back(), free_.pop_back();
        }
        try {
            if (!buf) {
#ifdef _WIN32
                void* p = _aligned_malloc(std::max(buf_bytes_, PAGE), PAGE);
                if (!p)
                    throw std::runtime_error("stager: " + std::to_string(buf_bytes_ >> 20) + " MiB for a group's buffer");
#else
                void* p = nullptr;
                if (posix_memalign(&p, PAGE, std::max(buf_bytes_, PAGE)))
                    throw std::runtime_error("stager: " + std::to_string(buf_bytes_ >> 20) + " MiB for a group's buffer");
#endif
                buf = (uint8_t*) p;
            }
            gr.buf = buf;
            read_group(gr);
        } catch (const std::exception& e) {
            abort(e.what());
            return;
        }
        {
            std::lock_guard<std::mutex> lk(mu_);
            gr.ready = true;
        }
        cv_.notify_all();
    }
}

// the group's ranges in PIECE-sized pieces, READERS threads taking the next piece: one wholly in the page cache read
// through it (no disk), any other past it, so a cold model does not also fill the page cache (the loader keeps its
// own copies; Q8_0's file and copies together do not fit in RAM)
void Stager::read_group(G& gr) {
    const auto t0 = std::chrono::steady_clock::now();
    struct Piece { const Span* s; uint64_t k; };
    std::vector<Piece> pieces;
    for (const Span& s : gr.spans)
        for (uint64_t k = 0; k < s.len; k += PIECE) pieces.push_back(Piece{&s, k});
    std::atomic<size_t> next{0};
    std::vector<std::string> errs(READERS);
    std::vector<std::thread> th;
    for (int r = 0; r < READERS; ++r)
        th.emplace_back([&, r] {
#ifndef _WIN32
            std::vector<unsigned char> inc(PIECE / PAGE);
#endif
            try {
                for (size_t i; (i = next.fetch_add(1)) < pieces.size();) {
                    const Span& s = *pieces[i].s;
                    const uint64_t fo = s.off + pieces[i].k, n = std::min(PIECE, s.len - pieces[i].k);
                    const uint64_t file = g_.shard_size(s.shard), valid = std::min(n, file - fo);   // the span's last page may pass the end
                    uint8_t* dst = gr.buf + s.at + pieces[i].k;
#ifdef _WIN32
                    HANDLE hf = (HANDLE) plain_handle_[(size_t) s.shard];
                    uint64_t got = 0;
                    while (got < valid) {
                        OVERLAPPED ov{};
                        const uint64_t pos = fo + got;
                        ov.Offset = (DWORD) (pos & 0xffffffffull);
                        ov.OffsetHigh = (DWORD) (pos >> 32);
                        const DWORD want = (DWORD) std::min<uint64_t>(valid - got, 16ull << 20);
                        DWORD rd = 0;
                        if (!ReadFile(hf, dst + got, want, &rd, &ov) || rd == 0)
                            throw std::runtime_error("stager: read of " + g_.shard_path(s.shard) + " at " + std::to_string(pos));
                        got += rd;
                    }
                    disk_bytes_ += valid;
#else
                    if (mincore((void*) (g_.shard_base(s.shard) + fo), valid, inc.data()) != 0)
                        throw std::runtime_error(std::string("stager: mincore: ") + std::strerror(errno));
                    bool cached = gr.spec.cached;
                    if (!cached) {
                        cached = true;
                        for (uint64_t p = 0; p < (valid + PAGE - 1) / PAGE; ++p) cached &= inc[p] & 1;
                    }
                    const int fd = cached || direct_fd_[(size_t) s.shard] < 0 ? plain_fd_[(size_t) s.shard] : direct_fd_[(size_t) s.shard];
                    uint64_t got = 0;
                    while (got < valid) {
                        // O_DIRECT reads whole pages: the last piece of a file asks past its end and gets what is there
                        const ssize_t k = ::pread(fd, dst + got, (size_t) (n - got), (off_t) (fo + got));
                        if (k < 0 && errno == EINTR) continue;
                        if (k <= 0)
                            throw std::runtime_error("stager: read of " + g_.shard_path(s.shard) + " at " + std::to_string(fo + got) + ": " +
                                                     (k < 0 ? std::strerror(errno) : "end of file"));
                        got += (uint64_t) k;
                    }
                    (cached ? cache_bytes_ : disk_bytes_) += valid;
#endif
                }
            } catch (const std::exception& e) {
                errs[(size_t) r] = e.what();
                next = pieces.size();
            }
        });
    for (auto& t : th) t.join();
    for (const std::string& e : errs)
        if (!e.empty()) throw std::runtime_error(e);
    for (auto& [name, t] : gr.t)
        if (!gr.fixed.count(name)) t.data = gr.buf + (uintptr_t) t.data;
    read_s_ += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

const Tensor& Stager::t(int group, const std::string& name) {
    G& gr = groups_.at((size_t) group);
    std::unique_lock<std::mutex> lk(mu_);
    cv_.wait(lk, [&] { return gr.ready || !error_.empty(); });
    if (!error_.empty()) throw std::runtime_error(error_);
    const auto it = gr.t.find(name);
    if (it == gr.t.end()) throw std::runtime_error("stager: " + name + " is not in group " + std::to_string(group));
    return it->second;
}

void Stager::done(int group) {
    G& gr = groups_.at((size_t) group);
    {
        std::unique_lock<std::mutex> lk(mu_);
        cv_.wait(lk, [&] { return gr.ready || !error_.empty(); });
        if (!error_.empty()) return;   // ending anyway: the buffers are freed by the destructor
        if (gr.left <= 0) throw std::runtime_error("stager: group " + std::to_string(group) + " given back twice");
        if (--gr.left) return;
        free_.push_back(gr.buf);
        gr.buf = nullptr;
        --held_;
    }
    cv_.notify_all();
}

void Stager::abort(const std::string& why) {
    {
        std::lock_guard<std::mutex> lk(mu_);
        if (error_.empty()) error_ = why;
    }
    cv_.notify_all();
}

void Gguf::set_str(const std::string& key, const std::string& value) {
    if (!for_export_ || key == "general.alignment" || key.compare(0, 6, "split.") == 0)
        throw std::runtime_error("set_str: invalid export metadata override: " + key);
    strs_[key] = value;
    ints_.erase(key);
    floats_.erase(key);
    int_arrays_.erase(key);
    keys_.insert(key);
    export_strings_[key] = value;
}

namespace {
// An exclusive temporary file in the destination directory. Publish only after all writes, flush, sync
// and close have succeeded. Neither an existing target nor a racing writer can be overwritten.
class ExportFile {
public:
    explicit ExportFile(const std::string& path) : path_(path) {
        if (std::filesystem::symlink_status(path_).type() != std::filesystem::file_type::not_found)
            throw std::runtime_error("write_gguf: output already exists: " + path_);
#ifdef _WIN32
        for (int i = 0; i < 100; ++i) {
            tmp_ = path_ + ".tmp." + std::to_string(GetCurrentProcessId()) + "." +
                   std::to_string(GetTickCount64()) + "." + std::to_string(i);
            HANDLE h = CreateFileA(tmp_.c_str(), GENERIC_WRITE, 0, nullptr, CREATE_NEW, FILE_ATTRIBUTE_NORMAL, nullptr);
            if (h == INVALID_HANDLE_VALUE) {
                const DWORD err = GetLastError();
                if (err == ERROR_FILE_EXISTS || err == ERROR_ALREADY_EXISTS) continue;
                break;
            }
            const int fd = _open_osfhandle((intptr_t) h, _O_BINARY | _O_WRONLY);
            if (fd < 0) CloseHandle(h);
            else {
                fp = _fdopen(fd, "wb");
                if (!fp) _close(fd);
            }
            if (!fp) std::remove(tmp_.c_str());
            break;
        }
        if (!fp) throw std::runtime_error("write_gguf: cannot create temporary output: " + tmp_);
#else
        dir_ = std::filesystem::path(path_).parent_path().string();
        if (dir_.empty()) dir_ = ".";
        tmp_ = path_ + ".tmp.XXXXXX";
        const int fd = mkstemp(tmp_.data());
        if (fd < 0) throw std::runtime_error("write_gguf: cannot create temporary output: " + path_);
        fp = fdopen(fd, "wb");
        if (!fp) {
            close(fd);
            std::remove(tmp_.c_str());
            throw std::runtime_error("write_gguf: fdopen failed");
        }
#endif
    }
    ExportFile(const ExportFile&) = delete;
    ExportFile& operator=(const ExportFile&) = delete;
    ~ExportFile() {
        if (fp) std::fclose(fp);
        if (!tmp_.empty()) std::remove(tmp_.c_str());
    }
    void publish() {
        if (std::fflush(fp) != 0) throw std::runtime_error("write_gguf: flush failed");
#ifdef _WIN32
        if (_commit(_fileno(fp)) != 0) throw std::runtime_error("write_gguf: sync failed");
#else
        if (fsync(fileno(fp)) != 0) throw std::runtime_error("write_gguf: sync failed");
#endif
        FILE* f = fp;
        fp = nullptr;
        if (std::fclose(f) != 0) throw std::runtime_error("write_gguf: close failed");
#ifdef _WIN32
        if (!MoveFileExA(tmp_.c_str(), path_.c_str(), MOVEFILE_WRITE_THROUGH))
            throw std::runtime_error("write_gguf: cannot publish output (existing file or filesystem error)");
#else
        // link is atomic and refuses an existing path, unlike POSIX rename. Same directory => same filesystem.
        if (link(tmp_.c_str(), path_.c_str()) != 0)
            throw std::runtime_error("write_gguf: cannot publish output: " + std::string(std::strerror(errno)));
        if (std::remove(tmp_.c_str()) != 0)
            std::fprintf(stderr, "write_gguf: output complete; could not remove temporary link %s\n", tmp_.c_str());
        else tmp_.clear();
        // After publication, a directory-sync failure is a durability warning, not a failed export.
        const int dir_fd = open(dir_.c_str(), O_RDONLY | O_DIRECTORY);
        if (dir_fd < 0 || fsync(dir_fd) != 0)
            std::fprintf(stderr, "write_gguf: output complete; could not sync destination directory\n");
        if (dir_fd >= 0) close(dir_fd);
        return;
#endif
        tmp_.clear();
    }
    FILE* fp = nullptr;
private:
    std::string path_, tmp_;
#ifndef _WIN32
    std::string dir_;
#endif
};
}  // namespace

// Export the original tensors plus the explicitly folded replacements. Do not copy load-time
// conversions into the file: ordinary inference will perform the same conversions as before.
int Gguf::write_gguf(const std::string& path) const {
    if (!for_export_) throw std::runtime_error("write_gguf: open the model in export mode");
    static const std::regex split_name(R"(.*-\d{5}-of-\d{5}\.gguf$)");
    if (std::regex_match(path, split_name))
        throw std::runtime_error("write_gguf: use a single-file output name, not a shard name");
    bool still_mixed = false;
    for (const auto& kv : tensors_) still_mixed |= is_mixed_type(kv.second.type);
    if (iq_experts_ && !still_mixed)
        throw std::runtime_error("write_gguf: folding removed the mixed-quantization marker needed by the inference loader");
    ExportFile out(path);
    uint64_t pos = 0;
    auto put = [&](const void* p, size_t n) {
        if (n && std::fwrite(p, 1, n, out.fp) != n) throw std::runtime_error("write_gguf: write failed");
        if (__builtin_add_overflow(pos, (uint64_t) n, &pos)) throw std::runtime_error("write_gguf: output size overflow");
    };
    auto put_str = [&](const std::string& s) { const uint64_t l = s.size(); put(&l, 8); put(s.data(), l); };
    const uint64_t align = export_align_;
    auto padding = [&](uint64_t n) { return (align - n % align) % align; };
    const std::vector<uint8_t> zeros((size_t) align, 0);
    uint64_t nkv = raw_kvs_.size();
    for (const auto& kv : export_strings_) nkv += !raw_kvs_.count(kv.first);
    const uint32_t ver = 3;
    const uint64_t nt = tensors_.size();
    put("GGUF", 4); put(&ver, 4); put(&nt, 8); put(&nkv, 8);
    for (const auto& kv : raw_kvs_) {
        if (export_strings_.count(kv.first)) continue;
        put_str(kv.first);
        put(kv.second.data, kv.second.size);
    }
    for (const auto& kv : export_strings_) {
        put_str(kv.first);
        const uint32_t t = 8; put(&t, 4); put_str(kv.second);
    }
    uint64_t off = 0;
    // write in original file order; a pack's native_experts.txt references absolute byte offsets
    std::vector<const Tensor*> seq;
    seq.reserve(tensors_.size());
    for (const auto& n : order_) { auto it = tensors_.find(n); if (it != tensors_.end()) seq.push_back(&it->second); }
    if (seq.size() != tensors_.size()) { seq.clear(); for (const auto& kv : tensors_) seq.push_back(&kv.second); }
    for (const Tensor* tp : seq) {
        const Tensor& t = *tp;
        put_str(t.name);
        const uint32_t nd = (uint32_t) t.n_dims;
        if (nd < 1 || nd > 4) throw std::runtime_error("write_gguf: invalid tensor rank: " + t.name);
        put(&nd, 4);
        for (uint32_t d = 0; d < nd; ++d) { const uint64_t v = (uint64_t) t.ne[d]; put(&v, 8); }
        put(&t.type, 4); put(&off, 8);
        if (__builtin_add_overflow(off, (uint64_t) t.nbytes, &off) ||
            __builtin_add_overflow(off, padding(off), &off))
            throw std::runtime_error("write_gguf: tensor offsets overflow");
    }
    put(zeros.data(), (size_t) padding(pos));
    int written = 0;
    for (const Tensor* tp : seq) {
        const Tensor& t = *tp;
        put(t.data, t.nbytes);
        put(zeros.data(), (size_t) padding(t.nbytes));
        if (++written % 200 == 0) std::fprintf(stderr, "write_gguf: %d/%llu tensors\n", written, (unsigned long long) nt);
    }
    out.publish();
    return written;
}

// LoRA at load (declared in gguf.hpp). The adapter is itself a GGUF read by this class: its F32 tensors are
// "<model tensor>.lora_a" (ne = {n_in, r}) and "<model tensor>.lora_b" (ne = {r, n_out}), the bytes row-major
// along ne[0], so A reads as r rows of n_in and B as n_out rows of r. llama.cpp scales the delta by alpha / r.
// This door keeps the file-format paragraph (the adapter file's own metadata) and the file-facing
// bookkeeping: dequantizing each target as stored, the load-time conversion mirror, the owned byte
// buffers. What an adapter may name, what a target may be and the fold arithmetic live in strata::lora
// (artifact/lora_fold.hpp), shared with the normal engine's artifact reader.
int Gguf::apply_lora(const Gguf& adapter, bool normal_engine) {
    if (!adapter.has_key("general.type") || adapter.s("general.type") != "adapter" ||
        !adapter.has_key("adapter.type") || adapter.s("adapter.type") != "lora")
        throw std::runtime_error("apply_lora: the adapter file is not a llama.cpp lora adapter");
    if (!adapter.has("adapter.lora.alpha"))
        throw std::runtime_error("apply_lora: missing numeric adapter.lora.alpha");
    const auto alpha_kv = adapter.raw_kvs_.find("adapter.lora.alpha");
    if (alpha_kv != adapter.raw_kvs_.end()) {
        uint32_t type;
        std::memcpy(&type, alpha_kv->second.data, sizeof(type));
        if (!(type <= 6 || (type >= 10 && type <= 12)))
            throw std::runtime_error("apply_lora: alpha must be a numeric scalar, not a bool or array");
    }
    // Name -> view maps for the shared helper; both doors validate and fold through strata::lora.
    const auto views = [](const Gguf& g) {
        strata::lora::TensorMap m;
        for (const auto& kv : g.tensors()) {
            strata::lora::TensorView v;   // field-wise: an array member needs a brace-enclosed initializer
            v.data = kv.second.data;
            v.type = kv.second.type;
            v.ne[0] = kv.second.ne[0];
            v.ne[1] = kv.second.ne[1];
            v.ne[2] = kv.second.ne[2];
            v.ne[3] = kv.second.ne[3];
            v.nbytes = kv.second.nbytes;
            m.emplace(kv.first, v);
        }
        return m;
    };
    strata::lora::FoldContext ctx;
    ctx.normal_engine = normal_engine;
    ctx.for_export = for_export_;
    ctx.iq_experts = iq_experts_;
    ctx.model_arch = has_key("general.architecture") ? s("general.architecture") : std::string();
    ctx.adapter_arch = adapter.has_key("general.architecture") ? adapter.s("general.architecture") : std::string();
    ctx.alpha = adapter.num("adapter.lora.alpha");
    ctx.wanted_type = conv::wanted_type;
    const std::vector<strata::lora::FoldPlan> plans = strata::lora::validate_adapter(views(adapter), views(*this), ctx);
    // All pairs were validated by the helper; stage the replacements until every fold succeeds.
    std::vector<Tensor> replacements;
    replacements.reserve(plans.size());
    for (const strata::lora::FoldPlan& plan : plans) {
        Tensor t = tensors_.at(plan.base);
        const Tensor* a = adapter.find(plan.base + ".lora_a");
        const Tensor* b = adapter.find(plan.base + ".lora_b");
        const int64_t n_in = t.ne[0], n_out = t.ne[1], r = a->ne[1];
        size_t n;
        if (__builtin_mul_overflow((size_t) n_in, (size_t) n_out, &n) || n > SIZE_MAX / sizeof(float) ||
            n_in > (int64_t) std::numeric_limits<int>::max() || n_out > (int64_t) std::numeric_limits<int>::max() ||
            r > (int64_t) std::numeric_limits<int>::max())
            throw std::runtime_error("apply_lora: tensor size overflow: " + t.name);
        // Mirror convert_small_tensors for this named target only, including its initial Q8_0 rounding.
        // Validate the dequantized input before any quantization can hide a non-finite source weight.
        std::vector<float> f(n);
        conv::dequantize(t.type, t.data, n, f.data());
        strata::lora::check_fold_values(f.data(), n, plan.target_type == T_Q8_0, t.name);
        if (t.type != plan.target_type) {
            if (plan.target_type == T_Q8_0 && !normal_engine) {
                std::vector<uint8_t> converted(n / 32 * 34);
                conv::quantize_q8_0(f.data(), n, converted.data());
                conv::dequantize(T_Q8_0, converted.data(), n, f.data());
            }
            t.type = plan.target_type;
            ++converted_;
        }
        owned_.emplace_back();
        std::vector<uint8_t>& out = owned_.back();
        out.resize(plan.target_type == T_F32 ? n * 4 : n / 32 * 34);
        strata::lora::fold_tensor(f.data(), out.data(), plan.target_type,
                                  (const float*) a->data, (const float*) b->data,
                                  (int) n_in, (int) r, (int) n_out, plan.alpha, t.name);
        t.type = plan.target_type;
        t.data = out.data();
        t.nbytes = out.size();
        t.shard = -1;
        t.offset = 0;
        replacements.push_back(std::move(t));
    }
    for (size_t i = 0; i < replacements.size(); ++i)
        tensors_.at(replacements[i].name) = std::move(replacements[i]);
    return (int) replacements.size();
}

}  // namespace fnx

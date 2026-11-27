// gemma4_kpar.cu - Welle 4a: Paritaets-Harness fuer die bestehenden Q2_K / Q4_0-Matvec-Kernel
// (engine/src/kernels/cuda/iq_kernels.cu, iq_mmvq) gegen die CPU-Referenz, die denselben
// Referenz-Dequantizer wie engine/src/gemma4/gemma4_fwd.hpp (strata/quant/dequant.hpp, dot_row) nutzt.
//
// Geladen wird EINE Expertenscheibe aus blk.0 (gate_up Q2_K 1.301.992 B, down Q4_0 1.115.136 B) -
// insgesamt unter 3 MB Gewichte, dazu Aktivblocke und Ausgaben: der Harness bleibt weit unter 500 MB VRAM.
// Zusatzfall: kuenstliche Q5_K-Zeilenlaenge 704 (2,75 256er-Blocke) - zeigt, was die Kernel damit tun.
//
// Bau (manuell, ohne CMakeLists zu aendern):
//   nvcc -O2 -arch=sm_86 -I<baum>/engine/include gemma4_kpar.cu \
//        <baum>/build-gemma-gpu/libstrata_kernels.a <baum>/build-gemma-gpu/libstrata_quant.a -lcudart
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "strata/kernels/iq_kernels.hpp"
#include "strata/quant/dequant.hpp"
#include "strata/quant/types.hpp"

namespace K = strata::kernels;
namespace Q = strata::quant;

static const char* DIR = "/work/hermes/home/.hermes/cache/scratch/gemma4k";

static std::vector<uint8_t> read_all(const std::string& p) {
    FILE* f = fopen(p.c_str(), "rb");
    if (!f) { fprintf(stderr, "lesen %s: %s\n", p.c_str(), strerror(errno)); exit(1); }
    fseek(f, 0, SEEK_END); long n = ftell(f); fseek(f, 0, SEEK_SET);
    std::vector<uint8_t> b((size_t) n);
    if (n && fread(b.data(), 1, (size_t) n, f) != (size_t) n) { fprintf(stderr, "lesen %s: kurz\n", p.c_str()); exit(1); }
    fclose(f);
    return b;
}

static void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) { fprintf(stderr, "CUDA %s: %s\n", what, cudaGetErrorString(e)); exit(1); }
}

// dot_f32 wortlich aus engine/src/gemma4/gemma4_fwd.hpp (dieselbe Addition-Reihenfolge)
static float dot_f32(const float* a, const float* b, int64_t n) {
    float s0 = 0, s1 = 0, s2 = 0, s3 = 0;
    int64_t i = 0;
    for (; i + 4 <= n; i += 4) {
        s0 += a[i] * b[i]; s1 += a[i + 1] * b[i + 1];
        s2 += a[i + 2] * b[i + 2]; s3 += a[i + 3] * b[i + 3];
    }
    for (; i < n; ++i) s0 += a[i] * b[i];
    return (s0 + s1) + (s2 + s3);
}

// CPU-Referenz wie gemma4_fwd.hpp dot_row: Referenz-Dequantizer, dann F32-Dot
static float cpu_dot_row(int type, const uint8_t* row, const float* x, int64_t ne0, float* scratch) {
    if (!Q::dequant_row((Q::Type) type, row, scratch, ne0)) {
        fprintf(stderr, "kein Referenz-Dequantizer fuer Typ %d\n", type); exit(2);
    }
    return dot_f32(scratch, x, ne0);
}

// Die q8_1-Aktivblocke so dequantisieren, wie der Kernel sie sieht: Wert = qs[i] * d (d = ds.x, Offset 0)
static std::vector<float> dequant_q8_1(const uint8_t* blocks, int n_blocks) {
    std::vector<float> v((size_t) n_blocks * 32);
    for (int b = 0; b < n_blocks; ++b) {
        uint16_t raw; memcpy(&raw, blocks + (size_t) b * 36, 2);
        const float d = __half2float(*reinterpret_cast<const __half*>(&raw));
        for (int i = 0; i < 32; ++i) v[(size_t) b * 32 + i] = (float) (int8_t) blocks[(size_t) b * 36 + 4 + i] * d;
    }
    return v;
}

struct Stats { long bitwise; double max_abs, max_rel, cos; };
static Stats cmp(const float* a, const float* b, int n) {
    Stats s{0, 0.0, 0.0, 0.0};
    double dot = 0, na = 0, nb = 0;
    for (int i = 0; i < n; ++i) {
        if (memcmp(&a[i], &b[i], 4) == 0) s.bitwise++;
        const double d = std::fabs((double) a[i] - (double) b[i]);
        if (d > s.max_abs) s.max_abs = d;
        const double m = std::fmax(std::fabs((double) a[i]), std::fabs((double) b[i]));
        const double r = m > 1e-12 ? d / m : (d > 0 ? 1.0 : 0.0);
        if (r > s.max_rel) s.max_rel = r;
        dot += (double) a[i] * (double) b[i]; na += (double) a[i] * (double) a[i]; nb += (double) b[i] * (double) b[i];
    }
    s.cos = (na > 0 && nb > 0) ? dot / std::sqrt(na * nb) : 1.0;
    return s;
}
static void report(const char* name, const Stats& s, int n) {
    printf("%-46s n=%5d  bitgleich=%5ld/%d  maxAbsDiff=%.3e  maxRelDiff=%.3e  cosine=%.10f\n",
           name, n, s.bitwise, n, s.max_abs, s.max_rel, s.cos);
}

static void vram(const char* phase) {
    size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess)
        printf("[VRAM] %-22s frei=%7.1f MiB  gesamt=%7.1f MiB\n", phase, free_b / 1048576.0, total_b / 1048576.0);
}

int main() {
    const int GU_TYPE = 10, DN_TYPE = 2;              // gemessen: gate_up Q2_K, down Q4_0
    const int N_EMBD = 2816, N_FFE = 704, GU_ROWS = 1408;

    printf("== Blockgeometrie (iq_row_bytes) ==\n");
    printf("Q2_K(10)  n=2816: %zu B   Q4_0(2) n=704: %zu B\n", K::iq_row_bytes(10, 2816), K::iq_row_bytes(2, 704));
    printf("Q5_K(13)  n=704 : %zu B   Q5_K(13) n=768: %zu B   Q5_K(13) n=512: %zu B\n",
           K::iq_row_bytes(13, 704), K::iq_row_bytes(13, 768), K::iq_row_bytes(13, 512));

    printf("\n== native_expert_supported (Gruppen-Experten-Lane) ==\n");
    printf("(gu=Q2_K, d=Q4_0, 2816x704): %d\n", (int) K::native_expert_supported(10, 2, 2816, 704));
    printf("(gu=Q2_K, d=Q5_K, 2816x704): %d\n", (int) K::native_expert_supported(10, 13, 2816, 704));
    printf("(gu=Q2_K, d=Q4_K, 2816x704): %d\n", (int) K::native_expert_supported(10, 12, 2816, 704));
    K::NativeExpertLayout L = K::native_expert_layout(10, 2, 2816, 704);
    printf("Layout(10,2,2816,704): gu_row=%zu d_row=%zu up_off=%zu down_off=%zu bytes=%zu tail_off=%zu\n",
           L.gu_row, L.d_row, L.up_off, L.down_off, L.bytes, L.tail_off);

    auto gu = read_all(std::string(DIR) + "/gu_e0.bin");
    auto dn = read_all(std::string(DIR) + "/dn_e0.bin");
    auto xb = read_all(std::string(DIR) + "/x2816.bin");
    auto hb = read_all(std::string(DIR) + "/h704.bin");
    const float* x = (const float*) xb.data();
    const float* h = (const float*) hb.data();
    printf("\nScheibe blk.0/Experte 0: gate_up %zu B (%d Zeilen a %zu B), down %zu B (%d Zeilen a %zu B)\n",
           gu.size(), GU_ROWS, K::iq_row_bytes(GU_TYPE, N_EMBD), dn.size(), N_EMBD, K::iq_row_bytes(DN_TYPE, N_FFE));

    vram("vor cudaMalloc");
    uint8_t *dgu = nullptr, *ddn = nullptr, *dxq = nullptr, *dhq = nullptr;
    float *dy1 = nullptr, *dy2 = nullptr;
    ck(cudaMalloc((void**) &dgu, gu.size()), "malloc gu");
    ck(cudaMalloc((void**) &ddn, dn.size()), "malloc dn");
    ck(cudaMemcpy(dgu, gu.data(), gu.size(), cudaMemcpyHostToDevice), "copy gu");
    ck(cudaMemcpy(ddn, dn.data(), dn.size(), cudaMemcpyHostToDevice), "copy dn");
    const int NXQ = N_EMBD / 32, NHQ = N_FFE / 32;                 // 88 bzw. 22 q8_1-Blocke
    float *dx = nullptr, *dh = nullptr;                            // die Testvektoren auf der Karte
    ck(cudaMalloc((void**) &dx, (size_t) N_EMBD * 4), "malloc dx");
    ck(cudaMalloc((void**) &dh, (size_t) N_FFE * 4), "malloc dh");
    ck(cudaMemcpy(dx, x, (size_t) N_EMBD * 4, cudaMemcpyHostToDevice), "copy dx");
    ck(cudaMemcpy(dh, h, (size_t) N_FFE * 4, cudaMemcpyHostToDevice), "copy dh");
    ck(cudaMalloc((void**) &dxq, (size_t) NXQ * 36), "malloc xq");
    ck(cudaMalloc((void**) &dhq, (size_t) NHQ * 36), "malloc hq");
    ck(cudaMalloc((void**) &dy1, (size_t) GU_ROWS * 4), "malloc y1");
    ck(cudaMalloc((void**) &dy2, (size_t) N_EMBD * 4), "malloc y2");
    vram("nach cudaMalloc");

    // ---- gate_up: Q2_K, 1408 Zeilen a 2816 (11 ganze 256er-Blocke)
    K::quantize_q8_1_rows(dx, 1, N_EMBD, dxq, nullptr);
    ck(cudaGetLastError(), "quantize x");
    K::iq_mmvq(GU_TYPE, dgu, dxq, dy1, N_EMBD, GU_ROWS, 1, nullptr);
    std::vector<float> y1(GU_ROWS);
    ck(cudaMemcpy(y1.data(), dy1, (size_t) GU_ROWS * 4, cudaMemcpyDeviceToHost), "copy y1");

    // alter (pro Spalte dequantisierender) mmvq_kernel gegen neuen decode-once mmvq_multi_kernel
    K::iq_set_old_kernels(true);
    K::iq_mmvq(GU_TYPE, dgu, dxq, dy1, N_EMBD, GU_ROWS, 1, nullptr);
    std::vector<float> y1old(GU_ROWS);
    ck(cudaMemcpy(y1old.data(), dy1, (size_t) GU_ROWS * 4, cudaMemcpyDeviceToHost), "copy y1old");
    K::iq_set_old_kernels(false);

    // CPU-Referenzen gate_up
    std::vector<float> cpu1(GU_ROWS), cpu1q(GU_ROWS);
    std::vector<float> scratch(N_EMBD);
    for (int r = 0; r < GU_ROWS; ++r) cpu1[r] = cpu_dot_row(GU_TYPE, gu.data() + (size_t) r * L.gu_row, x, N_EMBD, scratch.data());
    std::vector<uint8_t> xq_host((size_t) NXQ * 36);
    ck(cudaMemcpy(xq_host.data(), dxq, xq_host.size(), cudaMemcpyDeviceToHost), "copy xq");
    const std::vector<float> xq = dequant_q8_1(xq_host.data(), NXQ);   // die Aktivierung, die der Kernel sieht
    for (int r = 0; r < GU_ROWS; ++r) cpu1q[r] = cpu_dot_row(GU_TYPE, gu.data() + (size_t) r * L.gu_row, xq.data(), N_EMBD, scratch.data());

    printf("\n== Paritaet gate_up  Q2_K  n_in=2816  n_out=1408 ==\n");
    report("GPU(multi) vs GPU(old mmvq_kernel)", cmp(y1.data(), y1old.data(), GU_ROWS), GU_ROWS);
    report("GPU vs CPU(Dequant x F32-Aktivierung)", cmp(y1.data(), cpu1.data(), GU_ROWS), GU_ROWS);
    report("GPU vs CPU(Dequant x q8_1-Aktivierung)", cmp(y1.data(), cpu1q.data(), GU_ROWS), GU_ROWS);

    // ---- down: Q4_0, 2816 Zeilen a 704 (22 ganze 32er-Blocke)
    K::quantize_q8_1_rows(dh, 1, N_FFE, dhq, nullptr);
    ck(cudaGetLastError(), "quantize h");
    K::iq_mmvq(DN_TYPE, ddn, dhq, dy2, N_FFE, N_EMBD, 1, nullptr);
    std::vector<float> y2(N_EMBD);
    ck(cudaMemcpy(y2.data(), dy2, (size_t) N_EMBD * 4, cudaMemcpyDeviceToHost), "copy y2");
    std::vector<float> cpu2(N_EMBD), cpu2q(N_EMBD);
    for (int r = 0; r < N_EMBD; ++r) cpu2[r] = cpu_dot_row(DN_TYPE, dn.data() + (size_t) r * L.d_row, h, N_FFE, scratch.data());
    std::vector<uint8_t> hq_host((size_t) NHQ * 36);
    ck(cudaMemcpy(hq_host.data(), dhq, hq_host.size(), cudaMemcpyDeviceToHost), "copy hq");
    const std::vector<float> hq = dequant_q8_1(hq_host.data(), NHQ);
    for (int r = 0; r < N_EMBD; ++r) cpu2q[r] = cpu_dot_row(DN_TYPE, dn.data() + (size_t) r * L.d_row, hq.data(), N_FFE, scratch.data());

    printf("\n== Paritaet down  Q4_0  n_in=704  n_out=2816 ==\n");
    report("GPU vs CPU(Dequant h F32-Aktivierung)", cmp(y2.data(), cpu2.data(), N_EMBD), N_EMBD);
    report("GPU vs CPU(Dequant h q8_1-Aktivierung)", cmp(y2.data(), cpu2q.data(), N_EMBD), N_EMBD);

    // ---- Test Zeilenlaenge 704 mit Q5_K (2,75 256er-Blocke, kuenstliche Blocks)
    printf("\n== Testfall Q5_K, Zeilenlaenge 704 (partieller 256er-Block) ==\n");
    std::vector<uint8_t> q5(3 * 176);
    uint64_t s = 0x9E3779B97F4A7C15ull;
    for (size_t i = 0; i < q5.size(); ++i) { s ^= s << 13; s ^= s >> 7; s ^= s << 17; q5[i] = (uint8_t) (s >> 32); }
    std::vector<float> x768(768);
    for (int i = 0; i < 768; ++i) x768[i] = (float) std::sin(0.017 * i) * 0.9f + 0.05f * (float) ((i * 7919) % 13 - 6);
    uint8_t* dx5 = nullptr; float* dy5 = nullptr; uint8_t* dq5 = nullptr; float* dx768 = nullptr;
    ck(cudaMalloc((void**) &dx5, 24 * 36), "malloc x5");
    ck(cudaMalloc((void**) &dx768, 768 * 4), "malloc dx768");
    ck(cudaMemcpy(dx768, x768.data(), 768 * 4, cudaMemcpyHostToDevice), "copy x768");
    ck(cudaMalloc((void**) &dy5, 4 * 4), "malloc y5");
    ck(cudaMalloc((void**) &dq5, q5.size()), "malloc q5");
    ck(cudaMemcpy(dq5, q5.data(), q5.size(), cudaMemcpyHostToDevice), "copy q5");
    K::quantize_q8_1_rows(dx768, 1, 768, dx5, nullptr);
    ck(cudaGetLastError(), "quantize x768");
    std::vector<float> r704(1), r512(1), r768(1);
    K::iq_mmvq(13, dq5, dx5, dy5, 704, 1, 1, nullptr); ck(cudaMemcpy(r704.data(), dy5, 4, cudaMemcpyDeviceToHost), "y704");
    K::iq_mmvq(13, dq5, dx5, dy5, 512, 1, 1, nullptr); ck(cudaMemcpy(r512.data(), dy5, 4, cudaMemcpyDeviceToHost), "y512");
    K::iq_mmvq(13, dq5, dx5, dy5, 768, 1, 1, nullptr); ck(cudaMemcpy(r768.data(), dy5, 4, cudaMemcpyDeviceToHost), "y768");
    std::vector<float> q5f(768);
    if (!Q::dequant_row(Q::Type::Q5_K, q5.data(), q5f.data(), 768)) { fprintf(stderr, "Q5_K-Dequant fehlgeschlagen\n"); return 2; }
    const float c512 = dot_f32(q5f.data(), x768.data(), 512);
    const float c768 = dot_f32(q5f.data(), x768.data(), 768);
    printf("GPU n_in=704: %.9g   GPU n_in=512: %.9g   GPU n_in=768: %.9g\n", r704[0], r512[0], r768[0]);
    printf("CPU dot ueber 512 Werte: %.9g   CPU dot ueber 768 Werte: %.9g\n", c512, c768);
    printf("704-Ergebnis bitgleich mit 512-Ergebnis: %d   mit 768-Ergebnis: %d\n",
           memcmp(r704.data(), r512.data(), 4) == 0, memcmp(r704.data(), r768.data(), 4) == 0);
    printf("704-Ergebnis vs CPU(512): maxAbsDiff=%.3e   704 vs CPU(768): maxAbsDiff=%.3e\n",
           std::fabs(r704[0] - c512), std::fabs(r704[0] - c768));

    // Rohergebnisse fuer externe Vergleiche
    FILE* f;
    f = fopen((std::string(DIR) + "/gpu_gateup_q2k.bin").c_str(), "wb"); fwrite(y1.data(), 4, GU_ROWS, f); fclose(f);
    f = fopen((std::string(DIR) + "/gpu_down_q40.bin").c_str(), "wb");    fwrite(y2.data(), 4, N_EMBD, f);  fclose(f);
    f = fopen((std::string(DIR) + "/cpu_gateup_q2k.bin").c_str(), "wb");  fwrite(cpu1q.data(), 4, GU_ROWS, f); fclose(f);
    f = fopen((std::string(DIR) + "/cpu_down_q40.bin").c_str(), "wb");    fwrite(cpu2q.data(), 4, N_EMBD, f);  fclose(f);

    vram("vor Free");
    cudaFree(dgu); cudaFree(ddn); cudaFree(dx); cudaFree(dh); cudaFree(dx768); cudaFree(dxq); cudaFree(dhq); cudaFree(dy1); cudaFree(dy2); cudaFree(dx5); cudaFree(dy5); cudaFree(dq5);
    vram("nach Free");
    return 0;
}

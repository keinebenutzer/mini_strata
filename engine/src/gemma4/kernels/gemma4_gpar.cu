// gemma4_gpar.cu - Welle 4d M1: Paritaet der Gruppen-Experten-Lane native_expert_grouped
// (engine/src/kernels/cuda/iq_kernels.cu:7084) fuer Gemma-4s Geometrie gate_up Q2_K (10) x
// down Q4_0 (2), n_embd 2816, n_ff 704.
//
// Getestet wird das Gruppen-Geruest der Lane (grp_ptr / grp_start / n_groups / ent_tok / ent_dst)
// gegen dieselbe CPU-Referenz, die Welle 4a (gemma4_kpar.cu) fuer iq_mmvq benutzt hat:
// Referenz-Dequantizer (strata/quant/dequant.hpp) + dot_f32 in der Addition-Reihenfolge von
// gemma4_fwd.hpp.  Verglichen werden die vier Stufen der Lane:
//   gate / up   (scratch-Offset 0 bzw. fa)      vs CPU gate_up
//   h           (scratch-Offset 2*fa)           vs CPU silu(gate)*up  und vs CPU gelu_tanh(gate)*up
//   hq          (scratch-Offset 3*fa, q8_1)     vs dequantisierte Lane-h  und vs gelu_tanh-h
//   out         (n_embd floats je Entry)         vs CPU down auf Lane-hq  und auf gelu_tanh-h
// Damit ist exakt belegt, WO die Lane paritisch ist und WO sie sich von Gemma-4 unterscheidet.
//
// VRAM: eine Expertenscheibe (2,42 MB) + Scratch (cap_entries 8 -> ~90 kB) + Aktivblocke:
// der Harness bleibt unter 20 MB und laeuft, waehrend die produktive Engine an ist.
//
// Bau (manuell, ohne CMakeLists zu aendern):
//   /usr/local/cuda/bin/nvcc -O2 -arch=sm_86 -std=c++17 -I<baum>/engine/include gemma4_gpar.cu \
//        <baum>/build-gemma-gpu/libstrata_kernels.a <baum>/build-gemma-gpu/libstrata_quant.a \
//        <baum>/build-gemma-gpu/libstrata_core.a -o <scratch>/gemma4_gpar -lcudart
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
// dot_f32 wortlich aus gemma4_fwd.hpp (dieselbe Addition-Reihenfolge wie in 4a/4b)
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
static float cpu_dot_row(int type, const uint8_t* row, const float* x, int64_t ne0, float* scratch) {
    if (!Q::dequant_row((Q::Type) type, row, scratch, ne0)) {
        fprintf(stderr, "kein Referenz-Dequantizer fuer Typ %d\n", type); exit(2);
    }
    return dot_f32(scratch, x, ne0);
}
// q8_1-Aktivblocke so dequantisieren, wie der Kernel sie sieht (Wert = qs[i] * d, d = __half an Offset 0)
static std::vector<float> dequant_q8_1(const uint8_t* blocks, int n_blocks) {
    std::vector<float> v((size_t) n_blocks * 32);
    for (int b = 0; b < n_blocks; ++b) {
        uint16_t raw; memcpy(&raw, blocks + (size_t) b * 36, 2);
        const float d = __half2float(*reinterpret_cast<const __half*>(&raw));
        for (int i = 0; i < 32; ++i) v[(size_t) b * 32 + i] = (float) (int8_t) blocks[(size_t) b * 36 + 4 + i] * d;
    }
    return v;
}
// die beiden Aktivierungen: Gemma 4 (gemma4_fwd.hpp:494 / gemma4_ref.cpp:479) und die Lane (iq_kernels.cu:2381)
static float gelu_tanh_f(float x) { return 0.5f * x * (1.0f + tanhf(0.7978845608028654f * (x + 0.044715f * x * x * x))); }
static float silu_f(float x) { return x / (1.0f + expf(-x)); }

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
    printf("%-52s n=%5d  bitgleich=%5ld/%d  maxAbsDiff=%.3e  maxRelDiff=%.3e  cosine=%.10f\n",
           name, n, s.bitwise, n, s.max_abs, s.max_rel, s.cos);
}
static void vram(const char* phase) {
    size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess)
        printf("[VRAM] %-22s frei=%7.1f MiB  gesamt=%7.1f MiB\n", phase, free_b / 1048576.0, total_b / 1048576.0);
}

int main() {
    const int GU_TYPE = 10, DN_TYPE = 2;                 // gemessen (kernel-map.md): Q2_K x Q4_0
    const int N_EMBD = 2816, N_FFE = 704, GU_ROWS = 1408;
    const int NE = 8;                                    // Entries in einer Gruppe = Gemma-4 top-8

    if (!K::native_expert_supported(GU_TYPE, DN_TYPE, N_EMBD, N_FFE)) {
        printf("native_expert_supported(10,2,2816,704) = NEIN -> Lane nicht verwendbar\n");
        return 2;
    }
    K::NativeExpertLayout L = K::native_expert_layout(GU_TYPE, DN_TYPE, N_EMBD, N_FFE);
    printf("Layout(10,2,2816,704): gu_row=%zu d_row=%zu up_off=%zu down_off=%zu bytes=%zu tail_off=%zu had=%d\n",
           L.gu_row, L.d_row, L.up_off, L.down_off, L.bytes, L.tail_off, L.had_block);

    auto gu = read_all(std::string(DIR) + "/gu_e0.bin");
    auto dn = read_all(std::string(DIR) + "/dn_e0.bin");
    auto xb = read_all(std::string(DIR) + "/x2816.bin");
    const float* x = (const float*) xb.data();
    // Blob [gate rows | up rows | down rows] = genau L.bytes, so wie die Lane ihn erwartet
    std::vector<uint8_t> blob(L.bytes);
    memcpy(blob.data(), gu.data(), gu.size());
    memcpy(blob.data() + L.up_off, dn.data(), dn.size());
    printf("Blob %zu B (gu %zu + dn %zu)\n", blob.size(), gu.size(), dn.size());

    vram("vor cudaMalloc");
    uint8_t* dblob = nullptr; uint8_t* dxq = nullptr; float* dscr = nullptr; float* dout = nullptr;
    ck(cudaMalloc((void**) &dblob, blob.size()), "malloc blob");
    ck(cudaMemcpy(dblob, blob.data(), blob.size(), cudaMemcpyHostToDevice), "copy blob");
    const int NXQ = N_EMBD / 32;
    ck(cudaMalloc((void**) &dxq, (size_t) NXQ * 36), "malloc xq");
    const size_t scr_bytes = K::native_expert_scratch_bytes(NE, N_FFE);
    ck(cudaMalloc((void**) &dscr, scr_bytes), "malloc scratch");
    ck(cudaMemset(dscr, 0, scr_bytes), "memset scratch");
    ck(cudaMalloc((void**) &dout, (size_t) NE * N_EMBD * 4), "malloc out");
    ck(cudaMemset(dout, 0, (size_t) NE * N_EMBD * 4), "memset out");
    // Gruppen-Geruest auf der Karte: EINE Gruppe (der Token 0) mit NE Entries, alle auf denselben Blob
    unsigned long long h_grp[1] = { (unsigned long long) dblob };
    int32_t h_gs[2] = {0, NE}, h_ng[1] = {1}, h_ed[NE], h_et[NE];
    for (int e = 0; e < NE; ++e) { h_ed[e] = e; h_et[e] = 0; }
    unsigned long long* d_grp; int32_t *d_gs, *d_ng, *d_ed, *d_et;
    ck(cudaMalloc((void**) &d_grp, sizeof(h_grp)), "malloc grp_ptr");
    ck(cudaMalloc((void**) &d_gs, sizeof(h_gs)), "malloc grp_start");
    ck(cudaMalloc((void**) &d_ng, sizeof(h_ng)), "malloc n_groups");
    ck(cudaMalloc((void**) &d_ed, sizeof(h_ed)), "malloc ent_dst");
    ck(cudaMalloc((void**) &d_et, sizeof(h_et)), "malloc ent_tok");
    ck(cudaMemcpy(d_grp, h_grp, sizeof(h_grp), cudaMemcpyHostToDevice), "copy grp_ptr");
    ck(cudaMemcpy(d_gs, h_gs, sizeof(h_gs), cudaMemcpyHostToDevice), "copy grp_start");
    ck(cudaMemcpy(d_ng, h_ng, sizeof(h_ng), cudaMemcpyHostToDevice), "copy n_groups");
    ck(cudaMemcpy(d_ed, h_ed, sizeof(h_ed), cudaMemcpyHostToDevice), "copy ent_dst");
    ck(cudaMemcpy(d_et, h_et, sizeof(h_et), cudaMemcpyHostToDevice), "copy ent_tok");
    vram("nach cudaMalloc");

    // Aktivierung quantisieren (q8_1), genau wie der Engine-Pfad
    float* dx = nullptr;
    ck(cudaMalloc((void**) &dx, (size_t) N_EMBD * 4), "malloc dx");
    ck(cudaMemcpy(dx, x, (size_t) N_EMBD * 4, cudaMemcpyHostToDevice), "copy dx");
    K::quantize_q8_1_rows(dx, 1, N_EMBD, dxq, nullptr);
    ck(cudaGetLastError(), "quantize x");
    std::vector<uint8_t> xq_host((size_t) NXQ * 36);
    ck(cudaMemcpy(xq_host.data(), dxq, xq_host.size(), cudaMemcpyDeviceToHost), "copy xq");
    const std::vector<float> xqf = dequant_q8_1(xq_host.data(), NXQ);

    // ---- Lane laufen lassen (grid_groups 0 = cap_groups) ----
    K::native_expert_grouped(L, d_grp, d_gs, d_ng, d_ed, d_et, 1, NE, dxq, dscr, dout, nullptr, 0);
    ck(cudaGetLastError(), "native_expert_grouped");
    ck(cudaDeviceSynchronize(), "sync lane");

    const size_t f = (size_t) NE * N_FFE * sizeof(float), fa = (f + 255) & ~(size_t) 255;
    std::vector<float> scr((size_t) scr_bytes / 4);
    ck(cudaMemcpy(scr.data(), dscr, scr_bytes, cudaMemcpyDeviceToHost), "copy scratch");
    std::vector<float> out((size_t) NE * N_EMBD);
    ck(cudaMemcpy(out.data(), dout, out.size() * 4, cudaMemcpyDeviceToHost), "copy out");
    const float* g_lane = scr.data();                       // gate   [0, fa)
    const float* u_lane = (const float*) ((const uint8_t*) scr.data() + fa);
    const float* h_lane = (const float*) ((const uint8_t*) scr.data() + 2 * fa);
    const uint8_t* hq_lane = (const uint8_t*) scr.data() + 3 * fa;
    printf("\nScratch: f=%zu fa=%zu  (gate@0 up@%zu h@%zu hq@%zu), scr_bytes=%zu\n", f, fa, fa, 2 * fa, 3 * fa, scr_bytes);

    // ---- CPU-Referenzen ----
    std::vector<float> scratch(N_EMBD);
    std::vector<float> cpu_gu(GU_ROWS);
    for (int r = 0; r < GU_ROWS; ++r)
        cpu_gu[r] = cpu_dot_row(GU_TYPE, blob.data() + (size_t) r * L.gu_row, xqf.data(), N_EMBD, scratch.data());
    std::vector<float> h_gelu(N_FFE), h_silu(N_FFE);
    for (int i = 0; i < N_FFE; ++i) {
        const float g = cpu_gu[i], u = cpu_gu[N_FFE + i];
        h_gelu[i] = gelu_tanh_f(g) * u;
        h_silu[i] = silu_f(g) * u;
    }
    // down auf der Lane-hq (die Blocke, die die Lane wirklich benutzt) und auf der gelu_tanh-Aktivierung
    const std::vector<float> hqf = dequant_q8_1(hq_lane, N_FFE / 32);
    std::vector<float> cpu_dn_hq(N_EMBD), cpu_dn_gelu(N_EMBD), cpu_dn_laneh(N_EMBD);
    for (int r = 0; r < N_EMBD; ++r) {
        cpu_dn_hq[r] = cpu_dot_row(DN_TYPE, blob.data() + L.down_off + (size_t) r * L.d_row, hqf.data(), N_FFE, scratch.data());
        cpu_dn_gelu[r] = cpu_dot_row(DN_TYPE, blob.data() + L.down_off + (size_t) r * L.d_row, h_gelu.data(), N_FFE, scratch.data());
        cpu_dn_laneh[r] = cpu_dot_row(DN_TYPE, blob.data() + L.down_off + (size_t) r * L.d_row, h_lane, N_FFE, scratch.data());
    }

    printf("\n== M1a: gate / up der Lane vs CPU gate_up (q8_1-Aktivierung) ==\n");
    report("Lane gate[0..703] vs CPU gate_up[0..703]", cmp(g_lane, cpu_gu.data(), N_FFE), N_FFE);
    report("Lane up[0..703]  vs CPU gate_up[704..1407]", cmp(u_lane, cpu_gu.data() + N_FFE, N_FFE), N_FFE);

    printf("\n== M1b: Aktivierung der Lane (h) vs Gemma-4-Aktivierung ==\n");
    report("Lane h vs CPU silu(gate)*up", cmp(h_lane, h_silu.data(), N_FFE), N_FFE);
    report("Lane h vs CPU gelu_tanh(gate)*up", cmp(h_lane, h_gelu.data(), N_FFE), N_FFE);
    report("CPU silu(gate)*up vs CPU gelu_tanh(gate)*up", cmp(h_silu.data(), h_gelu.data(), N_FFE), N_FFE);
    report("Lane hq(dequant) vs Lane h", cmp(hqf.data(), h_lane, N_FFE), N_FFE);
    report("Lane hq(dequant) vs gelu_tanh-h", cmp(hqf.data(), h_gelu.data(), N_FFE), N_FFE);

    // Entscheidend (4d): auf sm_86 beschreibt die Lane das h-Feld gar nicht - sie quantisiert die
    // Aktivierung direkt in hq.  Also muss hq gegen beide Kandidaten antreten, gerechnet auf den
    // gate/up-Werten, die die Lane selbst geliefert hat.
    std::vector<float> h_silu_lane(N_FFE), h_gelu_lane(N_FFE);
    for (int i = 0; i < N_FFE; ++i) {
        const float g = g_lane[i], u = u_lane[i];
        h_silu_lane[i] = silu_f(g) * u;
        h_gelu_lane[i] = gelu_tanh_f(g) * u;
    }
    report("Lane hq(dequant) vs silu(Lane-gate)*Lane-up", cmp(hqf.data(), h_silu_lane.data(), N_FFE), N_FFE);
    report("Lane hq(dequant) vs gelu(Lane-gate)*Lane-up", cmp(hqf.data(), h_gelu_lane.data(), N_FFE), N_FFE);
    std::vector<float> cpu_dn_silu_lane(N_EMBD);
    for (int r = 0; r < N_EMBD; ++r)
        cpu_dn_silu_lane[r] = cpu_dot_row(DN_TYPE, blob.data() + L.down_off + (size_t) r * L.d_row,
                                          h_silu_lane.data(), N_FFE, scratch.data());
    report("out[0] vs CPU down auf silu(Lane-gate)*Lane-up", cmp(out.data(), cpu_dn_silu_lane.data(), N_EMBD), N_EMBD);

    printf("\n== M1c: out der Lane (Entry 0) vs CPU down ==\n");
    report("out[0] vs CPU down auf Lane-hq", cmp(out.data(), cpu_dn_hq.data(), N_EMBD), N_EMBD);
    report("out[0] vs CPU down auf Lane-h (exact)", cmp(out.data(), cpu_dn_laneh.data(), N_EMBD), N_EMBD);
    report("out[0] vs CPU down auf gelu_tanh-h", cmp(out.data(), cpu_dn_gelu.data(), N_EMBD), N_EMBD);
    bool alle_gleich = true;
    for (int e = 1; e < NE; ++e)
        if (memcmp(out.data() + (size_t) e * N_EMBD, out.data(), (size_t) N_EMBD * 4) != 0) alle_gleich = false;
    printf("alle %d Entries (gleicher Blob, gleicher Token) liefern identische out-Zeilen: %d\n", NE, (int) alle_gleich);

    printf("\n== M1d: grid_groups (1..cap_groups, 0=cap_groups) darf das Ergebnis nicht aendern ==\n");
    std::vector<float> out2((size_t) NE * N_EMBD);
    for (int gg = 1; gg <= 4; ++gg) {
        ck(cudaMemset(dout, 0, out.size() * 4), "memset out2");
        K::native_expert_grouped(L, d_grp, d_gs, d_ng, d_ed, d_et, 1, NE, dxq, dscr, dout, nullptr, gg);
        ck(cudaGetLastError(), "lane grid_groups");
        ck(cudaDeviceSynchronize(), "sync lane gg");
        ck(cudaMemcpy(out2.data(), dout, out2.size() * 4, cudaMemcpyDeviceToHost), "copy out2");
        report(("grid_groups=" + std::to_string(gg) + " vs grid_groups=0").c_str(), cmp(out2.data(), out.data(), N_EMBD), N_EMBD);
    }

    // Groessenordnung des Aktivierungsfehlers, wenn man die Lane trotzdem benutzen wuerde
    double mh = 0, mg = 0;
    for (int i = 0; i < N_FFE; ++i) { mh = std::fmax(mh, std::fabs(h_lane[i])); mg = std::fmax(mg, std::fabs(h_gelu[i])); }
    const Stats hs = cmp(h_lane, h_gelu.data(), N_FFE);
    printf("\nAktivierungsfehler: max|h_lane|=%.4f  max|h_gelu|=%.4f  maxAbsDiff=%.4f (%.1f%% vom Maximum)  cos=%.6f\n",
           mh, mg, hs.max_abs, 100.0 * hs.max_abs / (mh > 0 ? mh : 1.0), hs.cos);

    FILE* fp = fopen((std::string(DIR) + "/gpar_out_lane.bin").c_str(), "wb");
    fwrite(out.data(), 4, out.size(), fp); fclose(fp);
    fp = fopen((std::string(DIR) + "/gpar_h_lane.bin").c_str(), "wb");
    fwrite(h_lane, 4, N_FFE, fp); fclose(fp);
    fp = fopen((std::string(DIR) + "/gpar_h_gelu.bin").c_str(), "wb");
    fwrite(h_gelu.data(), 4, N_FFE, fp); fclose(fp);

    vram("vor Free");
    cudaFree(dblob); cudaFree(dxq); cudaFree(dx); cudaFree(dscr); cudaFree(dout);
    cudaFree(d_grp); cudaFree(d_gs); cudaFree(d_ng); cudaFree(d_ed); cudaFree(d_et);
    vram("nach Free");
    return 0;
}

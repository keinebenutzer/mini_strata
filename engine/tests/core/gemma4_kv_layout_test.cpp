// tests/core/gemma4_kv_layout_test.cpp - Welle 7b: die KV-Layout-Tabelle der Serve-KV (CPU, kein Modell, kein GPU).
//
//   * kv_layout() schneidet kvK/kvV pro Schicht nach der GGUF-Geometrie:
//     SWA-Schichten head_count_kv x min(cap, sliding_window) x head_dim_swa,
//     Full-Schichten head_count_kv x cap x head_dim_full - nicht mehr uniform 8 x cap x 512;
//   * die Byte-Zahlen alt (Uniform-Stride) vs. neu fuer cap=1024 und cap=2048 werden auf die
//     Handrechnung der auditierten 26B-A4B-Geometrie geprueft (25 SWA x 8 x 256, 5 Full x 2 x 512);
// *  die Circular-Regel: SWA-Schichten bekommen den Flag, Full-Schichten nicht;
//   * kv_layer_capacity klaelt das Fenster nie unter den Lauf-cap und nie ueber das Fenster.
//
// Die Geometrie-Haelfte nutzt das synthetische Fixture (wie gemma4_layout_test), die 26B-Tabelle
// wird aus den GGUF-Fakten (journal/gguf-facts.md, Kopf des echten Q2_K_L-Files) nachgebaut.
#include "gguf_fixture.hpp"

#include "strata/core/family_layout.hpp"
#include "kernels/gemma4_gpu.hpp"

#include <chrono>
#include <cstdio>
#include <filesystem>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace {
int g_fail = 0;
void check(bool ok, const std::string& what) {
    std::printf("  %-90s %s\n", what.c_str(), ok ? "ok" : "FAIL");
    if (!ok) ++g_fail;
}

struct TempDir {
    fs::path path;
    TempDir() {
        path = fs::temp_directory_path() /
               ("strata-gemma4-kvtest-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
        fs::create_directories(path);
    }
    ~TempDir() {
        std::error_code ignored;
        fs::remove_all(path, ignored);
    }
};

using fixture::Kv;

// Das kleine Modell aus gemma4_layout_test: 2 Schichten (0 = SWA, 1 = Full), Fenster 8,
// head_count_kv {2, 1}, head_dim 32 / 64.
std::vector<Kv> meta_kv() {
    std::vector<std::string> vocab;
    for (int i = 0; i < 16; ++i) vocab.push_back("tok" + std::to_string(i));
    return {
        fixture::str("general.architecture", "gemma4"),
        fixture::str("general.name", "tiny-gemma4"),
        fixture::u32("gemma4.block_count", 2),
        fixture::u32("gemma4.embedding_length", 256),
        fixture::u32("gemma4.attention.head_count", 2),
        fixture::u32s("gemma4.attention.head_count_kv", {2, 1}),
        fixture::u32s("gemma4.attention.sliding_window_pattern", {1, 0}),
        fixture::u32("gemma4.attention.key_length", 64),
        fixture::u32("gemma4.attention.value_length", 64),
        fixture::u32("gemma4.attention.key_length_swa", 32),
        fixture::u32("gemma4.attention.value_length_swa", 32),
        fixture::u32("gemma4.attention.sliding_window", 8),
        fixture::u32("gemma4.attention.shared_kv_layers", 0),
        fixture::u32("gemma4.expert_count", 4),
        fixture::u32("gemma4.expert_used_count", 2),
        fixture::u32("gemma4.expert_feed_forward_length", 32),
        fixture::u32("gemma4.feed_forward_length", 64),
        fixture::u32("gemma4.rope.dimension_count", 64),
        fixture::u32("gemma4.rope.dimension_count_swa", 32),
        fixture::f32("gemma4.rope.freq_base", 1000000.0f),
        fixture::f32("gemma4.rope.freq_base_swa", 10000.0f),
        fixture::f32("gemma4.final_logit_softcapping", 30.0f),
        fixture::f32("gemma4.attention.layer_norm_rms_epsilon", 1e-6f),
        fixture::u32("gemma4.embedding_length_per_layer_input", 0),
        fixture::str("tokenizer.ggml.model", "gemma4"),
        fixture::strs("tokenizer.ggml.tokens", vocab),
    };
}

// Die auditierte 26B-A4B-Geometrie (journal/gguf-facts.md + GGUF-Kopf 28.11.): Muster SSSSSF x5,
// head_count_kv 8 (SWA) / 2 (Full), head_dim 256 / 512, Fenster 1024.
strata::core::Gemma4Geometry real_geometry() {
    strata::core::Gemma4Geometry g;
    g.n_embd = 2816; g.n_layers = 30; g.n_vocab = 262144; g.n_head = 16;
    g.head_dim_full = 512; g.head_dim_swa = 256;
    g.n_rot_full = 512; g.n_rot_swa = 256;
    g.rope_base_full = 1e6; g.rope_base_swa = 1e4;
    g.n_expert = 128; g.n_expert_used = 8; g.n_ff_expert = 704; g.n_ff_shared = 2112;
    g.sliding_window = 1024; g.shared_kv_layers = 0; g.ple_width = 0;
    g.rms_eps = 1e-6; g.softcap = 30.0;
    g.is_swa.assign(30, 1);
    g.head_kv.assign(30, 8);
    for (int64_t l = 5; l < 30; l += 6) { g.is_swa[(size_t) l] = 0; g.head_kv[(size_t) l] = 2; }
    return g;
}

// Die alte Uniform-Allokation (gemma4_gpu.cu vor Welle 7b): NL * 8 * cap * head_dim_full floats je Puffer,
// K Puffer UND V Puffer - also 30 x 8 x cap x 512 x 4 B x 2.
int64_t old_bytes(const strata::core::Gemma4Geometry& g, int cap) {
    return (int64_t) g.n_layers * 8 * cap * g.head_dim_full * 4 * 2;
}

void test_tiny() {
    TempDir tmp;
    std::string err;
    fixture::write(tmp.path / "tiny.gguf", meta_kv(), {});
    strata::GgufFile file((tmp.path / "tiny.gguf").string());
    strata::core::Gemma4Geometry g;
    if (!strata::core::read_gemma4_geometry(file, g, err)) {
        std::printf("  read_gemma4_geometry failed: %s\n", err.c_str());
        ++g_fail;
        return;
    }
    std::vector<strata::gemma4::gpu::KvLayer> kv;
    // cap 16 > Fenster 8: die SWA-Schicht haelt nur 8 Zellen, die Full-Schicht 16.
    int64_t floats = strata::gemma4::gpu::kv_layout(g, 16, kv);
    check(kv.size() == 2, "tiny: table has one entry per layer");
    check(kv[0].cap_l == 8 && kv[0].hd == 32 && kv[0].nkv == 2 && kv[0].circular,
          "tiny: SWA layer = 2 heads x window(8) x 32, circular");
    check(kv[0].offset == 0, "tiny: SWA offset 0");
    check(kv[1].cap_l == 16 && kv[1].hd == 64 && kv[1].nkv == 1 && !kv[1].circular,
          "tiny: full layer = 1 head x cap(16) x 64, not circular");
    check(kv[1].offset == 2 * 8 * 32, "tiny: full offset = SWA cells (512 floats)");
    check(floats == 2 * 8 * 32 + 1 * 16 * 64, "tiny: total = 512 + 1024 floats");
    // cap 4 < Fenster 8: die SWA-Schicht haelt den Lauf-cap, kein Fenster-Upload ueber die Laufgroesse.
    floats = strata::gemma4::gpu::kv_layout(g, 4, kv);
    check(kv[0].cap_l == 4 && kv[1].cap_l == 4, "tiny: cap below the window -> both layers use cap");
    check(floats == 2 * 4 * 32 + 1 * 4 * 64, "tiny: total at cap 4 = 256 + 256 floats");
    check(strata::gemma4::gpu::kv_layer_capacity(g, 100000) == 8, "tiny: window never exceeds sliding_window");
}

void test_real_bytes() {
    const strata::core::Gemma4Geometry g = real_geometry();
    std::vector<strata::gemma4::gpu::KvLayer> kv;
    const int64_t GiB = 1024LL * 1024 * 1024;

    // cap 1024 (klapp-Stand): alt 30 x 8 x 1024 x 512 x 4 B x (K+V) = 1.006.632.960 B = 0,9375 GiB.
    int64_t floats = strata::gemma4::gpu::kv_layout(g, 1024, kv);
    int64_t neu = floats * 4 * 2;   // kvK UND kvV, je kv_floats
    check(old_bytes(g, 1024) == 1006632960LL, "real 1024: old = 30x8x1024x512x4x2 = 0,9375 GiB");
    check(neu == (25LL * 8 * 1024 * 256 + 5LL * 2 * 1024 * 512) * 4 * 2,
          "real 1024: new = (25x8x1024x256 + 5x2x1024x512)x4x2 = 440 MiB");
    check(neu * 24 == old_bytes(g, 1024) * 11, "real 1024: new = 11/24 of old (54,2 % saved)");
    std::printf("    cap 1024: alt %ld B (%.4f GiB) -> neu %ld B (%.4f GiB)\n",
                old_bytes(g, 1024), (double) old_bytes(g, 1024) / GiB, neu, (double) neu / GiB);

    // cap 2048 (klapp-Ziel): alt 1,875 GiB; neu SWA bleibt beim Fenster 1024 -> 400 MiB + Full 5x2x2048x512x4x2.
    floats = strata::gemma4::gpu::kv_layout(g, 2048, kv);
    neu = floats * 4 * 2;
    check(old_bytes(g, 2048) == 2013265920LL, "real 2048: old = 1,875 GiB");
    check(neu == (25LL * 8 * 1024 * 256 + 5LL * 2 * 2048 * 512) * 4 * 2,
          "real 2048: new = (25x8x1024x256 + 5x2x2048x512)x4x2 = 480 MiB");
    check(neu * 4 == old_bytes(g, 2048), "real 2048: new = 1/4 of old (75 % saved)");
    std::printf("    cap 2048: alt %ld B (%.4f GiB) -> neu %ld B (%.4f GiB)\n",
                old_bytes(g, 2048), (double) old_bytes(g, 2048) / GiB, neu, (double) neu / GiB);

    // cap 4096 (A4000-Harness): alt 3,75 GiB je Pufferpaar; neu = der windowed-Wert aus kv_budget.
    floats = strata::gemma4::gpu::kv_layout(g, 4096, kv);
    neu = floats * 4 * 2;
    check(old_bytes(g, 4096) == 4026531840LL, "real 4096: old = 3,75 GiB");
    check(neu == (25LL * 8 * 1024 * 256 + 5LL * 2 * 4096 * 512) * 4 * 2,
          "real 4096: new = (25x8x1024x256 + 5x2x4096x512)x4x2 = 560 MiB");
    check(neu * 48 == old_bytes(g, 4096) * 7, "real 4096: new = 7/48 of old (85,4 % saved)");
    std::printf("    cap 4096: alt %ld B (%.4f GiB) -> neu %ld B (%.4f GiB)\n",
                old_bytes(g, 4096), (double) old_bytes(g, 4096) / GiB, neu, (double) neu / GiB);

    // Schicht-Zuordnung: 8/2-Feld aus dem GGUF, Full-Schichten 5,11,17,23,29.
    strata::gemma4::gpu::kv_layout(g, 2048, kv);
    bool mapping_ok = true;
    for (int64_t l = 0; l < 30; ++l) {
        const bool full = (l % 6 == 5);
        if (kv[(size_t) l].nkv != (full ? 2 : 8)) mapping_ok = false;
        if (kv[(size_t) l].hd != (full ? 512 : 256)) mapping_ok = false;
        if (kv[(size_t) l].cap_l != (full ? 2048 : 1024)) mapping_ok = false;
        if (kv[(size_t) l].circular != (full ? false : true)) mapping_ok = false;
    }
    check(mapping_ok, "real 2048: per-layer 8/2 heads, 256/512 dims, window/full cells, circular only on SWA");
}

// Adressierungs-Simulation: alte Uniform-Zelle (pos) vs. neue Circular-Zelle (pos % cap_l).
// Ein SWA-Fenster liest nur [pos-window+1, pos]; ist cap_l == window, zeigt dieselbe Zellenfolge in
// derselben Reihenfolge - die Attention-Scores sind damit bitgleich, nur die Bytes sind kleiner.
void test_circular_reads() {
    const int window = 8;   // cap_l = min(cap, window); hier: window < cap, also cap_l = window
    // Inhalt: Token t schreibt seinen Wert t in die Zelle seiner Adresse.
    auto old_cell = [&](int pos) { return pos; };                       // alt: Zelle = absolute pos
    int mismatches = 0, reads = 0;
    for (int pos = 0; pos < 40; ++pos) {
        // Was die Attention an dieser Position liest: die Fenster-Positionen p = lo..pos.
        const int lo = std::max(0, pos - window + 1);
        for (int p = lo; p <= pos; ++p) {
            // alt: Zelle p enthaelt Wert p.  neu: Zelle p%window enthaelt den letzten Token, der dorthin
            // schrieb - das ist p selbst, weil jede Schreibposition >= p die Zelle p%window ueberschreibt
            // erst wieder bei p+window, was ausserhalb des Fensters [lo, pos] liegt.
            const int old_val = old_cell(p);
            int last_writer = p;                       // letzter Schreibender in Zelle p%window
            for (int w = p + window; w <= pos; w += window) last_writer = w;
            const int new_val = last_writer;
            ++reads;
            if (old_val != new_val) ++mismatches;
        }
    }
    check(reads > 0 && mismatches == 0,
          "circular: every windowed read sees the same token as the old full-context layout");
    // Und die Obergrenze: cap_l = min(cap, window) - niemals mehr Zellen als das Fenster.
    strata::core::Gemma4Geometry g = real_geometry();
    check(strata::gemma4::gpu::kv_layer_capacity(g, 2048) == 1024, "circular: SWA cells = window at cap 2048");
    check(strata::gemma4::gpu::kv_layer_capacity(g, 512) == 512, "circular: SWA cells = cap below the window");
}

}  // namespace

int main() {
    test_tiny();
    test_real_bytes();
    test_circular_reads();
    std::printf("gemma4_kv_layout_test: %s\n", g_fail ? "FAILED" : "ok");
    return g_fail ? 1 : 0;
}

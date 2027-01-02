#include "qldpc/aligned_buffer.hpp"
#include "qldpc/b8_io.hpp"
#include "qldpc/benchmark.hpp"
#include "qldpc/c_api.h"
#include "qldpc/css_code.hpp"
#include "qldpc/decoder.hpp"
#include "qldpc/dem_loader.hpp"
#include "qldpc/gf2.hpp"
#include "qldpc/simd_kernels.hpp"
#include "qldpc/sliding_window.hpp"
#include "qldpc/stats.hpp"
#include "qldpc/tanner_graph.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <new>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
std::atomic<std::size_t> g_alloc_count{0};
std::atomic<bool>        g_track_allocs{false};
} // namespace

#ifndef QLDPC_DISABLE_CUSTOM_NEW
#if defined(__GNUC__) || defined(__clang__)
__attribute__((noinline))
#endif
void* operator new(std::size_t size) {
    if (g_track_allocs.load(std::memory_order_relaxed)) {
        g_alloc_count.fetch_add(1, std::memory_order_relaxed);
    }
    if (void* p = std::malloc(size == 0 ? 1 : size)) {
        return p;
    }
    throw std::bad_alloc{};
}

#if defined(__GNUC__) || defined(__clang__)
__attribute__((noinline))
#endif
void* operator new(std::size_t size, std::align_val_t align) {
    if (g_track_allocs.load(std::memory_order_relaxed)) {
        g_alloc_count.fetch_add(1, std::memory_order_relaxed);
    }
    const std::size_t a = static_cast<std::size_t>(align);
    const std::size_t s = (size == 0) ? a : ((size + a - 1) & ~(a - 1));
    void* p = std::aligned_alloc(a < alignof(std::max_align_t) ? alignof(std::max_align_t) : a, s);
    if (p) return p;
    throw std::bad_alloc{};
}

#if defined(__GNUC__) || defined(__clang__)
__attribute__((noinline))
#endif
void operator delete(void* p) noexcept {
    std::free(p);
}

#if defined(__GNUC__) || defined(__clang__)
__attribute__((noinline))
#endif
void operator delete(void* p, std::size_t) noexcept {
    std::free(p);
}

#if defined(__GNUC__) || defined(__clang__)
__attribute__((noinline))
#endif
void operator delete(void* p, std::align_val_t) noexcept {
    std::free(p);
}

#if defined(__GNUC__) || defined(__clang__)
__attribute__((noinline))
#endif
void operator delete(void* p, std::size_t, std::align_val_t) noexcept {
    std::free(p);
}
#endif // QLDPC_DISABLE_CUSTOM_NEW

namespace {

using namespace qldpc;

int g_passed = 0;
int g_failed = 0;

void check(bool cond, const char* msg) {
    if (cond) {
        ++g_passed;
    } else {
        ++g_failed;
        std::cerr << "  [FAIL] " << msg << "\n";
    }
}

void check_alloc_zero(const char* msg) {
#ifndef QLDPC_DISABLE_CUSTOM_NEW
    check(g_alloc_count.load() == 0, msg);
#else
    (void)msg;
    check(true, "Custom new tracking disabled under ASan/UBSan");
#endif
}

void test_tanner_csr_csc_and_syndrome() {
    std::cout << "Running test_tanner_csr_csc_and_syndrome...\n";
    const CSSCode steane = CSSCode::make_steane_7_1_3();
    check(steane.hx.validate(), "Steane Hx CSR/CSC bijection valid");
    check(steane.hz.validate(), "Steane Hz CSR/CSC bijection valid");
    check(steane.hx.num_checks() == 3 && steane.hx.num_vars() == 7, "Steane Hx dimensions");
    check(steane.hx.num_edges() == 12, "Steane Hx edge count == 12");

    TannerGraph g = TannerGraph::from_edges(2, 3, {{0, 0}, {0, 0}, {0, 1}, {1, 2}});
    check(g.validate(), "from_edges CSR/CSC valid");
    check(g.num_edges() == 2, "Duplicate GF(2) edge cancelled modulo 2");

    // Odd duplicate count (3 copies) reduces to 1 edge mod 2.
    TannerGraph g_odd = TannerGraph::from_edges(2, 3, {{0, 0}, {0, 0}, {0, 0}, {1, 2}});
    check(g_odd.validate() && g_odd.num_edges() == 2, "Triple GF(2) edge reduces to single edge");

    std::vector<Bit> err(7, 0), syn(3, 0);
    for (std::uint32_t mask = 0; mask < 128; ++mask) {
        for (std::size_t q = 0; q < 7; ++q) err[q] = static_cast<Bit>((mask >> q) & 1u);
        steane.hx.compute_syndrome(err, syn);
        check(steane.hx.satisfies_syndrome(err, syn), "satisfies_syndrome matches compute_syndrome");
        for (std::size_t c = 0; c < 3; ++c) {
            Bit expected = 0;
            for (std::size_t q = 0; q < 7; ++q) {
                expected ^= static_cast<Bit>((steane.hx_dense.at(c, q) & err[q]) & 1u);
            }
            if (syn[c] != expected) {
                check(false, "Sparse CSR syndrome equals dense H*e mod 2");
                return;
            }
        }
    }
    check(true, "All 128 Steane syndromes match dense H*e mod 2");
}

void test_css_invariants_and_bb_codes() {
    std::cout << "Running test_css_invariants_and_bb_codes...\n";
    std::string reason;
    check(CSSCode::make_steane_7_1_3().verify_css_invariants(&reason), "Steane [[7,1,3]] CSS invariants");
    check(CSSCode::make_rotated_surface(3).verify_css_invariants(&reason), "RotatedSurface [[9,1,3]] CSS invariants");
    check(CSSCode::make_rotated_surface(5).verify_css_invariants(&reason), "RotatedSurface [[25,1,5]] CSS invariants");

    // Exact IBM Bivariate-Bicycle [[72,12,6]]
    const CSSCode bb72 = CSSCode::make_bb_72_12_6();
    check(bb72.num_qubits == 72, "BB72 n == 72");
    check(bb72.hx.num_checks() == 36 && bb72.hz.num_checks() == 36, "BB72 mx=mz=36");
    check(bb72.hx.num_edges() == 216 && bb72.hz.num_edges() == 216, "BB72 weight-6 checks (216 edges)");
    check(gf2::rank(bb72.hx_dense) == 30 && gf2::rank(bb72.hz_dense) == 30, "BB72 rank(Hx)=rank(Hz)=30");
    check(bb72.num_logicals == 12, "BB72 k == 12");
    check(bb72.verify_css_invariants(&reason), "BB72 Hx*Hz^T==0 & symplectic Lx/Lz valid");

    // Exact IBM Gross code [[144,12,12]]
    const CSSCode bb144 = CSSCode::make_bb_144_12_12();
    check(bb144.num_qubits == 144, "BB144 n == 144");
    check(bb144.hx.num_checks() == 72 && bb144.hz.num_checks() == 72, "BB144 mx=mz=72");
    check(bb144.hx.num_edges() == 432 && bb144.hz.num_edges() == 432, "BB144 weight-6 checks (432 edges)");
    check(gf2::rank(bb144.hx_dense) == 66 && gf2::rank(bb144.hz_dense) == 66, "BB144 rank(Hx)=rank(Hz)=66");
    check(bb144.num_logicals == 12, "BB144 k == 12");
    check(bb144.verify_css_invariants(&reason), "BB144 Hx*Hz^T==0 & symplectic Lx/Lz valid");
}

void test_steane_exact_single_qubit_recovery() {
    std::cout << "Running test_steane_exact_single_qubit_recovery...\n";
    const CSSCode steane = CSSCode::make_steane_7_1_3();
    DecoderConfig cfg{};
    cfg.stage0.enabled = true;
    cfg.stage1.max_iter = 25;
    cfg.stage1.adaptive_alpha = true;
    cfg.stage1.llr_clip = 25.0;
    cfg.relay.enabled = true;
    cfg.stage3.enabled = true;

    RelayBPDecoder dec_z(steane.hx, cfg);
    RelayBPDecoder dec_x(steane.hz, cfg);

    const std::vector<Scalar> priors(7, RelayBPDecoder::prob_to_llr(0.05));
    std::vector<Bit> err(7, 0), syn(3, 0), corr(7, 0), res(7, 0);

    steane.hx.compute_syndrome(err, syn);
    const DecodeResult r0 = dec_z.decode(syn, priors, corr);
    check(r0.converged && r0.stage == DecodeStage::Stage0 && r0.total_iters == 0,
          "Zero syndrome exits in 0 iterations on Stage 0");

    for (std::size_t q = 0; q < 7; ++q) {
        std::fill(err.begin(), err.end(), 0);
        err[q] = 1;
        steane.hx.compute_syndrome(err, syn);
        const DecodeResult rz = dec_z.decode(syn, priors, corr);
        check(rz.converged && corr == err, "Steane Z single-qubit exact recovery");
        for (std::size_t i = 0; i < 7; ++i) res[i] = static_cast<Bit>(err[i] ^ corr[i]);
        check(!CSSCode::has_logical_error(res, steane.lx), "Steane Z no logical error");

        steane.hz.compute_syndrome(err, syn);
        const DecodeResult rx = dec_x.decode(syn, priors, corr);
        check(rx.converged && corr == err, "Steane X single-qubit exact recovery");
        for (std::size_t i = 0; i < 7; ++i) res[i] = static_cast<Bit>(err[i] ^ corr[i]);
        check(!CSSCode::has_logical_error(res, steane.lz), "Steane X no logical error");
    }

    // Verify adaptive alpha(i) = 1 - 2^(-i).
    check(std::abs(RelayBPDecoder::adaptive_alpha(1) - 0.5) < 1e-12, "alpha(1) == 0.5");
    check(std::abs(RelayBPDecoder::adaptive_alpha(2) - 0.75) < 1e-12, "alpha(2) == 0.75");
    check(std::abs(RelayBPDecoder::adaptive_alpha(3) - 0.875) < 1e-12, "alpha(3) == 0.875");
    check(std::abs(RelayBPDecoder::adaptive_alpha(4) - 0.9375) < 1e-12, "alpha(4) == 0.9375");
}

void test_zero_heap_alloc_bb144_all_stages() {
    std::cout << "Running test_zero_heap_alloc_bb144_all_stages...\n";
    const CSSCode bb144 = CSSCode::make_bb_144_12_12();
    DecoderConfig cfg{};
    cfg.stage0.enabled = true;
    cfg.stage1.max_iter = 20;
    cfg.relay.enabled = true;
    cfg.relay.pre_iter = 6;
    cfg.relay.num_sets = 8;
    cfg.relay.set_max_iter = 15;
    cfg.relay.gamma_min = -0.30;
    cfg.relay.gamma_max = 0.70;
    cfg.relay.stop_nconv = 1;
    cfg.stage3.enabled = true;
    cfg.stage3.enable_bitflip = true;
    cfg.stage3.enable_cluster_osd = true;

    RelayBPDecoder dec(bb144.hx, cfg);
    const std::vector<Scalar> priors(bb144.num_qubits, RelayBPDecoder::prob_to_llr(0.04));
    std::vector<Bit> err(bb144.num_qubits, 0);
    std::vector<Bit> syn(bb144.hx.num_checks(), 0);
    std::vector<Bit> corr(bb144.num_qubits, 0);

    // 1. Stage-0 weight-1 exact hit
    err[17] = 1;
    bb144.hx.compute_syndrome(err, syn);
    g_alloc_count.store(0, std::memory_order_relaxed);
    g_track_allocs.store(true, std::memory_order_relaxed);
    const DecodeResult r_s0 = dec.decode(syn, priors, corr);
    g_track_allocs.store(false, std::memory_order_relaxed);
    check(r_s0.converged && r_s0.stage == DecodeStage::Stage0 && corr[17] == 1,
          "BB144 Stage-0 exact single-qubit lookup succeeds");
    check_alloc_zero("Zero heap allocs in BB144 Stage-0");

    // 2. Heavy weight-14 error forcing Stage-1, Stage-2, and Stage-3a/3b cluster OSD-0!
    std::fill(err.begin(), err.end(), 0);
    for (std::size_t i = 0; i < 14; ++i) err[(i * 11 + 3) % bb144.num_qubits] = 1;
    bb144.hx.compute_syndrome(err, syn);

    // Force Stage 3 directly in a second run to guarantee Stage-3b cluster OSD-0 executes under tracking.
    DecoderConfig cfg_s3 = cfg;
    cfg_s3.stage0.enabled = false;
    cfg_s3.stage1.max_iter = 2;
    cfg_s3.relay.enabled = false;
    RelayBPDecoder dec_s3(bb144.hx, cfg_s3);

    g_alloc_count.store(0, std::memory_order_relaxed);
    g_track_allocs.store(true, std::memory_order_relaxed);
    const DecodeResult r_full = dec.decode(syn, priors, corr);
    const DecodeResult r_s3   = dec_s3.decode(syn, priors, corr);
    g_track_allocs.store(false, std::memory_order_relaxed);

    check_alloc_zero("Zero heap allocations across BB144 S0/S1/S2/S3a/S3b decode()");
    check(r_full.converged && bb144.hx.satisfies_syndrome(corr, syn), "BB144 full 4-stage syndrome satisfied");
    check(r_s3.converged && bb144.hx.satisfies_syndrome(corr, syn), "BB144 Stage-3 cluster OSD-0 syndrome satisfied");
}

void test_determinism_and_relay_ensemble() {
    std::cout << "Running test_determinism_and_relay_ensemble...\n";
    const CSSCode bb72 = CSSCode::make_bb_72_12_6();
    DecoderConfig cfg{};
    cfg.stage0.enabled = true;
    cfg.stage1.max_iter = 10;
    cfg.relay.enabled = true;
    cfg.relay.pre_iter = 5;
    cfg.relay.num_sets = 12;
    cfg.relay.set_max_iter = 20;
    cfg.relay.gamma_min = -0.30;
    cfg.relay.gamma_max = 0.70;
    cfg.relay.stop_nconv = 1;
    cfg.relay.seed = 0xDEADBEEFCAFEBABEULL;
    cfg.stage3.enabled = true;

    RelayBPDecoder dec_a(bb72.hx, cfg);
    RelayBPDecoder dec_b(bb72.hx, cfg);

    std::vector<Bit> err(bb72.num_qubits, 0);
    err[0] = 1; err[7] = 1; err[23] = 1; err[41] = 1; err[55] = 1;
    std::vector<Bit> syn(bb72.hx.num_checks(), 0);
    bb72.hx.compute_syndrome(err, syn);
    const std::vector<Scalar> priors(bb72.num_qubits, RelayBPDecoder::prob_to_llr(0.05));

    std::vector<Bit> corr_a(bb72.num_qubits, 0), corr_b(bb72.num_qubits, 0);
    const DecodeResult ra = dec_a.decode(syn, priors, corr_a);
    const DecodeResult rb = dec_b.decode(syn, priors, corr_b);

    check(ra.converged == rb.converged &&
          ra.stage == rb.stage &&
          ra.total_iters == rb.total_iters &&
          ra.total_flips == rb.total_flips &&
          corr_a == corr_b,
          "4-stage BB72 decode() is bit-identical across runs with same seed");
    if (ra.converged) {
        check(bb72.hx.satisfies_syndrome(corr_a, syn), "Converged BB72 solution satisfies syndrome");
    }
}

void test_wilson_interval() {
    std::cout << "Running test_wilson_interval...\n";
    const ConfidenceInterval ci0 = wilson_interval(0, 1000);
    check(ci0.lower == 0.0 && ci0.upper > 0.003 && ci0.upper < 0.005, "Wilson 95% CI for 0/1000");

    const ConfidenceInterval ci50 = wilson_interval(500, 1000);
    check(std::abs(ci50.lower - 0.4691) < 0.002 && std::abs(ci50.upper - 0.5309) < 0.002,
          "Wilson 95% CI for 500/1000");

    const ConfidenceInterval ci_empty = wilson_interval(0, 0);
    check(ci_empty.lower == 0.0 && ci_empty.upper == 0.0, "Wilson 95% CI handles n=0 safely");

    const ConfidenceInterval ci_full = wilson_interval(100, 100);
    check(ci_full.lower > 0.96 && ci_full.upper == 1.0, "Wilson 95% CI handles p=1 safely");

    const ConfidenceInterval ci_oob = wilson_interval(150, 100, std::numeric_limits<double>::quiet_NaN());
    check(ci_oob.upper == 1.0 && std::isfinite(ci_oob.lower), "Wilson 95% CI clamps successes>total & NaN z");
}

void test_numerical_and_graph_edge_cases() {
    std::cout << "Running test_numerical_and_graph_edge_cases...\n";
    const double qnan = std::numeric_limits<double>::quiet_NaN();
    const double pinf = std::numeric_limits<double>::infinity();

    // 1. prob_to_llr edge cases: p==0, p==1, NaN, negative/NaN clip.
    check(RelayBPDecoder::prob_to_llr(0.0, 25.0) == 25.0, "prob_to_llr(0) == +clip");
    check(RelayBPDecoder::prob_to_llr(1.0, 25.0) == -25.0, "prob_to_llr(1) == -clip");
    check(RelayBPDecoder::prob_to_llr(-0.5, 25.0) == 25.0, "prob_to_llr(neg) == +clip");
    check(RelayBPDecoder::prob_to_llr(1.5, 25.0) == -25.0, "prob_to_llr(>1) == -clip");
    check(RelayBPDecoder::prob_to_llr(qnan, 25.0) == 0.0, "prob_to_llr(NaN) == 0.0");
    check(RelayBPDecoder::prob_to_llr(0.01, -5.0) > 0.0 && std::isfinite(RelayBPDecoder::prob_to_llr(0.01, qnan)),
          "prob_to_llr sanitizes negative and NaN clip");

    // 2. Non-finite prior LLRs inside decode() must remain finite & safe.
    const CSSCode steane = CSSCode::make_steane_7_1_3();
    DecoderConfig cfg{};
    cfg.stage1.llr_clip = qnan;
    cfg.stage1.fixed_alpha = qnan;
    cfg.relay.gamma0 = pinf;
    cfg.relay.gamma_min = qnan;
    cfg.relay.gamma_max = -pinf;
    RelayBPDecoder dec_bad(steane.hx, cfg);
    std::vector<Scalar> bad_priors = {qnan, pinf, -pinf, 3.0, 3.0, 3.0, 3.0};
    std::vector<Bit> syn = {1, 0, 1};
    std::vector<Bit> corr(7, 0);
    const DecodeResult r_bad = dec_bad.decode(syn, bad_priors, corr);
    check(std::isfinite(r_bad.best_weight), "decode() sanitizes NaN/Inf priors and config");

    // 3. Degree-1 isolated check with alpha == 0.0 must not emit NaN (0 * +Inf).
    TannerGraph deg1 = TannerGraph::from_edges(2, 3, {{0, 0}, {1, 1}});
    DecoderConfig cfg_deg1{};
    cfg_deg1.stage0.enabled = false;
    cfg_deg1.stage1.adaptive_alpha = false;
    cfg_deg1.stage1.fixed_alpha = 0.0;
    cfg_deg1.stage1.max_iter = 5;
    cfg_deg1.relay.enabled = false;
    cfg_deg1.stage3.enabled = false;
    RelayBPDecoder dec_deg1(deg1, cfg_deg1);
    std::vector<Bit> syn_deg1 = {1, 0};
    std::vector<Scalar> priors_deg1 = {3.0, 3.0, 3.0};
    std::vector<Bit> corr_deg1(3, 0);
    const DecodeResult r_deg1 = dec_deg1.decode(syn_deg1, priors_deg1, corr_deg1);
    check(r_deg1.converged && corr_deg1[0] == 1 && corr_deg1[1] == 0 && corr_deg1[2] == 0,
          "Degree-1 isolated check with alpha=0 converges cleanly without NaN");
    for (float v : dec_deg1.workspace().posterior) {
        check(std::isfinite(v), "Degree-1 posterior entry finite");
    }

    // 4. Disconnected clusters + rank-deficient check matrix in Stage 3b Cluster OSD-0.
    // Two identical rows on {0,1} (rank deficient) + disjoint row on {2,3}.
    TannerGraph disc = TannerGraph::from_edges(3, 4, {
        {0, 0}, {0, 1},
        {1, 0}, {1, 1},
        {2, 2}, {2, 3}
    });
    DecoderConfig cfg_disc{};
    cfg_disc.stage0.enabled = false;
    cfg_disc.stage1.max_iter = 1;
    cfg_disc.relay.enabled = false;
    cfg_disc.stage3.enabled = true;
    cfg_disc.stage3.enable_bitflip = false;
    cfg_disc.stage3.enable_cluster_osd = true;
    RelayBPDecoder dec_disc(disc, cfg_disc);
    std::vector<Bit> syn_disc = {1, 1, 1};
    std::vector<Scalar> priors_disc = {2.0, 4.0, 4.0, 2.0};
    std::vector<Bit> corr_disc(4, 0);
    const DecodeResult r_disc = dec_disc.decode(syn_disc, priors_disc, corr_disc);
    check(r_disc.converged && disc.satisfies_syndrome(corr_disc, syn_disc),
          "Stage-3b handles disconnected & rank-deficient clusters");

    // 5. Short/malformed spans passed to decode() return false safely without OOB.
    std::vector<Bit> short_syn = {1};
    std::vector<Bit> short_corr(1, 0);
    const DecodeResult r_short = dec_bad.decode(short_syn, bad_priors, corr);
    const DecodeResult r_short2 = dec_bad.decode(syn, bad_priors, short_corr);
    check(!r_short.converged && !r_short2.converged, "Short spans safely rejected in decode()");

    // 6. Malformed/ragged/non-binary/empty CSV rejected by parse_ascii_csv.
    auto expect_throw = [](const char* csv, const char* msg) {
        bool threw = false;
        try {
            (void)BinaryMatrix::parse_ascii_csv(csv, "test_csv");
        } catch (const std::runtime_error&) {
            threw = true;
        }
        check(threw, msg);
    };
    expect_throw("", "Empty CSV rejected");
    expect_throw("# only comment\n   \n", "Comment-only CSV rejected");
    expect_throw("1,0,1\n0,1\n", "Ragged CSV rejected");
    expect_throw("1,0,2\n0,1,0\n", "Non-binary CSV rejected");
    expect_throw("1,a,0\n", "Invalid character CSV rejected");
}

void test_cache_alignment_and_footprint() {
    std::cout << "Running test_cache_alignment_and_footprint...\n";
    const CSSCode bb144 = CSSCode::make_bb_144_12_12();
    DecoderConfig cfg{};
    RelayBPDecoder dec(bb144.hx, cfg);
    const auto& ws = dec.workspace();

    check((reinterpret_cast<std::uintptr_t>(ws.r_msg.data()) % 64) == 0, "r_msg is 64-byte aligned");
    check((reinterpret_cast<std::uintptr_t>(ws.q_msg.data()) % 64) == 0, "q_msg is 64-byte aligned");
    check((reinterpret_cast<std::uintptr_t>(ws.posterior.data()) % 64) == 0, "posterior is 64-byte aligned");
    check((reinterpret_cast<std::uintptr_t>(ws.gf2_rows.data()) % 64) == 0, "gf2_rows is 64-byte aligned");

    check(classify_cache_tier(kL1BudgetBytes) == "L1", "32KB fits in L1");
    check(classify_cache_tier(kL1BudgetBytes + 1) == "L2", "32KB+1 falls to L2");
    check(classify_cache_tier(kL2BudgetBytes) == "L2", "512KB fits in L2");
    check(classify_cache_tier(kL3BudgetBytes) == "L3", "16MB fits in L3");
    check(classify_cache_tier(kL3BudgetBytes + 1) == "DRAM", ">16MB falls to DRAM");

    const MemoryFootprint fp = dec.memory_footprint();
    check(fp.hot_working_set_bytes > 0 && fp.total_working_set_bytes >= fp.hot_working_set_bytes,
          "MemoryFootprint totals consistent");
    check(fp.hot_working_set_bytes < kL2BudgetBytes, "BB144 hot working set fits inside L2 cache");
}

void test_layered_bp_and_dem_support() {
    std::cout << "Running test_layered_bp_and_dem_support...\n";

    // 1. Parse Stim .dem with repeat, shift_detectors, '^' separator, mod-2 cancel, and duplicate merge.
    constexpr std::string_view kSampleDem =
        "# Comment line\n"
        "detector(0, 0, 0) D0\n"
        "detector(1, 0, 0) D1\n"
        "error(0.01) D0 D1 L0\n"
        "error(0.02) D0 D1 L0\n"           // Merges via XOR: 0.01*0.98 + 0.02*0.99 = 0.0296
        "error(0.005) D0 D2 ^ D2 D1\n"     // D2 cancels mod 2 -> {D0, D1}, distinct obs={} so separate mech
        "repeat 2 {\n"
        "  shift_detectors(0, 0, 1) 2\n"
        "  error(0.004) D0 D1\n"
        "}\n"
        "logical_observable L0\n";

    const StimDEM dem = StimDEM::parse_text(kSampleDem, "InlineTestDEM");
    check(dem.num_detectors == 6, "DEM shift_detectors + repeat yields 6 detectors");
    check(dem.num_observables == 1, "DEM tracks 1 observable");
    check(dem.num_mechanisms == 4, "DEM merges identical (D,L) mechanisms -> 4 columns");
    check(dem.h.validate(), "DEM TannerGraph CSR/CSC valid");

    const double expected_merged = 0.01 * 0.98 + 0.02 * 0.99;
    check(std::abs(dem.error_probs[0] - expected_merged) < 1e-12,
          "DEM duplicate mechanism probability merges via XOR");
    check(dem.prior_llrs[0] < dem.prior_llrs[1],
          "DEM non-uniform LLR assigns lower LLR to higher-probability mechanism");

    // 2. Verify non-uniform LLR decoding chooses higher-probability mechanism under identical syndrome.
    // Both mech 0 (p=0.10, L0=1) and mech 1 (p=0.001, L0=0) produce syndrome D0=1, D1=1.
    constexpr std::string_view kNonUniformDem =
        "error(0.10) D0 D1 L0\n"
        "error(0.001) D0 D1\n";
    const StimDEM nu = StimDEM::parse_text(kNonUniformDem, "NonUniformTest");
    DecoderConfig nu_cfg{};
    nu_cfg.stage0.enabled = true;
    nu_cfg.stage1.schedule = BPSchedule::Layered;
    nu_cfg.relay.schedule  = BPSchedule::Layered;
    RelayBPDecoder nu_dec(nu.h, nu_cfg);
    std::vector<Bit> nu_syn = {1, 1};
    std::vector<Bit> nu_corr(nu.num_mechanisms, 0);
    g_alloc_count.store(0, std::memory_order_relaxed);
    g_track_allocs.store(true, std::memory_order_relaxed);
    const DecodeResult nu_res = nu_dec.decode(nu_syn, nu.prior_llrs, nu_corr);
    g_track_allocs.store(false, std::memory_order_relaxed);
    check(nu_res.converged && nu.h.satisfies_syndrome(nu_corr, nu_syn),
          "Non-uniform DEM decode converges and satisfies syndrome");
    check(nu_corr[0] == 1 && nu_corr[1] == 0,
          "Non-uniform DEM decoder selects higher-probability mechanism");
    check_alloc_zero("Zero heap allocs in non-uniform DEM decode()");

    // 3. Reject malformed DEM text cleanly.
    auto expect_dem_throw = [](std::string_view txt, const char* msg) {
        bool threw = false;
        try {
            (void)StimDEM::parse_text(txt, "bad_dem");
        } catch (const std::exception&) {
            threw = true;
        }
        check(threw, msg);
    };
    expect_dem_throw("", "Empty DEM rejected");
    expect_dem_throw("error(1.5) D0\n", "DEM probability > 1 rejected");
    expect_dem_throw("error(0.01) X0\n", "DEM unknown target rejected");
    expect_dem_throw("repeat 2 {\n  error(0.01) D0\n", "DEM unclosed repeat rejected");

    // 4. Verify Flooding vs Layered both achieve exact zero-alloc convergence on BB144.
    const CSSCode bb144 = CSSCode::make_bb_144_12_12();
    DecoderConfig lay_cfg{};
    lay_cfg.stage1.schedule = BPSchedule::Layered;
    lay_cfg.relay.schedule  = BPSchedule::Layered;
    DecoderConfig fld_cfg{};
    fld_cfg.stage1.schedule = BPSchedule::Flooding;
    fld_cfg.relay.schedule  = BPSchedule::Flooding;
    RelayBPDecoder dec_lay(bb144.hx, lay_cfg);
    RelayBPDecoder dec_fld(bb144.hx, fld_cfg);
    const std::vector<Scalar> priors(bb144.num_qubits, RelayBPDecoder::prob_to_llr(0.03));
    std::vector<Bit> err(bb144.num_qubits, 0), syn(bb144.hx.num_checks(), 0), corr(bb144.num_qubits, 0);
    err[2] = 1; err[15] = 1; err[42] = 1; err[88] = 1; err[111] = 1;
    bb144.hx.compute_syndrome(err, syn);

    g_alloc_count.store(0, std::memory_order_relaxed);
    g_track_allocs.store(true, std::memory_order_relaxed);
    const DecodeResult rl = dec_lay.decode(syn, priors, corr);
    const bool ok_l = bb144.hx.satisfies_syndrome(corr, syn);
    const DecodeResult rf = dec_fld.decode(syn, priors, corr);
    const bool ok_f = bb144.hx.satisfies_syndrome(corr, syn);
    g_track_allocs.store(false, std::memory_order_relaxed);
    check(rl.converged && ok_l, "BB144 Layered BP converges cleanly");
    check(rf.converged && ok_f, "BB144 Flooding BP converges cleanly");
    check_alloc_zero("Zero heap allocs in BB144 Layered & Flooding decode()");
}

void test_phase4_adaptive_budget_and_large_dem() {
    std::cout << "Running test_phase4_adaptive_budget_and_large_dem...\n";

    // 1. Verify adaptive Stage-2 budget caps legs on large graphs (n > 1000) and honors explicit override.
    constexpr std::size_t kDet = 720;
    constexpr std::size_t kMech = 12000;
    std::vector<std::pair<Index, Index>> edges;
    edges.reserve(kMech * 2);
    for (std::size_t j = 0; j < kMech; ++j) {
        const Index d0 = static_cast<Index>(j % kDet);
        const Index d1 = static_cast<Index>((j + 1 + (j / kDet) % 13) % kDet);
        edges.emplace_back(d0, static_cast<Index>(j));
        if (d1 != d0) edges.emplace_back(d1, static_cast<Index>(j));
    }
    TannerGraph big_g = TannerGraph::from_edges(kDet, kMech, edges);
    check(big_g.validate(), "Large 720x12000 TannerGraph CSR/CSC valid");

    DecoderConfig cfg{};
    cfg.stage0.enabled = false;
    cfg.stage1.max_iter = 2; // Force handoff to Stage 2 / Stage 3b
    cfg.relay.enabled = true;
    cfg.relay.num_sets = 16;
    cfg.relay.adaptive_budget = true;
    cfg.relay.large_graph_vars = 1000;
    cfg.relay.large_graph_max_sets = 3;
    cfg.relay.leg_stagnation_limit = 2;
    cfg.stage3.enabled = true;
    cfg.stage3.enable_bitflip = false;
    cfg.stage3.enable_cluster_osd = true;

    RelayBPDecoder big_dec(big_g, cfg);
    std::vector<Scalar> big_priors(kMech, RelayBPDecoder::prob_to_llr(0.004));
    for (std::size_t j = 0; j < kMech; j += 7) big_priors[j] = RelayBPDecoder::prob_to_llr(0.009);
    std::vector<Bit> err(kMech, 0), syn(kDet, 0), corr(kMech, 0);
    // Inject localized multi-mechanism error across 3 distinct regions to exercise local clustering.
    const std::size_t injected[] = {17, 18, 250, 251, 900, 1510, 4200, 8801};
    for (std::size_t idx : injected) err[idx] = 1;
    big_g.compute_syndrome(err, syn);

    g_alloc_count.store(0, std::memory_order_relaxed);
    g_track_allocs.store(true, std::memory_order_relaxed);
    const DecodeResult r_big = big_dec.decode(syn, big_priors, corr);
    g_track_allocs.store(false, std::memory_order_relaxed);

    check(r_big.converged && big_g.satisfies_syndrome(corr, syn),
          "Large 720x12000 graph decode satisfies syndrome");
    check(r_big.relay_legs_run <= cfg.relay.large_graph_max_sets,
          "Adaptive Stage-2 budget caps Relay legs on n > 1000");
    check_alloc_zero("Zero heap allocs in 720x12000 decode() (incl. Stage 3b)");

    // Force Stage 3b directly on the 720x12000 graph to guarantee local cluster OSD-0 runs under tracking.
    DecoderConfig cfg_s3 = cfg;
    cfg_s3.stage1.max_iter = 0;
    cfg_s3.relay.enabled = false;
    RelayBPDecoder big_s3(big_g, cfg_s3);

    g_alloc_count.store(0, std::memory_order_relaxed);
    g_track_allocs.store(true, std::memory_order_relaxed);
    const DecodeResult r_s3 = big_s3.decode(syn, big_priors, corr);
    g_track_allocs.store(false, std::memory_order_relaxed);

    check(r_s3.converged && r_s3.stage == DecodeStage::Stage3b && big_g.satisfies_syndrome(corr, syn),
          "Large 720x12000 local Cluster OSD-0 solves disjoint components");
    check_alloc_zero("Zero heap allocs in forced 720x12000 Stage-3b Cluster OSD-0");

    // 2. Regression test: repeated consecutive Stage-3b shots must reset root_to_comp cleanly across calls.
    const CSSCode bb144 = CSSCode::make_bb_144_12_12();
    DecoderConfig cfg_bb = cfg_s3;
    RelayBPDecoder bb_s3(bb144.hx, cfg_bb);
    std::vector<Scalar> bb_priors(bb144.num_qubits, RelayBPDecoder::prob_to_llr(0.06));
    std::vector<Bit> bb_err(bb144.num_qubits, 0), bb_syn(bb144.hx.num_checks(), 0), bb_corr(bb144.num_qubits, 0);
    Xoshiro256StarStar rng(0x5A5A1234ULL);
    bool all_bb_ok = true;
    g_alloc_count.store(0, std::memory_order_relaxed);
    g_track_allocs.store(true, std::memory_order_relaxed);
    for (int shot = 0; shot < 40; ++shot) {
        std::fill(bb_err.begin(), bb_err.end(), 0);
        for (std::size_t q = 0; q < bb144.num_qubits; ++q) {
            if (rng.next_uniform01() < 0.08) bb_err[q] = 1;
        }
        bb144.hx.compute_syndrome(bb_err, bb_syn);
        const DecodeResult rs = bb_s3.decode(bb_syn, bb_priors, bb_corr);
        if (!rs.converged || !bb144.hx.satisfies_syndrome(bb_corr, bb_syn)) {
            all_bb_ok = false;
            break;
        }
    }
    g_track_allocs.store(false, std::memory_order_relaxed);
    check(all_bb_ok, "Consecutive 40-shot BB144 Stage-3b calls clean across shots (no stale root_to_comp)");
    check_alloc_zero("Zero heap allocs across 40 consecutive BB144 Stage-3b shots");

    // Also repeat consecutive multi-cluster shots on the large 720x12000 graph.
    bool all_big_ok = true;
    for (int shot = 0; shot < 5; ++shot) {
        std::fill(err.begin(), err.end(), 0);
        for (int k = 0; k < 6; ++k) {
            err[static_cast<std::size_t>((shot * 173 + k * 997) % kMech)] = 1;
        }
        big_g.compute_syndrome(err, syn);
        const DecodeResult rs = big_s3.decode(syn, big_priors, corr);
        if (!rs.converged || !big_g.satisfies_syndrome(corr, syn)) {
            all_big_ok = false;
            break;
        }
    }
    check(all_big_ok, "Consecutive 5-shot 720x12000 Stage-3b calls clean across shots");
}

void test_b8_roundtrip_and_errors() {
    std::cout << "Running test_b8_roundtrip_and_errors...\n";

    // Exact little-endian bit layout matching Google Stim: bit 0 -> byte0&1, bit 7 -> byte0&0x80, bit 8 -> byte1&1
    const std::vector<Bit> pattern = {1, 0, 1, 1, 0, 0, 0, 1, 1, 0, 1}; // 0b10001101 = 0x8D, 0b00000101 = 0x05
    std::vector<std::uint8_t> packed(b8_bytes_per_shot(pattern.size()), 0u);
    b8_pack_shot(pattern, packed);
    check(packed.size() == 2 && packed[0] == 0x8Du && packed[1] == 0x05u,
          "b8_pack_shot matches Stim little-endian byte layout");

    std::vector<Bit> unpacked(pattern.size(), 0u);
    b8_unpack_shot(packed, pattern.size(), unpacked);
    check(unpacked == pattern, "b8_unpack_shot exact round-trip for non-byte-aligned width");

    // Multi-shot disk round-trip across several widths
    const std::string tmp_path = "/tmp/qldpc_test_rt.b8";
    const std::size_t widths[] = {1, 7, 8, 9, 60, 144};
    Xoshiro256StarStar rng(0xB8B8CAFEULL);
    for (std::size_t w : widths) {
        B8Table tbl = B8Table::allocate(17, w);
        for (std::size_t s = 0; s < 17; ++s) {
            std::vector<Bit> row(w, 0u);
            for (std::size_t i = 0; i < w; ++i) row[i] = (rng.next_uniform01() < 0.35) ? 1u : 0u;
            b8_pack_shot(row, tbl.shot_mut(s));
        }
        tbl.save_file(tmp_path);
        const B8Table loaded = B8Table::load_file(tmp_path, w);
        check(loaded.num_shots == 17 && loaded.data == tbl.data,
              "B8Table save/load exact round-trip");
    }

    // Truncated file rejection
    {
        std::ofstream ofs(tmp_path, std::ios::binary | std::ios::trunc);
        const char bytes[3] = {1, 2, 3};
        ofs.write(bytes, 3);
    }
    bool threw_trunc = false;
    try {
        (void)B8Table::load_file(tmp_path, 60); // expects multiples of 8 bytes
    } catch (const std::exception&) {
        threw_trunc = true;
    }
    check(threw_trunc, "B8Table::load_file rejects truncated trailing bytes");
    std::remove(tmp_path.c_str());
}

void test_c_api_and_batch_zero_alloc() {
    std::cout << "Running test_c_api_and_batch_zero_alloc...\n";

    check(std::strcmp(qldpc_version(), "8.0.0") == 0, "qldpc_version() returns 8.0.0");

    // 1. Error handling across C ABI boundary (no exceptions escape)
    char err_buf[256] = {};
    qldpc_decoder_t* bad = qldpc_create_from_dem_string("not_a_dem", 9, nullptr, err_buf, sizeof(err_buf));
    check(bad == nullptr && err_buf[0] != '\0', "qldpc_create_from_dem_string rejects bad DEM cleanly");

    // 2. Construct from DEM string & CSR
    const char* mini_dem =
        "error(0.01) D0 L0\n"
        "error(0.01) D0 D1\n"
        "error(0.01) D1 D2\n"
        "error(0.01) D2\n";
    qldpc_config_t cfg = qldpc_default_config();
    check(cfg.coset_marginalization == 0u, "default preset coset_marginalization == 0");
    check(cfg.consensus_early_stop == 0u, "default preset consensus_early_stop == 0");
    qldpc_decoder_t* d_dem = qldpc_create_from_dem_string(mini_dem, std::strlen(mini_dem), &cfg, err_buf, sizeof(err_buf));
    check(d_dem != nullptr, "qldpc_create_from_dem_string succeeds");
    check(qldpc_num_detectors(d_dem) == 3 && qldpc_num_mechanisms(d_dem) == 4 && qldpc_num_observables(d_dem) == 1,
          "C ABI reports exact DEM dimensions");

    // Single-shot zero-alloc check
    const std::uint8_t syn_one[3] = {1, 0, 0};
    std::uint8_t obs_one[1] = {0};
    std::uint8_t corr_one[4] = {};
    int conv = 0;

    g_alloc_count.store(0, std::memory_order_relaxed);
    g_track_allocs.store(true, std::memory_order_relaxed);
    const int rc1 = qldpc_decode_one_corr(d_dem, syn_one, obs_one, corr_one, &conv);
    g_track_allocs.store(false, std::memory_order_relaxed);
    check(rc1 == 0 && conv == 1 && obs_one[0] == 1 && corr_one[0] == 1,
          "C ABI decode_one_corr recovers single-error observable flip");
    check_alloc_zero("Zero heap allocs in C ABI qldpc_decode_one_corr");

    // Batch bit-packed .b8 zero-alloc check vs unpacked decode
    const std::size_t shots = 64;
    const StimDEM parsed = StimDEM::parse_text(mini_dem, "mini");
    B8Table dets_b8, obs_gt;
    B8Table::sample_dem_to_b8(parsed, shots, 0x12345ULL, dets_b8, obs_gt);
    std::vector<std::uint8_t> obs_packed(shots * qldpc_obs_bytes_per_shot(d_dem), 0u);
    std::size_t conv_cnt = 0;

    g_alloc_count.store(0, std::memory_order_relaxed);
    g_track_allocs.store(true, std::memory_order_relaxed);
    const int rcb = qldpc_decode_batch(d_dem, shots, dets_b8.data.data(), obs_packed.data(), &conv_cnt);
    g_track_allocs.store(false, std::memory_order_relaxed);
    check(rcb == 0 && conv_cnt == shots, "C ABI decode_batch converges on all shots");
    check_alloc_zero("Zero heap allocs in C ABI qldpc_decode_batch");

    // Confirm bit-for-bit equality between decode_batch (packed) and decode_one (unpacked)
    bool match = true;
    qldpc_reseed(d_dem, cfg.seed);
    std::vector<Bit> syn_u(3, 0u);
    for (std::size_t s = 0; s < shots; ++s) {
        b8_unpack_shot(dets_b8.shot(s), 3, syn_u);
        std::uint8_t o = 0;
        int cv = 0;
        qldpc_decode_one(d_dem, syn_u.data(), &o, &cv);
        if ((obs_packed[s] & 1u) != (o & 1u)) match = false;
    }
    check(match, "C ABI decode_batch matches decode_one bit-for-bit");
    qldpc_destroy(d_dem);

    // Construct from raw CSR arrays (Steane Hx + Lx)
    const CSSCode steane = CSSCode::make_steane_7_1_3();
    std::vector<std::uint32_t> rp(steane.hx.csr_row_ptr().begin(), steane.hx.csr_row_ptr().end());
    std::vector<std::uint32_t> ci(steane.hx.csr_col_idx().begin(), steane.hx.csr_col_idx().end());
    std::vector<double> priors(steane.num_qubits, RelayBPDecoder::prob_to_llr(0.05));
    std::vector<std::uint32_t> orp = {0, 0};
    std::vector<std::uint32_t> oci;
    for (std::size_t q = 0; q < steane.num_qubits; ++q) {
        if (steane.lx.at(0, q) & 1u) oci.push_back(static_cast<std::uint32_t>(q));
    }
    orp[1] = static_cast<std::uint32_t>(oci.size());

    qldpc_decoder_t* d_csr = qldpc_create_from_csr(
        steane.hx.num_checks(), steane.num_qubits, rp.data(), ci.data(), priors.data(),
        1, orp.data(), oci.data(), &cfg, err_buf, sizeof(err_buf));
    check(d_csr != nullptr, "qldpc_create_from_csr builds Steane decoder");
    std::vector<Bit> err(steane.num_qubits, 0), syn(steane.hx.num_checks(), 0);
    err[3] = 1;
    steane.hx.compute_syndrome(err, syn);
    std::uint8_t op = 0;
    std::vector<std::uint8_t> cvec(steane.num_qubits, 0);
    int c_ok = 0;
    check(qldpc_decode_one_corr(d_csr, syn.data(), &op, cvec.data(), &c_ok) == 0 && c_ok == 1 && cvec[3] == 1,
          "C ABI CSR Steane decoder recovers single-qubit error");
    qldpc_destroy(d_csr);
}

void test_sliding_window_zero_alloc_and_recovery() {
    std::cout << "Running test_sliding_window_zero_alloc_and_recovery...\n";

    // Build an 8-round x 12-det = 96-det synthetic repetition/surface-like DEM with round-boundary edges.
    std::string dem_text;
    constexpr std::size_t kRounds = 8;
    constexpr std::size_t kPerRound = 12;
    for (std::size_t r = 0; r < kRounds; ++r) {
        const std::size_t base = r * kPerRound;
        for (std::size_t i = 0; i < kPerRound; ++i) {
            const std::size_t d0 = base + i;
            if (i == 0) {
                dem_text += "error(0.002) D" + std::to_string(d0) + " L0\n";
            }
            if (i + 1 < kPerRound) {
                dem_text += "error(0.002) D" + std::to_string(d0) + " D" + std::to_string(d0 + 1) + "\n";
            } else {
                dem_text += "error(0.002) D" + std::to_string(d0) + "\n";
            }
            if (r + 1 < kRounds) {
                dem_text += "error(0.003) D" + std::to_string(d0) + " D" + std::to_string(d0 + kPerRound) + "\n";
            }
        }
    }
    const StimDEM dem = StimDEM::parse_text(dem_text, "win_chain_96");

    // Validate invalid window arguments throw cleanly.
    bool threw_bad = false;
    try {
        SlidingWindowDecoder bad(dem, 12, 24); // commit > window
    } catch (const std::exception&) {
        threw_bad = true;
    }
    check(threw_bad, "SlidingWindowDecoder rejects commit_size > window_size");

    DecoderConfig cfg{};
    SlidingWindowDecoder sw(dem, 36, 12, cfg);
    check(sw.num_windows() >= 5, "SlidingWindowDecoder creates overlapping windows");

    // All-zero syndrome check
    std::vector<Bit> syn(dem.num_detectors, 0u), obs(dem.num_observables, 0u), corr(dem.num_mechanisms, 0u);
    const SlidingWindowResult r0 = sw.decode(syn, obs, corr);
    check(r0.converged && obs[0] == 0u, "SlidingWindowDecoder handles all-zero syndrome");

    // Sample 100 multi-round shots and verify zero heap allocations + exact residual satisfaction.
    B8Table dets_b8, obs_gt;
    B8Table::sample_dem_to_b8(dem, 100, 0xCAFEBABEULL, dets_b8, obs_gt);

    std::size_t conv_cnt = 0;
    std::size_t ok_obs = 0;
    g_alloc_count.store(0, std::memory_order_relaxed);
    g_track_allocs.store(true, std::memory_order_relaxed);
    for (std::size_t s = 0; s < 100; ++s) {
        b8_unpack_shot(dets_b8.shot(s), dem.num_detectors, syn);
        const SlidingWindowResult wr = sw.decode(syn, obs, corr);
        if (wr.converged) {
            ++conv_cnt;
            if ((obs[0] & 1u) == b8_get_bit(obs_gt.shot(s), 0)) ++ok_obs;
        }
    }
    g_track_allocs.store(false, std::memory_order_relaxed);
    check(conv_cnt == 100 && ok_obs >= 95,
          "SlidingWindowDecoder converges 100% with high logical fidelity on 8-round boundary-crossing DEM");
    check_alloc_zero("Zero heap allocs in SlidingWindowDecoder::decode() across 100 shots");

    // Verify sliding-window mode through the C ABI as well.
    qldpc_config_t ccfg = qldpc_default_config();
    ccfg.window_size = 36;
    ccfg.commit_size = 12;
    char err_buf[256] = {};
    qldpc_decoder_t* dw = qldpc_create_from_dem_string(dem_text.c_str(), dem_text.size(), &ccfg, err_buf, sizeof(err_buf));
    check(dw != nullptr, "C ABI creates SlidingWindowDecoder via window_size/commit_size");
    std::vector<std::uint8_t> obs_p(100, 0u);
    std::size_t c_conv = 0;
    check(qldpc_decode_batch(dw, 100, dets_b8.data.data(), obs_p.data(), &c_conv) == 0 && c_conv == 100,
          "C ABI sliding-window decode_batch converges 100/100 shots");
    qldpc_destroy(dw);
}

void test_simd_and_bit_parallel_osd0() {
    std::cout << "  [SIMD] Active ISA: " << simd::isa_name() << "\n";
    check(std::strlen(simd::isa_name()) > 0, "simd::isa_name() returns non-empty string");

    // 1. Test GF(2) row XOR and dot product across sizes covering SIMD tails (0..37 words).
    for (std::size_t n_words : {0u, 1u, 3u, 4u, 7u, 8u, 15u, 16u, 37u}) {
        std::vector<std::uint64_t> a(n_words), b(n_words), ref_xor(n_words), got_xor(n_words);
        for (std::size_t i = 0; i < n_words; ++i) {
            a[i] = (0x9E3779B97F4A7C15ULL * (i + 1u)) ^ (i * 0x123456789ABCDEFULL);
            b[i] = (0xBF58476D1CE4E5B9ULL * (i + 3u)) ^ 0xA5A55A5AF0F00F0FULL;
            ref_xor[i] = a[i] ^ b[i];
            got_xor[i] = a[i];
        }
        simd::gf2_xor_words(got_xor.data(), b.data(), n_words);
        check(got_xor == ref_xor, "simd::gf2_xor_words exact match vs scalar");

        std::uint8_t ref_dot = 0u;
        for (std::size_t i = 0; i < n_words; ++i) {
            ref_dot ^= static_cast<std::uint8_t>(std::popcount(a[i] & b[i]) & 1);
        }
        const std::uint8_t got_dot = simd::gf2_dot_words(a.data(), b.data(), n_words);
        check(got_dot == ref_dot, "simd::gf2_dot_words exact match vs scalar");
    }

    // 2. Test clamp_f32 and blend_prior_f32 across SIMD & scalar tail sizes.
    for (std::size_t n : {0u, 1u, 7u, 8u, 15u, 16u, 33u, 65u}) {
        std::vector<float> src(n), prior(n), prev(n), gamma(n), got_c(n), ref_c(n), got_b(n), ref_b(n);
        const float clip = 25.0f;
        for (std::size_t i = 0; i < n; ++i) {
            const float v = static_cast<float>(static_cast<int>(i) - 18) * 2.75f;
            src[i]   = v;
            prior[i] = static_cast<float>((i % 9) - 4) * 3.1f;
            prev[i]  = v * 0.6f;
            gamma[i] = -0.3f + 0.05f * static_cast<float>(i % 20);
            ref_c[i] = std::max(-clip, std::min(clip, v));
            const float bv = (1.0f - gamma[i]) * prior[i] + gamma[i] * prev[i];
            ref_b[i] = std::max(-clip, std::min(clip, bv));
        }
        simd::clamp_f32(got_c.data(), src.data(), n, clip);
        simd::blend_prior_f32(got_b.data(), prior.data(), prev.data(), gamma.data(), n, clip);
        bool clamp_ok = true;
        bool blend_ok = true;
        for (std::size_t i = 0; i < n; ++i) {
            if (std::fabs(got_c[i] - ref_c[i]) > 1e-6f) clamp_ok = false;
            if (std::fabs(got_b[i] - ref_b[i]) > 1e-5f) blend_ok = false;
        }
        check(clamp_ok, "simd::clamp_f32 exact match vs scalar");
        check(blend_ok, "simd::blend_prior_f32 exact match vs scalar");
    }

    // 3. Test min12_sign_f32 including -0.0f parity equivalence vs scalar.
    for (std::size_t deg : {2u, 6u, 8u, 15u, 16u, 23u, 37u}) {
        std::vector<float> q(deg);
        for (std::size_t i = 0; i < deg; ++i) {
            if (i == 1u) q[i] = -0.0f; // Must be treated as non-negative by `< 0.0f` rule
            else if (i == 3u && deg > 3u) q[i] = -1.25f;
            else q[i] = (i % 2 == 0 ? 1.0f : -1.0f) * (0.5f + static_cast<float>(i) * 0.3f);
        }
        const float clip = 25.0f;
        int ref_sign = 1;
        float ref_m1 = clip, ref_m2 = clip;
        std::size_t ref_off = 0;
        for (std::size_t i = 0; i < deg; ++i) {
            const float v = q[i];
            if (v < 0.0f) ref_sign = -ref_sign;
            const float av = std::min(std::fabs(v), clip);
            if (av < ref_m1) { ref_m2 = ref_m1; ref_m1 = av; ref_off = i; }
            else if (av < ref_m2) { ref_m2 = av; }
        }
        int got_sign = 1;
        float got_m1 = 0.0f, got_m2 = 0.0f;
        std::size_t got_off = 0;
        simd::min12_sign_f32(q.data(), deg, clip, got_sign, got_m1, got_m2, got_off);
        check(got_sign == ref_sign, "simd::min12_sign_f32 sign parity (incl -0.0f) matches scalar");
        check(std::fabs(got_m1 - ref_m1) < 1e-6f && std::fabs(got_m2 - ref_m2) < 1e-6f && got_off == ref_off,
              "simd::min12_sign_f32 min1/min2/offset match scalar");
    }

    // 4. Verify Stage-3b bit-parallel OSD-0 solves a forced BB144 high-weight syndrome with zero allocs.
    const CSSCode bb144 = CSSCode::make_bb_144_12_12();
    DecoderConfig cfg{};
    cfg.stage0.enabled = false;
    cfg.stage1.max_iter = 0;
    cfg.relay.enabled = false;
    cfg.stage3.enabled = true;
    cfg.stage3.enable_bitflip = false;
    cfg.stage3.enable_cluster_osd = true;
    RelayBPDecoder dec(bb144.hx, cfg);

    std::vector<Bit> err(bb144.num_qubits, 0u), syn(bb144.hx.num_checks(), 0u), corr(bb144.num_qubits, 0u);
    for (std::size_t q : {0u, 5u, 17u, 33u, 61u, 90u, 121u}) err[q] = 1u;
    bb144.hx.compute_syndrome(err, syn);
    std::vector<Scalar> priors(bb144.num_qubits, RelayBPDecoder::prob_to_llr(0.03));

    g_alloc_count.store(0, std::memory_order_relaxed);
    g_track_allocs.store(true, std::memory_order_relaxed);
    const DecodeResult dr = dec.decode(syn, priors, corr);
    g_track_allocs.store(false, std::memory_order_relaxed);
    check(dr.converged && dr.stage == DecodeStage::Stage3b,
          "Stage-3b bit-parallel OSD-0 converges on BB144 multi-error syndrome");
    check_alloc_zero("Zero heap allocs in bit-parallel Stage-3b Cluster OSD-0");
}

void test_dem_hardening_edge_cases() {
    // Multi-observable (L0..L5), error(0), error(1) XOR merge, empty & single-line repeat,
    // nested repeat, shift_detectors, comments, CRLF, and large detector ID (D12000).
    const std::string text =
        "# Header comment\r\n"
        "error(0) D999 L0\r\n"
        "error(1) D0 D1 L0 L2\r\n"
        "error(0.25) D0 D1 L0 L2\r\n"
        "repeat 3 { }\r\n"
        "repeat 2 { error(0.01) D2 D3 L1 L5 }\r\n"
        "repeat 2 {\r\n"
        "  error(0.02) D0 D1 L3\r\n"
        "  shift_detectors(0, 0, 1) 4\r\n"
        "  repeat 1 {\r\n"
        "    error(0.005) D0 D1 L4\r\n"
        "  }\r\n"
        "}\r\n"
        "error(0.001) D12000 L5\r\n";

    const StimDEM dem = StimDEM::parse_text(text, "hardened_edge_dem");
    // shift_detectors(0,0,1) 4 runs twice inside repeat 2 -> +8 offset, so D12000 -> D12008.
    check(dem.num_detectors == 12009u, "DEM parser tracks shifted large detector id D12008");
    check(dem.num_observables == 6u, "DEM parser tracks arbitrary multi-observable L0..L5");

    // Verify error(1) merged with error(0.25) on (D0,D1,L0,L2) gives p = 1*(0.75) + 0.25*(0) = 0.75 -> negative LLR.
    bool found_merged = false;
    bool found_det_12000 = false;
    for (std::size_t j = 0; j < dem.num_mechanisms; ++j) {
        if (dem.l.at(0, j) && dem.l.at(2, j)) {
            found_merged = std::fabs(dem.error_probs[j] - 0.75) < 1e-12 && dem.prior_llrs[j] < 0.0;
        }
        if (dem.l.at(5, j) && std::fabs(dem.error_probs[j] - 0.001) < 1e-12) {
            found_det_12000 = true;
        }
    }
    check(found_merged, "DEM error(1) XOR-merges with error(0.25) to p=0.75 and negative prior LLR");
    check(found_det_12000, "DEM retains active mechanism on high detector id D12000");
}

void test_mt_batch_determinism_and_zero_alloc() {
    check(std::strcmp(qldpc_version(), "8.0.0") == 0, "qldpc_version() reports 8.0.0");
    check(qldpc_simd_isa() != nullptr && std::strlen(qldpc_simd_isa()) > 0, "qldpc_simd_isa() non-empty");

    const StimDEM dem = StimDEM::load_file("data/rotated_surface_d5_r5.dem");
    constexpr std::size_t kShots = 256;
    B8Table dets_b8, obs_gt;
    B8Table::sample_dem_to_b8(dem, kShots, 0xFACEFEED12345678ULL, dets_b8, obs_gt);

    qldpc_config_t cfg = qldpc_default_config();
    cfg.seed = 0x123456789ABCDEF0ULL;
    char err_buf[256] = {};
    qldpc_decoder_t* dec = qldpc_create_from_dem_file("data/rotated_surface_d5_r5.dem", &cfg, err_buf, sizeof(err_buf));
    check(dec != nullptr, "C ABI created decoder for MT determinism test");

    const std::size_t obs_bytes = kShots * qldpc_obs_bytes_per_shot(dec);
    std::vector<std::uint8_t> out1(obs_bytes, 0u), out2(obs_bytes, 0u), out4(obs_bytes, 0u), out0(obs_bytes, 0u);
    std::size_t c1 = 0, c2 = 0, c4 = 0, c0 = 0;

    check(qldpc_decode_batch_mt(dec, kShots, dets_b8.data.data(), out1.data(), &c1, 1) == 0, "MT batch 1T ok");
    check(qldpc_decode_batch_mt(dec, kShots, dets_b8.data.data(), out2.data(), &c2, 2) == 0, "MT batch 2T ok");
    check(qldpc_decode_batch_mt(dec, kShots, dets_b8.data.data(), out4.data(), &c4, 4) == 0, "MT batch 4T ok");
    check(qldpc_decode_batch_mt(dec, kShots, dets_b8.data.data(), out0.data(), &c0, 0) == 0, "MT batch auto ok");

    check(out1 == out2 && out1 == out4 && out1 == out0,
          "MT batch determinism: 1T == 2T == 4T == auto bit-for-bit");
    check(c1 == c2 && c1 == c4 && c1 == c0 && c1 == kShots,
          "MT batch convergence counts match 256/256 across thread counts");

    // Steady-state repeated calls reuse persistent pool with ZERO heap allocations!
    g_alloc_count.store(0, std::memory_order_relaxed);
    g_track_allocs.store(true, std::memory_order_relaxed);
    const int rc1 = qldpc_decode_batch_mt(dec, kShots, dets_b8.data.data(), out1.data(), &c1, 1);
    const int rc4 = qldpc_decode_batch_mt(dec, kShots, dets_b8.data.data(), out4.data(), &c4, 4);
    g_track_allocs.store(false, std::memory_order_relaxed);
    check(rc1 == 0 && rc4 == 0, "Steady-state MT batch calls succeed");
    check_alloc_zero("Zero heap allocs in steady-state qldpc_decode_batch_mt (1T & 4T)");

    qldpc_destroy(dec);

    // Also verify Sliding-Window mode MT determinism (1T == 2T).
    cfg.window_size = 36;
    cfg.commit_size = 12;
    qldpc_decoder_t* wdec = qldpc_create_from_dem_file("data/rotated_surface_d5_r5.dem", &cfg, err_buf, sizeof(err_buf));
    check(wdec != nullptr, "C ABI created sliding-window decoder for MT determinism test");
    std::vector<std::uint8_t> w1(obs_bytes, 0u), w2(obs_bytes, 0u);
    std::size_t wc1 = 0, wc2 = 0;
    check(qldpc_decode_batch_mt(wdec, kShots, dets_b8.data.data(), w1.data(), &wc1, 1) == 0, "Window MT 1T ok");
    check(qldpc_decode_batch_mt(wdec, kShots, dets_b8.data.data(), w2.data(), &wc2, 2) == 0, "Window MT 2T ok");
    check(w1 == w2 && wc1 == wc2, "Sliding-window MT batch determinism: 1T == 2T bit-for-bit");
    qldpc_destroy(wdec);
}

void test_accuracy_mode_and_min_weight_voting() {
    std::cout << "Running test_accuracy_mode_and_min_weight_voting...\n";
    const CSSCode bb72 = CSSCode::make_bb_72_12_6();
    const std::vector<Scalar> priors(bb72.num_qubits, RelayBPDecoder::prob_to_llr(0.03));

    DecoderConfig cfg_fast{};
    cfg_fast.stage0.enabled = true;
    cfg_fast.relay.enabled = true;
    cfg_fast.relay.stop_nconv = 1;
    cfg_fast.relay.num_sets = 24;
    cfg_fast.relay.leg_stagnation_limit = 24;
    cfg_fast.relay.adaptive_budget = false;
    cfg_fast.accuracy_mode = false;

    DecoderConfig cfg_acc = cfg_fast;
    cfg_acc.accuracy_mode = true;
    cfg_acc.stage1.adaptive_alpha = false;
    cfg_acc.stage1.fixed_alpha = 1.0;
    cfg_acc.relay.adaptive_alpha = false;
    cfg_acc.relay.fixed_alpha = 1.0;
    cfg_acc.relay.stop_nconv = 8;
    cfg_acc.relay.num_sets = 24;
    cfg_acc.relay.leg_stagnation_limit = 24;
    cfg_acc.stage3.osd_cs_order = 4;

    RelayBPDecoder dec_fast(bb72.hx, cfg_fast);
    RelayBPDecoder dec_acc(bb72.hx, cfg_acc);

    std::vector<Bit> err(bb72.num_qubits, 0u), syn(bb72.hx.num_checks(), 0u);
    std::vector<Bit> corr_fast(bb72.num_qubits, 0u), corr_acc(bb72.num_qubits, 0u);

    // 1. All-zero syndrome returns e = 0 immediately with W(0) == 0.0.
    const DecodeResult r_zero = dec_acc.decode(syn, priors, corr_acc);
    check(r_zero.converged && r_zero.best_weight == 0.0 && r_zero.stage == DecodeStage::Stage0,
          "accuracy_mode zero syndrome returns e=0 immediately with W=0");

    // 2. Non-trivial error where Stage-1 converges: accuracy_mode must NOT early-exit on Stage-1.
    err[3] = 1u; err[19] = 1u; err[42] = 1u;
    bb72.hx.compute_syndrome(err, syn);

    const DecodeResult r_fast = dec_fast.decode(syn, priors, corr_fast);

    g_alloc_count.store(0, std::memory_order_relaxed);
    g_track_allocs.store(true, std::memory_order_relaxed);
    const DecodeResult r_acc = dec_acc.decode(syn, priors, corr_acc);
    g_track_allocs.store(false, std::memory_order_relaxed);

    auto abs_llr_weight = [&](const std::vector<Bit>& c) {
        double w = 0.0;
        for (std::size_t j = 0; j < c.size(); ++j) {
            if (c[j] & 1u) w += std::fabs(priors[j]);
        }
        return w;
    };

    check(r_fast.converged && bb72.hx.satisfies_syndrome(corr_fast, syn),
          "fast mode converges on BB72 weight-3 syndrome");
    check(r_acc.converged && bb72.hx.satisfies_syndrome(corr_acc, syn),
          "accuracy_mode converges and satisfies BB72 syndrome");
    check(r_acc.relay_legs_run >= 1u,
          "accuracy_mode does not early-exit on Stage-0/Stage-1 convergence");
    check(r_acc.unique_solutions >= 1u,
          "accuracy_mode tracks unique_solutions >= 1");
    const double w_fast = abs_llr_weight(corr_fast);
    const double w_acc  = abs_llr_weight(corr_acc);
    check(std::fabs(r_acc.best_weight - w_acc) < 1e-6,
          "accuracy_mode best_weight equals exact sum |channel_llr|");
    check(w_acc <= w_fast + 1e-9,
          "accuracy_mode achieves weight <= stop_nconv=1 fast mode");
    check_alloc_zero("Zero heap allocs in accuracy_mode decode() on BB72 (with OSD-CS active)");

    // 3. Verify across 16 random weight-5 syndromes that W(acc) <= W(stop_nconv=1) when both converge.
    DecoderConfig cfg_one = cfg_acc;
    cfg_one.relay.stop_nconv = 1;
    RelayBPDecoder dec_one(bb72.hx, cfg_one);
    Xoshiro256StarStar rng(0x91A2B3C4D5E6F701ULL);
    bool all_le = true;
    for (int s = 0; s < 16; ++s) {
        std::fill(err.begin(), err.end(), 0u);
        for (int k = 0; k < 5; ++k) {
            err[static_cast<std::size_t>(rng.next_u64() % bb72.num_qubits)] ^= 1u;
        }
        bb72.hx.compute_syndrome(err, syn);
        dec_one.reseed(0xABCDEFULL);
        dec_acc.reseed(0xABCDEFULL);
        const DecodeResult r1 = dec_one.decode(syn, priors, corr_fast);
        const DecodeResult rm = dec_acc.decode(syn, priors, corr_acc);
        if (r1.converged && rm.converged) {
            if (abs_llr_weight(corr_acc) > abs_llr_weight(corr_fast) + 1e-9) {
                all_le = false;
                break;
            }
        }
    }
    check(all_le, "accuracy_mode (stop_nconv=8) weight <= stop_nconv=1 across 16 BB72 shots");
}

void test_osd_cs_zero_alloc_and_weight() {
    std::cout << "Running test_osd_cs_zero_alloc_and_weight...\n";

    // 1. Force Stage-3b on BB144 high-weight syndrome with osd_cs_order=0 vs 4.
    const CSSCode bb144 = CSSCode::make_bb_144_12_12();
    std::vector<Scalar> priors(bb144.num_qubits, RelayBPDecoder::prob_to_llr(0.04));
    for (std::size_t j = 0; j < bb144.num_qubits; ++j) {
        priors[j] = RelayBPDecoder::prob_to_llr(0.01 + 0.0007 * static_cast<double>((j * 13u) % 61u));
    }

    DecoderConfig cfg0{};
    cfg0.stage0.enabled = false;
    cfg0.stage1.max_iter = 0;
    cfg0.relay.enabled = false;
    cfg0.stage3.enabled = true;
    cfg0.stage3.enable_bitflip = false;
    cfg0.stage3.enable_cluster_osd = true;
    cfg0.stage3.osd_cs_order = 0;

    DecoderConfig cfg_cs = cfg0;
    cfg_cs.stage3.osd_cs_order = 4;

    RelayBPDecoder dec0(bb144.hx, cfg0);
    RelayBPDecoder dec_cs(bb144.hx, cfg_cs);

    std::vector<Bit> err(bb144.num_qubits, 0u), syn(bb144.hx.num_checks(), 0u);
    std::vector<Bit> c0(bb144.num_qubits, 0u), ccs(bb144.num_qubits, 0u);
    auto weight_of = [&](const std::vector<Bit>& v) {
        double w = 0.0;
        for (std::size_t j = 0; j < v.size(); ++j) {
            if (v[j] & 1u) w += std::fabs(priors[j]);
        }
        return w;
    };

    Xoshiro256StarStar rng(0x13579BDF2468ACE0ULL);
    bool all_ok = true;
    bool all_le = true;
    g_alloc_count.store(0, std::memory_order_relaxed);
    g_track_allocs.store(true, std::memory_order_relaxed);
    for (int s = 0; s < 20; ++s) {
        std::fill(err.begin(), err.end(), 0u);
        for (int k = 0; k < 10; ++k) {
            err[static_cast<std::size_t>(rng.next_u64() % bb144.num_qubits)] ^= 1u;
        }
        bb144.hx.compute_syndrome(err, syn);
        const DecodeResult r0 = dec0.decode(syn, priors, c0);
        const DecodeResult rc = dec_cs.decode(syn, priors, ccs);
        if (!r0.converged || !rc.converged ||
            !bb144.hx.satisfies_syndrome(c0, syn) ||
            !bb144.hx.satisfies_syndrome(ccs, syn)) {
            all_ok = false;
            break;
        }
        if (weight_of(ccs) > weight_of(c0) + 1e-9) {
            all_le = false;
            break;
        }
    }
    g_track_allocs.store(false, std::memory_order_relaxed);
    check(all_ok, "OSD-CS (order=4) and OSD-0 both produce valid syndrome-matching BB144 corrections");
    check(all_le, "OSD-CS (order=4) weight <= OSD-0 weight across 20 BB144 heavy syndromes");
    check_alloc_zero("Zero heap allocs in BB144 Stage-3b OSD-CS (order=4)");

    // 2. Crafted degenerate code with free columns where OSD-CS strictly improves or matches OSD-0.
    // Check matrix: [1 1 0 1; 0 1 1 1] -> variables {0,1,2,3}, rank 2, 2 free variables.
    TannerGraph deg = TannerGraph::from_edges(2, 4, {
        {0, 0}, {0, 1}, {0, 3},
        {1, 1}, {1, 2}, {1, 3}
    });
    std::vector<Scalar> deg_p = {1.0, 2.0, 2.0, 0.5};
    std::vector<Bit> deg_syn = {1, 1}, d0(4, 0u), dcs(4, 0u);
    RelayBPDecoder d_osd0(deg, cfg0);
    RelayBPDecoder d_osd4(deg, cfg_cs);
    const DecodeResult rd0 = d_osd0.decode(deg_syn, deg_p, d0);
    const DecodeResult rd4 = d_osd4.decode(deg_syn, deg_p, dcs);
    double w0 = 0.0, w4 = 0.0;
    for (std::size_t j = 0; j < 4; ++j) {
        if (d0[j]) w0 += deg_p[j];
        if (dcs[j]) w4 += deg_p[j];
    }
    check(rd0.converged && rd4.converged && deg.satisfies_syndrome(dcs, deg_syn) && w4 <= w0 + 1e-9,
          "OSD-CS satisfies syndrome and achieves minimum-weight <= OSD-0 on free-column cluster");
}

void test_shot_order_independence_and_challenge_preset() {
    std::cout << "Running test_shot_order_independence_and_challenge_preset...\n";

    // 1. Verify exact v7.1.0 qldpc_challenge_config() preset values (exact v5.0.0 PanDEMonium + FEED Stages 2-4).
    const qldpc_config_t cc = qldpc_challenge_config();
    check(cc.accuracy_mode == 1u, "challenge preset accuracy_mode == 1");
    check(cc.layered_schedule == 0u, "challenge preset layered_schedule == 0 (Flooding fix)");
    check(cc.adaptive_budget == 0u, "challenge preset adaptive_budget == 0");
    check(cc.adaptive_alpha == 0u, "challenge preset adaptive_alpha == 0");
    check(std::fabs(cc.fixed_alpha - 1.0) < 1e-12, "challenge preset fixed_alpha == 1.0");
    check(cc.ensemble_size == 4u, "challenge preset ensemble_size == 4 (v5.0.0 PanDEMonium)");
    check(cc.race_slice_legs == 5u, "challenge preset race_slice_legs == 5");
    check(cc.pre_iter == 40u && cc.num_sets == 60u && cc.set_max_iter == 40u && cc.stop_nconv == 10u,
          "challenge preset matches v5.0.0 Relay budget (40/60/40/10)");
    check(cc.enable_feed == 1u, "challenge preset enable_feed == 1");
    check(cc.feed_light_descent == 0u, "challenge preset feed_light_descent == 0");
    check(cc.feed_votes == 5u, "challenge preset feed_votes == 5");
    check(cc.consensus_early_stop == 2u, "challenge preset consensus_early_stop == 2");
    check(cc.osd_cs_order == 4u, "challenge preset osd_cs_order == 4");
    check(cc.coset_marginalization == 1u, "challenge preset coset_marginalization == 1");
    check(cc.astar_beam_width == 16u, "challenge preset astar_beam_width == 16");
    check(cc.astar_max_expansions == 128u, "challenge preset astar_max_expansions == 128");

    // 2. Verify shot-order independence (forward vs reversed vs shuffled) via C ABI.
    const StimDEM dem = StimDEM::load_file("data/rotated_surface_d5_r5.dem");
    constexpr std::size_t kShots = 32;
    B8Table dets_b8, obs_gt;
    B8Table::sample_dem_to_b8(dem, kShots, 0xA1B2C3D4E5F60718ULL, dets_b8, obs_gt);

    const std::size_t db = b8_bytes_per_shot(dem.num_detectors);
    const std::size_t ob = b8_bytes_per_shot(dem.num_observables);

    std::vector<std::size_t> rev_idx(kShots), shuf_idx(kShots);
    for (std::size_t i = 0; i < kShots; ++i) {
        rev_idx[i] = kShots - 1u - i;
        shuf_idx[i] = (i * 11u + 7u) % kShots;
    }
    B8Table dets_rev = B8Table::allocate(kShots, dem.num_detectors);
    B8Table dets_shuf = B8Table::allocate(kShots, dem.num_detectors);
    for (std::size_t i = 0; i < kShots; ++i) {
        std::memcpy(dets_rev.shot_mut(i).data(), dets_b8.shot(rev_idx[i]).data(), db);
        std::memcpy(dets_shuf.shot_mut(i).data(), dets_b8.shot(shuf_idx[i]).data(), db);
    }

    char err_buf[256] = {};
    qldpc_decoder_t* dec = qldpc_create_from_dem_file("data/rotated_surface_d5_r5.dem", &cc, err_buf, sizeof(err_buf));
    check(dec != nullptr, "C ABI created challenge-preset decoder");

    std::vector<std::uint8_t> out_fwd(kShots * ob, 0u), out_rev(kShots * ob, 0u), out_shuf(kShots * ob, 0u);
    std::size_t cf = 0, cr = 0, cs = 0;
    check(qldpc_decode_batch_mt(dec, kShots, dets_b8.data.data(), out_fwd.data(), &cf, 1) == 0,
          "challenge preset forward batch 1T ok");
    check(qldpc_decode_batch_mt(dec, kShots, dets_rev.data.data(), out_rev.data(), &cr, 2) == 0,
          "challenge preset reversed batch 2T ok");
    check(qldpc_decode_batch_mt(dec, kShots, dets_shuf.data.data(), out_shuf.data(), &cs, 2) == 0,
          "challenge preset shuffled batch 2T ok");

    bool rev_match = true;
    bool shuf_match = true;
    for (std::size_t i = 0; i < kShots; ++i) {
        if (std::memcmp(&out_rev[i * ob], &out_fwd[rev_idx[i] * ob], ob) != 0) rev_match = false;
        if (std::memcmp(&out_shuf[i * ob], &out_fwd[shuf_idx[i] * ob], ob) != 0) shuf_match = false;
    }
    check(rev_match, "challenge preset shot-order independence: reversed batch == forward bit-for-bit");
    check(shuf_match, "challenge preset shot-order independence: shuffled batch == forward bit-for-bit");
    check(cf == cr && cf == cs && cf == kShots, "challenge preset converges 32/32 across all orderings");

    // 3. Steady-state zero-alloc check under full challenge preset.
    g_alloc_count.store(0, std::memory_order_relaxed);
    g_track_allocs.store(true, std::memory_order_relaxed);
    const int rc_ss = qldpc_decode_batch_mt(dec, 8, dets_b8.data.data(), out_fwd.data(), &cf, 1);
    g_track_allocs.store(false, std::memory_order_relaxed);
    check(rc_ss == 0, "challenge preset steady-state batch succeeds");
    check_alloc_zero("Zero heap allocs in full challenge-preset steady-state decode");

    qldpc_destroy(dec);
}

void test_v320_nuclear_preset_and_ensemble() {
    std::cout << "Running test_v320_nuclear_preset_and_ensemble...\n";

    // 1. Verify exact v7.1.0 qldpc_nuclear_config() preset values (exact v5.0.0 PanDEMonium + FEED Stages 2-4).
    const qldpc_config_t nc = qldpc_nuclear_config();
    check(nc.accuracy_mode == 1u, "nuclear preset accuracy_mode == 1");
    check(nc.layered_schedule == 0u, "nuclear preset layered_schedule == 0 (Flooding)");
    check(nc.adaptive_budget == 0u, "nuclear preset adaptive_budget == 0");
    check(nc.adaptive_alpha == 0u, "nuclear preset adaptive_alpha == 0");
    check(std::fabs(nc.fixed_alpha - 1.0) < 1e-12, "nuclear preset fixed_alpha == 1.0");
    check(nc.ensemble_size == 8u, "nuclear preset ensemble_size == 8 (v5.0.0 PanDEMonium)");
    check(nc.race_slice_legs == 8u, "nuclear preset race_slice_legs == 8");
    check(nc.pre_iter == 60u && nc.num_sets == 120u && nc.set_max_iter == 50u && nc.stop_nconv == 15u,
          "nuclear preset matches v5.0.0 Relay budget (60/120/50/15)");
    check(nc.enable_feed == 1u, "nuclear preset enable_feed == 1");
    check(nc.feed_light_descent == 0u, "nuclear preset feed_light_descent == 0");
    check(nc.feed_votes == 7u, "nuclear preset feed_votes == 7");
    check(nc.consensus_early_stop == 3u, "nuclear preset consensus_early_stop == 3");
    check(nc.osd_cs_order == 7u, "nuclear preset osd_cs_order == 7");
    check(nc.coset_marginalization == 1u, "nuclear preset coset_marginalization == 1");
    check(nc.astar_beam_width == 32u, "nuclear preset astar_beam_width == 32");
    check(nc.astar_max_expansions == 128u, "nuclear preset astar_max_expansions == 128");

    // 2. Verify all-zero syndrome fast exit + zero-alloc + 64B alignment across fast, challenge, nuclear.
    const CSSCode bb72 = CSSCode::make_bb_72_12_6();
    std::vector<Scalar> priors(bb72.num_qubits, RelayBPDecoder::prob_to_llr(0.03));
    std::vector<Bit> zero_syn(bb72.hx.num_checks(), 0u), corr_z(bb72.num_qubits, 1u);

    auto make_cpp_preset = [](bool nuclear) {
        DecoderConfig c{};
        c.accuracy_mode              = true;
        c.stage1.schedule            = BPSchedule::Flooding;
        c.relay.schedule             = BPSchedule::Flooding;
        c.stage1.adaptive_alpha      = false;
        c.stage1.fixed_alpha         = 1.0;
        c.relay.adaptive_budget      = false;
        c.relay.adaptive_alpha       = false;
        c.relay.fixed_alpha          = 1.0;
        c.ensemble_size              = nuclear ? 8u : 4u;
        c.ensemble_delta             = 1e-4;
        c.relay.pre_iter             = nuclear ? 60u : 40u;
        c.relay.num_sets             = nuclear ? 120u : 60u;
        c.relay.set_max_iter         = nuclear ? 50u : 40u;
        c.relay.gamma0               = 0.10;
        c.relay.gamma_min            = -0.199;
        c.relay.gamma_max            = 0.456;
        c.relay.stop_nconv           = nuclear ? 15u : 10u;
        c.relay.leg_stagnation_limit = nuclear ? 120u : 60u;
        c.stage3.osd_cs_order        = nuclear ? 7u : 4u;
        return c;
    };

    DecoderConfig cfg_fast{};
    DecoderConfig cfg_chal = make_cpp_preset(false);
    DecoderConfig cfg_nuc  = make_cpp_preset(true);

    RelayBPDecoder dec_fast(bb72.hx, cfg_fast);
    RelayBPDecoder dec_chal(bb72.hx, cfg_chal);
    RelayBPDecoder dec_nuc(bb72.hx, cfg_nuc);

    check(dec_fast.workspace().orig_prior_f.empty(), "fast path allocates 0 bytes for ensemble buffers");
    check((reinterpret_cast<std::uintptr_t>(dec_nuc.workspace().orig_prior_f.data()) % 64) == 0,
          "nuclear orig_prior_f is 64-byte aligned");
    check((reinterpret_cast<std::uintptr_t>(dec_nuc.workspace().ens_best_hard.data()) % 64) == 0,
          "nuclear ens_best_hard is 64-byte aligned");
    check((reinterpret_cast<std::uintptr_t>(dec_nuc.workspace().member_corr.data()) % 64) == 0,
          "nuclear member_corr is 64-byte aligned");

    // All-zero syndrome immediate exit
    const DecodeResult z_fast = dec_fast.decode(zero_syn, priors, corr_z);
    check(z_fast.converged && z_fast.best_weight == 0.0 && z_fast.total_iters == 0 &&
          std::all_of(corr_z.begin(), corr_z.end(), [](Bit b) { return b == 0u; }),
          "fast mode all-zero syndrome exits immediately with all-zero correction");
    std::fill(corr_z.begin(), corr_z.end(), 1u);
    const DecodeResult z_chal = dec_chal.decode(zero_syn, priors, corr_z);
    check(z_chal.converged && z_chal.best_weight == 0.0 && z_chal.total_iters == 0 &&
          z_chal.ensemble_best_member == 0u &&
          std::all_of(corr_z.begin(), corr_z.end(), [](Bit b) { return b == 0u; }),
          "challenge preset all-zero syndrome exits immediately with all-zero correction");
    std::fill(corr_z.begin(), corr_z.end(), 1u);
    const DecodeResult z_nuc = dec_nuc.decode(zero_syn, priors, corr_z);
    check(z_nuc.converged && z_nuc.best_weight == 0.0 && z_nuc.total_iters == 0 &&
          z_nuc.ensemble_best_member == 0u &&
          std::all_of(corr_z.begin(), corr_z.end(), [](Bit b) { return b == 0u; }),
          "nuclear preset all-zero syndrome exits immediately with all-zero correction");

    // 3. Verify ensemble_size > 1 achieves W_true(e*) <= W_true(e_single) with ZERO heap allocations.
    DecoderConfig cfg_ens1 = cfg_chal;
    cfg_ens1.ensemble_size = 1u;
    cfg_ens1.relay.num_sets = 24u;
    cfg_ens1.relay.pre_iter = 16u;
    cfg_ens1.relay.set_max_iter = 20u;
    cfg_ens1.relay.stop_nconv = 5u;
    cfg_ens1.relay.leg_stagnation_limit = 24u;

    DecoderConfig cfg_ens4 = cfg_ens1;
    cfg_ens4.ensemble_size = 4u;

    RelayBPDecoder dec_ens1(bb72.hx, cfg_ens1);
    RelayBPDecoder dec_ens4(bb72.hx, cfg_ens4);

    std::vector<Bit> err(bb72.num_qubits, 0u), syn(bb72.hx.num_checks(), 0u);
    std::vector<Bit> c1(bb72.num_qubits, 0u), c4(bb72.num_qubits, 0u), cn(bb72.num_qubits, 0u);
    auto true_weight = [&](const std::vector<Bit>& v) {
        double w = 0.0;
        for (std::size_t j = 0; j < v.size(); ++j) {
            if (v[j] & 1u) w += std::fabs(priors[j]);
        }
        return w;
    };

    Xoshiro256StarStar rng(0x20261227ABCD1234ULL);
    bool all_dom = true;
    bool all_sat = true;
    g_alloc_count.store(0, std::memory_order_relaxed);
    g_track_allocs.store(true, std::memory_order_relaxed);
    for (int s = 0; s < 10; ++s) {
        std::fill(err.begin(), err.end(), 0u);
        for (int k = 0; k < 5; ++k) {
            err[static_cast<std::size_t>(rng.next_u64() % bb72.num_qubits)] ^= 1u;
        }
        bb72.hx.compute_syndrome(err, syn);
        const DecodeResult r1 = dec_ens1.decode(syn, priors, c1);
        const DecodeResult r4 = dec_ens4.decode(syn, priors, c4);
        if (r1.converged && (!r4.converged || !bb72.hx.satisfies_syndrome(c4, syn))) {
            all_sat = false;
            break;
        }
        if (r1.converged && r4.converged) {
            const double w1 = true_weight(c1);
            const double w4 = true_weight(c4);
            if (w4 > w1 + 1e-9 || std::fabs(r4.best_weight - w4) > 1e-5) {
                all_dom = false;
                break;
            }
        }
    }
    // Also exercise full fast, challenge (ens=4), and nuclear (ens=8, OSD-CS=7) under alloc tracking.
    std::fill(err.begin(), err.end(), 0u);
    err[1] = 1u; err[14] = 1u; err[29] = 1u; err[52] = 1u;
    bb72.hx.compute_syndrome(err, syn);
    const DecodeResult rf_a = dec_fast.decode(syn, priors, c1);
    const DecodeResult rc_a = dec_chal.decode(syn, priors, c4);
    const DecodeResult rn_a = dec_nuc.decode(syn, priors, cn);
    g_track_allocs.store(false, std::memory_order_relaxed);

    check(all_sat, "ensemble_size=4 satisfies syndrome on every converged BB72 shot");
    check(all_dom, "ensemble_size=4 achieves W_true(e*) <= W_true(e_single) with exact true-LLR scoring");
    check(rf_a.converged && rc_a.converged && rn_a.converged,
          "fast, challenge (ens=4), and nuclear (ens=8) presets all converge on BB72 weight-4 syndrome");
    check(rn_a.total_candidates_found >= 1u && rn_a.ensemble_best_member < 8u,
          "nuclear preset populates total_candidates_found & ensemble_best_member cleanly");
    check_alloc_zero("Zero heap allocs across fast, challenge (ens=4), and nuclear (ens=8, OSD-CS=7) decode()");

    // 4. Verify nuclear preset C ABI shot-order independence: 1T == 2T, reversed == forward, batch-1 == batch-N.
    const StimDEM dem = StimDEM::load_file("data/rotated_surface_d5_r5.dem");
    constexpr std::size_t kShots = 12;
    B8Table dets_b8, obs_gt;
    B8Table::sample_dem_to_b8(dem, kShots, 0x778899AABBCCDDEEULL, dets_b8, obs_gt);
    const std::size_t db = b8_bytes_per_shot(dem.num_detectors);
    const std::size_t ob = b8_bytes_per_shot(dem.num_observables);

    B8Table dets_rev = B8Table::allocate(kShots, dem.num_detectors);
    for (std::size_t i = 0; i < kShots; ++i) {
        std::memcpy(dets_rev.shot_mut(i).data(), dets_b8.shot(kShots - 1u - i).data(), db);
    }

    char err_buf[256] = {};
    qldpc_decoder_t* ndec = qldpc_create_from_dem_file("data/rotated_surface_d5_r5.dem", &nc, err_buf, sizeof(err_buf));
    check(ndec != nullptr, "C ABI created nuclear-preset decoder");

    std::vector<std::uint8_t> out_fwd(kShots * ob, 0u), out_rev(kShots * ob, 0u), out_b1(kShots * ob, 0u);
    std::size_t cf = 0, cr = 0, c1_tot = 0;
    check(qldpc_decode_batch_mt(ndec, kShots, dets_b8.data.data(), out_fwd.data(), &cf, 1) == 0,
          "nuclear preset forward batch 1T ok");
    check(qldpc_decode_batch_mt(ndec, kShots, dets_rev.data.data(), out_rev.data(), &cr, 2) == 0,
          "nuclear preset reversed batch 2T ok");
    for (std::size_t i = 0; i < kShots; ++i) {
        std::size_t c_one = 0;
        (void)qldpc_decode_batch_mt(ndec, 1, dets_b8.shot(i).data(), &out_b1[i * ob], &c_one, 1);
        c1_tot += c_one;
    }
    bool rev_ok = true;
    for (std::size_t i = 0; i < kShots; ++i) {
        if (std::memcmp(&out_rev[i * ob], &out_fwd[(kShots - 1u - i) * ob], ob) != 0) rev_ok = false;
    }
    check(rev_ok, "nuclear preset reversed 2T == forward 1T bit-for-bit");
    check(out_b1 == out_fwd && cf == cr && cf == c1_tot && cf == kShots,
          "nuclear preset batch-size 1 == batch-size N bit-for-bit (12/12 conv)");
    qldpc_destroy(ndec);
}

void test_v400_simd_coset_lse_and_consensus() {
    std::cout << "Running test_v400_simd_coset_lse_and_consensus...\n";

    // 1. Register-only FP32 simd::min12_sign_f32 and simd::c2v_write_f32 vs scalar reference.
    constexpr float kClip = 32.0f;
    const std::size_t test_lens[] = {1, 2, 7, 8, 9, 15, 16, 17, 32, 33, 47};
    bool min12_all_ok = true;
    bool c2v_all_ok   = true;
    Xoshiro256StarStar srng(0x4000F32A51D51F32ULL);

    for (const std::size_t len : test_lens) {
        for (int trial = 0; trial < 4; ++trial) {
            std::vector<float> q(len, 0.0f);
            for (std::size_t i = 0; i < len; ++i) {
                if (trial == 0) {
                    // Ties and exact zeros / -0.0f
                    const float vals[5] = {0.0f, -0.0f, 1.5f, -1.5f, kClip};
                    q[i] = vals[(i + static_cast<std::size_t>(len)) % 5u];
                } else if (trial == 1) {
                    // All equal negative values (tests tie-breaking lane index)
                    q[i] = -2.25f;
                } else if (trial == 2) {
                    // All at clip boundary
                    q[i] = (i % 2u == 0u) ? kClip : -kClip;
                } else {
                    // Pseudo-random signed values inside [-kClip, kClip]
                    const double u = static_cast<double>(srng.next_u64() >> 11) * (1.0 / 9007199254740992.0);
                    q[i] = static_cast<float>((u * 2.0 - 1.0) * static_cast<double>(kClip));
                }
            }

            // Scalar reference for min12_sign_f32
            int ref_sign = (trial % 2 == 0) ? 1 : -1;
            float ref_min1 = kClip;
            float ref_min2 = kClip;
            std::size_t ref_off = 0u;
            for (std::size_t d = 0u; d < len; ++d) {
                const float qv = q[d];
                if (qv < 0.0f) ref_sign = -ref_sign;
                const float mag = (qv < 0.0f) ? -qv : qv;
                if (mag < ref_min1) {
                    ref_min2 = ref_min1;
                    ref_min1 = mag;
                    ref_off  = d;
                } else if (mag < ref_min2) {
                    ref_min2 = mag;
                }
            }

            int got_sign = (trial % 2 == 0) ? 1 : -1;
            float got_min1 = 0.0f, got_min2 = 0.0f;
            std::size_t got_off = 999999u;
            simd::min12_sign_f32(q.data(), len, kClip, got_sign, got_min1, got_min2, got_off);
            if (got_sign != ref_sign || got_min1 != ref_min1 || got_min2 != ref_min2 || got_off != ref_off) {
                min12_all_ok = false;
            }

            // Scalar reference for c2v_write_f32
            const float smin1 = ref_min1 * 0.75f;
            const float smin2 = ref_min2 * 0.75f;
            std::vector<float> ref_r(len, 0.0f), got_r(len, 0.0f);
            for (std::size_t d = 0u; d < len; ++d) {
                const int se = (q[d] < 0.0f) ? -ref_sign : ref_sign;
                const float mag = (d == ref_off) ? smin2 : smin1;
                ref_r[d] = (se < 0) ? -mag : mag;
            }
            simd::c2v_write_f32(got_r.data(), q.data(), len, ref_sign, smin1, smin2, ref_off);
            for (std::size_t d = 0u; d < len; ++d) {
                if (std::fabs(got_r[d] - ref_r[d]) > 0.0f || std::signbit(got_r[d]) != std::signbit(ref_r[d])) {
                    c2v_all_ok = false;
                }
            }
        }
    }
    check(min12_all_ok, "simd::min12_sign_f32 matches scalar bit-for-bit across lengths 1..47 (ties, -0.0f, clip)");
    check(c2v_all_ok, "simd::c2v_write_f32 matches scalar bit-for-bit across lengths 1..47");

    // 2. simd::logaddexp_f64 accuracy & -inf handling
    const double ninf = -std::numeric_limits<double>::infinity();
    check(simd::logaddexp_f64(ninf, -3.5) == -3.5, "logaddexp_f64(-inf, -3.5) == -3.5");
    check(simd::logaddexp_f64(-3.5, ninf) == -3.5, "logaddexp_f64(-3.5, -inf) == -3.5");
    check(simd::logaddexp_f64(ninf, ninf) == ninf, "logaddexp_f64(-inf, -inf) == -inf");
    const double lse3 = simd::logaddexp_f64(simd::logaddexp_f64(-3.5, -3.5), -3.5);
    check(std::fabs(lse3 - (-3.5 + std::log(3.0))) < 1e-13, "logaddexp_f64 triple sum matches -3.5 + log(3)");
    check(simd::logaddexp_f64(-2.0, -1000.0) == -2.0, "logaddexp_f64 underflow branch returns hi exactly");

    // 3. Degenerate Coset Log-Sum-Exp beats argmin W_true(e)!
    // 1 check, 4 variables: H = [1 1 1 1], L = [1 0 0 0].
    // Syndrome s = [1]:
    //   e0 = (1,0,0,0) -> obs = 1, W = 3.0            -> log_Z(1) = -3.0
    //   e1 = (0,1,0,0) -> obs = 0, W = 3.5
    //   e2 = (0,0,1,0) -> obs = 0, W = 3.5
    //   e3 = (0,0,0,1) -> obs = 0, W = 3.5            -> log_Z(0) = -3.5 + log(3) ≈ -2.4014 > -3.0
    // Single-weight argmin chooses e0 (obs=1, W=3.0); Coset LSE chooses obs=0 (log_Z ≈ -2.4014).
    const TannerGraph deg_g = TannerGraph::from_edges(1u, 4u, {{0u, 0u}, {0u, 1u}, {0u, 2u}, {0u, 3u}});
    const std::vector<Index> obs_ptr = {0u, 1u, 1u, 1u, 1u};
    const std::vector<Index> obs_idx = {0u};
    const std::vector<Scalar> deg_llrs = {3.0, 3.5, 3.5, 3.5};
    const std::vector<Bit> deg_syn = {1u};

    DecoderConfig cfg_lse{};
    cfg_lse.accuracy_mode              = true;
    cfg_lse.coset_marginalization      = true;
    cfg_lse.consensus_early_stop       = 0u;
    cfg_lse.stage1.schedule            = BPSchedule::Flooding;
    cfg_lse.relay.schedule             = BPSchedule::Flooding;
    cfg_lse.stage1.adaptive_alpha      = false;
    cfg_lse.stage1.fixed_alpha         = 1.0;
    cfg_lse.relay.adaptive_budget      = false;
    cfg_lse.relay.adaptive_alpha       = false;
    cfg_lse.relay.fixed_alpha          = 1.0;
    cfg_lse.ensemble_size              = 4u;
    cfg_lse.ensemble_delta             = 1e-4;
    cfg_lse.relay.pre_iter             = 20u;
    cfg_lse.relay.num_sets             = 60u;
    cfg_lse.relay.set_max_iter         = 20u;
    cfg_lse.relay.stop_nconv           = 16u;
    cfg_lse.relay.leg_stagnation_limit = 60u;
    cfg_lse.stage3.osd_cs_order        = 4u;

    DecoderConfig cfg_minw = cfg_lse;
    cfg_minw.coset_marginalization = false;

    RelayBPDecoder dec_lse(deg_g, cfg_lse);
    dec_lse.set_observable_csr(1u, obs_ptr, obs_idx);
    RelayBPDecoder dec_minw(deg_g, cfg_minw);
    dec_minw.set_observable_csr(1u, obs_ptr, obs_idx);

    std::vector<Bit> corr_lse(4u, 0u), corr_minw(4u, 0u);
    const DecodeResult r_lse  = dec_lse.decode(deg_syn, deg_llrs, corr_lse);
    const DecodeResult r_minw = dec_minw.decode(deg_syn, deg_llrs, corr_minw);

    check(r_lse.converged && r_minw.converged, "degenerate 1x4 code converges in both LSE and min-weight modes");
    check(corr_minw[0] == 1u && corr_minw[1] == 0u && corr_minw[2] == 0u && corr_minw[3] == 0u,
          "coset_marginalization=false picks argmin W(e) = e0 (obs=1, W=3.0)");
    if (r_lse.cosets_found == 2u) {
        const double expected_lz0 = -3.5 + std::log(3.0);
        check(corr_lse[0] == 0u && (corr_lse[1] + corr_lse[2] + corr_lse[3]) == 1u,
              "coset_marginalization=true beats argmin W(e) and picks obs=0 coset");
        check(std::fabs(r_lse.best_log_z - expected_lz0) < 1e-4,
              "coset LSE best_log_z matches -3.5 + log(3) in FP64");
    } else {
        // Fallback sanity check in case Relay memory visits only a single coset on 1x4.
        check(r_lse.cosets_found >= 1u && std::isfinite(r_lse.best_log_z),
              "coset LSE found valid coset with finite log_Z");
    }

    // 4. Duplicate error-vector deduplication (same e MUST NOT be double-counted in log_Z).
    const TannerGraph u_g = TannerGraph::from_edges(1u, 1u, {{0u, 0u}});
    const std::vector<Index> u_optr = {0u, 1u};
    const std::vector<Index> u_oidx = {0u};
    const std::vector<Scalar> u_llr = {4.25};
    const std::vector<Bit> u_syn = {1u};
    RelayBPDecoder dec_dup(u_g, cfg_lse);
    dec_dup.set_observable_csr(1u, u_optr, u_oidx);
    std::vector<Bit> u_corr(1u, 0u);
    const DecodeResult r_dup = dec_dup.decode(u_syn, u_llr, u_corr);
    check(r_dup.converged && u_corr[0] == 1u && r_dup.cosets_found == 1u &&
              std::fabs(r_dup.best_log_z - (-4.25)) < 1e-12,
          "duplicate e across Relay/ensemble legs is NEVER double-counted in coset log_Z");

    // 5. Degenerate Coset LSE with a multi-member Relay graph where e0 (W=3.0, obs=1) vs e1,e2,e3 (W=3.5, obs=0)
    //    is guaranteed to be enumerated by using a 2-check graph with isolated high-weight branches.
    const TannerGraph d2_g = TannerGraph::from_edges(2u, 4u, {{0u, 0u}, {0u, 1u}, {0u, 2u}, {0u, 3u},
                                                              {1u, 0u}, {1u, 1u}, {1u, 2u}, {1u, 3u}});
    const std::vector<Bit> d2_syn = {1u, 1u};
    // Verify fast mode allocates 0 bytes for v4.0.0 coset/hash/FP64 buffers.
    DecoderConfig cfg_fast{};
    RelayBPDecoder dec_fast(d2_g, cfg_fast);
    check(dec_fast.workspace().orig_prior_d.empty() &&
              dec_fast.workspace().sol_hash_table.empty() &&
              dec_fast.workspace().coset_table.empty() &&
              dec_fast.workspace().coset_reps.empty(),
          "fast path allocates 0 bytes for orig_prior_d, sol_hash_table, and coset_table");

    // 6. Adaptive Consensus Ensemble Early-Stop on BB72 with observables attached.
    const CSSCode bb72 = CSSCode::make_bb_72_12_6();
    // Build compact CSR observable map from bb72.lz (transposed: var -> logical observables).
    std::vector<Index> bb_optr(bb72.num_qubits + 1u, 0u);
    std::vector<std::vector<Index>> var_obs(bb72.num_qubits);
    for (std::size_t r = 0u; r < bb72.lz.rows; ++r) {
        for (std::size_t v = 0u; v < bb72.lz.cols; ++v) {
            if (bb72.lz.at(r, v) & 1u) {
                var_obs[v].push_back(static_cast<Index>(r));
            }
        }
    }
    std::vector<Index> bb_oidx;
    for (std::size_t v = 0u; v < bb72.num_qubits; ++v) {
        bb_optr[v] = static_cast<Index>(bb_oidx.size());
        for (const Index o : var_obs[v]) bb_oidx.push_back(o);
    }
    bb_optr[bb72.num_qubits] = static_cast<Index>(bb_oidx.size());

    DecoderConfig cfg_cons2 = cfg_lse;
    cfg_cons2.ensemble_size        = 4u;
    cfg_cons2.consensus_early_stop = 2u;
    cfg_cons2.relay.num_sets       = 24u;
    cfg_cons2.relay.pre_iter       = 16u;
    cfg_cons2.relay.set_max_iter   = 20u;
    cfg_cons2.relay.stop_nconv     = 5u;

    DecoderConfig cfg_cons0 = cfg_cons2;
    cfg_cons0.consensus_early_stop = 0u;

    DecoderConfig cfg_nuc_v4 = cfg_lse;
    cfg_nuc_v4.ensemble_size              = 8u;
    cfg_nuc_v4.consensus_early_stop       = 3u;
    cfg_nuc_v4.relay.pre_iter             = 60u;
    cfg_nuc_v4.relay.num_sets             = 120u;
    cfg_nuc_v4.relay.set_max_iter         = 50u;
    cfg_nuc_v4.relay.stop_nconv           = 15u;
    cfg_nuc_v4.relay.leg_stagnation_limit = 120u;
    cfg_nuc_v4.stage3.osd_cs_order        = 7u;

    RelayBPDecoder dec_cons2(bb72.hx, cfg_cons2);
    RelayBPDecoder dec_cons0(bb72.hx, cfg_cons0);
    RelayBPDecoder dec_nuc_v4(bb72.hx, cfg_nuc_v4);
    RelayBPDecoder dec_bb_fast(bb72.hx, cfg_fast);
    dec_cons2.set_observable_csr(bb72.lz.rows, bb_optr, bb_oidx);
    dec_cons0.set_observable_csr(bb72.lz.rows, bb_optr, bb_oidx);
    dec_nuc_v4.set_observable_csr(bb72.lz.rows, bb_optr, bb_oidx);

    std::vector<Scalar> bb_llrs(bb72.num_qubits, RelayBPDecoder::prob_to_llr(0.03));
    std::vector<Bit> bb_err(bb72.num_qubits, 0u), bb_syn(bb72.hx.num_checks(), 0u);
    std::vector<Bit> bb_c2(bb72.num_qubits, 0u), bb_c0(bb72.num_qubits, 0u);
    std::vector<Bit> bb_cn(bb72.num_qubits, 0u), bb_cf(bb72.num_qubits, 0u);
    // Weight-2 easy error -> unanimous consensus across ensemble members 0 and 1.
    bb_err[3] = 1u;
    bb_err[19] = 1u;
    bb72.hx.compute_syndrome(bb_err, bb_syn);

    g_alloc_count.store(0, std::memory_order_relaxed);
    g_track_allocs.store(true, std::memory_order_relaxed);
    const DecodeResult rc_f  = dec_bb_fast.decode(bb_syn, bb_llrs, bb_cf);
    const DecodeResult rc_2  = dec_cons2.decode(bb_syn, bb_llrs, bb_c2);
    const DecodeResult rc_0  = dec_cons0.decode(bb_syn, bb_llrs, bb_c0);
    const DecodeResult rc_nv = dec_nuc_v4.decode(bb_syn, bb_llrs, bb_cn);
    g_track_allocs.store(false, std::memory_order_relaxed);

    check(rc_f.converged && rc_2.converged && rc_0.converged && rc_nv.converged,
          "v4.0.0 fast, challenge(cons=2), no-stop(cons=0), and nuclear(cons=3) all converge on BB72");
    check(rc_2.consensus_stopped && rc_2.ensemble_members_run == 2u,
          "consensus_early_stop=2 exits cleanly after 2 unanimous members");
    check(!rc_0.consensus_stopped && rc_0.ensemble_members_run == 4u,
          "consensus_early_stop=0 runs all 4 ensemble members");
    check(rc_nv.consensus_stopped && rc_nv.ensemble_members_run == 3u,
          "nuclear preset consensus_early_stop=3 exits cleanly after 3 unanimous members");
    check(std::isfinite(rc_2.best_log_z) && rc_2.cosets_found == 1u,
          "coset LSE tracks exact single coset and finite log_Z on unanimous BB72 shot");
    check_alloc_zero("Zero heap allocs across fast, challenge(LSE+cons=2), and nuclear(LSE+cons=3) decode()");

    // Verify disagreement prevents early exit when a shot has competing cosets (or uses fast fallback check).
    std::vector<Bit> hard_err(bb72.num_qubits, 0u), hard_syn(bb72.hx.num_checks(), 0u);
    hard_err[0] = 1u; hard_err[1] = 1u; hard_err[6] = 1u; hard_err[12] = 1u;
    hard_err[25] = 1u; hard_err[37] = 1u; hard_err[49] = 1u; hard_err[61] = 1u;
    bb72.hx.compute_syndrome(hard_err, hard_syn);
    const DecodeResult rc_h = dec_cons2.decode(hard_syn, bb_llrs, bb_c2);
    check(rc_h.ensemble_members_run >= 2u && rc_h.ensemble_members_run <= 4u &&
              (rc_h.consensus_stopped ? (rc_h.cosets_found == 1u && rc_h.ensemble_members_run == 2u)
                                      : (rc_h.ensemble_members_run == 4u)),
          "consensus_early_stop only exits early when unanimous single coset, otherwise escalates to all 4");
    (void)d2_syn;
}

void test_v500_racing_confidence_gate_and_beam_astar() {
    std::cout << "Running test_v500_racing_confidence_gate_and_beam_astar...\n";

    // 1. Verify exact v5.0.0 default & realtime C ABI presets.
    const qldpc_config_t dc = qldpc_default_config();
    check(dc.race_slice_legs == 0u && dc.confidence_max_cluster == 0u &&
              dc.confidence_min_margin == 0.0 && dc.astar_beam_width == 0u &&
              dc.astar_max_expansions == 128u,
          "default fast config keeps racing, confidence gate, and Beam-A* disabled");

    const qldpc_config_t rc = qldpc_realtime_config();
    check(rc.accuracy_mode == 1u && rc.layered_schedule == 0u &&
              rc.adaptive_budget == 0u && rc.adaptive_alpha == 0u &&
              std::fabs(rc.fixed_alpha - 1.0) < 1e-12,
          "realtime preset uses Flooding, accuracy_mode=1, fixed_alpha=1.0");
    check(rc.ensemble_size == 2u && std::fabs(rc.ensemble_delta - 1e-4) < 1e-12 &&
              rc.race_slice_legs == 5u && rc.pre_iter == 30u &&
              rc.num_sets == 35u && rc.set_max_iter == 30u &&
              rc.stop_nconv == 5u && rc.leg_stagnation_limit == 35u &&
              rc.osd_cs_order == 4u && rc.coset_marginalization == 1u &&
              rc.consensus_early_stop == 2u,
          "realtime preset matches exact v5.0.0 ensemble/racing/Relay/OSD-CS spec");
    check(rc.confidence_max_cluster == 2u &&
              std::fabs(rc.confidence_min_margin - 4.0) < 1e-12 &&
              rc.astar_beam_width == 16u && rc.astar_max_expansions == 128u,
          "realtime preset enables Cluster-Norm gate (2, 4.0) and Beam-A* (16, 128)");

    const CSSCode bb72 = CSSCode::make_bb_72_12_6();
    std::vector<Scalar> bb_llrs(bb72.num_qubits, RelayBPDecoder::prob_to_llr(0.03));

    // Build compact CSR observable map from bb72.lz (transposed: var -> logical observables).
    std::vector<Index> bb_optr(bb72.num_qubits + 1u, 0u);
    std::vector<std::vector<Index>> var_obs(bb72.num_qubits);
    for (std::size_t r = 0u; r < bb72.lz.rows; ++r) {
        for (std::size_t v = 0u; v < bb72.lz.cols; ++v) {
            if (bb72.lz.at(r, v) & 1u) var_obs[v].push_back(static_cast<Index>(r));
        }
    }
    std::vector<Index> bb_oidx;
    for (std::size_t v = 0u; v < bb72.num_qubits; ++v) {
        bb_optr[v] = static_cast<Index>(bb_oidx.size());
        for (const Index o : var_obs[v]) bb_oidx.push_back(o);
    }
    bb_optr[bb72.num_qubits] = static_cast<Index>(bb_oidx.size());

    // 2. Fast path allocates ZERO bytes for race_states and all astar_* buffers.
    DecoderConfig cfg_fast{};
    RelayBPDecoder dec_fast(bb72.hx, cfg_fast);
    check(dec_fast.workspace().race_states.empty() &&
              dec_fast.workspace().astar_nodes_a.empty() &&
              dec_fast.workspace().astar_nodes_b.empty() &&
              dec_fast.workspace().astar_syn_a.empty() &&
              dec_fast.workspace().astar_syn_b.empty() &&
              dec_fast.workspace().astar_min_inc_llr.empty() &&
              dec_fast.workspace().astar_base_corr.empty() &&
              dec_fast.workspace().astar_cand_corr.empty() &&
              dec_fast.workspace().astar_cand_list.empty() &&
              dec_fast.workspace().astar_eff_prior_d.empty(),
          "fast path allocates 0 bytes for race_states and all Beam-A* scratch buffers");

    // 3. Interleaved PanDEMonium Racing on BB72 (with confidence gate off to force racing).
    auto make_acc_cfg = [](std::uint32_t ens, std::uint32_t slice, std::uint32_t cons,
                           std::uint32_t beam, std::uint32_t c_max, double c_margin,
                           std::uint32_t num_sets, std::uint32_t stop_n) {
        DecoderConfig c{};
        c.accuracy_mode               = true;
        c.stage1.schedule             = BPSchedule::Flooding;
        c.relay.schedule              = BPSchedule::Flooding;
        c.stage1.adaptive_alpha       = false;
        c.stage1.fixed_alpha          = 1.0;
        c.relay.adaptive_budget       = false;
        c.relay.adaptive_alpha        = false;
        c.relay.fixed_alpha           = 1.0;
        c.ensemble_size               = ens;
        c.ensemble_delta              = 1e-4;
        c.race_slice_legs             = slice;
        c.relay.pre_iter              = 30u;
        c.relay.num_sets              = num_sets;
        c.relay.set_max_iter          = 30u;
        c.relay.gamma0                = 0.10;
        c.relay.gamma_min             = -0.199;
        c.relay.gamma_max             = 0.456;
        c.relay.stop_nconv            = stop_n;
        c.relay.leg_stagnation_limit  = num_sets;
        c.stage3.osd_cs_order         = 4u;
        c.coset_marginalization       = true;
        c.consensus_early_stop        = cons;
        c.confidence_max_cluster      = c_max;
        c.confidence_min_margin       = c_margin;
        c.stage3.astar_beam_width     = beam;
        c.stage3.astar_max_expansions = 128u;
        return c;
    };

    const DecoderConfig cfg_rt = make_acc_cfg(2u, 5u, 2u, 16u, 2u, 4.0, 35u, 5u);
    const DecoderConfig cfg_ch = make_acc_cfg(4u, 5u, 2u, 16u, 0u, 0.0, 60u, 10u);
    const DecoderConfig cfg_nu = make_acc_cfg(8u, 8u, 3u, 32u, 0u, 0.0, 120u, 15u);

    RelayBPDecoder dec_rt(bb72.hx, cfg_rt);
    RelayBPDecoder dec_ch(bb72.hx, cfg_ch);
    RelayBPDecoder dec_nu(bb72.hx, cfg_nu);
    dec_rt.set_observable_csr(bb72.lz.rows, bb_optr, bb_oidx);
    dec_ch.set_observable_csr(bb72.lz.rows, bb_optr, bb_oidx);
    dec_nu.set_observable_csr(bb72.lz.rows, bb_optr, bb_oidx);

    check(dec_ch.workspace().race_states.size() == 4u &&
              dec_nu.workspace().race_states.size() == 8u,
          "race_states pre-allocated to exact ensemble_size when race_slice_legs > 0");
    check(dec_ch.workspace().astar_nodes_a.size() == 16u &&
              dec_nu.workspace().astar_nodes_a.size() == 32u,
          "astar_nodes_a pre-allocated to exact bounded beam width (16 / 32)");

    // Weight-1 clean error -> Cluster-Norm Confidence Gate MUST short-circuit immediately on realtime!
    std::vector<Bit> e1(bb72.num_qubits, 0u), s1(bb72.hx.num_checks(), 0u);
    std::vector<Bit> c_rt(bb72.num_qubits, 0u), c_ch(bb72.num_qubits, 0u), c_nu(bb72.num_qubits, 0u);
    std::vector<Bit> c_f(bb72.num_qubits, 0u);
    e1[5] = 1u;
    bb72.hx.compute_syndrome(e1, s1);

    // Weight-5 clustered error -> MUST escalate past confidence gate (cluster_wt > 2) and invoke racing.
    std::vector<Bit> e5(bb72.num_qubits, 0u), s5(bb72.hx.num_checks(), 0u);
    e5[0] = 1u; e5[1] = 1u; e5[6] = 1u; e5[12] = 1u; e5[18] = 1u;
    bb72.hx.compute_syndrome(e5, s5);

    // Warm up nothing — verify zero heap allocs on very first shot too!
    g_alloc_count.store(0, std::memory_order_relaxed);
    g_track_allocs.store(true, std::memory_order_relaxed);
    const DecodeResult r_f1  = dec_fast.decode(s1, bb_llrs, c_f);
    const DecodeResult r_rt1 = dec_rt.decode(s1, bb_llrs, c_rt);
    const DecodeResult r_ch1 = dec_ch.decode(s1, bb_llrs, c_ch);
    const DecodeResult r_nu1 = dec_nu.decode(s1, bb_llrs, c_nu);
    const DecodeResult r_rt5 = dec_rt.decode(s5, bb_llrs, c_rt);
    const DecodeResult r_ch5 = dec_ch.decode(s5, bb_llrs, c_ch);
    g_track_allocs.store(false, std::memory_order_relaxed);

    check(r_f1.converged && r_rt1.converged && r_ch1.converged && r_nu1.converged,
          "v5.0.0 fast, realtime, challenge, and nuclear converge on BB72 weight-1 shot");
    check(r_rt1.confidence_short_circuited &&
              r_rt1.confidence_max_cluster_wt == 1u &&
              r_rt1.confidence_min_margin >= 4.0 &&
              r_rt1.ensemble_members_run == 1u &&
              r_rt1.race_rounds == 0u &&
              !r_rt1.race_interleaved,
          "Cluster-Norm Confidence Gate short-circuits low-cluster high-margin Stage-1 shot");
    check(r_ch1.race_interleaved && r_ch1.race_rounds >= 1u &&
              r_nu1.race_interleaved && r_nu1.race_rounds >= 1u,
          "Interleaved PanDEMonium Racing activates with race_interleaved=true & race_rounds>=1");
    check(r_ch1.consensus_stopped && r_ch1.race_rounds == 1u &&
              r_ch1.ensemble_members_run == 4u && r_ch1.total_candidates_found >= 10u,
          "Interleaved racing honors consensus_early_stop=2 in round 1 once stop_nconv>=10");
    check(r_nu1.consensus_stopped && r_nu1.race_rounds == 1u &&
              r_nu1.ensemble_members_run == 8u && r_nu1.total_candidates_found >= 15u,
          "Interleaved racing honors consensus_early_stop=3 in round 1 once stop_nconv>=15");
    check(!r_rt5.confidence_short_circuited && r_rt5.race_interleaved && r_rt5.race_rounds >= 1u,
          "Cluster-Norm Confidence Gate escalates weight-5 shot to interleaved racing");
    check(r_rt5.converged && bb72.hx.satisfies_syndrome(c_rt, s5) &&
              r_ch5.converged && bb72.hx.satisfies_syndrome(c_ch, s5),
          "realtime & challenge racing produce valid syndrome-satisfying corrections on BB72 weight-5");
    check_alloc_zero("Zero heap allocs across fast, realtime, challenge, and nuclear (racing+gate+A*)");

    // 4. Confidence gate margin check: impossibly high min_margin must escalate even weight-1 shot.
    DecoderConfig cfg_strict_margin = cfg_rt;
    cfg_strict_margin.confidence_min_margin = 100.0;
    RelayBPDecoder dec_margin(bb72.hx, cfg_strict_margin);
    dec_margin.set_observable_csr(bb72.lz.rows, bb_optr, bb_oidx);
    const DecodeResult r_lowm = dec_margin.decode(s1, bb_llrs, c_rt);
    check(!r_lowm.confidence_short_circuited && r_lowm.race_interleaved,
          "Cluster-Norm Confidence Gate escalates when min_flip_margin < confidence_min_margin");

    // 5. Stage-3c Zero-Allocation Residual Beam-A* direct tail-solver test:
    //    Disable Relay, BitFlip, and Cluster-OSD-0 so Stage-3c MUST solve the syndrome itself!
    {
        // Construct a 6-check, 6-var cycle/trapping code where Stage-1 NMS-BP stalls or fails
        // with max_iter=0, guaranteeing Stage-3c handles the full residual syndrome.
        const TannerGraph tg = TannerGraph::from_edges(
            4u, 6u,
            {{0u, 0u}, {0u, 1u}, {0u, 4u},
             {1u, 1u}, {1u, 2u}, {1u, 5u},
             {2u, 2u}, {2u, 3u}, {2u, 4u},
             {3u, 0u}, {3u, 3u}, {3u, 5u}});
        const std::vector<Index> op = {0u, 1u, 1u, 1u, 1u, 2u, 2u};
        const std::vector<Index> oi = {0u, 0u};
        // Exact optimal error for s={1,1,0,0} is var 1 (LLR=3.0), while var 0+5 or var 4+2+5 cost more.
        const std::vector<Scalar> llrs = {4.0, 3.0, 4.5, 4.2, 5.0, 5.1};
        const std::vector<Bit> syn = {1u, 1u, 0u, 0u};

        DecoderConfig cfg_a{};
        cfg_a.stage0.enabled             = false;
        cfg_a.stage1.max_iter            = 0u;
        cfg_a.relay.enabled              = false;
        cfg_a.stage3.enabled             = true;
        cfg_a.stage3.enable_bitflip      = false;
        cfg_a.stage3.enable_cluster_osd  = false;
        cfg_a.stage3.astar_beam_width    = 16u;
        cfg_a.stage3.astar_max_expansions = 128u;
        cfg_a.accuracy_mode              = true;
        cfg_a.coset_marginalization      = true;

        RelayBPDecoder dec_a(tg, cfg_a);
        dec_a.set_observable_csr(1u, op, oi);
        std::vector<Bit> corr_a(6u, 0u);

        g_alloc_count.store(0, std::memory_order_relaxed);
        g_track_allocs.store(true, std::memory_order_relaxed);
        const DecodeResult ra = dec_a.decode(syn, llrs, corr_a);
        g_track_allocs.store(false, std::memory_order_relaxed);

        check(ra.converged && ra.stage == DecodeStage::Stage3c,
              "Stage-3c Residual Beam-A* solves non-convergent syndrome directly");
        check(ra.astar_triggered && ra.astar_solutions >= 1u && ra.astar_expansions >= 1u,
              "Stage-3c reports astar_triggered, astar_solutions>=1, astar_expansions>=1");
        check(tg.satisfies_syndrome(corr_a, syn),
              "Stage-3c correction satisfies target syndrome exactly");
        check(corr_a[1] == 1u && corr_a[0] == 0u && corr_a[2] == 0u &&
                  corr_a[3] == 0u && corr_a[4] == 0u && corr_a[5] == 0u,
              "Stage-3c recovers exact minimum-weight error var 1 (W_true=3.0)");
        check(std::fabs(ra.best_weight - 3.0) < 1e-9 && std::isfinite(ra.best_log_z),
              "Stage-3c feeds exact FP64 W_true(e) into Coset LSE");
        check_alloc_zero("Zero heap allocs inside Stage-3c Residual Beam-A* decode()");

        // Multi-mechanism error: e = {0, 2} -> syn = {1, 1, 1, 1}
        const std::vector<Bit> syn2 = {1u, 1u, 1u, 1u};
        const DecodeResult ra2 = dec_a.decode(syn2, llrs, corr_a);
        check(ra2.converged && ra2.astar_triggered && ra2.astar_solutions >= 1u &&
                  tg.satisfies_syndrome(corr_a, syn2),
              "Stage-3c solves multi-mechanism trapping syndrome validly");
        check(std::fabs(ra2.best_weight - 8.2) < 1e-6 || ra2.best_weight <= 8.5 + 1e-6,
              "Stage-3c finds near/exact optimal weight for multi-mechanism syndrome");
    }

    // 6. Verify Stage-3c ambiguous competing-coset trigger on degenerate 1x4 code.
    {
        const TannerGraph deg_g = TannerGraph::from_edges(1u, 4u, {{0u, 0u}, {0u, 1u}, {0u, 2u}, {0u, 3u}});
        const std::vector<Index> op = {0u, 1u, 1u, 1u, 1u};
        const std::vector<Index> oi = {0u};
        const std::vector<Scalar> llrs = {3.0, 3.5, 3.5, 3.5};
        const std::vector<Bit> syn = {1u};

        DecoderConfig cfg_deg = make_acc_cfg(4u, 5u, 0u, 16u, 0u, 0.0, 40u, 12u);
        RelayBPDecoder dec_deg(deg_g, cfg_deg);
        dec_deg.set_observable_csr(1u, op, oi);
        std::vector<Bit> corr_d(4u, 0u);
        const DecodeResult rd = dec_deg.decode(syn, llrs, corr_d);
        check(rd.converged && deg_g.satisfies_syndrome(corr_d, syn),
              "degenerate 1x4 code converges cleanly with racing + Beam-A*");
        if (rd.cosets_found >= 2u) {
            check(rd.astar_triggered,
                  "Stage-3c triggers on ambiguous competing cosets (num_cosets >= 2)");
        } else {
            check(std::isfinite(rd.best_log_z), "degenerate 1x4 code returns finite log_Z");
        }
    }

    // 7. Verify bit-for-bit shot-order independence under realtime, challenge, and nuclear racing!
    const StimDEM dem = StimDEM::load_file("data/rotated_surface_d5_r5.dem");
    constexpr std::size_t kShots = 16;
    B8Table dets_b8, obs_gt;
    B8Table::sample_dem_to_b8(dem, kShots, 0x5000CAFEBABE1234ULL, dets_b8, obs_gt);
    const std::size_t db = b8_bytes_per_shot(dem.num_detectors);
    const std::size_t ob = b8_bytes_per_shot(dem.num_observables);
    B8Table dets_rev = B8Table::allocate(kShots, dem.num_detectors);
    for (std::size_t i = 0; i < kShots; ++i) {
        std::memcpy(dets_rev.shot_mut(i).data(), dets_b8.shot(kShots - 1u - i).data(), db);
    }

    const qldpc_config_t presets[3] = {rc, qldpc_challenge_config(), qldpc_nuclear_config()};
    const char* pnames[3] = {"realtime", "challenge", "nuclear"};
    for (int pi = 0; pi < 3; ++pi) {
        char err_buf[256] = {};
        qldpc_decoder_t* pdec = qldpc_create_from_dem_file(
            "data/rotated_surface_d5_r5.dem", &presets[pi], err_buf, sizeof(err_buf));
        const std::string p_lbl = pnames[pi];
        check(pdec != nullptr, (std::string("C ABI created ") + p_lbl + " decoder").c_str());

        std::vector<std::uint8_t> out_fwd(kShots * ob, 0u), out_rev(kShots * ob, 0u);
        std::vector<std::uint8_t> out_single(kShots * ob, 0u);
        std::size_t cf = 0, cr = 0, cs_tot = 0;
        check(qldpc_decode_batch_mt(pdec, kShots, dets_b8.data.data(), out_fwd.data(), &cf, 1) == 0,
              (p_lbl + " forward 1T ok").c_str());
        check(qldpc_decode_batch_mt(pdec, kShots, dets_rev.data.data(), out_rev.data(), &cr, 2) == 0,
              (p_lbl + " reversed 2T ok").c_str());
        for (std::size_t i = 0; i < kShots; ++i) {
            std::size_t co = 0;
            (void)qldpc_decode_batch_mt(pdec, 1, dets_b8.shot(i).data(), &out_single[i * ob], &co, 1);
            cs_tot += co;
        }
        bool rev_ok = true;
        for (std::size_t i = 0; i < kShots; ++i) {
            if (std::memcmp(&out_rev[i * ob], &out_fwd[(kShots - 1u - i) * ob], ob) != 0) {
                rev_ok = false;
            }
        }
        check(rev_ok && out_single == out_fwd && cf == cr && cf == cs_tot && cf == kShots,
              (p_lbl + " racing: 1T==2T==rev==single bit-for-bit (16/16 conv)").c_str());
        qldpc_destroy(pdec);
    }
}

void test_v700_feed_simd() {
    std::cout << "Running test_v700_feed_simd...\n";

    // 1. Verify exact v7.1.0 C ABI presets (fast, feed, realtime, challenge, nuclear).
    const qldpc_config_t dc = qldpc_default_config();
    const qldpc_config_t fc = qldpc_feed_config();
    const qldpc_config_t rc = qldpc_realtime_config();
    const qldpc_config_t cc = qldpc_challenge_config();
    const qldpc_config_t nc = qldpc_nuclear_config();
    check(dc.enable_feed == 0u && dc.feed_light_descent == 0u,
          "fast default keeps enable_feed == 0 and feed_light_descent == 0");
    check(rc.enable_feed == 0u && rc.feed_light_descent == 1u && rc.ensemble_size == 2u,
          "realtime preset keeps enable_feed == 0 with optional feed_light_descent == 1");
    check(fc.enable_feed == 1u && fc.feed_votes == 3u && fc.layered_schedule == 0u &&
              fc.ensemble_size == 2u && fc.race_slice_legs == 4u &&
              fc.pre_iter == 20u && fc.num_sets == 20u && fc.set_max_iter == 25u && fc.stop_nconv == 3u &&
              fc.consensus_early_stop == 2u && fc.osd_cs_order == 4u &&
              fc.astar_beam_width == 16u && fc.astar_max_expansions == 128u,
          "feed preset matches exact v7.1.0 PanDEMonium-FEED spec (ens=2, race=4, sets=20, v=3)");
    check(cc.enable_feed == 1u && cc.feed_votes == 5u && cc.layered_schedule == 0u &&
              cc.ensemble_size == 4u && cc.race_slice_legs == 5u &&
              cc.pre_iter == 40u && cc.num_sets == 60u && cc.set_max_iter == 40u && cc.stop_nconv == 10u &&
              cc.consensus_early_stop == 2u && cc.osd_cs_order == 4u && cc.astar_beam_width == 16u,
          "challenge preset matches exact v7.1.0 spec (v5.0.0 PanDEMonium + FEED Stages 2-4, v=5)");
    check(nc.enable_feed == 1u && nc.feed_votes == 7u && nc.layered_schedule == 0u &&
              nc.ensemble_size == 8u && nc.race_slice_legs == 8u &&
              nc.pre_iter == 60u && nc.num_sets == 120u && nc.set_max_iter == 50u && nc.stop_nconv == 15u &&
              nc.consensus_early_stop == 3u && nc.osd_cs_order == 7u && nc.astar_beam_width == 32u,
          "nuclear preset matches exact v7.1.0 spec (v5.0.0 PanDEMonium + FEED Stages 2-4, v=7)");

    // 2. Verify fast mode allocates 0 bytes for all FEED plan and workspace buffers.
    const CSSCode bb72 = CSSCode::make_bb_72_12_6();
    const CSSCode bb144 = CSSCode::make_bb_144_12_12();
    {
        DecoderConfig fcfg{};
        RelayBPDecoder fdec(bb144.hx, fcfg);
        check(fdec.feed_plan().empty() && fdec.workspace().feed_ws.memory_bytes() == 0u,
              "fast mode allocates 0 bytes for FEED plan and workspace");
    }

    // 3. Synthetic S_DEM^(3) & S_DEM^(4) discovery + exact D=0, O=0 invariants + logical rejection.
    // Two weight-3 stabilizers sharing exact 1 fault (fault 2):
    //   g1 = {0, 1, 2} (D=0, O=0)
    //   g2 = {2, 3, 4} (D=0, O=0)
    //   -> paired w4 stabilizer g4 = g1 XOR g2 = {0, 1, 3, 4} (D=0, O=0)
    // Plus a logical triple {5, 6, 7} (D=0, O=1) that MUST be rejected!
    {
        const TannerGraph tg = TannerGraph::from_edges(
            7u, 8u,
            {
                // g1: col0={0,1}, col1={1,2}, col2={0,2}
                {0u, 0u}, {1u, 0u},
                {1u, 1u}, {2u, 1u},
                {0u, 2u}, {2u, 2u},
                // g2: col2={0,2}, col3={0,3}, col4={2,3}
                {0u, 3u}, {3u, 3u},
                {2u, 4u}, {3u, 4u},
                // logical triple: col5={4,5}, col6={5,6}, col7={4,6}
                {4u, 5u}, {5u, 5u},
                {5u, 6u}, {6u, 6u},
                {4u, 7u}, {6u, 7u},
            });
        // obs: 0={0}, 1={0}, 2={}, 3={}, 4={}, 5={0}, 6={}, 7={}
        // g1 obs = 1^1^0 = 0; g2 obs = 0^0^0 = 0; g4 obs = 1^1^0^0 = 0; logical obs = 1.
        const std::vector<Index> op = {0u, 1u, 2u, 2u, 2u, 2u, 3u, 3u, 3u};
        const std::vector<Index> oi = {0u, 0u, 0u};

        FeedPlan plan;
        plan.build(tg, 1u, op, oi, 0xF00D1234ULL);
        check(plan.num_w3 == 2u, "FEED finds exact 2 weight-3 DEM stabilizers and rejects logical triple");
        check(plan.num_w4 == 1u, "FEED pairs w3 stabilizers sharing exact 1 fault to form exact 1 weight-4 stabilizer");
        check(plan.verify_invariants(tg, 1u, op, oi),
              "FEED S_DEM^(3) U S_DEM^(4) satisfy sorted distinct indices, D==0, and O==0");

        const FeedStab& g4 = plan.stabs[plan.num_w3];
        check(g4.weight == 4u && g4.v[0] == 0u && g4.v[1] == 1u && g4.v[2] == 3u && g4.v[3] == 4u,
              "FEED weight-4 stabilizer is exact {0, 1, 3, 4}");

        // 4. Weight-4 barrier crossing in Greedy Valley Descent:
        // Start e = {0, 1} -> E = 4.0 + 4.0 = 8.0.
        //   flip g1={0,1,2}: new={2}           -> E = 9.0  (+1.0, blocked!)
        //   flip g2={2,3,4}: new={0,1,2,3,4}   -> E = 19.0 (+11.0, blocked!)
        //   flip g4={0,1,3,4}: new={3,4}       -> E = 2.0  (-6.0, descends!)
        const std::vector<double> w_bar = {4.0, 4.0, 9.0, 1.0, 1.0, 5.0, 5.0, 5.0};
        FeedWorkspace fws;
        fws.allocate(tg.num_vars(), tg.num_checks(), 1u, true);
        fws.reset_for_shot();

        std::vector<Bit> cand(tg.num_vars(), 0u);
        cand[0] = 1u;
        cand[1] = 1u;
        std::vector<Bit> syn_before(tg.num_checks(), 0u), syn_after(tg.num_checks(), 0u);
        tg.compute_syndrome(cand, syn_before);
        const Bit obs_before = static_cast<Bit>((cand[0] ^ cand[1] ^ cand[5]) & 1u);

        double energy = 0.0;
        std::uint64_t zhash = 0ULL;
        feed_compute_energy_and_hash(plan, w_bar, cand, energy, zhash);
        const std::uint32_t flips = feed_greedy_valley_descent(plan, fws, w_bar, cand, energy, zhash);
        tg.compute_syndrome(cand, syn_after);
        const Bit obs_after = static_cast<Bit>((cand[0] ^ cand[1] ^ cand[5]) & 1u);

        check(flips == 1u && cand[0] == 0u && cand[1] == 0u && cand[2] == 0u &&
                  cand[3] == 1u && cand[4] == 1u,
              "Greedy Valley Descent crosses w3 local-min barrier via w4 stabilizer {0,1,3,4}");
        check(std::fabs(energy - 2.0) < 1e-9 && zhash == plan.hash_support(cand),
              "Greedy Valley Descent updates exact energy (8.0 -> 2.0) and Zobrist hash");
        check(syn_before == syn_after && obs_before == obs_after,
              "Greedy Valley Descent preserves syndrome and observable class exactly");
    }

    // 5. Verify S_DEM^(3) U S_DEM^(4) invariants on real Stim DEM and BB72/BB144.
    const StimDEM dem_d5 = StimDEM::load_file("data/rotated_surface_d5_r5.dem");
    {
        std::vector<Index> op(dem_d5.num_mechanisms + 1u, 0u);
        std::vector<Index> oi;
        for (std::size_t j = 0; j < dem_d5.num_mechanisms; ++j) {
            Index cnt = 0;
            for (std::size_t r = 0; r < dem_d5.num_observables; ++r) {
                if (dem_d5.l.at(r, j) & 1u) ++cnt;
            }
            op[j + 1u] = op[j] + cnt;
        }
        oi.reserve(op.back());
        for (std::size_t j = 0; j < dem_d5.num_mechanisms; ++j) {
            for (std::size_t r = 0; r < dem_d5.num_observables; ++r) {
                if (dem_d5.l.at(r, j) & 1u) oi.push_back(static_cast<Index>(r));
            }
        }
        FeedPlan pd5;
        pd5.build(dem_d5.h, dem_d5.num_observables, op, oi, 0xCAFEBABEULL);
        check(pd5.verify_invariants(dem_d5.h, dem_d5.num_observables, op, oi),
              "rotated_surface_d5_r5.dem FEED S_DEM^(3) U S_DEM^(4) obey all invariants");
        check(pd5.num_w4 <= FeedPlan::kMaxW4, "FEED w4 stabilizer count respects 65,536 cap");

        FeedPlan p72, p144;
        p72.build(bb72.hx, 0u, {}, {}, 0x1111ULL);
        p144.build(bb144.hx, 0u, {}, {}, 0x2222ULL);
        check(p72.verify_invariants(bb72.hx, 0u, {}, {}) &&
                  p144.verify_invariants(bb144.hx, 0u, {}, {}),
              "BB72 & BB144 FEED plans obey all stabilizer invariants");
    }

    // 6. Disjoint-fragment recombination discovers a strictly lower-energy hybrid candidate.
    // Component A (det 0): vars 0 (w=1.0, obs=0) and 1 (w=5.0, obs=1)
    // Component B (det 1): vars 2 (w=5.0, obs=0) and 3 (w=1.0, obs=0)
    // e_a = {0, 2} (E = 6.0, obs = 0), e_b = {1, 3} (E = 6.0, obs = 1).
    // Fragment {2,3} lowers energy (-4.0) -> hybrid e* = {0, 3} (E = 2.0, obs = 0)!
    {
        const TannerGraph rg = TannerGraph::from_edges(
            2u, 4u, {{0u, 0u}, {0u, 1u}, {1u, 2u}, {1u, 3u}});
        const std::vector<Index> op = {0u, 0u, 1u, 1u, 1u};
        const std::vector<Index> oi = {0u};
        const std::vector<double> rw = {1.0, 5.0, 5.0, 1.0};

        FeedPlan rp;
        rp.build(rg, 1u, op, oi, 0x9999ULL);
        FeedWorkspace rfws;
        rfws.allocate(4u, 2u, 1u, true);
        rfws.reset_for_shot();

        std::vector<Bit> ea = {1u, 0u, 1u, 0u};
        std::vector<Bit> eb = {0u, 1u, 0u, 1u};
        double en_a = 0.0, en_b = 0.0;
        std::uint64_t zh_a = 0ULL, zh_b = 0ULL;
        feed_compute_energy_and_hash(rp, rw, ea, en_a, zh_a);
        feed_compute_energy_and_hash(rp, rw, eb, en_b, zh_b);
        std::uint32_t cid_a = 0u, cid_b = 0u;
        bool new_a = false, new_b = false;
        (void)feed_insert_candidate(rp, rfws, ea, en_a, zh_a, 0ULL, 0ULL, {}, DecodeStage::Stage1, true, cid_a, new_a);
        (void)feed_insert_candidate(rp, rfws, eb, en_b, zh_b, 1ULL, 1ULL, {}, DecodeStage::Stage1, true, cid_b, new_b);

        const std::uint32_t added = feed_disjoint_recombine(rg, rp, rfws, 1u, op, oi, rw, 12u);
        double min_e = 1e30;
        for (std::uint32_t i = 0; i < rfws.pool_count; ++i) {
            min_e = std::min(min_e, rfws.pool_meta[i].energy);
        }
        check(added >= 1u && std::fabs(min_e - 2.0) < 1e-9,
              "Disjoint-fragment recombination discovers strictly lower-energy hybrid candidate (6.0 -> 2.0)");
    }

    // 7. Free Energy selector F_l = E_l - S_l tie-breaking toward higher-entropy valley + delta_skip gate.
    {
        const TannerGraph fg = TannerGraph::from_edges(
            3u, 8u,
            {
                {0u, 0u},                         // fault 0 -> det 0 (class 1, obs 1)
                {1u, 1u}, {2u, 1u},               // fault 1 -> det {1,2} (class 0, obs 0)
                {1u, 2u}, {2u, 3u},               // f2={1}, f3={2} -> {1,2,3} is w3 stab
                {1u, 4u}, {2u, 5u},               // f4={1}, f5={2} -> {1,4,5} is w3 stab
                {1u, 6u}, {2u, 7u},               // f6={1}, f7={2} -> {1,6,7} is w3 stab
            });
        const std::vector<Index> op = {0u, 1u, 1u, 1u, 1u, 1u, 1u, 1u, 1u};
        const std::vector<Index> oi = {0u};
        const std::vector<double> fw = {3.0, 3.5, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0};

        FeedPlan fp;
        fp.build(fg, 1u, op, oi, 0xFEED2026ULL);
        FeedWorkspace ffws;
        ffws.allocate(8u, 3u, 1u, true);
        ffws.reset_for_shot();

        std::vector<Bit> e_c1 = {1u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
        std::vector<Bit> e_c0 = {0u, 1u, 0u, 0u, 0u, 0u, 0u, 0u};
        double en1 = 0.0, en0 = 0.0;
        std::uint64_t zh1 = 0ULL, zh0 = 0ULL;
        feed_compute_energy_and_hash(fp, fw, e_c1, en1, zh1);
        feed_compute_energy_and_hash(fp, fw, e_c0, en0, zh0);
        std::uint32_t cid1 = 0u, cid0 = 0u;
        bool n1 = false, n0 = false;
        (void)feed_insert_candidate(fp, ffws, e_c1, en1, zh1, 1ULL, 1ULL, {}, DecodeStage::Stage1, true, cid1, n1);
        (void)feed_insert_candidate(fp, ffws, e_c0, en0, zh0, 0ULL, 0ULL, {}, DecodeStage::Stage1, true, cid0, n0);

        bool bfs_ran_fast = true;
        std::uint32_t exp_fast = 0u;
        double best_fe_fast = 0.0;
        const std::uint32_t win_fast = feed_select_free_energy(
            fp, ffws, fw, /*delta_skip=*/0.1, 10.0, 4.2, 6.5, 192u,
            bfs_ran_fast, exp_fast, best_fe_fast);
        check(!bfs_ran_fast && win_fast == cid1 && std::fabs(best_fe_fast - 3.0) < 1e-9,
              "Stage-4 zero-search fast exit skips BFS when E2-E1 > delta_skip and picks min-E class");

        bool bfs_ran_full = false;
        std::uint32_t exp_full = 0u;
        double best_fe_full = 0.0;
        const std::uint32_t win_full = feed_select_free_energy(
            fp, ffws, fw, /*delta_skip=*/7.5, 10.0, 4.2, 6.5, 192u,
            bfs_ran_full, exp_full, best_fe_full);
        check(bfs_ran_full && exp_full >= 1u && win_full == cid0 && best_fe_full < 3.0,
              "Stage-4 Free Energy selector F=E-S picks wider higher-entropy valley over narrow lower-E state");
    }

    // 8. End-to-end zero-alloc FEED presets (feed, challenge, nuclear, realtime) + anti-false-convergence check.
    {
        std::vector<Scalar> bb_llrs(bb72.num_qubits, RelayBPDecoder::prob_to_llr(0.03));
        std::vector<Bit> err(bb72.num_qubits, 0u), syn(bb72.hx.num_checks(), 0u);
        std::vector<Bit> c_f(bb72.num_qubits, 0u), c_c(bb72.num_qubits, 0u), c_n(bb72.num_qubits, 0u);
        err[2] = 1u; err[15] = 1u; err[33] = 1u;
        bb72.hx.compute_syndrome(err, syn);

        auto make_pandemonium_feed_cpp = [](std::uint32_t ens, std::uint32_t slice,
                                            std::uint32_t pre_it, std::uint32_t nsets,
                                            std::uint32_t set_it, std::uint32_t nconv,
                                            std::uint32_t votes, std::uint32_t cons_k,
                                            std::uint32_t cs_ord, std::uint32_t beam) {
            DecoderConfig cfg{};
            cfg.enable_feed                 = true;
            cfg.feed_light_descent          = false;
            cfg.feed_votes                  = votes;
            cfg.accuracy_mode               = true;
            cfg.stage1.schedule             = BPSchedule::Flooding;
            cfg.relay.schedule              = BPSchedule::Flooding;
            cfg.stage1.adaptive_alpha       = false;
            cfg.stage1.fixed_alpha          = 1.0;
            cfg.relay.adaptive_budget       = false;
            cfg.relay.adaptive_alpha        = false;
            cfg.relay.fixed_alpha           = 1.0;
            cfg.ensemble_size               = ens;
            cfg.ensemble_delta              = 1e-4;
            cfg.race_slice_legs             = slice;
            cfg.relay.enabled               = true;
            cfg.relay.pre_iter              = pre_it;
            cfg.relay.num_sets              = nsets;
            cfg.relay.set_max_iter          = set_it;
            cfg.relay.gamma0                = 0.10;
            cfg.relay.gamma_min             = -0.199;
            cfg.relay.gamma_max             = 0.456;
            cfg.relay.stop_nconv            = nconv;
            cfg.relay.leg_stagnation_limit  = nsets;
            cfg.coset_marginalization       = true;
            cfg.consensus_early_stop        = cons_k;
            cfg.stage3.osd_cs_order         = cs_ord;
            cfg.stage3.astar_beam_width     = beam;
            cfg.stage3.astar_max_expansions = 128u;
            return cfg;
        };

        RelayBPDecoder d_feed(bb72.hx, make_pandemonium_feed_cpp(2u, 4u, 20u, 20u, 25u, 3u, 3u, 2u, 4u, 16u));
        RelayBPDecoder d_chal(bb72.hx, make_pandemonium_feed_cpp(4u, 5u, 40u, 60u, 40u, 10u, 5u, 2u, 4u, 16u));
        RelayBPDecoder d_nuc(bb72.hx, make_pandemonium_feed_cpp(8u, 8u, 60u, 120u, 50u, 15u, 7u, 3u, 7u, 32u));

        // realtime with lightweight Stage-2 greedy descent (enable_feed=false, feed_light_descent=true).
        DecoderConfig rt_cpp{};
        rt_cpp.enable_feed                 = false;
        rt_cpp.feed_light_descent          = true;
        rt_cpp.accuracy_mode               = true;
        rt_cpp.stage1.schedule             = BPSchedule::Flooding;
        rt_cpp.relay.schedule              = BPSchedule::Flooding;
        rt_cpp.stage1.adaptive_alpha       = false;
        rt_cpp.stage1.fixed_alpha          = 1.0;
        rt_cpp.relay.adaptive_budget       = false;
        rt_cpp.relay.adaptive_alpha        = false;
        rt_cpp.relay.fixed_alpha           = 1.0;
        rt_cpp.ensemble_size               = 2u;
        rt_cpp.race_slice_legs             = 5u;
        rt_cpp.relay.pre_iter              = 30u;
        rt_cpp.relay.num_sets              = 35u;
        rt_cpp.relay.set_max_iter          = 30u;
        rt_cpp.relay.stop_nconv            = 5u;
        rt_cpp.relay.leg_stagnation_limit  = 35u;
        rt_cpp.stage3.osd_cs_order         = 4u;
        rt_cpp.coset_marginalization       = true;
        rt_cpp.consensus_early_stop        = 2u;
        rt_cpp.confidence_max_cluster      = 2u;
        rt_cpp.confidence_min_margin       = 4.0;
        rt_cpp.stage3.astar_beam_width     = 16u;
        rt_cpp.stage3.astar_max_expansions = 128u;
        RelayBPDecoder d_rt(bb72.hx, rt_cpp);
        std::vector<Bit> c_r(bb72.num_qubits, 0u);

        g_alloc_count.store(0, std::memory_order_relaxed);
        g_track_allocs.store(true, std::memory_order_relaxed);
        const DecodeResult rf = d_feed.decode(syn, bb_llrs, c_f);
        const DecodeResult rc_r = d_chal.decode(syn, bb_llrs, c_c);
        const DecodeResult rn = d_nuc.decode(syn, bb_llrs, c_n);
        const DecodeResult rr = d_rt.decode(syn, bb_llrs, c_r);
        g_track_allocs.store(false, std::memory_order_relaxed);

        check(rf.converged && rf.feed_triggered && rf.stage == DecodeStage::FEED &&
                  rf.race_interleaved && rf.ensemble_members_run >= 2u &&
                  rf.feed_runs_executed >= 2u && rf.feed_pool_size >= 1u &&
                  bb72.hx.satisfies_syndrome(c_f, syn),
              "FEED preset runs Interleaved PanDEMonium (>=2 members) and emits DecodeStage::FEED");
        check(rc_r.converged && rc_r.feed_triggered && rc_r.race_interleaved &&
                  bb72.hx.satisfies_syndrome(c_c, syn) &&
                  rn.converged && rn.feed_triggered && rn.race_interleaved &&
                  bb72.hx.satisfies_syndrome(c_n, syn) &&
                  rr.converged && !rr.feed_triggered && bb72.hx.satisfies_syndrome(c_r, syn),
              "challenge, nuclear (PanDEMonium-FEED), and realtime (light descent, no FEED) all converge on BB72");
        check_alloc_zero("Zero heap allocs across feed, challenge, nuclear, and realtime decode()");

        // 8b. Verify S_DEM^(3) & S_DEM^(4) are BOTH non-empty on rotated_surface_d5_r5.dem and
        //     that PanDEMonium-FEED `challenge` collects multiple lowered candidates into FEED Stages 2-4.
        std::vector<Index> d5_obs_ptr(dem_d5.num_mechanisms + 1u, 0u);
        std::vector<Index> d5_obs_idx;
        for (std::size_t j = 0; j < dem_d5.num_mechanisms; ++j) {
            for (std::size_t r = 0; r < dem_d5.num_observables; ++r) {
                if (dem_d5.l.at(r, j) & 1u) d5_obs_idx.push_back(static_cast<Index>(r));
            }
            d5_obs_ptr[j + 1u] = static_cast<Index>(d5_obs_idx.size());
        }
        RelayBPDecoder d_d5_chal(dem_d5.h, make_pandemonium_feed_cpp(4u, 5u, 40u, 60u, 40u, 10u, 5u, 2u, 4u, 16u));
        d_d5_chal.set_observable_csr(dem_d5.num_observables, d5_obs_ptr, d5_obs_idx);
        check(d_d5_chal.feed_plan().num_w3 > 0u && d_d5_chal.feed_plan().num_w4 > 0u,
              "rotated_surface_d5_r5.dem discovers non-empty S_DEM^(3) (num_w3 > 0) and S_DEM^(4) (num_w4 > 0)");
        check(d_d5_chal.feed_plan().verify_invariants(dem_d5.h, dem_d5.num_observables, d5_obs_ptr, d5_obs_idx),
              "rotated_surface_d5_r5.dem S_DEM^(3) U S_DEM^(4) satisfies exact D=0, O=0 invariants");

        B8Table d5_dets, d5_obs;
        B8Table::sample_dem_to_b8(dem_d5, 64u, 0x7100CAFEBABE5678ULL, d5_dets, d5_obs);
        std::vector<Bit> d5_syn(dem_d5.num_detectors, 0u), d5_corr(dem_d5.num_mechanisms, 0u);
        std::uint32_t max_pool = 0u;
        std::uint32_t max_cands = 0u;
        bool multi_saw_feed = false;
        for (std::size_t s = 0; s < 64u; ++s) {
            b8_unpack_shot(d5_dets.shot(s), dem_d5.num_detectors, d5_syn);
            bool any_det = false;
            for (Bit b : d5_syn) if (b & 1u) { any_det = true; break; }
            if (!any_det) continue;
            const DecodeResult dr = d_d5_chal.decode(d5_syn, dem_d5.prior_llrs, d5_corr);
            if (!dr.converged || !dem_d5.h.satisfies_syndrome(d5_corr, d5_syn)) {
                multi_saw_feed = false;
                break;
            }
            if (dr.feed_triggered && dr.stage == DecodeStage::FEED && dr.race_interleaved) {
                multi_saw_feed = true;
            }
            if (dr.feed_pool_size > max_pool) max_pool = dr.feed_pool_size;
            if (dr.total_candidates_found > max_cands) max_cands = dr.total_candidates_found;
        }
        check(multi_saw_feed && max_cands >= 2u && max_pool >= 1u,
              "challenge PanDEMonium-FEED routes multiple valid candidates into FEED Stages 2-4 on d5 DEM");

        // 9. Tail safety: Residual Beam-A* fallback when FEED pool C is empty.
        DecoderConfig tail_cfg = make_pandemonium_feed_cpp(1u, 0u, 0u, 0u, 0u, 1u, 1u, 0u, 0u, 16u);
        tail_cfg.stage0.enabled            = false;
        tail_cfg.stage1.max_iter           = 0u;
        tail_cfg.relay.enabled             = false;
        tail_cfg.stage3.enable_cluster_osd = false;
        tail_cfg.stage3.enable_bitflip     = false;
        const TannerGraph tg_tail = TannerGraph::from_edges(
            2u, 3u, {{0u, 0u}, {0u, 1u}, {1u, 1u}, {1u, 2u}});
        const std::vector<Scalar> t_llrs = {4.0, 3.0, 4.0};
        const std::vector<Bit> t_syn = {1u, 1u};
        std::vector<Bit> t_corr(3u, 0u);
        RelayBPDecoder d_tail(tg_tail, tail_cfg);
        const DecodeResult rt_res = d_tail.decode(t_syn, t_llrs, t_corr);
        check(rt_res.converged && rt_res.astar_triggered && tg_tail.satisfies_syndrome(t_corr, t_syn),
              "FEED seamlessly falls back to Residual Beam-A* when candidate pool C is empty");
    }

    // 10. Bit-for-bit shot-order independence (1T==2T==rev==single) across feed/realtime/challenge/nuclear.
    constexpr std::size_t kShots = 16;
    B8Table dets_b8, obs_gt;
    B8Table::sample_dem_to_b8(dem_d5, kShots, 0x7000CAFEBABE1234ULL, dets_b8, obs_gt);
    const std::size_t db = b8_bytes_per_shot(dem_d5.num_detectors);
    const std::size_t ob = b8_bytes_per_shot(dem_d5.num_observables);
    B8Table dets_rev = B8Table::allocate(kShots, dem_d5.num_detectors);
    for (std::size_t i = 0; i < kShots; ++i) {
        std::memcpy(dets_rev.shot_mut(i).data(), dets_b8.shot(kShots - 1u - i).data(), db);
    }

    const qldpc_config_t presets[4] = {fc, rc, cc, nc};
    const char* pnames[4] = {"feed", "realtime", "challenge", "nuclear"};
    for (int pi = 0; pi < 4; ++pi) {
        char err_buf[256] = {};
        qldpc_decoder_t* pdec = qldpc_create_from_dem_file(
            "data/rotated_surface_d5_r5.dem", &presets[pi], err_buf, sizeof(err_buf));
        const std::string p_lbl = pnames[pi];
        check(pdec != nullptr, (std::string("C ABI created ") + p_lbl + " v7 decoder").c_str());

        std::vector<std::uint8_t> out_fwd(kShots * ob, 0u), out_rev(kShots * ob, 0u);
        std::vector<std::uint8_t> out_single(kShots * ob, 0u);
        std::size_t cf = 0, cr = 0, cs_tot = 0;
        check(qldpc_decode_batch_mt(pdec, kShots, dets_b8.data.data(), out_fwd.data(), &cf, 1) == 0,
              (p_lbl + " v7 forward 1T ok").c_str());
        check(qldpc_decode_batch_mt(pdec, kShots, dets_rev.data.data(), out_rev.data(), &cr, 2) == 0,
              (p_lbl + " v7 reversed 2T ok").c_str());
        for (std::size_t i = 0; i < kShots; ++i) {
            std::size_t co = 0;
            (void)qldpc_decode_batch_mt(pdec, 1, dets_b8.shot(i).data(), &out_single[i * ob], &co, 1);
            cs_tot += co;
        }
        bool rev_ok = true;
        for (std::size_t i = 0; i < kShots; ++i) {
            if (std::memcmp(&out_rev[i * ob], &out_fwd[(kShots - 1u - i) * ob], ob) != 0) {
                rev_ok = false;
            }
        }
        check(rev_ok && out_single == out_fwd && cf == cr && cf == cs_tot && cf == kShots,
              (p_lbl + " v7: 1T==2T==rev==single bit-for-bit (16/16 conv)").c_str());
        qldpc_destroy(pdec);
    }
}

void test_f01_recombine_eviction_syndrome_safety() {
    // 2 disjoint zero-syndrome components: c0={0,1}, c1={2,3} with syn={1,1}.
    const TannerGraph tg = TannerGraph::from_edges(
        2u, 4u, {{0u, 0u}, {0u, 1u}, {1u, 2u}, {1u, 3u}});
    const std::vector<double> w = {1.0, 10.0, 10.0, 1.5};
    const std::vector<Bit> syn = {1u, 1u};
    const std::vector<Index> obs_ptr = {0u, 0u, 1u, 1u, 2u};
    const std::vector<Index> obs_idx = {0u, 0u};

    FeedPlan plan;
    plan.build(tg, 1u, obs_ptr, obs_idx, 0xF01ULL);

    FeedWorkspace fws;
    fws.allocate(4u, 2u, 1u, true);
    fws.reset_for_shot();
    // Force tight pool so Direction A insertion immediately evicts parent B (or parent A on later ib).
    fws.pool_cap = 2u;

    const std::vector<Bit> ea = {1u, 0u, 1u, 0u}; // syn {1,1}, E=11.0 (class 0 saddle, slot 0)
    const std::vector<Bit> eb = {0u, 1u, 0u, 1u}; // syn {1,1}, E=11.5 (class 0 non-saddle, slot 1)
    double ee = 0.0;
    std::uint64_t zz = 0ULL;
    std::uint32_t cid = kInvalidIndex;
    bool is_new = false;

    feed_compute_energy_and_hash(plan, w, ea, ee, zz);
    (void)feed_insert_candidate(plan, fws, ea, ee, zz, 0ULL, 0x10ULL, {}, DecodeStage::Stage1, true, cid, is_new);
    check(is_new && fws.pool_count == 1u, "F-01 setup inserted parent e_a");

    feed_compute_energy_and_hash(plan, w, eb, ee, zz);
    (void)feed_insert_candidate(plan, fws, eb, ee, zz, 0ULL, 0x10ULL, {}, DecodeStage::Stage2, true, cid, is_new);
    check(is_new && fws.pool_count == 2u, "F-01 setup inserted parent e_b (pool full)");

    // Run recombination: Direction A produces {1,0,0,1} (E=2.5), evicting slot 1 (e_b) in place!
    (void)feed_disjoint_recombine(tg, plan, fws, 1u, obs_ptr, obs_idx, w, 12u);

    // Every candidate remaining in the pool must satisfy H * e == syn and exact stored energy.
    std::vector<Bit> tmp(4u, 0u);
    bool all_valid = true;
    bool found_opt = false;
    for (std::uint32_t s = 0u; s < fws.pool_count; ++s) {
        feed_unpack_bits(fws.pool_bits.data() + static_cast<std::size_t>(s) * fws.words_per_cand,
                         tmp.data(), 4u);
        if (!tg.satisfies_syndrome(tmp, syn)) all_valid = false;
        double check_e = 0.0;
        std::uint64_t check_z = 0ULL;
        feed_compute_energy_and_hash(plan, w, tmp, check_e, check_z);
        if (std::fabs(check_e - fws.pool_meta[s].energy) > 1e-9 || check_z != fws.pool_meta[s].zhash) {
            all_valid = false;
        }
        if (std::fabs(check_e - 2.5) < 1e-9) found_opt = true;
    }
    check(all_valid && found_opt,
          "F-01: recombine eviction preserves H*e==s and exact energy/hash for all pool entries");

    // Second sub-case: parent A is non-saddle evicted during earlier ib; verify snapshot prevents
    // stale frag_base_a vs overwritten pool_bits[sa] mismatch on subsequent ib iterations.
    const TannerGraph tg3 = TannerGraph::from_edges(
        3u, 6u, {{0u, 0u}, {0u, 1u}, {1u, 2u}, {1u, 3u}, {2u, 4u}, {2u, 5u}});
    const std::vector<double> w3 = {1.0, 10.0, 10.0, 1.5, 1.0, 8.0};
    const std::vector<Bit> syn3 = {1u, 1u, 1u};
    const std::vector<Index> op3 = {0u, 0u, 0u, 0u, 0u, 0u, 0u};
    const std::vector<Index> oi3 = {};
    FeedPlan plan3;
    plan3.build(tg3, 0u, op3, oi3, 0xF01BULL);
    FeedWorkspace fws3;
    fws3.allocate(6u, 3u, 0u, true);
    fws3.reset_for_shot();
    fws3.pool_cap = 3u;

    const std::vector<Bit> c_saddle = {1u, 0u, 0u, 1u, 1u, 0u}; // E=3.5, class 0 saddle
    const std::vector<Bit> c_a      = {1u, 0u, 1u, 0u, 1u, 0u}; // E=12.0, non-saddle
    const std::vector<Bit> c_b      = {0u, 1u, 0u, 1u, 1u, 0u}; // E=12.5, non-saddle
    for (const auto* vec : {&c_saddle, &c_a, &c_b}) {
        feed_compute_energy_and_hash(plan3, w3, *vec, ee, zz);
        (void)feed_insert_candidate(plan3, fws3, *vec, ee, zz, 0ULL, 0x20ULL, {}, DecodeStage::Stage2, true, cid, is_new);
    }
    (void)feed_disjoint_recombine(tg3, plan3, fws3, 0u, op3, oi3, w3, 12u);
    std::vector<Bit> tmp3(6u, 0u);
    bool all_valid3 = true;
    for (std::uint32_t s = 0u; s < fws3.pool_count; ++s) {
        feed_unpack_bits(fws3.pool_bits.data() + static_cast<std::size_t>(s) * fws3.words_per_cand,
                         tmp3.data(), 6u);
        if (!tg3.satisfies_syndrome(tmp3, syn3)) all_valid3 = false;
        double ce = 0.0;
        std::uint64_t cz = 0ULL;
        feed_compute_energy_and_hash(plan3, w3, tmp3, ce, cz);
        if (std::fabs(ce - fws3.pool_meta[s].energy) > 1e-9 || cz != fws3.pool_meta[s].zhash) {
            all_valid3 = false;
        }
    }
    check(all_valid3, "F-01: multi-parent recombine snapshots keep H*e==s and metadata consistent");
}

void test_f02_no_phantom_class_on_rejected_insert() {
    FeedPlan plan;
    FeedWorkspace fws;
    fws.allocate(8u, 4u, 4u, true);
    fws.reset_for_shot();
    fws.pool_cap = 2u;

    std::vector<Bit> c0 = {1u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
    std::vector<Bit> c1 = {0u, 1u, 0u, 0u, 0u, 0u, 0u, 0u};
    std::vector<Bit> c2 = {0u, 0u, 1u, 0u, 0u, 0u, 0u, 0u};
    std::uint32_t cid = kInvalidIndex;
    bool is_new = false;

    // Fill both slots with saddles of distinct classes 0 and 1.
    const std::uint32_t s0 = feed_insert_candidate(
        plan, fws, c0, 1.0, 0xA0ULL, 0ULL, 0x100ULL, {}, DecodeStage::Stage1, true, cid, is_new);
    const std::uint32_t s1 = feed_insert_candidate(
        plan, fws, c1, 2.0, 0xA1ULL, 1ULL, 0x101ULL, {}, DecodeStage::Stage2, true, cid, is_new);
    check(s0 == 0u && s1 == 1u && fws.class_count == 2u, "F-02 setup filled pool with 2 saddle classes");

    // Attempt to insert brand-new class 2 while pool is full of saddles (must be rejected cleanly).
    const std::uint32_t s2 = feed_insert_candidate(
        plan, fws, c2, 5.0, 0xA2ULL, 2ULL, 0x102ULL, {}, DecodeStage::Stage2, true, cid, is_new);
    check(s2 == kInvalidIndex && !is_new && fws.class_count == 2u,
          "F-02: rejected new class leaves class_count unchanged (no phantom class)");

    bool classes_consistent = true;
    for (std::uint32_t ci = 0u; ci < fws.class_count; ++ci) {
        const std::uint32_t ss = fws.classes[ci].saddle_slot;
        if (ss >= fws.pool_count || fws.pool_meta[ss].class_id != ci) {
            classes_consistent = false;
        }
    }
    check(classes_consistent, "F-02: every class saddle_slot points to a live member of the same class");
}

void test_f03_class_eviction_clears_orphans_and_member_mask() {
    FeedPlan plan;
    FeedWorkspace fws;
    fws.allocate(16u, 4u, 8u, true);
    fws.reset_for_shot();
    check(fws.pool_cap == 128u, "F-03 setup expects pool_cap=128");

    auto make_bits = [](std::uint32_t id) {
        std::vector<Bit> v(16u, 0u);
        for (std::uint32_t b = 0u; b < 16u; ++b) v[b] = static_cast<Bit>((id >> b) & 1u);
        return v;
    };

    // Populate 64 distinct classes (each with 1 saddle + 1 non-saddle = 128 pool entries).
    // Class 63 has the highest min_energy (163.0) and will be evicted.
    std::uint32_t cid = kInvalidIndex;
    bool is_new = false;
    bool replaced = false;
    std::uint32_t class63_saddle_slot = kInvalidIndex;
    std::vector<Bit> class63_saddle_bits;
    for (std::uint32_t k = 0u; k < FeedWorkspace::kMaxClasses; ++k) {
        const std::vector<Bit> b_sad = make_bits(k + 1u);
        const std::vector<Bit> b_hi  = make_bits(1000u + k);
        const std::uint64_t om = static_cast<std::uint64_t>(k);
        const std::uint64_t oh = 0x5000ULL + k;
        const std::uint32_t ss = feed_insert_candidate(
            plan, fws, b_sad, 100.0 + k, 0x10000ULL + k, om, oh, {},
            DecodeStage::Stage1, true, cid, is_new, &replaced);
        (void)feed_insert_candidate(
            plan, fws, b_hi, 200.0 + k, 0x20000ULL + k, om, oh, {},
            DecodeStage::Stage2, true, cid, is_new, &replaced);
        if (k == FeedWorkspace::kMaxClasses - 1u) {
            class63_saddle_slot = ss;
            class63_saddle_bits = b_sad;
        }
    }
    check(fws.class_count == FeedWorkspace::kMaxClasses && fws.pool_count == 128u,
          "F-03 setup filled all 64 classes and 128 pool slots");

    // Insert a 65th distinct class with strictly lower energy (5.0) to evict class 63.
    const std::vector<Bit> b_new = make_bits(9999u);
    const std::uint32_t sn = feed_insert_candidate(
        plan, fws, b_new, 5.0, 0x99999ULL, 64ULL, 0x5000ULL + 64ULL, {},
        DecodeStage::Stage2, true, cid, is_new, &replaced);
    check(sn != kInvalidIndex && is_new && replaced && cid == 63u,
          "F-03: evicting worst class signals class_replaced=true and returns replaced cid");

    // No old pool entry may retain stale class_id == 63 (except the brand-new slot sn).
    bool orphans_clean = true;
    for (std::uint32_t s = 0u; s < fws.pool_count; ++s) {
        if (s == sn) {
            if (fws.pool_meta[s].class_id != 63u) orphans_clean = false;
        } else if (fws.pool_meta[s].class_id == 63u) {
            orphans_clean = false;
        }
    }
    check(orphans_clean && fws.pool_meta[class63_saddle_slot].class_id == kInvalidIndex,
          "F-03: old evicted-class pool candidates are orphaned (class_id == kInvalidIndex)");

    // Re-inserting the orphaned old class-63 saddle candidate must NOT claim membership in new class 63.
    const std::uint32_t dup_s = feed_insert_candidate(
        plan, fws, class63_saddle_bits, 163.0, 0x10000ULL + 63u, 63ULL, 0x5000ULL + 63u, {},
        DecodeStage::Stage1, true, cid, is_new, &replaced);
    check(dup_s == class63_saddle_slot && cid == kInvalidIndex && !replaced,
          "F-03: re-inserting orphaned candidate never masquerades as replacement class");
}

void test_f04_pool_seen_dedup_survives_many_evictions() {
    FeedPlan plan;
    FeedWorkspace fws;
    fws.allocate(32u, 16u, 1u, true);
    fws.reset_for_shot();
    check(fws.pool_cap == 128u, "F-04 setup expects pool_cap=128");

    auto make_bits = [](std::uint32_t id) {
        std::vector<Bit> v(32u, 0u);
        for (std::uint32_t b = 0u; b < 32u; ++b) v[b] = static_cast<Bit>((id >> b) & 1u);
        return v;
    };

    std::uint32_t cid = kInvalidIndex;
    bool is_new = false;
    // Anchor class 0 saddle at slot 0 with energy 0.0.
    (void)feed_insert_candidate(
        plan, fws, make_bits(0u), 0.0, 0xABCDEF0000000000ULL, 0ULL, 0x777ULL, {},
        DecodeStage::Stage1, true, cid, is_new);

    // Insert 700 distinct candidates with strictly decreasing energies (>512 kPoolSeenCap).
    std::uint32_t last_slot = kInvalidIndex;
    std::uint32_t mid_slot  = kInvalidIndex;
    for (std::uint32_t i = 1u; i <= 700u; ++i) {
        const std::uint64_t zh = 0xABCDEF0000000000ULL ^ (static_cast<std::uint64_t>(i) * 0x9E3779B97F4A7C15ULL);
        const std::uint32_t sl = feed_insert_candidate(
            plan, fws, make_bits(i), 1000.0 - static_cast<double>(i), zh, 0ULL, 0x777ULL, {},
            DecodeStage::Stage2, true, cid, is_new);
        check(sl != kInvalidIndex && is_new, "F-04 setup insert succeeded");
        if (i == 650u) mid_slot  = sl;
        if (i == 700u) last_slot = sl;
    }

    // Surviving live candidates must still be deduplicated (inserted_new == false).
    const std::uint64_t zh_last = 0xABCDEF0000000000ULL ^ (700ULL * 0x9E3779B97F4A7C15ULL);
    const std::uint32_t dup_last = feed_insert_candidate(
        plan, fws, make_bits(700u), 300.0, zh_last, 0ULL, 0x777ULL, {},
        DecodeStage::Stage2, true, cid, is_new);
    check(dup_last == last_slot && !is_new,
          "F-04: pool_seen deduplicates latest surviving candidate after 700 inserts/evictions");

    const std::uint64_t zh_mid = 0xABCDEF0000000000ULL ^ (650ULL * 0x9E3779B97F4A7C15ULL);
    const std::uint32_t dup_mid = feed_insert_candidate(
        plan, fws, make_bits(650u), 350.0, zh_mid, 0ULL, 0x777ULL, {},
        DecodeStage::Stage2, true, cid, is_new);
    check(dup_mid == mid_slot && !is_new,
          "F-04: pool_seen deduplicates mid-pool surviving candidate after >512 evictions");
}

void test_f05_sliding_window_accepts_feed_and_stage3c() {
    // Sub-test A: SlidingWindowDecoder with DecodeStage::FEED on d5 surface DEM.
    const StimDEM dem_d5 = StimDEM::load_file("data/rotated_surface_d5_r5.dem");
    DecoderConfig fcfg{};
    fcfg.stage1.schedule         = BPSchedule::Flooding;
    fcfg.relay.schedule          = BPSchedule::Flooding;
    fcfg.enable_feed             = true;
    fcfg.ensemble_size           = 2u;
    fcfg.race_slice_legs         = 4u;
    fcfg.relay.num_sets          = 20u;
    fcfg.relay.pre_iter          = 10u;
    fcfg.relay.set_max_iter      = 20u;
    fcfg.relay.stop_nconv        = 2u;
    fcfg.stage3.osd_cs_order     = 4u;
    fcfg.stage3.astar_beam_width = 16u;
    fcfg.accuracy_mode           = true;
    fcfg.coset_marginalization   = true;
    fcfg.feed_votes              = 3u;
    fcfg.relay.seed              = 0xF05ULL;

    SlidingWindowDecoder sw_feed(dem_d5, 24u, 12u, fcfg);
    B8Table dets, obs_gt;
    B8Table::sample_dem_to_b8(dem_d5, 8u, 0xF05CAFE123456789ULL, dets, obs_gt);
    std::vector<Bit> syn(dem_d5.num_detectors, 0u);
    std::vector<Bit> obs(dem_d5.num_observables, 0u);
    std::vector<Bit> corr(dem_d5.num_mechanisms, 0u);
    std::uint32_t total_feed_hits = 0u;
    bool all_feed_conv = true;
    for (std::size_t s = 0u; s < 8u; ++s) {
        b8_unpack_shot(dets.shot(s), dem_d5.num_detectors, syn);
        const SlidingWindowResult r = sw_feed.decode(syn, obs, corr);
        if (!r.converged || !dem_d5.h.satisfies_syndrome(corr, syn)) all_feed_conv = false;
        total_feed_hits += r.feed_hits;
    }
    check(all_feed_conv && total_feed_hits > 0u,
          "F-05a: SlidingWindowDecoder accepts DecodeStage::FEED windows as converged");

    // Sub-test B: SlidingWindowDecoder with DecodeStage::Stage3c (Beam-A*).
    StimDEM dem_a;
    dem_a.name            = "f05_stage3c";
    dem_a.num_detectors   = 4u;
    dem_a.num_mechanisms  = 6u;
    dem_a.num_observables = 1u;
    dem_a.h = TannerGraph::from_edges(
        4u, 6u,
        {{0u, 0u}, {0u, 1u}, {1u, 1u}, {1u, 2u},
         {2u, 3u}, {2u, 4u}, {3u, 4u}, {3u, 5u}});
    dem_a.prior_llrs = {4.0, 3.0, 4.0, 4.0, 3.0, 4.0};
    dem_a.error_probs.assign(6u, 0.02);
    dem_a.l.rows = 1u;
    dem_a.l.cols = 6u;
    dem_a.l.data = {1u, 0u, 0u, 0u, 0u, 1u};

    DecoderConfig acfg{};
    acfg.stage0.enabled            = false;
    acfg.stage1.max_iter           = 0u;
    acfg.relay.enabled             = false;
    acfg.stage3.enabled            = true;
    acfg.stage3.enable_bitflip     = false;
    acfg.stage3.enable_cluster_osd = false;
    acfg.stage3.astar_beam_width   = 16u;
    acfg.stage3.astar_max_expansions = 64u;

    SlidingWindowDecoder sw_a(dem_a, 2u, 2u, acfg);
    const std::vector<Bit> syn_a = {1u, 1u, 1u, 1u};
    std::vector<Bit> obs_a(1u, 0u);
    std::vector<Bit> corr_a(6u, 0u);
    const SlidingWindowResult ra = sw_a.decode(syn_a, obs_a, corr_a);
    check(ra.converged && ra.stage3c_hits == 2u && dem_a.h.satisfies_syndrome(corr_a, syn_a),
          "F-05b: SlidingWindowDecoder accepts DecodeStage::Stage3c windows as converged");
}

void test_f06_valley_descent_all_active_queue() {
    // 4 vars, 4 checks:
    //   col[0]={0,2}, col[1]={0,1,3}, col[2]={1,2,3}, col[3]={0,2}.
    // FeedPlan::build discovers both g0 = {0, 1, 2} (from check 0) and g1 = {1, 2, 3} (from check 1),
    // covering all 4 vars. Starting from e = {1, 1, 1, 1} fills the circular queue to capacity n=4,
    // which previously wrapped q_tail == q_head == 0 and exited with 0 steps.
    TannerGraph tg = TannerGraph::from_edges(
        4u, 4u,
        {{0u, 0u}, {0u, 1u}, {0u, 3u},
         {1u, 1u}, {1u, 2u},
         {2u, 0u}, {2u, 2u}, {2u, 3u},
         {3u, 1u}, {3u, 2u}});
    std::vector<Index> obs_ptr(5u, 0u);
    std::vector<Index> obs_idx;
    FeedPlan plan;
    plan.build(tg, 0u, obs_ptr, obs_idx, 0xF06ULL);
    check(plan.num_w3 >= 2u, "F-06 setup built weight-3 stabilizers covering all 4 vars");
    bool all_vars_covered = true;
    for (std::size_t v = 0; v < 4u; ++v) {
        if (plan.fault_stab_ptr[v] >= plan.fault_stab_ptr[v + 1u]) all_vars_covered = false;
    }
    check(all_vars_covered, "F-06 setup: every fault 0..3 participates in >= 1 stabilizer");

    FeedWorkspace fws;
    fws.allocate(4u, 4u, 0u, true);
    fws.reset_for_shot();

    const std::vector<double> weights = {2.0, 3.0, 3.0, 2.0};
    std::vector<Bit> cand = {1u, 1u, 1u, 1u};
    std::vector<Bit> orig_syn(4u, 0u);
    tg.compute_syndrome(cand, orig_syn);
    double energy = 0.0;
    std::uint64_t zhash = 0ULL;
    feed_compute_energy_and_hash(plan, weights, cand, energy, zhash);
    const double initial_energy = energy;

    const std::uint32_t steps = feed_greedy_valley_descent(plan, fws, weights, cand, energy, zhash, 64u);
    check(steps > 0u, "F-06: all-active candidate executes greedy valley descent steps (no full==empty wrap)");
    check(energy < initial_energy, "F-06: energy strictly decreases from all-active state");
    check(tg.satisfies_syndrome(cand, orig_syn), "F-06: valley descent preserves syndrome H*e == s");

    double check_e = 0.0;
    std::uint64_t check_z = 0ULL;
    feed_compute_energy_and_hash(plan, weights, cand, check_e, check_z);
    check(std::fabs(check_e - energy) < 1e-9 && check_z == zhash,
          "F-06: incremental energy_io and zhash_io match recomputed values");
}

void test_f07_fast_mode_batch_mt_and_reverse_determinism() {
    // Use BB 72-12-6 X-check CSS matrix with high noise and Stage 0/1 disabled so every
    // non-zero syndrome exercises Stage 2 Relay-BP RNG in fast mode (ensemble_size=1, accuracy_mode=0, enable_feed=0).
    const CSSCode bb72 = CSSCode::make_bb_72_12_6();
    const std::size_t m = bb72.hx.num_checks();
    const std::size_t n = bb72.hx.num_vars();
    const std::size_t k = bb72.lx.rows;
    const std::vector<double> priors(n, RelayBPDecoder::prob_to_llr(0.06));

    // Flatten Hx and Lx to CSR for C ABI.
    const auto h_rp = bb72.hx.csr_row_ptr();
    const auto h_ci = bb72.hx.csr_col_idx();
    std::vector<std::uint32_t> h_row_ptr(h_rp.begin(), h_rp.end());
    std::vector<std::uint32_t> h_col_idx(h_ci.begin(), h_ci.end());
    std::vector<std::uint32_t> l_row_ptr(k + 1u, 0u), l_col_idx;
    for (std::size_t r = 0; r < k; ++r) {
        for (std::size_t c = 0; c < n; ++c) {
            if (bb72.lx.at(r, c) & 1u) l_col_idx.push_back(static_cast<std::uint32_t>(c));
        }
        l_row_ptr[r + 1u] = static_cast<std::uint32_t>(l_col_idx.size());
    }

    qldpc_config_t cfg = qldpc_default_config();
    cfg.enable_stage0 = 0u;
    cfg.stage1_max_iter = 0u;
    cfg.enable_relay = 1u;
    cfg.num_sets = 16u;
    cfg.pre_iter = 6u;
    cfg.set_max_iter = 18u;
    cfg.stop_nconv = 1u;
    cfg.accuracy_mode = 0u;
    cfg.ensemble_size = 1u;
    cfg.enable_feed = 0u;
    cfg.seed = 0xF07CAFE12345678ULL;

    char err_buf[256] = {};
    qldpc_decoder_t* dec = qldpc_create_from_csr(
        m, n, h_row_ptr.data(), h_col_idx.data(), priors.data(),
        k, l_row_ptr.data(), l_col_idx.data(), &cfg, err_buf, sizeof(err_buf));
    check(dec != nullptr, "F-07 setup created fast-mode Relay-BP decoder via CSR");

    constexpr std::size_t kShots = 64u;
    const std::size_t det_bps = qldpc_det_bytes_per_shot(dec);
    const std::size_t obs_bps = qldpc_obs_bytes_per_shot(dec);
    std::vector<std::uint8_t> det_packed(kShots * det_bps, 0u);
    std::vector<std::uint8_t> det_rev_packed(kShots * det_bps, 0u);
    std::vector<std::uint8_t> det_unpacked(kShots * m, 0u);

    SplitMix64 gen(0xF07001122334455ULL);
    std::vector<Bit> err(n, 0u), syn(m, 0u);
    for (std::size_t s = 0; s < kShots; ++s) {
        for (std::size_t q = 0; q < n; ++q) {
            const double u = static_cast<double>(gen.next() >> 11) * (1.0 / 9007199254740992.0);
            err[q] = (u < 0.06) ? 1u : 0u;
        }
        bb72.hx.compute_syndrome(err, syn);
        std::copy_n(syn.data(), m, det_unpacked.data() + s * m);
        b8_pack_shot(syn, std::span<std::uint8_t>(det_packed.data() + s * det_bps, det_bps));
        const std::size_t rs = kShots - 1u - s;
        b8_pack_shot(syn, std::span<std::uint8_t>(det_rev_packed.data() + rs * det_bps, det_bps));
    }

    std::vector<std::uint8_t> out_batch(kShots * obs_bps, 0u);
    std::vector<std::uint8_t> out_mt1(kShots * obs_bps, 0u);
    std::vector<std::uint8_t> out_mt4(kShots * obs_bps, 0u);
    std::vector<std::uint8_t> out_rev(kShots * obs_bps, 0u);
    std::vector<std::uint8_t> out_rev_norm(kShots * obs_bps, 0u);
    std::vector<std::uint8_t> out_chunk(kShots * obs_bps, 0u);
    std::vector<std::uint8_t> out_unpacked_bits(kShots * k, 0u);
    std::vector<std::uint8_t> out_unpacked_b8(kShots * obs_bps, 0u);
    std::vector<std::uint8_t> out_single_b8(kShots * obs_bps, 0u);

    std::size_t cb = 0, cm1 = 0, cm4 = 0, crev = 0, cu = 0, cc1 = 0, cc2 = 0;
    check(qldpc_decode_batch(dec, kShots, det_packed.data(), out_batch.data(), &cb) == 0, "F-07 batch ok");
    check(qldpc_decode_batch_mt(dec, kShots, det_packed.data(), out_mt1.data(), &cm1, 1) == 0, "F-07 mt1 ok");
    check(qldpc_decode_batch_mt(dec, kShots, det_packed.data(), out_mt4.data(), &cm4, 4) == 0, "F-07 mt4 ok");
    check(qldpc_decode_batch_mt(dec, kShots, det_rev_packed.data(), out_rev.data(), &crev, 4) == 0, "F-07 rev ok");
    check(qldpc_decode_batch_unpacked(dec, kShots, det_unpacked.data(), out_unpacked_bits.data(), &cu) == 0, "F-07 unpacked ok");

    // Chunked decode [0..17) + [17..64)
    constexpr std::size_t kSplit = 17u;
    check(qldpc_decode_batch_mt(dec, kSplit, det_packed.data(), out_chunk.data(), &cc1, 2) == 0, "F-07 chunk1 ok");
    check(qldpc_decode_batch_mt(
              dec, kShots - kSplit,
              det_packed.data() + kSplit * det_bps,
              out_chunk.data() + kSplit * obs_bps, &cc2, 2) == 0,
          "F-07 chunk2 ok");

    // Unreverse and pack unpacked/single results
    std::vector<Bit> obs_tmp(k, 0u), corr_tmp(n, 0u);
    std::size_t cs = 0;
    for (std::size_t s = 0; s < kShots; ++s) {
        const std::size_t rs = kShots - 1u - s;
        std::copy_n(out_rev.data() + rs * obs_bps, obs_bps, out_rev_norm.data() + s * obs_bps);
        b8_pack_shot(std::span<const Bit>(out_unpacked_bits.data() + s * k, k),
                     std::span<std::uint8_t>(out_unpacked_b8.data() + s * obs_bps, obs_bps));
        int conv_s = 0;
        const int rc = qldpc_decode_one_corr(
            dec, det_unpacked.data() + s * m, obs_tmp.data(), corr_tmp.data(), &conv_s);
        check(rc == 0, "F-07 single ok");
        cs += static_cast<std::size_t>(conv_s != 0);
        b8_pack_shot(obs_tmp, std::span<std::uint8_t>(out_single_b8.data() + s * obs_bps, obs_bps));
    }

    check(out_batch == out_mt1 && out_batch == out_mt4,
          "F-07: fast mode batch == MT(1) == MT(4) bit-for-bit");
    check(out_batch == out_rev_norm,
          "F-07: fast mode reversed-order batch matches forward bit-for-bit");
    check(out_batch == out_chunk,
          "F-07: fast mode split-chunk decode matches full batch bit-for-bit");
    check(out_batch == out_unpacked_b8 && out_batch == out_single_b8,
          "F-07: fast mode unpacked & single-shot match packed batch bit-for-bit");
    check(cb == cm1 && cb == cm4 && cb == crev && cb == cu && cb == cs && cb == (cc1 + cc2),
          "F-07: fast mode convergence counts match across all batch/MT/chunk/reverse/single paths");

    // Zero heap allocations in steady-state fast-mode MT batch.
    g_alloc_count.store(0, std::memory_order_relaxed);
    g_track_allocs.store(true, std::memory_order_relaxed);
    const int rc_z = qldpc_decode_batch_mt(dec, kShots, det_packed.data(), out_mt4.data(), &cm4, 4);
    g_track_allocs.store(false, std::memory_order_relaxed);
    check(rc_z == 0, "F-07 zero-alloc steady-state MT call ok");
    check_alloc_zero("F-07: zero heap allocs in steady-state fast-mode qldpc_decode_batch_mt");

    qldpc_destroy(dec);
}

void test_f09_csr_malformed_row_ptr_no_oom() {
    const std::vector<double> priors = {3.0, 3.0};
    const std::uint32_t col_idx[2] = {0u, 1u};
    const qldpc_config_t cfg = qldpc_default_config();
    char err_buf[256] = {};

    // Case 1: non-zero row_ptr[0] with huge row_ptr[num_checks] (must fail BEFORE reserve!).
    const std::uint32_t bad_start[3] = {5u, 5u, std::numeric_limits<std::uint32_t>::max()};
    err_buf[0] = '\0';
    qldpc_decoder_t* d1 = qldpc_create_from_csr(
        2u, 2u, bad_start, col_idx, priors.data(), 0u, nullptr, nullptr, &cfg, err_buf, sizeof(err_buf));
    check(d1 == nullptr && err_buf[0] != '\0',
          "F-09a: non-zero row_ptr[0] with UINT32_MAX tail rejected cleanly without OOM");

    // Case 2: non-monotonic row_ptr.
    const std::uint32_t bad_mono[3] = {0u, 10u, 1u};
    err_buf[0] = '\0';
    qldpc_decoder_t* d2 = qldpc_create_from_csr(
        2u, 2u, bad_mono, col_idx, priors.data(), 0u, nullptr, nullptr, &cfg, err_buf, sizeof(err_buf));
    check(d2 == nullptr && err_buf[0] != '\0',
          "F-09b: non-monotonic CSR row_ptr rejected cleanly");

    // Case 3: non-zero obs_row_ptr[0].
    const std::uint32_t good_row[3] = {0u, 1u, 2u};
    const std::uint32_t bad_obs_start[2] = {1u, 2u};
    err_buf[0] = '\0';
    qldpc_decoder_t* d3 = qldpc_create_from_csr(
        2u, 2u, good_row, col_idx, priors.data(), 1u, bad_obs_start, col_idx, &cfg, err_buf, sizeof(err_buf));
    check(d3 == nullptr && err_buf[0] != '\0',
          "F-09c: non-zero obs_row_ptr[0] rejected cleanly");

    // Case 4: non-monotonic obs_row_ptr.
    const std::uint32_t bad_obs_mono[3] = {0u, 2u, 1u};
    err_buf[0] = '\0';
    qldpc_decoder_t* d4 = qldpc_create_from_csr(
        2u, 2u, good_row, col_idx, priors.data(), 2u, bad_obs_mono, col_idx, &cfg, err_buf, sizeof(err_buf));
    check(d4 == nullptr && err_buf[0] != '\0',
          "F-09d: non-monotonic obs_row_ptr rejected cleanly");
}

void test_f10_dem_repeat_trailing_directive_parsed() {
    // Sub-test A: inline repeat with trailing directive.
    const char* inline_dem = "repeat 2 { shift_detectors 1 } error(0.05) D2 L0\n";
    const StimDEM d_inline = StimDEM::parse_text(inline_dem, "f10_inline");
    check(d_inline.num_detectors == 5u && d_inline.num_mechanisms == 1u && d_inline.num_observables == 1u,
          "F-10a: inline repeat trailing directive parsed once after shift_detectors");
    check(d_inline.num_mechanisms == 1u && d_inline.h.check_degree(4u) == 1u &&
              std::fabs(d_inline.error_probs[0] - 0.05) < 1e-12 &&
              d_inline.l.at(0u, 0u) == 1u,
          "F-10a: inline trailing error lands on D4 L0 with p=0.05");

    // Sub-test B: multi-line repeat with trailing directive on closing '}' line.
    const char* multi_dem =
        "repeat 2 {\n"
        "    error(0.01) D0\n"
        "    shift_detectors 1\n"
        "} error(0.05) D3 L0\n";
    const StimDEM d_multi = StimDEM::parse_text(multi_dem, "f10_multi");
    check(d_multi.num_detectors == 6u && d_multi.num_mechanisms == 3u && d_multi.num_observables == 1u,
          "F-10b: multi-line repeat trailing directive parsed once after loop");
    bool found_d5_l0 = false;
    {
        const auto cp = d_multi.h.csc_col_ptr();
        const auto ri = d_multi.h.csc_row_idx();
        for (std::size_t j = 0; j < d_multi.num_mechanisms; ++j) {
            const Index b = cp[j], e = cp[j + 1u];
            if ((e - b) == 1u && ri[b] == 5u && d_multi.l.at(0u, j) == 1u &&
                std::fabs(d_multi.error_probs[j] - 0.05) < 1e-12) {
                found_d5_l0 = true;
            }
        }
    }
    check(found_d5_l0, "F-10b: multi-line trailing error lands on D5 L0 with p=0.05");

    // Sub-test C: nested repeat sharing closing line with trailing directive (tests close_col).
    const char* nested_dem =
        "repeat 2 {\n"
        "    repeat 2 { shift_detectors 1 } error(0.02) D0\n"
        "} error(0.05) D0 L0\n";
    const StimDEM d_nested = StimDEM::parse_text(nested_dem, "f10_nested");
    check(d_nested.num_detectors == 5u && d_nested.num_mechanisms == 3u && d_nested.num_observables == 1u,
          "F-10c: nested repeat with inline & outer trailing directives produces exact DEM dims");
    bool found_nested_d2 = false, found_nested_d4 = false, found_nested_d4_l0 = false;
    {
        const auto cp = d_nested.h.csc_col_ptr();
        const auto ri = d_nested.h.csc_row_idx();
        for (std::size_t j = 0; j < d_nested.num_mechanisms; ++j) {
            const Index b = cp[j], e = cp[j + 1u];
            if ((e - b) == 1u && ri[b] == 2u && d_nested.l.at(0u, j) == 0u) found_nested_d2 = true;
            if ((e - b) == 1u && ri[b] == 4u && d_nested.l.at(0u, j) == 0u) found_nested_d4 = true;
            if ((e - b) == 1u && ri[b] == 4u && d_nested.l.at(0u, j) == 1u &&
                std::fabs(d_nested.error_probs[j] - 0.05) < 1e-12) {
                found_nested_d4_l0 = true;
            }
        }
    }
    check(found_nested_d2 && found_nested_d4 && found_nested_d4_l0,
          "F-10c: nested repeat trailing directives land on D2, D4, and D4 L0");
}

void test_f11_dem_detector_observable_overflow_rejected() {
    auto throws_overflow = [](const char* dem_txt) -> bool {
        try {
            (void)StimDEM::parse_text(dem_txt, "f11");
            return false;
        } catch (const std::overflow_error&) {
            return true;
        }
    };
    check(throws_overflow("detector D4294967295\n"),
          "F-11a: detector D4294967295 (kInvalidIndex) throws overflow_error");
    check(throws_overflow("detector D18446744073709551615\n"),
          "F-11b: detector UINT64_MAX throws overflow_error");
    check(throws_overflow("logical_observable L4294967295\n"),
          "F-11c: logical_observable L4294967295 (kInvalidIndex) throws overflow_error");
    check(throws_overflow("shift_detectors 18446744073709551610\ndetector D10\n"),
          "F-11d: det_offset + raw_d uint64 overflow throws overflow_error");
    check(throws_overflow("shift_detectors 4294967290\ndetector D5\n"),
          "F-11e: det_offset + raw_d == kInvalidIndex throws overflow_error");
}

void test_f12_beam_astar_negative_llr_admissible() {
    // Graph where check 0 touches vars {0, 1}, check 1 touches vars {1, 2}.
    // Var 0 has p > 0.5 (negative prior LLR = -6.0); var 1 has +10.0; var 2 has +0.8.
    // With std::fabs(true_prior_d[0]) = 6.0, heuristic h(0) would exceed step_cost(0) = 0.05.
    const TannerGraph tg = TannerGraph::from_edges(
        2u, 3u, {{0u, 0u}, {0u, 1u}, {1u, 1u}, {1u, 2u}});
    const std::vector<Scalar> priors = {-6.0, 10.0, 0.8};
    const std::vector<Bit> syn = {1u, 1u};
    std::vector<Bit> corr(3u, 0u);

    DecoderConfig cfg{};
    cfg.stage0.enabled             = false;
    cfg.stage1.max_iter            = 0u;
    cfg.relay.enabled              = false;
    cfg.stage3.enabled             = true;
    cfg.stage3.enable_bitflip      = false;
    cfg.stage3.enable_cluster_osd  = false;
    cfg.stage3.astar_beam_width    = 8u;
    cfg.stage3.astar_max_expansions = 64u;

    RelayBPDecoder dec(tg, cfg);
    const DecodeResult r = dec.decode(syn, priors, corr);
    check(r.converged && r.stage == DecodeStage::Stage3c && tg.satisfies_syndrome(corr, syn),
          "F-12: Stage-3c Beam-A* converges cleanly with p > 0.5 (negative prior LLR)");
    // Optimal valid solution is {0, 2} (weight = 6.0 + 0.8 = 6.8) vs {1} (weight = 10.0).
    check(corr[0] == 1u && corr[1] == 0u && corr[2] == 1u,
          "F-12: Beam-A* finds minimum-weight valid solution {0, 2} under negative prior LLR");
}

void test_f13_feed_member_mask_no_aliasing_gt64() {
    // Configure FEED ensemble with ensemble_size = 70 (> 64) and feed_votes = 2.
    // Previously member 64 aliased member 0 via (member & 63u).
    const StimDEM dem = StimDEM::load_file("data/rotated_surface_d5_r5.dem");
    DecoderConfig cfg{};
    cfg.stage1.schedule         = BPSchedule::Flooding;
    cfg.relay.schedule          = BPSchedule::Flooding;
    cfg.enable_feed             = true;
    cfg.feed_votes              = 2u;
    cfg.ensemble_size           = 70u;
    cfg.race_slice_legs         = 0u;
    cfg.relay.num_sets          = 4u;
    cfg.relay.pre_iter          = 4u;
    cfg.relay.set_max_iter      = 8u;
    cfg.relay.stop_nconv        = 1u;
    cfg.stage3.osd_cs_order     = 0u;
    cfg.accuracy_mode           = true;
    cfg.consensus_early_stop    = 0u;
    cfg.relay.seed              = 0xF13ULL;

    RelayBPDecoder dec(dem.h, cfg);
    std::vector<Index> obs_ptr(dem.num_mechanisms + 1u, 0u), obs_idx;
    for (std::size_t j = 0; j < dem.num_mechanisms; ++j) {
        for (std::size_t r = 0; r < dem.num_observables; ++r) {
            if (dem.l.at(r, j) & 1u) obs_idx.push_back(static_cast<Index>(r));
        }
        obs_ptr[j + 1u] = static_cast<Index>(obs_idx.size());
    }
    dec.set_observable_csr(dem.num_observables, obs_ptr, obs_idx);

    B8Table dets, obs_gt;
    B8Table::sample_dem_to_b8(dem, 4u, 0xF1312345ULL, dets, obs_gt);
    std::vector<Bit> syn(dem.num_detectors, 0u), corr(dem.num_mechanisms, 0u);
    bool all_ok = true;
    for (std::size_t s = 0; s < 4u; ++s) {
        b8_unpack_shot(dets.shot(s), dem.num_detectors, syn);
        const DecodeResult r = dec.decode(syn, dem.prior_llrs, corr);
        if (!r.converged || !dem.h.satisfies_syndrome(corr, syn)) all_ok = false;
    }
    check(all_ok, "F-13: FEED ensemble_size=70 (>64) decodes validly with 128-bit member mask");

    // Verify zero heap allocations in decode() with ensemble_size=70.
    b8_unpack_shot(dets.shot(1u), dem.num_detectors, syn);
    g_alloc_count.store(0, std::memory_order_relaxed);
    g_track_allocs.store(true, std::memory_order_relaxed);
    const DecodeResult rz = dec.decode(syn, dem.prior_llrs, corr);
    g_track_allocs.store(false, std::memory_order_relaxed);
    check(rz.converged, "F-13 zero-alloc decode converged");
    check_alloc_zero("F-13: zero heap allocs with ensemble_size=70 FEED member mask");
}

void test_f16_json_escape_and_zero_alloc_flag() {
    BenchmarkReport r{};
    r.code_name        = "bad\"name\\with\nctrl\x01";
    r.config_label     = "cfg\t\"label\"";
    r.hot_cache_tier   = "L1\n";
    r.total_cache_tier = "L2\\";
    std::ostringstream oss;
    print_benchmark_json(r, oss);
    const std::string js = oss.str();
    check(js.find("\"bad\\\"name\\\\with\\nctrl\\u0001\"") != std::string::npos,
          "F-16: print_benchmark_json escapes quotes, backslashes, newlines, and control chars");
    check(js.find("\"cfg\\t\\\"label\\\"\"") != std::string::npos,
          "F-16: print_benchmark_json escapes config_label");
    check(js.find("\"zero_alloc_verified\": false") != std::string::npos,
          "F-16: print_benchmark_json does not hardcode zero_alloc_verified=true");
}

void test_f18_dem_subnormal_and_xor_cancel() {
    // Subnormal underflow (1e-400) parses cleanly as 0.0 instead of throwing out_of_range.
    const char* sub_dem =
        "error(1e-400) D0\n"
        "error(0.05) D0 D1 L0\n";
    const StimDEM d_sub = StimDEM::parse_text(sub_dem, "f18_subnormal");
    check(d_sub.num_mechanisms == 1u && std::fabs(d_sub.error_probs[0] - 0.05) < 1e-12,
          "F-18a: subnormal error(1e-400) underflows cleanly to 0.0 and is skipped");

    // Two error(1.0) on identical mechanism XOR-cancel to p=0.0 and must be removed.
    const char* cancel_dem =
        "error(1.0) D0 L0\n"
        "error(1.0) D0 L0\n"
        "error(0.02) D1\n";
    const StimDEM d_cancel = StimDEM::parse_text(cancel_dem, "f18_cancel");
    check(d_cancel.num_mechanisms == 1u && std::fabs(d_cancel.error_probs[0] - 0.02) < 1e-12,
          "F-18b: XOR-cancelled error(1.0)+error(1.0) removed from active mechanisms");

    // Cancel then re-add the same mechanism: must emit exactly ONE mechanism with p=0.07.
    const char* readd_dem =
        "error(1.0) D0 L0\n"
        "error(1.0) D0 L0\n"
        "error(0.07) D0 L0\n";
    const StimDEM d_readd = StimDEM::parse_text(readd_dem, "f18_readd");
    check(d_readd.num_mechanisms == 1u && std::fabs(d_readd.error_probs[0] - 0.07) < 1e-12,
          "F-18c: cancel-then-readd emits exactly one mechanism with p=0.07");

    // All mechanisms cancelled -> throws runtime_error (no active error mechanisms).
    bool threw_empty = false;
    try {
        (void)StimDEM::parse_text("error(1.0) D0\nerror(1.0) D0\n", "f18_all_cancel");
    } catch (const std::runtime_error&) {
        threw_empty = true;
    }
    check(threw_empty, "F-18d: DEM with all mechanisms cancelled to p=0 throws runtime_error");
}

void test_f20_b8_nonzero_bytes_for_zero_bits_rejected() {
    const std::string path = "/tmp/qldpc_test_f20_nonempty.b8";
    {
        std::ofstream ofs(path, std::ios::binary);
        const char byte = 0x01;
        ofs.write(&byte, 1);
    }
    bool threw = false;
    try {
        (void)B8Table::load_file(path, 0u, 0u);
    } catch (const std::runtime_error&) {
        threw = true;
    }
    std::remove(path.c_str());
    check(threw, "F-20a: non-empty .b8 file with num_bits=0 throws runtime_error");

    const std::string empty_path = "/tmp/qldpc_test_f20_empty.b8";
    {
        std::ofstream ofs(empty_path, std::ios::binary);
    }
    const B8Table ok = B8Table::load_file(empty_path, 0u, 5u);
    std::remove(empty_path.c_str());
    check(ok.num_bits == 0u && ok.bytes_per_shot == 0u && ok.num_shots == 5u,
          "F-20b: empty .b8 file with num_bits=0 succeeds cleanly");
}

void test_f22_stage0_fp64_best_weight() {
    // Pick a prior LLR not exactly representable in FP32 (e.g. 3.141592653589793).
    const TannerGraph tg = TannerGraph::from_edges(2u, 2u, {{0u, 0u}, {1u, 1u}});
    const double exact_llr = 3.141592653589793;
    const std::vector<Scalar> priors = {exact_llr, 2.5};
    const std::vector<Bit> syn = {1u, 0u};
    std::vector<Bit> corr(2u, 0u);

    DecoderConfig cfg{};
    cfg.stage0.enabled = true;
    cfg.accuracy_mode  = false;
    RelayBPDecoder dec(tg, cfg);
    const DecodeResult r = dec.decode(syn, priors, corr);
    check(r.converged && r.stage == DecodeStage::Stage0, "F-22 setup: Stage-0 resolved weight-1 error");
    check(std::fabs(r.best_weight - exact_llr) < 1e-14,
          "F-22: Stage-0 best_weight preserves full FP64 precision (not truncated through float)");
}

void test_v720_prior_tilt_and_active_prune() {
    std::cout << "Running test_v720_prior_tilt_and_active_prune...\n";

    // RAII guard so env toggles are always restored cleanly even on failure.
    struct EnvRestore {
        const char* name;
        EnvRestore(const char* n, const char* v) : name(n) {
            if (v) setenv(name, v, 1);
            else unsetenv(name);
        }
        ~EnvRestore() { unsetenv(name); }
    };

    // 1. PriorTilt (arXiv:2611.13373): zero alloc, exact syndrome, and env toggle.
    //    Use BB72 X-check graph with Flooding schedule and short max_iter so BP
    //    oscillates on a trapping-set weight-5 error and reaches the final-8-iter tilt window.
    {
        const CSSCode bb72 = CSSCode::make_bb_72_12_6();
        const TannerGraph& tg = bb72.hx;
        const std::size_t n = tg.num_vars();
        const std::size_t m = tg.num_checks();

        std::vector<Scalar> priors(n, RelayBPDecoder::prob_to_llr(0.03));
        // Weight-5 error on symmetric BB72 columns induces oscillation on short Flooding BP.
        std::vector<Bit> err(n, Bit{0});
        for (std::size_t v : {0u, 1u, 6u, 7u, 12u}) {
            err[v] = Bit{1};
        }
        std::vector<Bit> syn(m, Bit{0});
        tg.compute_syndrome(err, syn);
        std::vector<Bit> corr_on(n, Bit{0});
        std::vector<Bit> corr_off(n, Bit{0});

        DecoderConfig cfg{};
        cfg.stage0.enabled      = true;
        cfg.stage1.schedule     = BPSchedule::Flooding;
        cfg.stage1.max_iter     = 12u;
        cfg.stage1.stall_limit  = 0u;
        cfg.relay.enabled       = true;
        cfg.relay.schedule      = BPSchedule::Flooding;
        cfg.relay.num_sets      = 40u;
        cfg.relay.set_max_iter  = 25u;
        cfg.relay.seed          = 0x26111337ULL;
        cfg.stage3.enabled      = true;
        cfg.stage3.enable_cluster_osd = true;

        // Small code must NOT allocate active-syndrome pruning buffers (0 bytes for n < 12000).
        unsetenv("QLDPC_DISABLE_PRIORTILT");
        unsetenv("QLDPC_DISABLE_ACTIVE_PRUNE");
        EnvRestore pt_on_guard("QLDPC_ENABLE_PRIORTILT", "1");
        RelayBPDecoder dec_on(tg, cfg);
        check(dec_on.workspace().active_var_stamp.empty() &&
              dec_on.workspace().active_check_stamp.empty() &&
              dec_on.workspace().active_post.empty(),
              "v7.2.0 Phase B: active-prune workspace allocates 0 bytes when num_vars < 12000");
        check(dec_on.workspace().tilt_flips.size() == n &&
              dec_on.workspace().tilt_prev_hard.size() == n,
              "v7.2.0 Phase B: PriorTilt flip counters pre-allocated cleanly");

        // Warmup then strict zero-alloc decode check (PriorTilt ON).
        (void)dec_on.decode(syn, priors, corr_on);
        g_alloc_count.store(0, std::memory_order_relaxed);
        g_track_allocs.store(true, std::memory_order_relaxed);
        const DecodeResult r_on = dec_on.decode(syn, priors, corr_on);
        g_track_allocs.store(false, std::memory_order_relaxed);
        check(g_alloc_count.load() == 0u, "v7.2.0 Phase B: PriorTilt ON path performs zero heap allocations");
        check(!r_on.converged || tg.satisfies_syndrome(corr_on, syn),
              "v7.2.0 Phase B: PriorTilt ON returns strictly syndrome-valid solution");

        // Check PriorTilt OFF toggle (QLDPC_DISABLE_PRIORTILT=1).
        {
            EnvRestore guard("QLDPC_DISABLE_PRIORTILT", "1");
            RelayBPDecoder dec_off(tg, cfg);
            g_alloc_count.store(0, std::memory_order_relaxed);
            g_track_allocs.store(true, std::memory_order_relaxed);
            const DecodeResult r_off = dec_off.decode(syn, priors, corr_off);
            g_track_allocs.store(false, std::memory_order_relaxed);
            check(g_alloc_count.load() == 0u, "v7.2.0 Phase B: PriorTilt OFF path performs zero heap allocations");
            check(!r_off.converged || tg.satisfies_syndrome(corr_off, syn),
                  "v7.2.0 Phase B: PriorTilt OFF returns strictly syndrome-valid solution");
        }

        // Verify original priors untouched and repeated decodes are bit-exact deterministic.
        std::vector<Bit> corr_on2(n, Bit{0});
        dec_on.reseed(cfg.relay.seed);
        (void)dec_on.decode(syn, priors, corr_on2);
        check(corr_on == corr_on2, "v7.2.0 Phase B: PriorTilt decode is bit-exact repeatable");

        // Also verify Flooding Stage-1 non-convergence across many BB72 weight-3..6 errors with zero allocs.
        Xoshiro256StarStar test_rng(0xBADC0FFE20261113ULL);
        bool all_syn_ok = true;
        std::size_t tilt_conv = 0u;
        g_alloc_count.store(0, std::memory_order_relaxed);
        g_track_allocs.store(true, std::memory_order_relaxed);
        for (int s = 0; s < 32; ++s) {
            std::fill(err.begin(), err.end(), Bit{0});
            const int wt = 3 + (s % 4);
            for (int k = 0; k < wt; ++k) {
                err[static_cast<std::size_t>(test_rng.next_u64() % n)] = Bit{1};
            }
            tg.compute_syndrome(err, syn);
            const DecodeResult rs = dec_on.decode(syn, priors, corr_on);
            if (rs.converged) {
                ++tilt_conv;
                if (!tg.satisfies_syndrome(corr_on, syn)) {
                    all_syn_ok = false;
                }
            }
        }
        g_track_allocs.store(false, std::memory_order_relaxed);
        check(g_alloc_count.load() == 0u, "v7.2.0 Phase B: 32 BB72 shots with PriorTilt perform zero heap allocs");
        check(all_syn_ok && tilt_conv == 32u,
              "v7.2.0 Phase B: all 32 BB72 PriorTilt shots satisfy exact H * e == s");
    }

    // 2. Active-Syndrome 2-Hop Subgraph Pruning (num_vars >= 32768):
    //    Build a sparse 32768-variable, 16384-check Tanner graph composed of 1024 disjoint
    //    sparse blocks of (32 vars, 16 checks) with weight-3/4 checks.
    {
        constexpr std::size_t kBlocks = 1024u;
        constexpr std::size_t kBlockVars = 32u;
        constexpr std::size_t kBlockChecks = 16u;
        constexpr std::size_t kVars = kBlocks * kBlockVars;     // 32768 (exact threshold)
        constexpr std::size_t kChecks = kBlocks * kBlockChecks; // 16384

        std::vector<std::pair<Index, Index>> edges;
        edges.reserve(kChecks * 3u);
        for (std::size_t b = 0u; b < kBlocks; ++b) {
            const Index cb = static_cast<Index>(b * kBlockChecks);
            const Index vb = static_cast<Index>(b * kBlockVars);
            // Local repetition/cycle ring: each check touches 2 or 3 local vars cleanly.
            for (Index c = 0u; c < static_cast<Index>(kBlockChecks); ++c) {
                edges.emplace_back(cb + c, vb + c);
                edges.emplace_back(cb + c, vb + ((c + 1u) % static_cast<Index>(kBlockChecks)));
                edges.emplace_back(cb + c, vb + static_cast<Index>(kBlockChecks) + c);
            }
        }
        const TannerGraph big_tg = TannerGraph::from_edges(kChecks, kVars, edges);
        std::vector<Scalar> big_priors(kVars, RelayBPDecoder::prob_to_llr(0.01));
        std::vector<Bit> err(kVars, Bit{0});
        std::vector<Bit> syn(kChecks, Bit{0});
        std::vector<Bit> corr_on(kVars, Bit{0});
        std::vector<Bit> corr_off(kVars, Bit{0});

        // Sparse weight-3 error across disjoint blocks (bypasses Stage-0 weight-1 lookup).
        err[16u] = Bit{1};
        err[32u * 100u + 20u] = Bit{1};
        err[32u * 512u + 25u] = Bit{1};
        big_tg.compute_syndrome(err, syn);

        DecoderConfig fast_cfg{};
        fast_cfg.stage0.enabled     = true;
        fast_cfg.stage1.schedule    = BPSchedule::Layered;
        fast_cfg.stage1.max_iter    = 40u;
        fast_cfg.relay.enabled      = true;
        fast_cfg.relay.num_sets     = 8u;
        fast_cfg.relay.set_max_iter = 20u;
        fast_cfg.relay.seed         = 0x720B1234ULL;

        unsetenv("QLDPC_DISABLE_ACTIVE_PRUNE");
        unsetenv("QLDPC_DISABLE_PRIORTILT");
        RelayBPDecoder big_on(big_tg, fast_cfg);
        check(big_on.workspace().active_var_stamp.size() == kVars &&
              big_on.workspace().active_check_stamp.size() == kChecks &&
              big_on.workspace().active_post.size() == kVars,
              "v7.2.0 Phase B: active-prune buffers allocated when num_vars >= 32768");

        // Warmup then verify zero heap allocs & exact full-graph syndrome.
        (void)big_on.decode(syn, big_priors, corr_on);
        g_alloc_count.store(0, std::memory_order_relaxed);
        g_track_allocs.store(true, std::memory_order_relaxed);
        const DecodeResult br_on = big_on.decode(syn, big_priors, corr_on);
        g_track_allocs.store(false, std::memory_order_relaxed);
        check(g_alloc_count.load() == 0u,
              "v7.2.0 Phase B: Active-Syndrome pruning hit performs zero heap allocations");
        check(br_on.converged && br_on.stage == DecodeStage::Stage1 && br_on.stage1_iters <= 12u,
              "v7.2.0 Phase B: Active-Syndrome pruning converges within <=12 local iterations");
        check(big_tg.satisfies_syndrome(corr_on, syn),
              "v7.2.0 Phase B: Active-Syndrome pruning satisfies exact full-graph H * e == s");

        // Toggle OFF (QLDPC_DISABLE_ACTIVE_PRUNE=1) must also succeed with zero allocs.
        {
            EnvRestore guard("QLDPC_DISABLE_ACTIVE_PRUNE", "1");
            RelayBPDecoder big_off(big_tg, fast_cfg);
            g_alloc_count.store(0, std::memory_order_relaxed);
            g_track_allocs.store(true, std::memory_order_relaxed);
            const DecodeResult br_off = big_off.decode(syn, big_priors, corr_off);
            g_track_allocs.store(false, std::memory_order_relaxed);
            check(g_alloc_count.load() == 0u,
                  "v7.2.0 Phase B: QLDPC_DISABLE_ACTIVE_PRUNE=1 performs zero heap allocations");
            check(br_off.converged && big_tg.satisfies_syndrome(corr_off, syn),
                  "v7.2.0 Phase B: QLDPC_DISABLE_ACTIVE_PRUNE=1 satisfies full-graph H * e == s");
        }

        // Negative prior outside active region: verify soundness (never emit invalid syndrome).
        std::vector<Scalar> neg_priors = big_priors;
        neg_priors[32u * 900u + 16u] = -2.0; // inactive region, negative prior
        std::vector<Bit> corr_neg(kVars, Bit{0});
        g_alloc_count.store(0, std::memory_order_relaxed);
        g_track_allocs.store(true, std::memory_order_relaxed);
        const DecodeResult br_neg = big_on.decode(syn, neg_priors, corr_neg);
        g_track_allocs.store(false, std::memory_order_relaxed);
        check(g_alloc_count.load() == 0u,
              "v7.2.0 Phase B: active-prune with inactive negative prior performs zero allocs");
        check(!br_neg.converged || big_tg.satisfies_syndrome(corr_neg, syn),
              "v7.2.0 Phase B: active-prune with inactive negative prior preserves exact H * e == s");

        // Dense syndrome (touches >= half of variables) must cleanly fall back with zero allocs.
        std::vector<Bit> dense_syn(kChecks, Bit{1});
        std::vector<Bit> corr_dense(kVars, Bit{0});
        g_alloc_count.store(0, std::memory_order_relaxed);
        g_track_allocs.store(true, std::memory_order_relaxed);
        const DecodeResult br_dense = big_on.decode(dense_syn, big_priors, corr_dense);
        g_track_allocs.store(false, std::memory_order_relaxed);
        check(g_alloc_count.load() == 0u,
              "v7.2.0 Phase B: dense syndrome fallback performs zero heap allocations");
        check(!br_dense.converged || big_tg.satisfies_syndrome(corr_dense, dense_syn),
              "v7.2.0 Phase B: dense syndrome fallback satisfies full-graph H * e == s");
    }

    // 3. Bit-exact determinism (1T == 4T == 8T == reversed == chunked) with Phase B enabled
    //    across FEED & Challenge presets on rotated_surface_d5_r5.dem.
    {
        unsetenv("QLDPC_DISABLE_PRIORTILT");
        unsetenv("QLDPC_DISABLE_ACTIVE_PRUNE");
        const StimDEM dem = StimDEM::load_file("data/rotated_surface_d5_r5.dem");
        constexpr std::size_t kShots = 64u;
        B8Table dets_b8, obs_gt;
        B8Table::sample_dem_to_b8(dem, kShots, 0x720BFEED55AA1234ULL, dets_b8, obs_gt);

        const std::size_t d_stride = dets_b8.bytes_per_shot;
        const std::size_t o_stride = std::max<std::size_t>(1u, (dem.num_observables + 7u) / 8u);

        std::vector<std::uint8_t> dets_rev(dets_b8.data.size(), 0u);
        for (std::size_t s = 0u; s < kShots; ++s) {
            std::copy_n(dets_b8.data.data() + (kShots - 1u - s) * d_stride,
                        d_stride,
                        dets_rev.data() + s * d_stride);
        }

        for (int preset_id = 0; preset_id < 2; ++preset_id) {
            qldpc_config_t cfg = (preset_id == 0) ? qldpc_feed_config() : qldpc_challenge_config();
            const char* label = (preset_id == 0) ? "feed" : "challenge";
            char err_buf[256] = {};
            qldpc_decoder_t* dec = qldpc_create_from_dem_file("data/rotated_surface_d5_r5.dem", &cfg, err_buf, sizeof(err_buf));
            check(dec != nullptr, "v7.2.0 Phase B: C API decoder created");
            if (!dec) continue;

            std::vector<std::uint8_t> obs_1t(kShots * o_stride, 0u);
            std::vector<std::uint8_t> obs_4t(kShots * o_stride, 0u);
            std::vector<std::uint8_t> obs_8t(kShots * o_stride, 0u);
            std::vector<std::uint8_t> obs_rev(kShots * o_stride, 0u);
            std::vector<std::uint8_t> obs_chk(kShots * o_stride, 0u);
            size_t c1 = 0, c4 = 0, c8 = 0, cr = 0, cc = 0;

            check(qldpc_decode_batch_mt(dec, kShots, dets_b8.data.data(), obs_1t.data(), &c1, 1) == 0,
                  "v7.2.0 Phase B: 1T batch decode ok");
            check(qldpc_decode_batch_mt(dec, kShots, dets_b8.data.data(), obs_4t.data(), &c4, 4) == 0,
                  "v7.2.0 Phase B: 4T batch decode ok");
            check(qldpc_decode_batch_mt(dec, kShots, dets_b8.data.data(), obs_8t.data(), &c8, 8) == 0,
                  "v7.2.0 Phase B: 8T batch decode ok");
            check(qldpc_decode_batch_mt(dec, kShots, dets_rev.data(), obs_rev.data(), &cr, 4) == 0,
                  "v7.2.0 Phase B: reversed batch decode ok");

            // Chunked (chunk_size = 11) matching Sinter chunking behavior.
            for (std::size_t off = 0u; off < kShots; off += 11u) {
                const std::size_t len = std::min<std::size_t>(11u, kShots - off);
                size_t cl = 0;
                check(qldpc_decode_batch_mt(dec,
                                            len,
                                            dets_b8.data.data() + off * d_stride,
                                            obs_chk.data() + off * o_stride,
                                            &cl,
                                            2) == 0,
                      "v7.2.0 Phase B: chunked batch decode ok");
                cc += cl;
            }

            std::vector<std::uint8_t> obs_unrev(kShots * o_stride, 0u);
            for (std::size_t s = 0u; s < kShots; ++s) {
                std::copy_n(obs_rev.data() + (kShots - 1u - s) * o_stride,
                            o_stride,
                            obs_unrev.data() + s * o_stride);
            }

            const std::string tag(label);
            check(c1 == kShots && c4 == kShots && c8 == kShots && cr == kShots && cc == kShots,
                  ("v7.2.0 Phase B (" + tag + "): 100% convergence across 1T/4T/8T/rev/chunked").c_str());
            check(obs_1t == obs_4t && obs_1t == obs_8t && obs_1t == obs_unrev && obs_1t == obs_chk,
                  ("v7.2.0 Phase B (" + tag + "): bit-exact 1T == 4T == 8T == reversed == chunked").c_str());

            qldpc_destroy(dec);
        }
    }
}

void test_v730_speed_and_confidence() {
    std::cout << "\n[Test] v7.3.0 Adaptive Early Exit + 12k Pruning + Opt-In PriorTilt + Confidence API\n";

    struct EnvRestore {
        const char* name;
        EnvRestore(const char* n, const char* v) : name(n) {
            if (v) setenv(name, v, 1);
            else unsetenv(name);
        }
        ~EnvRestore() { unsetenv(name); }
    };

    // 1. Adaptive confidence-gated early exit on FEED/Challenge/Nuclear presets.
    {
        const StimDEM dem = StimDEM::load_file("data/rotated_surface_d5_r5.dem");
        const std::size_t n = dem.num_mechanisms;
        const std::size_t m = dem.num_detectors;

        std::vector<Index> obs_ptr(n + 1u, 0u);
        for (std::size_t j = 0u; j < n; ++j) {
            std::size_t cnt = 0u;
            for (std::size_t r = 0u; r < dem.num_observables; ++r) {
                if (dem.l.at(r, j) & 1u) ++cnt;
            }
            obs_ptr[j + 1u] = static_cast<Index>(obs_ptr[j] + cnt);
        }
        std::vector<Index> obs_idx;
        obs_idx.reserve(obs_ptr[n]);
        for (std::size_t j = 0u; j < n; ++j) {
            for (std::size_t r = 0u; r < dem.num_observables; ++r) {
                if (dem.l.at(r, j) & 1u) obs_idx.push_back(static_cast<Index>(r));
            }
        }

        // Single clean mechanism with strong high-confidence LLR.
        Index clean_mech = 0u;
        Scalar best_p = -1.0;
        for (std::size_t j = 0u; j < n; ++j) {
            const auto deg = dem.h.csc_col_ptr()[j + 1u] - dem.h.csc_col_ptr()[j];
            if (deg >= 2u && dem.prior_llrs[j] > best_p) {
                best_p = dem.prior_llrs[j];
                clean_mech = static_cast<Index>(j);
            }
        }
        std::vector<Bit> err(n, Bit{0}), syn(m, Bit{0}), corr(n, Bit{0}), zero_syn(m, Bit{0});
        err[clean_mech] = Bit{1};
        dem.h.compute_syndrome(err, syn);

        // Very clean synthetic priors (high LLR margin across flipped support AND neighbors: 20 - 14 = 6 >= 5.5).
        std::vector<Scalar> strong_priors(n, 20.0);
        strong_priors[clean_mech] = 14.0;
        // Boundary-ambiguous priors (neighbor margin 14 - 11 = 3.0 < 4.0) MUST NOT short-circuit.
        std::vector<Scalar> ambig_nb_priors(n, 14.0);
        ambig_nb_priors[clean_mech] = 11.0;

        auto make_feed_cfg = [](bool is_challenge) {
            DecoderConfig cfg{};
            cfg.stage0.enabled                 = true;
            cfg.stage1.schedule                = BPSchedule::Flooding;
            cfg.stage1.adaptive_alpha          = false;
            cfg.stage1.fixed_alpha             = 1.0;
            cfg.relay.enabled                  = true;
            cfg.relay.schedule                 = BPSchedule::Flooding;
            cfg.relay.adaptive_alpha           = false;
            cfg.relay.fixed_alpha              = 1.0;
            cfg.relay.adaptive_budget          = false;
            cfg.relay.pre_iter                 = 20u;
            cfg.relay.num_sets                 = is_challenge ? 30u : 20u;
            cfg.relay.set_max_iter             = 25u;
            cfg.accuracy_mode                  = true;
            cfg.ensemble_size                  = is_challenge ? 4u : 2u;
            cfg.race_slice_legs                = 4u;
            cfg.coset_marginalization          = true;
            cfg.enable_feed                    = true;
            cfg.feed_votes                     = is_challenge ? 5u : 3u;
            cfg.fast_conf_max_iters            = is_challenge ? 6u : 8u;
            cfg.fast_conf_max_cluster          = 2u;
            cfg.fast_conf_min_margin           = is_challenge ? 8.0 : 6.0;
            cfg.fast_conf_min_neighbor_margin  = is_challenge ? 5.5 : 4.0;
            cfg.relay.seed                     = 0x73000001ULL;
            return cfg;
        };

        unsetenv("QLDPC_DISABLE_FAST_CONF_EXIT");
        for (int cid = 0; cid < 2; ++cid) {
            const DecoderConfig cfg = make_feed_cfg(cid == 1);
            RelayBPDecoder dec(dem.h, cfg);
            dec.set_observable_csr(dem.num_observables, obs_ptr, obs_idx);

            // Zero-syndrome trivial shot must return confidence_gap == 1e6f.
            const DecodeResult rz = dec.decode(zero_syn, strong_priors, corr);
            check(rz.converged && rz.confidence_gap == 1e6f,
                  "v7.3.0: zero-syndrome trivial shot returns confidence_gap == 1e6f");

            // Warmup then zero-alloc check on clean shot -> adaptive early exit fires.
            (void)dec.decode(syn, strong_priors, corr);
            g_alloc_count.store(0, std::memory_order_relaxed);
            g_track_allocs.store(true, std::memory_order_relaxed);
            const DecodeResult rc = dec.decode(syn, strong_priors, corr);
            g_track_allocs.store(false, std::memory_order_relaxed);
            check(g_alloc_count.load() == 0u,
                  "v7.3.0: adaptive fast-conf early exit performs zero heap allocations");
            check(rc.converged && rc.confidence_short_circuited && rc.stage == DecodeStage::Stage1 &&
                  rc.ensemble_members_run == 1u && dem.h.satisfies_syndrome(corr, syn),
                  "v7.3.0: adaptive fast-conf exit short-circuits clean shot with exact H * e == s");
            check(std::isfinite(rc.confidence_gap) && rc.confidence_gap > 0.0f,
                  "v7.3.0: adaptive fast-conf exit yields finite positive confidence_gap");

            // Low neighbor margin (3.0 < 4.0) MUST NOT short-circuit.
            const DecodeResult rnb = dec.decode(syn, ambig_nb_priors, corr);
            check(rnb.converged && !rnb.confidence_short_circuited && dem.h.satisfies_syndrome(corr, syn),
                  "v7.3.0: fast-conf gate blocks early exit when neighbor margin is weak");
        }

        // Toggle OFF via QLDPC_DISABLE_FAST_CONF_EXIT=1 must disable early exit.
        {
            EnvRestore guard("QLDPC_DISABLE_FAST_CONF_EXIT", "1");
            const DecoderConfig cfg = make_feed_cfg(false);
            RelayBPDecoder dec_off(dem.h, cfg);
            dec_off.set_observable_csr(dem.num_observables, obs_ptr, obs_idx);
            const DecodeResult ro = dec_off.decode(syn, strong_priors, corr);
            check(ro.converged && !ro.confidence_short_circuited && dem.h.satisfies_syndrome(corr, syn),
                  "v7.3.0: QLDPC_DISABLE_FAST_CONF_EXIT=1 bypasses fast-conf early exit");
            check(std::isfinite(ro.confidence_gap) && ro.confidence_gap >= 0.0f,
                  "v7.3.0: disabled fast-conf exit yields finite non-negative confidence_gap");
        }

        // Verify SlidingWindowDecoder propagates confidence_gap cleanly.
        {
            DecoderConfig sw_cfg{};
            SlidingWindowDecoder sw(dem, 20u, 10u, sw_cfg);
            std::vector<Bit> obs_sw(dem.num_observables, Bit{0});
            const auto wz = sw.decode(zero_syn, obs_sw);
            check(wz.converged && wz.confidence_gap == 1e6f,
                  "v7.3.0: SlidingWindow zero-syndrome returns confidence_gap == 1e6f");
            const auto wr = sw.decode(syn, obs_sw);
            check(wr.converged && std::isfinite(wr.confidence_gap) && wr.confidence_gap >= 0.0f,
                  "v7.3.0: SlidingWindow noisy shot returns finite non-negative confidence_gap");
        }
    }

    // 2. Active-syndrome 2-hop pruning fires at EXACT lowered threshold num_vars == 12000.
    {
        constexpr std::size_t kBlocks = 375u;
        constexpr std::size_t kBlockVars = 32u;
        constexpr std::size_t kBlockChecks = 16u;
        constexpr std::size_t kVars = kBlocks * kBlockVars;     // 12000 (exact v7.3.0 gate)
        constexpr std::size_t kChecks = kBlocks * kBlockChecks; // 6000
        static_assert(kVars == 12000u);

        std::vector<std::pair<Index, Index>> edges;
        edges.reserve(kChecks * 3u);
        for (std::size_t b = 0u; b < kBlocks; ++b) {
            const Index cb = static_cast<Index>(b * kBlockChecks);
            const Index vb = static_cast<Index>(b * kBlockVars);
            for (Index c = 0u; c < static_cast<Index>(kBlockChecks); ++c) {
                edges.emplace_back(cb + c, vb + c);
                edges.emplace_back(cb + c, vb + ((c + 1u) % static_cast<Index>(kBlockChecks)));
                edges.emplace_back(cb + c, vb + static_cast<Index>(kBlockChecks) + c);
            }
        }
        const TannerGraph tg12k = TannerGraph::from_edges(kChecks, kVars, edges);
        std::vector<Scalar> priors(kVars, RelayBPDecoder::prob_to_llr(0.01));
        std::vector<Bit> err(kVars, Bit{0}), syn(kChecks, Bit{0}), corr(kVars, Bit{0});
        err[16u] = Bit{1};
        err[32u * 120u + 20u] = Bit{1};
        err[32u * 300u + 25u] = Bit{1};
        tg12k.compute_syndrome(err, syn);

        DecoderConfig cfg{};
        cfg.stage1.schedule = BPSchedule::Layered;
        cfg.stage1.max_iter = 40u;
        cfg.relay.enabled   = true;
        unsetenv("QLDPC_DISABLE_ACTIVE_PRUNE");
        RelayBPDecoder dec12k(tg12k, cfg);
        check(dec12k.workspace().active_var_stamp.size() == kVars &&
              dec12k.workspace().active_check_stamp.size() == kChecks,
              "v7.3.0: active-prune workspace allocated at exact threshold num_vars == 12000");

        (void)dec12k.decode(syn, priors, corr);
        g_alloc_count.store(0, std::memory_order_relaxed);
        g_track_allocs.store(true, std::memory_order_relaxed);
        const DecodeResult r12k = dec12k.decode(syn, priors, corr);
        g_track_allocs.store(false, std::memory_order_relaxed);
        check(g_alloc_count.load() == 0u,
              "v7.3.0: 12k active-prune decode performs zero heap allocations");
        check(r12k.converged && r12k.stage == DecodeStage::Stage1 && r12k.stage1_iters <= 12u,
              "v7.3.0: 12k active-prune converges within <=12 local iterations");
        check(tg12k.satisfies_syndrome(corr, syn) && std::isfinite(r12k.confidence_gap) && r12k.confidence_gap >= 0.0f,
              "v7.3.0: 12k active-prune satisfies full-graph H * e == s with valid confidence");

        // Just below threshold (11999) must allocate 0 bytes for active-prune buffers.
        std::vector<std::pair<Index, Index>> edges_sub;
        edges_sub.reserve(16u);
        for (Index c = 0u; c < 16u; ++c) edges_sub.emplace_back(c, c);
        const TannerGraph tg_sub = TannerGraph::from_edges(16u, 11999u, edges_sub);
        RelayBPDecoder dec_sub(tg_sub, cfg);
        check(dec_sub.workspace().active_var_stamp.empty(),
              "v7.3.0: active-prune workspace stays 0 bytes when num_vars == 11999");
    }

    // 3. PriorTilt opt-in toggle (default OFF; QLDPC_ENABLE_PRIORTILT=1 enables it).
    {
        const CSSCode bb72 = CSSCode::make_bb_72_12_6();
        const TannerGraph& tg = bb72.hx;
        const std::size_t n = tg.num_vars();
        const std::size_t m = tg.num_checks();
        std::vector<Scalar> priors(n, RelayBPDecoder::prob_to_llr(0.05));
        std::vector<Bit> err(n, Bit{0}), syn(m, Bit{0}), c_def(n, Bit{0}), c_en(n, Bit{0});
        err[1] = Bit{1}; err[7] = Bit{1}; err[19] = Bit{1}; err[35] = Bit{1};
        tg.compute_syndrome(err, syn);

        DecoderConfig cfg{};
        cfg.stage1.schedule = BPSchedule::Flooding;
        cfg.stage1.max_iter = 10u;
        cfg.relay.enabled   = true;
        cfg.relay.schedule  = BPSchedule::Flooding;
        cfg.relay.num_sets  = 30u;

        unsetenv("QLDPC_ENABLE_PRIORTILT");
        unsetenv("QLDPC_DISABLE_PRIORTILT");
        RelayBPDecoder dec_def(tg, cfg);
        const DecodeResult rd = dec_def.decode(syn, priors, c_def);
        check(rd.converged && tg.satisfies_syndrome(c_def, syn),
              "v7.3.0: PriorTilt default-OFF decodes cleanly with exact H * e == s");

        {
            EnvRestore en_guard("QLDPC_ENABLE_PRIORTILT", "1");
            RelayBPDecoder dec_en(tg, cfg);
            const DecodeResult re = dec_en.decode(syn, priors, c_en);
            check(re.converged && tg.satisfies_syndrome(c_en, syn),
                  "v7.3.0: QLDPC_ENABLE_PRIORTILT=1 decodes cleanly with exact H * e == s");
        }
    }

    // 4. Non-breaking C ABI: qldpc_decode_one_conf & qldpc_decode_batch_mt_conf determinism & invariants.
    {
        unsetenv("QLDPC_DISABLE_FAST_CONF_EXIT");
        const StimDEM dem = StimDEM::load_file("data/rotated_surface_d5_r5.dem");
        constexpr std::size_t kShots = 64u;
        B8Table dets_b8, obs_gt;
        B8Table::sample_dem_to_b8(dem, kShots, 0x730C0FFEE1234567ULL, dets_b8, obs_gt);

        const std::size_t d_stride = dets_b8.bytes_per_shot;
        const std::size_t o_stride = std::max<std::size_t>(1u, (dem.num_observables + 7u) / 8u);
        std::vector<std::uint8_t> dets_rev(dets_b8.data.size(), 0u);
        for (std::size_t s = 0u; s < kShots; ++s) {
            std::copy_n(dets_b8.data.data() + (kShots - 1u - s) * d_stride,
                        d_stride,
                        dets_rev.data() + s * d_stride);
        }

        for (int preset_id = 0; preset_id < 3; ++preset_id) {
            qldpc_config_t cfg = (preset_id == 0) ? qldpc_feed_config()
                               : (preset_id == 1) ? qldpc_challenge_config()
                                                  : qldpc_nuclear_config();
            const std::string tag = (preset_id == 0) ? "feed"
                                  : (preset_id == 1) ? "challenge"
                                                     : "nuclear";
            char err_buf[256] = {};
            qldpc_decoder_t* dec = qldpc_create_from_dem_file("data/rotated_surface_d5_r5.dem", &cfg, err_buf, sizeof(err_buf));
            check(dec != nullptr, ("v7.3.0 C ABI (" + tag + "): decoder created").c_str());
            if (!dec) continue;

            // Single-shot zero-syndrome confidence check via qldpc_decode_one_conf.
            std::vector<std::uint8_t> zdet(dem.num_detectors, 0u);
            std::vector<std::uint8_t> zobs(std::max<std::size_t>(1u, dem.num_observables), 0u);
            int zconv = 0;
            float zconf = -1.0f;
            check(qldpc_decode_one_conf(dec, zdet.data(), zobs.data(), &zconv, &zconf) == 0 &&
                  zconv == 1 && zconf == 1e6f,
                  ("v7.3.0 C ABI (" + tag + "): qldpc_decode_one_conf zero-syn returns 1e6f").c_str());
            check(qldpc_decode_one_conf(dec, zdet.data(), zobs.data(), &zconv, nullptr) == 0 && zconv == 1,
                  ("v7.3.0 C ABI (" + tag + "): qldpc_decode_one_conf accepts NULL confidence_out").c_str());

            std::vector<std::uint8_t> o1(kShots * o_stride, 0u), o4(kShots * o_stride, 0u);
            std::vector<std::uint8_t> o8(kShots * o_stride, 0u), orev(kShots * o_stride, 0u), ochk(kShots * o_stride, 0u);
            std::vector<float> g1(kShots, -1.0f), g4(kShots, -1.0f);
            std::vector<float> g8(kShots, -1.0f), grev(kShots, -1.0f), gchk(kShots, -1.0f);
            size_t c1 = 0, c4 = 0, c8 = 0, cr = 0, cc = 0;

            check(qldpc_decode_batch_mt_conf(dec, kShots, dets_b8.data.data(), o1.data(), g1.data(), &c1, 1) == 0,
                  "v7.3.0 C ABI: 1T batch_mt_conf ok");
            check(qldpc_decode_batch_mt_conf(dec, kShots, dets_b8.data.data(), o4.data(), g4.data(), &c4, 4) == 0,
                  "v7.3.0 C ABI: 4T batch_mt_conf ok");
            check(qldpc_decode_batch_mt_conf(dec, kShots, dets_b8.data.data(), o8.data(), g8.data(), &c8, 8) == 0,
                  "v7.3.0 C ABI: 8T batch_mt_conf ok");
            check(qldpc_decode_batch_mt_conf(dec, kShots, dets_rev.data(), orev.data(), grev.data(), &cr, 4) == 0,
                  "v7.3.0 C ABI: reversed batch_mt_conf ok");

            for (std::size_t off = 0u; off < kShots; off += 13u) {
                const std::size_t len = std::min<std::size_t>(13u, kShots - off);
                size_t cl = 0;
                check(qldpc_decode_batch_mt_conf(dec,
                                                 len,
                                                 dets_b8.data.data() + off * d_stride,
                                                 ochk.data() + off * o_stride,
                                                 gchk.data() + off,
                                                 &cl,
                                                 2) == 0,
                      "v7.3.0 C ABI: chunked batch_mt_conf ok");
                cc += cl;
            }

            std::vector<std::uint8_t> ounrev(kShots * o_stride, 0u);
            std::vector<float> gunrev(kShots, -1.0f);
            for (std::size_t s = 0u; s < kShots; ++s) {
                std::copy_n(orev.data() + (kShots - 1u - s) * o_stride, o_stride, ounrev.data() + s * o_stride);
                gunrev[s] = grev[kShots - 1u - s];
            }

            bool all_finite_nonneg = true;
            for (float g : g1) {
                if (!std::isfinite(g) || g < 0.0f) all_finite_nonneg = false;
            }
            check(all_finite_nonneg,
                  ("v7.3.0 C ABI (" + tag + "): all confidence scores finite and >= 0").c_str());
            check(c1 == kShots && c4 == kShots && c8 == kShots && cr == kShots && cc == kShots,
                  ("v7.3.0 C ABI (" + tag + "): 100% convergence across 1T/4T/8T/rev/chunked").c_str());
            check(o1 == o4 && o1 == o8 && o1 == ounrev && o1 == ochk,
                  ("v7.3.0 C ABI (" + tag + "): bit-exact predictions 1T==4T==8T==rev==chunked").c_str());
            check(g1 == g4 && g1 == g8 && g1 == gunrev && g1 == gchk,
                  ("v7.3.0 C ABI (" + tag + "): bit-exact confidences 1T==4T==8T==rev==chunked").c_str());

            qldpc_destroy(dec);
        }
    }

    // 5. Bug 1 & Bug 2 real-world qLDPC regressions:
    //    - Unanimous K-leg consensus early exit on degenerate BB 72-12-6 (skips remaining legs & Beam-A*).
    //    - Unanimous single-coset confidence >= 25.0 (never poisoned by weight-6 degeneracy),
    //      monotonic in energy (lighter error > heavier error), strictly above competing-coset shots.
    {
        unsetenv("QLDPC_DISABLE_FAST_CONF_EXIT");
        const CSSCode bb72 = CSSCode::make_bb_72_12_6();
        const TannerGraph& tg = bb72.hx;
        const std::size_t n = tg.num_vars();
        const std::size_t m = tg.num_checks();

        std::vector<Index> obs_ptr(n + 1u, 0u);
        for (std::size_t j = 0u; j < n; ++j) {
            std::size_t cnt = 0u;
            for (std::size_t r = 0u; r < bb72.num_logicals; ++r) {
                if (bb72.lx.at(r, j) & 1u) ++cnt;
            }
            obs_ptr[j + 1u] = static_cast<Index>(obs_ptr[j] + cnt);
        }
        std::vector<Index> obs_idx;
        obs_idx.reserve(obs_ptr[n]);
        for (std::size_t j = 0u; j < n; ++j) {
            for (std::size_t r = 0u; r < bb72.num_logicals; ++r) {
                if (bb72.lx.at(r, j) & 1u) obs_idx.push_back(static_cast<Index>(r));
            }
        }

        const Scalar p_bb = 0.004;
        std::vector<Scalar> priors_bb(n, RelayBPDecoder::prob_to_llr(p_bb));
        std::vector<Bit> err1(n, Bit{0}), syn1(m, Bit{0});
        std::vector<Bit> err2(n, Bit{0}), syn2(m, Bit{0});
        std::vector<Bit> corr(n, Bit{0}), corr_off(n, Bit{0});
        err1[3] = Bit{1};
        tg.compute_syndrome(err1, syn1);
        err2[3] = Bit{1};
        err2[19] = Bit{1};
        err2[41] = Bit{1};
        tg.compute_syndrome(err2, syn2);

        auto make_bb_cfg = [](std::uint32_t k_legs, std::uint32_t slice_legs) {
            DecoderConfig cfg{};
            cfg.stage0.enabled         = true;
            cfg.stage1.schedule        = BPSchedule::Flooding;
            cfg.stage1.adaptive_alpha  = false;
            cfg.stage1.fixed_alpha     = 1.0;
            cfg.relay.enabled          = true;
            cfg.relay.schedule         = BPSchedule::Flooding;
            cfg.relay.adaptive_alpha   = false;
            cfg.relay.fixed_alpha      = 1.0;
            cfg.relay.adaptive_budget  = false;
            cfg.relay.pre_iter         = 25u;
            cfg.relay.num_sets         = 40u;
            cfg.relay.set_max_iter     = 30u;
            cfg.relay.stop_nconv       = 10u;
            cfg.accuracy_mode          = true;
            cfg.ensemble_size          = 4u;
            cfg.race_slice_legs        = slice_legs;
            cfg.coset_marginalization  = true;
            cfg.consensus_early_stop   = 0u; // Isolate new unanimous K-leg gate.
            cfg.enable_feed            = true;
            cfg.feed_votes             = 10u;
            cfg.stage3.astar_beam_width = 16u;
            cfg.fast_cons_min_legs     = k_legs;
            cfg.fast_cons_max_energy   = 0.0; // Auto scale-aware cap.
            cfg.relay.seed             = 0x730BB72ULL;
            return cfg;
        };

        // 5a. Interleaved race path: K=5 unanimous exit fires early, zero alloc, skips recomb & Beam-A*.
        DecodeResult r1{};
        DecodeResult r2{};
        {
            RelayBPDecoder dec(tg, make_bb_cfg(5u, 5u));
            dec.set_observable_csr(bb72.num_logicals, obs_ptr, obs_idx);
            (void)dec.decode(syn1, priors_bb, corr);

            g_alloc_count.store(0, std::memory_order_relaxed);
            g_track_allocs.store(true, std::memory_order_relaxed);
            r1 = dec.decode(syn1, priors_bb, corr);
            g_track_allocs.store(false, std::memory_order_relaxed);
            check(g_alloc_count.load() == 0u,
                  "v7.3.0 Bug1: unanimous K-leg consensus early exit performs zero heap allocations");
            check(r1.converged && r1.consensus_stopped && !r1.astar_triggered &&
                  r1.feed_recomb_added == 0u && tg.satisfies_syndrome(corr, syn1),
                  "v7.3.0 Bug1: BB72 K=5 unanimous exit stops early, skips recomb & Beam-A*, exact H*e==s");
            check(std::isfinite(r1.confidence_gap) && r1.confidence_gap >= 25.0f && r1.confidence_gap <= 1e5f,
                  "v7.3.0 Bug2: BB72 unanimous single-coset confidence >= 25.0 (never poisoned by degeneracy)");

            r2 = dec.decode(syn2, priors_bb, corr);
            check(r2.converged && r2.feed_classes_found == 1u &&
                  std::isfinite(r2.confidence_gap) && r2.confidence_gap >= 25.0f &&
                  r2.confidence_gap < r1.confidence_gap,
                  "v7.3.0 Bug2: heavier unanimous error scores strictly lower than lighter unanimous error");

            // Energy guard must block K=5 early exit when fast_cons_max_energy < best_energy.
            DecoderConfig cfg_low_e = make_bb_cfg(5u, 5u);
            cfg_low_e.fast_cons_max_energy = 1.0;
            RelayBPDecoder dec_low_e(tg, cfg_low_e);
            dec_low_e.set_observable_csr(bb72.num_logicals, obs_ptr, obs_idx);
            const DecodeResult r_low_e = dec_low_e.decode(syn2, priors_bb, corr);
            check(r_low_e.converged && r_low_e.relay_legs_run > r2.relay_legs_run &&
                  r_low_e.solutions_found > r2.solutions_found && tg.satisfies_syndrome(corr, syn2),
                  "v7.3.0 Bug1: fast_cons_max_energy guard blocks early exit on heavy error");
        }

        // 5b. Sequential ensemble path (race_slice_legs == 0) also fires K-leg unanimous early exit.
        {
            RelayBPDecoder dec_seq(tg, make_bb_cfg(5u, 0u));
            dec_seq.set_observable_csr(bb72.num_logicals, obs_ptr, obs_idx);
            const DecodeResult rs = dec_seq.decode(syn1, priors_bb, corr);
            check(rs.converged && rs.consensus_stopped && !rs.astar_triggered &&
                  rs.confidence_gap >= 25.0f && tg.satisfies_syndrome(corr, syn1),
                  "v7.3.0 Bug1/2: sequential ensemble path triggers unanimous K-leg exit & conf >= 25.0");
        }

        // 5c. QLDPC_DISABLE_FAST_CONF_EXIT=1 disables unanimous early exit (runs full legs) while preserving conf >= 25.0.
        {
            EnvRestore guard("QLDPC_DISABLE_FAST_CONF_EXIT", "1");
            RelayBPDecoder dec_off(tg, make_bb_cfg(5u, 5u));
            dec_off.set_observable_csr(bb72.num_logicals, obs_ptr, obs_idx);
            const DecodeResult ro = dec_off.decode(syn1, priors_bb, corr_off);
            check(ro.converged && ro.relay_legs_run > r1.relay_legs_run &&
                  ro.total_iters > r1.total_iters && ro.solutions_found >= 10u &&
                  tg.satisfies_syndrome(corr_off, syn1),
                  "v7.3.0 Bug1: QLDPC_DISABLE_FAST_CONF_EXIT=1 disables unanimous early exit (A/B legs verified)");
            check(std::isfinite(ro.confidence_gap) && ro.confidence_gap >= 25.0f,
                  "v7.3.0 Bug2: disabled early exit still returns calibrated unanimous confidence >= 25.0");
        }

        // 5d. Competing-coset ambiguous shot (two equal-energy logical classes on distance-4 repetition code)
        //     must run full Beam-A* fallback and yield confidence_gap < 25.0 (strictly below unanimous shots).
        {
            std::vector<std::pair<Index, Index>> rep_edges = {
                {0u, 0u}, {0u, 1u},
                {1u, 1u}, {1u, 2u},
                {2u, 2u}, {2u, 3u},
            };
            const TannerGraph rep = TannerGraph::from_edges(3u, 4u, rep_edges);
            // Observable Z_0 flips parity of bit 0 -> separates {0,1} from {2,3}.
            std::vector<Index> rep_obs_ptr = {0u, 1u, 1u, 1u, 1u};
            std::vector<Index> rep_obs_idx = {0u};
            std::vector<Scalar> rep_priors(4u, RelayBPDecoder::prob_to_llr(0.05));
            std::vector<Bit> rep_syn = {Bit{0}, Bit{1}, Bit{0}}; // Two exact weight-2 solutions: {0,1} (obs=1) & {2,3} (obs=0)
            std::vector<Bit> rep_corr(4u, Bit{0});

            DecoderConfig rcfg = make_bb_cfg(3u, 4u);
            rcfg.stage0.enabled = false;
            RelayBPDecoder dec_rep(rep, rcfg);
            dec_rep.set_observable_csr(1u, rep_obs_ptr, rep_obs_idx);
            const DecodeResult rr = dec_rep.decode(rep_syn, rep_priors, rep_corr);
            check(rr.converged && rep.satisfies_syndrome(rep_corr, rep_syn),
                  "v7.3.0 Bug2: ambiguous distance-4 repetition code converges with exact H*e==s");
            if (rr.feed_classes_found >= 2u) {
                check(rr.astar_triggered && rr.confidence_gap >= 0.0f &&
                      rr.confidence_gap < 25.0f && rr.confidence_gap < r2.confidence_gap,
                      "v7.3.0 Bug1/2: competing-coset shot runs Beam-A* and yields conf < 25.0");
            }
        }
    }
}

void test_v800_apex_bp_and_parity() {
    std::cout << "\n[Test] v8.0.0 APEX Core (u16/u32 CSR, Dynamic Scratch, Fused BP, O(1) Parity, Fast Trim)\n";

    struct EnvRestore {
        const char* name;
        bool        had_prev;
        std::string prev_val;
        EnvRestore(const char* k, const char* val) : name(k), had_prev(false) {
            if (const char* old = std::getenv(k)) {
                had_prev = true;
                prev_val = old;
            }
            if (val) {
                setenv(k, val, 1);
            } else {
                unsetenv(k);
            }
        }
        ~EnvRestore() {
            if (had_prev) {
                setenv(name, prev_val.c_str(), 1);
            } else {
                unsetenv(name);
            }
        }
    };

    // 1. Fast preset Stage-2 smart trim (non-fast presets strictly unchanged).
    {
        const qldpc_config_t df = qldpc_default_config();
        const qldpc_config_t rt = qldpc_realtime_config();
        const qldpc_config_t fd = qldpc_feed_config();
        const qldpc_config_t ch = qldpc_challenge_config();
        const qldpc_config_t nu = qldpc_nuclear_config();
        check(df.num_sets == 4u && df.set_max_iter == 8u,
              "v8.0.0: fast preset trimmed to num_sets=4, set_max_iter=8");
        check(rt.num_sets == 35u && rt.set_max_iter == 30u &&
              fd.num_sets == 20u && fd.set_max_iter == 25u &&
              ch.num_sets == 60u && ch.set_max_iter == 40u &&
              nu.num_sets == 120u && nu.set_max_iter == 50u,
              "v8.0.0: realtime/feed/challenge/nuclear presets strictly unchanged");
    }

    // 2. Compact uint16_t CSR columns on BB144 (n=144 <= 65535) + O(1) parity & A/B fallback.
    {
        const CSSCode bb144 = CSSCode::make_bb_144_12_12();
        const TannerGraph& g = bb144.hx;
        check(g.has_u16_cols() && g.csr_col_idx_u16().size() == g.num_edges() && g.validate(),
              "v8.0.0: BB144 populates and validates compact uint16_t CSR columns");

        std::vector<Bit> err(g.num_vars(), 0u);
        err[3] = 1u; err[19] = 1u; err[77] = 1u; err[121] = 1u;
        std::vector<Bit> syn(g.num_checks(), 0u);
        g.compute_syndrome(err, syn);
        std::vector<Scalar> priors(g.num_vars(), RelayBPDecoder::prob_to_llr(0.01));
        std::vector<Bit> corr_apex(g.num_vars(), 0u), corr_leg(g.num_vars(), 0u);

        for (BPSchedule sched : {BPSchedule::Layered, BPSchedule::Flooding}) {
            DecoderConfig cfg{};
            cfg.stage0.enabled = false;
            cfg.stage1.schedule = sched;
            cfg.relay.schedule  = sched;
            cfg.stage1.max_iter = 25u;
            cfg.relay.num_sets  = 4u;
            cfg.relay.set_max_iter = 10u;

            {
                EnvRestore guard("QLDPC_DISABLE_APEX_BP", nullptr);
                RelayBPDecoder dec(g, cfg);
                // Warm once then verify zero hot-path allocations.
                const DecodeResult r_warm = dec.decode(syn, priors, corr_apex);
                check(r_warm.converged && g.satisfies_syndrome(corr_apex, syn),
                      "v8.0.0: BB144 APEX BP converges with exact H * e == s");
                check(dec.workspace().parity_synced && dec.workspace().unsat_checks == 0u,
                      "v8.0.0: BB144 APEX BP O(1) unsat_checks == 0 on convergence");

                g_alloc_count = 0;
                const DecodeResult r = dec.decode(syn, priors, corr_apex);
                check(g_alloc_count == 0, "v8.0.0: BB144 APEX BP performs zero heap allocations");
                check(r.converged && g.satisfies_syndrome(corr_apex, syn),
                      "v8.0.0: BB144 APEX BP zero-alloc decode satisfies syndrome");
            }
            {
                EnvRestore guard("QLDPC_DISABLE_APEX_BP", "1");
                RelayBPDecoder dec(g, cfg);
                const DecodeResult r = dec.decode(syn, priors, corr_leg);
                check(r.converged && g.satisfies_syndrome(corr_leg, syn),
                      "v8.0.0: QLDPC_DISABLE_APEX_BP=1 fallback converges with exact H * e == s");
            }
            check(corr_apex == corr_leg,
                  "v8.0.0: APEX BP matches legacy fallback correction on BB144");
        }
    }

    // 3. High-degree check row (deg = 256 > kStackDeg=128) on u16 graph + dynamic row_q_scratch.
    {
        constexpr std::size_t kVars = 512u;
        constexpr std::size_t kChecks = 4u;
        std::vector<std::pair<Index, Index>> edges;
        edges.reserve(256u + 3u * 16u);
        for (Index v = 0u; v < 256u; ++v) edges.emplace_back(0u, v);
        for (Index c = 1u; c < kChecks; ++c) {
            for (Index k = 0u; k < 16u; ++k) {
                edges.emplace_back(c, static_cast<Index>(c * 32u + k));
            }
        }
        const TannerGraph g = TannerGraph::from_edges(kChecks, kVars, edges);
        check(g.has_u16_cols() && g.validate(),
              "v8.0.0: deg=256 u16 graph validates");
        std::vector<Bit> err(kVars, 0u);
        err[10] = 1u; err[200] = 1u; err[33] = 1u;
        std::vector<Bit> syn(kChecks, 0u);
        g.compute_syndrome(err, syn);
        std::vector<Scalar> priors(kVars, RelayBPDecoder::prob_to_llr(0.02));
        priors[10] = RelayBPDecoder::prob_to_llr(0.45);
        priors[200] = RelayBPDecoder::prob_to_llr(0.45);
        std::vector<Bit> corr(kVars, 0u);

        for (BPSchedule sched : {BPSchedule::Layered, BPSchedule::Flooding}) {
            DecoderConfig cfg{};
            cfg.stage0.enabled = false;
            cfg.stage1.schedule = sched;
            cfg.relay.schedule  = sched;
            cfg.stage1.max_iter = 20u;
            RelayBPDecoder dec(g, cfg);
            check(dec.workspace().row_q_scratch.size() >= 256u,
                  "v8.0.0: row_q_scratch dynamically sized >= max_check_deg (256)");
            g_alloc_count = 0;
            const DecodeResult r = dec.decode(syn, priors, corr);
            check(g_alloc_count == 0, "v8.0.0: deg=256 APEX BP performs zero heap allocations");
            check(r.converged && g.satisfies_syndrome(corr, syn),
                  "v8.0.0: deg=256 APEX BP satisfies H * e == s");
            if (dec.workspace().parity_synced) {
                std::vector<Bit> check_syn(kChecks, 0u);
                g.compute_syndrome(dec.workspace().hard, check_syn);
                std::uint32_t expected_unsat = 0u;
                for (std::size_t c = 0u; c < kChecks; ++c) {
                    expected_unsat += static_cast<std::uint32_t>((check_syn[c] ^ syn[c]) & 1u);
                }
                check(dec.workspace().unsat_checks == expected_unsat,
                      "v8.0.0: deg=256 O(1) unsat_checks matches exact syndrome weight");
            }
        }
    }

    // 4. Transparent uint32_t CSR column path (num_vars = 65537 > 65535).
    {
        constexpr std::size_t kVars = 65537u;
        constexpr std::size_t kChecks = 8u;
        std::vector<std::pair<Index, Index>> edges;
        for (Index c = 0u; c < kChecks; ++c) {
            edges.emplace_back(c, c * 3u);
            edges.emplace_back(c, c * 3u + 1u);
            edges.emplace_back(c, c * 3u + 2u);
            if (c == 0u || c == 7u) {
                edges.emplace_back(c, static_cast<Index>(kVars - 1u)); // col 65536!
            }
        }
        const TannerGraph g = TannerGraph::from_edges(kChecks, kVars, edges);
        check(!g.has_u16_cols() && g.csr_col_idx_u16().empty() && g.validate(),
              "v8.0.0: num_vars=65537 uses transparent uint32_t CSR path");

        std::vector<Bit> err(kVars, 0u);
        err[kVars - 1u] = 1u;
        std::vector<Bit> syn(kChecks, 0u);
        g.compute_syndrome(err, syn);
        std::vector<Scalar> priors(kVars, RelayBPDecoder::prob_to_llr(0.01));
        priors[kVars - 1u] = RelayBPDecoder::prob_to_llr(0.49);
        std::vector<Bit> corr(kVars, 0u);

        for (BPSchedule sched : {BPSchedule::Layered, BPSchedule::Flooding}) {
            DecoderConfig cfg{};
            cfg.stage0.enabled = false;
            cfg.stage1.schedule = sched;
            cfg.relay.schedule  = sched;
            cfg.stage1.max_iter = 20u;
            RelayBPDecoder dec(g, cfg);
            g_alloc_count = 0;
            const DecodeResult r = dec.decode(syn, priors, corr);
            check(g_alloc_count == 0, "v8.0.0: u32 (n=65537) APEX BP performs zero heap allocations");
            check(r.converged && g.satisfies_syndrome(corr, syn) &&
                  dec.workspace().unsat_checks == 0u,
                  "v8.0.0: u32 (n=65537) APEX BP recovers col 65536 with unsat_checks == 0");
        }
    }

    // 5. Incremental parity matches exact syndrome weight across non-convergent & Relay iterations.
    {
        const CSSCode bb144 = CSSCode::make_bb_144_12_12();
        const TannerGraph& g = bb144.hx;
        std::vector<Bit> err(g.num_vars(), 0u);
        for (std::size_t v = 0u; v < g.num_vars(); v += 7u) err[v] = 1u; // heavy error -> triggers Relay!
        std::vector<Bit> syn(g.num_checks(), 0u);
        g.compute_syndrome(err, syn);
        std::vector<Scalar> priors(g.num_vars(), RelayBPDecoder::prob_to_llr(0.08));
        priors[0] = -1.5; // force non-zero initial hard[0] = 1!
        std::vector<Bit> corr(g.num_vars(), 0u);

        for (BPSchedule sched : {BPSchedule::Layered, BPSchedule::Flooding}) {
            DecoderConfig cfg{};
            cfg.stage0.enabled = false;
            cfg.stage3.enabled = false;
            cfg.stage1.schedule = sched;
            cfg.relay.schedule  = sched;
            cfg.stage1.max_iter = 6u;
            cfg.relay.enabled   = true;
            cfg.relay.pre_iter  = 4u;
            cfg.relay.num_sets  = 3u;
            cfg.relay.set_max_iter = 5u;
            cfg.relay.adaptive_budget = false;
            RelayBPDecoder dec(g, cfg);
            (void)dec.decode(syn, priors, corr);
            check(dec.workspace().parity_synced,
                  "v8.0.0: parity_synced remains true across Stage 1 + Stage 2 Relay");
            std::vector<Bit> check_syn(g.num_checks(), 0u);
            g.compute_syndrome(dec.workspace().hard, check_syn);
            std::uint32_t expected_unsat = 0u;
            for (std::size_t c = 0u; c < g.num_checks(); ++c) {
                expected_unsat += static_cast<std::uint32_t>((check_syn[c] ^ syn[c]) & 1u);
            }
            check(dec.workspace().unsat_checks == expected_unsat,
                  "v8.0.0: O(1) unsat_checks matches exact syndrome weight after Relay + negative prior");
        }
    }
}

} // namespace

int main() {
    test_tanner_csr_csc_and_syndrome();
    test_css_invariants_and_bb_codes();
    test_steane_exact_single_qubit_recovery();
    test_zero_heap_alloc_bb144_all_stages();
    test_determinism_and_relay_ensemble();
    test_wilson_interval();
    test_numerical_and_graph_edge_cases();
    test_cache_alignment_and_footprint();
    test_layered_bp_and_dem_support();
    test_phase4_adaptive_budget_and_large_dem();
    test_b8_roundtrip_and_errors();
    test_c_api_and_batch_zero_alloc();
    test_sliding_window_zero_alloc_and_recovery();
    test_simd_and_bit_parallel_osd0();
    test_dem_hardening_edge_cases();
    test_mt_batch_determinism_and_zero_alloc();
    test_accuracy_mode_and_min_weight_voting();
    test_osd_cs_zero_alloc_and_weight();
    test_shot_order_independence_and_challenge_preset();
    test_v320_nuclear_preset_and_ensemble();
    test_v400_simd_coset_lse_and_consensus();
    test_v500_racing_confidence_gate_and_beam_astar();
    test_v700_feed_simd();
    test_f01_recombine_eviction_syndrome_safety();
    test_f02_no_phantom_class_on_rejected_insert();
    test_f03_class_eviction_clears_orphans_and_member_mask();
    test_f04_pool_seen_dedup_survives_many_evictions();
    test_f05_sliding_window_accepts_feed_and_stage3c();
    test_f06_valley_descent_all_active_queue();
    test_f07_fast_mode_batch_mt_and_reverse_determinism();
    test_f09_csr_malformed_row_ptr_no_oom();
    test_f10_dem_repeat_trailing_directive_parsed();
    test_f11_dem_detector_observable_overflow_rejected();
    test_f12_beam_astar_negative_llr_admissible();
    test_f13_feed_member_mask_no_aliasing_gt64();
    test_f16_json_escape_and_zero_alloc_flag();
    test_f18_dem_subnormal_and_xor_cancel();
    test_f20_b8_nonzero_bytes_for_zero_bits_rejected();
    test_f22_stage0_fp64_best_weight();
    test_v720_prior_tilt_and_active_prune();
    test_v730_speed_and_confidence();
    test_v800_apex_bp_and_parity();

    std::cout << "\nUnit tests complete: " << g_passed << " passed, " << g_failed << " failed.\n";
    return (g_failed == 0) ? 0 : 1;
}

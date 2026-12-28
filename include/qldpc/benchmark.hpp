#pragma once

#include "qldpc/css_code.hpp"
#include "qldpc/dem_loader.hpp"
#include "qldpc/types.hpp"

#include <cstddef>
#include <cstdint>
#include <ostream>
#include <vector>

namespace qldpc {

struct BenchmarkOptions {
    std::string   label             = "";
    std::size_t   shots             = 20000;
    std::size_t   target_errors     = 0;        // 0 = disabled; >0 stops when logical_errors >= target_errors
    std::size_t   warmup_shots      = 300;
    double        error_rate_p      = 0.03;
    NoiseModel    noise_model       = NoiseModel::IndependentZ;
    std::uint64_t seed              = 0xC0DEC0FE12345678ULL;
    DecoderConfig decoder{};
};

// Runs single-threaded benchmark (either Independent Z on Hx or full Code-Capacity
// Depolarizing on both Hx & Hz) using std::chrono::steady_clock per-shot timing.
BenchmarkReport run_benchmark(const CSSCode& code, const BenchmarkOptions& opts);

// Runs single-threaded benchmark on a Stim Detector Error Model (.dem) with exact
// non-uniform per-mechanism error probabilities p_j and LLRs log((1-p_j)/p_j).
BenchmarkReport run_dem_benchmark(const StimDEM& dem, const BenchmarkOptions& opts);

// Runs the 4-stage ablation matrix (S1 only, S0+S1, S0+S1+S2, S0+S1+S2+S3)
// across identical seeded syndromes for the provided error rate p.
std::vector<BenchmarkReport> run_ablation(const CSSCode& code,
                                          double p,
                                          std::size_t max_shots,
                                          std::size_t target_errors,
                                          std::uint64_t seed,
                                          const DecoderConfig& base_cfg);

void print_benchmark_report(const BenchmarkReport& report, std::ostream& out);
void print_benchmark_json(const BenchmarkReport& report, std::ostream& out);
void print_ablation_table(const std::vector<BenchmarkReport>& reports, std::ostream& out);
void print_ablation_json(const std::vector<BenchmarkReport>& reports, std::ostream& out);

} // namespace qldpc

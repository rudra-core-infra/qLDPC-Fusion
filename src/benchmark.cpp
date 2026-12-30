#include "qldpc/benchmark.hpp"

#include "qldpc/decoder.hpp"
#include "qldpc/rng.hpp"
#include "qldpc/stats.hpp"

#include <chrono>
#include <iomanip>
#include <vector>

namespace qldpc {

namespace {

inline int stage_severity_rank(DecodeStage s) noexcept {
    switch (s) {
        case DecodeStage::Stage0:  return 1;
        case DecodeStage::Stage1:  return 2;
        case DecodeStage::Stage2:  return 3;
        case DecodeStage::Stage3a: return 4;
        case DecodeStage::Stage3b: return 5;
        case DecodeStage::Stage3c: return 6;
        case DecodeStage::FEED:    return 7;
        case DecodeStage::None:    return 8;
    }
    return 8;
}

inline DecodeStage worst_stage(DecodeStage a, DecodeStage b) noexcept {
    if (a == DecodeStage::None || b == DecodeStage::None) return DecodeStage::None;
    return (stage_severity_rank(a) >= stage_severity_rank(b)) ? a : b;
}

std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8u);
    static constexpr char kHex[] = "0123456789abcdef";
    for (unsigned char ch : s) {
        switch (ch) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b";  break;
            case '\f': out += "\\f";  break;
            case '\n': out += "\\n";  break;
            case '\r': out += "\\r";  break;
            case '\t': out += "\\t";  break;
            default:
                if (ch < 0x20u) {
                    out += "\\u00";
                    out.push_back(kHex[(ch >> 4u) & 0x0Fu]);
                    out.push_back(kHex[ch & 0x0Fu]);
                } else {
                    out.push_back(static_cast<char>(ch));
                }
                break;
        }
    }
    return out;
}

void attach_obs_matrix(RelayBPDecoder& dec, const BinaryMatrix& mat) {
    if (mat.rows == 0u || mat.cols == 0u) return;
    std::vector<Index> ptr(mat.cols + 1u, 0u);
    for (std::size_t j = 0; j < mat.cols; ++j) {
        Index cnt = 0u;
        for (std::size_t r = 0; r < mat.rows; ++r) {
            if (mat.at(r, j) & 1u) ++cnt;
        }
        ptr[j + 1u] = ptr[j] + cnt;
    }
    std::vector<Index> idx;
    idx.reserve(ptr[mat.cols]);
    for (std::size_t j = 0; j < mat.cols; ++j) {
        for (std::size_t r = 0; r < mat.rows; ++r) {
            if (mat.at(r, j) & 1u) idx.push_back(static_cast<Index>(r));
        }
    }
    dec.set_observable_csr(mat.rows, ptr, idx);
}

} // namespace

BenchmarkReport run_benchmark(const CSSCode& code, const BenchmarkOptions& opts) {
    using Clock = std::chrono::steady_clock;

    const std::size_t n  = code.num_qubits;
    const std::size_t mx = code.hx.num_checks();
    const std::size_t mz = code.hz.num_checks();
    const bool depol = (opts.noise_model == NoiseModel::Depolarizing);

    DecoderConfig dec_cfg = opts.decoder;
    SplitMix64 seeder(opts.seed ^ 0xA5A5A5A55A5A5A5AULL);
    dec_cfg.relay.seed = seeder.next();

    RelayBPDecoder dec_z(code.hx, dec_cfg);
    attach_obs_matrix(dec_z, code.lx);
    dec_cfg.relay.seed = seeder.next();
    RelayBPDecoder dec_x(code.hz, dec_cfg);
    attach_obs_matrix(dec_x, code.lz);

    Xoshiro256StarStar noise_rng(seeder.next());

    const double p_marginal = depol ? (2.0 * opts.error_rate_p / 3.0) : opts.error_rate_p;
    const Scalar prior_llr = RelayBPDecoder::prob_to_llr(p_marginal, dec_cfg.stage1.llr_clip);
    std::vector<Scalar> priors(n, prior_llr);

    std::vector<Bit> err_z(n, 0), err_x(n, 0);
    std::vector<Bit> syn_x(mx, 0), syn_z(mz, 0);
    std::vector<Bit> corr_z(n, 0), corr_x(n, 0);
    std::vector<Bit> res_z(n, 0), res_x(n, 0);

    auto sample_shot = [&]() noexcept {
        if (depol) {
            const double p = opts.error_rate_p;
            const double p1 = p / 3.0;
            const double p2 = 2.0 * p / 3.0;
            for (std::size_t q = 0; q < n; ++q) {
                const double u = noise_rng.next_uniform01();
                if (u < p1) {
                    err_x[q] = 1u; err_z[q] = 0u; // X
                } else if (u < p2) {
                    err_x[q] = 0u; err_z[q] = 1u; // Z
                } else if (u < p) {
                    err_x[q] = 1u; err_z[q] = 1u; // Y
                } else {
                    err_x[q] = 0u; err_z[q] = 0u; // I
                }
            }
            code.hx.compute_syndrome(err_z, syn_x);
            code.hz.compute_syndrome(err_x, syn_z);
        } else {
            for (std::size_t q = 0; q < n; ++q) {
                err_z[q] = (noise_rng.next_uniform01() < opts.error_rate_p) ? 1u : 0u;
            }
            code.hx.compute_syndrome(err_z, syn_x);
        }
    };

    for (std::size_t w = 0; w < opts.warmup_shots; ++w) {
        sample_shot();
        (void)dec_z.decode(syn_x, priors, corr_z);
        if (depol) (void)dec_x.decode(syn_z, priors, corr_x);
    }

    // Re-seed noise RNG identically after warmup so ablations see the exact same shot sequence.
    SplitMix64 shot_seeder(opts.seed ^ 0x517CC1B727220A95ULL);
    dec_z.reseed(shot_seeder.next());
    dec_x.reseed(shot_seeder.next());
    noise_rng.reseed(shot_seeder.next());

    std::vector<double> latencies_us;
    latencies_us.reserve(opts.shots);

    std::size_t shots_run       = 0;
    std::size_t converged_shots = 0;
    std::size_t s0_hits = 0, s1_hits = 0, s2_hits = 0, s3a_hits = 0, s3b_hits = 0;
    std::size_t failed_shots    = 0;
    std::size_t logical_errors  = 0;
    std::uint64_t total_iters   = 0;
    std::uint64_t total_flips   = 0;
    std::uint64_t total_clusters = 0;
    std::uint64_t osd_calls     = 0;

    for (std::size_t s = 0; s < opts.shots; ++s) {
        sample_shot();

        const auto t0 = Clock::now();
        const DecodeResult rz = dec_z.decode(syn_x, priors, corr_z);
        DecodeResult rx{};
        bool frame_ok = rz.converged;
        DecodeStage stage_used = rz.stage;

        if (depol) {
            rx = dec_x.decode(syn_z, priors, corr_x);
            frame_ok = rz.converged && rx.converged;
            stage_used = worst_stage(rz.stage, rx.stage);
        }
        const auto t1 = Clock::now();

        latencies_us.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
        ++shots_run;

        total_iters += rz.total_iters + (depol ? rx.total_iters : 0u);
        total_flips += rz.total_flips + (depol ? rx.total_flips : 0u);
        if (rz.osd_clusters > 0) { total_clusters += rz.osd_clusters; ++osd_calls; }
        if (depol && rx.osd_clusters > 0) { total_clusters += rx.osd_clusters; ++osd_calls; }

        if (frame_ok) {
            ++converged_shots;
            switch (stage_used) {
                case DecodeStage::Stage0:  ++s0_hits;  break;
                case DecodeStage::Stage1:  ++s1_hits;  break;
                case DecodeStage::Stage2:  ++s2_hits;  break;
                case DecodeStage::Stage3a: ++s3a_hits; break;
                case DecodeStage::Stage3b: ++s3b_hits; break;
                case DecodeStage::Stage3c: ++s3b_hits; break;
                case DecodeStage::FEED: ++s2_hits; break;
                case DecodeStage::None:    break;
            }

            bool log_err = false;
            for (std::size_t q = 0; q < n; ++q) {
                res_z[q] = static_cast<Bit>((err_z[q] ^ corr_z[q]) & 1u);
            }
            if (CSSCode::has_logical_error(res_z, code.lx)) log_err = true;

            if (depol && !log_err) {
                for (std::size_t q = 0; q < n; ++q) {
                    res_x[q] = static_cast<Bit>((err_x[q] ^ corr_x[q]) & 1u);
                }
                if (CSSCode::has_logical_error(res_x, code.lz)) log_err = true;
            }
            if (log_err) ++logical_errors;
        } else {
            ++failed_shots;
            ++logical_errors;
        }

        if (opts.target_errors > 0 && logical_errors >= opts.target_errors) {
            break;
        }
    }

    BenchmarkReport r;
    r.code_name        = code.name;
    r.config_label     = opts.label;
    r.noise_model      = opts.noise_model;
    r.bp_schedule      = opts.decoder.stage1.schedule;
    r.num_qubits       = n;
    r.num_x_checks     = mx;
    r.num_z_checks     = mz;
    r.num_logicals     = code.num_logicals;
    r.shots            = shots_run;
    r.error_rate_p     = opts.error_rate_p;
    r.seed             = opts.seed;
    r.relay_enabled    = opts.decoder.relay.enabled;

    r.converged_shots  = converged_shots;
    r.stage0_hits      = s0_hits;
    r.stage1_hits      = s1_hits;
    r.stage2_hits      = s2_hits;
    r.stage3a_hits     = s3a_hits;
    r.stage3b_hits     = s3b_hits;
    r.failed_shots     = failed_shots;
    r.logical_errors   = logical_errors;

    const double inv = (shots_run > 0) ? (1.0 / static_cast<double>(shots_run)) : 0.0;
    r.convergence_rate  = static_cast<double>(converged_shots) * inv;
    r.stage0_hit_ratio  = static_cast<double>(s0_hits) * inv;
    r.stage1_hit_ratio  = static_cast<double>(s1_hits) * inv;
    r.stage2_hit_ratio  = static_cast<double>(s2_hits) * inv;
    r.stage3a_hit_ratio = static_cast<double>(s3a_hits) * inv;
    r.stage3b_hit_ratio = static_cast<double>(s3b_hits) * inv;
    r.logical_err_rate  = static_cast<double>(logical_errors) * inv;
    r.ler_wilson_95     = wilson_interval(logical_errors, shots_run);
    const MemoryFootprint fp = dec_z.memory_footprint();
    r.hot_working_set_bytes   = fp.hot_working_set_bytes;
    r.total_working_set_bytes = fp.total_working_set_bytes;
    r.hot_cache_tier          = fp.hot_cache_tier;
    r.total_cache_tier        = fp.total_cache_tier;
    r.avg_iters         = static_cast<double>(total_iters) * inv;
    r.avg_osc_flips     = static_cast<double>(total_flips) * inv;
    r.avg_osd_clusters  = (osd_calls > 0) ? (static_cast<double>(total_clusters) / static_cast<double>(osd_calls)) : 0.0;
    r.latency           = summarize_latencies(latencies_us);

    return r;
}

BenchmarkReport run_dem_benchmark(const StimDEM& dem, const BenchmarkOptions& opts) {
    using Clock = std::chrono::steady_clock;

    const std::size_t n_mech = dem.num_mechanisms;
    const std::size_t n_det  = dem.num_detectors;
    const std::size_t n_obs  = dem.num_observables;

    DecoderConfig dec_cfg = opts.decoder;
    SplitMix64 seeder(opts.seed ^ 0xD1E5D1E55A5A5A5AULL);
    dec_cfg.relay.seed = seeder.next();

    RelayBPDecoder dec(dem.h, dec_cfg);
    attach_obs_matrix(dec, dem.l);
    Xoshiro256StarStar noise_rng(seeder.next());

    // Build exact clipped LLRs matching active decoder llr_clip.
    std::vector<Scalar> priors(n_mech);
    double mean_p = 0.0;
    for (std::size_t j = 0; j < n_mech; ++j) {
        priors[j] = RelayBPDecoder::prob_to_llr(dem.error_probs[j], dec_cfg.stage1.llr_clip);
        mean_p += dem.error_probs[j];
    }
    if (n_mech > 0) mean_p /= static_cast<double>(n_mech);

    std::vector<Bit> err(n_mech, 0);
    std::vector<Bit> syn(n_det, 0);
    std::vector<Bit> corr(n_mech, 0);
    std::vector<Bit> res(n_mech, 0);

    auto sample_dem_shot = [&]() noexcept {
        for (std::size_t j = 0; j < n_mech; ++j) {
            err[j] = (noise_rng.next_uniform01() < dem.error_probs[j]) ? 1u : 0u;
        }
        dem.h.compute_syndrome(err, syn);
    };

    for (std::size_t w = 0; w < opts.warmup_shots; ++w) {
        sample_dem_shot();
        (void)dec.decode(syn, priors, corr);
    }

    SplitMix64 shot_seeder(opts.seed ^ 0x517CC1B727220A95ULL);
    dec.reseed(shot_seeder.next());
    noise_rng.reseed(shot_seeder.next());

    std::vector<double> latencies_us;
    latencies_us.reserve(opts.shots);

    std::size_t shots_run       = 0;
    std::size_t converged_shots = 0;
    std::size_t s0_hits = 0, s1_hits = 0, s2_hits = 0, s3a_hits = 0, s3b_hits = 0;
    std::size_t failed_shots    = 0;
    std::size_t logical_errors  = 0;
    std::uint64_t total_iters   = 0;
    std::uint64_t total_flips   = 0;
    std::uint64_t total_clusters = 0;
    std::uint64_t osd_calls     = 0;

    for (std::size_t s = 0; s < opts.shots; ++s) {
        sample_dem_shot();

        const auto t0 = Clock::now();
        const DecodeResult rd = dec.decode(syn, priors, corr);
        const auto t1 = Clock::now();

        latencies_us.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
        ++shots_run;

        total_iters += rd.total_iters;
        total_flips += rd.total_flips;
        if (rd.osd_clusters > 0) { total_clusters += rd.osd_clusters; ++osd_calls; }

        if (rd.converged) {
            ++converged_shots;
            switch (rd.stage) {
                case DecodeStage::Stage0:  ++s0_hits;  break;
                case DecodeStage::Stage1:  ++s1_hits;  break;
                case DecodeStage::Stage2:  ++s2_hits;  break;
                case DecodeStage::Stage3a: ++s3a_hits; break;
                case DecodeStage::Stage3b: ++s3b_hits; break;
                case DecodeStage::Stage3c: ++s3b_hits; break;
                case DecodeStage::FEED: ++s2_hits; break;
                case DecodeStage::None:    break;
            }
            for (std::size_t j = 0; j < n_mech; ++j) {
                res[j] = static_cast<Bit>((err[j] ^ corr[j]) & 1u);
            }
            if (n_obs > 0 && CSSCode::has_logical_error(res, dem.l)) {
                ++logical_errors;
            }
        } else {
            ++failed_shots;
            ++logical_errors;
        }

        if (opts.target_errors > 0 && logical_errors >= opts.target_errors) {
            break;
        }
    }

    BenchmarkReport r;
    r.code_name        = dem.name;
    r.config_label     = opts.label;
    r.noise_model      = NoiseModel::CircuitDEM;
    r.bp_schedule      = opts.decoder.stage1.schedule;
    r.num_qubits       = n_mech;
    r.num_x_checks     = n_det;
    r.num_z_checks     = 0;
    r.num_logicals     = n_obs;
    r.shots            = shots_run;
    r.error_rate_p     = mean_p;
    r.seed             = opts.seed;
    r.relay_enabled    = opts.decoder.relay.enabled;

    r.converged_shots  = converged_shots;
    r.stage0_hits      = s0_hits;
    r.stage1_hits      = s1_hits;
    r.stage2_hits      = s2_hits;
    r.stage3a_hits     = s3a_hits;
    r.stage3b_hits     = s3b_hits;
    r.failed_shots     = failed_shots;
    r.logical_errors   = logical_errors;

    const double inv = (shots_run > 0) ? (1.0 / static_cast<double>(shots_run)) : 0.0;
    r.convergence_rate  = static_cast<double>(converged_shots) * inv;
    r.stage0_hit_ratio  = static_cast<double>(s0_hits) * inv;
    r.stage1_hit_ratio  = static_cast<double>(s1_hits) * inv;
    r.stage2_hit_ratio  = static_cast<double>(s2_hits) * inv;
    r.stage3a_hit_ratio = static_cast<double>(s3a_hits) * inv;
    r.stage3b_hit_ratio = static_cast<double>(s3b_hits) * inv;
    r.logical_err_rate  = static_cast<double>(logical_errors) * inv;
    r.ler_wilson_95     = wilson_interval(logical_errors, shots_run);
    const MemoryFootprint fp = dec.memory_footprint();
    r.hot_working_set_bytes   = fp.hot_working_set_bytes;
    r.total_working_set_bytes = fp.total_working_set_bytes;
    r.hot_cache_tier          = fp.hot_cache_tier;
    r.total_cache_tier        = fp.total_cache_tier;
    r.avg_iters         = static_cast<double>(total_iters) * inv;
    r.avg_osc_flips     = static_cast<double>(total_flips) * inv;
    r.avg_osd_clusters  = (osd_calls > 0) ? (static_cast<double>(total_clusters) / static_cast<double>(osd_calls)) : 0.0;
    r.latency           = summarize_latencies(latencies_us);

    return r;
}

std::vector<BenchmarkReport> run_ablation(const CSSCode& code,
                                          double p,
                                          std::size_t max_shots,
                                          std::size_t target_errors,
                                          std::uint64_t seed,
                                          const DecoderConfig& base_cfg) {
    struct Variant {
        const char* label;
        bool s0;
        bool s2;
        bool s3;
    };
    const Variant variants[] = {
        {"S1 only",               false, false, false},
        {"S0 + S1",               true,  false, false},
        {"S0 + S1 + S2 (Relay)",  true,  true,  false},
        {"S0+S1+S2+S3 (Fusion)",  true,  true,  true},
    };

    std::vector<BenchmarkReport> out;
    out.reserve(4);
    for (const auto& v : variants) {
        BenchmarkOptions opts{};
        opts.label         = v.label;
        opts.shots         = max_shots;
        opts.target_errors = target_errors;
        opts.warmup_shots  = 150;
        opts.error_rate_p  = p;
        opts.noise_model   = NoiseModel::Depolarizing;
        opts.seed          = seed;
        opts.decoder       = base_cfg;
        opts.decoder.stage0.enabled = v.s0;
        opts.decoder.relay.enabled  = v.s2;
        opts.decoder.stage3.enabled = v.s3;
        out.push_back(run_benchmark(code, opts));
    }
    return out;
}

void print_benchmark_report(const BenchmarkReport& r, std::ostream& out) {
    out << std::fixed;
    out << "=================================================================\n";
    out << "qLDPC 4-Stage Fusion Benchmark Report\n";
    out << "=================================================================\n";
    const char* noise_str = (r.noise_model == NoiseModel::Depolarizing) ? "depolarizing"
                          : (r.noise_model == NoiseModel::CircuitDEM)   ? "circuit-DEM (non-uniform)"
                                                                        : "independent-Z";
    const char* sched_str = (r.bp_schedule == BPSchedule::Layered) ? "layered" : "flooding";
    out << "Code              : " << r.code_name
        << " (n=" << r.num_qubits << ", mx/det=" << r.num_x_checks
        << ", mz=" << r.num_z_checks << ", k/obs=" << r.num_logicals << ")\n";
    out << "Noise / Schedule  : " << noise_str
        << " p = " << std::setprecision(5) << r.error_rate_p
        << " | bp = " << sched_str
        << " | seed = 0x" << std::hex << r.seed << std::dec << "\n";
    out << "Shots Decoded     : " << r.shots
        << " | Label: " << (r.config_label.empty() ? (r.relay_enabled ? "relay" : "stage1") : r.config_label) << "\n";
    out << "-----------------------------------------------------------------\n";
    out << "Convergence Rate  : " << std::setprecision(3) << (r.convergence_rate * 100.0)
        << "% (" << r.converged_shots << "/" << r.shots << ")\n";
    out << "Stage Hits (%)    : S0=" << std::setprecision(2) << (r.stage0_hit_ratio * 100.0)
        << "  S1=" << (r.stage1_hit_ratio * 100.0)
        << "  S2=" << (r.stage2_hit_ratio * 100.0)
        << "  S3a=" << (r.stage3a_hit_ratio * 100.0)
        << "  S3b=" << (r.stage3b_hit_ratio * 100.0) << "\n";
    out << "Unconverged       : " << r.failed_shots << "\n";
    out << "Logical Error Rate: " << std::setprecision(6) << r.logical_err_rate
        << "  (" << r.logical_errors << "/" << r.shots << ")\n";
    out << "Wilson 95% CI     : [" << std::setprecision(6)
        << r.ler_wilson_95.lower << ", " << r.ler_wilson_95.upper << "]\n";
    out << "Avg Iterations    : " << std::setprecision(2) << r.avg_iters
        << " | Avg Bit Flips: " << r.avg_osc_flips
        << " | Avg OSD Clusters: " << r.avg_osd_clusters << "\n";
    out << "Working Set       : hot=" << r.hot_working_set_bytes << " B (" << r.hot_cache_tier
        << ") | total=" << r.total_working_set_bytes << " B (" << r.total_cache_tier << ")\n";
    out << "-----------------------------------------------------------------\n";
    out << "Latency (us/shot) : avg=" << std::setprecision(3) << r.latency.avg_us
        << "  min=" << r.latency.min_us
        << "  p50=" << r.latency.p50_us << "\n";
    out << "                    p95=" << r.latency.p95_us
        << "  p99=" << r.latency.p99_us
        << "  p99.9=" << r.latency.p999_us
        << "  max=" << r.latency.max_us << "\n";
    out << "=================================================================\n";
}

void print_ablation_table(const std::vector<BenchmarkReport>& reports, std::ostream& out) {
    if (reports.empty()) return;
    const auto& first = reports.front();
    const char* sched_str = (first.bp_schedule == BPSchedule::Layered) ? "layered" : "flooding";
    out << "\n" << first.code_name << " | depolarizing p=" << std::fixed << std::setprecision(4)
        << first.error_rate_p << " | bp=" << sched_str
        << " | seed=0x" << std::hex << first.seed << std::dec << "\n";
    out << "-------------------------------------------------------------------------------------------------------------------------------------------\n";
    out << std::left << std::setw(22) << "Pipeline"
        << std::right << std::setw(7) << "Shots"
        << std::setw(8) << "Errs"
        << std::setw(10) << "LER"
        << std::setw(21) << "Wilson 95% CI"
        << std::setw(8) << "Conv%"
        << std::setw(26) << "S0/S1/S2/S3a/S3b (%)"
        << std::setw(8) << "avg"
        << std::setw(8) << "p50"
        << std::setw(8) << "p95"
        << std::setw(8) << "p99"
        << std::setw(9) << "p99.9"
        << std::setw(9) << "max(us)" << "\n";
    out << "-------------------------------------------------------------------------------------------------------------------------------------------\n";
    for (const auto& r : reports) {
        std::ostringstream ci, stages;
        ci << std::fixed << std::setprecision(4) << "[" << r.ler_wilson_95.lower << "," << r.ler_wilson_95.upper << "]";
        stages << std::fixed << std::setprecision(1)
               << (r.stage0_hit_ratio * 100.0) << "/"
               << (r.stage1_hit_ratio * 100.0) << "/"
               << (r.stage2_hit_ratio * 100.0) << "/"
               << (r.stage3a_hit_ratio * 100.0) << "/"
               << (r.stage3b_hit_ratio * 100.0);

        out << std::left << std::setw(22) << r.config_label
            << std::right << std::setw(7) << r.shots
            << std::setw(8) << r.logical_errors
            << std::setw(10) << std::fixed << std::setprecision(5) << r.logical_err_rate
            << std::setw(21) << ci.str()
            << std::setw(8) << std::setprecision(2) << (r.convergence_rate * 100.0)
            << std::setw(26) << stages.str()
            << std::setw(8) << std::setprecision(2) << r.latency.avg_us
            << std::setw(8) << r.latency.p50_us
            << std::setw(8) << r.latency.p95_us
            << std::setw(8) << r.latency.p99_us
            << std::setw(9) << r.latency.p999_us
            << std::setw(9) << r.latency.max_us << "\n";
    }
    out << "-------------------------------------------------------------------------------------------------------------------------------------------\n";
}

void print_benchmark_json(const BenchmarkReport& r, std::ostream& out) {
    out << std::fixed << std::setprecision(8);
    const char* noise_json = (r.noise_model == NoiseModel::Depolarizing) ? "depolarizing"
                           : (r.noise_model == NoiseModel::CircuitDEM)   ? "circuit_dem"
                                                                         : "independent_z";
    const char* sched_json = (r.bp_schedule == BPSchedule::Layered) ? "layered" : "flooding";
    out << "{\n"
        << "  \"code_name\": \"" << json_escape(r.code_name) << "\",\n"
        << "  \"config_label\": \"" << json_escape(r.config_label) << "\",\n"
        << "  \"noise_model\": \"" << noise_json << "\",\n"
        << "  \"bp_schedule\": \"" << sched_json << "\",\n"
        << "  \"num_qubits\": " << r.num_qubits << ",\n"
        << "  \"num_x_checks\": " << r.num_x_checks << ",\n"
        << "  \"num_z_checks\": " << r.num_z_checks << ",\n"
        << "  \"num_logicals\": " << r.num_logicals << ",\n"
        << "  \"shots\": " << r.shots << ",\n"
        << "  \"error_rate_p\": " << r.error_rate_p << ",\n"
        << "  \"seed\": " << r.seed << ",\n"
        << "  \"relay_enabled\": " << (r.relay_enabled ? "true" : "false") << ",\n"
        << "  \"converged_shots\": " << r.converged_shots << ",\n"
        << "  \"stage0_hits\": " << r.stage0_hits << ",\n"
        << "  \"stage1_hits\": " << r.stage1_hits << ",\n"
        << "  \"stage2_hits\": " << r.stage2_hits << ",\n"
        << "  \"stage3a_hits\": " << r.stage3a_hits << ",\n"
        << "  \"stage3b_hits\": " << r.stage3b_hits << ",\n"
        << "  \"failed_shots\": " << r.failed_shots << ",\n"
        << "  \"logical_errors\": " << r.logical_errors << ",\n"
        << "  \"convergence_rate\": " << r.convergence_rate << ",\n"
        << "  \"stage0_hit_ratio\": " << r.stage0_hit_ratio << ",\n"
        << "  \"stage1_hit_ratio\": " << r.stage1_hit_ratio << ",\n"
        << "  \"stage2_hit_ratio\": " << r.stage2_hit_ratio << ",\n"
        << "  \"stage3a_hit_ratio\": " << r.stage3a_hit_ratio << ",\n"
        << "  \"stage3b_hit_ratio\": " << r.stage3b_hit_ratio << ",\n"
        << "  \"logical_err_rate\": " << r.logical_err_rate << ",\n"
        << "  \"wilson_95_lower\": " << r.ler_wilson_95.lower << ",\n"
        << "  \"wilson_95_upper\": " << r.ler_wilson_95.upper << ",\n"
        << "  \"avg_iters\": " << r.avg_iters << ",\n"
        << "  \"avg_osc_flips\": " << r.avg_osc_flips << ",\n"
        << "  \"avg_osd_clusters\": " << r.avg_osd_clusters << ",\n"
        << "  \"zero_alloc_verified\": false,\n"
        << "  \"hot_working_set_bytes\": " << r.hot_working_set_bytes << ",\n"
        << "  \"total_working_set_bytes\": " << r.total_working_set_bytes << ",\n"
        << "  \"hot_cache_tier\": \"" << json_escape(r.hot_cache_tier) << "\",\n"
        << "  \"total_cache_tier\": \"" << json_escape(r.total_cache_tier) << "\",\n"
        << "  \"latency_us\": {\n"
        << "    \"avg\": " << r.latency.avg_us << ",\n"
        << "    \"min\": " << r.latency.min_us << ",\n"
        << "    \"p50\": " << r.latency.p50_us << ",\n"
        << "    \"p95\": " << r.latency.p95_us << ",\n"
        << "    \"p99\": " << r.latency.p99_us << ",\n"
        << "    \"p999\": " << r.latency.p999_us << ",\n"
        << "    \"max\": " << r.latency.max_us << "\n"
        << "  }\n"
        << "}\n";
}

void print_ablation_json(const std::vector<BenchmarkReport>& reports, std::ostream& out) {
    out << "[\n";
    for (std::size_t i = 0; i < reports.size(); ++i) {
        print_benchmark_json(reports[i], out);
        if (i + 1 < reports.size()) out << ",\n";
    }
    out << "]\n";
}

} // namespace qldpc

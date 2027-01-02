#pragma once

#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

namespace qldpc {

using Index     = std::uint32_t;
using Bit       = std::uint8_t;
using Scalar    = double;
using MsgScalar = float;   // Cache-optimal 32-bit LLR messages (2x lower L1 traffic vs double)

inline constexpr Scalar kDefaultLLRClip = 25.0;
inline constexpr Index  kInvalidIndex   = std::numeric_limits<Index>::max();

enum class DecodeStage : std::uint8_t {
    None     = 0,
    Stage0   = 1,   // Local syndrome preprocessor (zero syndrome / exact weight-1 lookup)
    Stage1   = 2,   // Adaptive-damped Normalized Min-Sum BP
    Stage2   = 3,   // Relay-BP disordered-memory ensemble (+/- gamma)
    Stage3a  = 4,   // Oscillation-guided bit-flip (BP-SF style)
    Stage3b  = 5,   // Localized Cluster OSD-0 (Ambiguity Clustering / BP-LSD style)
    Stage3c  = 6,   // Zero-Allocation Residual Beam-A* Tail Solver (Tesseract-style hybrid)
    FEED     = 7,   // Free Energy Estimator for Decoding (arXiv:2612.35012)
};

enum class NoiseModel : std::uint8_t {
    IndependentZ = 0, // Phase-1 Z-error channel decoded against Hx
    Depolarizing = 1, // Code-capacity depolarizing (p/3 X, p/3 Y, p/3 Z) decoded on both Hx & Hz
    CircuitDEM   = 2, // Non-uniform circuit-level noise from Stim Detector Error Model (.dem)
};

enum class BPSchedule : std::uint8_t {
    Flooding = 0, // Parallel check-then-variable sweeps
    Layered  = 1, // Row-wise serial check-node posterior updates (~2x faster convergence & lower p99)
};

struct Stage0Config {
    bool   enabled          = true;
    bool   exact_lookup     = true;  // O(1) precomputed exact single-qubit syndrome signature table
    bool   local_llr_hint   = false; // Soft local syndrome-neighbor LLR biasing (ablated independently)
    Scalar hint_strength    = 0.35;  // Shift applied per unsatisfied/satisfied check ratio
};

struct Stage1Config {
    std::uint32_t max_iter       = 18;                  // Early handoff to Stage-2 Relay-BP crushes p99 tail
    std::uint32_t stall_limit    = 5;                   // Early exit Stage 1 after K consecutive zero-flip iters
    Scalar        fixed_alpha    = 0.75;
    bool          adaptive_alpha = true;                // alpha(i) = 1.0 - 2^(-i), i = 1, 2, ...
    Scalar        llr_clip       = kDefaultLLRClip;
    BPSchedule    schedule       = BPSchedule::Layered;
};

struct RelayConfig {
    bool          enabled              = true;
    std::uint32_t pre_iter             = 6;      // Initial uniform-memory pre-leg iterations
    std::uint32_t num_sets             = 4;      // v8.0.0 fast-preset smart trim (other presets override explicitly)
    std::uint32_t set_max_iter         = 8;      // v8.0.0 fast-preset max iterations per relay leg
    Scalar        gamma0               = 0.25;   // Uniform memory strength for pre-leg
    Scalar        gamma_min            = -0.30;  // Negative bound enables trapping-set "forgetting"
    Scalar        gamma_max            = 0.70;   // Positive bound damps oscillations
    std::uint32_t stop_nconv           = 1;      // Early stop after N valid solutions (1 minimizes p99 tail)
    std::uint32_t stall_limit          = 4;      // Early abort a leg after K consecutive zero-flip iterations
    bool          adaptive_budget      = true;   // Auto-cap Stage-2 legs by graph scale & residual syndrome weight
    std::uint32_t leg_stagnation_limit = 2;      // Abort Stage 2 if min unsatisfied checks stalls across K legs
    std::uint32_t large_graph_vars     = 1000;   // Variable threshold for tight Stage-2 handoff to Cluster OSD-0
    std::uint32_t large_graph_max_sets = 3;      // Fast Relay leg cap for large graphs or high residual syndrome
    std::uint32_t compact_max_sets     = 8;      // Smart mid-range cap for compact qLDPC codes (n <= 512)
    double        high_syn_ratio       = 0.25;   // Residual syn_wt / m threshold triggering tight leg cap
    Scalar        fixed_alpha          = 0.75;
    bool          adaptive_alpha       = true;
    Scalar        llr_clip             = kDefaultLLRClip;
    BPSchedule    schedule             = BPSchedule::Layered;
    std::uint64_t seed                 = 0x9E3779B97F4A7C15ULL;
};

struct Stage3Config {
    bool          enabled             = true;
    bool          enable_bitflip      = true;  // Stage 3a: oscillation-guided BP-SF bit flip
    bool          enable_cluster_osd  = true;  // Stage 3b: localized Ambiguity Clustering + OSD-0/CS
    std::uint32_t bitflip_top_k       = 16;    // Top-K oscillating/ambiguous candidate qubits
    std::uint32_t bitflip_max_steps   = 16;    // Greedy improvement cap
    bool          bitflip_pair_search = true;  // Try 2-qubit flips within top-K when greedy stalls
    std::uint32_t osd_cs_order         = 0;     // 0 = pure OSD-0 (fast default); >0 = OSD-CS combination sweep
    std::uint32_t astar_beam_width     = 0;     // 0 = disabled (fast); 16 in challenge/realtime; 32 in nuclear
    std::uint32_t astar_max_expansions = 128;   // Max A* node expansions per tail solve
};

struct DecoderConfig {
    Stage0Config  stage0{};
    Stage1Config  stage1{};
    RelayConfig   relay{};
    Stage3Config  stage3{};
    bool          track_oscillations    = true;
    bool          accuracy_mode         = false;  // true = skip Stage-1 early exit & run min-weight Relay voting
    std::uint32_t ensemble_size         = 1;      // 1 = single unperturbed decoder; >1 = perturbed-prior ensemble
    Scalar        ensemble_delta        = 1e-4;   // Relative probability perturbation for members m >= 1
    bool          coset_marginalization  = true;   // Enabled in accuracy_mode/realtime/challenge/nuclear; off in fast
    std::uint32_t consensus_early_stop   = 0;      // 0 = disabled; >=2 = early-exit ensemble on unanimous BP consensus
    std::uint32_t race_slice_legs        = 0;      // 0 = sequential; >0 = interleaved PanDEMonium legs/member/round
    std::uint32_t confidence_max_cluster = 0;      // 0 = disabled; >0 = max connected-component flipped mechanisms
    double        confidence_min_margin  = 0.0;    // min |post_llr| over flipped mechanisms to short-circuit Stage 1
    // v7.0.0: FEED-SIMD (Free Energy Estimator for Decoding, arXiv:2612.35012)
    bool          enable_feed            = false;  // false in default fast path (0 extra bytes allocated)
    bool          feed_light_descent     = false;  // Optional lightweight Stage-2 greedy descent (realtime)
    std::uint32_t feed_runs              = 16;     // R: total Flooding BP runs (Run 0 unperturbed, 1..R-1 perturbed)
    std::uint32_t feed_osd_topk          = 4;      // M: cheapest valid OSD-CS candidates kept per non-convergent run
    std::uint32_t feed_votes             = 4;      // v: class vote threshold for early stopping
    std::uint32_t feed_first_iter        = 25;     // Max Flooding BP iterations for unperturbed Run 0 (alpha=0.85)
    std::uint32_t feed_pert_iter         = 15;     // Max Flooding BP iterations for perturbed runs r >= 1
    double        feed_delta_skip        = 7.5;    // Stage-4 zero-search gap: skip BFS if E_2 - E_1 > delta
    double        feed_class_window      = 10.0;   // Stage-4 competitive class window: E_l <= E_min + 10.0
    double        feed_expand_limit      = 4.2;    // Stage-4 BFS expansion cap: E <= E_l + 4.2
    double        feed_entropy_limit     = 6.5;    // Stage-4 entropy accumulation cap: E <= E_l + 6.5
    std::uint32_t feed_max_bfs_states    = 192;    // Stage-4 max bounded best-first states per competitive class
    // v7.3.0: Adaptive Confidence-Gated Early Exit for FEED presets (0 = disabled).
    std::uint32_t fast_conf_max_iters           = 0;
    std::uint32_t fast_conf_max_cluster         = 0;
    double        fast_conf_min_margin          = 0.0;
    double        fast_conf_min_neighbor_margin = 0.0;
    // v7.3.0: Unanimous Multi-Leg Consensus Early Exit (0 = disabled; max_energy 0 = auto scale-aware cap).
    std::uint32_t fast_cons_min_legs            = 0;
    double        fast_cons_max_energy          = 0.0;
};

struct DecodeResult {
    bool          converged                 = false;
    DecodeStage   stage                     = DecodeStage::None;
    std::uint32_t total_iters               = 0;
    std::uint32_t stage1_iters              = 0;
    std::uint32_t stage2_iters              = 0;
    std::uint32_t relay_legs_run            = 0;
    std::uint32_t solutions_found           = 0;
    std::uint32_t total_flips               = 0;
    std::uint32_t osd_clusters              = 0;
    std::uint32_t max_cluster_sz            = 0;
    std::uint32_t unique_solutions          = 0;
    Scalar        best_weight               = 0.0;
    std::uint32_t ensemble_best_member      = 0;
    std::uint32_t total_candidates_found    = 0;
    std::uint32_t cosets_found              = 0;
    double        best_log_z                = -std::numeric_limits<double>::infinity();
    std::uint32_t ensemble_members_run      = 0;
    bool          consensus_stopped         = false;
    bool          confidence_short_circuited = false;
    std::uint32_t confidence_max_cluster_wt = 0;
    double        confidence_min_margin     = 0.0;
    bool          race_interleaved          = false;
    std::uint32_t race_rounds               = 0;
    bool          astar_triggered           = false;
    std::uint32_t astar_expansions          = 0;
    std::uint32_t astar_solutions           = 0;
    // v7.0.0: FEED-SIMD telemetry
    bool          feed_triggered            = false;
    std::uint32_t feed_runs_executed        = 0;
    std::uint32_t feed_pool_size            = 0;
    std::uint32_t feed_classes_found        = 0;
    std::uint32_t feed_descent_flips        = 0;
    std::uint32_t feed_recomb_added         = 0;
    bool          feed_bfs_ran              = false;
    std::uint32_t feed_bfs_expanded         = 0;
    double        feed_best_free_energy     = std::numeric_limits<double>::infinity();
    std::uint32_t feed_w3_stabs             = 0;
    std::uint32_t feed_w4_stabs             = 0;
    // v7.3.0: Native calibrated logical gap / decoder confidence (arXiv:2612.31036).
    float         confidence_gap            = 0.0f;
};

struct ConfidenceInterval {
    Scalar lower = 0.0;
    Scalar upper = 0.0;
};

struct LatencySummary {
    double avg_us  = 0.0;
    double min_us  = 0.0;
    double p50_us  = 0.0;
    double p95_us  = 0.0;
    double p99_us  = 0.0;
    double p999_us = 0.0;
    double max_us  = 0.0;
};

struct BenchmarkReport {
    std::string        code_name;
    std::string        config_label;
    NoiseModel         noise_model      = NoiseModel::IndependentZ;
    BPSchedule         bp_schedule      = BPSchedule::Layered;
    std::size_t        num_qubits       = 0;
    std::size_t        num_x_checks     = 0;
    std::size_t        num_z_checks     = 0;
    std::size_t        num_logicals     = 0;
    std::size_t        shots            = 0;
    double             error_rate_p     = 0.0;
    std::uint64_t      seed             = 0;
    bool               relay_enabled    = false;

    std::size_t        converged_shots  = 0;
    std::size_t        stage0_hits      = 0;
    std::size_t        stage1_hits      = 0;
    std::size_t        stage2_hits      = 0;
    std::size_t        stage3a_hits     = 0;
    std::size_t        stage3b_hits     = 0;
    std::size_t        failed_shots     = 0;
    std::size_t        logical_errors   = 0;

    double             convergence_rate = 0.0;
    double             stage0_hit_ratio = 0.0;
    double             stage1_hit_ratio = 0.0;
    double             stage2_hit_ratio = 0.0;
    double             stage3a_hit_ratio = 0.0;
    double             stage3b_hit_ratio = 0.0;
    double             logical_err_rate = 0.0;
    ConfidenceInterval ler_wilson_95{};

    double             avg_iters        = 0.0;
    double             avg_osc_flips    = 0.0;
    double             avg_osd_clusters = 0.0;
    std::size_t        hot_working_set_bytes   = 0;
    std::size_t        total_working_set_bytes = 0;
    std::string        hot_cache_tier          = "L1";
    std::string        total_cache_tier        = "L1";
    LatencySummary     latency{};
};

} // namespace qldpc

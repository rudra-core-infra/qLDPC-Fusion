#pragma once

#include "qldpc/aligned_buffer.hpp"
#include "qldpc/feed.hpp"
#include "qldpc/rng.hpp"
#include "qldpc/tanner_graph.hpp"
#include "qldpc/types.hpp"

#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <vector>

namespace qldpc {

// Open-addressed, zero-allocation single-qubit syndrome signature lookup table (Stage 0).
// Built once at initialization from the TannerGraph CSC columns.
struct Stage0LookupTable {
    struct Entry {
        std::uint64_t hash = 0;
        Index         var  = kInvalidIndex; // kInvalidIndex = empty; kAmbiguousVar = duplicate
    };
    static constexpr Index kAmbiguousVar = kInvalidIndex - 1u;

    std::vector<Entry> slots;
    std::size_t        mask = 0;

    void build(const TannerGraph& graph);

    Index find_exact(const TannerGraph& graph,
                     std::span<const Bit> syndrome,
                     std::uint64_t hash,
                     std::uint32_t syn_weight) const noexcept;

    static std::uint64_t hash_syndrome(std::span<const Bit> syndrome,
                                       std::uint32_t& weight_out) noexcept;

    std::size_t memory_bytes() const noexcept { return slots.size() * sizeof(Entry); }
};

// Pre-allocated, 64-byte cache-line aligned scratch workspace for the 4-stage decode() fast path.
// Allocated ONCE at initialization; zero heap allocation occurs inside decode().
struct DecodeWorkspace {
    // Stage 0/1/2 contiguous 32-bit float message buffers (64-byte aligned for AVX2/AVX-512).
    AlignedVector<MsgScalar>     r_msg;
    AlignedVector<MsgScalar>     q_msg;
    AlignedVector<MsgScalar>     prior_f;
    AlignedVector<MsgScalar>     posterior;
    AlignedVector<MsgScalar>     prev_posterior;
    AlignedVector<MsgScalar>     best_posterior;
    AlignedVector<MsgScalar>     eff_prior;
    AlignedVector<MsgScalar>     gamma;
    AlignedVector<MsgScalar>     alpha_lut;

    AlignedVector<Bit>           hard;
    AlignedVector<Bit>           prev_hard;
    AlignedVector<Bit>           best_hard;
    AlignedVector<Bit>           best_syn_hard;
    AlignedVector<std::uint32_t> oscillation_count;

    // v8.0.0: APEX Core dynamic L1 row scratch (sized to max_check_deg), flipped var buffer,
    // and O(1) incremental check-parity state (zero hot-path heap allocations).
    AlignedVector<MsgScalar>     row_q_scratch;
    std::vector<Index>           flipped_vars;
    std::vector<std::uint8_t>    check_parity;
    std::uint32_t                unsat_checks  = 0u;
    bool                         parity_synced = false;

    // Stage 3a scratch (oscillation-guided bit flip / BP-SF)
    std::vector<Bit>             sf_cand;
    std::vector<Bit>             sf_syn;
    std::vector<Index>           sf_topk;
    std::vector<std::uint32_t>   sf_order;

    // Stage 3b scratch (Localized Ambiguity Clustering + compact bitset GF(2) OSD-0)
    std::vector<Index>           dsu_parent;
    std::vector<std::uint8_t>    dsu_rank;
    std::vector<std::uint8_t>    check_active;
    std::vector<std::uint8_t>    check_resolved;
    std::vector<std::uint8_t>    var_used;
    std::vector<Index>           var_order;
    std::vector<Index>           cluster_checks;
    std::vector<Index>           cluster_vars;
    std::vector<Index>           check_local_id;
    std::vector<Index>           pivot_col_map;
    AlignedVector<std::uint64_t> gf2_rows;
    AlignedVector<std::uint64_t> gf2_xvec;
    std::vector<Bit>             gf2_rhs;
    std::size_t                  words_per_row = 0;

    std::vector<Index>           active_roots;
    std::vector<Index>           root_to_comp;
    // Truly local O(|active| + |used|) Stage-3b cluster tracking (eliminates O(m*n) scans on large DEMs).
    std::vector<Index>           active_check_list;
    std::vector<Index>           used_var_list;
    std::vector<Index>           candidate_vars;
    std::vector<std::uint32_t>   cand_stamp;
    std::uint32_t                cand_gen = 0;
    std::vector<Index>           comp_check_counts;
    std::vector<Index>           comp_check_offsets;
    std::vector<Index>           comp_checks_packed;
    std::vector<Index>           comp_var_counts;
    std::vector<Index>           comp_var_offsets;
    std::vector<Index>           comp_vars_packed;
    std::vector<Index>           comp_cursor;
    // Full 32-bit generation stamps eliminate the odd-bit wraparound collision bug.
    std::vector<std::uint32_t>   var_in_comp_stamp;
    std::uint32_t                stamp_gen = 0;

    // Stage 3b/3c OSD-CS (Combination Sweep) pre-allocated scratch buffers (zero heap alloc in decode()).
    std::size_t                  piv_words_per_row = 0;
    std::uint32_t                osd_cs_cap        = 0;
    AlignedVector<std::uint64_t> osd_base_piv;
    AlignedVector<std::uint64_t> osd_cs_deltas;
    AlignedVector<std::uint64_t> osd_tmp_piv;
    std::vector<Index>           osd_free_cols;
    std::vector<std::uint32_t>   osd_col_is_pivot_stamp;
    std::uint32_t                osd_pivot_gen = 0;
    std::vector<Scalar>          osd_piv_delta_w;

    // Accuracy-mode multi-solution deduplication hash list (pre-allocated once).
    std::vector<std::uint64_t>   seen_sol_hashes;

    // Perturbed-prior ensemble scratch buffers (64-byte aligned, allocated ONLY when ensemble_size > 1).
    AlignedVector<MsgScalar>     orig_prior_f;
    AlignedVector<Bit>           ens_best_hard;
    AlignedVector<Bit>           member_corr;
    std::vector<std::uint64_t>   ens_seen_hashes;

    // v4.0.0: Exact FP64 true unperturbed prior LLRs + fixed-capacity zero-alloc
    // seen-solution and degenerate coset Log-Sum-Exp hash tables (0 B in fast mode).
    struct SolHashEntry {
        std::uint64_t hash = 0;
        std::uint32_t gen  = 0;
        std::uint32_t pad  = 0;
    };
    struct CosetEntry {
        std::uint64_t obs_mask    = 0;
        std::uint64_t obs_hash    = 0;
        double        log_z       = -std::numeric_limits<double>::infinity();
        double        best_w      = std::numeric_limits<double>::infinity();
        DecodeStage   best_stage  = DecodeStage::None;
        std::uint32_t best_member = 0;
        std::uint32_t count       = 0;
        std::uint32_t gen         = 0;
        std::uint32_t rep_slot    = 0;
    };

    std::vector<Scalar>          orig_prior_d;
    std::vector<SolHashEntry>    sol_hash_table;
    std::size_t                  sol_hash_mask = 0;
    std::uint32_t                sol_hash_gen  = 0;

    std::vector<CosetEntry>      coset_table;
    std::size_t                  coset_mask     = 0;
    std::uint32_t                coset_gen      = 0;
    std::uint32_t                coset_cap      = 0;
    std::uint32_t                coset_rep_used = 0;
    std::vector<Bit>             coset_reps;       // coset_cap * n representative corrections e_rep(obs)
    std::vector<std::uint64_t>   coset_obs_words;  // coset_cap * obs_words exact observable bitmasks
    std::vector<std::uint64_t>   cur_obs_words;    // obs_words scratch buffer
    std::size_t                  obs_words      = 0;

    // v5.0.0: Pre-allocated per-member lightweight Relay state for Interleaved PanDEMonium Racing.
    // Allocated ONLY when (ensemble_size > 1 && race_slice_legs > 0); 0 bytes on fast/sequential paths.
    struct RaceMemberState {
        AlignedVector<MsgScalar>     prior_f;
        AlignedVector<MsgScalar>     prev_posterior;
        AlignedVector<MsgScalar>     posterior;
        AlignedVector<MsgScalar>     best_posterior;
        AlignedVector<Bit>           best_syn_hard;
        AlignedVector<std::uint32_t> oscillation_count;
        Xoshiro256StarStar           rng{};
        std::uint32_t                s1_iters           = 0;
        std::uint32_t                s2_iters           = 0;
        std::uint32_t                flips              = 0;
        std::uint32_t                best_syn_wt        = 0;
        std::uint32_t                solutions          = 0;
        std::uint32_t                legs_done          = 0;
        std::uint32_t                stagnant_legs      = 0;
        std::uint32_t                effective_num_sets = 0;
        std::uint32_t                stag_limit         = 0;
        bool                         pre_leg_done       = false;
        bool                         converged_bp       = false;
        bool                         done               = false;
        bool                         obs_init           = false;
        bool                         obs_agreed         = true;
        std::uint64_t                obs_mask           = 0ULL;
        std::uint64_t                obs_hash           = 0ULL;
        std::uint32_t                member_id          = 0;
        std::uint32_t                legs_run           = 0;
    };
    std::vector<RaceMemberState> race_states;

    // v5.0.0: Pre-allocated Zero-Allocation Residual Beam-A* Tail Solver buffers.
    // Allocated ONLY when (stage3.astar_beam_width > 0); 0 bytes on fast path.
    static constexpr std::uint32_t kMaxAStarBeam  = 32u;
    static constexpr std::uint32_t kMaxAStarDepth = 32u;
    struct AStarNode {
        double        g_cost = 0.0;
        double        h_cost = 0.0;
        double        f_cost = 0.0;
        std::uint32_t flips[kMaxAStarDepth]{};
        std::uint32_t syn_wt = 0;
        std::uint32_t depth  = 0;
        std::uint32_t slot   = 0;
    };
    struct AStarCand {
        Index  var  = 0;
        double cost = 0.0;
    };

    std::uint32_t                astar_beam_cap  = 0;
    std::size_t                  astar_syn_words = 0;
    std::vector<double>          astar_min_inc_llr;
    std::vector<Bit>             astar_base_corr;
    std::vector<Bit>             astar_cand_corr;
    AlignedVector<MsgScalar>     astar_post_snap;
    std::vector<AStarNode>       astar_nodes_a;
    std::vector<AStarNode>       astar_nodes_b;
    AlignedVector<std::uint64_t> astar_syn_a;
    AlignedVector<std::uint64_t> astar_syn_b;
    std::vector<std::uint32_t>   astar_order;
    std::vector<AStarCand>       astar_cand_list;
    std::vector<double>          astar_eff_prior_d;

    // v7.0.0: Zero-allocation FEED-SIMD workspace (0 bytes on fast path).
    FeedWorkspace                 feed_ws{};

    // v7.2.0 Phase B: PriorTilt (arXiv:2611.13373) oscillating-node flip counters
    // (pre-allocated once; zero hot-loop heap allocation).
    static constexpr std::uint32_t kPriorTiltWindow  = 8u;
    static constexpr std::uint32_t kPriorTiltMaxIters = 6u;
    static constexpr std::uint32_t kPriorTiltMaxK    = 16u;
    AlignedVector<std::uint8_t>   tilt_flips;
    AlignedVector<Bit>            tilt_prev_hard;

    // v7.3.0: Active-Syndrome 2-hop subgraph pruning workspace
    // (allocated ONLY when num_vars >= kActivePruneMinVars; 0 bytes on smaller codes).
    static constexpr std::size_t   kActivePruneMinVars  = 12000u;
    static constexpr std::uint32_t kActivePruneMaxIters = 12u;
    std::vector<std::uint32_t>    active_check_stamp;
    std::vector<std::uint32_t>    active_var_stamp;
    std::vector<std::uint32_t>    active_parity_stamp;
    std::vector<std::uint8_t>     active_parity;
    std::vector<Index>            active_checks;
    std::vector<Index>            active_vars;
    std::vector<Index>            active_touched_checks;
    AlignedVector<MsgScalar>      active_post;
    AlignedVector<Bit>            active_hard;
    std::uint32_t                 active_stamp_epoch  = 0u;
    std::uint32_t                 active_parity_epoch = 0u;

    Stage0LookupTable            s0_table{};
    Xoshiro256StarStar           rng{};

    void allocate(const TannerGraph& graph, const DecoderConfig& cfg);
    void allocate_coset_obs_buffers(std::size_t num_obs, std::size_t num_vars);

    // Exact resident byte breakdown & L1/L2/L3/DRAM fit tier classification.
    MemoryFootprint memory_footprint(const TannerGraph& graph) const noexcept;

    std::size_t num_vars()   const noexcept { return posterior.size(); }
    std::size_t num_checks() const noexcept { return dsu_parent.size(); }
    std::size_t num_edges()  const noexcept { return r_msg.size(); }
};

class RelayBPDecoder {
public:
    RelayBPDecoder(const TannerGraph& graph, DecoderConfig config = {});

    // Attach optional mechanism -> observable CSR map for Degenerate Coset Log-Sum-Exp marginalization.
    void set_observable_csr(std::size_t num_obs,
                            std::span<const Index> mech_obs_ptr,
                            std::span<const Index> mech_obs_idx);

    bool        has_observables() const noexcept { return num_obs_ > 0u; }
    std::size_t num_observables() const noexcept { return num_obs_; }

    DecodeResult decode(std::span<const Bit> syndrome,
                        std::span<const Scalar> prior_llrs,
                        std::span<Bit> correction_out) noexcept;

    void reseed(std::uint64_t seed) noexcept {
        base_seed_ = seed;
        ws_.rng.reseed(seed);
    }

    std::span<const std::uint32_t> last_oscillations() const noexcept {
        return ws_.oscillation_count;
    }

    MemoryFootprint memory_footprint() const noexcept { return ws_.memory_footprint(graph_); }

    const DecoderConfig&   config()      const noexcept { return config_; }
    const TannerGraph&     graph()       const noexcept { return graph_; }
    const DecodeWorkspace& workspace()   const noexcept { return ws_; }
    const FeedPlan&        feed_plan()   const noexcept { return feed_plan_; }

    static Scalar prob_to_llr(double p, Scalar clip = kDefaultLLRClip) noexcept;
    static Scalar adaptive_alpha(std::uint32_t iter_1based) noexcept;

private:
    std::uint32_t compute_syndrome_weight(std::span<const Bit> cand,
                                          std::span<const Bit> target_syn) const noexcept;

    Index run_stage0(std::span<const Bit> syndrome,
                     std::span<Bit> correction_out,
                     std::uint32_t syn_weight,
                     std::uint64_t syn_hash,
                     bool& resolved_out) noexcept;

    void apply_stage0_llr_hints(std::span<const Bit> syndrome) noexcept;

    bool run_stage1_nms(std::span<const Bit> syndrome,
                        std::uint32_t& iters_out,
                        std::uint32_t& flips_out,
                        std::uint32_t& best_syn_wt_io) noexcept;

    bool try_prior_tilt(std::span<const Bit> syndrome,
                        std::uint32_t member_id,
                        MsgScalar clip,
                        std::uint32_t& iters_io,
                        std::uint32_t& flips_io) noexcept;

    bool run_active_subgraph_bp(std::span<const Bit> syndrome,
                                bool fill_full_posterior,
                                std::uint32_t& iters_out,
                                std::uint32_t& flips_out) noexcept;

    bool run_dmem_check_var_iter(MsgScalar alpha,
                                 std::span<const Bit> syndrome,
                                 MsgScalar clip,
                                 bool use_memory,
                                 bool skip_q_update_if_converged,
                                 std::uint32_t& flips_this_iter_out,
                                 std::uint32_t& total_flips_io) noexcept;

    bool run_layered_check_iter(MsgScalar alpha,
                                std::span<const Bit> syndrome,
                                MsgScalar clip,
                                bool use_memory,
                                std::uint32_t& flips_this_iter_out,
                                std::uint32_t& total_flips_io) noexcept;

    // v8.0.0: O(1) incremental check-parity synchronization helpers.
    void sync_check_parity(std::span<const Bit> syndrome,
                           std::span<const Bit> hard) noexcept;
    void apply_flipped_vars_parity(std::uint32_t flipped_count) noexcept;

    bool run_stage3a_bitflip(std::span<const Bit> syndrome,
                             std::span<Bit> correction_out,
                             std::uint32_t& flips_io) noexcept;

    bool run_stage3b_cluster_osd0(std::span<const Bit> syndrome,
                                  std::span<Bit> correction_out,
                                  std::uint32_t& clusters_out,
                                  std::uint32_t& max_cluster_sz_out) noexcept;

    bool solve_local_gf2_osd0(std::span<const Index> checks,
                              std::span<Index> vars_mutable,
                              std::span<const Bit> target_syn,
                              std::span<Bit> correction_out) noexcept;

    Scalar compute_map_cost(std::span<const Bit> bits,
                            std::span<const MsgScalar> prior_llrs) const noexcept;

    Scalar compute_abs_llr_weight(std::span<const Bit> bits,
                                  std::span<const MsgScalar> prior_llrs) const noexcept;

    double compute_abs_llr_weight_d(std::span<const Bit> bits,
                                    std::span<const Scalar> prior_llrs_d) const noexcept;

    std::uint64_t compute_obs_mask_and_hash(std::span<const Bit> sol,
                                            std::uint64_t& hash_out) noexcept;

    bool eval_confidence_gate(std::span<const Bit> sol,
                              std::span<const MsgScalar> post,
                              std::uint32_t& max_cluster_wt_out,
                              double& min_margin_out) noexcept;

    bool eval_fast_conf_gate(std::span<const Bit> sol,
                             std::span<const MsgScalar> post,
                             std::uint32_t& max_cluster_wt_out,
                             double& min_margin_out,
                             double& min_neighbor_margin_out) noexcept;

    float compute_support_confidence_gap(std::span<const Bit> sol,
                                         std::span<const MsgScalar> post) const noexcept;

    static float sanitize_confidence(double g) noexcept;

    template <typename EmitFn>
    void run_stage3c_residual_beam_astar(std::span<const Bit> raw_syndrome,
                                         std::span<const double> true_prior_d,
                                         std::span<const MsgScalar> bp_post,
                                         bool lock_confident_flips,
                                         std::uint32_t& expansions_out,
                                         std::uint32_t& solutions_out,
                                         EmitFn&& emit_solution) noexcept;

    Index dsu_find(Index x) noexcept;
    void  dsu_unite(Index a, Index b) noexcept;

    const TannerGraph& graph_;
    DecoderConfig      config_;
    std::uint64_t      base_seed_ = 0;

    // Optional compact mechanism -> observable CSR map for coset LSE marginalization.
    std::size_t        num_obs_ = 0;
    std::vector<Index> obs_ptr_;
    std::vector<Index> obs_idx_;

    // v7.0.0: Offline S_DEM^(3)/S_DEM^(4) + Zobrist plan (empty when !enable_feed && !feed_light_descent).
    FeedPlan           feed_plan_{};

    // v7.3.0: cached A/B toggles (read once at init from environment).
    // PriorTilt is opt-in via QLDPC_ENABLE_PRIORTILT=1 (default OFF).
    bool               prior_tilt_enabled_     = false;
    bool               active_prune_enabled_   = true;
    bool               fast_conf_exit_enabled_ = true;
    bool               apex_bp_enabled_        = true;
    bool               tilt_counted_           = false;

    DecodeWorkspace    ws_;
};

} // namespace qldpc

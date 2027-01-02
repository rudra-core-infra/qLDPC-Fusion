#include "qldpc/decoder.hpp"
#include "qldpc/simd_kernels.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <stdexcept>

namespace qldpc {

namespace {

// NaN/Inf-safe LLR clipper: maps +Inf -> +limit, -Inf -> -limit, NaN -> 0.0f.
inline MsgScalar clip_f(MsgScalar x, MsgScalar limit) noexcept {
    if (!std::isfinite(x)) {
        if (std::isnan(x)) return 0.0f;
        return (x > 0.0f) ? limit : -limit;
    }
    if (x > limit) return limit;
    if (x < -limit) return -limit;
    return x;
}

inline std::uint64_t splitmix64_mix(std::uint64_t x) noexcept {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

inline Scalar sanitize_clip(Scalar clip) noexcept {
    return (std::isfinite(clip) && clip > 0.0) ? clip : kDefaultLLRClip;
}

inline Scalar clip_d(Scalar x, Scalar limit) noexcept {
    if (!std::isfinite(x)) {
        if (std::isnan(x)) return 0.0;
        return (x > 0.0) ? limit : -limit;
    }
    if (x > limit) return limit;
    if (x < -limit) return -limit;
    return x;
}

inline std::size_t next_pow2(std::size_t v) noexcept {
    std::size_t p = 1u;
    while (p < v && p < (std::size_t{1} << 62)) p <<= 1u;
    return p;
}

} // namespace

// -----------------------------------------------------------------------------
// Stage 0 Exact Single-Qubit Syndrome Signature Lookup Table
// -----------------------------------------------------------------------------
std::uint64_t Stage0LookupTable::hash_syndrome(std::span<const Bit> syndrome,
                                               std::uint32_t& weight_out) noexcept {
    std::uint64_t h = 0;
    std::uint32_t wt = 0;
    const std::size_t m = syndrome.size();
    const Bit* __restrict s = syndrome.data();
    for (std::size_t c = 0; c < m; ++c) {
        if (s[c] & 1u) {
            h ^= splitmix64_mix(static_cast<std::uint64_t>(c) + 1ULL);
            ++wt;
        }
    }
    weight_out = wt;
    return h;
}

void Stage0LookupTable::build(const TannerGraph& graph) {
    const std::size_t n = graph.num_vars();
    std::size_t cap = 16;
    while (cap < n * 4) cap <<= 1;
    slots.assign(cap, Entry{});
    mask = cap - 1;

    const auto csc_ptr = graph.csc_col_ptr();
    const auto csc_row = graph.csc_row_idx();

    for (std::size_t v = 0; v < n; ++v) {
        const Index start = csc_ptr[v];
        const Index end   = csc_ptr[v + 1];
        if (start == end) continue;

        std::uint64_t h = 0;
        for (Index k = start; k < end; ++k) {
            h ^= splitmix64_mix(static_cast<std::uint64_t>(csc_row[k]) + 1ULL);
        }

        std::size_t idx = static_cast<std::size_t>(h) & mask;
        while (slots[idx].var != kInvalidIndex) {
            if (slots[idx].hash == h) {
                const Index other = slots[idx].var;
                if (other != kAmbiguousVar) {
                    const Index o_start = csc_ptr[other];
                    const Index o_end   = csc_ptr[other + 1];
                    bool identical = ((end - start) == (o_end - o_start));
                    if (identical) {
                        for (Index a = start, b = o_start; a < end; ++a, ++b) {
                            if (csc_row[a] != csc_row[b]) {
                                identical = false;
                                break;
                            }
                        }
                    }
                    if (identical) {
                        slots[idx].var = kAmbiguousVar;
                        break;
                    }
                }
            }
            idx = (idx + 1) & mask;
        }
        if (slots[idx].var == kInvalidIndex) {
            slots[idx].hash = h;
            slots[idx].var  = static_cast<Index>(v);
        }
    }
}

Index Stage0LookupTable::find_exact(const TannerGraph& graph,
                                    std::span<const Bit> syndrome,
                                    std::uint64_t hash,
                                    std::uint32_t syn_weight) const noexcept {
    if (slots.empty() || syn_weight == 0) return kInvalidIndex;

    const auto csc_ptr = graph.csc_col_ptr();
    const auto csc_row = graph.csc_row_idx();

    std::size_t idx = static_cast<std::size_t>(hash) & mask;
    while (slots[idx].var != kInvalidIndex) {
        if (slots[idx].hash == hash) {
            const Index v = slots[idx].var;
            if (v == kAmbiguousVar) return kInvalidIndex;
            const Index start = csc_ptr[v];
            const Index end   = csc_ptr[v + 1];
            if (static_cast<std::uint32_t>(end - start) == syn_weight) {
                bool match = true;
                for (Index k = start; k < end; ++k) {
                    if (!(syndrome[csc_row[k]] & 1u)) {
                        match = false;
                        break;
                    }
                }
                if (match) return v;
            }
        }
        idx = (idx + 1) & mask;
    }
    return kInvalidIndex;
}

// -----------------------------------------------------------------------------
// DecodeWorkspace Initialization & Memory Footprint Telemetry
// -----------------------------------------------------------------------------
void DecodeWorkspace::allocate(const TannerGraph& graph, const DecoderConfig& cfg) {
    const std::size_t n   = graph.num_vars();
    const std::size_t m   = graph.num_checks();
    const std::size_t nnz = graph.num_edges();

    r_msg.assign(nnz, 0.0f);
    q_msg.assign(nnz, 0.0f);
    prior_f.assign(n, 0.0f);
    posterior.assign(n, 0.0f);
    prev_posterior.assign(n, 0.0f);
    best_posterior.assign(n, 0.0f);
    eff_prior.assign(n, 0.0f);
    gamma.assign(n, 0.0f);

    const std::size_t max_lut = std::max<std::size_t>(
        64, std::max({static_cast<std::size_t>(cfg.stage1.max_iter),
                      static_cast<std::size_t>(cfg.relay.pre_iter),
                      static_cast<std::size_t>(cfg.relay.set_max_iter)}) + 2);
    alpha_lut.resize(max_lut);
    alpha_lut[0] = 0.5f;
    for (std::size_t i = 1; i < max_lut; ++i) {
        alpha_lut[i] = static_cast<MsgScalar>(RelayBPDecoder::adaptive_alpha(static_cast<std::uint32_t>(i)));
    }

    hard.assign(n, 0);
    prev_hard.assign(n, 0);
    best_hard.assign(n, 0);
    best_syn_hard.assign(n, 0);
    oscillation_count.assign(n, 0);

    // v8.0.0: APEX Core dynamic L1 row scratch (sized to max_check_deg), flipped_vars,
    // and O(1) incremental check-parity arrays (zero hot-path allocations).
    std::size_t max_deg_scratch = 16u;
    const auto csr_rp = graph.csr_row_ptr();
    for (std::size_t c = 0u; c < m; ++c) {
        const std::size_t deg = static_cast<std::size_t>(csr_rp[c + 1u] - csr_rp[c]);
        if (deg > max_deg_scratch) max_deg_scratch = deg;
    }
    row_q_scratch.assign(max_deg_scratch, 0.0f);
    flipped_vars.assign(n, 0u);
    check_parity.assign(m, std::uint8_t{0});
    unsat_checks  = 0u;
    parity_synced = false;

    // Stage 3a buffers
    sf_cand.assign(n, 0);
    sf_syn.assign(m, 0);
    sf_topk.assign(std::max<std::size_t>(1, cfg.stage3.bitflip_top_k), 0);
    sf_order.assign(n, 0);

    // Stage 3b buffers (compact packed bitset GF(2) sized once for worst-case full cluster)
    dsu_parent.assign(m, 0);
    dsu_rank.assign(m, 0);
    check_active.assign(m, 0);
    check_resolved.assign(m, 0);
    var_used.assign(n, 0);
    var_order.assign(n, 0);
    cluster_checks.reserve(m);
    cluster_vars.reserve(n);
    check_local_id.assign(m, kInvalidIndex);
    pivot_col_map.assign(m, kInvalidIndex);

    words_per_row = (n + 63) / 64;
    if (m > 0 && words_per_row > std::numeric_limits<std::size_t>::max() / m) {
        throw std::overflow_error("DecodeWorkspace::allocate: GF(2) bitset buffer overflow");
    }
    gf2_rows.assign(m * words_per_row, 0ULL);
    gf2_xvec.assign(words_per_row, 0ULL);
    gf2_rhs.assign(m, 0);

    active_roots.reserve(m);
    root_to_comp.assign(m, kInvalidIndex);
    active_check_list.reserve(m);
    used_var_list.reserve(n);
    candidate_vars.reserve(n);
    cand_stamp.assign(n, 0u);
    cand_gen = 0u;
    comp_check_counts.assign(m, 0u);
    comp_check_offsets.assign(m + 1, 0u);
    comp_checks_packed.assign(m, 0u);
    comp_var_counts.assign(m, 0u);
    comp_var_offsets.assign(m + 1, 0u);
    comp_vars_packed.assign(n, 0u);
    comp_cursor.assign(m, 0u);
    var_in_comp_stamp.assign(n, 0u);
    stamp_gen = 0u;

    // Stage 3b/3c OSD-CS pre-allocated scratch buffers (zero extra bytes when osd_cs_order == 0).
    piv_words_per_row = (m + 63u) / 64u;
    osd_cs_cap        = cfg.stage3.osd_cs_order;
    if (osd_cs_cap > 0u && piv_words_per_row > 0u) {
        if (osd_cs_cap > std::numeric_limits<std::size_t>::max() / piv_words_per_row) {
            throw std::overflow_error("DecodeWorkspace::allocate: OSD-CS delta buffer overflow");
        }
        osd_base_piv.assign(piv_words_per_row, 0ULL);
        osd_cs_deltas.assign(static_cast<std::size_t>(osd_cs_cap) * piv_words_per_row, 0ULL);
        osd_tmp_piv.assign(piv_words_per_row, 0ULL);
        osd_free_cols.reserve(n);
        osd_col_is_pivot_stamp.assign(n, 0u);
        osd_pivot_gen = 0u;
        osd_piv_delta_w.assign(m, 0.0);
    } else {
        osd_base_piv.clear();
        osd_cs_deltas.clear();
        osd_tmp_piv.clear();
        osd_free_cols.clear();
        osd_col_is_pivot_stamp.clear();
        osd_pivot_gen = 0u;
        osd_piv_delta_w.clear();
    }

    // Accuracy-mode deduplication hash buffer (pre-allocated once).
    const std::size_t sol_cap = (cfg.accuracy_mode || cfg.relay.stop_nconv > 1u || cfg.ensemble_size > 1u)
        ? std::max<std::size_t>(16u, static_cast<std::size_t>(cfg.relay.stop_nconv) + 4u)
        : 0u;
    seen_sol_hashes.reserve(sol_cap);

    // Perturbed-prior ensemble buffers (64-byte aligned; zero extra bytes when ensemble_size <= 1).
    if (cfg.ensemble_size > 1u) {
        orig_prior_f.assign(n, 0.0f);
        ens_best_hard.assign(n, Bit{0});
        member_corr.assign(n, Bit{0});
        const std::size_t ens_cap = std::max<std::size_t>(
            32u,
            static_cast<std::size_t>(cfg.ensemble_size) *
                std::max<std::size_t>(1u, static_cast<std::size_t>(cfg.relay.stop_nconv)) + 8u);
        ens_seen_hashes.reserve(ens_cap);
    } else {
        orig_prior_f.clear();
        ens_best_hard.clear();
        member_corr.clear();
        ens_seen_hashes.clear();
    }

    // v4.0.0: Exact FP64 true-prior buffer + fixed-capacity O(1) seen-solution hash table
    // and degenerate coset Log-Sum-Exp table (0 bytes on fast path).
    const bool need_acc_tables = (cfg.accuracy_mode || cfg.ensemble_size > 1u ||
                                  cfg.relay.stop_nconv > 1u || cfg.enable_feed);
    if (need_acc_tables) {
        orig_prior_d.assign(n, 0.0);
        const std::size_t est_sols =
            std::max<std::size_t>(1u, static_cast<std::size_t>(cfg.ensemble_size)) *
            std::max<std::size_t>(1u, static_cast<std::size_t>(cfg.relay.stop_nconv));
        const std::size_t hcap = next_pow2(std::max<std::size_t>(512u, est_sols * 4u));
        sol_hash_table.assign(hcap, SolHashEntry{});
        sol_hash_mask = hcap - 1u;
        sol_hash_gen  = 0u;

        // Pre-allocate 64 coset slots (capped softly at 16 for huge n > 65536).
        const std::uint32_t c_cap = (n > 65536u) ? 16u : 64u;
        coset_cap = c_cap;
        coset_table.assign(c_cap, CosetEntry{});
        coset_mask     = static_cast<std::size_t>(c_cap) - 1u;
        coset_gen      = 0u;
        coset_rep_used = 0u;
        coset_reps.assign(static_cast<std::size_t>(c_cap) * n, Bit{0});
    } else {
        orig_prior_d.clear();
        sol_hash_table.clear();
        sol_hash_mask = 0u;
        sol_hash_gen  = 0u;
        coset_table.clear();
        coset_mask     = 0u;
        coset_gen      = 0u;
        coset_cap      = 0u;
        coset_rep_used = 0u;
        coset_reps.clear();
    }
    coset_obs_words.clear();
    cur_obs_words.clear();
    obs_words = 0u;

    // v5.0.0: Per-member lightweight Relay state for Interleaved PanDEMonium Racing.
    // 0 bytes when ensemble_size <= 1 or race_slice_legs == 0.
    if (cfg.ensemble_size > 1u && cfg.race_slice_legs > 0u) {
        race_states.resize(cfg.ensemble_size);
        for (std::uint32_t m_id = 0; m_id < cfg.ensemble_size; ++m_id) {
            auto& st = race_states[m_id];
            st.prior_f.assign(n, 0.0f);
            st.prev_posterior.assign(n, 0.0f);
            st.posterior.assign(n, 0.0f);
            st.best_posterior.assign(n, 0.0f);
            st.best_syn_hard.assign(n, Bit{0});
            st.oscillation_count.assign(n, 0u);
            st.member_id = m_id;
        }
    } else {
        race_states.clear();
    }

    // v5.0.0: Zero-Allocation Residual Beam-A* Tail Solver buffers.
    // 0 bytes when astar_beam_width == 0 (fast default).
    if (cfg.stage3.astar_beam_width > 0u && m > 0u && n > 0u) {
        astar_beam_cap  = std::min<std::uint32_t>(cfg.stage3.astar_beam_width, kMaxAStarBeam);
        astar_syn_words = (m + 63u) / 64u;
        if (astar_beam_cap > std::numeric_limits<std::size_t>::max() / astar_syn_words) {
            throw std::overflow_error("DecodeWorkspace::allocate: Beam-A* syndrome buffer overflow");
        }
        astar_min_inc_llr.assign(m, 0.0);
        astar_base_corr.assign(n, Bit{0});
        astar_cand_corr.assign(n, Bit{0});
        astar_post_snap.assign(n, 0.0f);
        astar_nodes_a.assign(astar_beam_cap, AStarNode{});
        astar_nodes_b.clear();
        astar_syn_a.assign(static_cast<std::size_t>(astar_beam_cap) * astar_syn_words, 0ULL);
        // Reserve 3 syndrome-word scratch buffers: base_syn, popped_syn, child_syn.
        astar_syn_b.assign(3u * astar_syn_words, 0ULL);
        astar_order.reserve(astar_beam_cap);
        std::size_t max_cdeg = 1u;
        const auto row_ptr = graph.csr_row_ptr();
        for (std::size_t c = 0; c < m; ++c) {
            const std::size_t deg = static_cast<std::size_t>(row_ptr[c + 1u] - row_ptr[c]);
            if (deg > max_cdeg) max_cdeg = deg;
        }
        astar_cand_list.reserve(max_cdeg);
        astar_eff_prior_d.assign(n, 0.0);
    } else {
        astar_beam_cap  = 0u;
        astar_syn_words = 0u;
        astar_min_inc_llr.clear();
        astar_base_corr.clear();
        astar_cand_corr.clear();
        astar_post_snap.clear();
        astar_nodes_a.clear();
        astar_nodes_b.clear();
        astar_syn_a.clear();
        astar_syn_b.clear();
        astar_order.clear();
        astar_cand_list.clear();
        astar_eff_prior_d.clear();
    }

    // v7.0.0: Zero-allocation FEED-SIMD workspace (0 bytes on fast path).
    if ((cfg.enable_feed || cfg.feed_light_descent) && m > 0u && n > 0u) {
        feed_ws.allocate(n, m, 0u, cfg.enable_feed);
    } else {
        feed_ws.clear();
    }

    // v7.2.0 Phase B: PriorTilt (arXiv:2611.13373) flip counters (zero hot-loop alloc).
    tilt_flips.assign(n, std::uint8_t{0});
    tilt_prev_hard.assign(n, Bit{0});

    // v7.3.0: Active-Syndrome 2-hop subgraph pruning (0 bytes for n < 12000).
    active_stamp_epoch  = 0u;
    active_parity_epoch = 0u;
    if (n >= kActivePruneMinVars && m > 0u) {
        active_check_stamp.assign(m, 0u);
        active_var_stamp.assign(n, 0u);
        active_parity_stamp.assign(m, 0u);
        active_parity.assign(m, std::uint8_t{0});
        active_checks.clear();
        active_checks.reserve(m);
        active_vars.clear();
        active_vars.reserve(n);
        active_touched_checks.clear();
        active_touched_checks.reserve(m);
        active_post.assign(n, 0.0f);
        active_hard.assign(n, Bit{0});
    } else {
        active_check_stamp.clear();
        active_var_stamp.clear();
        active_parity_stamp.clear();
        active_parity.clear();
        active_checks.clear();
        active_vars.clear();
        active_touched_checks.clear();
        active_post.clear();
        active_hard.clear();
    }

    s0_table.build(graph);
    rng.reseed(cfg.relay.seed);
}

void DecodeWorkspace::allocate_coset_obs_buffers(std::size_t num_obs, std::size_t num_vars) {
    (void)num_vars;
    if (num_obs == 0u || coset_cap == 0u) {
        obs_words = 0u;
        coset_obs_words.clear();
        cur_obs_words.clear();
        return;
    }
    obs_words = (num_obs + 63u) / 64u;
    cur_obs_words.assign(obs_words, 0ULL);
    if (obs_words > 1u) {
        coset_obs_words.assign(static_cast<std::size_t>(coset_cap) * obs_words, 0ULL);
    } else {
        coset_obs_words.clear();
    }
}

MemoryFootprint DecodeWorkspace::memory_footprint(const TannerGraph& graph) const noexcept {
    MemoryFootprint fp{};
    fp.tanner_csr_csc_bytes = graph.memory_bytes();

    fp.bp_hot_bytes =
        (r_msg.size() + q_msg.size() + prior_f.size() + posterior.size() +
         prev_posterior.size() + best_posterior.size() + eff_prior.size() +
         gamma.size() + alpha_lut.size() + row_q_scratch.size()) * sizeof(MsgScalar) +
        (hard.size() + prev_hard.size() + best_hard.size() + best_syn_hard.size() +
         check_parity.size()) * sizeof(Bit) +
        (oscillation_count.size() + flipped_vars.size()) * sizeof(std::uint32_t);

    fp.stage0_lut_bytes = s0_table.memory_bytes();

    fp.stage3_scratch_bytes =
        (sf_cand.size() + sf_syn.size() + gf2_rhs.size()) * sizeof(Bit) +
        (sf_topk.size() + dsu_parent.size() + var_order.size() +
         cluster_checks.capacity() + cluster_vars.capacity() +
         check_local_id.size() + pivot_col_map.size() +
         active_roots.capacity() + root_to_comp.size() +
         active_check_list.capacity() + used_var_list.capacity() +
         candidate_vars.capacity() + comp_check_counts.size() +
         comp_check_offsets.size() + comp_checks_packed.size() +
         comp_var_counts.size() + comp_var_offsets.size() +
         comp_vars_packed.size() + comp_cursor.size()) * sizeof(Index) +
        (sf_order.size() + var_in_comp_stamp.size() + cand_stamp.size()) * sizeof(std::uint32_t) +
        (dsu_rank.size() + check_active.size() + check_resolved.size() + var_used.size()) * sizeof(std::uint8_t) +
        (gf2_rows.size() + gf2_xvec.size() +
         osd_base_piv.size() + osd_cs_deltas.size() + osd_tmp_piv.size()) * sizeof(std::uint64_t) +
        (osd_free_cols.capacity() * sizeof(Index)) +
        (osd_col_is_pivot_stamp.size() * sizeof(std::uint32_t)) +
        (osd_piv_delta_w.size() * sizeof(Scalar)) +
        (seen_sol_hashes.capacity() * sizeof(std::uint64_t)) +
        (orig_prior_f.size() * sizeof(MsgScalar)) +
        ((ens_best_hard.size() + member_corr.size() + coset_reps.size()) * sizeof(Bit)) +
        (ens_seen_hashes.capacity() * sizeof(std::uint64_t)) +
        (orig_prior_d.size() * sizeof(Scalar)) +
        (sol_hash_table.size() * sizeof(SolHashEntry)) +
        (coset_table.size() * sizeof(CosetEntry)) +
        ((coset_obs_words.size() + cur_obs_words.size()) * sizeof(std::uint64_t));

    for (const auto& st : race_states) {
        fp.stage3_scratch_bytes +=
            (st.prior_f.size() + st.prev_posterior.size() + st.posterior.size() +
             st.best_posterior.size()) * sizeof(MsgScalar) +
            st.best_syn_hard.size() * sizeof(Bit) +
            st.oscillation_count.size() * sizeof(std::uint32_t) +
            sizeof(RaceMemberState);
    }
    fp.stage3_scratch_bytes +=
        (astar_min_inc_llr.size() + astar_eff_prior_d.size()) * sizeof(double) +
        (astar_base_corr.size() + astar_cand_corr.size()) * sizeof(Bit) +
        astar_post_snap.size() * sizeof(MsgScalar) +
        (astar_nodes_a.size() + astar_nodes_b.size()) * sizeof(AStarNode) +
        (astar_syn_a.size() + astar_syn_b.size()) * sizeof(std::uint64_t) +
        astar_order.capacity() * sizeof(std::uint32_t) +
        astar_cand_list.capacity() * sizeof(AStarCand) +
        feed_ws.memory_bytes() +
        tilt_flips.size() * sizeof(std::uint8_t) +
        tilt_prev_hard.size() * sizeof(Bit) +
        (active_check_stamp.size() + active_var_stamp.size() + active_parity_stamp.size()) * sizeof(std::uint32_t) +
        active_parity.size() * sizeof(std::uint8_t) +
        (active_checks.capacity() + active_vars.capacity() + active_touched_checks.capacity()) * sizeof(Index) +
        active_post.size() * sizeof(MsgScalar) +
        active_hard.size() * sizeof(Bit);

    fp.hot_working_set_bytes   = fp.tanner_csr_csc_bytes + fp.bp_hot_bytes + fp.stage0_lut_bytes;
    fp.total_working_set_bytes = fp.hot_working_set_bytes + fp.stage3_scratch_bytes;
    fp.hot_cache_tier          = classify_cache_tier(fp.hot_working_set_bytes).data();
    fp.total_cache_tier        = classify_cache_tier(fp.total_working_set_bytes).data();
    return fp;
}

// -----------------------------------------------------------------------------
// Static Utilities (NaN/Inf/Boundary Safe)
// -----------------------------------------------------------------------------
Scalar RelayBPDecoder::prob_to_llr(double p, Scalar clip) noexcept {
    const Scalar c = sanitize_clip(clip);
    if (std::isnan(p)) return 0.0;
    if (p <= 0.0) return c;
    if (p >= 1.0) return -c;
    const double p_clamped = std::clamp(p, 1e-12, 1.0 - 1e-12);
    const double val = std::log((1.0 - p_clamped) / p_clamped);
    if (!std::isfinite(val)) return (p < 0.5) ? c : -c;
    return std::clamp(val, -c, c);
}

Scalar RelayBPDecoder::adaptive_alpha(std::uint32_t iter_1based) noexcept {
    if (iter_1based == 0) return 0.5;
    if (iter_1based >= 53) return 1.0;
    return 1.0 - std::ldexp(1.0, -static_cast<int>(iter_1based));
}

RelayBPDecoder::RelayBPDecoder(const TannerGraph& graph, DecoderConfig config)
    : graph_(graph), config_(config) {
    if (!graph_.validate()) {
        throw std::invalid_argument("RelayBPDecoder: TannerGraph failed validation");
    }
    config_.stage1.llr_clip = sanitize_clip(config_.stage1.llr_clip);
    config_.relay.llr_clip  = sanitize_clip(config_.relay.llr_clip);
    if (!std::isfinite(config_.stage1.fixed_alpha)) config_.stage1.fixed_alpha = 0.75;
    if (!std::isfinite(config_.relay.fixed_alpha))  config_.relay.fixed_alpha  = 0.75;
    if (!std::isfinite(config_.relay.gamma0))       config_.relay.gamma0       = 0.25;
    if (!std::isfinite(config_.relay.gamma_min) || !std::isfinite(config_.relay.gamma_max)) {
        config_.relay.gamma_min = -0.30;
        config_.relay.gamma_max = 0.70;
    }
    if (config_.relay.gamma_min > config_.relay.gamma_max) {
        throw std::invalid_argument("RelayBPDecoder: gamma_min must be <= gamma_max");
    }
    if (config_.ensemble_size == 0u) {
        config_.ensemble_size = 1u;
    }
    if (!std::isfinite(config_.ensemble_delta) || config_.ensemble_delta < 0.0) {
        config_.ensemble_delta = 0.0;
    }
    base_seed_ = config_.relay.seed;
    const char* env_pt_en  = std::getenv("QLDPC_ENABLE_PRIORTILT");
    const char* env_pt_dis = std::getenv("QLDPC_DISABLE_PRIORTILT");
    prior_tilt_enabled_ = (env_pt_en && env_pt_en[0] == '1' && env_pt_en[1] == '\0') &&
                          !(env_pt_dis && env_pt_dis[0] == '1' && env_pt_dis[1] == '\0');
    const char* env_ap = std::getenv("QLDPC_DISABLE_ACTIVE_PRUNE");
    active_prune_enabled_ = !(env_ap && env_ap[0] == '1' && env_ap[1] == '\0');
    const char* env_fc = std::getenv("QLDPC_DISABLE_FAST_CONF_EXIT");
    fast_conf_exit_enabled_ = !(env_fc && env_fc[0] == '1' && env_fc[1] == '\0');
    const char* env_apex = std::getenv("QLDPC_DISABLE_APEX_BP");
    apex_bp_enabled_ = !(env_apex && env_apex[0] == '1' && env_apex[1] == '\0');
    tilt_counted_ = false;
    ws_.allocate(graph_, config_);
    if (config_.enable_feed || config_.feed_light_descent) {
        feed_plan_.build(graph_, 0u, {}, {}, base_seed_);
    } else {
        feed_plan_.clear();
    }
}

void RelayBPDecoder::set_observable_csr(std::size_t num_obs,
                                        std::span<const Index> mech_obs_ptr,
                                        std::span<const Index> mech_obs_idx) {
    const std::size_t n = graph_.num_vars();
    if (num_obs == 0u) {
        num_obs_ = 0u;
        obs_ptr_.clear();
        obs_idx_.clear();
        ws_.allocate_coset_obs_buffers(0u, n);
        ws_.feed_ws.allocate_obs_words(0u);
        if (config_.enable_feed || config_.feed_light_descent) {
            feed_plan_.build(graph_, 0u, {}, {}, base_seed_);
        }
        return;
    }
    if (mech_obs_ptr.size() != n + 1u) {
        throw std::invalid_argument("RelayBPDecoder::set_observable_csr: mech_obs_ptr size mismatch");
    }
    if (mech_obs_ptr.front() != 0u || mech_obs_ptr.back() != mech_obs_idx.size()) {
        throw std::invalid_argument("RelayBPDecoder::set_observable_csr: invalid CSR pointers");
    }
    for (std::size_t j = 0; j < n; ++j) {
        if (mech_obs_ptr[j] > mech_obs_ptr[j + 1u]) {
            throw std::invalid_argument("RelayBPDecoder::set_observable_csr: non-monotonic CSR ptr");
        }
    }
    for (Index r : mech_obs_idx) {
        if (static_cast<std::size_t>(r) >= num_obs) {
            throw std::out_of_range("RelayBPDecoder::set_observable_csr: observable index out of bounds");
        }
    }
    num_obs_ = num_obs;
    obs_ptr_.assign(mech_obs_ptr.begin(), mech_obs_ptr.end());
    obs_idx_.assign(mech_obs_idx.begin(), mech_obs_idx.end());
    ws_.allocate_coset_obs_buffers(num_obs_, n);
    ws_.feed_ws.allocate_obs_words(num_obs_);
    if (config_.enable_feed || config_.feed_light_descent) {
        feed_plan_.build(graph_, num_obs_, obs_ptr_, obs_idx_, base_seed_);
    }
}

std::uint32_t RelayBPDecoder::compute_syndrome_weight(std::span<const Bit> cand,
                                                      std::span<const Bit> target_syn) const noexcept {
    const std::size_t m = graph_.num_checks();
    const Index* __restrict row_ptr = graph_.csr_row_ptr().data();
    const Index* __restrict col_idx = graph_.csr_col_idx().data();
    const Bit*   __restrict cdata   = cand.data();
    const Bit*   __restrict tdata   = target_syn.data();

    std::uint32_t wt = 0;
    for (std::size_t c = 0; c < m; ++c) {
        Bit parity = 0;
        for (Index e = row_ptr[c]; e < row_ptr[c + 1]; ++e) {
            parity ^= (cdata[col_idx[e]] & 1u);
        }
        if (parity != (tdata[c] & 1u)) ++wt;
    }
    return wt;
}

Scalar RelayBPDecoder::compute_map_cost(std::span<const Bit> bits,
                                        std::span<const MsgScalar> prior_llrs) const noexcept {
    const std::size_t n = graph_.num_vars();
    Scalar cost = 0.0;
    const Bit*       __restrict b = bits.data();
    const MsgScalar* __restrict l = prior_llrs.data();
    for (std::size_t v = 0; v < n; ++v) {
        if (b[v]) cost += static_cast<Scalar>(l[v]);
    }
    return cost;
}

Scalar RelayBPDecoder::compute_abs_llr_weight(std::span<const Bit> bits,
                                              std::span<const MsgScalar> prior_llrs) const noexcept {
    const std::size_t n = graph_.num_vars();
    Scalar cost = 0.0;
    const Bit*       __restrict b = bits.data();
    const MsgScalar* __restrict l = prior_llrs.data();
    for (std::size_t v = 0; v < n; ++v) {
        if (b[v]) cost += std::fabs(static_cast<Scalar>(l[v]));
    }
    return cost;
}

double RelayBPDecoder::compute_abs_llr_weight_d(std::span<const Bit> bits,
                                                std::span<const Scalar> prior_llrs_d) const noexcept {
    const std::size_t n = graph_.num_vars();
    double cost = 0.0;
    const Bit*    __restrict b = bits.data();
    const Scalar* __restrict l = prior_llrs_d.data();
    for (std::size_t v = 0; v < n; ++v) {
        if (b[v] & 1u) cost += std::fabs(l[v]);
    }
    return cost;
}

std::uint64_t RelayBPDecoder::compute_obs_mask_and_hash(std::span<const Bit> sol,
                                                        std::uint64_t& hash_out) noexcept {
    const std::size_t n = graph_.num_vars();
    const Bit*   __restrict s   = sol.data();
    const Index* __restrict ptr = obs_ptr_.data();
    const Index* __restrict idx = obs_idx_.data();

    if (num_obs_ <= 64u) {
        std::uint64_t mask = 0ULL;
        for (std::size_t j = 0; j < n; ++j) {
            if (s[j] & 1u) {
                for (Index k = ptr[j]; k < ptr[j + 1u]; ++k) {
                    mask ^= (1ULL << static_cast<unsigned int>(idx[k]));
                }
            }
        }
        hash_out = splitmix64_mix(mask ^ 0xD6E8FEB86659FD93ULL);
        return mask;
    }

    const std::size_t nw = ws_.obs_words;
    std::uint64_t* __restrict wbuf = ws_.cur_obs_words.data();
    std::fill_n(wbuf, nw, 0ULL);
    for (std::size_t j = 0; j < n; ++j) {
        if (s[j] & 1u) {
            for (Index k = ptr[j]; k < ptr[j + 1u]; ++k) {
                const Index r = idx[k];
                wbuf[static_cast<std::size_t>(r) >> 6u] ^= (1ULL << (static_cast<unsigned int>(r) & 63u));
            }
        }
    }
    std::uint64_t h = 0xD6E8FEB86659FD93ULL;
    for (std::size_t w = 0; w < nw; ++w) {
        h ^= splitmix64_mix(wbuf[w] + (static_cast<std::uint64_t>(w) * 0x9E3779B97F4A7C15ULL));
    }
    hash_out = h;
    return h;
}

// -----------------------------------------------------------------------------
// Stage 0: Local Syndrome Preprocessor
// -----------------------------------------------------------------------------
Index RelayBPDecoder::run_stage0(std::span<const Bit> syndrome,
                                 std::span<Bit> correction_out,
                                 std::uint32_t syn_weight,
                                 std::uint64_t syn_hash,
                                 bool& resolved_out) noexcept {
    const std::size_t n = graph_.num_vars();
    if (syn_weight == 0) {
        std::fill_n(correction_out.data(), n, Bit{0});
        std::fill_n(ws_.hard.data(), n, Bit{0});
        std::fill_n(ws_.oscillation_count.data(), n, 0u);
        resolved_out = true;
        return kInvalidIndex;
    }
    if (config_.stage0.exact_lookup) {
        const Index v = ws_.s0_table.find_exact(graph_, syndrome, syn_hash, syn_weight);
        if (v != kInvalidIndex) {
            std::fill_n(correction_out.data(), n, Bit{0});
            std::fill_n(ws_.hard.data(), n, Bit{0});
            std::fill_n(ws_.oscillation_count.data(), n, 0u);
            correction_out[v] = 1u;
            ws_.hard[v] = 1u;
            resolved_out = true;
            return v;
        }
    }
    resolved_out = false;
    return kInvalidIndex;
}

void RelayBPDecoder::apply_stage0_llr_hints(std::span<const Bit> syndrome) noexcept {
    const std::size_t n = graph_.num_vars();
    const Index* __restrict csc_ptr = graph_.csc_col_ptr().data();
    const Index* __restrict csc_row = graph_.csc_row_idx().data();
    const Bit*   __restrict syn     = syndrome.data();
    MsgScalar*   __restrict p_f     = ws_.prior_f.data();
    const MsgScalar clip  = static_cast<MsgScalar>(config_.stage1.llr_clip);
    const MsgScalar scale = static_cast<MsgScalar>(config_.stage0.hint_strength);

    for (std::size_t v = 0; v < n; ++v) {
        const Index start = csc_ptr[v];
        const Index end   = csc_ptr[v + 1];
        if (start == end) continue;
        std::uint32_t unsat = 0;
        for (Index k = start; k < end; ++k) {
            unsat += (syn[csc_row[k]] & 1u);
        }
        if (unsat > 0) {
            const MsgScalar frac = static_cast<MsgScalar>(unsat) / static_cast<MsgScalar>(end - start);
            if (frac >= 0.5f) {
                p_f[v] = clip_f(p_f[v] - scale * frac, clip);
            }
        }
    }
}

// -----------------------------------------------------------------------------
// v8.0.0: O(1) Incremental Check-Parity Synchronization Helpers
// -----------------------------------------------------------------------------
void RelayBPDecoder::sync_check_parity(std::span<const Bit> syndrome,
                                       std::span<const Bit> hard) noexcept {
    const std::size_t m = graph_.num_checks();
    const std::size_t n = graph_.num_vars();
    const Bit* __restrict syn = syndrome.data();
    const Bit* __restrict h   = hard.data();
    std::uint8_t* __restrict cp = ws_.check_parity.data();

    bool any_one = false;
    for (std::size_t v = 0u; v < n; ++v) {
        if (h[v] & 1u) {
            any_one = true;
            break;
        }
    }

    std::uint32_t unsat = 0u;
    if (!any_one) {
        for (std::size_t c = 0u; c < m; ++c) {
            const std::uint8_t p = static_cast<std::uint8_t>(syn[c] & 1u);
            cp[c] = p;
            unsat += p;
        }
    } else {
        const Index* __restrict row_ptr = graph_.csr_row_ptr().data();
        if (graph_.has_u16_cols()) {
            const std::uint16_t* __restrict col16 = graph_.csr_col_idx_u16().data();
            for (std::size_t c = 0u; c < m; ++c) {
                std::uint8_t p = static_cast<std::uint8_t>(syn[c] & 1u);
                for (Index e = row_ptr[c]; e < row_ptr[c + 1u]; ++e) {
                    p ^= static_cast<std::uint8_t>(h[col16[e]] & 1u);
                }
                cp[c] = p;
                unsat += p;
            }
        } else {
            const Index* __restrict col32 = graph_.csr_col_idx().data();
            for (std::size_t c = 0u; c < m; ++c) {
                std::uint8_t p = static_cast<std::uint8_t>(syn[c] & 1u);
                for (Index e = row_ptr[c]; e < row_ptr[c + 1u]; ++e) {
                    p ^= static_cast<std::uint8_t>(h[col32[e]] & 1u);
                }
                cp[c] = p;
                unsat += p;
            }
        }
    }
    ws_.unsat_checks  = unsat;
    ws_.parity_synced = true;
}

void RelayBPDecoder::apply_flipped_vars_parity(std::uint32_t flipped_count) noexcept {
    const Index* __restrict csc_ptr = graph_.csc_col_ptr().data();
    const Index* __restrict csc_row = graph_.csc_row_idx().data();
    const Index* __restrict flp     = ws_.flipped_vars.data();
    std::uint8_t* __restrict cp     = ws_.check_parity.data();
    std::uint32_t unsat = ws_.unsat_checks;
    for (std::uint32_t i = 0u; i < flipped_count; ++i) {
        const Index v = flp[i];
        const Index ck0 = csc_ptr[v];
        const Index ck1 = csc_ptr[v + 1u];
        for (Index ck = ck0; ck < ck1; ++ck) {
            const Index cc = csc_row[ck];
            const std::uint8_t np = static_cast<std::uint8_t>(cp[cc] ^ 1u);
            cp[cc] = np;
            if (np) {
                ++unsat;
            } else {
                --unsat;
            }
        }
    }
    ws_.unsat_checks = unsat;
}

// -----------------------------------------------------------------------------
// Fast-Path Single Check/Var Iteration (Cache-Optimal Float CSR/CSC)
// -----------------------------------------------------------------------------
bool RelayBPDecoder::run_dmem_check_var_iter(MsgScalar alpha,
                                             std::span<const Bit> syndrome,
                                             MsgScalar clip,
                                             bool use_memory,
                                             bool skip_q_update_if_converged,
                                             std::uint32_t& flips_this_iter_out,
                                             std::uint32_t& total_flips_io) noexcept {
    const std::size_t m   = graph_.num_checks();
    const std::size_t n   = graph_.num_vars();
    const std::size_t nnz = graph_.num_edges();

    const Index*     __restrict row_ptr    = graph_.csr_row_ptr().data();
    const Index*     __restrict col_idx    = graph_.csr_col_idx().data();
    const Index*     __restrict csc_ptr    = graph_.csc_col_ptr().data();
    const Index*     __restrict csc_to_csr = graph_.csc_to_csr().data();
    const Bit*       __restrict syn        = syndrome.data();
    const MsgScalar* __restrict prior      = ws_.prior_f.data();

    MsgScalar*       __restrict r      = ws_.r_msg.data();
    MsgScalar*       __restrict q      = ws_.q_msg.data();
    MsgScalar*       __restrict post   = ws_.posterior.data();
    MsgScalar*       __restrict prev_p = ws_.prev_posterior.data();
    MsgScalar*       __restrict eff_p  = ws_.eff_prior.data();
    const MsgScalar* __restrict gam    = ws_.gamma.data();
    Bit*             __restrict hard   = ws_.hard.data();
    Bit*             __restrict prev_h = ws_.prev_hard.data();
    std::uint32_t*   __restrict osc    = ws_.oscillation_count.data();

    const bool track_osc = config_.track_oscillations;

    // v8.0.0 APEX Core: fused runtime-dispatched C2V + CSR scatter-accumulate + O(1) parity.
    if (apex_bp_enabled_) {
        if (!ws_.parity_synced) {
            sync_check_parity(syndrome, ws_.prev_hard);
        }
        const std::uint32_t flips_iter = graph_.has_u16_cols()
            ? simd::flooding_c2v_scatter_f32_u16(
                  m, n, row_ptr, graph_.csr_col_idx_u16().data(), syn,
                  prior, prev_p, gam, eff_p, q, r, post,
                  hard, prev_h, osc, ws_.flipped_vars.data(),
                  alpha, clip, use_memory, track_osc)
            : simd::flooding_c2v_scatter_f32_u32(
                  m, n, row_ptr, col_idx, syn,
                  prior, prev_p, gam, eff_p, q, r, post,
                  hard, prev_h, osc, ws_.flipped_vars.data(),
                  alpha, clip, use_memory, track_osc);

        apply_flipped_vars_parity(flips_iter);
        flips_this_iter_out = flips_iter;
        total_flips_io += flips_iter;

        const bool converged = (flips_iter > 0u) && (ws_.unsat_checks == 0u);
        if (converged && skip_q_update_if_converged) {
            return true;
        }
        if (use_memory) {
            simd::clamp_f32(prev_p, post, n, clip);
        }
        if (graph_.has_u16_cols()) {
            simd::flooding_q_update_f32_u16(nnz, graph_.csr_col_idx_u16().data(), post, r, q, clip);
        } else {
            simd::flooding_q_update_f32_u32(nnz, col_idx, post, r, q, clip);
        }
        return converged;
    }

    // Legacy v7.3.0 fallback (enabled via QLDPC_DISABLE_APEX_BP=1 for A/B benchmarking).
    // 1. Check-to-variable update (sequential scan over flat CSR).
    for (std::size_t c = 0; c < m; ++c) {
        const Index start = row_ptr[c];
        const Index end   = row_ptr[c + 1];
        const Index deg   = end - start;
        if (deg == 0) continue;

        // Exact handling for isolated degree-1 checks (avoids 0.0f * +Inf = NaN).
        if (deg == 1) {
            r[start] = (syn[c] & 1u) ? -clip : clip;
            continue;
        }

        // Vectorized 16-lane AVX-512F / 8-lane AVX2 FP32 check-to-variable update (zero stack spill).
        int prod_sign = (syn[c] & 1u) ? -1 : 1;
        MsgScalar min1 = clip;
        MsgScalar min2 = clip;
        std::size_t min1_off = 0u;

        simd::min12_sign_f32(q + start, static_cast<std::size_t>(deg), clip,
                             prod_sign, min1, min2, min1_off);

        const MsgScalar scaled_min1 = std::isfinite(min1) ? clip_f(alpha * min1, clip) : clip;
        const MsgScalar scaled_min2 = std::isfinite(min2) ? clip_f(alpha * min2, clip) : clip;

        simd::c2v_write_f32(r + start, q + start, static_cast<std::size_t>(deg),
                            prod_sign, scaled_min1, scaled_min2, min1_off);
    }

    // 2. Variable-node posterior accumulation (sequential CSC) + hard decision.
    std::uint32_t flips_iter = 0;
    for (std::size_t v = 0; v < n; ++v) {
        MsgScalar base = prior[v];
        if (use_memory) {
            const MsgScalar g = gam[v];
            base = clip_f((1.0f - g) * base + g * prev_p[v], clip);
            eff_p[v] = base;
        }

        MsgScalar acc = base;
        const Index k_start = csc_ptr[v];
        const Index k_end   = csc_ptr[v + 1];
        for (Index k = k_start; k < k_end; ++k) {
            acc += r[csc_to_csr[k]];
        }
        if (!std::isfinite(acc)) acc = clip_f(acc, clip);
        post[v] = acc;

        const Bit h_new = (acc < 0.0f) ? 1u : 0u;
        if (h_new != prev_h[v]) {
            ++flips_iter;
            if (track_osc) ++osc[v];
        }
        prev_h[v] = h_new;
        hard[v]   = h_new;
    }

    flips_this_iter_out = flips_iter;
    total_flips_io += flips_iter;

    // 3. Early syndrome check BEFORE wasting an extrinsic q[e] pass on converged shots.
    bool converged = false;
    if (flips_iter > 0) {
        converged = graph_.satisfies_syndrome(ws_.hard, syndrome);
    }

    if (converged && skip_q_update_if_converged) {
        return true;
    }

    if (use_memory) {
        for (std::size_t v = 0; v < n; ++v) {
            prev_p[v] = clip_f(post[v], clip);
        }
    }

    for (std::size_t e = 0; e < nnz; ++e) {
        q[e] = clip_f(post[col_idx[e]] - r[e], clip);
    }

    return converged;
}

// -----------------------------------------------------------------------------
// Row-Wise Serial (Layered) Normalized Min-Sum BP Iteration
// Updates posterior[v] immediately after each check row (~2x faster convergence,
// runtime-dispatched full SIMD row sweep + dynamic L1 scratch + O(1) parity).
// -----------------------------------------------------------------------------
bool RelayBPDecoder::run_layered_check_iter(MsgScalar alpha,
                                            std::span<const Bit> syndrome,
                                            MsgScalar clip,
                                            bool /*use_memory*/,
                                            std::uint32_t& flips_this_iter_out,
                                            std::uint32_t& total_flips_io) noexcept {
    const std::size_t m = graph_.num_checks();

    const Index* __restrict row_ptr = graph_.csr_row_ptr().data();
    const Index* __restrict col_idx = graph_.csr_col_idx().data();
    const Bit*   __restrict syn     = syndrome.data();

    MsgScalar*     __restrict r    = ws_.r_msg.data();
    MsgScalar*     __restrict q    = ws_.q_msg.data();
    MsgScalar*     __restrict post = ws_.posterior.data();
    Bit*           __restrict hard = ws_.hard.data();
    std::uint32_t* __restrict osc  = ws_.oscillation_count.data();

    const bool track_osc = config_.track_oscillations;

    // v8.0.0 APEX Core: runtime-dispatched full layered SIMD kernel + O(1) incremental parity.
    if (apex_bp_enabled_) {
        if (!ws_.parity_synced) {
            sync_check_parity(syndrome, ws_.hard);
        }
        const Index* __restrict csc_ptr = graph_.csc_col_ptr().data();
        const Index* __restrict csc_row = graph_.csc_row_idx().data();
        const std::uint32_t flips_iter = graph_.has_u16_cols()
            ? simd::layered_check_iter_f32_u16(
                  m, row_ptr, graph_.csr_col_idx_u16().data(), syn,
                  csc_ptr, csc_row, r, ws_.row_q_scratch.data(), post,
                  hard, osc, ws_.check_parity.data(), ws_.unsat_checks,
                  alpha, clip, track_osc)
            : simd::layered_check_iter_f32_u32(
                  m, row_ptr, col_idx, syn,
                  csc_ptr, csc_row, r, ws_.row_q_scratch.data(), post,
                  hard, osc, ws_.check_parity.data(), ws_.unsat_checks,
                  alpha, clip, track_osc);

        flips_this_iter_out = flips_iter;
        total_flips_io += flips_iter;
        if (flips_iter == 0u) return false;
        return ws_.unsat_checks == 0u;
    }

    // Legacy v7.3.0 fallback (enabled via QLDPC_DISABLE_APEX_BP=1 for A/B benchmarking).
    std::uint32_t flips_iter = 0;

    constexpr Index kStackDeg = 128;
    MsgScalar q_local[kStackDeg];

    // Branchless min/max clamp (inputs are guaranteed finite because ws_.prior_f and clip are sanitized).
    auto fast_clip = [](MsgScalar x, MsgScalar limit) noexcept -> MsgScalar {
        return (x > limit) ? limit : ((x < -limit) ? -limit : x);
    };

    for (std::size_t c = 0; c < m; ++c) {
        const Index start = row_ptr[c];
        const Index end   = row_ptr[c + 1];
        const Index deg   = end - start;
        if (deg == 0) continue;

        // Exact isolated degree-1 check handling (avoids 0.0f * +Inf = NaN).
        if (deg == 1) {
            const Index v = col_idx[start];
            const MsgScalar qv = fast_clip(post[v] - r[start], clip);
            const MsgScalar rn = (syn[c] & 1u) ? -clip : clip;
            const MsgScalar pn = fast_clip(qv + rn, clip);
            r[start] = rn;
            post[v]  = pn;
            const Bit h_new = (pn < 0.0f) ? 1u : 0u;
            if (h_new != hard[v]) {
                hard[v] = h_new;
                ++flips_iter;
                if (track_osc) ++osc[v];
            }
            continue;
        }

        int prod_sign = (syn[c] & 1u) ? -1 : 1;
        MsgScalar min1 = clip;
        MsgScalar min2 = clip;
        Index min1_off = 0;

        if (deg <= kStackDeg) {
            for (Index d = 0; d < deg; ++d) {
                const Index e = start + d;
                const MsgScalar qv = fast_clip(post[col_idx[e]] - r[e], clip);
                q_local[d] = qv;
                if (qv < 0.0f) prod_sign = -prod_sign;
                const MsgScalar mag = (qv < 0.0f) ? -qv : qv;
                if (mag < min1) {
                    min2 = min1;
                    min1 = mag;
                    min1_off = d;
                } else if (mag < min2) {
                    min2 = mag;
                }
            }

            const MsgScalar scaled_min1 = alpha * min1;
            const MsgScalar scaled_min2 = alpha * min2;

            for (Index d = 0; d < deg; ++d) {
                const Index e = start + d;
                const Index v = col_idx[e];
                const MsgScalar qv = q_local[d];
                const int sign_e = (qv < 0.0f) ? -prod_sign : prod_sign;
                const MsgScalar mag = (d == min1_off) ? scaled_min2 : scaled_min1;
                const MsgScalar rn = (sign_e < 0) ? -mag : mag;
                const MsgScalar pn = fast_clip(qv + rn, clip);
                r[e]    = rn;
                post[v] = pn;

                const Bit h_new = (pn < 0.0f) ? 1u : 0u;
                if (h_new != hard[v]) {
                    hard[v] = h_new;
                    ++flips_iter;
                    if (track_osc) ++osc[v];
                }
            }
        } else {
            for (Index e = start; e < end; ++e) {
                const MsgScalar qv = fast_clip(post[col_idx[e]] - r[e], clip);
                q[e] = qv;
                if (qv < 0.0f) prod_sign = -prod_sign;
                const MsgScalar mag = (qv < 0.0f) ? -qv : qv;
                if (mag < min1) {
                    min2 = min1;
                    min1 = mag;
                    min1_off = e;
                } else if (mag < min2) {
                    min2 = mag;
                }
            }

            const MsgScalar scaled_min1 = alpha * min1;
            const MsgScalar scaled_min2 = alpha * min2;

            for (Index e = start; e < end; ++e) {
                const Index v = col_idx[e];
                const MsgScalar qv = q[e];
                const int sign_e = (qv < 0.0f) ? -prod_sign : prod_sign;
                const MsgScalar mag = (e == min1_off) ? scaled_min2 : scaled_min1;
                const MsgScalar rn = (sign_e < 0) ? -mag : mag;
                const MsgScalar pn = fast_clip(qv + rn, clip);
                r[e]    = rn;
                post[v] = pn;

                const Bit h_new = (pn < 0.0f) ? 1u : 0u;
                if (h_new != hard[v]) {
                    hard[v] = h_new;
                    ++flips_iter;
                    if (track_osc) ++osc[v];
                }
            }
        }
    }

    flips_this_iter_out = flips_iter;
    total_flips_io += flips_iter;

    if (flips_iter == 0) return false;
    return graph_.satisfies_syndrome(ws_.hard, syndrome);
}

// -----------------------------------------------------------------------------
// Stage 1: Adaptive-Damped Normalized Min-Sum BP (Layered default / Flooding)
// -----------------------------------------------------------------------------
bool RelayBPDecoder::run_stage1_nms(std::span<const Bit> syndrome,
                                    std::uint32_t& iters_out,
                                    std::uint32_t& flips_out,
                                    std::uint32_t& best_syn_wt_io) noexcept {
    const std::size_t n   = graph_.num_vars();
    const std::size_t nnz = graph_.num_edges();
    const Index*     __restrict col_idx = graph_.csr_col_idx().data();
    const MsgScalar* __restrict prior_f = ws_.prior_f.data();
    const MsgScalar clip = static_cast<MsgScalar>(config_.stage1.llr_clip);
    const MsgScalar fixed_alpha = static_cast<MsgScalar>(config_.stage1.fixed_alpha);
    const bool adaptive = config_.stage1.adaptive_alpha;
    const bool layered  = (config_.stage1.schedule == BPSchedule::Layered);
    const std::uint32_t stall_lim = config_.stage1.stall_limit;

    std::fill_n(ws_.r_msg.data(), nnz, 0.0f);
    if (!layered) {
        for (std::size_t e = 0; e < nnz; ++e) {
            ws_.q_msg[e] = prior_f[col_idx[e]];
        }
    }
    for (std::size_t v = 0; v < n; ++v) {
        const MsgScalar p = prior_f[v];
        ws_.posterior[v]         = p;
        ws_.prev_posterior[v]    = p;
        ws_.best_posterior[v]    = p;
        const Bit h0 = (p < 0.0f) ? 1u : 0u;
        ws_.hard[v]              = h0;
        ws_.prev_hard[v]         = h0;
        ws_.best_syn_hard[v]     = h0;
        ws_.oscillation_count[v] = 0u;
    }
    if (apex_bp_enabled_) {
        sync_check_parity(syndrome, ws_.hard);
    } else {
        ws_.parity_synced = false;
    }

    iters_out = 0;
    flips_out = 0;
    tilt_counted_ = false;
    std::uint32_t no_flip_streak = 0;
    const std::uint32_t max_it = config_.stage1.max_iter;
    const bool count_tilt = prior_tilt_enabled_ && !layered && (max_it > 0u);
    const std::uint32_t tilt_start = (max_it > DecodeWorkspace::kPriorTiltWindow)
        ? (max_it - (DecodeWorkspace::kPriorTiltWindow - 1u))
        : 1u;

    for (std::uint32_t iter = 1; iter <= max_it; ++iter) {
        if (count_tilt && iter >= tilt_start && !tilt_counted_) {
            std::fill_n(ws_.tilt_flips.data(), n, std::uint8_t{0});
            std::copy_n(ws_.prev_hard.data(), n, ws_.tilt_prev_hard.data());
            tilt_counted_ = true;
        }
        const MsgScalar alpha = adaptive
            ? (iter < ws_.alpha_lut.size() ? ws_.alpha_lut[iter] : 1.0f)
            : fixed_alpha;
        std::uint32_t flips_iter = 0;
        const bool ok = layered
            ? run_layered_check_iter(alpha, syndrome, clip, /*use_memory=*/false, flips_iter, flips_out)
            : run_dmem_check_var_iter(alpha,
                                      syndrome,
                                      clip,
                                      /*use_memory=*/false,
                                      /*skip_q_update_if_converged=*/true,
                                      flips_iter,
                                      flips_out);
        iters_out = iter;
        if (ok) return true;

        if (tilt_counted_) {
            std::uint8_t* __restrict tf = ws_.tilt_flips.data();
            Bit* __restrict tph = ws_.tilt_prev_hard.data();
            const Bit* __restrict cur_h = ws_.hard.data();
            for (std::size_t v = 0; v < n; ++v) {
                const Bit h = cur_h[v];
                if (h != tph[v]) {
                    if (tf[v] < 255u) ++tf[v];
                    tph[v] = h;
                }
            }
        }

        if (flips_iter == 0) {
            if (stall_lim > 0 && ++no_flip_streak >= stall_lim) break;
        } else {
            no_flip_streak = 0;
            const std::uint32_t wt = (apex_bp_enabled_ && ws_.parity_synced)
                ? ws_.unsat_checks
                : compute_syndrome_weight(ws_.hard, syndrome);
            if (wt < best_syn_wt_io) {
                best_syn_wt_io = wt;
                std::copy_n(ws_.hard.data(), n, ws_.best_syn_hard.data());
                std::copy_n(ws_.posterior.data(), n, ws_.best_posterior.data());
            }
        }
    }
    return false;
}

// -----------------------------------------------------------------------------
// v7.2.0 Phase B: PriorTilt (arXiv:2611.13373) Sparse Oscillating-Node Fast-Path
// Strictly syndrome-verified (H * e == s); always restores original priors.
// -----------------------------------------------------------------------------
bool RelayBPDecoder::try_prior_tilt(std::span<const Bit> syndrome,
                                    std::uint32_t member_id,
                                    MsgScalar clip,
                                    std::uint32_t& iters_io,
                                    std::uint32_t& flips_io) noexcept {
    if (!prior_tilt_enabled_ || !tilt_counted_ ||
        config_.stage1.schedule != BPSchedule::Flooding) {
        return false;
    }
    const std::size_t n = graph_.num_vars();
    const std::size_t m = graph_.num_checks();
    if (n == 0u || m == 0u || ws_.tilt_flips.size() < n) {
        return false;
    }

    const std::uint32_t target_k = std::clamp<std::uint32_t>(
        static_cast<std::uint32_t>((n + 199u) / 200u),
        2u,
        DecodeWorkspace::kPriorTiltMaxK);

    struct TiltPick {
        Index        var;
        std::uint8_t flips;
        float        abs_post;
    };
    auto better_pick = [](const TiltPick& a, const TiltPick& b) noexcept -> bool {
        if (a.flips != b.flips) return a.flips > b.flips;
        if (a.abs_post != b.abs_post) return a.abs_post < b.abs_post;
        return a.var < b.var;
    };

    TiltPick top[DecodeWorkspace::kPriorTiltMaxK]{};
    std::uint32_t top_n = 0u;

    const std::uint8_t* __restrict tf   = ws_.tilt_flips.data();
    const MsgScalar*    __restrict post = ws_.posterior.data();
    for (std::size_t v = 0; v < n; ++v) {
        const std::uint8_t fc = tf[v];
        if (fc == 0u) continue;
        const TiltPick cand{static_cast<Index>(v), fc, std::fabs(post[v])};
        if (top_n == target_k && !better_pick(cand, top[top_n - 1u])) {
            continue;
        }
        std::uint32_t pos = (top_n < target_k) ? top_n++ : (target_k - 1u);
        while (pos > 0u && better_pick(cand, top[pos - 1u])) {
            top[pos] = top[pos - 1u];
            --pos;
        }
        top[pos] = cand;
    }
    if (top_n == 0u) {
        return false;
    }

    // Save state that could otherwise perturb Stage 2/3 if this 6-iter trial misses.
    std::copy_n(ws_.posterior.data(), n, ws_.prev_posterior.data());
    std::copy_n(ws_.hard.data(), n, ws_.tilt_prev_hard.data());
    const Xoshiro256StarStar rng_snap = ws_.rng;

    const Index* __restrict csc_ptr    = graph_.csc_col_ptr().data();
    const Index* __restrict csc_to_csr = graph_.csc_to_csr().data();
    MsgScalar saved_priors[DecodeWorkspace::kPriorTiltMaxK]{};

    const std::uint64_t mem_salt = static_cast<std::uint64_t>(member_id + 1u) * 0x9E3779B97F4A7C15ULL;
    for (std::uint32_t k = 0u; k < top_n; ++k) {
        const Index v = top[k].var;
        const MsgScalar orig_p = ws_.prior_f[v];
        saved_priors[k] = orig_p;
        const float abs_p = std::fabs(orig_p);
        const MsgScalar mag = std::max(1.25f, 0.35f * abs_p);
        const bool neg = (((ws_.rng.next_u64() ^ mem_salt) & 1ULL) != 0ULL);
        const MsgScalar tilted = clip_f(orig_p + (neg ? -mag : mag), clip);
        ws_.prior_f[v] = tilted;
        const MsgScalar p_delta = tilted - orig_p;
        for (Index ek = csc_ptr[v]; ek < csc_ptr[v + 1u]; ++ek) {
            const Index e = csc_to_csr[ek];
            ws_.q_msg[e] = clip_f(ws_.q_msg[e] + p_delta, clip);
        }
    }

    const MsgScalar tilt_alpha = config_.stage1.adaptive_alpha
        ? (ws_.alpha_lut.size() > 1u ? ws_.alpha_lut.back() : 1.0f)
        : static_cast<MsgScalar>(config_.stage1.fixed_alpha);

    if (apex_bp_enabled_) {
        sync_check_parity(syndrome, ws_.prev_hard);
    } else {
        ws_.parity_synced = false;
    }
    bool converged = false;
    for (std::uint32_t ti = 1u; ti <= DecodeWorkspace::kPriorTiltMaxIters; ++ti) {
        std::uint32_t flips_iter = 0u;
        const bool ok = run_dmem_check_var_iter(tilt_alpha,
                                                syndrome,
                                                clip,
                                                /*use_memory=*/false,
                                                /*skip_q_update_if_converged=*/true,
                                                flips_iter,
                                                flips_io);
        ++iters_io;
        if (ok && graph_.satisfies_syndrome(ws_.hard, syndrome)) {
            converged = true;
            break;
        }
    }

    // ALWAYS restore original priors immediately.
    for (std::uint32_t k = 0u; k < top_n; ++k) {
        ws_.prior_f[top[k].var] = saved_priors[k];
    }

    if (!converged) {
        std::copy_n(ws_.prev_posterior.data(), n, ws_.posterior.data());
        std::copy_n(ws_.tilt_prev_hard.data(), n, ws_.hard.data());
        std::copy_n(ws_.tilt_prev_hard.data(), n, ws_.prev_hard.data());
        ws_.rng = rng_snap;
        if (apex_bp_enabled_) {
            sync_check_parity(syndrome, ws_.hard);
        } else {
            ws_.parity_synced = false;
        }
        return false;
    }
    return true;
}

// -----------------------------------------------------------------------------
// v7.3.0: Active-Syndrome 2-Hop Subgraph Pruning (num_vars >= 12000)
// Strictly O(active) epoch-stamped expansion + <=12 local layered NMS iters +
// exact full-graph syndrome check (H * e == s with e[inactive] = 0).
// -----------------------------------------------------------------------------
bool RelayBPDecoder::run_active_subgraph_bp(std::span<const Bit> syndrome,
                                            bool fill_full_posterior,
                                            std::uint32_t& iters_out,
                                            std::uint32_t& flips_out) noexcept {
    iters_out = 0u;
    flips_out = 0u;
    if (!active_prune_enabled_ || config_.stage1.max_iter == 0u) {
        return false;
    }
    const std::size_t n = graph_.num_vars();
    const std::size_t m = graph_.num_checks();
    if (n < DecodeWorkspace::kActivePruneMinVars || m == 0u ||
        ws_.active_var_stamp.size() < n || ws_.active_check_stamp.size() < m) {
        return false;
    }

    if (ws_.active_stamp_epoch == std::numeric_limits<std::uint32_t>::max()) {
        std::fill(ws_.active_check_stamp.begin(), ws_.active_check_stamp.end(), 0u);
        std::fill(ws_.active_var_stamp.begin(), ws_.active_var_stamp.end(), 0u);
        ws_.active_stamp_epoch = 0u;
    }
    const std::uint32_t epoch = ++ws_.active_stamp_epoch;

    const Index* __restrict row_ptr = graph_.csr_row_ptr().data();
    const Index* __restrict col_idx = graph_.csr_col_idx().data();
    const Index* __restrict csc_ptr = graph_.csc_col_ptr().data();
    const Index* __restrict csc_row = graph_.csc_row_idx().data();
    const Bit*   __restrict syn     = syndrome.data();

    auto& a_checks = ws_.active_checks;
    auto& a_vars   = ws_.active_vars;
    std::uint32_t* __restrict c_stamp = ws_.active_check_stamp.data();
    std::uint32_t* __restrict v_stamp = ws_.active_var_stamp.data();

    a_checks.clear();
    a_vars.clear();

    // Hop 0: all unsatisfied checks (deterministic ascending order).
    for (std::size_t c = 0u; c < m; ++c) {
        if (syn[c] & 1u) {
            c_stamp[c] = epoch;
            a_checks.push_back(static_cast<Index>(c));
        }
    }
    if (a_checks.empty()) {
        return false;
    }
    const std::size_t hop0_checks_end = a_checks.size();
    const std::size_t half_n = n / 2u;

    // Hop 1 vars: incident to unsatisfied checks.
    for (std::size_t ci = 0u; ci < hop0_checks_end; ++ci) {
        const Index c = a_checks[ci];
        for (Index e = row_ptr[c]; e < row_ptr[c + 1u]; ++e) {
            const Index v = col_idx[e];
            if (v_stamp[v] != epoch) {
                v_stamp[v] = epoch;
                a_vars.push_back(v);
                if (a_vars.size() >= half_n) {
                    return false;
                }
            }
        }
    }
    const std::size_t hop1_vars_end = a_vars.size();

    // Hop 1 checks: incident to Hop-1 vars.
    for (std::size_t vi = 0u; vi < hop1_vars_end; ++vi) {
        const Index v = a_vars[vi];
        for (Index k = csc_ptr[v]; k < csc_ptr[v + 1u]; ++k) {
            const Index c = csc_row[k];
            if (c_stamp[c] != epoch) {
                c_stamp[c] = epoch;
                a_checks.push_back(c);
            }
        }
    }
    const std::size_t hop1_checks_end = a_checks.size();

    // Hop 2 vars: incident to Hop-1 checks.
    for (std::size_t ci = hop0_checks_end; ci < hop1_checks_end; ++ci) {
        const Index c = a_checks[ci];
        for (Index e = row_ptr[c]; e < row_ptr[c + 1u]; ++e) {
            const Index v = col_idx[e];
            if (v_stamp[v] != epoch) {
                v_stamp[v] = epoch;
                a_vars.push_back(v);
                if (a_vars.size() >= half_n) {
                    return false;
                }
            }
        }
    }
    if (a_vars.empty() || a_vars.size() >= half_n) {
        return false;
    }

    const MsgScalar clip = static_cast<MsgScalar>(config_.stage1.llr_clip);
    const MsgScalar fixed_alpha = static_cast<MsgScalar>(config_.stage1.fixed_alpha);
    const bool adaptive = config_.stage1.adaptive_alpha;
    const MsgScalar* __restrict prior_f = ws_.prior_f.data();
    MsgScalar*       __restrict post    = ws_.active_post.data();
    Bit*             __restrict ahard   = ws_.active_hard.data();
    MsgScalar*       __restrict r       = ws_.r_msg.data();
    MsgScalar*       __restrict q       = ws_.q_msg.data();

    for (Index v : a_vars) {
        const MsgScalar p = prior_f[v];
        post[v]  = p;
        ahard[v] = (p < 0.0f) ? 1u : 0u;
    }
    for (Index c : a_checks) {
        for (Index e = row_ptr[c]; e < row_ptr[c + 1u]; ++e) {
            r[e] = 0.0f;
        }
    }

    auto verify_active_full_syndrome = [&]() noexcept -> bool {
        if (ws_.active_parity_epoch == std::numeric_limits<std::uint32_t>::max()) {
            std::fill(ws_.active_parity_stamp.begin(), ws_.active_parity_stamp.end(), 0u);
            ws_.active_parity_epoch = 0u;
        }
        const std::uint32_t p_epoch = ++ws_.active_parity_epoch;
        std::uint32_t* __restrict p_stamp = ws_.active_parity_stamp.data();
        std::uint8_t*  __restrict p_val   = ws_.active_parity.data();
        auto& touched = ws_.active_touched_checks;
        touched.clear();

        for (Index v : a_vars) {
            if ((ahard[v] & 1u) == 0u) continue;
            for (Index k = csc_ptr[v]; k < csc_ptr[v + 1u]; ++k) {
                const Index c = csc_row[k];
                if (p_stamp[c] != p_epoch) {
                    p_stamp[c] = p_epoch;
                    p_val[c]   = 1u;
                    touched.push_back(c);
                } else {
                    p_val[c] ^= 1u;
                }
            }
        }
        // Every syndrome[c] == 1 check is in a_checks (Hop 0).
        for (Index c : a_checks) {
            const std::uint8_t par = (p_stamp[c] == p_epoch) ? p_val[c] : std::uint8_t{0};
            if ((syn[c] & 1u) != par) return false;
        }
        // Boundary checks outside a_checks have syndrome[c] == 0 and must have even parity.
        for (Index c : touched) {
            if (c_stamp[c] != epoch && (p_val[c] & 1u) != 0u) {
                return false;
            }
        }
        return true;
    };

    auto fast_clip = [](MsgScalar x, MsgScalar limit) noexcept -> MsgScalar {
        return (x > limit) ? limit : ((x < -limit) ? -limit : x);
    };

    constexpr Index kStackDeg = 128;
    MsgScalar q_local[kStackDeg];
    const std::uint32_t max_burst = std::min<std::uint32_t>(
        DecodeWorkspace::kActivePruneMaxIters,
        config_.stage1.max_iter);

    bool converged = false;
    for (std::uint32_t iter = 1u; iter <= max_burst; ++iter) {
        const MsgScalar alpha = adaptive
            ? (iter < ws_.alpha_lut.size() ? ws_.alpha_lut[iter] : 1.0f)
            : fixed_alpha;
        std::uint32_t flips_iter = 0u;

        for (Index c : a_checks) {
            const Index start = row_ptr[c];
            const Index end   = row_ptr[c + 1u];
            const Index deg   = end - start;
            if (deg == 0) continue;

            if (deg == 1) {
                const Index v = col_idx[start];
                if (v_stamp[v] == epoch) {
                    const MsgScalar qv = fast_clip(post[v] - r[start], clip);
                    const MsgScalar rn = (syn[c] & 1u) ? -clip : clip;
                    const MsgScalar pn = fast_clip(qv + rn, clip);
                    r[start] = rn;
                    post[v]  = pn;
                    const Bit h_new = (pn < 0.0f) ? 1u : 0u;
                    if (h_new != ahard[v]) {
                        ahard[v] = h_new;
                        ++flips_iter;
                    }
                }
                continue;
            }

            int prod_sign = (syn[c] & 1u) ? -1 : 1;
            MsgScalar min1 = clip;
            MsgScalar min2 = clip;
            Index min1_off = 0;

            if (deg <= kStackDeg) {
                for (Index d = 0; d < deg; ++d) {
                    const Index e = start + d;
                    const Index v = col_idx[e];
                    const MsgScalar qv = (v_stamp[v] == epoch)
                        ? fast_clip(post[v] - r[e], clip)
                        : fast_clip(prior_f[v], clip);
                    q_local[d] = qv;
                    if (qv < 0.0f) prod_sign = -prod_sign;
                    const MsgScalar mag = (qv < 0.0f) ? -qv : qv;
                    if (mag < min1) {
                        min2 = min1;
                        min1 = mag;
                        min1_off = d;
                    } else if (mag < min2) {
                        min2 = mag;
                    }
                }

                const MsgScalar scaled_min1 = alpha * min1;
                const MsgScalar scaled_min2 = alpha * min2;

                for (Index d = 0; d < deg; ++d) {
                    const Index e = start + d;
                    const Index v = col_idx[e];
                    const MsgScalar qv = q_local[d];
                    const int sign_e = (qv < 0.0f) ? -prod_sign : prod_sign;
                    const MsgScalar mag = (d == min1_off) ? scaled_min2 : scaled_min1;
                    const MsgScalar rn = (sign_e < 0) ? -mag : mag;
                    r[e] = rn;
                    if (v_stamp[v] == epoch) {
                        const MsgScalar pn = fast_clip(qv + rn, clip);
                        post[v] = pn;
                        const Bit h_new = (pn < 0.0f) ? 1u : 0u;
                        if (h_new != ahard[v]) {
                            ahard[v] = h_new;
                            ++flips_iter;
                        }
                    }
                }
            } else {
                for (Index e = start; e < end; ++e) {
                    const Index v = col_idx[e];
                    const MsgScalar qv = (v_stamp[v] == epoch)
                        ? fast_clip(post[v] - r[e], clip)
                        : fast_clip(prior_f[v], clip);
                    q[e] = qv;
                    if (qv < 0.0f) prod_sign = -prod_sign;
                    const MsgScalar mag = (qv < 0.0f) ? -qv : qv;
                    if (mag < min1) {
                        min2 = min1;
                        min1 = mag;
                        min1_off = e;
                    } else if (mag < min2) {
                        min2 = mag;
                    }
                }

                const MsgScalar scaled_min1 = alpha * min1;
                const MsgScalar scaled_min2 = alpha * min2;

                for (Index e = start; e < end; ++e) {
                    const Index v = col_idx[e];
                    const MsgScalar qv = q[e];
                    const int sign_e = (qv < 0.0f) ? -prod_sign : prod_sign;
                    const MsgScalar mag = (e == min1_off) ? scaled_min2 : scaled_min1;
                    const MsgScalar rn = (sign_e < 0) ? -mag : mag;
                    r[e] = rn;
                    if (v_stamp[v] == epoch) {
                        const MsgScalar pn = fast_clip(qv + rn, clip);
                        post[v] = pn;
                        const Bit h_new = (pn < 0.0f) ? 1u : 0u;
                        if (h_new != ahard[v]) {
                            ahard[v] = h_new;
                            ++flips_iter;
                        }
                    }
                }
            }
        }

        iters_out = iter;
        flips_out += flips_iter;

        if (flips_iter > 0u || iter == 1u) {
            if (verify_active_full_syndrome()) {
                converged = true;
                break;
            }
        }
        if (flips_iter == 0u && iter >= 2u) {
            break;
        }
    }

    if (!converged) {
        return false;
    }

    // Materialize exact full-graph correction vector (0 on all inactive vars).
    std::fill_n(ws_.hard.data(), n, Bit{0});
    for (Index v : a_vars) {
        ws_.hard[v] = ahard[v];
    }
    if (fill_full_posterior) {
        std::copy_n(prior_f, n, ws_.posterior.data());
        for (Index v : a_vars) {
            ws_.posterior[v] = post[v];
        }
        std::copy_n(ws_.hard.data(), n, ws_.best_syn_hard.data());
        std::copy_n(ws_.posterior.data(), n, ws_.best_posterior.data());
    }
    return true;
}

// -----------------------------------------------------------------------------
// Stage 3a: Oscillation-Guided Bit-Flip Post-Processor (BP-SF style)
// -----------------------------------------------------------------------------
bool RelayBPDecoder::run_stage3a_bitflip(std::span<const Bit> syndrome,
                                         std::span<Bit> correction_out,
                                         std::uint32_t& flips_io) noexcept {
    const std::size_t n = graph_.num_vars();
    const std::size_t m = graph_.num_checks();
    if (n == 0 || m == 0) return false;

    const Index* __restrict row_ptr = graph_.csr_row_ptr().data();
    const Index* __restrict col_idx = graph_.csr_col_idx().data();
    const Index* __restrict csc_ptr = graph_.csc_col_ptr().data();
    const Index* __restrict csc_row = graph_.csc_row_idx().data();

    std::copy_n(ws_.best_syn_hard.data(), n, ws_.sf_cand.data());

    std::uint32_t syn_wt = 0;
    for (std::size_t c = 0; c < m; ++c) {
        Bit parity = syndrome[c] & 1u;
        for (Index e = row_ptr[c]; e < row_ptr[c + 1]; ++e) {
            parity ^= (ws_.sf_cand[col_idx[e]] & 1u);
        }
        ws_.sf_syn[c] = parity;
        syn_wt += parity;
    }
    if (syn_wt == 0) {
        std::copy_n(ws_.sf_cand.data(), n, correction_out.data());
        return true;
    }

    const std::size_t K = std::min<std::size_t>(n, ws_.sf_topk.size());
    for (std::size_t v = 0; v < n; ++v) ws_.sf_order[v] = static_cast<std::uint32_t>(v);

    const std::uint32_t* osc = ws_.oscillation_count.data();
    const MsgScalar* post = ws_.best_posterior.data();

    std::partial_sort(ws_.sf_order.begin(), ws_.sf_order.begin() + static_cast<std::ptrdiff_t>(K),
                      ws_.sf_order.end(),
                      [&](std::uint32_t a, std::uint32_t b) {
                          if (osc[a] != osc[b]) return osc[a] > osc[b];
                          return std::fabs(post[a]) < std::fabs(post[b]);
                      });
    for (std::size_t i = 0; i < K; ++i) ws_.sf_topk[i] = ws_.sf_order[i];

    auto flip_delta = [&](Index v) noexcept -> int {
        int delta = 0;
        for (Index k = csc_ptr[v]; k < csc_ptr[v + 1]; ++k) {
            delta += ws_.sf_syn[csc_row[k]] ? -1 : +1;
        }
        return delta;
    };

    auto apply_flip = [&](Index v) noexcept {
        ws_.sf_cand[v] ^= 1u;
        for (Index k = csc_ptr[v]; k < csc_ptr[v + 1]; ++k) {
            ws_.sf_syn[csc_row[k]] ^= 1u;
        }
        ++flips_io;
    };

    for (std::uint32_t step = 0; step < config_.stage3.bitflip_max_steps && syn_wt > 0; ++step) {
        Index best_v = kInvalidIndex;
        int best_delta = 0;
        for (std::size_t i = 0; i < K; ++i) {
            const Index v = ws_.sf_topk[i];
            const int d = flip_delta(v);
            if (d < best_delta) {
                best_delta = d;
                best_v = v;
            }
        }
        if (best_v == kInvalidIndex) break;
        apply_flip(best_v);
        syn_wt = static_cast<std::uint32_t>(static_cast<int>(syn_wt) + best_delta);
    }

    if (syn_wt == 0 && graph_.satisfies_syndrome(ws_.sf_cand, syndrome)) {
        std::copy_n(ws_.sf_cand.data(), n, correction_out.data());
        return true;
    }

    if (config_.stage3.bitflip_pair_search && syn_wt > 0 && syn_wt <= 6) {
        for (std::size_t i = 0; i < K; ++i) {
            const Index u = ws_.sf_topk[i];
            apply_flip(u);
            int wt_after_u = 0;
            for (std::size_t c = 0; c < m; ++c) wt_after_u += ws_.sf_syn[c];
            if (wt_after_u == 0) {
                std::copy_n(ws_.sf_cand.data(), n, correction_out.data());
                return true;
            }
            for (std::size_t j = i + 1; j < K; ++j) {
                const Index v = ws_.sf_topk[j];
                const int dv = flip_delta(v);
                if (wt_after_u + dv == 0) {
                    apply_flip(v);
                    if (graph_.satisfies_syndrome(ws_.sf_cand, syndrome)) {
                        std::copy_n(ws_.sf_cand.data(), n, correction_out.data());
                        return true;
                    }
                    apply_flip(v);
                }
            }
            apply_flip(u);
        }
    }

    return false;
}

// -----------------------------------------------------------------------------
// Stage 3b: Localized Cluster OSD-0 (Ambiguity Clustering / BP-LSD style)
// -----------------------------------------------------------------------------
Index RelayBPDecoder::dsu_find(Index x) noexcept {
    Index root = x;
    while (ws_.dsu_parent[root] != root) root = ws_.dsu_parent[root];
    while (ws_.dsu_parent[x] != root) {
        const Index next = ws_.dsu_parent[x];
        ws_.dsu_parent[x] = root;
        x = next;
    }
    return root;
}

void RelayBPDecoder::dsu_unite(Index a, Index b) noexcept {
    Index ra = dsu_find(a);
    Index rb = dsu_find(b);
    if (ra == rb) return;
    if (ws_.dsu_rank[ra] < ws_.dsu_rank[rb]) std::swap(ra, rb);
    ws_.dsu_parent[rb] = ra;
    if (ws_.dsu_rank[ra] == ws_.dsu_rank[rb]) ++ws_.dsu_rank[ra];
}

bool RelayBPDecoder::solve_local_gf2_osd0(std::span<const Index> checks,
                                          std::span<Index> vars_mutable,
                                          std::span<const Bit> target_syn,
                                          std::span<Bit> correction_out) noexcept {
    const std::size_t rows = checks.size();
    const std::size_t cols = vars_mutable.size();
    if (rows == 0) return true;
    if (cols == 0) return false;
    if (rows > graph_.num_checks() || cols > graph_.num_vars()) return false;

    const MsgScalar* post = ws_.best_posterior.data();
    std::sort(vars_mutable.begin(), vars_mutable.end(),
              [&](Index a, Index b) { return post[a] < post[b]; });

    const std::size_t words = (cols + 63) / 64;
    if (words > ws_.words_per_row) return false;
    const std::size_t stride = words;

    for (std::size_t r = 0; r < rows; ++r) {
        ws_.check_local_id[checks[r]] = static_cast<Index>(r);
        ws_.gf2_rhs[r] = target_syn[checks[r]] & 1u;
        std::fill_n(&ws_.gf2_rows[r * stride], words, 0ULL);
    }

    const Index* __restrict csc_ptr = graph_.csc_col_ptr().data();
    const Index* __restrict csc_row = graph_.csc_row_idx().data();
    for (std::size_t col = 0; col < cols; ++col) {
        const Index v = vars_mutable[col];
        const std::uint64_t mask = 1ULL << (col & 63);
        const std::size_t w_idx = col >> 6;
        for (Index k = csc_ptr[v]; k < csc_ptr[v + 1]; ++k) {
            const Index lr = ws_.check_local_id[csc_row[k]];
            if (lr != kInvalidIndex) {
                ws_.gf2_rows[static_cast<std::size_t>(lr) * stride + w_idx] |= mask;
            }
        }
    }

    for (std::size_t r = 0; r < rows; ++r) {
        ws_.check_local_id[checks[r]] = kInvalidIndex;
    }

    // Bit-parallel forward echelon elimination:
    //   - Only eliminates rows below piv_row (halves row XOR count vs Gauss-Jordan)
    //   - Only touches words [w_idx, words) using AVX-512F/AVX2/64-bit word XOR
    std::size_t piv_row = 0;
    for (std::size_t col = 0; col < cols && piv_row < rows; ++col) {
        const std::uint64_t mask = 1ULL << (col & 63u);
        const std::size_t w_idx = col >> 6u;
        std::size_t found = rows;
        for (std::size_t r = piv_row; r < rows; ++r) {
            if (ws_.gf2_rows[r * stride + w_idx] & mask) {
                found = r;
                break;
            }
        }
        if (found == rows) continue;

        std::uint64_t* __restrict src = &ws_.gf2_rows[piv_row * stride];
        if (found != piv_row) {
            std::uint64_t* __restrict b = &ws_.gf2_rows[found * stride];
            for (std::size_t w = w_idx; w < words; ++w) std::swap(src[w], b[w]);
            std::swap(ws_.gf2_rhs[piv_row], ws_.gf2_rhs[found]);
        }

        const Bit src_rhs = ws_.gf2_rhs[piv_row];
        const std::size_t tail_words = words - w_idx;
        for (std::size_t r = piv_row + 1u; r < rows; ++r) {
            std::uint64_t* __restrict dst = &ws_.gf2_rows[r * stride];
            if (dst[w_idx] & mask) {
                simd::gf2_xor_words(dst + w_idx, src + w_idx, tail_words);
                ws_.gf2_rhs[r] ^= src_rhs;
            }
        }

        ws_.pivot_col_map[piv_row] = static_cast<Index>(col);
        ++piv_row;
    }

    for (std::size_t r = piv_row; r < rows; ++r) {
        if (ws_.gf2_rhs[r] & 1u) return false;
    }

    // Zero all cluster variables (OSD-0 sets non-pivot free vars to 0).
    for (std::size_t col = 0; col < cols; ++col) {
        correction_out[vars_mutable[col]] = 0u;
    }

    // Bit-parallel back-substitution using word-packed x_vec + popcount dot product (zero row XORs).
    std::uint64_t* __restrict x_vec = ws_.gf2_xvec.data();
    std::fill_n(x_vec, words, 0ULL);

    const std::uint32_t eff_cs_order = std::min<std::uint32_t>(config_.stage3.osd_cs_order, ws_.osd_cs_cap);
    const std::size_t num_free = (cols > piv_row) ? (cols - piv_row) : 0u;
    const bool run_osd_cs = (eff_cs_order > 0u && num_free > 0u && piv_row > 0u && ws_.piv_words_per_row > 0u);
    const std::size_t piv_words = (piv_row + 63u) / 64u;
    if (run_osd_cs) {
        std::fill_n(ws_.osd_base_piv.data(), piv_words, 0ULL);
    }

    for (std::size_t p = piv_row; p-- > 0u;) {
        const Index col_p = ws_.pivot_col_map[p];
        const std::size_t w_idx = static_cast<std::size_t>(col_p) >> 6u;
        const std::uint64_t* __restrict row_p = &ws_.gf2_rows[p * stride];
        const Bit dot = simd::gf2_dot_words(row_p + w_idx, x_vec + w_idx, words - w_idx);
        const Bit xp = static_cast<Bit>((ws_.gf2_rhs[p] ^ dot) & 1u);
        if (xp) {
            x_vec[w_idx] |= (1ULL << (static_cast<unsigned int>(col_p) & 63u));
            correction_out[vars_mutable[col_p]] = 1u;
            if (run_osd_cs) {
                ws_.osd_base_piv[p >> 6u] |= (1ULL << (static_cast<unsigned int>(p) & 63u));
            }
        }
    }

    if (!run_osd_cs) {
        return true;
    }

    // ---- Stage 3b/3c: Zero-Allocation OSD-CS (Combination Sweep, orders 1 & 2) ----
    // Pre-mark pivot columns using a generation stamp (O(piv_row), zero heap alloc).
    if (ws_.osd_pivot_gen == std::numeric_limits<std::uint32_t>::max()) {
        std::fill_n(ws_.osd_col_is_pivot_stamp.data(), ws_.osd_col_is_pivot_stamp.size(), 0u);
        ws_.osd_pivot_gen = 0u;
    }
    const std::uint32_t pstamp = ++ws_.osd_pivot_gen;
    for (std::size_t p = 0; p < piv_row; ++p) {
        ws_.osd_col_is_pivot_stamp[ws_.pivot_col_map[p]] = pstamp;
    }

    // Collect free (non-pivot) columns in this cluster and pick the k least reliable (smallest |post|).
    ws_.osd_free_cols.clear();
    for (std::size_t col = 0; col < cols; ++col) {
        if (ws_.osd_col_is_pivot_stamp[col] != pstamp) {
            ws_.osd_free_cols.push_back(static_cast<Index>(col));
        }
    }
    const std::size_t k = std::min<std::size_t>(static_cast<std::size_t>(eff_cs_order), ws_.osd_free_cols.size());
    if (k == 0u) return true;

    std::partial_sort(ws_.osd_free_cols.begin(),
                      ws_.osd_free_cols.begin() + static_cast<std::ptrdiff_t>(k),
                      ws_.osd_free_cols.end(),
                      [&](Index a, Index b) noexcept {
                          const MsgScalar ma = std::fabs(post[vars_mutable[a]]);
                          const MsgScalar mb = std::fabs(post[vars_mutable[b]]);
                          if (ma != mb) return ma < mb;
                          const MsgScalar pa = post[vars_mutable[a]];
                          const MsgScalar pb = post[vars_mutable[b]];
                          if (pa != pb) return pa < pb;
                          return a < b;
                      });

    // Exact signed delta weight when flipping pivot p from e_0[p] -> e_0[p] ^ 1:
    //   + |prior_f[v]| if e_0[p] == 0, - |prior_f[v]| if e_0[p] == 1.
    const MsgScalar* __restrict prior_f = ws_.prior_f.data();
    for (std::size_t p = 0; p < piv_row; ++p) {
        const Index v = vars_mutable[ws_.pivot_col_map[p]];
        const Scalar wv = std::fabs(static_cast<Scalar>(prior_f[v]));
        const bool is_one = (ws_.osd_base_piv[p >> 6u] & (1ULL << (static_cast<unsigned int>(p) & 63u))) != 0ULL;
        ws_.osd_piv_delta_w[p] = is_one ? -wv : wv;
    }

    // For each selected free column f_i, solve homogeneous A * d_i = 0 with d_i[f_i] = 1
    // via bit-parallel back-substitution (exact in upper-triangular row-echelon form).
    std::uint64_t* __restrict deltas = ws_.osd_cs_deltas.data();
    for (std::size_t fi = 0; fi < k; ++fi) {
        const Index col_f = ws_.osd_free_cols[fi];
        std::fill_n(x_vec, words, 0ULL);
        x_vec[static_cast<std::size_t>(col_f) >> 6u] |=
            (1ULL << (static_cast<unsigned int>(col_f) & 63u));
        std::uint64_t* __restrict d_piv = deltas + fi * piv_words;
        std::fill_n(d_piv, piv_words, 0ULL);

        for (std::size_t p = piv_row; p-- > 0u;) {
            const Index col_p = ws_.pivot_col_map[p];
            const std::size_t w_idx = static_cast<std::size_t>(col_p) >> 6u;
            const std::uint64_t* __restrict row_p = &ws_.gf2_rows[p * stride];
            const Bit dot = simd::gf2_dot_words(row_p + w_idx, x_vec + w_idx, words - w_idx);
            if (dot & 1u) {
                x_vec[w_idx] |= (1ULL << (static_cast<unsigned int>(col_p) & 63u));
                d_piv[p >> 6u] |= (1ULL << (static_cast<unsigned int>(p) & 63u));
            }
        }
    }

    auto eval_delta_cost = [&](const std::uint64_t* __restrict mask_words) noexcept -> Scalar {
        Scalar dcost = 0.0;
        for (std::size_t w = 0; w < piv_words; ++w) {
            std::uint64_t bits = mask_words[w];
            while (bits != 0ULL) {
                const unsigned int b = static_cast<unsigned int>(std::countr_zero(bits));
                const std::size_t p = (w << 6u) + b;
                if (p < piv_row) dcost += ws_.osd_piv_delta_w[p];
                bits &= (bits - 1ULL);
            }
        }
        return dcost;
    };

    // Minimize relative delta weight vs OSD-0 base (best_dcost starts at 0.0).
    Scalar best_dcost = 0.0;
    std::size_t best_i = k;
    std::size_t best_j = k;

    // Weight-1 sweep over top k least-reliable free columns.
    for (std::size_t i = 0; i < k; ++i) {
        const Index col_fi = ws_.osd_free_cols[i];
        const Scalar w_fi = std::fabs(static_cast<Scalar>(prior_f[vars_mutable[col_fi]]));
        const Scalar dc = w_fi + eval_delta_cost(deltas + i * piv_words);
        if (dc < best_dcost - 1e-12) {
            best_dcost = dc;
            best_i = i;
            best_j = k;
        }
    }

    // Weight-2 sweep over all pairs (i, j), 0 <= i < j < k.
    std::uint64_t* __restrict tmp_piv = ws_.osd_tmp_piv.data();
    for (std::size_t i = 0; i < k; ++i) {
        const std::uint64_t* __restrict d_i = deltas + i * piv_words;
        const Scalar w_fi = std::fabs(static_cast<Scalar>(prior_f[vars_mutable[ws_.osd_free_cols[i]]]));
        for (std::size_t j = i + 1u; j < k; ++j) {
            const std::uint64_t* __restrict d_j = deltas + j * piv_words;
            const Scalar w_fj = std::fabs(static_cast<Scalar>(prior_f[vars_mutable[ws_.osd_free_cols[j]]]));
            std::copy_n(d_i, piv_words, tmp_piv);
            simd::gf2_xor_words(tmp_piv, d_j, piv_words);
            const Scalar dc = w_fi + w_fj + eval_delta_cost(tmp_piv);
            if (dc < best_dcost - 1e-12) {
                best_dcost = dc;
                best_i = i;
                best_j = j;
            }
        }
    }

    // Apply winning combination sweep flips to correction_out (OSD-0 remains untouched if best_i == k).
    if (best_i < k) {
        const std::uint64_t* apply_mask = nullptr;
        correction_out[vars_mutable[ws_.osd_free_cols[best_i]]] ^= 1u;
        if (best_j < k) {
            correction_out[vars_mutable[ws_.osd_free_cols[best_j]]] ^= 1u;
            std::copy_n(deltas + best_i * piv_words, piv_words, tmp_piv);
            simd::gf2_xor_words(tmp_piv, deltas + best_j * piv_words, piv_words);
            apply_mask = tmp_piv;
        } else {
            apply_mask = deltas + best_i * piv_words;
        }
        for (std::size_t w = 0; w < piv_words; ++w) {
            std::uint64_t bits = apply_mask[w];
            while (bits != 0ULL) {
                const unsigned int b = static_cast<unsigned int>(std::countr_zero(bits));
                const std::size_t p = (w << 6u) + b;
                if (p < piv_row) {
                    correction_out[vars_mutable[ws_.pivot_col_map[p]]] ^= 1u;
                }
                bits &= (bits - 1ULL);
            }
        }
    }

    return true;
}

bool RelayBPDecoder::run_stage3b_cluster_osd0(std::span<const Bit> syndrome,
                                              std::span<Bit> correction_out,
                                              std::uint32_t& clusters_out,
                                              std::uint32_t& max_cluster_sz_out) noexcept {
    const std::size_t m = graph_.num_checks();
    const std::size_t n = graph_.num_vars();
    if (m == 0 || n == 0) return false;

    const Index* __restrict row_ptr = graph_.csr_row_ptr().data();
    const Index* __restrict col_idx = graph_.csr_col_idx().data();
    const Index* __restrict csc_ptr = graph_.csc_col_ptr().data();
    const Index* __restrict csc_row = graph_.csc_row_idx().data();
    const MsgScalar* post = ws_.best_posterior.data();
    const std::uint32_t* osc = ws_.oscillation_count.data();

    clusters_out = 0;
    max_cluster_sz_out = 0;

    std::fill_n(correction_out.data(), n, Bit{0});
    std::fill_n(ws_.check_active.data(), m, std::uint8_t{0});
    std::fill_n(ws_.check_resolved.data(), m, std::uint8_t{0});
    std::fill_n(ws_.var_used.data(), n, std::uint8_t{0});
    ws_.active_check_list.clear();
    ws_.used_var_list.clear();
    ws_.candidate_vars.clear();
    for (Index prev_root : ws_.active_roots) {
        ws_.root_to_comp[prev_root] = kInvalidIndex;
    }
    ws_.active_roots.clear();

    if (ws_.cand_gen == std::numeric_limits<std::uint32_t>::max()) {
        std::fill_n(ws_.cand_stamp.data(), n, 0u);
        ws_.cand_gen = 0u;
    }
    const std::uint32_t cstamp = ++ws_.cand_gen;

    auto push_candidate = [&](Index v) noexcept {
        if (ws_.cand_stamp[v] != cstamp && csc_ptr[v] < csc_ptr[v + 1]) {
            ws_.cand_stamp[v] = cstamp;
            ws_.candidate_vars.push_back(v);
        }
    };

    for (std::size_t c = 0; c < m; ++c) {
        ws_.dsu_parent[c] = static_cast<Index>(c);
        ws_.dsu_rank[c] = 0;
        if (syndrome[c] & 1u) {
            const Index ci = static_cast<Index>(c);
            ws_.check_active[c] = 1u;
            ws_.active_check_list.push_back(ci);
            for (Index e = row_ptr[c]; e < row_ptr[c + 1]; ++e) {
                push_candidate(col_idx[e]);
            }
        }
    }
    if (ws_.active_check_list.empty()) return true;

    // Also include any variables whose BP posterior is already negative (likely error sites).
    for (std::size_t v = 0; v < n; ++v) {
        if (post[v] < 0.0f) push_candidate(static_cast<Index>(v));
    }

    auto var_cmp = [&](Index a, Index b) noexcept {
        const bool a_neg = post[a] < 0.0f;
        const bool b_neg = post[b] < 0.0f;
        if (a_neg != b_neg) return a_neg;
        const MsgScalar ma = std::fabs(post[a]);
        const MsgScalar mb = std::fabs(post[b]);
        if (ma != mb) return a_neg ? (ma > mb) : (ma < mb);
        return osc[a] > osc[b];
    };

    std::sort(ws_.candidate_vars.begin(), ws_.candidate_vars.end(), var_cmp);

    // Strictly O(|active_checks| + |used_vars|) bucket-packed component solver (NO O(m*n) scans).
    auto try_solve_clusters = [&]() noexcept -> bool {
        for (Index prev_root : ws_.active_roots) {
            ws_.root_to_comp[prev_root] = kInvalidIndex;
        }
        ws_.active_roots.clear();

        for (Index c : ws_.active_check_list) {
            const Index r = dsu_find(c);
            if (ws_.root_to_comp[r] == kInvalidIndex) {
                const Index cid = static_cast<Index>(ws_.active_roots.size());
                ws_.root_to_comp[r] = cid;
                ws_.active_roots.push_back(r);
                ws_.comp_check_counts[cid] = 0u;
                ws_.comp_var_counts[cid]   = 0u;
            }
            ++ws_.comp_check_counts[ws_.root_to_comp[r]];
        }

        const std::size_t num_comp = ws_.active_roots.size();
        if (num_comp == 0) return true;

        // Prefix-sum check buckets.
        ws_.comp_check_offsets[0] = 0u;
        for (std::size_t ci = 0; ci < num_comp; ++ci) {
            ws_.comp_check_offsets[ci + 1] = ws_.comp_check_offsets[ci] + ws_.comp_check_counts[ci];
            ws_.comp_cursor[ci] = ws_.comp_check_offsets[ci];
        }
        for (Index c : ws_.active_check_list) {
            const Index cid = ws_.root_to_comp[dsu_find(c)];
            ws_.comp_checks_packed[ws_.comp_cursor[cid]++] = c;
        }

        // Count & scatter used variables in O(|used_vars|); every incident check of v shares the same DSU root.
        for (Index v : ws_.used_var_list) {
            const Index cid = ws_.root_to_comp[dsu_find(csc_row[csc_ptr[v]])];
            ++ws_.comp_var_counts[cid];
        }
        ws_.comp_var_offsets[0] = 0u;
        for (std::size_t ci = 0; ci < num_comp; ++ci) {
            ws_.comp_var_offsets[ci + 1] = ws_.comp_var_offsets[ci] + ws_.comp_var_counts[ci];
            ws_.comp_cursor[ci] = ws_.comp_var_offsets[ci];
        }
        for (Index v : ws_.used_var_list) {
            const Index cid = ws_.root_to_comp[dsu_find(csc_row[csc_ptr[v]])];
            ws_.comp_vars_packed[ws_.comp_cursor[cid]++] = v;
        }

        bool all_solved = true;
        clusters_out = static_cast<std::uint32_t>(num_comp);
        max_cluster_sz_out = 0;

        for (std::size_t ci = 0; ci < num_comp; ++ci) {
            const Index root = ws_.active_roots[ci];
            const Index v_beg = ws_.comp_var_offsets[ci];
            const Index v_end = ws_.comp_var_offsets[ci + 1];
            const std::uint32_t comp_sz = v_end - v_beg;
            if (comp_sz > max_cluster_sz_out) max_cluster_sz_out = comp_sz;

            if (ws_.check_resolved[root]) continue;

            const Index c_beg = ws_.comp_check_offsets[ci];
            const Index c_end = ws_.comp_check_offsets[ci + 1];
            std::span<const Index> c_span(ws_.comp_checks_packed.data() + c_beg, c_end - c_beg);
            std::span<Index>       v_span(ws_.comp_vars_packed.data() + v_beg, comp_sz);

            if (!solve_local_gf2_osd0(c_span, v_span, syndrome, correction_out)) {
                all_solved = false;
            } else {
                ws_.check_resolved[root] = 1u;
            }
        }
        return all_solved;
    };

    // Grow ambiguity clusters strictly along the local frontier of unsatisfied/active checks.
    std::size_t cursor = 0;
    const std::size_t batch = (n > 1000) ? 16u : std::max<std::size_t>(4u, n / 12u);

    while (cursor < ws_.candidate_vars.size()) {
        const std::size_t frontier_base = ws_.candidate_vars.size();
        std::size_t added = 0;
        while (cursor < frontier_base && added < batch) {
            const Index v = ws_.candidate_vars[cursor++];
            if (ws_.var_used[v]) continue;
            const Index k_start = csc_ptr[v];
            const Index k_end   = csc_ptr[v + 1];
            if (k_start == k_end) continue;

            ws_.var_used[v] = 1u;
            ws_.used_var_list.push_back(v);
            ++added;

            const Index first_c = csc_row[k_start];
            if (!ws_.check_active[first_c]) {
                ws_.check_active[first_c] = 1u;
                ws_.active_check_list.push_back(first_c);
                for (Index e = row_ptr[first_c]; e < row_ptr[first_c + 1]; ++e) {
                    push_candidate(col_idx[e]);
                }
            }
            for (Index k = k_start + 1; k < k_end; ++k) {
                const Index c = csc_row[k];
                if (!ws_.check_active[c]) {
                    ws_.check_active[c] = 1u;
                    ws_.active_check_list.push_back(c);
                    for (Index e = row_ptr[c]; e < row_ptr[c + 1]; ++e) {
                        push_candidate(col_idx[e]);
                    }
                }
                dsu_unite(first_c, c);
            }
            ws_.check_resolved[dsu_find(first_c)] = 0u;
        }

        if (added > 0) {
            if (try_solve_clusters() && graph_.satisfies_syndrome(correction_out, syndrome)) {
                return true;
            }
        }
        // Sort only the newly added local frontier variables so expansion stays LLR-guided.
        if (ws_.candidate_vars.size() > frontier_base) {
            std::sort(ws_.candidate_vars.begin() + static_cast<std::ptrdiff_t>(frontier_base),
                      ws_.candidate_vars.end(), var_cmp);
        }
    }

    // Final exact global OSD-0 fallback inside the same zero-alloc packed bitset buffer.
    ws_.cluster_checks.clear();
    ws_.cluster_vars.clear();
    for (std::size_t c = 0; c < m; ++c) ws_.cluster_checks.push_back(static_cast<Index>(c));
    for (std::size_t v = 0; v < n; ++v) ws_.cluster_vars.push_back(static_cast<Index>(v));
    clusters_out = 1;
    max_cluster_sz_out = static_cast<std::uint32_t>(n);

    if (solve_local_gf2_osd0(ws_.cluster_checks, ws_.cluster_vars, syndrome, correction_out)) {
        return graph_.satisfies_syndrome(correction_out, syndrome);
    }
    return false;
}

// -----------------------------------------------------------------------------
// v5.0.0 Cluster-Norm Confidence Switching Gate (arXiv:2611.21906, ZERO ALLOC)
// -----------------------------------------------------------------------------
bool RelayBPDecoder::eval_confidence_gate(std::span<const Bit> sol,
                                          std::span<const MsgScalar> post,
                                          std::uint32_t& max_cluster_wt_out,
                                          double& min_margin_out) noexcept {
    const std::size_t n = graph_.num_vars();
    const Index* __restrict csc_ptr = graph_.csc_col_ptr().data();
    const Index* __restrict csc_row = graph_.csc_row_idx().data();

    // Clear any stale active-check flags left behind by a prior shot's Stage-3b lazy cleanup.
    for (const Index c : ws_.active_check_list) {
        ws_.check_active[c]    = 0u;
        ws_.dsu_parent[c]      = c;
        ws_.dsu_rank[c]        = 0u;
        ws_.comp_var_counts[c] = 0u;
    }
    ws_.used_var_list.clear();
    ws_.active_check_list.clear();

    double min_margin = std::numeric_limits<double>::infinity();
    for (std::size_t v = 0; v < n; ++v) {
        if (sol[v] & 1u) {
            ws_.used_var_list.push_back(static_cast<Index>(v));
            const double mg = std::fabs(static_cast<double>(post[v]));
            if (mg < min_margin) min_margin = mg;
        }
    }

    if (ws_.used_var_list.empty()) {
        max_cluster_wt_out = 0u;
        min_margin_out     = static_cast<double>(config_.stage1.llr_clip);
        return true;
    }

    // Build connected components of flipped mechanisms via shared checks using DSU.
    for (const Index v : ws_.used_var_list) {
        const Index beg = csc_ptr[v];
        const Index end = csc_ptr[v + 1u];
        if (beg == end) continue;
        const Index first_c = csc_row[beg];
        for (Index k = beg; k < end; ++k) {
            const Index c = csc_row[k];
            if (ws_.check_active[c] == 0u) {
                ws_.check_active[c]    = 1u;
                ws_.dsu_parent[c]      = c;
                ws_.dsu_rank[c]        = 0u;
                ws_.comp_var_counts[c] = 0u;
                ws_.active_check_list.push_back(c);
            }
            if (c != first_c) {
                dsu_unite(first_c, c);
            }
        }
    }

    std::uint32_t max_cl = 0u;
    for (const Index v : ws_.used_var_list) {
        const Index beg = csc_ptr[v];
        const Index end = csc_ptr[v + 1u];
        if (beg == end) {
            if (1u > max_cl) max_cl = 1u;
        } else {
            const Index root = dsu_find(csc_row[beg]);
            const std::uint32_t cnt = ++ws_.comp_var_counts[root];
            if (cnt > max_cl) max_cl = cnt;
        }
    }

    // Restore touched DSU/check scratch cleanly so Stage 3b starts spotless.
    for (const Index c : ws_.active_check_list) {
        ws_.check_active[c]    = 0u;
        ws_.dsu_parent[c]      = c;
        ws_.dsu_rank[c]        = 0u;
        ws_.comp_var_counts[c] = 0u;
    }
    ws_.active_check_list.clear();
    ws_.used_var_list.clear();

    max_cluster_wt_out = max_cl;
    min_margin_out     = std::isfinite(min_margin) ? min_margin : 0.0;
    return (max_cl <= config_.confidence_max_cluster) &&
           (min_margin_out >= config_.confidence_min_margin);
}

// -----------------------------------------------------------------------------
// v7.3.0 Calibrated Confidence Helpers & Adaptive Fast-Exit Gate (ZERO ALLOC)
// -----------------------------------------------------------------------------
float RelayBPDecoder::sanitize_confidence(double g) noexcept {
    if (!std::isfinite(g) || g < 0.0) return 0.0f;
    if (g > 1e6) return 1e6f;
    return static_cast<float>(g);
}

float RelayBPDecoder::compute_support_confidence_gap(std::span<const Bit> sol,
                                                     std::span<const MsgScalar> post) const noexcept {
    const std::size_t n = std::min<std::size_t>(sol.size(), post.size());
    bool any_flip = false;
    double min_mg = std::numeric_limits<double>::infinity();
    for (std::size_t v = 0u; v < n; ++v) {
        if (sol[v] & 1u) {
            any_flip = true;
            const double mg = std::fabs(static_cast<double>(post[v]));
            if (!std::isfinite(mg)) return 0.0f;
            if (mg < min_mg) min_mg = mg;
        }
    }
    if (!any_flip) {
        return sanitize_confidence(config_.stage1.llr_clip);
    }
    return sanitize_confidence(min_mg);
}

bool RelayBPDecoder::eval_fast_conf_gate(std::span<const Bit> sol,
                                         std::span<const MsgScalar> post,
                                         std::uint32_t& max_cluster_wt_out,
                                         double& min_margin_out,
                                         double& min_neighbor_margin_out) noexcept {
    const std::size_t n = graph_.num_vars();
    const Index* __restrict row_ptr = graph_.csr_row_ptr().data();
    const Index* __restrict col_idx = graph_.csr_col_idx().data();
    const Index* __restrict csc_ptr = graph_.csc_col_ptr().data();
    const Index* __restrict csc_row = graph_.csc_row_idx().data();

    // Clear any stale active-check flags left behind by a prior shot's Stage-3b lazy cleanup.
    for (const Index c : ws_.active_check_list) {
        ws_.check_active[c]    = 0u;
        ws_.dsu_parent[c]      = c;
        ws_.dsu_rank[c]        = 0u;
        ws_.comp_var_counts[c] = 0u;
    }
    ws_.used_var_list.clear();
    ws_.active_check_list.clear();

    double min_mg = std::numeric_limits<double>::infinity();
    double min_nb = std::numeric_limits<double>::infinity();
    for (std::size_t v = 0u; v < n; ++v) {
        if (sol[v] & 1u) {
            ws_.used_var_list.push_back(static_cast<Index>(v));
            const double mg = std::fabs(static_cast<double>(post[v]));
            if (mg < min_mg) min_mg = mg;
            if (mg < min_nb) min_nb = mg;
        }
    }

    if (ws_.used_var_list.empty()) {
        const double clip_val = static_cast<double>(config_.stage1.llr_clip);
        max_cluster_wt_out      = 0u;
        min_margin_out          = clip_val;
        min_neighbor_margin_out = clip_val;
        return true;
    }

    // Connected components of flipped support + min |post| across all incident check neighbors.
    for (const Index v : ws_.used_var_list) {
        const Index beg = csc_ptr[v];
        const Index end = csc_ptr[v + 1u];
        if (beg == end) continue;
        const Index first_c = csc_row[beg];
        for (Index k = beg; k < end; ++k) {
            const Index c = csc_row[k];
            if (ws_.check_active[c] == 0u) {
                ws_.check_active[c]    = 1u;
                ws_.dsu_parent[c]      = c;
                ws_.dsu_rank[c]        = 0u;
                ws_.comp_var_counts[c] = 0u;
                ws_.active_check_list.push_back(c);
                const Index r_beg = row_ptr[c];
                const Index r_end = row_ptr[c + 1u];
                for (Index e = r_beg; e < r_end; ++e) {
                    const Index u = col_idx[e];
                    const double mg_u = std::fabs(static_cast<double>(post[u]));
                    if (mg_u < min_nb) min_nb = mg_u;
                }
            }
            if (c != first_c) {
                dsu_unite(first_c, c);
            }
        }
    }

    std::uint32_t max_cl = 0u;
    for (const Index v : ws_.used_var_list) {
        const Index beg = csc_ptr[v];
        const Index end = csc_ptr[v + 1u];
        if (beg == end) {
            if (1u > max_cl) max_cl = 1u;
        } else {
            const Index root = dsu_find(csc_row[beg]);
            const std::uint32_t cnt = ++ws_.comp_var_counts[root];
            if (cnt > max_cl) max_cl = cnt;
        }
    }

    for (const Index c : ws_.active_check_list) {
        ws_.check_active[c]    = 0u;
        ws_.dsu_parent[c]      = c;
        ws_.dsu_rank[c]        = 0u;
        ws_.comp_var_counts[c] = 0u;
    }
    ws_.active_check_list.clear();
    ws_.used_var_list.clear();

    max_cluster_wt_out      = max_cl;
    min_margin_out          = std::isfinite(min_mg) ? min_mg : 0.0;
    min_neighbor_margin_out = std::isfinite(min_nb) ? min_nb : 0.0;
    return (max_cl <= config_.fast_conf_max_cluster) &&
           (min_margin_out >= config_.fast_conf_min_margin) &&
           (min_neighbor_margin_out >= config_.fast_conf_min_neighbor_margin);
}

// -----------------------------------------------------------------------------
// v5.0.0 Zero-Allocation Residual Beam-A* Tail Solver (arXiv:2609.10056)
// -----------------------------------------------------------------------------
template <typename EmitFn>
void RelayBPDecoder::run_stage3c_residual_beam_astar(std::span<const Bit> raw_syndrome,
                                                     std::span<const double> true_prior_d,
                                                     std::span<const MsgScalar> bp_post,
                                                     bool lock_confident_flips,
                                                     std::uint32_t& expansions_out,
                                                     std::uint32_t& solutions_out,
                                                     EmitFn&& emit_solution) noexcept {
    expansions_out = 0u;
    solutions_out  = 0u;
    const std::uint32_t B = ws_.astar_beam_cap;
    const std::size_t   sw = ws_.astar_syn_words;
    const std::uint32_t max_exp = config_.stage3.astar_max_expansions;
    const std::size_t   n = graph_.num_vars();
    const std::size_t   m = graph_.num_checks();
    if (B == 0u || sw == 0u || max_exp == 0u || m == 0u || n == 0u) return;

    const Index* __restrict csr_ptr = graph_.csr_row_ptr().data();
    const Index* __restrict csr_col = graph_.csr_col_idx().data();
    const Index* __restrict csc_ptr = graph_.csc_col_ptr().data();
    const Index* __restrict csc_row = graph_.csc_row_idx().data();

    // 1. Precompute min_incident_llr[d] for admissible lower-bound heuristic h(s_res).
    //    Use the exact same non-negative weight formula for both heuristic and expansion
    //    (including when p > 0.5 so true_prior_d[j] < 0).
    auto astar_step_cost = [&](Index j) noexcept -> double {
        return std::max(0.05, true_prior_d[j] - 0.25 * std::max(0.0, -static_cast<double>(bp_post[j])));
    };
    for (std::size_t d = 0; d < m; ++d) {
        double min_l = std::numeric_limits<double>::infinity();
        for (Index e = csr_ptr[d]; e < csr_ptr[d + 1u]; ++e) {
            const double step_c = astar_step_cost(csr_col[e]);
            if (step_c < min_l) min_l = step_c;
        }
        ws_.astar_min_inc_llr[d] = std::isfinite(min_l) ? min_l : 0.0;
    }

    auto compute_h_and_wt = [&](const std::uint64_t* syn_w, std::uint32_t& wt_out) noexcept -> double {
        double h = 0.0;
        std::uint32_t wt = 0u;
        for (std::size_t w = 0; w < sw; ++w) {
            std::uint64_t bits = syn_w[w];
            const std::size_t base = w * 64u;
            while (bits) {
                const unsigned int b = static_cast<unsigned int>(std::countr_zero(bits));
                const std::size_t d = base + b;
                if (d < m) {
                    h += ws_.astar_min_inc_llr[d];
                    ++wt;
                }
                bits &= (bits - 1ULL);
            }
        }
        wt_out = wt;
        return 0.5 * h;
    };

    auto syn_equal = [&](const std::uint64_t* a, const std::uint64_t* b) noexcept -> bool {
        for (std::size_t w = 0; w < sw; ++w) {
            if (a[w] != b[w]) return false;
        }
        return true;
    };

    std::uint64_t* const base_syn   = ws_.astar_syn_b.data();
    std::uint64_t* const popped_syn = ws_.astar_syn_b.data() + sw;
    std::uint64_t* const child_syn  = ws_.astar_syn_b.data() + 2u * sw;

    auto run_beam_pass = [&](bool use_locking, std::uint32_t budget) noexcept -> std::uint32_t {
        if (budget == 0u) return 0u;
        std::fill_n(ws_.astar_base_corr.data(), n, Bit{0});
        std::fill_n(base_syn, sw, 0ULL);
        std::uint32_t raw_wt = 0u;
        for (std::size_t d = 0; d < m; ++d) {
            if (raw_syndrome[d] & 1u) {
                base_syn[d >> 6] |= (1ULL << (d & 63u));
                ++raw_wt;
            }
        }

        if (use_locking) {
            std::uint32_t locked = 0u;
            for (std::size_t j = 0; j < n; ++j) {
                if (bp_post[j] < -4.0f) {
                    ws_.astar_base_corr[j] = 1u;
                    ++locked;
                    for (Index k = csc_ptr[j]; k < csc_ptr[j + 1u]; ++k) {
                        const Index d = csc_row[k];
                        base_syn[d >> 6] ^= (1ULL << (d & 63u));
                    }
                }
            }
            std::uint32_t res_wt = 0u;
            (void)compute_h_and_wt(base_syn, res_wt);
            if (locked > 0u && res_wt == 0u) {
                if (graph_.satisfies_syndrome(ws_.astar_base_corr, raw_syndrome)) {
                    ++solutions_out;
                    emit_solution(ws_.astar_base_corr);
                }
                return 0u;
            }
            if (locked == 0u || res_wt >= raw_wt) {
                // Locking did not reduce syndrome weight: fall back cleanly to raw syndrome.
                std::fill_n(ws_.astar_base_corr.data(), n, Bit{0});
                std::fill_n(base_syn, sw, 0ULL);
                for (std::size_t d = 0; d < m; ++d) {
                    if (raw_syndrome[d] & 1u) base_syn[d >> 6] |= (1ULL << (d & 63u));
                }
            }
        }

        // Initialize free slot stack for beam capacity B (stack-only, 128 B max).
        std::uint32_t free_slots[DecodeWorkspace::kMaxAStarBeam];
        for (std::uint32_t s = 0; s < B; ++s) {
            free_slots[s] = B - 1u - s;
        }
        std::uint32_t free_top = B;
        std::uint32_t active_cnt = 0u;

        // Seed root node.
        std::uint32_t root_wt = 0u;
        const double root_h = compute_h_and_wt(base_syn, root_wt);
        const std::uint32_t root_slot = free_slots[--free_top];
        std::copy_n(base_syn, sw, ws_.astar_syn_a.data() + static_cast<std::size_t>(root_slot) * sw);
        auto& root_node = ws_.astar_nodes_a[0];
        root_node.g_cost = 0.0;
        root_node.h_cost = root_h;
        root_node.f_cost = root_h;
        root_node.syn_wt = root_wt;
        root_node.depth  = 0u;
        root_node.slot   = root_slot;
        active_cnt = 1u;

        auto node_better = [](const DecodeWorkspace::AStarNode& a,
                              const DecodeWorkspace::AStarNode& b) noexcept -> bool {
            if (a.f_cost < b.f_cost - 1e-12) return true;
            if (b.f_cost < a.f_cost - 1e-12) return false;
            if (a.g_cost < b.g_cost - 1e-12) return true;
            if (b.g_cost < a.g_cost - 1e-12) return false;
            if (a.syn_wt != b.syn_wt) return a.syn_wt < b.syn_wt;
            if (a.depth != b.depth) return a.depth < b.depth;
            if (a.depth > 0u) return a.flips[a.depth - 1u] < b.flips[b.depth - 1u];
            return false;
        };

        std::uint32_t exp_used = 0u;
        while (active_cnt > 0u && exp_used < budget) {
            // Select best node (lowest f_cost) in active beam.
            std::uint32_t best_idx = 0u;
            for (std::uint32_t i = 1u; i < active_cnt; ++i) {
                if (node_better(ws_.astar_nodes_a[i], ws_.astar_nodes_a[best_idx])) {
                    best_idx = i;
                }
            }
            const DecodeWorkspace::AStarNode cur = ws_.astar_nodes_a[best_idx];
            std::copy_n(ws_.astar_syn_a.data() + static_cast<std::size_t>(cur.slot) * sw,
                        sw, popped_syn);
            free_slots[free_top++] = cur.slot;
            if (best_idx + 1u < active_cnt) {
                ws_.astar_nodes_a[best_idx] = ws_.astar_nodes_a[active_cnt - 1u];
            }
            --active_cnt;
            ++exp_used;

            // Fail-first branching: pick lowest-degree unsatisfied detector d* in popped_syn.
            Index best_d = kInvalidIndex;
            Index best_deg = kInvalidIndex;
            for (std::size_t w = 0; w < sw; ++w) {
                std::uint64_t bits = popped_syn[w];
                const std::size_t base = w * 64u;
                while (bits) {
                    const unsigned int b = static_cast<unsigned int>(std::countr_zero(bits));
                    const std::size_t d = base + b;
                    if (d < m) {
                        const Index deg = csr_ptr[d + 1u] - csr_ptr[d];
                        if (deg > 0u && (best_d == kInvalidIndex || deg < best_deg)) {
                            best_d   = static_cast<Index>(d);
                            best_deg = deg;
                        }
                    }
                    bits &= (bits - 1ULL);
                }
            }
            if (best_d == kInvalidIndex) continue;

            // Collect and sort candidate mechanisms incident to d* by BP-posterior-adjusted cost.
            ws_.astar_cand_list.clear();
            for (Index e = csr_ptr[best_d]; e < csr_ptr[best_d + 1u]; ++e) {
                const Index j = csr_col[e];
                bool already_flipped = false;
                for (std::uint32_t k = 0; k < cur.depth; ++k) {
                    if (cur.flips[k] == j) {
                        already_flipped = true;
                        break;
                    }
                }
                if (already_flipped) continue;
                const double step_cost = astar_step_cost(j);
                ws_.astar_cand_list.push_back(DecodeWorkspace::AStarCand{j, step_cost});
            }
            std::sort(ws_.astar_cand_list.begin(), ws_.astar_cand_list.end(),
                      [](const DecodeWorkspace::AStarCand& a, const DecodeWorkspace::AStarCand& b) noexcept {
                          if (a.cost < b.cost - 1e-12) return true;
                          if (b.cost < a.cost - 1e-12) return false;
                          return a.var < b.var;
                      });

            const std::size_t max_branch = std::min<std::size_t>(ws_.astar_cand_list.size(), static_cast<std::size_t>(B) * 2u);
            for (std::size_t ci = 0; ci < max_branch; ++ci) {
                const Index j = ws_.astar_cand_list[ci].var;
                const double step_cost = ws_.astar_cand_list[ci].cost;
                std::copy_n(popped_syn, sw, child_syn);
                for (Index k = csc_ptr[j]; k < csc_ptr[j + 1u]; ++k) {
                    const Index d = csc_row[k];
                    child_syn[d >> 6] ^= (1ULL << (d & 63u));
                }
                std::uint32_t c_wt = 0u;
                const double c_h = compute_h_and_wt(child_syn, c_wt);
                const double c_g = cur.g_cost + step_cost;
                const double c_f = c_g + c_h;

                if (c_wt == 0u) {
                    // Valid solution found! Reconstruct e_cand = base_corr XOR flips XOR {j}.
                    std::copy_n(ws_.astar_base_corr.data(), n, ws_.astar_cand_corr.data());
                    for (std::uint32_t k = 0; k < cur.depth; ++k) {
                        ws_.astar_cand_corr[cur.flips[k]] ^= 1u;
                    }
                    ws_.astar_cand_corr[j] ^= 1u;
                    if (graph_.satisfies_syndrome(ws_.astar_cand_corr, raw_syndrome)) {
                        ++solutions_out;
                        emit_solution(ws_.astar_cand_corr);
                    }
                    continue;
                }

                if (cur.depth + 1u >= DecodeWorkspace::kMaxAStarDepth) continue;

                // Deduplicate against active beam (update if strictly cheaper).
                bool dup_handled = false;
                for (std::uint32_t i = 0; i < active_cnt; ++i) {
                    auto& existing = ws_.astar_nodes_a[i];
                    if (existing.syn_wt != c_wt) continue;
                    const std::uint64_t* esyn = ws_.astar_syn_a.data() + static_cast<std::size_t>(existing.slot) * sw;
                    if (syn_equal(esyn, child_syn)) {
                        if (c_f < existing.f_cost - 1e-12 ||
                            (std::fabs(c_f - existing.f_cost) <= 1e-12 && c_g < existing.g_cost - 1e-12)) {
                            const std::uint32_t keep_slot = existing.slot;
                            existing = cur;
                            existing.flips[cur.depth] = j;
                            existing.depth  = cur.depth + 1u;
                            existing.g_cost = c_g;
                            existing.h_cost = c_h;
                            existing.f_cost = c_f;
                            existing.syn_wt = c_wt;
                            existing.slot   = keep_slot;
                        }
                        dup_handled = true;
                        break;
                    }
                }
                if (dup_handled) continue;

                DecodeWorkspace::AStarNode cand = cur;
                cand.flips[cur.depth] = j;
                cand.depth  = cur.depth + 1u;
                cand.g_cost = c_g;
                cand.h_cost = c_h;
                cand.f_cost = c_f;
                cand.syn_wt = c_wt;

                if (active_cnt < B) {
                    const std::uint32_t slot = free_slots[--free_top];
                    std::copy_n(child_syn, sw, ws_.astar_syn_a.data() + static_cast<std::size_t>(slot) * sw);
                    cand.slot = slot;
                    ws_.astar_nodes_a[active_cnt++] = cand;
                } else {
                    // Replace worst node in fixed-capacity beam if strictly better.
                    std::uint32_t worst_idx = 0u;
                    for (std::uint32_t i = 1u; i < active_cnt; ++i) {
                        if (node_better(ws_.astar_nodes_a[worst_idx], ws_.astar_nodes_a[i])) {
                            worst_idx = i;
                        }
                    }
                    if (node_better(cand, ws_.astar_nodes_a[worst_idx])) {
                        const std::uint32_t reuse_slot = ws_.astar_nodes_a[worst_idx].slot;
                        std::copy_n(child_syn, sw, ws_.astar_syn_a.data() + static_cast<std::size_t>(reuse_slot) * sw);
                        cand.slot = reuse_slot;
                        ws_.astar_nodes_a[worst_idx] = cand;
                    }
                }
            }
        }
        return exp_used;
    };

    const bool has_bp_lock = lock_confident_flips;
    if (has_bp_lock) {
        const std::uint32_t sol_before = solutions_out;
        const std::uint32_t used1 = run_beam_pass(/*use_locking=*/true, max_exp);
        expansions_out += used1;
        // If locked pass found nothing and expansion budget remains, run a clean raw-syndrome pass.
        if (solutions_out == sol_before && expansions_out < max_exp) {
            expansions_out += run_beam_pass(/*use_locking=*/false, max_exp - expansions_out);
        }
    } else {
        expansions_out += run_beam_pass(/*use_locking=*/false, max_exp);
    }
}

// -----------------------------------------------------------------------------
// Top-Level 4-Stage Hybrid Fusion Entry Point (ZERO HEAP ALLOCATION)
// -----------------------------------------------------------------------------
DecodeResult RelayBPDecoder::decode(std::span<const Bit> syndrome,
                                    std::span<const Scalar> prior_llrs,
                                    std::span<Bit> correction_out) noexcept {
    DecodeResult res{};
    const std::size_t n   = graph_.num_vars();
    const std::size_t m   = graph_.num_checks();
    const std::size_t nnz = graph_.num_edges();

    // Defensive span bounds validation (never read/write OOB on malformed caller spans).
    if (syndrome.size() < m || prior_llrs.size() < n || correction_out.size() < n || n == 0) {
        return res;
    }

    const Scalar    clip_d_v = config_.stage1.llr_clip;
    const bool      acc_mode = config_.accuracy_mode;
    const std::uint32_t eff_ens = std::max<std::uint32_t>(1u, config_.ensemble_size);
    const bool      use_ens  = (eff_ens > 1u);
    const bool      use_coset_lse =
        config_.coset_marginalization && (acc_mode || use_ens) &&
        has_observables() && (ws_.coset_cap > 0u) && (!ws_.sol_hash_table.empty());

    // ---- Stage 0: Local Syndrome Preprocessor ----
    std::uint32_t syn_weight = 0;
    const std::uint64_t syn_hash = Stage0LookupTable::hash_syndrome(syndrome.first(m), syn_weight);

    // Zero syndrome always has globally optimal solution e = 0 with W(0) = 0.0.
    // Immediate fast exit skips all ensemble/relay/BP work.
    if (syn_weight == 0) {
        std::fill_n(correction_out.data(), n, Bit{0});
        std::fill_n(ws_.hard.data(), n, Bit{0});
        std::fill_n(ws_.oscillation_count.data(), n, 0u);
        res.converged              = true;
        res.stage                  = config_.stage0.enabled ? DecodeStage::Stage0 : DecodeStage::Stage1;
        res.solutions_found        = 1;
        res.unique_solutions       = 1;
        res.best_weight            = 0.0;
        res.ensemble_best_member   = 0;
        res.total_candidates_found = 1;
        res.cosets_found           = has_observables() ? 1u : 0u;
        res.best_log_z             = 0.0;
        res.ensemble_members_run   = 0u;
        res.consensus_stopped      = false;
        res.confidence_gap         = 1e6f;
        return res;
    }

    auto hash_solution = [&](std::span<const Bit> sol) noexcept -> std::uint64_t {
        std::uint64_t h = 0x9E3779B97F4A7C15ULL;
        const Bit* __restrict s = sol.data();
        for (std::size_t v = 0; v < n; ++v) {
            if (s[v] & 1u) {
                h ^= splitmix64_mix(static_cast<std::uint64_t>(v) + 1ULL);
            }
        }
        return h;
    };

    // O(1) generation-stamped hash table reset helpers (zero heap alloc).
    auto reset_sol_table = [&]() noexcept {
        if (ws_.sol_hash_table.empty()) return;
        if (ws_.sol_hash_gen == std::numeric_limits<std::uint32_t>::max()) {
            for (auto& e : ws_.sol_hash_table) e.gen = 0u;
            ws_.sol_hash_gen = 0u;
        }
        ++ws_.sol_hash_gen;
    };

    // Returns true iff hash was newly inserted (false if duplicate or table full).
    auto insert_sol_hash = [&](std::uint64_t h, bool& table_full_out) noexcept -> bool {
        table_full_out = false;
        if (ws_.sol_hash_table.empty()) return true;
        const std::uint32_t gen = ws_.sol_hash_gen;
        const std::size_t mask = ws_.sol_hash_mask;
        std::size_t slot = static_cast<std::size_t>(splitmix64_mix(h)) & mask;
        for (std::size_t probe = 0; probe <= mask; ++probe) {
            auto& ent = ws_.sol_hash_table[slot];
            if (ent.gen != gen) {
                ent.hash = h;
                ent.gen  = gen;
                return true;
            }
            if (ent.hash == h) {
                return false;
            }
            slot = (slot + 1u) & mask;
        }
        table_full_out = true;
        return false;
    };

    auto reset_coset_table = [&]() noexcept {
        if (ws_.coset_table.empty()) return;
        if (ws_.coset_gen == std::numeric_limits<std::uint32_t>::max()) {
            for (auto& c : ws_.coset_table) c.gen = 0u;
            ws_.coset_gen = 0u;
        }
        ++ws_.coset_gen;
        ws_.coset_rep_used = 0u;
    };

    auto cur_obs_matches = [&](const DecodeWorkspace::CosetEntry& ent,
                               std::uint64_t obs_mask) noexcept -> bool {
        if (ws_.obs_words <= 1u) {
            return ent.obs_mask == obs_mask;
        }
        const std::uint64_t* a = ws_.coset_obs_words.data() +
            static_cast<std::size_t>(ent.rep_slot) * ws_.obs_words;
        const std::uint64_t* b = ws_.cur_obs_words.data();
        for (std::size_t w = 0; w < ws_.obs_words; ++w) {
            if (a[w] != b[w]) return false;
        }
        return true;
    };

    // Update coset Log-Sum-Exp entry for a DISTINCT error vector `sol` with exact FP64 true_cost.
    auto update_coset_lse = [&](std::span<const Bit> sol,
                                double true_cost,
                                DecodeStage stage,
                                std::uint32_t member,
                                std::uint64_t obs_mask,
                                std::uint64_t obs_hash,
                                std::uint32_t& num_cosets_io) noexcept {
        const std::uint32_t gen = ws_.coset_gen;
        const std::size_t mask  = ws_.coset_mask;
        std::size_t slot = static_cast<std::size_t>(obs_hash) & mask;
        for (std::size_t probe = 0; probe <= mask; ++probe) {
            auto& ent = ws_.coset_table[slot];
            if (ent.gen != gen) {
                if (ws_.coset_rep_used >= ws_.coset_cap) return; // Hard cap reached (zero alloc).
                const std::uint32_t rep_id = ws_.coset_rep_used++;
                ent.obs_mask    = obs_mask;
                ent.obs_hash    = obs_hash;
                ent.log_z       = -true_cost;
                ent.best_w      = true_cost;
                ent.best_stage  = stage;
                ent.best_member = member;
                ent.count       = 1u;
                ent.gen         = gen;
                ent.rep_slot    = rep_id;
                std::copy_n(sol.data(), n, ws_.coset_reps.data() + static_cast<std::size_t>(rep_id) * n);
                if (ws_.obs_words > 1u) {
                    std::copy_n(ws_.cur_obs_words.data(), ws_.obs_words,
                                ws_.coset_obs_words.data() + static_cast<std::size_t>(rep_id) * ws_.obs_words);
                }
                ++num_cosets_io;
                return;
            }
            if (ent.obs_hash == obs_hash && cur_obs_matches(ent, obs_mask)) {
                ent.log_z = simd::logaddexp_f64(ent.log_z, -true_cost);
                ++ent.count;
                if (true_cost < ent.best_w) {
                    ent.best_w      = true_cost;
                    ent.best_stage  = stage;
                    ent.best_member = member;
                    std::copy_n(sol.data(), n, ws_.coset_reps.data() + static_cast<std::size_t>(ent.rep_slot) * n);
                }
                return;
            }
            slot = (slot + 1u) & mask;
        }
    };

    auto pick_winning_coset = [&](std::span<Bit> out_corr,
                                  double& win_log_z_out,
                                  double& win_best_w_out,
                                  double& win_gap_out,
                                  DecodeStage& win_stage_out,
                                  std::uint32_t& win_member_out) noexcept -> bool {
        const std::uint32_t gen = ws_.coset_gen;
        bool found = false;
        std::uint32_t found_cnt = 0u;
        double best_lz   = -std::numeric_limits<double>::infinity();
        double second_lz = -std::numeric_limits<double>::infinity();
        double best_w    = std::numeric_limits<double>::infinity();
        std::uint32_t best_rep = 0u;
        DecodeStage best_st = DecodeStage::None;
        std::uint32_t best_mem = 0u;
        for (const auto& ent : ws_.coset_table) {
            if (ent.gen != gen) continue;
            ++found_cnt;
            const bool better =
                !found ||
                (ent.log_z > best_lz + 1e-12) ||
                (std::fabs(ent.log_z - best_lz) <= 1e-12 &&
                 (ent.best_w < best_w - 1e-12 ||
                  (std::fabs(ent.best_w - best_w) <= 1e-12 && ent.rep_slot < best_rep)));
            if (better) {
                if (found) second_lz = std::max(second_lz, best_lz);
                found    = true;
                best_lz  = ent.log_z;
                best_w   = ent.best_w;
                best_rep = ent.rep_slot;
                best_st  = ent.best_stage;
                best_mem = ent.best_member;
            } else if (ent.log_z > second_lz) {
                second_lz = ent.log_z;
            }
        }
        if (found) {
            std::copy_n(ws_.coset_reps.data() + static_cast<std::size_t>(best_rep) * n,
                        n, out_corr.data());
            win_log_z_out  = best_lz;
            win_best_w_out = best_w;
            win_stage_out  = best_st;
            win_member_out = best_mem;
            if (found_cnt >= 2u && std::isfinite(best_lz) && std::isfinite(second_lz)) {
                win_gap_out = std::max(0.0, best_lz - second_lz);
            } else {
                win_gap_out = -1.0;
            }
        }
        return found;
    };

    const std::uint64_t base_shot_seed = splitmix64_mix(
        base_seed_ ^ splitmix64_mix(syn_hash ^ (static_cast<std::uint64_t>(syn_weight) * 0x9E3779B97F4A7C15ULL)));

    // ---- v7.1.0 PanDEMonium-FEED (FEED Section III.3 Hybrid-FEED) ----
    // NEVER bypass the proven v5.0.0 Interleaved PanDEMonium + Flooding AVX-512F +
    // OSD-CS + Residual Beam-A* pipeline! When enable_feed is set, every valid candidate
    // is lowered via FEED Stage-2 (S_DEM^(3) U S_DEM^(4) Greedy Valley Descent) into pool C,
    // enabling post-descent consensus early-stop, followed by Stage-3 Disjoint-Fragment
    // Recombination and Stage-4 Low-Temperature Free Energy Selection (F_l = E_l - S_l).
    const bool use_feed = config_.enable_feed && (ws_.feed_ws.pool_cap > 0u);
    auto& fws = ws_.feed_ws;
    constexpr std::size_t kFeedMemberMaskWords = 2u; // Covers up to 128 ensemble members (zero heap alloc).
    std::uint64_t feed_class_member_mask[FeedWorkspace::kMaxClasses][kFeedMemberMaskWords]{};
    if (use_feed) {
        fws.reset_for_shot();
        res.feed_triggered = true;
        res.feed_w3_stabs  = static_cast<std::uint32_t>(feed_plan_.num_w3);
        res.feed_w4_stabs  = static_cast<std::uint32_t>(feed_plan_.num_w4);
    }

    auto compute_feed_obs = [&](std::span<const Bit> sol,
                                std::uint64_t& om_out,
                                std::uint64_t& oh_out) noexcept {
        om_out = 0ULL;
        oh_out = 0ULL;
        if (!has_observables()) return;
        const std::size_t ow = fws.obs_words;
        if (ow == 0u) {
            for (std::size_t j = 0u; j < n; ++j) {
                if ((sol[j] & 1u) == 0u) continue;
                for (Index k = obs_ptr_[j]; k < obs_ptr_[j + 1u]; ++k) {
                    om_out ^= (1ULL << static_cast<unsigned int>(obs_idx_[k]));
                }
            }
            // Exact match with src/feed.cpp compute_obs_hash_from_words(&om_out, 1u)
            oh_out = 0xCBF29CE484222325ULL ^ splitmix64_mix(om_out);
        } else {
            std::fill_n(fws.cand_obs_words.data(), ow, 0ULL);
            for (std::size_t j = 0u; j < n; ++j) {
                if ((sol[j] & 1u) == 0u) continue;
                for (Index k = obs_ptr_[j]; k < obs_ptr_[j + 1u]; ++k) {
                    const Index r = obs_idx_[k];
                    fws.cand_obs_words[static_cast<std::size_t>(r) >> 6u] ^=
                        (1ULL << (static_cast<unsigned int>(r) & 63u));
                }
            }
            om_out = fws.cand_obs_words[0];
            std::uint64_t h = 0xCBF29CE484222325ULL;
            for (std::size_t w = 0u; w < ow; ++w) {
                h ^= splitmix64_mix(fws.cand_obs_words[w] ^
                                    (static_cast<std::uint64_t>(w) * 0x9E3779B97F4A7C15ULL));
            }
            oh_out = h;
        }
    };

    auto feed_lower_and_insert = [&](std::span<const Bit> sol,
                                     DecodeStage stage,
                                     std::uint32_t member) noexcept -> std::span<const Bit> {
        const bool from_bp = (stage == DecodeStage::Stage0 ||
                              stage == DecodeStage::Stage1 ||
                              stage == DecodeStage::Stage2);
        std::copy_n(sol.data(), n, fws.run_cand.data());
        double ce = 0.0;
        std::uint64_t cz = 0ULL;
        feed_compute_energy_and_hash(feed_plan_, ws_.orig_prior_d, fws.run_cand, ce, cz);
        res.feed_descent_flips += feed_greedy_valley_descent(
            feed_plan_, fws, ws_.orig_prior_d, fws.run_cand, ce, cz);
        std::uint64_t om = 0ULL, oh = 0ULL;
        compute_feed_obs(fws.run_cand, om, oh);
        std::uint32_t cid = kInvalidIndex;
        bool is_new = false;
        bool class_replaced = false;
        (void)feed_insert_candidate(
            feed_plan_, fws, fws.run_cand, ce, cz, om, oh,
            fws.obs_words > 0u ? std::span<const std::uint64_t>(fws.cand_obs_words.data(), fws.obs_words)
                               : std::span<const std::uint64_t>{},
            stage, from_bp, cid, is_new, &class_replaced);
        if (cid != kInvalidIndex && cid < fws.class_count) {
            if (class_replaced) {
                feed_class_member_mask[cid][0] = 0ULL;
                feed_class_member_mask[cid][1] = 0ULL;
            }
            auto& cl = fws.classes[cid];
            ++cl.votes;
            if (std::fabs(ce - cl.min_energy) <= 1e-5) {
                ++cl.min_energy_votes;
            }
            if (member < kFeedMemberMaskWords * 64u) {
                feed_class_member_mask[cid][member >> 6u] |= (1ULL << (member & 63u));
            }
        }
        return std::span<const Bit>(fws.run_cand.data(), n);
    };

    auto unanimous_confidence = [](std::uint32_t conv_legs, double min_energy) noexcept -> float {
        const double e = std::isfinite(min_energy) ? min_energy : 0.0;
        const double raw = 100.0 + 10.0 * std::log1p(static_cast<double>(conv_legs)) - e;
        return sanitize_confidence(std::clamp(raw, 25.0, 1e5));
    };

    auto feed_finalize = [&](std::uint32_t members_exec,
                             std::uint32_t num_cosets_in,
                             std::uint32_t conv_legs_in,
                             bool skip_recomb) noexcept -> bool {
        res.feed_runs_executed = members_exec;
        // Stage 3: Disjoint-Fragment Candidate Recombination across lowered pool C.
        res.feed_recomb_added = skip_recomb
            ? 0u
            : feed_disjoint_recombine(
                  graph_, feed_plan_, fws, num_obs_, obs_ptr_, obs_idx_, ws_.orig_prior_d, 12u);
        res.feed_pool_size     = fws.pool_count;
        res.feed_classes_found = fws.class_count;
        // Stage 4: Low-Temperature Free Energy Selector (F_l = E_l - S_l).
        const std::uint32_t win_cid = feed_select_free_energy(
            feed_plan_, fws, ws_.orig_prior_d,
            config_.feed_delta_skip,
            config_.feed_class_window,
            config_.feed_expand_limit,
            config_.feed_entropy_limit,
            config_.feed_max_bfs_states,
            res.feed_bfs_ran,
            res.feed_bfs_expanded,
            res.feed_best_free_energy);
        if (win_cid != kInvalidIndex && win_cid < fws.class_count) {
            const auto& cl = fws.classes[win_cid];
            feed_unpack_bits(
                fws.pool_bits.data() + static_cast<std::size_t>(cl.saddle_slot) * fws.words_per_cand,
                correction_out.data(), n);
            res.converged    = true;
            res.stage        = DecodeStage::FEED;
            res.best_weight  = cl.min_energy;
            res.best_log_z   = -cl.free_energy;
            res.cosets_found = std::max(num_cosets_in, fws.class_count);
            if (fws.class_count >= 2u) {
                double second_fe = std::numeric_limits<double>::infinity();
                double second_e  = std::numeric_limits<double>::infinity();
                for (std::uint32_t cid = 0u; cid < fws.class_count; ++cid) {
                    if (cid == win_cid) continue;
                    const auto& other = fws.classes[cid];
                    if (other.free_energy < second_fe) second_fe = other.free_energy;
                    if (other.min_energy < second_e)   second_e  = other.min_energy;
                }
                if (std::isfinite(cl.free_energy) && std::isfinite(second_fe)) {
                    res.confidence_gap = sanitize_confidence(std::max(0.0, second_fe - cl.free_energy));
                } else if (std::isfinite(cl.min_energy) && std::isfinite(second_e)) {
                    res.confidence_gap = sanitize_confidence(std::max(0.0, second_e - cl.min_energy));
                } else {
                    res.confidence_gap = 0.0f;
                }
            } else {
                const std::uint32_t conv_legs = std::max(conv_legs_in, cl.votes);
                res.confidence_gap = unanimous_confidence(conv_legs, cl.min_energy);
            }
            return true;
        }
        return false;
    };

    // ---- Perturbed-Prior Ensemble Path (PanDEMonium-style, ZERO heap allocation) ----
    if (use_ens) {
        // Save true unperturbed channel LLRs in BOTH FP64 (exact scoring) and 64B-aligned FP32 (AVX-512F BP).
        for (std::size_t v = 0; v < n; ++v) {
            const double ld = clip_d(prior_llrs[v], clip_d_v);
            ws_.orig_prior_d[v] = ld;
            ws_.orig_prior_f[v] = static_cast<MsgScalar>(ld);
        }

        reset_sol_table();
        if (use_coset_lse) reset_coset_table();

        bool          ens_best_found = false;
        Scalar        ens_best_cost  = std::numeric_limits<Scalar>::infinity();
        DecodeStage   ens_best_stage = DecodeStage::None;
        std::uint32_t ens_best_mem   = 0;
        std::uint32_t ens_total_cand = 0;
        std::uint32_t ens_unique     = 0;
        std::uint32_t num_cosets     = 0;
        std::uint32_t tot_s1_iters   = 0;
        std::uint32_t tot_s2_iters   = 0;
        std::uint32_t tot_legs       = 0;
        std::uint32_t tot_flips      = 0;
        std::uint32_t best_osd_cl    = 0;
        std::uint32_t best_max_cl    = 0;

        // Track consensus state across ensemble members (when consensus_early_stop >= 2).
        bool          obs_consensus_init  = false;
        std::uint64_t obs_consensus_mask  = 0ULL;
        std::uint64_t obs_consensus_hash  = 0ULL;
        bool          obs_consensus_valid = true;
        bool          all_members_bp_ok      = true;
        std::uint32_t members_run            = 0u;
        std::uint32_t converged_bp_legs      = 0u;
        bool          consensus_stopped      = false;
        bool          unanimous_cons_stopped = false;
        bool          race_interleaved       = false;
        std::uint32_t race_rounds            = 0u;
        bool          astar_triggered        = false;
        std::uint32_t astar_expansions       = 0u;
        std::uint32_t astar_solutions        = 0u;
        bool          have_post_snap         = false;

        // Scale-aware energy guard for unanimous K-leg consensus early exit.
        const double max_early_energy = [&]() noexcept -> double {
            if (config_.fast_cons_max_energy > 0.0) {
                return config_.fast_cons_max_energy;
            }
            if (!use_feed || !fast_conf_exit_enabled_ || config_.fast_cons_min_legs == 0u) {
                return 0.0;
            }
            double mean_e = 0.0;
            double var_e  = 0.0;
            for (std::size_t v = 0u; v < n; ++v) {
                const double llr = std::fabs(ws_.orig_prior_d[v]);
                if (llr >= 35.0) continue;
                const double ex = std::exp(-llr);
                const double p  = ex / (1.0 + ex);
                mean_e += p * llr;
                var_e  += p * (1.0 - p) * llr * llr;
            }
            const double std_e = std::sqrt(std::max(0.0, var_e));
            if (config_.fast_cons_min_legs <= 3u) {
                return std::max(35.0, mean_e + 2.5 * std_e);
            }
            if (config_.fast_cons_min_legs <= 5u) {
                return std::max(30.0, mean_e + 1.8 * std_e);
            }
            return std::max(25.0, mean_e + 1.2 * std_e);
        }();
        if (ws_.astar_beam_cap > 0u) {
            std::fill_n(ws_.astar_post_snap.data(), n, 0.0f);
        }

        auto record_ens_candidate = [&](std::span<const Bit> raw_sol, DecodeStage stage, std::uint32_t member,
                                        std::uint64_t* om_out = nullptr,
                                        std::uint64_t* oh_out = nullptr) noexcept {
            // In PanDEMonium-FEED mode, lower every valid candidate via Stage-2 Greedy Valley Descent
            // into pool C FIRST so downstream scoring, Coset LSE, and consensus voting all operate
            // on valley saddle-point energies E_l.
            const std::span<const Bit> sol = use_feed
                ? feed_lower_and_insert(raw_sol, stage, member)
                : raw_sol;
            // Global selection ALWAYS scores using TRUE unperturbed prior LLRs in exact FP64.
            const double true_cost = compute_abs_llr_weight_d(sol, ws_.orig_prior_d);
            ++ens_total_cand;
            if (!ens_best_found || true_cost < ens_best_cost) {
                ens_best_found = true;
                ens_best_cost  = true_cost;
                ens_best_stage = stage;
                ens_best_mem   = member;
                std::copy_n(sol.data(), n, ws_.ens_best_hard.data());
            }

            const std::uint64_t h = hash_solution(sol);
            bool table_full = false;
            const bool is_new = insert_sol_hash(h, table_full);
            if (is_new) {
                ++ens_unique;
            }

            if (has_observables() && (use_coset_lse || config_.consensus_early_stop >= 2u || om_out != nullptr)) {
                std::uint64_t oh = 0ULL;
                const std::uint64_t om = compute_obs_mask_and_hash(sol, oh);
                if (om_out) *om_out = om;
                if (oh_out) *oh_out = oh;
                if (use_coset_lse && is_new) {
                    update_coset_lse(sol, true_cost, stage, member, om, oh, num_cosets);
                }
                if (config_.consensus_early_stop >= 2u) {
                    if (!obs_consensus_init) {
                        obs_consensus_init = true;
                        obs_consensus_mask = om;
                        obs_consensus_hash = oh;
                    } else if (oh != obs_consensus_hash ||
                               (ws_.obs_words <= 1u && om != obs_consensus_mask) ||
                               (use_coset_lse && num_cosets > 1u)) {
                        obs_consensus_valid = false;
                    }
                }
            } else if (config_.consensus_early_stop >= 2u && ens_unique > 1u) {
                obs_consensus_valid = false;
            }
        };

        auto feed_consensus_reached = [&]() noexcept -> bool {
            if (!use_feed || config_.feed_votes == 0u || fws.class_count == 0u) return false;
            std::uint32_t best_cid = 0u;
            for (std::uint32_t ci = 1u; ci < fws.class_count; ++ci) {
                if (fws.classes[ci].min_energy < fws.classes[best_cid].min_energy) {
                    best_cid = ci;
                }
            }
            const std::uint32_t min_members = std::min<std::uint32_t>(eff_ens, 2u);
            const std::uint32_t distinct_m =
                static_cast<std::uint32_t>(std::popcount(feed_class_member_mask[best_cid][0]) +
                                           std::popcount(feed_class_member_mask[best_cid][1]));
            return (fws.classes[best_cid].votes >= config_.feed_votes) &&
                   (distinct_m >= min_members);
        };

        auto unanimous_cons_reached = [&]() noexcept -> bool {
            if (!use_feed || !fast_conf_exit_enabled_ || config_.fast_cons_min_legs == 0u) {
                return false;
            }
            if (converged_bp_legs < config_.fast_cons_min_legs) {
                return false;
            }
            if (has_observables()) {
                if (fws.class_count != 1u) return false;
                if (use_coset_lse && num_cosets != 1u) return false;
            } else {
                if (ens_unique != 1u) return false;
            }
            const double best_e = (fws.class_count > 0u) ? fws.classes[0].min_energy : ens_best_cost;
            return std::isfinite(best_e) && (best_e <= max_early_energy);
        };

        // Helper: fill ws_.prior_f for a given ensemble member deterministically.
        const double delta = config_.ensemble_delta;
        auto fill_member_priors = [&](std::uint32_t member) noexcept {
            if (member == 0u || delta <= 0.0) {
                std::copy_n(ws_.orig_prior_f.data(), n, ws_.prior_f.data());
            } else {
                const std::uint64_t m_mix = splitmix64_mix(
                    static_cast<std::uint64_t>(member) * 0xBF58476D1CE4E5B9ULL + 1ULL);
                for (std::size_t v = 0; v < n; ++v) {
                    const double llr = ws_.orig_prior_d[v];
                    double p_j = 0.0;
                    if (llr >= 0.0) {
                        p_j = 1.0 / (1.0 + std::exp(llr));
                    } else {
                        const double ex = std::exp(llr);
                        p_j = ex / (1.0 + ex);
                    }
                    const std::uint64_t h = splitmix64_mix(
                        base_seed_ ^ m_mix ^
                        splitmix64_mix(static_cast<std::uint64_t>(v) * 0x94D049BB133111EBULL + 1ULL));
                    const double u01  = static_cast<double>(h >> 11) * (1.0 / 9007199254740992.0);
                    const double u_jm = 2.0 * u01 - 1.0;
                    const double p_pert = (p_j <= 0.5)
                        ? std::clamp(p_j * (1.0 + delta * u_jm), 1e-12, 0.499999)
                        : std::clamp(p_j * (1.0 + delta * u_jm), 0.500001, 1.0 - 1e-12);
                    ws_.prior_f[v] = static_cast<MsgScalar>(prob_to_llr(p_pert, clip_d_v));
                }
            }
            if (config_.stage0.enabled && config_.stage0.local_llr_hint) {
                apply_stage0_llr_hints(syndrome.first(m));
            }
        };

        auto member_seed_for = [&](std::uint32_t member) noexcept -> std::uint64_t {
            return (member == 0u)
                ? base_shot_seed
                : splitmix64_mix(
                    base_shot_seed ^
                    splitmix64_mix((static_cast<std::uint64_t>(member) + 1ULL) * 0xD1B54A32D192ED03ULL));
        };

        // Stage 0 exact weight-1 lookup is purely topological: run once before ensemble members.
        if (config_.stage0.enabled) {
            bool resolved = false;
            (void)run_stage0(syndrome.first(m), ws_.member_corr, syn_weight, syn_hash, resolved);
            if (resolved) {
                record_ens_candidate(ws_.member_corr, DecodeStage::Stage0, 0u);
            }
        }

        const std::uint32_t stop_target  = std::max<std::uint32_t>(1u, config_.relay.stop_nconv);
        const MsgScalar     rclip        = static_cast<MsgScalar>(config_.relay.llr_clip);
        const MsgScalar     rfixed_alpha = static_cast<MsgScalar>(config_.relay.fixed_alpha);
        const bool          radaptive    = config_.relay.adaptive_alpha;
        const bool          rlayered     = (config_.relay.schedule == BPSchedule::Layered);
        const Index* __restrict col_idx  = graph_.csr_col_idx().data();
        const std::uint32_t stall_lim    = config_.relay.stall_limit;
        const double        g_lo         = config_.relay.gamma_min;
        const double        g_hi         = config_.relay.gamma_max;
        const std::uint32_t cons_k       = config_.consensus_early_stop;
        const bool          use_race     = (config_.race_slice_legs > 0u) && (ws_.race_states.size() >= eff_ens);

        auto init_leg_messages = [&]() noexcept {
            simd::blend_prior_f32(ws_.eff_prior.data(),
                                  ws_.prior_f.data(),
                                  ws_.prev_posterior.data(),
                                  ws_.gamma.data(),
                                  n,
                                  rclip);
            if (rlayered) {
                std::copy_n(ws_.eff_prior.data(), n, ws_.posterior.data());
                for (std::size_t v = 0; v < n; ++v) {
                    ws_.hard[v] = (ws_.eff_prior[v] < 0.0f) ? 1u : 0u;
                }
            }
            std::fill_n(ws_.r_msg.data(), nnz, 0.0f);
            if (!rlayered) {
                for (std::size_t e = 0; e < nnz; ++e) {
                    ws_.q_msg[e] = ws_.eff_prior[col_idx[e]];
                }
            }
            if (apex_bp_enabled_) {
                sync_check_parity(syndrome.first(m), rlayered ? ws_.hard : ws_.prev_hard);
            } else {
                ws_.parity_synced = false;
            }
        };

        auto run_single_leg = [&](std::uint32_t max_iters,
                                  std::uint32_t& m_s2_iters_io,
                                  std::uint32_t& m_flips_io,
                                  std::uint32_t& m_best_syn_wt_io,
                                  std::uint32_t& m_solutions_io,
                                  std::uint32_t member,
                                  std::uint64_t* om_out,
                                  std::uint64_t* oh_out) noexcept -> bool {
            init_leg_messages();
            std::uint32_t no_flip_streak = 0;
            bool leg_converged = false;
            for (std::uint32_t iter = 1; iter <= max_iters; ++iter) {
                const MsgScalar alpha = radaptive
                    ? (iter < ws_.alpha_lut.size() ? ws_.alpha_lut[iter] : 1.0f)
                    : rfixed_alpha;
                std::uint32_t flips_iter = 0;
                const bool ok = rlayered
                    ? run_layered_check_iter(alpha, syndrome.first(m), rclip, /*use_memory=*/true, flips_iter, m_flips_io)
                    : run_dmem_check_var_iter(alpha,
                                              syndrome.first(m),
                                              rclip,
                                              /*use_memory=*/true,
                                              /*skip_q_update_if_converged=*/true,
                                              flips_iter,
                                              m_flips_io);
                ++m_s2_iters_io;

                if (ok) {
                    leg_converged = true;
                    ++m_solutions_io;
                    record_ens_candidate(ws_.hard, DecodeStage::Stage2, member, om_out, oh_out);
                    break;
                }

                if (flips_iter == 0) {
                    if (stall_lim > 0 && ++no_flip_streak >= stall_lim) break;
                } else {
                    no_flip_streak = 0;
                    const std::uint32_t wt = (apex_bp_enabled_ && ws_.parity_synced)
                        ? ws_.unsat_checks
                        : compute_syndrome_weight(ws_.hard, syndrome.first(m));
                    if (wt < m_best_syn_wt_io) {
                        m_best_syn_wt_io = wt;
                        std::copy_n(ws_.hard.data(), n, ws_.best_syn_hard.data());
                        std::copy_n(ws_.posterior.data(), n, ws_.best_posterior.data());
                    }
                }
            }
            if (rlayered && !leg_converged) {
                for (std::size_t v = 0; v < n; ++v) {
                    ws_.prev_posterior[v] = clip_f(ws_.posterior[v], rclip);
                }
            }
            return leg_converged;
        };

        auto effective_budget_for = [&](std::uint32_t best_wt) noexcept -> std::uint32_t {
            std::uint32_t eff = config_.relay.num_sets;
            if (!acc_mode && config_.relay.adaptive_budget) {
                const double syn_ratio = (m > 0) ? (static_cast<double>(best_wt) / static_cast<double>(m)) : 0.0;
                if (n > config_.relay.large_graph_vars || syn_ratio >= config_.relay.high_syn_ratio) {
                    eff = std::min(eff, config_.relay.large_graph_max_sets);
                } else if (n <= 512) {
                    eff = std::min(eff, config_.relay.compact_max_sets);
                }
            }
            return eff;
        };

        const std::uint32_t stag_limit = acc_mode
            ? ((config_.relay.leg_stagnation_limit > 0u && config_.relay.leg_stagnation_limit < config_.relay.num_sets)
                ? config_.relay.leg_stagnation_limit
                : 0u)
            : config_.relay.leg_stagnation_limit;

        if (use_race) {
            // ---- v5.0.0 Interleaved PanDEMonium Racing (arXiv:2612.17800) ----
            race_interleaved = true;
            const std::uint32_t slice = config_.race_slice_legs;
            bool conf_short_circuited = false;
            std::uint32_t conf_max_cl = 0u;
            double conf_min_mg = 0.0;

            // Phase A: Deterministic Stage-1 initialization per member.
            for (std::uint32_t member = 0; member < eff_ens; ++member) {
                auto& st = ws_.race_states[member];
                ++members_run;
                fill_member_priors(member);
                std::copy_n(ws_.prior_f.data(), n, st.prior_f.data());
                ws_.rng.reseed(member_seed_for(member));

                st.s1_iters           = 0u;
                st.s2_iters           = 0u;
                st.flips              = 0u;
                st.best_syn_wt        = syn_weight;
                st.solutions          = 0u;
                st.legs_done          = 0u;
                st.legs_run           = 0u;
                st.stagnant_legs      = 0u;
                st.pre_leg_done       = false;
                st.converged_bp       = false;
                st.done               = false;
                st.obs_init           = false;
                st.obs_agreed         = true;
                st.obs_mask           = 0ULL;
                st.obs_hash           = 0ULL;

                bool s1_ok = run_active_subgraph_bp(
                    syndrome.first(m), /*fill_full_posterior=*/true, st.s1_iters, st.flips);
                if (!s1_ok) {
                    s1_ok = run_stage1_nms(syndrome.first(m), st.s1_iters, st.flips, st.best_syn_wt);
                    if (!s1_ok && st.s1_iters >= config_.stage1.max_iter) {
                        s1_ok = try_prior_tilt(
                            syndrome.first(m),
                            member,
                            static_cast<MsgScalar>(config_.stage1.llr_clip),
                            st.s1_iters,
                            st.flips);
                    }
                }
                tot_s1_iters += st.s1_iters;
                tot_flips    += st.flips;
                if (member == 0u && ws_.astar_beam_cap > 0u) {
                    std::copy_n(ws_.posterior.data(), n, ws_.astar_post_snap.data());
                    have_post_snap = true;
                }

                if (s1_ok) {
                    // Cluster-Norm Confidence Switching Gate on member 0 Stage-1 convergence.
                    if (member == 0u && !use_feed && config_.confidence_max_cluster > 0u) {
                        const bool gate_pass = eval_confidence_gate(
                            ws_.hard, ws_.posterior, conf_max_cl, conf_min_mg);
                        res.confidence_max_cluster_wt = conf_max_cl;
                        res.confidence_min_margin     = conf_min_mg;
                        if (gate_pass) {
                            conf_short_circuited = true;
                            const double exact_w = compute_abs_llr_weight_d(ws_.hard, ws_.orig_prior_d);
                            std::copy_n(ws_.hard.data(), n, correction_out.data());
                            res.converged                  = true;
                            res.confidence_short_circuited = true;
                            res.stage                      = DecodeStage::Stage1;
                            res.stage1_iters               = st.s1_iters;
                            res.total_iters                = st.s1_iters;
                            res.total_flips                = st.flips;
                            res.solutions_found            = 1u;
                            res.total_candidates_found     = 1u;
                            res.unique_solutions           = 1u;
                            res.best_weight                = exact_w;
                            res.best_log_z                 = -exact_w;
                            res.cosets_found               = has_observables() ? 1u : 0u;
                            res.ensemble_best_member       = 0u;
                            res.ensemble_members_run       = 1u;
                            res.race_interleaved           = false;
                            res.race_rounds                = 0u;
                            res.confidence_gap             = unanimous_confidence(1u, exact_w);
                            return res;
                        }
                    } else if (member == 0u && use_feed && fast_conf_exit_enabled_ &&
                               config_.fast_conf_max_cluster > 0u &&
                               st.s1_iters <= config_.fast_conf_max_iters) {
                        double fc_min_nb = 0.0;
                        const bool fc_pass = eval_fast_conf_gate(
                            ws_.hard, ws_.posterior, conf_max_cl, conf_min_mg, fc_min_nb);
                        res.confidence_max_cluster_wt = conf_max_cl;
                        res.confidence_min_margin     = conf_min_mg;
                        if (fc_pass) {
                            conf_short_circuited = true;
                            const double exact_w = compute_abs_llr_weight_d(ws_.hard, ws_.orig_prior_d);
                            std::copy_n(ws_.hard.data(), n, correction_out.data());
                            res.converged                  = true;
                            res.confidence_short_circuited = true;
                            res.stage                      = DecodeStage::Stage1;
                            res.stage1_iters               = st.s1_iters;
                            res.total_iters                = st.s1_iters;
                            res.total_flips                = st.flips;
                            res.solutions_found            = 1u;
                            res.total_candidates_found     = 1u;
                            res.unique_solutions           = 1u;
                            res.best_weight                = exact_w;
                            res.best_log_z                 = -exact_w;
                            res.cosets_found               = has_observables() ? 1u : 0u;
                            res.ensemble_best_member       = 0u;
                            res.ensemble_members_run       = 1u;
                            res.race_interleaved           = false;
                            res.race_rounds                = 0u;
                            res.confidence_gap             = unanimous_confidence(1u, exact_w);
                            return res;
                        }
                    }

                    ++st.solutions;
                    ++converged_bp_legs;
                    st.converged_bp = true;
                    std::uint64_t om = 0ULL, oh = 0ULL;
                    record_ens_candidate(ws_.hard, DecodeStage::Stage1, member, &om, &oh);
                    st.obs_init = true;
                    st.obs_mask = om;
                    st.obs_hash = oh;
                    if (unanimous_cons_reached()) {
                        unanimous_cons_stopped = true;
                        consensus_stopped      = true;
                        break;
                    }
                }

                simd::clamp_f32(st.prev_posterior.data(), ws_.posterior.data(), n, rclip);
                std::copy_n(ws_.posterior.data(), n, st.posterior.data());
                std::copy_n(ws_.best_posterior.data(), n, st.best_posterior.data());
                std::copy_n(ws_.best_syn_hard.data(), n, st.best_syn_hard.data());
                std::copy_n(ws_.oscillation_count.data(), n, st.oscillation_count.data());
                st.rng                = ws_.rng;
                st.effective_num_sets = effective_budget_for(st.best_syn_wt);
                st.stag_limit         = stag_limit;
                st.done               = (!config_.relay.enabled || config_.relay.num_sets == 0u ||
                                         st.solutions >= stop_target);
            }
            (void)conf_short_circuited;

            // Phase B: Round-robin interleaved leg slicing across all active members.
            bool any_active = false;
            if (!unanimous_cons_stopped) {
                for (std::uint32_t member = 0; member < eff_ens; ++member) {
                    if (!ws_.race_states[member].done) { any_active = true; break; }
                }
            }

            while (any_active) {
                ++race_rounds;
                any_active = false;
                for (std::uint32_t member = 0; member < eff_ens; ++member) {
                    auto& st = ws_.race_states[member];
                    if (st.done) continue;

                    // Load per-member lightweight state.
                    std::copy_n(st.prior_f.data(), n, ws_.prior_f.data());
                    std::copy_n(st.prev_posterior.data(), n, ws_.prev_posterior.data());
                    std::copy_n(st.posterior.data(), n, ws_.posterior.data());
                    std::copy_n(st.best_posterior.data(), n, ws_.best_posterior.data());
                    std::copy_n(st.best_syn_hard.data(), n, ws_.best_syn_hard.data());
                    std::copy_n(st.oscillation_count.data(), n, ws_.oscillation_count.data());
                    ws_.rng = st.rng;

                    const std::uint32_t prev_s2    = st.s2_iters;
                    const std::uint32_t prev_flips = st.flips;
                    std::uint32_t slice_used = 0u;

                    if (!st.pre_leg_done && config_.relay.pre_iter > 0u) {
                        st.pre_leg_done = true;
                        const std::uint32_t wt_before = st.best_syn_wt;
                        std::fill_n(ws_.gamma.data(), n, static_cast<MsgScalar>(config_.relay.gamma0));
                        std::uint64_t om = 0ULL, oh = 0ULL;
                        const bool ok = run_single_leg(config_.relay.pre_iter, st.s2_iters, st.flips,
                                                       st.best_syn_wt, st.solutions, member, &om, &oh);
                        if (ok) {
                            st.converged_bp = true;
                            ++converged_bp_legs;
                            if (!st.obs_init) { st.obs_init = true; st.obs_mask = om; st.obs_hash = oh; }
                            else if (oh != st.obs_hash || (ws_.obs_words <= 1u && om != st.obs_mask)) {
                                st.obs_agreed = false;
                            }
                            if (unanimous_cons_reached()) {
                                unanimous_cons_stopped = true;
                                consensus_stopped      = true;
                            }
                        } else if (st.solutions == 0u) {
                            if (st.best_syn_wt >= wt_before) ++st.stagnant_legs;
                            else st.stagnant_legs = 0u;
                        }
                    }

                    while (!unanimous_cons_stopped && slice_used < slice &&
                           st.legs_done < st.effective_num_sets && st.solutions < stop_target) {
                        if (st.stag_limit > 0u && st.stagnant_legs >= st.stag_limit && st.solutions == 0u) {
                            st.done = true;
                            break;
                        }
                        const std::uint32_t wt_before = st.best_syn_wt;
                        ++st.legs_done;
                        ++st.legs_run;
                        ++tot_legs;
                        ++slice_used;
                        for (std::size_t v = 0; v < n; ++v) {
                            ws_.gamma[v] = static_cast<MsgScalar>(ws_.rng.next_uniform(g_lo, g_hi));
                        }
                        std::uint64_t om = 0ULL, oh = 0ULL;
                        const bool ok = run_single_leg(config_.relay.set_max_iter, st.s2_iters, st.flips,
                                                       st.best_syn_wt, st.solutions, member, &om, &oh);
                        if (ok) {
                            st.converged_bp = true;
                            ++converged_bp_legs;
                            if (!st.obs_init) { st.obs_init = true; st.obs_mask = om; st.obs_hash = oh; }
                            else if (oh != st.obs_hash || (ws_.obs_words <= 1u && om != st.obs_mask)) {
                                st.obs_agreed = false;
                            }
                            if (unanimous_cons_reached()) {
                                unanimous_cons_stopped = true;
                                consensus_stopped      = true;
                                break;
                            }
                        } else if (st.solutions == 0u) {
                            if (st.best_syn_wt >= wt_before) ++st.stagnant_legs;
                            else st.stagnant_legs = 0u;
                        }
                    }

                    tot_s2_iters += (st.s2_iters - prev_s2);
                    tot_flips    += (st.flips - prev_flips);

                    if (unanimous_cons_stopped) {
                        any_active = false;
                        break;
                    }

                    // Save per-member lightweight state.
                    std::copy_n(ws_.prev_posterior.data(), n, st.prev_posterior.data());
                    std::copy_n(ws_.posterior.data(), n, st.posterior.data());
                    std::copy_n(ws_.best_posterior.data(), n, st.best_posterior.data());
                    std::copy_n(ws_.best_syn_hard.data(), n, st.best_syn_hard.data());
                    std::copy_n(ws_.oscillation_count.data(), n, st.oscillation_count.data());
                    st.rng = ws_.rng;

                    if (st.solutions >= stop_target || st.legs_done >= st.effective_num_sets) {
                        st.done = true;
                    }
                    if (!st.done) any_active = true;

                    // Early-stop as soon as `cons_k` distinct members converged unanimously to the same
                    // obs_mask with zero competing cosets AND at least `stop_target` total valid solutions collected.
                    if (cons_k >= 2u && obs_consensus_valid && ens_best_found &&
                        (!use_coset_lse || num_cosets == 1u) &&
                        (has_observables() || ens_unique == 1u) &&
                        ens_total_cand >= stop_target) {
                        std::uint32_t agreed_bp = 0u;
                        for (std::uint32_t mm = 0; mm < eff_ens; ++mm) {
                            const auto& sm = ws_.race_states[mm];
                            if (sm.converged_bp && sm.obs_agreed && sm.obs_init) {
                                if (!has_observables() ||
                                    (sm.obs_hash == obs_consensus_hash &&
                                     (ws_.obs_words > 1u || sm.obs_mask == obs_consensus_mask))) {
                                    ++agreed_bp;
                                }
                            }
                        }
                        if (agreed_bp >= cons_k) {
                            consensus_stopped = true;
                            any_active = false;
                            break;
                        }
                    }

                    // Post-descent FEED consensus early-stop: stop remaining legs once the
                    // lowest-saddle-point logical class reaches `feed_votes` across distinct members.
                    if (feed_consensus_reached()) {
                        consensus_stopped = true;
                        any_active = false;
                        break;
                    }
                }
            }

            // Phase C: Stage-3a/3b OSD-CS fallback for any member with zero BP/Relay solutions.
            if (!unanimous_cons_stopped) {
                for (std::uint32_t member = 0; member < eff_ens; ++member) {
                    auto& st = ws_.race_states[member];
                    if (st.solutions > 0u) continue;
                    all_members_bp_ok = false;
                    if (!config_.stage3.enabled) continue;
                std::copy_n(st.prior_f.data(), n, ws_.prior_f.data());
                std::copy_n(st.posterior.data(), n, ws_.posterior.data());
                std::copy_n(st.best_posterior.data(), n, ws_.best_posterior.data());
                std::copy_n(st.best_syn_hard.data(), n, ws_.best_syn_hard.data());
                std::copy_n(st.oscillation_count.data(), n, ws_.oscillation_count.data());
                bool s3_solved = false;
                if (config_.stage3.enable_bitflip) {
                    if (run_stage3a_bitflip(syndrome.first(m), ws_.member_corr, tot_flips)) {
                        record_ens_candidate(ws_.member_corr, DecodeStage::Stage3a, member);
                        s3_solved = true;
                    }
                }
                if (!s3_solved && config_.stage3.enable_cluster_osd) {
                    std::uint32_t num_cl = 0;
                    std::uint32_t max_cl = 0;
                    if (run_stage3b_cluster_osd0(syndrome.first(m), ws_.member_corr, num_cl, max_cl)) {
                        best_osd_cl = std::max(best_osd_cl, num_cl);
                        best_max_cl = std::max(best_max_cl, max_cl);
                        record_ens_candidate(ws_.member_corr, DecodeStage::Stage3b, member);
                    }
                }
            }
            }
        } else {
            // ---- Sequential Ensemble Path (race_slice_legs == 0) ----
            for (std::uint32_t member = 0; member < eff_ens; ++member) {
                ++members_run;
                fill_member_priors(member);
                ws_.rng.reseed(member_seed_for(member));

                std::uint32_t m_s1_iters = 0;
                std::uint32_t m_s2_iters = 0;
                std::uint32_t m_flips    = 0;
                std::uint32_t m_best_syn_wt = syn_weight;
                std::uint32_t m_solutions = 0;

                bool s1_ok = run_active_subgraph_bp(
                    syndrome.first(m), /*fill_full_posterior=*/true, m_s1_iters, m_flips);
                if (!s1_ok) {
                    s1_ok = run_stage1_nms(syndrome.first(m), m_s1_iters, m_flips, m_best_syn_wt);
                    if (!s1_ok && m_s1_iters >= config_.stage1.max_iter) {
                        s1_ok = try_prior_tilt(
                            syndrome.first(m),
                            member,
                            static_cast<MsgScalar>(config_.stage1.llr_clip),
                            m_s1_iters,
                            m_flips);
                    }
                }
                tot_s1_iters += m_s1_iters;
                if (member == 0u && ws_.astar_beam_cap > 0u) {
                    std::copy_n(ws_.posterior.data(), n, ws_.astar_post_snap.data());
                    have_post_snap = true;
                }
                if (s1_ok) {
                    if (member == 0u && !use_feed && config_.confidence_max_cluster > 0u) {
                        std::uint32_t conf_max_cl = 0u;
                        double conf_min_mg = 0.0;
                        const bool gate_pass = eval_confidence_gate(
                            ws_.hard, ws_.posterior, conf_max_cl, conf_min_mg);
                        res.confidence_max_cluster_wt = conf_max_cl;
                        res.confidence_min_margin     = conf_min_mg;
                        if (gate_pass) {
                            const double exact_w = compute_abs_llr_weight_d(ws_.hard, ws_.orig_prior_d);
                            std::copy_n(ws_.hard.data(), n, correction_out.data());
                            res.converged                  = true;
                            res.confidence_short_circuited = true;
                            res.stage                      = DecodeStage::Stage1;
                            res.stage1_iters               = m_s1_iters;
                            res.total_iters                = m_s1_iters;
                            res.total_flips                = m_flips;
                            res.solutions_found            = 1u;
                            res.total_candidates_found     = 1u;
                            res.unique_solutions           = 1u;
                            res.best_weight                = exact_w;
                            res.best_log_z                 = -exact_w;
                            res.cosets_found               = has_observables() ? 1u : 0u;
                            res.ensemble_best_member       = 0u;
                            res.ensemble_members_run       = 1u;
                            res.confidence_gap             = unanimous_confidence(1u, exact_w);
                            return res;
                        }
                    } else if (member == 0u && use_feed && fast_conf_exit_enabled_ &&
                               config_.fast_conf_max_cluster > 0u &&
                               m_s1_iters <= config_.fast_conf_max_iters) {
                        std::uint32_t conf_max_cl = 0u;
                        double conf_min_mg = 0.0;
                        double fc_min_nb = 0.0;
                        const bool fc_pass = eval_fast_conf_gate(
                            ws_.hard, ws_.posterior, conf_max_cl, conf_min_mg, fc_min_nb);
                        res.confidence_max_cluster_wt = conf_max_cl;
                        res.confidence_min_margin     = conf_min_mg;
                        if (fc_pass) {
                            const double exact_w = compute_abs_llr_weight_d(ws_.hard, ws_.orig_prior_d);
                            std::copy_n(ws_.hard.data(), n, correction_out.data());
                            res.converged                  = true;
                            res.confidence_short_circuited = true;
                            res.stage                      = DecodeStage::Stage1;
                            res.stage1_iters               = m_s1_iters;
                            res.total_iters                = m_s1_iters;
                            res.total_flips                = m_flips;
                            res.solutions_found            = 1u;
                            res.total_candidates_found     = 1u;
                            res.unique_solutions           = 1u;
                            res.best_weight                = exact_w;
                            res.best_log_z                 = -exact_w;
                            res.cosets_found               = has_observables() ? 1u : 0u;
                            res.ensemble_best_member       = 0u;
                            res.ensemble_members_run       = 1u;
                            res.confidence_gap             = unanimous_confidence(1u, exact_w);
                            return res;
                        }
                    }
                    ++m_solutions;
                    ++converged_bp_legs;
                    record_ens_candidate(ws_.hard, DecodeStage::Stage1, member);
                    if (unanimous_cons_reached()) {
                        unanimous_cons_stopped = true;
                        consensus_stopped      = true;
                        tot_flips             += m_flips;
                        break;
                    }
                }

                if (config_.relay.enabled && config_.relay.num_sets > 0 && m_solutions < stop_target) {
                    simd::clamp_f32(ws_.prev_posterior.data(), ws_.posterior.data(), n, rclip);
                    const std::uint32_t effective_num_sets = effective_budget_for(m_best_syn_wt);
                    std::uint32_t stagnant_legs = 0;

                    if (config_.relay.pre_iter > 0) {
                        const std::uint32_t wt_before = m_best_syn_wt;
                        std::fill_n(ws_.gamma.data(), n, static_cast<MsgScalar>(config_.relay.gamma0));
                        const bool pre_ok = run_single_leg(config_.relay.pre_iter, m_s2_iters, m_flips,
                                                           m_best_syn_wt, m_solutions, member, nullptr, nullptr);
                        if (pre_ok) {
                            ++converged_bp_legs;
                            if (unanimous_cons_reached()) {
                                unanimous_cons_stopped = true;
                                consensus_stopped      = true;
                            }
                        } else if (m_solutions == 0 && m_best_syn_wt >= wt_before) {
                            ++stagnant_legs;
                        } else if (m_solutions == 0) {
                            stagnant_legs = 0;
                        }
                    }

                    for (std::uint32_t leg = 0;
                         !unanimous_cons_stopped && leg < effective_num_sets && m_solutions < stop_target;
                         ++leg) {
                        if (stag_limit > 0 && stagnant_legs >= stag_limit && m_solutions == 0) {
                            break;
                        }
                        const std::uint32_t wt_before = m_best_syn_wt;
                        ++tot_legs;
                        for (std::size_t v = 0; v < n; ++v) {
                            ws_.gamma[v] = static_cast<MsgScalar>(ws_.rng.next_uniform(g_lo, g_hi));
                        }
                        const bool leg_ok = run_single_leg(config_.relay.set_max_iter, m_s2_iters, m_flips,
                                                           m_best_syn_wt, m_solutions, member, nullptr, nullptr);
                        if (leg_ok) {
                            ++converged_bp_legs;
                            if (unanimous_cons_reached()) {
                                unanimous_cons_stopped = true;
                                consensus_stopped      = true;
                                break;
                            }
                        } else if (m_solutions == 0) {
                            if (m_best_syn_wt >= wt_before) ++stagnant_legs;
                            else stagnant_legs = 0;
                        }
                    }
                }

                tot_s2_iters += m_s2_iters;
                tot_flips    += m_flips;

                if (unanimous_cons_stopped) {
                    break;
                }

                // Per-member Stage-3 OSD-CS fallback if this member did not find a valid Stage-1/2 solution.
                if (m_solutions == 0) {
                    all_members_bp_ok = false;
                    if (config_.stage3.enabled) {
                        bool s3_solved = false;
                        if (config_.stage3.enable_bitflip) {
                            if (run_stage3a_bitflip(syndrome.first(m), ws_.member_corr, tot_flips)) {
                                record_ens_candidate(ws_.member_corr, DecodeStage::Stage3a, member);
                                s3_solved = true;
                            }
                        }
                        if (!s3_solved && config_.stage3.enable_cluster_osd) {
                            std::uint32_t num_cl = 0;
                            std::uint32_t max_cl = 0;
                            if (run_stage3b_cluster_osd0(syndrome.first(m), ws_.member_corr, num_cl, max_cl)) {
                                best_osd_cl = std::max(best_osd_cl, num_cl);
                                best_max_cl = std::max(best_max_cl, max_cl);
                                record_ens_candidate(ws_.member_corr, DecodeStage::Stage3b, member);
                            }
                        }
                    }
                }

                // Adaptive Consensus Ensemble Early-Stop (or FEED post-descent vote early-stop).
                if ((cons_k >= 2u && (member + 1u) >= cons_k &&
                     all_members_bp_ok && obs_consensus_valid && ens_best_found &&
                     (!use_coset_lse || num_cosets == 1u) &&
                     (has_observables() || ens_unique == 1u)) ||
                    feed_consensus_reached()) {
                    consensus_stopped = true;
                    break;
                }
            }
        }

        // ---- v5.0.0 Zero-Allocation Residual Beam-A* Tail Solver ----
        // Triggers ONLY when:
        //   (a) Stage-2 Relay-BP + Stage-3a/3b failed to find any valid solution, OR
        //   (b) accuracy_mode && Coset LSE has >= 2 competing observable cosets.
        const bool astar_should_run =
            !unanimous_cons_stopped &&
            (ws_.astar_beam_cap > 0u) && config_.stage3.enabled &&
            (!ens_best_found || (acc_mode && use_coset_lse && num_cosets >= 2u));
        if (astar_should_run) {
            astar_triggered = true;
            const std::span<const MsgScalar> post_ref = have_post_snap
                ? std::span<const MsgScalar>(ws_.astar_post_snap)
                : std::span<const MsgScalar>(ws_.best_posterior);
            run_stage3c_residual_beam_astar(
                syndrome.first(m),
                ws_.orig_prior_d,
                post_ref,
                /*lock_confident_flips=*/ens_best_found,
                astar_expansions,
                astar_solutions,
                [&](std::span<const Bit> cand) noexcept {
                    record_ens_candidate(cand, DecodeStage::Stage3c, 0u);
                });
        }

        res.stage1_iters           = tot_s1_iters;
        res.stage2_iters           = tot_s2_iters;
        res.total_iters            = tot_s1_iters + tot_s2_iters;
        res.relay_legs_run         = tot_legs;
        res.total_flips            = tot_flips;
        res.osd_clusters           = best_osd_cl;
        res.max_cluster_sz         = best_max_cl;
        res.solutions_found        = ens_total_cand;
        res.total_candidates_found = ens_total_cand;
        res.unique_solutions       = ens_unique;
        res.cosets_found           = num_cosets;
        res.ensemble_members_run   = members_run;
        res.consensus_stopped      = consensus_stopped;
        res.race_interleaved       = race_interleaved;
        res.race_rounds            = race_rounds;
        res.astar_triggered        = astar_triggered;
        res.astar_expansions       = astar_expansions;
        res.astar_solutions        = astar_solutions;

        auto maybe_light_descent = [&]() noexcept {
            if (config_.feed_light_descent && !feed_plan_.empty() && !ws_.feed_ws.descent_queue.empty()) {
                double ce = 0.0;
                std::uint64_t cz = 0ULL;
                feed_compute_energy_and_hash(feed_plan_, ws_.orig_prior_d, correction_out.first(n), ce, cz);
                const std::uint32_t dfl = feed_greedy_valley_descent(
                    feed_plan_, ws_.feed_ws, ws_.orig_prior_d, correction_out.first(n), ce, cz, 64u);
                if (dfl > 0u) {
                    res.feed_descent_flips = dfl;
                    res.best_weight = ce;
                }
            }
        };

        // ---- v7.1.0 FEED Stages 3 & 4 (Disjoint-Fragment Recombination + Free Energy Selector) ----
        if (use_feed) {
            if (feed_finalize(members_run, num_cosets, converged_bp_legs, unanimous_cons_stopped)) {
                return res;
            }
        }

        if (use_coset_lse && num_cosets > 0u) {
            double win_lz  = -std::numeric_limits<double>::infinity();
            double win_w   = std::numeric_limits<double>::infinity();
            double win_gap = -1.0;
            DecodeStage win_st = DecodeStage::None;
            std::uint32_t win_mem = 0u;
            if (pick_winning_coset(correction_out.first(n), win_lz, win_w, win_gap, win_st, win_mem)) {
                res.converged            = true;
                res.stage                = win_st;
                res.best_weight          = win_w;
                res.best_log_z           = win_lz;
                res.ensemble_best_member = win_mem;
                maybe_light_descent();
                res.confidence_gap = (win_gap >= 0.0)
                    ? sanitize_confidence(win_gap)
                    : unanimous_confidence(std::max(1u, converged_bp_legs), res.best_weight);
                return res;
            }
        }

        if (ens_best_found) {
            std::copy_n(ws_.ens_best_hard.data(), n, correction_out.data());
            res.converged            = true;
            res.stage                = ens_best_stage;
            res.best_weight          = ens_best_cost;
            res.best_log_z           = -ens_best_cost;
            res.ensemble_best_member = ens_best_mem;
            maybe_light_descent();
            res.confidence_gap = unanimous_confidence(std::max(1u, converged_bp_legs), res.best_weight);
            return res;
        }

        std::copy_n(ws_.best_syn_hard.data(), n, correction_out.data());
        res.converged      = false;
        res.stage          = DecodeStage::None;
        res.confidence_gap = 0.0f;
        return res;
    }

    // ---- Single-Decoder Path (ensemble_size == 1: fast path untouched; acc_mode gains gate + Beam-A*) ----
    ws_.rng.reseed(base_shot_seed);
    if (acc_mode) {
        reset_sol_table();
        if (use_coset_lse) reset_coset_table();
    }

    bool          best_found = false;
    Scalar        best_cost  = std::numeric_limits<Scalar>::infinity();
    DecodeStage   best_stage = DecodeStage::None;
    std::uint32_t num_cosets = 0u;

    // Copy & NaN/Inf-safe clip prior LLRs once into 64-byte aligned float buffer (and FP64 when acc_mode/astar).
    for (std::size_t v = 0; v < n; ++v) {
        const double ld = clip_d(prior_llrs[v], clip_d_v);
        if (!ws_.orig_prior_d.empty()) {
            ws_.orig_prior_d[v] = ld;
        }
        if (ws_.astar_beam_cap > 0u) {
            ws_.astar_eff_prior_d[v] = ld;
        }
        ws_.prior_f[v] = static_cast<MsgScalar>(ld);
    }

    auto record_solution = [&](std::span<const Bit> raw_sol, DecodeStage stage) noexcept {
        const std::span<const Bit> sol = (use_feed && !ws_.orig_prior_d.empty())
            ? feed_lower_and_insert(raw_sol, stage, 0u)
            : raw_sol;
        const Scalar cost = (acc_mode && !ws_.orig_prior_d.empty())
            ? compute_abs_llr_weight_d(sol, ws_.orig_prior_d)
            : compute_map_cost(sol, ws_.prior_f);
        if (!best_found || cost < best_cost) {
            best_found = true;
            best_cost  = cost;
            best_stage = stage;
            std::copy_n(sol.data(), n, ws_.best_hard.data());
        }
        ++res.solutions_found;
        res.total_candidates_found = res.solutions_found;
        if (acc_mode) {
            const std::uint64_t h = hash_solution(sol);
            bool table_full = false;
            const bool is_new = insert_sol_hash(h, table_full);
            if (is_new) {
                ++res.unique_solutions;
                if (use_coset_lse) {
                    std::uint64_t oh = 0ULL;
                    const std::uint64_t om = compute_obs_mask_and_hash(sol, oh);
                    update_coset_lse(sol, cost, stage, 0u, om, oh, num_cosets);
                }
            }
        }
    };

    if (config_.stage0.enabled) {
        bool resolved = false;
        const Index matched_v = run_stage0(syndrome.first(m), correction_out.first(n), syn_weight, syn_hash, resolved);
        if (resolved) {
            if (!acc_mode) {
                res.converged              = true;
                res.stage                  = DecodeStage::Stage0;
                res.total_candidates_found = 1;
                res.ensemble_members_run   = 1u;
                // Fixed stale-buffer bug: read matched variable's prior directly from caller's prior_llrs in FP64.
                res.best_weight = (matched_v == kInvalidIndex)
                    ? 0.0
                    : clip_d(prior_llrs[matched_v], clip_d_v);
                res.confidence_gap = sanitize_confidence(res.best_weight);
                return res;
            }
            // In accuracy_mode, record Stage-0 weight-1 hit as a candidate and keep searching.
            record_solution(correction_out.first(n), DecodeStage::Stage0);
        }
    }

    if (config_.stage0.enabled && config_.stage0.local_llr_hint) {
        apply_stage0_llr_hints(syndrome.first(m));
    }

    // ---- Stage 1: Adaptive-Damped Normalized Min-Sum BP ----
    std::uint32_t s1_iters    = 0;
    std::uint32_t flips       = 0;
    std::uint32_t best_syn_wt = syn_weight;
    bool s1_ok = run_active_subgraph_bp(
        syndrome.first(m), /*fill_full_posterior=*/acc_mode, s1_iters, flips);
    if (!s1_ok) {
        s1_ok = run_stage1_nms(syndrome.first(m), s1_iters, flips, best_syn_wt);
        if (!s1_ok && s1_iters >= config_.stage1.max_iter) {
            s1_ok = try_prior_tilt(
                syndrome.first(m),
                0u,
                static_cast<MsgScalar>(config_.stage1.llr_clip),
                s1_iters,
                flips);
        }
    }
    res.stage1_iters         = s1_iters;
    res.total_iters          = s1_iters;
    res.total_flips          = flips;
    res.ensemble_members_run = 1u;

    if (ws_.astar_beam_cap > 0u) {
        std::copy_n(ws_.posterior.data(), n, ws_.astar_post_snap.data());
    }

    if (s1_ok) {
        if (!acc_mode) {
            std::copy_n(ws_.hard.data(), n, correction_out.data());
            res.converged              = true;
            res.stage                  = DecodeStage::Stage1;
            res.solutions_found        = 1;
            res.total_candidates_found = 1;
            res.best_weight            = compute_map_cost(ws_.hard, ws_.prior_f);
            res.confidence_gap         = unanimous_confidence(1u, res.best_weight);
            return res;
        }
        // v5.0.0 Cluster-Norm Confidence Switching Gate (arXiv:2611.21906).
        if (!use_feed && config_.confidence_max_cluster > 0u) {
            std::uint32_t conf_max_cl = 0u;
            double conf_min_mg = 0.0;
            const bool gate_pass = eval_confidence_gate(ws_.hard, ws_.posterior, conf_max_cl, conf_min_mg);
            res.confidence_max_cluster_wt = conf_max_cl;
            res.confidence_min_margin     = conf_min_mg;
            if (gate_pass) {
                const Scalar exact_w = !ws_.orig_prior_d.empty()
                    ? compute_abs_llr_weight_d(ws_.hard, ws_.orig_prior_d)
                    : compute_map_cost(ws_.hard, ws_.prior_f);
                std::copy_n(ws_.hard.data(), n, correction_out.data());
                res.converged                  = true;
                res.confidence_short_circuited = true;
                res.stage                      = DecodeStage::Stage1;
                res.solutions_found            = 1u;
                res.total_candidates_found     = 1u;
                res.unique_solutions           = 1u;
                res.best_weight                = exact_w;
                res.best_log_z                 = -exact_w;
                res.cosets_found               = has_observables() ? 1u : 0u;
                res.confidence_gap             = unanimous_confidence(1u, exact_w);
                return res;
            }
        } else if (use_feed && fast_conf_exit_enabled_ &&
                   config_.fast_conf_max_cluster > 0u &&
                   s1_iters <= config_.fast_conf_max_iters) {
            std::uint32_t conf_max_cl = 0u;
            double conf_min_mg = 0.0;
            double fc_min_nb = 0.0;
            const bool fc_pass = eval_fast_conf_gate(
                ws_.hard, ws_.posterior, conf_max_cl, conf_min_mg, fc_min_nb);
            res.confidence_max_cluster_wt = conf_max_cl;
            res.confidence_min_margin     = conf_min_mg;
            if (fc_pass) {
                const Scalar exact_w = !ws_.orig_prior_d.empty()
                    ? compute_abs_llr_weight_d(ws_.hard, ws_.orig_prior_d)
                    : compute_map_cost(ws_.hard, ws_.prior_f);
                std::copy_n(ws_.hard.data(), n, correction_out.data());
                res.converged                  = true;
                res.confidence_short_circuited = true;
                res.stage                      = DecodeStage::Stage1;
                res.solutions_found            = 1u;
                res.total_candidates_found     = 1u;
                res.unique_solutions           = 1u;
                res.best_weight                = exact_w;
                res.best_log_z                 = -exact_w;
                res.cosets_found               = has_observables() ? 1u : 0u;
                res.confidence_gap             = unanimous_confidence(1u, exact_w);
                return res;
            }
        }
        // In accuracy_mode, do NOT early-exit: record Stage-1 valid correction as a candidate.
        record_solution(ws_.hard, DecodeStage::Stage1);
    }

    // ---- Stage 2: Relay-BP Disordered-Memory Ensemble (+/- gamma) ----
    const std::uint32_t stop_target = std::max<std::uint32_t>(1u, config_.relay.stop_nconv);
    if (config_.relay.enabled && config_.relay.num_sets > 0 &&
        (!acc_mode || res.solutions_found < stop_target)) {
        const MsgScalar rclip = static_cast<MsgScalar>(config_.relay.llr_clip);
        const MsgScalar rfixed_alpha = static_cast<MsgScalar>(config_.relay.fixed_alpha);
        const bool radaptive = config_.relay.adaptive_alpha;
        const bool rlayered  = (config_.relay.schedule == BPSchedule::Layered);
        const Index* __restrict col_idx = graph_.csr_col_idx().data();
        const std::uint32_t stall_lim = config_.relay.stall_limit;

        simd::clamp_f32(ws_.prev_posterior.data(), ws_.posterior.data(), n, rclip);

        std::uint32_t s2_iters = 0;

        auto init_leg_messages = [&]() noexcept {
            simd::blend_prior_f32(ws_.eff_prior.data(),
                                  ws_.prior_f.data(),
                                  ws_.prev_posterior.data(),
                                  ws_.gamma.data(),
                                  n,
                                  rclip);
            if (rlayered) {
                std::copy_n(ws_.eff_prior.data(), n, ws_.posterior.data());
                for (std::size_t v = 0; v < n; ++v) {
                    ws_.hard[v] = (ws_.eff_prior[v] < 0.0f) ? 1u : 0u;
                }
            }
            std::fill_n(ws_.r_msg.data(), nnz, 0.0f);
            if (!rlayered) {
                for (std::size_t e = 0; e < nnz; ++e) {
                    ws_.q_msg[e] = ws_.eff_prior[col_idx[e]];
                }
            }
            if (apex_bp_enabled_) {
                sync_check_parity(syndrome.first(m), rlayered ? ws_.hard : ws_.prev_hard);
            } else {
                ws_.parity_synced = false;
            }
        };

        auto run_leg = [&](std::uint32_t max_iters) noexcept {
            init_leg_messages();
            std::uint32_t no_flip_streak = 0;
            bool leg_converged = false;
            for (std::uint32_t iter = 1; iter <= max_iters; ++iter) {
                const MsgScalar alpha = radaptive
                    ? (iter < ws_.alpha_lut.size() ? ws_.alpha_lut[iter] : 1.0f)
                    : rfixed_alpha;
                std::uint32_t flips_iter = 0;
                const bool ok = rlayered
                    ? run_layered_check_iter(alpha, syndrome.first(m), rclip, /*use_memory=*/true, flips_iter, flips)
                    : run_dmem_check_var_iter(alpha,
                                              syndrome.first(m),
                                              rclip,
                                              /*use_memory=*/true,
                                              /*skip_q_update_if_converged=*/true,
                                              flips_iter,
                                              flips);
                ++s2_iters;

                if (ok) {
                    leg_converged = true;
                    record_solution(ws_.hard, DecodeStage::Stage2);
                    break;
                }

                if (flips_iter == 0) {
                    if (stall_lim > 0 && ++no_flip_streak >= stall_lim) break;
                } else {
                    no_flip_streak = 0;
                    const std::uint32_t wt = (apex_bp_enabled_ && ws_.parity_synced)
                        ? ws_.unsat_checks
                        : compute_syndrome_weight(ws_.hard, syndrome.first(m));
                    if (wt < best_syn_wt) {
                        best_syn_wt = wt;
                        std::copy_n(ws_.hard.data(), n, ws_.best_syn_hard.data());
                        std::copy_n(ws_.posterior.data(), n, ws_.best_posterior.data());
                    }
                }
            }
            if (rlayered && !leg_converged) {
                for (std::size_t v = 0; v < n; ++v) {
                    ws_.prev_posterior[v] = clip_f(ws_.posterior[v], rclip);
                }
            }
        };

        std::uint32_t effective_num_sets = config_.relay.num_sets;
        if (!acc_mode && config_.relay.adaptive_budget) {
            const double syn_ratio = (m > 0) ? (static_cast<double>(best_syn_wt) / static_cast<double>(m)) : 0.0;
            if (n > config_.relay.large_graph_vars || syn_ratio >= config_.relay.high_syn_ratio) {
                effective_num_sets = std::min(effective_num_sets, config_.relay.large_graph_max_sets);
            } else if (n <= 512) {
                effective_num_sets = std::min(effective_num_sets, config_.relay.compact_max_sets);
            }
        }
        const std::uint32_t stag_limit = acc_mode
            ? ((config_.relay.leg_stagnation_limit > 0u && config_.relay.leg_stagnation_limit < config_.relay.num_sets)
                ? config_.relay.leg_stagnation_limit
                : 0u)
            : config_.relay.leg_stagnation_limit;
        std::uint32_t stagnant_legs = 0;

        if (config_.relay.pre_iter > 0) {
            const std::uint32_t wt_before = best_syn_wt;
            std::fill_n(ws_.gamma.data(), n, static_cast<MsgScalar>(config_.relay.gamma0));
            run_leg(config_.relay.pre_iter);
            if (!best_found && best_syn_wt >= wt_before) {
                ++stagnant_legs;
            } else if (!best_found) {
                stagnant_legs = 0;
            }
        }

        const double g_lo = config_.relay.gamma_min;
        const double g_hi = config_.relay.gamma_max;
        for (std::uint32_t leg = 0;
             leg < effective_num_sets && res.solutions_found < stop_target;
             ++leg) {
            if (stag_limit > 0 && stagnant_legs >= stag_limit && res.solutions_found == 0) {
                break;
            }
            const std::uint32_t wt_before = best_syn_wt;
            ++res.relay_legs_run;
            for (std::size_t v = 0; v < n; ++v) {
                ws_.gamma[v] = static_cast<MsgScalar>(ws_.rng.next_uniform(g_lo, g_hi));
            }
            run_leg(config_.relay.set_max_iter);
            if (res.solutions_found == 0) {
                if (best_syn_wt >= wt_before) ++stagnant_legs;
                else stagnant_legs = 0;
            }
        }

        res.stage2_iters = s2_iters;
        res.total_iters  = s1_iters + s2_iters;
        res.total_flips  = flips;
    }

    // Trigger Residual Beam-A* on ambiguous degeneracy (>= 2 competing cosets) in single-decoder accuracy mode.
    if (ws_.astar_beam_cap > 0u && config_.stage3.enabled &&
        acc_mode && use_coset_lse && num_cosets >= 2u) {
        res.astar_triggered = true;
        run_stage3c_residual_beam_astar(
            syndrome.first(m),
            ws_.orig_prior_d.empty() ? std::span<const double>(ws_.astar_eff_prior_d)
                                     : std::span<const double>(ws_.orig_prior_d),
            ws_.astar_post_snap,
            /*lock_confident_flips=*/true,
            res.astar_expansions,
            res.astar_solutions,
            [&](std::span<const Bit> cand) noexcept {
                record_solution(cand, DecodeStage::Stage3c);
            });
    }

    // v7.1.0 FEED Stages 3 & 4 on single-decoder path (when enable_feed=true, ensemble_size=1).
    if (use_feed && fws.pool_count > 0u) {
        if (feed_finalize(1u, num_cosets, res.solutions_found, false)) {
            return res;
        }
    }

    res.cosets_found = num_cosets;
    if (use_coset_lse && num_cosets > 0u) {
        double win_lz  = -std::numeric_limits<double>::infinity();
        double win_w   = std::numeric_limits<double>::infinity();
        double win_gap = -1.0;
        DecodeStage win_st = DecodeStage::None;
        std::uint32_t win_mem = 0u;
        if (pick_winning_coset(correction_out.first(n), win_lz, win_w, win_gap, win_st, win_mem)) {
            res.converged            = true;
            res.stage                = win_st;
            res.best_weight          = win_w;
            res.best_log_z           = win_lz;
            res.ensemble_best_member = win_mem;
            res.confidence_gap = (win_gap >= 0.0)
                ? sanitize_confidence(win_gap)
                : unanimous_confidence(std::max(1u, res.solutions_found), win_w);
            return res;
        }
    }

    if (best_found) {
        std::copy_n(ws_.best_hard.data(), n, correction_out.data());
        res.converged      = true;
        res.stage          = best_stage;
        res.best_weight    = best_cost;
        res.best_log_z     = -best_cost;
        res.confidence_gap = unanimous_confidence(std::max(1u, res.solutions_found), best_cost);
        return res;
    }

    // ---- Stage 3: Clustered Tail Post-Processor ----
    if (config_.stage3.enabled) {
        if (config_.stage3.enable_bitflip) {
            if (run_stage3a_bitflip(syndrome.first(m), correction_out.first(n), flips)) {
                res.converged              = true;
                res.stage                  = DecodeStage::Stage3a;
                res.total_flips            = flips;
                res.best_weight            = (acc_mode && !ws_.orig_prior_d.empty())
                    ? compute_abs_llr_weight_d(correction_out.first(n), ws_.orig_prior_d)
                    : compute_map_cost(correction_out.first(n), ws_.prior_f);
                res.best_log_z             = -res.best_weight;
                res.solutions_found        = 1;
                res.total_candidates_found = 1;
                res.confidence_gap         = unanimous_confidence(1u, res.best_weight);
                return res;
            }
        }
        if (config_.stage3.enable_cluster_osd) {
            std::uint32_t num_cl = 0;
            std::uint32_t max_cl = 0;
            if (run_stage3b_cluster_osd0(syndrome.first(m), correction_out.first(n), num_cl, max_cl)) {
                res.converged              = true;
                res.stage                  = DecodeStage::Stage3b;
                res.total_flips            = flips;
                res.osd_clusters           = num_cl;
                res.max_cluster_sz         = max_cl;
                res.best_weight            = (acc_mode && !ws_.orig_prior_d.empty())
                    ? compute_abs_llr_weight_d(correction_out.first(n), ws_.orig_prior_d)
                    : compute_map_cost(correction_out.first(n), ws_.prior_f);
                res.best_log_z             = -res.best_weight;
                res.solutions_found        = 1;
                res.total_candidates_found = 1;
                res.confidence_gap         = unanimous_confidence(1u, res.best_weight);
                return res;
            }
        }
        // Stage 3c: Residual Beam-A* fallback when Stage-2 + Stage-3a/3b failed to converge!
        if (ws_.astar_beam_cap > 0u) {
            res.astar_triggered = true;
            run_stage3c_residual_beam_astar(
                syndrome.first(m),
                (acc_mode && !ws_.orig_prior_d.empty())
                    ? std::span<const double>(ws_.orig_prior_d)
                    : std::span<const double>(ws_.astar_eff_prior_d),
                ws_.astar_post_snap,
                /*lock_confident_flips=*/false,
                res.astar_expansions,
                res.astar_solutions,
                [&](std::span<const Bit> cand) noexcept {
                    record_solution(cand, DecodeStage::Stage3c);
                });
            if (use_feed && fws.pool_count > 0u) {
                if (feed_finalize(1u, num_cosets, res.solutions_found, false)) {
                    return res;
                }
            }
            res.cosets_found = num_cosets;
            if (use_coset_lse && num_cosets > 0u) {
                double win_lz  = -std::numeric_limits<double>::infinity();
                double win_w   = std::numeric_limits<double>::infinity();
                double win_gap = -1.0;
                DecodeStage win_st = DecodeStage::None;
                std::uint32_t win_mem = 0u;
                if (pick_winning_coset(correction_out.first(n), win_lz, win_w, win_gap, win_st, win_mem)) {
                    res.converged            = true;
                    res.stage                = win_st;
                    res.best_weight          = win_w;
                    res.best_log_z           = win_lz;
                    res.ensemble_best_member = win_mem;
                    res.confidence_gap = (win_gap >= 0.0)
                        ? sanitize_confidence(win_gap)
                        : unanimous_confidence(std::max(1u, res.solutions_found), win_w);
                    return res;
                }
            }
            if (best_found) {
                std::copy_n(ws_.best_hard.data(), n, correction_out.data());
                res.converged      = true;
                res.stage          = best_stage;
                res.best_weight    = best_cost;
                res.best_log_z     = -best_cost;
                res.confidence_gap = unanimous_confidence(std::max(1u, res.solutions_found), best_cost);
                return res;
            }
        }
    }

    std::copy_n(ws_.best_syn_hard.data(), n, correction_out.data());
    res.converged      = false;
    res.stage          = DecodeStage::None;
    res.total_flips    = flips;
    res.confidence_gap = 0.0f;
    return res;
}

} // namespace qldpc

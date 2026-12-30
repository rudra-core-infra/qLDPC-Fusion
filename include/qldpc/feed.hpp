#pragma once

#include "qldpc/aligned_buffer.hpp"
#include "qldpc/tanner_graph.hpp"
#include "qldpc/types.hpp"

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace qldpc {

// Compact DEM stabilizer element of exact weight 3 or 4:
//   H * g == 0 (mod 2)  AND  L * g == 0 (mod 2)
// Fault indices v[0..weight-1] are strictly ascending and distinct.
struct FeedStab {
    Index        v[4]{0, 0, 0, 0};
    std::uint8_t weight = 0;
};

// Offline-built FEED (Free Energy Estimator for Decoding, arXiv:2612.35012) plan:
//  1. Reuses Zobrist-hash weight-3 DEM stabilizer discovery to extract S_DEM^(3).
//  2. Pairs g1, g2 in S_DEM^(3) sharing exactly 1 fault to form deduplicated S_DEM^(4)
//     (g1 XOR g2, capped cleanly at kMaxW4 = 65,536 entries).
//  3. Builds flat CSR index fault_to_stabs[f] mapping each fault to incident w3/w4 stabilizers.
//  4. Stores deterministic 64-bit Zobrist keys per fault for O(1) incremental state hashing.
struct FeedPlan {
    static constexpr std::size_t kMaxW3            = 8192u;
    static constexpr std::size_t kMaxW4            = 65536u;
    static constexpr std::size_t kMaxCheckPairDeg  = 64u;
    static constexpr std::size_t kMaxPairProbes    = 900000u;
    static constexpr std::size_t kMaxW3IncPerFault = 64u;

    std::size_t num_vars       = 0;
    std::size_t num_checks     = 0;
    std::size_t num_obs        = 0;
    std::size_t num_w3         = 0;
    std::size_t num_w4         = 0;

    // Unified stabilizer list: [0, num_w3) are weight 3; [num_w3, num_w3 + num_w4) are weight 4.
    std::vector<FeedStab>        stabs;

    // Flat CSR mapping fault f -> stabilizer indices in `stabs`.
    std::vector<Index>           fault_stab_ptr;
    std::vector<Index>           fault_stab_idx;

    // Deterministic 64-bit Zobrist key per fault for O(1) incremental support hashing.
    std::vector<std::uint64_t>   z_fault;

    void clear() noexcept {
        num_vars   = 0;
        num_checks = 0;
        num_obs    = 0;
        num_w3     = 0;
        num_w4     = 0;
        stabs.clear();
        fault_stab_ptr.clear();
        fault_stab_idx.clear();
        z_fault.clear();
    }

    bool empty() const noexcept { return num_vars == 0 || stabs.empty(); }

    std::size_t memory_bytes() const noexcept {
        return stabs.capacity() * sizeof(FeedStab) +
               fault_stab_ptr.capacity() * sizeof(Index) +
               fault_stab_idx.capacity() * sizeof(Index) +
               z_fault.capacity() * sizeof(std::uint64_t);
    }

    // Build S_DEM^(3), S_DEM^(4), fault_to_stabs CSR, and Zobrist fault keys once offline.
    // Safe with empty observables (num_obs == 0): verifies H * g == 0.
    void build(const TannerGraph& graph,
               std::size_t obs_count,
               std::span<const Index> obs_ptr,
               std::span<const Index> obs_idx,
               std::uint64_t seed);

    // Optional lightweight helper to compute full 64-bit Zobrist hash of a binary vector.
    std::uint64_t hash_support(std::span<const Bit> bits) const noexcept {
        std::uint64_t h = 0ULL;
        const std::size_t lim = (bits.size() < z_fault.size()) ? bits.size() : z_fault.size();
        for (std::size_t j = 0; j < lim; ++j) {
            if (bits[j] & 1u) h ^= z_fault[j];
        }
        return h;
    }

    // Exact stabilizer XOR hash for O(1) state-hash updates.
    std::uint64_t stab_zhash(const FeedStab& g) const noexcept {
        std::uint64_t h = z_fault[g.v[0]] ^ z_fault[g.v[1]] ^ z_fault[g.v[2]];
        if (g.weight == 4u) h ^= z_fault[g.v[3]];
        return h;
    }

    // Verification helper (used by unit tests): checks strictly sorted distinct indices,
    // weight in {3, 4}, D(g) == 0, and O(g) == 0 for every discovered stabilizer.
    bool verify_invariants(const TannerGraph& graph,
                           std::size_t obs_count,
                           std::span<const Index> obs_ptr,
                           std::span<const Index> obs_idx) const noexcept;
};

// Zero-allocation per-thread FEED workspace (allocated ONCE at init; 0 B on fast path).
struct FeedWorkspace {
    static constexpr std::uint32_t kMaxBfsStates      = 192u;
    static constexpr std::uint32_t kMaxBfsFlips       = 32u;
    static constexpr std::uint32_t kMaxSeedsPerClass  = 16u;
    static constexpr std::uint32_t kMaxClasses        = 64u;
    static constexpr std::uint32_t kMaxOsdTopK        = 16u;
    static constexpr std::size_t   kBfsSeenCap        = 2048u; // Power of 2
    static constexpr std::size_t   kPoolSeenCap       = 512u;  // Power of 2

    struct PoolEntry {
        std::uint64_t zhash       = 0;
        std::uint64_t obs_mask64  = 0;
        std::uint64_t obs_hash    = 0;
        double        energy      = 0.0;
        std::uint32_t class_id    = 0;
        DecodeStage   origin      = DecodeStage::None;
        bool          from_bp     = false;
    };

    struct ClassEntry {
        std::uint64_t obs_mask64       = 0;
        std::uint64_t obs_hash         = 0;
        double        min_energy       = 0.0;
        double        entropy          = 0.0;
        double        free_energy      = 0.0;
        std::uint32_t saddle_slot      = 0;
        std::uint32_t votes            = 0;
        std::uint32_t min_energy_votes = 0;
        std::uint32_t obs_word_off     = 0;
    };

    struct BfsState {
        double        energy    = 0.0;
        std::uint64_t zhash     = 0;
        std::uint32_t seed_slot = 0;
        std::uint16_t num_flips = 0;
        std::uint32_t flips[kMaxBfsFlips]{};
    };

    struct HashSlot {
        std::uint64_t key = 0;
        std::uint32_t val = 0;
        std::uint32_t gen = 0;
    };

    std::size_t                   num_vars       = 0;
    std::size_t                   num_checks     = 0;
    std::size_t                   obs_words      = 0;
    std::size_t                   words_per_cand = 0;
    std::uint32_t                 pool_cap       = 0;

    // Stage 2: Active-fault circular worklist for Greedy Valley Descent.
    std::vector<Index>            descent_queue;
    std::vector<std::uint32_t>    in_queue_stamp;
    std::uint32_t                 queue_gen = 0;

    // Candidate pool C (bit-packed for 8x smaller footprint & SIMD XOR recombination).
    AlignedVector<std::uint64_t>  pool_bits;      // pool_cap * words_per_cand
    std::vector<std::uint64_t>    pool_obs_words; // pool_cap * obs_words (only when num_obs > 64)
    std::vector<PoolEntry>        pool_meta;
    std::uint32_t                 pool_count = 0;
    std::vector<HashSlot>         pool_seen;
    std::uint32_t                 pool_seen_gen = 0;

    // Logical class table.
    std::vector<ClassEntry>       classes;
    std::vector<std::uint64_t>    class_obs_words; // kMaxClasses * obs_words
    std::uint32_t                 class_count = 0;

    // Sorted order buffers (reused across Stages 3 & 4).
    std::vector<std::uint32_t>    sorted_slots;
    std::vector<std::uint32_t>    class_seeds;

    // Stage 3: Disjoint-fragment recombination scratch.
    AlignedVector<std::uint64_t>  delta_words;
    AlignedVector<std::uint64_t>  frag_words_a;
    AlignedVector<std::uint64_t>  frag_words_b;
    std::vector<Bit>              frag_base_a;
    std::vector<Bit>              frag_base_b;
    std::vector<Bit>              frag_cand;
    std::vector<Index>            frag_delta_vars;
    std::vector<Index>            frag_dsu_parent;
    std::vector<std::uint8_t>     frag_dsu_rank;
    std::vector<std::uint8_t>     frag_det_seen;
    std::vector<Index>            frag_active_dets;
    std::vector<Index>            frag_root_to_id;
    std::vector<Index>            frag_roots;
    std::vector<double>           frag_comp_de;
    std::vector<std::uint8_t>     frag_det_parity;

    // Stage 4: Bounded L1-friendly best-first search scratch (<= 192 states).
    std::vector<BfsState>         bfs_heap;
    std::vector<HashSlot>         bfs_seen;
    std::uint32_t                 bfs_seen_gen = 0;
    std::vector<Bit>              bfs_cur_bits;
    std::vector<Index>            bfs_active_faults;

    // Stage 1: Per-run candidate / perturbation / OSD-CS top-K scratch.
    std::vector<Bit>              run_cand;
    std::vector<Bit>              run_osd_base;
    std::vector<double>           osd_topk_cost;
    std::vector<std::size_t>      osd_topk_fi;
    std::vector<std::size_t>      osd_topk_fj;
    std::vector<std::uint8_t>     osd_topk_used;
    std::vector<std::uint64_t>    cand_obs_words;

    void allocate(std::size_t n_vars, std::size_t n_checks, std::size_t n_obs, bool full_feed);
    void allocate_obs_words(std::size_t n_obs);
    void clear() noexcept;
    void reset_for_shot() noexcept;
    std::size_t memory_bytes() const noexcept;
};

// Free helper routines operating strictly inside pre-allocated FeedWorkspace (zero heap alloc):

// Stage 2: S_DEM^(3) U S_DEM^(4) Greedy Valley Descent.
// Mutates `cand` in place until no incident stabilizer lowers energy by more than 1e-6.
// Updates `energy_io` and `zhash_io` exactly. Returns number of stabilizer flips applied.
std::uint32_t feed_greedy_valley_descent(const FeedPlan& plan,
                                         FeedWorkspace& fws,
                                         std::span<const double> true_prior_d,
                                         std::span<Bit> cand,
                                         double& energy_io,
                                         std::uint64_t& zhash_io,
                                         std::uint32_t max_steps = 512u) noexcept;

// Compute exact FP64 energy E(e) = sum_j w_j * e_j and 64-bit Zobrist hash.
inline void feed_compute_energy_and_hash(const FeedPlan& plan,
                                         std::span<const double> true_prior_d,
                                         std::span<const Bit> cand,
                                         double& energy_out,
                                         std::uint64_t& zhash_out) noexcept {
    double e_sum = 0.0;
    std::uint64_t zh = 0ULL;
    const std::size_t n = std::min(cand.size(), true_prior_d.size());
    const bool has_z = (plan.z_fault.size() >= n);
    for (std::size_t j = 0; j < n; ++j) {
        if (cand[j] & 1u) {
            e_sum += true_prior_d[j];
            if (has_z) zh ^= plan.z_fault[j];
        }
    }
    energy_out = e_sum;
    zhash_out  = zh;
}

// Pack/unpack bit-packed candidate slot inside FeedWorkspace.
inline void feed_pack_bits(const Bit* src, std::uint64_t* dst, std::size_t n, std::size_t words) noexcept {
    for (std::size_t w = 0; w < words; ++w) dst[w] = 0ULL;
    for (std::size_t j = 0; j < n; ++j) {
        if (src[j] & 1u) dst[j >> 6u] |= (1ULL << (static_cast<unsigned int>(j) & 63u));
    }
}

inline void feed_unpack_bits(const std::uint64_t* src, Bit* dst, std::size_t n) noexcept {
    for (std::size_t j = 0; j < n; ++j) {
        dst[j] = static_cast<Bit>((src[j >> 6u] >> (static_cast<unsigned int>(j) & 63u)) & 1ULL);
    }
}

// Insert a lowered candidate into pool C & logical class table (deduplicating via 64-bit Zobrist hash).
// Returns slot index in [0, pool_cap) on success, or kInvalidIndex if pool full & not better than worst.
std::uint32_t feed_insert_candidate(const FeedPlan& plan,
                                    FeedWorkspace& fws,
                                    std::span<const Bit> cand,
                                    double energy,
                                    std::uint64_t zhash,
                                    std::uint64_t obs_mask64,
                                    std::uint64_t obs_hash,
                                    std::span<const std::uint64_t> obs_words,
                                    DecodeStage origin,
                                    bool from_bp,
                                    std::uint32_t& class_id_out,
                                    bool& inserted_new_out,
                                    bool* class_replaced_out = nullptr) noexcept;

// Stage 3: Disjoint-fragment candidate recombination across top lowered candidates in pool C.
// Discovers and lowers recombined candidates (may flip observable class to a lower-energy state).
// Returns number of new lowered candidates added to pool C.
std::uint32_t feed_disjoint_recombine(const TannerGraph& graph,
                                      const FeedPlan& plan,
                                      FeedWorkspace& fws,
                                      std::size_t num_obs,
                                      std::span<const Index> obs_ptr,
                                      std::span<const Index> obs_idx,
                                      std::span<const double> true_prior_d,
                                      std::uint32_t max_top_cands = 12u) noexcept;

// Stage 4: Low-temperature Free Energy selector F_l = E_l - S_l.
// Returns winning class index in [0, fws.class_count), or kInvalidIndex if pool is empty.
// Sets `bfs_ran_out = true` iff bounded best-first entropy search ran (gap <= delta_skip).
std::uint32_t feed_select_free_energy(const FeedPlan& plan,
                                      FeedWorkspace& fws,
                                      std::span<const double> true_prior_d,
                                      double delta_skip,
                                      double class_window,
                                      double expand_limit,
                                      double entropy_limit,
                                      std::uint32_t max_bfs_states,
                                      bool& bfs_ran_out,
                                      std::uint32_t& states_expanded_out,
                                      double& best_free_energy_out) noexcept;

} // namespace qldpc

#include "qldpc/feed.hpp"

#include "qldpc/rng.hpp"
#include "qldpc/simd_kernels.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

namespace qldpc {

namespace {

inline std::size_t next_pow2_sz(std::size_t x) noexcept {
    std::size_t p = 1u;
    while (p < x && p < (std::size_t{1} << 62)) p <<= 1u;
    return p;
}

inline constexpr std::uint64_t splitmix64_mix(std::uint64_t z) noexcept {
    z += 0x9E3779B97F4A7C15ULL;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

// Fast exact detector-column XOR == 0 verification for k sorted CSC columns (k = 3 or 4).
inline bool exact_col_xor_zero_k(const Index* row_ptr,
                                 const Index* col_idx,
                                 const Index* vars,
                                 std::size_t k) noexcept {
    Index pos[4]{};
    Index end[4]{};
    std::size_t sum_deg = 0u;
    for (std::size_t i = 0; i < k; ++i) {
        pos[i] = row_ptr[vars[i]];
        end[i] = row_ptr[vars[i] + 1u];
        sum_deg += static_cast<std::size_t>(end[i] - pos[i]);
    }
    if (sum_deg & 1u) return false;

    for (;;) {
        Index mn = kInvalidIndex;
        for (std::size_t i = 0; i < k; ++i) {
            if (pos[i] < end[i] && col_idx[pos[i]] < mn) {
                mn = col_idx[pos[i]];
            }
        }
        if (mn == kInvalidIndex) return true;
        unsigned int cnt = 0u;
        for (std::size_t i = 0; i < k; ++i) {
            if (pos[i] < end[i] && col_idx[pos[i]] == mn) {
                ++pos[i];
                ++cnt;
            }
        }
        if (cnt & 1u) return false;
    }
}

inline bool exact_obs_xor_zero_k(std::size_t num_obs,
                                 const std::uint64_t* obs_mask64,
                                 const Index* obs_ptr,
                                 const Index* obs_idx,
                                 const Index* vars,
                                 std::size_t k) noexcept {
    if (num_obs == 0u) return true;
    if (num_obs <= 64u) {
        std::uint64_t m = 0ULL;
        for (std::size_t i = 0; i < k; ++i) m ^= obs_mask64[vars[i]];
        return m == 0ULL;
    }
    return exact_col_xor_zero_k(obs_ptr, obs_idx, vars, k);
}

struct TripleDedupSet {
    struct Slot {
        std::uint64_t key = 0;
        Index a = kInvalidIndex;
        Index b = 0;
        Index c = 0;
    };
    std::vector<Slot> slots;
    std::size_t       mask = 0;

    explicit TripleDedupSet(std::size_t max_items) {
        const std::size_t cap = next_pow2_sz(std::max<std::size_t>(64u, max_items * 2u));
        slots.assign(cap, Slot{});
        mask = cap - 1u;
    }

    bool insert(Index a, Index b, Index c) noexcept {
        const std::uint64_t h = splitmix64_mix(
            (static_cast<std::uint64_t>(a) * 0x9E3779B97F4A7C15ULL) ^
            splitmix64_mix((static_cast<std::uint64_t>(b) << 32) | static_cast<std::uint64_t>(c)));
        std::size_t idx = static_cast<std::size_t>(h) & mask;
        for (std::size_t probe = 0; probe <= mask; ++probe) {
            Slot& s = slots[idx];
            if (s.a == kInvalidIndex) {
                s = Slot{h, a, b, c};
                return true;
            }
            if (s.key == h && s.a == a && s.b == b && s.c == c) return false;
            idx = (idx + 1u) & mask;
        }
        return false;
    }
};

struct QuadDedupSet {
    struct Slot {
        std::uint64_t key = 0;
        Index a = kInvalidIndex;
        Index b = 0;
        Index c = 0;
        Index d = 0;
    };
    std::vector<Slot> slots;
    std::size_t       mask = 0;

    explicit QuadDedupSet(std::size_t max_items) {
        const std::size_t cap = next_pow2_sz(std::max<std::size_t>(64u, max_items * 2u));
        slots.assign(cap, Slot{});
        mask = cap - 1u;
    }

    bool insert(Index a, Index b, Index c, Index d) noexcept {
        const std::uint64_t lo = (static_cast<std::uint64_t>(a) << 32) | static_cast<std::uint64_t>(b);
        const std::uint64_t hi = (static_cast<std::uint64_t>(c) << 32) | static_cast<std::uint64_t>(d);
        const std::uint64_t h  = splitmix64_mix(lo ^ splitmix64_mix(hi));
        std::size_t idx = static_cast<std::size_t>(h) & mask;
        for (std::size_t probe = 0; probe <= mask; ++probe) {
            Slot& s = slots[idx];
            if (s.a == kInvalidIndex) {
                s = Slot{h, a, b, c, d};
                return true;
            }
            if (s.key == h && s.a == a && s.b == b && s.c == c && s.d == d) return false;
            idx = (idx + 1u) & mask;
        }
        return false;
    }
};

inline Index frag_find(std::vector<Index>& parent, Index x) noexcept {
    Index r = x;
    while (parent[r] != r) r = parent[r];
    while (parent[x] != r) {
        const Index p = parent[x];
        parent[x] = r;
        x = p;
    }
    return r;
}

inline void frag_unite(std::vector<Index>& parent, std::vector<std::uint8_t>& rank, Index a, Index b) noexcept {
    a = frag_find(parent, a);
    b = frag_find(parent, b);
    if (a == b) return;
    if (rank[a] < rank[b]) std::swap(a, b);
    parent[b] = a;
    if (rank[a] == rank[b]) ++rank[a];
}

inline bool hash_slot_contains(const std::vector<FeedWorkspace::HashSlot>& table,
                               std::uint32_t gen,
                               std::uint64_t key,
                               std::uint32_t* val_out = nullptr) noexcept {
    const std::size_t mask = table.size() - 1u;
    std::size_t idx = static_cast<std::size_t>(splitmix64_mix(key)) & mask;
    for (std::size_t probe = 0; probe <= mask; ++probe) {
        const auto& s = table[idx];
        if (s.gen != gen) return false;
        if (s.key == key) {
            if (val_out) *val_out = s.val;
            return true;
        }
        idx = (idx + 1u) & mask;
    }
    return false;
}

inline bool hash_slot_insert(std::vector<FeedWorkspace::HashSlot>& table,
                             std::uint32_t gen,
                             std::uint64_t key,
                             std::uint32_t val = 0u) noexcept {
    const std::size_t mask = table.size() - 1u;
    std::size_t idx = static_cast<std::size_t>(splitmix64_mix(key)) & mask;
    for (std::size_t probe = 0; probe <= mask; ++probe) {
        auto& s = table[idx];
        if (s.gen != gen) {
            s.key = key;
            s.val = val;
            s.gen = gen;
            return true;
        }
        if (s.key == key) return false;
        idx = (idx + 1u) & mask;
    }
    return false;
}

inline void hash_slot_reset(std::vector<FeedWorkspace::HashSlot>& table,
                            std::uint32_t& gen_io) noexcept {
    if (gen_io == std::numeric_limits<std::uint32_t>::max()) {
        for (auto& s : table) s.gen = 0u;
        gen_io = 0u;
    }
    ++gen_io;
}

inline std::uint64_t compute_obs_hash_from_words(const std::uint64_t* words, std::size_t nw) noexcept {
    std::uint64_t h = 0xCBF29CE484222325ULL;
    for (std::size_t w = 0; w < nw; ++w) {
        h ^= splitmix64_mix(words[w] ^ (static_cast<std::uint64_t>(w) * 0x9E3779B97F4A7C15ULL));
    }
    return h;
}

inline bool obs_words_equal(const std::uint64_t* a, const std::uint64_t* b, std::size_t nw) noexcept {
    for (std::size_t w = 0; w < nw; ++w) {
        if (a[w] != b[w]) return false;
    }
    return true;
}

} // namespace

// =============================================================================
// FeedPlan::build — Offline S_DEM^(3) + S_DEM^(4) + CSR + Zobrist Keys
// =============================================================================
void FeedPlan::build(const TannerGraph& graph,
                     std::size_t obs_count,
                     std::span<const Index> obs_ptr,
                     std::span<const Index> obs_idx,
                     std::uint64_t seed) {
    clear();

    const std::size_t n = graph.num_vars();
    const std::size_t m = graph.num_checks();
    if (n == 0u || m == 0u) return;

    num_vars   = n;
    num_checks = m;
    num_obs    = obs_count;

    const bool has_obs = (obs_count > 0u && obs_ptr.size() == n + 1u);

    // 1. Deterministic 64-bit Zobrist keys per fault, detector, and observable.
    z_fault.resize(n);
    for (std::size_t j = 0; j < n; ++j) {
        // Ensure non-zero well-mixed 64-bit keys seeded deterministically.
        std::uint64_t z = splitmix64_mix(seed ^ 0xA5A55A5AF00DBABEULL ^ (static_cast<std::uint64_t>(j) * 0x9E3779B97F4A7C15ULL));
        if (z == 0ULL) z = 0xD1B54A32D192ED03ULL ^ static_cast<std::uint64_t>(j + 1u);
        z_fault[j] = z;
    }

    std::vector<std::uint64_t> z_det(m);
    for (std::size_t d = 0; d < m; ++d) {
        z_det[d] = splitmix64_mix(0x243F6A8885A308D3ULL ^ (static_cast<std::uint64_t>(d) * 0x9E3779B97F4A7C15ULL));
    }

    const auto csc_ptr = graph.csc_col_ptr();
    const auto csc_row = graph.csc_row_idx();
    const auto csr_ptr = graph.csr_row_ptr();
    const auto csr_col = graph.csr_col_idx();

    // Ensure sorted CSC columns for exact k-way merge verification.
    bool csc_sorted = true;
    for (std::size_t j = 0; j < n && csc_sorted; ++j) {
        for (Index k = csc_ptr[j]; k + 1u < csc_ptr[j + 1u]; ++k) {
            if (csc_row[k] > csc_row[k + 1u]) {
                csc_sorted = false;
                break;
            }
        }
    }
    std::vector<Index> csc_row_sorted_buf;
    const Index* col_rows = csc_row.data();
    if (!csc_sorted) {
        csc_row_sorted_buf.assign(csc_row.begin(), csc_row.end());
        for (std::size_t j = 0; j < n; ++j) {
            std::sort(csc_row_sorted_buf.begin() + csc_ptr[j],
                      csc_row_sorted_buf.begin() + csc_ptr[j + 1u]);
        }
        col_rows = csc_row_sorted_buf.data();
    }

    std::vector<Index> obs_idx_sorted_buf;
    const Index* obs_idx_ptr = has_obs ? obs_idx.data() : nullptr;
    if (has_obs && obs_count > 64u) {
        bool obs_sorted = true;
        for (std::size_t j = 0; j < n && obs_sorted; ++j) {
            for (Index k = obs_ptr[j]; k + 1u < obs_ptr[j + 1u]; ++k) {
                if (obs_idx[k] > obs_idx[k + 1u]) {
                    obs_sorted = false;
                    break;
                }
            }
        }
        if (!obs_sorted) {
            obs_idx_sorted_buf.assign(obs_idx.begin(), obs_idx.end());
            for (std::size_t j = 0; j < n; ++j) {
                std::sort(obs_idx_sorted_buf.begin() + obs_ptr[j],
                          obs_idx_sorted_buf.begin() + obs_ptr[j + 1u]);
            }
            obs_idx_ptr = obs_idx_sorted_buf.data();
        }
    }

    std::vector<std::uint64_t> col_hash(n, 0ULL);
    std::vector<std::uint64_t> obs_hash(n, 0ULL);
    std::vector<std::uint64_t> obs_mask64;
    if (has_obs && obs_count <= 64u) {
        obs_mask64.assign(n, 0ULL);
    }

    for (std::size_t j = 0; j < n; ++j) {
        std::uint64_t ch = 0ULL;
        for (Index k = csc_ptr[j]; k < csc_ptr[j + 1u]; ++k) {
            ch ^= z_det[col_rows[k]];
        }
        col_hash[j] = ch;

        if (has_obs) {
            std::uint64_t oh = 0ULL;
            std::uint64_t om = 0ULL;
            for (Index k = obs_ptr[j]; k < obs_ptr[j + 1u]; ++k) {
                const Index r = obs_idx_ptr[k];
                oh ^= splitmix64_mix(0xB7E151628AED2A6AULL ^ (static_cast<std::uint64_t>(r) * 0xBF58476D1CE4E5B9ULL));
                if (obs_count <= 64u) om |= (1ULL << static_cast<unsigned int>(r));
            }
            obs_hash[j] = oh;
            if (obs_count <= 64u) obs_mask64[j] = om;
        }
    }

    // 2. Open-addressed chained hash table: (col_hash ^ obs_hash) -> mechanism indices.
    const std::size_t map_cap  = next_pow2_sz(std::max<std::size_t>(64u, n * 2u));
    const std::size_t map_mask = map_cap - 1u;
    std::vector<Index> bucket_head(map_cap, kInvalidIndex);
    std::vector<Index> mech_next(n, kInvalidIndex);
    for (std::size_t j = 0; j < n; ++j) {
        if (csc_ptr[j] == csc_ptr[j + 1u]) continue;
        const std::size_t slot = static_cast<std::size_t>(splitmix64_mix(col_hash[j] ^ obs_hash[j])) & map_mask;
        mech_next[j] = bucket_head[slot];
        bucket_head[slot] = static_cast<Index>(j);
    }

    // 3. Reused v6.0.0 Zobrist-hash weight-3 DEM stabilizer discovery S_DEM^(3).
    TripleDedupSet seen_w3(kMaxW3);
    stabs.reserve(512u);

    std::size_t probes_done = 0u;
    std::vector<Index> row_buf;
    row_buf.reserve(kMaxCheckPairDeg);

    for (std::size_t c = 0; c < m && stabs.size() < kMaxW3 && probes_done < kMaxPairProbes; ++c) {
        const Index beg = csr_ptr[c];
        const Index end = csr_ptr[c + 1u];
        const std::size_t deg = static_cast<std::size_t>(end - beg);
        if (deg < 2u) continue;

        row_buf.clear();
        if (deg <= kMaxCheckPairDeg) {
            for (Index e = beg; e < end; ++e) row_buf.push_back(csr_col[e]);
        } else {
            for (std::size_t k = 0; k < kMaxCheckPairDeg; ++k) {
                const std::size_t off = (k * deg) / kMaxCheckPairDeg;
                row_buf.push_back(csr_col[beg + off]);
            }
        }
        std::sort(row_buf.begin(), row_buf.end());

        const std::size_t rsz = row_buf.size();
        for (std::size_t i = 0; i < rsz && stabs.size() < kMaxW3 && probes_done < kMaxPairProbes; ++i) {
            const Index j1 = row_buf[i];
            const std::uint64_t c1 = col_hash[j1];
            const std::uint64_t o1 = obs_hash[j1];
            for (std::size_t k = i + 1u; k < rsz && stabs.size() < kMaxW3 && probes_done < kMaxPairProbes; ++k) {
                const Index j2 = row_buf[k];
                if (j2 <= j1) continue;
                ++probes_done;

                const std::uint64_t target_c = c1 ^ col_hash[j2];
                const std::uint64_t target_o = o1 ^ obs_hash[j2];
                if (target_c == 0ULL) continue;

                const std::size_t slot = static_cast<std::size_t>(splitmix64_mix(target_c ^ target_o)) & map_mask;
                for (Index j3 = bucket_head[slot]; j3 != kInvalidIndex; j3 = mech_next[j3]) {
                    if (j3 <= j2) continue;
                    if (col_hash[j3] != target_c || obs_hash[j3] != target_o) continue;
                    const Index tri[3]{j1, j2, j3};
                    if (!exact_col_xor_zero_k(csc_ptr.data(), col_rows, tri, 3u)) continue;
                    if (!exact_obs_xor_zero_k(obs_count,
                                              obs_mask64.empty() ? nullptr : obs_mask64.data(),
                                              has_obs ? obs_ptr.data() : nullptr,
                                              obs_idx_ptr,
                                              tri, 3u)) {
                        continue;
                    }
                    if (seen_w3.insert(j1, j2, j3)) {
                        FeedStab gs{};
                        gs.v[0]   = j1;
                        gs.v[1]   = j2;
                        gs.v[2]   = j3;
                        gs.v[3]   = 0u;
                        gs.weight = 3u;
                        stabs.push_back(gs);
                        if (stabs.size() >= kMaxW3) break;
                    }
                }
            }
        }
    }
    num_w3 = stabs.size();

    // 4. Construct S_DEM^(4) by pairing g1, g2 in S_DEM^(3) that share EXACTLY 1 fault.
    //    Symmetric difference g1 XOR g2 automatically has D==0, O==0, and exact weight 4.
    if (num_w3 >= 2u) {
        std::vector<Index> w3_ptr(n + 1u, 0u);
        for (std::size_t si = 0; si < num_w3; ++si) {
            ++w3_ptr[stabs[si].v[0] + 1u];
            ++w3_ptr[stabs[si].v[1] + 1u];
            ++w3_ptr[stabs[si].v[2] + 1u];
        }
        for (std::size_t j = 0; j < n; ++j) w3_ptr[j + 1u] += w3_ptr[j];
        std::vector<Index> w3_idx(w3_ptr[n], 0u);
        {
            std::vector<Index> cur = w3_ptr;
            for (std::size_t si = 0; si < num_w3; ++si) {
                w3_idx[cur[stabs[si].v[0]]++] = static_cast<Index>(si);
                w3_idx[cur[stabs[si].v[1]]++] = static_cast<Index>(si);
                w3_idx[cur[stabs[si].v[2]]++] = static_cast<Index>(si);
            }
        }

        QuadDedupSet seen_w4(kMaxW4);
        for (std::size_t f = 0; f < n && num_w4 < kMaxW4; ++f) {
            const Index beg = w3_ptr[f];
            const Index end = w3_ptr[f + 1u];
            const std::size_t deg = static_cast<std::size_t>(end - beg);
            if (deg < 2u) continue;
            const std::size_t lim = std::min(deg, kMaxW3IncPerFault);
            for (std::size_t i = 0; i < lim && num_w4 < kMaxW4; ++i) {
                const FeedStab g1 = stabs[w3_idx[beg + i]];
                const Index a1 = (g1.v[0] == static_cast<Index>(f)) ? g1.v[1] : g1.v[0];
                const Index b1 = (g1.v[2] == static_cast<Index>(f)) ? g1.v[1] : g1.v[2];
                for (std::size_t k = i + 1u; k < lim && num_w4 < kMaxW4; ++k) {
                    const FeedStab g2 = stabs[w3_idx[beg + k]];
                    const Index a2 = (g2.v[0] == static_cast<Index>(f)) ? g2.v[1] : g2.v[0];
                    const Index b2 = (g2.v[2] == static_cast<Index>(f)) ? g2.v[1] : g2.v[2];
                    // Exact 1 shared fault check: {a1, b1} and {a2, b2} must be disjoint.
                    if (a1 == a2 || a1 == b2 || b1 == a2 || b1 == b2) continue;

                    std::array<Index, 4> q{a1, b1, a2, b2};
                    // Minimal 4-element sorting network.
                    if (q[0] > q[1]) std::swap(q[0], q[1]);
                    if (q[2] > q[3]) std::swap(q[2], q[3]);
                    if (q[0] > q[2]) std::swap(q[0], q[2]);
                    if (q[1] > q[3]) std::swap(q[1], q[3]);
                    if (q[1] > q[2]) std::swap(q[1], q[2]);

                    if (seen_w4.insert(q[0], q[1], q[2], q[3])) {
                        FeedStab gs{};
                        gs.v[0]   = q[0];
                        gs.v[1]   = q[1];
                        gs.v[2]   = q[2];
                        gs.v[3]   = q[3];
                        gs.weight = 4u;
                        stabs.push_back(gs);
                        ++num_w4;
                    }
                }
            }
        }
    }

    // 5. Build flat CSR index fault_to_stabs[f] (w3 first for lowest-cost descent, then w4).
    const std::size_t total_stabs = stabs.size();
    fault_stab_ptr.assign(n + 1u, 0u);
    for (std::size_t si = 0; si < total_stabs; ++si) {
        const FeedStab& g = stabs[si];
        for (std::uint8_t k = 0; k < g.weight; ++k) {
            ++fault_stab_ptr[g.v[k] + 1u];
        }
    }
    for (std::size_t j = 0; j < n; ++j) fault_stab_ptr[j + 1u] += fault_stab_ptr[j];
    fault_stab_idx.assign(fault_stab_ptr[n], 0u);
    {
        std::vector<Index> cur = fault_stab_ptr;
        for (std::size_t si = 0; si < total_stabs; ++si) {
            const FeedStab& g = stabs[si];
            for (std::uint8_t k = 0; k < g.weight; ++k) {
                fault_stab_idx[cur[g.v[k]]++] = static_cast<Index>(si);
            }
        }
    }
}

bool FeedPlan::verify_invariants(const TannerGraph& graph,
                                 std::size_t obs_count,
                                 std::span<const Index> obs_ptr,
                                 std::span<const Index> obs_idx) const noexcept {
    if (stabs.size() != num_w3 + num_w4) return false;
    const auto csc_ptr = graph.csc_col_ptr();
    const auto csc_row = graph.csc_row_idx();
    const std::size_t n = graph.num_vars();

    std::vector<Index> csc_sorted;
    const Index* col_rows = csc_row.data();
    bool sorted = true;
    for (std::size_t j = 0; j < n && sorted; ++j) {
        for (Index k = csc_ptr[j]; k + 1u < csc_ptr[j + 1u]; ++k) {
            if (csc_row[k] > csc_row[k + 1u]) { sorted = false; break; }
        }
    }
    if (!sorted) {
        csc_sorted.assign(csc_row.begin(), csc_row.end());
        for (std::size_t j = 0; j < n; ++j) {
            std::sort(csc_sorted.begin() + csc_ptr[j], csc_sorted.begin() + csc_ptr[j + 1u]);
        }
        col_rows = csc_sorted.data();
    }

    const bool has_obs = (obs_count > 0u && obs_ptr.size() == n + 1u);
    std::vector<std::uint64_t> obs_mask64;
    if (has_obs && obs_count <= 64u) {
        obs_mask64.assign(n, 0ULL);
        for (std::size_t j = 0; j < n; ++j) {
            std::uint64_t om = 0ULL;
            for (Index k = obs_ptr[j]; k < obs_ptr[j + 1u]; ++k) {
                om |= (1ULL << static_cast<unsigned int>(obs_idx[k]));
            }
            obs_mask64[j] = om;
        }
    }

    for (std::size_t si = 0; si < stabs.size(); ++si) {
        const FeedStab& g = stabs[si];
        if (g.weight != 3u && g.weight != 4u) return false;
        if (si < num_w3 && g.weight != 3u) return false;
        if (si >= num_w3 && g.weight != 4u) return false;
        for (std::uint8_t k = 0; k < g.weight; ++k) {
            if (g.v[k] >= n) return false;
            if (k > 0u && g.v[k] <= g.v[k - 1u]) return false;
        }
        if (!exact_col_xor_zero_k(csc_ptr.data(), col_rows, g.v, g.weight)) return false;
        if (!exact_obs_xor_zero_k(obs_count,
                                  obs_mask64.empty() ? nullptr : obs_mask64.data(),
                                  has_obs ? obs_ptr.data() : nullptr,
                                  has_obs ? obs_idx.data() : nullptr,
                                  g.v, g.weight)) {
            return false;
        }
    }
    return true;
}

// =============================================================================
// FeedWorkspace
// =============================================================================
void FeedWorkspace::clear() noexcept {
    num_vars       = 0;
    num_checks     = 0;
    obs_words      = 0;
    words_per_cand = 0;
    pool_cap       = 0;
    pool_count     = 0;
    class_count    = 0;
    descent_queue.clear();
    in_queue_stamp.clear();
    pool_bits.clear();
    pool_obs_words.clear();
    pool_meta.clear();
    pool_seen.clear();
    classes.clear();
    class_obs_words.clear();
    sorted_slots.clear();
    class_seeds.clear();
    delta_words.clear();
    frag_words_a.clear();
    frag_words_b.clear();
    frag_base_a.clear();
    frag_base_b.clear();
    frag_cand.clear();
    frag_delta_vars.clear();
    frag_dsu_parent.clear();
    frag_dsu_rank.clear();
    frag_det_seen.clear();
    frag_active_dets.clear();
    frag_root_to_id.clear();
    frag_roots.clear();
    frag_comp_de.clear();
    frag_det_parity.clear();
    bfs_heap.clear();
    bfs_seen.clear();
    bfs_cur_bits.clear();
    bfs_active_faults.clear();
    run_cand.clear();
    run_osd_base.clear();
    osd_topk_cost.clear();
    osd_topk_fi.clear();
    osd_topk_fj.clear();
    osd_topk_used.clear();
    cand_obs_words.clear();
}

void FeedWorkspace::allocate(std::size_t n_vars, std::size_t n_checks, std::size_t n_obs, bool full_feed) {
    clear();
    if (n_vars == 0u || n_checks == 0u) return;

    num_vars   = n_vars;
    num_checks = n_checks;

    // Stage-2 Greedy Valley Descent worklist (needed for both light descent and full FEED).
    descent_queue.assign(n_vars, 0u);
    in_queue_stamp.assign(n_vars, 0u);
    queue_gen = 0u;

    if (!full_feed) {
        return;
    }

    words_per_cand = (n_vars + 63u) / 64u;
    pool_cap       = (n_vars > 4096u) ? 96u : 128u;
    obs_words      = (n_obs > 64u) ? ((n_obs + 63u) / 64u) : 0u;

    pool_bits.assign(static_cast<std::size_t>(pool_cap) * words_per_cand, 0ULL);
    if (obs_words > 0u) {
        pool_obs_words.assign(static_cast<std::size_t>(pool_cap) * obs_words, 0ULL);
        class_obs_words.assign(static_cast<std::size_t>(kMaxClasses) * obs_words, 0ULL);
        cand_obs_words.assign(obs_words, 0ULL);
    }
    pool_meta.assign(pool_cap, PoolEntry{});
    pool_seen.assign(kPoolSeenCap, HashSlot{});
    pool_seen_gen = 0u;

    classes.assign(kMaxClasses, ClassEntry{});
    sorted_slots.reserve(pool_cap);
    class_seeds.reserve(kMaxSeedsPerClass);

    delta_words.assign(words_per_cand, 0ULL);
    frag_words_a.assign(words_per_cand, 0ULL);
    frag_words_b.assign(words_per_cand, 0ULL);
    frag_base_a.assign(n_vars, Bit{0});
    frag_base_b.assign(n_vars, Bit{0});
    frag_cand.assign(n_vars, Bit{0});
    frag_delta_vars.reserve(n_vars);
    frag_dsu_parent.assign(n_checks, 0u);
    frag_dsu_rank.assign(n_checks, 0u);
    frag_det_seen.assign(n_checks, 0u);
    frag_active_dets.reserve(n_checks);
    frag_root_to_id.assign(n_checks, kInvalidIndex);
    frag_roots.reserve(n_checks);
    frag_comp_de.assign(n_checks, 0.0);
    frag_det_parity.assign(n_checks, 0u);

    bfs_heap.reserve(kMaxBfsStates + 1u);
    bfs_seen.assign(kBfsSeenCap, HashSlot{});
    bfs_seen_gen = 0u;
    bfs_cur_bits.assign(n_vars, Bit{0});
    bfs_active_faults.reserve(n_vars);

    run_cand.assign(n_vars, Bit{0});
    run_osd_base.assign(n_vars, Bit{0});
    osd_topk_cost.assign(kMaxOsdTopK, 0.0);
    osd_topk_fi.assign(kMaxOsdTopK, 0u);
    osd_topk_fj.assign(kMaxOsdTopK, 0u);
    osd_topk_used.assign(kMaxOsdTopK, 0u);
}

void FeedWorkspace::allocate_obs_words(std::size_t n_obs) {
    if (pool_cap == 0u) return;
    obs_words = (n_obs > 64u) ? ((n_obs + 63u) / 64u) : 0u;
    if (obs_words > 0u) {
        pool_obs_words.assign(static_cast<std::size_t>(pool_cap) * obs_words, 0ULL);
        class_obs_words.assign(static_cast<std::size_t>(kMaxClasses) * obs_words, 0ULL);
        cand_obs_words.assign(obs_words, 0ULL);
    } else {
        pool_obs_words.clear();
        class_obs_words.clear();
        cand_obs_words.clear();
    }
}

void FeedWorkspace::reset_for_shot() noexcept {
    pool_count  = 0u;
    class_count = 0u;
    if (!pool_seen.empty()) hash_slot_reset(pool_seen, pool_seen_gen);
    sorted_slots.clear();
    class_seeds.clear();
}

std::size_t FeedWorkspace::memory_bytes() const noexcept {
    return descent_queue.capacity() * sizeof(Index) +
           in_queue_stamp.capacity() * sizeof(std::uint32_t) +
           pool_bits.size() * sizeof(std::uint64_t) +
           pool_obs_words.capacity() * sizeof(std::uint64_t) +
           pool_meta.capacity() * sizeof(PoolEntry) +
           pool_seen.capacity() * sizeof(HashSlot) +
           classes.capacity() * sizeof(ClassEntry) +
           class_obs_words.capacity() * sizeof(std::uint64_t) +
           (delta_words.size() + frag_words_a.size() + frag_words_b.size()) * sizeof(std::uint64_t) +
           (frag_base_a.capacity() + frag_base_b.capacity() + frag_cand.capacity()) * sizeof(Bit) +
           (frag_delta_vars.capacity() + frag_dsu_parent.capacity() + frag_active_dets.capacity() +
            frag_root_to_id.capacity() + frag_roots.capacity()) * sizeof(Index) +
           frag_comp_de.capacity() * sizeof(double) +
           bfs_heap.capacity() * sizeof(BfsState) +
           bfs_seen.capacity() * sizeof(HashSlot) +
           bfs_cur_bits.capacity() * sizeof(Bit) +
           bfs_active_faults.capacity() * sizeof(Index) +
           (run_cand.capacity() + run_osd_base.capacity()) * sizeof(Bit);
}

// =============================================================================
// Stage 2: Zero-Alloc S_DEM^(3) U S_DEM^(4) Greedy Valley Descent
// =============================================================================
std::uint32_t feed_greedy_valley_descent(const FeedPlan& plan,
                                         FeedWorkspace& fws,
                                         std::span<const double> true_prior_d,
                                         std::span<Bit> cand,
                                         double& energy_io,
                                         std::uint64_t& zhash_io,
                                         std::uint32_t max_steps) noexcept {
    if (plan.empty() || fws.descent_queue.empty() || fws.in_queue_stamp.empty()) return 0u;
    const std::size_t n = plan.num_vars;
    if (cand.size() < n || true_prior_d.size() < n) return 0u;

    if (fws.queue_gen == std::numeric_limits<std::uint32_t>::max()) {
        std::fill_n(fws.in_queue_stamp.data(), n, 0u);
        fws.queue_gen = 0u;
    }
    const std::uint32_t qgen = ++fws.queue_gen;
    Index* __restrict q      = fws.descent_queue.data();
    std::uint32_t* __restrict stamp = fws.in_queue_stamp.data();
    const Index* __restrict f_ptr   = plan.fault_stab_ptr.data();
    const Index* __restrict f_idx   = plan.fault_stab_idx.data();
    const FeedStab* __restrict stabs = plan.stabs.data();
    const std::uint64_t* __restrict zf = plan.z_fault.data();
    const double* __restrict w = true_prior_d.data();
    Bit* __restrict e = cand.data();

    std::size_t q_head  = 0u;
    std::size_t q_tail  = 0u;
    std::size_t q_count = 0u;

    auto push_q = [&](Index v) noexcept {
        if (stamp[v] != qgen && f_ptr[v] < f_ptr[v + 1u]) {
            stamp[v] = qgen;
            q[q_tail] = v;
            if (++q_tail == n) q_tail = 0u;
            ++q_count;
        }
    };

    for (std::size_t j = 0; j < n; ++j) {
        if (e[j] & 1u) push_q(static_cast<Index>(j));
    }

    constexpr double kEpsDrop = -1e-6;
    std::uint32_t steps = 0u;

    while (q_count > 0u && steps < max_steps) {
        const Index f = q[q_head];
        if (++q_head == n) q_head = 0u;
        --q_count;
        stamp[f] = 0u;
        if ((e[f] & 1u) == 0u) continue;

        const Index sb = f_ptr[f];
        const Index se = f_ptr[f + 1u];
        for (Index k = sb; k < se; ++k) {
            const FeedStab& g = stabs[f_idx[k]];
            double dE = 0.0;
            for (std::uint8_t i = 0; i < g.weight; ++i) {
                const Index v = g.v[i];
                const double wv = w[v];
                dE += (e[v] & 1u) ? -wv : wv;
            }
            if (dE < kEpsDrop) {
                for (std::uint8_t i = 0; i < g.weight; ++i) {
                    const Index v = g.v[i];
                    e[v] ^= 1u;
                    zhash_io ^= zf[v];
                    if (e[v] & 1u) push_q(v);
                }
                energy_io += dE;
                ++steps;
                if (steps >= max_steps) break;
                if ((e[f] & 1u) == 0u) break;
            }
        }
    }
    return steps;
}

// =============================================================================
// Candidate Pool C Insertion & Logical Class Tracking
// =============================================================================
std::uint32_t feed_insert_candidate(const FeedPlan& /*plan*/,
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
                                    bool* class_replaced_out) noexcept {
    inserted_new_out = false;
    class_id_out     = kInvalidIndex;
    if (class_replaced_out) *class_replaced_out = false;
    if (fws.pool_cap == 0u || fws.num_vars == 0u) return kInvalidIndex;

    const std::size_t n = fws.num_vars;
    const std::size_t wpc = fws.words_per_cand;
    const std::size_t ow  = fws.obs_words;

    // 1. Check exact deduplication via 64-bit Zobrist hash table (with bit-for-bit verification).
    std::uint32_t existing_slot = 0u;
    if (hash_slot_contains(fws.pool_seen, fws.pool_seen_gen, zhash, &existing_slot)) {
        if (existing_slot < fws.pool_count) {
            const std::uint64_t* slot_w = fws.pool_bits.data() + static_cast<std::size_t>(existing_slot) * wpc;
            bool match = true;
            for (std::size_t j = 0; j < n; ++j) {
                const Bit b = static_cast<Bit>((slot_w[j >> 6u] >> (static_cast<unsigned int>(j) & 63u)) & 1ULL);
                if (b != (cand[j] & 1u)) { match = false; break; }
            }
            if (match) {
                class_id_out = fws.pool_meta[existing_slot].class_id;
                if (energy < fws.pool_meta[existing_slot].energy - 1e-12) {
                    fws.pool_meta[existing_slot].energy = energy;
                }
                if (class_id_out < fws.class_count && energy < fws.classes[class_id_out].min_energy - 1e-12) {
                    fws.classes[class_id_out].min_energy  = energy;
                    fws.classes[class_id_out].saddle_slot = existing_slot;
                }
                return existing_slot;
            }
        }
    }

    // 2. F-02: Determine pool slot & eviction eligibility BEFORE mutating fws.classes.
    std::uint32_t slot = kInvalidIndex;
    bool evicted = false;
    if (fws.pool_count < fws.pool_cap) {
        slot = fws.pool_count;
    } else {
        // Evict highest-energy non-saddle candidate if strictly worse.
        double worst_e = -std::numeric_limits<double>::infinity();
        std::uint32_t worst_s = kInvalidIndex;
        for (std::uint32_t s = 0; s < fws.pool_count; ++s) {
            const std::uint32_t sc = fws.pool_meta[s].class_id;
            if (sc < fws.class_count && fws.classes[sc].saddle_slot == s) continue;
            if (fws.pool_meta[s].energy > worst_e) {
                worst_e = fws.pool_meta[s].energy;
                worst_s = s;
            }
        }
        if (worst_s == kInvalidIndex || energy >= worst_e - 1e-9) {
            return kInvalidIndex;
        }
        slot = worst_s;
        evicted = true;
    }

    // 3. Find or create logical class entry now that `slot` is guaranteed available.
    bool class_replaced = false;
    auto find_or_add_class = [&]() noexcept -> std::uint32_t {
        for (std::uint32_t ci = 0; ci < fws.class_count; ++ci) {
            const auto& cl = fws.classes[ci];
            if (ow == 0u) {
                if (cl.obs_mask64 == obs_mask64 && cl.obs_hash == obs_hash) return ci;
            } else {
                if (cl.obs_hash == obs_hash &&
                    obs_words_equal(fws.class_obs_words.data() + static_cast<std::size_t>(cl.obs_word_off),
                                    obs_words.data(), ow)) {
                    return ci;
                }
            }
        }
        if (fws.class_count >= FeedWorkspace::kMaxClasses) {
            // Replace highest-energy class only if this candidate has strictly lower energy.
            std::uint32_t worst = 0u;
            for (std::uint32_t ci = 1u; ci < fws.class_count; ++ci) {
                if (fws.classes[ci].min_energy > fws.classes[worst].min_energy) worst = ci;
            }
            if (energy >= fws.classes[worst].min_energy - 1e-9) return kInvalidIndex;
            // F-03: Orphan all live pool candidates belonging to the evicted class so they
            // never masquerade as the brand-new class in dedup, saddle protection, or BFS seeding.
            for (std::uint32_t s = 0; s < fws.pool_count; ++s) {
                if (fws.pool_meta[s].class_id == worst) {
                    fws.pool_meta[s].class_id = kInvalidIndex;
                }
            }
            auto& cl = fws.classes[worst];
            cl.obs_mask64       = obs_mask64;
            cl.obs_hash         = obs_hash;
            cl.min_energy       = energy;
            cl.entropy          = 0.0;
            cl.free_energy      = energy;
            cl.saddle_slot      = slot;
            cl.votes            = 0u;
            cl.min_energy_votes = 0u;
            if (ow > 0u) {
                std::copy_n(obs_words.data(), ow,
                            fws.class_obs_words.data() + static_cast<std::size_t>(cl.obs_word_off));
            }
            class_replaced = true;
            return worst;
        }
        const std::uint32_t ci = fws.class_count++;
        auto& cl = fws.classes[ci];
        cl.obs_mask64       = obs_mask64;
        cl.obs_hash         = obs_hash;
        cl.min_energy       = energy;
        cl.entropy          = 0.0;
        cl.free_energy      = energy;
        cl.saddle_slot      = slot;
        cl.votes            = 0u;
        cl.min_energy_votes = 0u;
        cl.obs_word_off     = (ow > 0u) ? static_cast<std::uint32_t>(ci * ow) : 0u;
        if (ow > 0u) {
            std::copy_n(obs_words.data(), ow,
                        fws.class_obs_words.data() + static_cast<std::size_t>(cl.obs_word_off));
        }
        return ci;
    };

    const std::uint32_t cid = find_or_add_class();
    if (cid == kInvalidIndex) return kInvalidIndex;
    class_id_out = cid;
    if (class_replaced_out) *class_replaced_out = class_replaced;

    // 4. Commit candidate bits & metadata into the reserved slot.
    if (!evicted) {
        ++fws.pool_count;
    }
    feed_pack_bits(cand.data(), fws.pool_bits.data() + static_cast<std::size_t>(slot) * wpc, n, wpc);
    if (ow > 0u) {
        std::copy_n(obs_words.data(), ow, fws.pool_obs_words.data() + static_cast<std::size_t>(slot) * ow);
    }

    auto& meta      = fws.pool_meta[slot];
    meta.zhash      = zhash;
    meta.obs_mask64 = obs_mask64;
    meta.obs_hash   = obs_hash;
    meta.energy     = energy;
    meta.class_id   = cid;
    meta.origin     = origin;
    meta.from_bp    = from_bp;

    // F-04: On eviction, rebuild pool_seen from live pool entries so zero stale slots leak.
    if (evicted) {
        hash_slot_reset(fws.pool_seen, fws.pool_seen_gen);
        for (std::uint32_t s = 0; s < fws.pool_count; ++s) {
            hash_slot_insert(fws.pool_seen, fws.pool_seen_gen, fws.pool_meta[s].zhash, s);
        }
    } else {
        hash_slot_insert(fws.pool_seen, fws.pool_seen_gen, zhash, slot);
    }

    auto& cl = fws.classes[cid];
    if (cl.saddle_slot >= fws.pool_count || fws.pool_meta[cl.saddle_slot].class_id != cid ||
        energy < cl.min_energy - 1e-12) {
        cl.min_energy  = energy;
        cl.saddle_slot = slot;
    }

    inserted_new_out = true;
    return slot;
}

// =============================================================================
// Stage 3: Disjoint-Fragment Candidate Recombination (Matching Synthesis)
// =============================================================================
std::uint32_t feed_disjoint_recombine(const TannerGraph& graph,
                                      const FeedPlan& plan,
                                      FeedWorkspace& fws,
                                      std::size_t num_obs,
                                      std::span<const Index> obs_ptr,
                                      std::span<const Index> obs_idx,
                                      std::span<const double> true_prior_d,
                                      std::uint32_t max_top_cands) noexcept {
    if (fws.pool_count < 2u || max_top_cands < 2u) return 0u;
    const std::size_t n   = graph.num_vars();
    const std::size_t m   = graph.num_checks();
    const std::size_t wpc = fws.words_per_cand;
    const std::size_t ow  = fws.obs_words;
    const bool has_obs    = (num_obs > 0u && obs_ptr.size() == n + 1u);

    const Index* __restrict csc_ptr = graph.csc_col_ptr().data();
    const Index* __restrict csc_row = graph.csc_row_idx().data();
    const double* __restrict w      = true_prior_d.data();

    // Sort candidate indices by ascending energy (keep top K for fast recombination).
    fws.sorted_slots.clear();
    for (std::uint32_t s = 0; s < fws.pool_count; ++s) {
        fws.sorted_slots.push_back(s);
    }
    const std::size_t top_k = std::min<std::size_t>(fws.sorted_slots.size(), max_top_cands);
    std::partial_sort(fws.sorted_slots.begin(),
                      fws.sorted_slots.begin() + static_cast<std::ptrdiff_t>(top_k),
                      fws.sorted_slots.end(),
                      [&](std::uint32_t a, std::uint32_t b) noexcept {
                          return fws.pool_meta[a].energy < fws.pool_meta[b].energy;
                      });

    // Copy slot ids to local stack array so pool insertions during recombination don't invalidate order.
    constexpr std::size_t kMaxLocalTop = 24u;
    const std::size_t use_k = std::min(top_k, kMaxLocalTop);
    std::uint32_t pair_slots[kMaxLocalTop]{};
    for (std::size_t i = 0; i < use_k; ++i) pair_slots[i] = fws.sorted_slots[i];

    auto compute_obs_for_cand = [&](const Bit* cand, std::uint64_t& mask64_out, std::uint64_t& hash_out) noexcept {
        mask64_out = 0ULL;
        hash_out   = 0ULL;
        if (!has_obs) return;
        if (ow == 0u) {
            for (std::size_t j = 0; j < n; ++j) {
                if ((cand[j] & 1u) == 0u) continue;
                for (Index k = obs_ptr[j]; k < obs_ptr[j + 1u]; ++k) {
                    mask64_out ^= (1ULL << static_cast<unsigned int>(obs_idx[k]));
                }
            }
            hash_out = compute_obs_hash_from_words(&mask64_out, 1u);
        } else {
            std::fill_n(fws.cand_obs_words.data(), ow, 0ULL);
            for (std::size_t j = 0; j < n; ++j) {
                if ((cand[j] & 1u) == 0u) continue;
                for (Index k = obs_ptr[j]; k < obs_ptr[j + 1u]; ++k) {
                    const Index r = obs_idx[k];
                    fws.cand_obs_words[static_cast<std::size_t>(r) >> 6u] ^=
                        (1ULL << (static_cast<unsigned int>(r) & 63u));
                }
            }
            mask64_out = fws.cand_obs_words[0];
            hash_out   = compute_obs_hash_from_words(fws.cand_obs_words.data(), ow);
        }
    };

    auto preserves_syndrome = [&](const Bit* a, const Bit* b) noexcept -> bool {
        const Index* __restrict rp = graph.csr_row_ptr().data();
        const Index* __restrict ci = graph.csr_col_idx().data();
        for (std::size_t r = 0; r < m; ++r) {
            Bit parity = 0u;
            for (Index e = rp[r]; e < rp[r + 1u]; ++e) {
                const Index v = ci[e];
                parity ^= static_cast<Bit>((a[v] ^ b[v]) & 1u);
            }
            if (parity != 0u) return false;
        }
        return true;
    };

    std::uint32_t added = 0u;
    constexpr double kEps = -1e-6;

    for (std::size_t ia = 0; ia < use_k; ++ia) {
        const std::uint32_t sa = pair_slots[ia];
        // F-01: Snapshot parent A packed words and unpacked bits into pre-allocated scratch
        // so pool evictions during recombination never corrupt subsequent ib iterations.
        std::copy_n(fws.pool_bits.data() + static_cast<std::size_t>(sa) * wpc,
                    wpc, fws.frag_words_a.data());
        feed_unpack_bits(fws.frag_words_a.data(), fws.frag_base_a.data(), n);

        for (std::size_t ib = ia + 1u; ib < use_k; ++ib) {
            const std::uint32_t sb = pair_slots[ib];
            // F-01: Snapshot parent B packed words and unpacked bits BEFORE Direction A can evict sb.
            std::copy_n(fws.pool_bits.data() + static_cast<std::size_t>(sb) * wpc,
                        wpc, fws.frag_words_b.data());
            feed_unpack_bits(fws.frag_words_b.data(), fws.frag_base_b.data(), n);

            // Compute delta = e_a XOR e_b from immutable snapshots.
            std::uint64_t any = 0ULL;
            for (std::size_t kw = 0; kw < wpc; ++kw) {
                const std::uint64_t d = fws.frag_words_a[kw] ^ fws.frag_words_b[kw];
                fws.delta_words[kw] = d;
                any |= d;
            }
            if (any == 0ULL) continue;

            // Extract active faults in delta.
            fws.frag_delta_vars.clear();
            for (std::size_t kw = 0; kw < wpc; ++kw) {
                std::uint64_t bits = fws.delta_words[kw];
                while (bits != 0ULL) {
                    const unsigned int b = static_cast<unsigned int>(std::countr_zero(bits));
                    const std::size_t j = (kw << 6u) + b;
                    if (j < n) fws.frag_delta_vars.push_back(static_cast<Index>(j));
                    bits &= (bits - 1ULL);
                }
            }
            if (fws.frag_delta_vars.empty()) continue;

            // Decompose delta into detector-disjoint connected components via DSU (touched-only reset).
            fws.frag_active_dets.clear();
            for (const Index v : fws.frag_delta_vars) {
                const Index beg = csc_ptr[v];
                const Index end = csc_ptr[v + 1u];
                if (beg == end) continue;
                const Index first_c = csc_row[beg];
                for (Index k = beg; k < end; ++k) {
                    const Index c = csc_row[k];
                    if (fws.frag_det_seen[c] == 0u) {
                        fws.frag_det_seen[c]   = 1u;
                        fws.frag_dsu_parent[c] = c;
                        fws.frag_dsu_rank[c]   = 0u;
                        fws.frag_det_parity[c] = 0u;
                        fws.frag_active_dets.push_back(c);
                    }
                    fws.frag_det_parity[c] ^= 1u;
                    if (c != first_c) frag_unite(fws.frag_dsu_parent, fws.frag_dsu_rank, first_c, c);
                }
            }

            // F-01: Guarantee H * delta == 0 (implies every detector-disjoint component satisfies H * delta_i == 0).
            bool delta_syndrome_ok = true;
            for (const Index c : fws.frag_active_dets) {
                if (fws.frag_det_parity[c] & 1u) {
                    delta_syndrome_ok = false;
                    break;
                }
            }

            // Collect component roots & compute exact delta energy relative to e_a.
            fws.frag_roots.clear();
            bool has_isolated_var = false;
            double iso_de = 0.0;
            if (delta_syndrome_ok) {
                for (const Index v : fws.frag_delta_vars) {
                    const Index beg = csc_ptr[v];
                    const Index end = csc_ptr[v + 1u];
                    const double dv = (fws.frag_base_a[v] & 1u) ? -w[v] : w[v];
                    if (beg == end) {
                        has_isolated_var = true;
                        iso_de += dv;
                        continue;
                    }
                    const Index r = frag_find(fws.frag_dsu_parent, csc_row[beg]);
                    if (fws.frag_root_to_id[r] == kInvalidIndex) {
                        const Index cid = static_cast<Index>(fws.frag_roots.size());
                        fws.frag_root_to_id[r] = cid;
                        fws.frag_roots.push_back(r);
                        fws.frag_comp_de[cid] = 0.0;
                    }
                    fws.frag_comp_de[fws.frag_root_to_id[r]] += dv;
                }
            }

            const std::size_t num_comp = fws.frag_roots.size();
            // Need at least 2 disjoint components to yield a strictly novel combination beyond {e_a, e_b}!
            const std::size_t total_frags = num_comp + (has_isolated_var ? 1u : 0u);

            bool any_neg_a = delta_syndrome_ok && (has_isolated_var && iso_de < kEps);
            bool any_neg_b = delta_syndrome_ok && (has_isolated_var && -iso_de < kEps);
            if (delta_syndrome_ok) {
                for (std::size_t ci = 0; ci < num_comp; ++ci) {
                    if (fws.frag_comp_de[ci] < kEps) any_neg_a = true;
                    if (-fws.frag_comp_de[ci] < kEps) any_neg_b = true;
                }
            }

            // Try applying all energy-lowering fragments to e_a (D(delta_i) == 0).
            if (total_frags >= 2u && any_neg_a) {
                std::copy_n(fws.frag_base_a.data(), n, fws.frag_cand.data());
                bool applied_any = false;
                for (const Index v : fws.frag_delta_vars) {
                    const Index beg = csc_ptr[v];
                    const Index end = csc_ptr[v + 1u];
                    if (beg == end) {
                        if (iso_de < kEps) { fws.frag_cand[v] ^= 1u; applied_any = true; }
                    } else {
                        const Index r = frag_find(fws.frag_dsu_parent, csc_row[beg]);
                        const Index cid = fws.frag_root_to_id[r];
                        if (fws.frag_comp_de[cid] < kEps) {
                            fws.frag_cand[v] ^= 1u;
                            applied_any = true;
                        }
                    }
                }
                if (applied_any) {
                    double ce = 0.0;
                    std::uint64_t cz = 0ULL;
                    feed_compute_energy_and_hash(plan, true_prior_d, fws.frag_cand, ce, cz);
                    feed_greedy_valley_descent(plan, fws, true_prior_d, fws.frag_cand, ce, cz);
                    const bool syn_ok = preserves_syndrome(fws.frag_cand.data(), fws.frag_base_a.data());
                    assert(syn_ok);
                    if (syn_ok) {
                        std::uint64_t om = 0ULL, oh = 0ULL;
                        compute_obs_for_cand(fws.frag_cand.data(), om, oh);
                        std::uint32_t out_cid = 0u;
                        bool is_new = false;
                        const std::uint32_t sl = feed_insert_candidate(
                            plan, fws, fws.frag_cand, ce, cz, om, oh,
                            ow > 0u ? std::span<const std::uint64_t>(fws.cand_obs_words.data(), ow)
                                    : std::span<const std::uint64_t>{},
                            DecodeStage::FEED, /*from_bp=*/false, out_cid, is_new);
                        if (sl != kInvalidIndex && is_new) ++added;
                    }
                }
            }

            // Symmetric direction: apply energy-lowering fragments to snapshotted e_b (dE_b = -dE_a).
            if (total_frags >= 2u && any_neg_b) {
                std::copy_n(fws.frag_base_b.data(), n, fws.frag_cand.data());
                bool applied_any = false;
                for (const Index v : fws.frag_delta_vars) {
                    const Index beg = csc_ptr[v];
                    const Index end = csc_ptr[v + 1u];
                    if (beg == end) {
                        if (-iso_de < kEps) { fws.frag_cand[v] ^= 1u; applied_any = true; }
                    } else {
                        const Index r = frag_find(fws.frag_dsu_parent, csc_row[beg]);
                        const Index cid = fws.frag_root_to_id[r];
                        if (-fws.frag_comp_de[cid] < kEps) {
                            fws.frag_cand[v] ^= 1u;
                            applied_any = true;
                        }
                    }
                }
                if (applied_any) {
                    double ce = 0.0;
                    std::uint64_t cz = 0ULL;
                    feed_compute_energy_and_hash(plan, true_prior_d, fws.frag_cand, ce, cz);
                    feed_greedy_valley_descent(plan, fws, true_prior_d, fws.frag_cand, ce, cz);
                    const bool syn_ok = preserves_syndrome(fws.frag_cand.data(), fws.frag_base_b.data());
                    assert(syn_ok);
                    if (syn_ok) {
                        std::uint64_t om = 0ULL, oh = 0ULL;
                        compute_obs_for_cand(fws.frag_cand.data(), om, oh);
                        std::uint32_t out_cid = 0u;
                        bool is_new = false;
                        const std::uint32_t sl = feed_insert_candidate(
                            plan, fws, fws.frag_cand, ce, cz, om, oh,
                            ow > 0u ? std::span<const std::uint64_t>(fws.cand_obs_words.data(), ow)
                                    : std::span<const std::uint64_t>{},
                            DecodeStage::FEED, /*from_bp=*/false, out_cid, is_new);
                        if (sl != kInvalidIndex && is_new) ++added;
                    }
                }
            }

            // Reset touched DSU / root entries cleanly in O(|active_dets|).
            for (const Index r : fws.frag_roots) {
                fws.frag_root_to_id[r] = kInvalidIndex;
            }
            fws.frag_roots.clear();
            for (const Index c : fws.frag_active_dets) {
                fws.frag_det_seen[c]   = 0u;
                fws.frag_dsu_parent[c] = c;
                fws.frag_dsu_rank[c]   = 0u;
                fws.frag_det_parity[c] = 0u;
            }
            fws.frag_active_dets.clear();
        }
    }

    (void)m;
    return added;
}

// =============================================================================
// Stage 4: Low-Temperature Free Energy Selector (F_l = E_l - S_l)
// =============================================================================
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
                                      double& best_free_energy_out) noexcept {
    bfs_ran_out          = false;
    states_expanded_out  = 0u;
    best_free_energy_out = std::numeric_limits<double>::infinity();

    if (fws.class_count == 0u || fws.pool_count == 0u) return kInvalidIndex;

    // 1. Find lowest saddle-point energy E_min and second-lowest class energy.
    std::uint32_t min_cid = 0u;
    double e_min = fws.classes[0].min_energy;
    double e_sec = std::numeric_limits<double>::infinity();
    for (std::uint32_t ci = 1u; ci < fws.class_count; ++ci) {
        const double ce = fws.classes[ci].min_energy;
        if (ce < e_min) {
            e_sec   = e_min;
            e_min   = ce;
            min_cid = ci;
        } else if (ce < e_sec) {
            e_sec = ce;
        }
    }

    for (std::uint32_t ci = 0u; ci < fws.class_count; ++ci) {
        fws.classes[ci].entropy     = 0.0;
        fws.classes[ci].free_energy = fws.classes[ci].min_energy;
    }

    // Fast exit: one logical class leads all others by > delta_skip (zero search cost).
    if (fws.class_count == 1u || (e_sec - e_min) > delta_skip || plan.empty() || max_bfs_states == 0u) {
        best_free_energy_out = e_min;
        return min_cid;
    }

    bfs_ran_out = true;
    const std::size_t n   = plan.num_vars;
    const std::size_t wpc = fws.words_per_cand;
    const std::uint32_t cap_states = std::min<std::uint32_t>(max_bfs_states, FeedWorkspace::kMaxBfsStates);
    const Index* __restrict f_ptr  = plan.fault_stab_ptr.data();
    const Index* __restrict f_idx  = plan.fault_stab_idx.data();
    const FeedStab* __restrict stabs = plan.stabs.data();
    const std::uint64_t* __restrict zf = plan.z_fault.data();
    const double* __restrict w = true_prior_d.data();

    auto heap_cmp = [](const FeedWorkspace::BfsState& a, const FeedWorkspace::BfsState& b) noexcept {
        // std::push_heap creates a max-heap; return true when `a` has WORSE (higher) energy than `b`
        // so top() is always the LOWEST-energy state.
        if (a.energy != b.energy) return a.energy > b.energy;
        return a.zhash > b.zhash;
    };

    std::uint32_t best_cid = min_cid;
    double best_F          = std::numeric_limits<double>::infinity();

    for (std::uint32_t ci = 0u; ci < fws.class_count; ++ci) {
        auto& cl = fws.classes[ci];
        if (cl.min_energy > e_min + class_window + 1e-12) continue;

        const double e_l = cl.min_energy;

        // Collect up to kMaxSeedsPerClass lowest-energy lowered candidates of class ci.
        fws.class_seeds.clear();
        for (std::uint32_t s = 0u; s < fws.pool_count; ++s) {
            if (fws.pool_meta[s].class_id == ci) fws.class_seeds.push_back(s);
        }
        const std::size_t n_seeds = std::min<std::size_t>(fws.class_seeds.size(), FeedWorkspace::kMaxSeedsPerClass);
        std::partial_sort(fws.class_seeds.begin(),
                          fws.class_seeds.begin() + static_cast<std::ptrdiff_t>(n_seeds),
                          fws.class_seeds.end(),
                          [&](std::uint32_t a, std::uint32_t b) noexcept {
                              return fws.pool_meta[a].energy < fws.pool_meta[b].energy;
                          });

        hash_slot_reset(fws.bfs_seen, fws.bfs_seen_gen);
        fws.bfs_heap.clear();
        double log_z = -std::numeric_limits<double>::infinity();

        for (std::size_t k = 0; k < n_seeds; ++k) {
            const std::uint32_t s = fws.class_seeds[k];
            const auto& meta = fws.pool_meta[s];
            if (meta.energy > e_l + entropy_limit + 1e-12) continue;
            if (hash_slot_insert(fws.bfs_seen, fws.bfs_seen_gen, meta.zhash, 1u)) {
                log_z = simd::logaddexp_f64(log_z, -(meta.energy - e_l));
                if (meta.energy <= e_l + expand_limit + 1e-12 && fws.bfs_heap.size() < cap_states) {
                    FeedWorkspace::BfsState st{};
                    st.energy    = meta.energy;
                    st.zhash     = meta.zhash;
                    st.seed_slot = s;
                    st.num_flips = 0u;
                    fws.bfs_heap.push_back(st);
                    std::push_heap(fws.bfs_heap.begin(), fws.bfs_heap.end(), heap_cmp);
                }
            }
        }

        std::uint32_t expanded = 0u;
        while (!fws.bfs_heap.empty() && expanded < cap_states) {
            std::pop_heap(fws.bfs_heap.begin(), fws.bfs_heap.end(), heap_cmp);
            const FeedWorkspace::BfsState cur = fws.bfs_heap.back();
            fws.bfs_heap.pop_back();

            if (cur.energy > e_l + expand_limit + 1e-12) break;
            ++expanded;
            ++states_expanded_out;

            // Materialize current state bit vector from seed_slot + toggled flip diff.
            const std::uint64_t* sw = fws.pool_bits.data() + static_cast<std::size_t>(cur.seed_slot) * wpc;
            feed_unpack_bits(sw, fws.bfs_cur_bits.data(), n);
            for (std::uint16_t fi = 0; fi < cur.num_flips; ++fi) {
                fws.bfs_cur_bits[cur.flips[fi]] ^= 1u;
            }

            // Collect active faults in cur (sparse on DEMs, typically weight 4-30).
            fws.bfs_active_faults.clear();
            for (std::size_t j = 0; j < n; ++j) {
                if ((fws.bfs_cur_bits[j] & 1u) && f_ptr[j] < f_ptr[j + 1u]) {
                    fws.bfs_active_faults.push_back(static_cast<Index>(j));
                }
            }

            // Expand neighbors via S_DEM^(3) U S_DEM^(4).
            for (const Index f : fws.bfs_active_faults) {
                const Index sb = f_ptr[f];
                const Index se = f_ptr[f + 1u];
                for (Index k = sb; k < se; ++k) {
                    const FeedStab& g = stabs[f_idx[k]];
                    double dE = 0.0;
                    std::uint64_t dz = 0ULL;
                    for (std::uint8_t i = 0; i < g.weight; ++i) {
                        const Index v = g.v[i];
                        dE += (fws.bfs_cur_bits[v] & 1u) ? -w[v] : w[v];
                        dz ^= zf[v];
                    }
                    const double next_e = cur.energy + dE;
                    if (next_e > e_l + entropy_limit + 1e-12) continue;
                    const std::uint64_t next_z = cur.zhash ^ dz;

                    if (!hash_slot_insert(fws.bfs_seen, fws.bfs_seen_gen, next_z, 1u)) continue;

                    // State is uniquely discovered within E_l + entropy_limit -> accumulate S_l!
                    log_z = simd::logaddexp_f64(log_z, -(next_e - e_l));

                    if (next_e <= e_l + expand_limit + 1e-12 && fws.bfs_heap.size() < cap_states) {
                        FeedWorkspace::BfsState nxt = cur;
                        nxt.energy = next_e;
                        nxt.zhash  = next_z;
                        // Toggle g's faults into nxt.flips (canceling duplicates cleanly).
                        bool overflow = false;
                        for (std::uint8_t i = 0; i < g.weight; ++i) {
                            const Index v = g.v[i];
                            bool removed = false;
                            for (std::uint16_t fi = 0; fi < nxt.num_flips; ++fi) {
                                if (nxt.flips[fi] == v) {
                                    nxt.flips[fi] = nxt.flips[--nxt.num_flips];
                                    removed = true;
                                    break;
                                }
                            }
                            if (!removed) {
                                if (nxt.num_flips >= FeedWorkspace::kMaxBfsFlips) {
                                    overflow = true;
                                    break;
                                }
                                nxt.flips[nxt.num_flips++] = v;
                            }
                        }
                        if (!overflow) {
                            fws.bfs_heap.push_back(nxt);
                            std::push_heap(fws.bfs_heap.begin(), fws.bfs_heap.end(), heap_cmp);
                        }
                    }
                }
            }
        }

        const double s_l = std::isfinite(log_z) ? log_z : 0.0;
        const double f_l = e_l - s_l;
        cl.entropy     = s_l;
        cl.free_energy = f_l;

        if (f_l < best_F - 1e-12 ||
            (std::fabs(f_l - best_F) <= 1e-12 &&
             (cl.min_energy < fws.classes[best_cid].min_energy - 1e-12 ||
              (std::fabs(cl.min_energy - fws.classes[best_cid].min_energy) <= 1e-12 &&
               cl.obs_hash < fws.classes[best_cid].obs_hash)))) {
            best_F   = f_l;
            best_cid = ci;
        }
    }

    best_free_energy_out = best_F;
    return best_cid;
}

} // namespace qldpc

#include "qldpc/tanner_graph.hpp"

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <utility>

namespace qldpc {

TannerGraph TannerGraph::from_dense(std::size_t num_checks,
                                    std::size_t num_vars,
                                    std::span<const Bit> dense_bits) {
    if (num_checks > 0 && num_vars > std::numeric_limits<std::size_t>::max() / num_checks) {
        throw std::overflow_error("TannerGraph::from_dense: matrix dimensions overflow size_t");
    }
    if (dense_bits.size() != num_checks * num_vars) {
        throw std::invalid_argument("TannerGraph::from_dense: dense buffer size mismatch");
    }

    TannerGraph g;
    g.num_checks_ = num_checks;
    g.num_vars_   = num_vars;
    g.csr_row_ptr_.assign(num_checks + 1, 0);
    g.csc_col_ptr_.assign(num_vars + 1, 0);

    std::size_t nnz = 0;
    for (std::size_t c = 0; c < num_checks; ++c) {
        const std::size_t row_off = c * num_vars;
        for (std::size_t v = 0; v < num_vars; ++v) {
            if (dense_bits[row_off + v] & 1u) {
                ++nnz;
            }
        }
        g.csr_row_ptr_[c + 1] = static_cast<Index>(nnz);
    }

    if (nnz >= static_cast<std::size_t>(kInvalidIndex)) {
        throw std::overflow_error("TannerGraph::from_dense: edge count exceeds 32-bit Index range");
    }
    g.csr_col_idx_.resize(nnz);
    std::size_t write_pos = 0;
    for (std::size_t c = 0; c < num_checks; ++c) {
        const std::size_t row_off = c * num_vars;
        for (std::size_t v = 0; v < num_vars; ++v) {
            if (dense_bits[row_off + v] & 1u) {
                g.csr_col_idx_[write_pos++] = static_cast<Index>(v);
                ++g.csc_col_ptr_[v + 1];
            }
        }
    }

    // Prefix sum for CSC column pointers.
    for (std::size_t v = 0; v < num_vars; ++v) {
        g.csc_col_ptr_[v + 1] += g.csc_col_ptr_[v];
    }

    g.csc_row_idx_.resize(nnz);
    g.csc_to_csr_.resize(nnz);
    std::vector<Index> cursor(g.csc_col_ptr_.begin(), g.csc_col_ptr_.end() - 1);

    for (std::size_t c = 0; c < num_checks; ++c) {
        const Index start = g.csr_row_ptr_[c];
        const Index end   = g.csr_row_ptr_[c + 1];
        for (Index e = start; e < end; ++e) {
            const Index v   = g.csr_col_idx_[e];
            const Index pos = cursor[v]++;
            g.csc_row_idx_[pos] = static_cast<Index>(c);
            g.csc_to_csr_[pos]  = e;
        }
    }

    if (num_vars <= 65535u) {
        g.csr_col_idx_u16_.resize(nnz);
        for (std::size_t e = 0; e < nnz; ++e) {
            g.csr_col_idx_u16_[e] = static_cast<std::uint16_t>(g.csr_col_idx_[e]);
        }
    }

    return g;
}

TannerGraph TannerGraph::from_edges(std::size_t num_checks,
                                    std::size_t num_vars,
                                    const std::vector<std::pair<Index, Index>>& edges) {
    for (const auto& [c, v] : edges) {
        if (c >= num_checks || v >= num_vars) {
            throw std::out_of_range("TannerGraph::from_edges: edge index out of range");
        }
    }

    std::vector<std::pair<Index, Index>> sorted = edges;
    std::sort(sorted.begin(), sorted.end());

    // Cancel duplicate edges modulo 2 (GF(2) semantics).
    std::vector<std::pair<Index, Index>> unique_edges;
    unique_edges.reserve(sorted.size());
    for (std::size_t i = 0; i < sorted.size();) {
        std::size_t j = i + 1;
        while (j < sorted.size() && sorted[j] == sorted[i]) {
            ++j;
        }
        if (((j - i) & 1u) != 0u) {
            unique_edges.push_back(sorted[i]);
        }
        i = j;
    }

    TannerGraph g;
    g.num_checks_ = num_checks;
    g.num_vars_   = num_vars;
    g.csr_row_ptr_.assign(num_checks + 1, 0);
    g.csc_col_ptr_.assign(num_vars + 1, 0);

    const std::size_t nnz = unique_edges.size();
    if (nnz >= static_cast<std::size_t>(kInvalidIndex)) {
        throw std::overflow_error("TannerGraph::from_edges: edge count exceeds 32-bit Index range");
    }
    g.csr_col_idx_.resize(nnz);
    for (std::size_t e = 0; e < nnz; ++e) {
        const auto [c, v] = unique_edges[e];
        g.csr_col_idx_[e] = v;
        ++g.csr_row_ptr_[c + 1];
        ++g.csc_col_ptr_[v + 1];
    }

    for (std::size_t c = 0; c < num_checks; ++c) {
        g.csr_row_ptr_[c + 1] += g.csr_row_ptr_[c];
    }
    for (std::size_t v = 0; v < num_vars; ++v) {
        g.csc_col_ptr_[v + 1] += g.csc_col_ptr_[v];
    }

    g.csc_row_idx_.resize(nnz);
    g.csc_to_csr_.resize(nnz);
    std::vector<Index> cursor(g.csc_col_ptr_.begin(), g.csc_col_ptr_.end() - 1);

    for (std::size_t c = 0; c < num_checks; ++c) {
        for (Index e = g.csr_row_ptr_[c]; e < g.csr_row_ptr_[c + 1]; ++e) {
            const Index v   = g.csr_col_idx_[e];
            const Index pos = cursor[v]++;
            g.csc_row_idx_[pos] = static_cast<Index>(c);
            g.csc_to_csr_[pos]  = e;
        }
    }

    if (num_vars <= 65535u) {
        g.csr_col_idx_u16_.resize(nnz);
        for (std::size_t e = 0; e < nnz; ++e) {
            g.csr_col_idx_u16_[e] = static_cast<std::uint16_t>(g.csr_col_idx_[e]);
        }
    }

    return g;
}

void TannerGraph::compute_syndrome(std::span<const Bit> error,
                                   std::span<Bit> syndrome_out) const noexcept {
    if (error.size() < num_vars_ || syndrome_out.size() < num_checks_) return;
    const Index* __restrict row_ptr = csr_row_ptr_.data();
    const Index* __restrict col_idx = csr_col_idx_.data();
    const Bit*   __restrict err     = error.data();
    Bit*         __restrict syn     = syndrome_out.data();

    for (std::size_t c = 0; c < num_checks_; ++c) {
        Bit parity = 0;
        const Index start = row_ptr[c];
        const Index end   = row_ptr[c + 1];
        for (Index e = start; e < end; ++e) {
            parity ^= (err[col_idx[e]] & 1u);
        }
        syn[c] = parity;
    }
}

bool TannerGraph::satisfies_syndrome(std::span<const Bit> candidate,
                                     std::span<const Bit> target_syndrome) const noexcept {
    if (candidate.size() < num_vars_ || target_syndrome.size() < num_checks_) return false;
    const Index* __restrict row_ptr = csr_row_ptr_.data();
    const Index* __restrict col_idx = csr_col_idx_.data();
    const Bit*   __restrict cand    = candidate.data();
    const Bit*   __restrict target  = target_syndrome.data();

    for (std::size_t c = 0; c < num_checks_; ++c) {
        Bit parity = 0;
        const Index start = row_ptr[c];
        const Index end   = row_ptr[c + 1];
        for (Index e = start; e < end; ++e) {
            parity ^= (cand[col_idx[e]] & 1u);
        }
        if (parity != (target[c] & 1u)) {
            return false;
        }
    }
    return true;
}

bool TannerGraph::validate() const noexcept {
    if (csr_row_ptr_.size() != num_checks_ + 1) return false;
    if (csc_col_ptr_.size() != num_vars_ + 1)   return false;
    if (csr_row_ptr_.front() != 0 || csc_col_ptr_.front() != 0) return false;

    const std::size_t nnz = csr_col_idx_.size();
    if (csr_row_ptr_.back() != nnz || csc_col_ptr_.back() != nnz) return false;
    if (csc_row_idx_.size() != nnz || csc_to_csr_.size() != nnz) return false;
    const bool expect_u16 = (num_vars_ <= 65535u);
    if (expect_u16 && csr_col_idx_u16_.size() != nnz) return false;
    if (!expect_u16 && !csr_col_idx_u16_.empty()) return false;

    std::vector<std::uint8_t> seen(nnz, 0);
    for (std::size_t c = 0; c < num_checks_; ++c) {
        if (csr_row_ptr_[c] > csr_row_ptr_[c + 1]) return false;
        for (Index e = csr_row_ptr_[c]; e < csr_row_ptr_[c + 1]; ++e) {
            if (csr_col_idx_[e] >= num_vars_) return false;
            if (expect_u16 && csr_col_idx_u16_[e] != static_cast<std::uint16_t>(csr_col_idx_[e])) return false;
        }
    }
    for (std::size_t v = 0; v < num_vars_; ++v) {
        if (csc_col_ptr_[v] > csc_col_ptr_[v + 1]) return false;
        for (Index k = csc_col_ptr_[v]; k < csc_col_ptr_[v + 1]; ++k) {
            const Index c = csc_row_idx_[k];
            const Index e = csc_to_csr_[k];
            if (c >= num_checks_ || e >= nnz) return false;
            if (seen[e]) return false;
            seen[e] = 1;
            if (csr_col_idx_[e] != v) return false;
            if (e < csr_row_ptr_[c] || e >= csr_row_ptr_[c + 1]) return false;
        }
    }
    return true;
}

} // namespace qldpc

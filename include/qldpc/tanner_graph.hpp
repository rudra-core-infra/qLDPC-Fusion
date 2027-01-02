#pragma once

#include "qldpc/types.hpp"

#include <cstddef>
#include <span>
#include <vector>

namespace qldpc {

// Flat, contiguous CSR (check -> var) and CSC (var -> check) Tanner graph.
// Built once during initialization; read-only and zero-allocation inside decode().
class TannerGraph {
public:
    TannerGraph() = default;

    // Build from row-major binary parity-check matrix (num_checks x num_vars).
    static TannerGraph from_dense(std::size_t num_checks,
                                  std::size_t num_vars,
                                  std::span<const Bit> dense_bits);

    // Build from explicit edge list of (check, var) pairs.
    // Duplicate entries cancel modulo 2 (GF(2) parity-check semantics).
    static TannerGraph from_edges(std::size_t num_checks,
                                  std::size_t num_vars,
                                  const std::vector<std::pair<Index, Index>>& edges);

    std::size_t num_checks() const noexcept { return num_checks_; }
    std::size_t num_vars()   const noexcept { return num_vars_; }
    std::size_t num_edges()  const noexcept { return csr_col_idx_.size(); }

    // CSR (check -> var) flat arrays: edges for check c occupy [csr_row_ptr[c], csr_row_ptr[c+1]).
    std::span<const Index>         csr_row_ptr()     const noexcept { return csr_row_ptr_; }
    std::span<const Index>         csr_col_idx()     const noexcept { return csr_col_idx_; }
    // v8.0.0: Compact uint16_t CSR column indices populated when num_vars() <= 65535 (2x smaller L2 footprint).
    bool                           has_u16_cols()    const noexcept {
        return num_vars_ <= 65535u && csr_col_idx_u16_.size() == csr_col_idx_.size();
    }
    std::span<const std::uint16_t> csr_col_idx_u16() const noexcept { return csr_col_idx_u16_; }

    // CSC (var -> check) flat arrays: edges for var v occupy [csc_col_ptr[v], csc_col_ptr[v+1]).
    // csc_to_csr[k] gives the canonical CSR edge index in O(1).
    std::span<const Index> csc_col_ptr() const noexcept { return csc_col_ptr_; }
    std::span<const Index> csc_row_idx() const noexcept { return csc_row_idx_; }
    std::span<const Index> csc_to_csr()  const noexcept { return csc_to_csr_; }

    Index check_degree(Index c) const noexcept { return csr_row_ptr_[c + 1] - csr_row_ptr_[c]; }
    Index var_degree(Index v)   const noexcept { return csc_col_ptr_[v + 1] - csc_col_ptr_[v]; }

    // Zero-allocation syndrome computation: syndrome_out[c] = (row c dot error) mod 2.
    void compute_syndrome(std::span<const Bit> error,
                          std::span<Bit> syndrome_out) const noexcept;

    // Zero-allocation early-exit check: returns true iff (H * candidate) mod 2 == target_syndrome.
    bool satisfies_syndrome(std::span<const Bit> candidate,
                            std::span<const Bit> target_syndrome) const noexcept;

    // Structural integrity check for CSR/CSC bijection and bounds.
    bool validate() const noexcept;

    // Exact resident byte footprint of flat CSR + CSC arrays (including compact u16 CSR columns if active).
    std::size_t memory_bytes() const noexcept {
        return (csr_row_ptr_.size() + csr_col_idx_.size() +
                csc_col_ptr_.size() + csc_row_idx_.size() + csc_to_csr_.size()) * sizeof(Index) +
               csr_col_idx_u16_.size() * sizeof(std::uint16_t);
    }

private:
    std::size_t                num_checks_ = 0;
    std::size_t                num_vars_   = 0;

    std::vector<Index>         csr_row_ptr_;
    std::vector<Index>         csr_col_idx_;
    std::vector<std::uint16_t> csr_col_idx_u16_;

    std::vector<Index>         csc_col_ptr_;
    std::vector<Index>         csc_row_idx_;
    std::vector<Index>         csc_to_csr_;
};

} // namespace qldpc

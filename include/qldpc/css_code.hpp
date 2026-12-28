#pragma once

#include "qldpc/tanner_graph.hpp"
#include "qldpc/types.hpp"

#include <cstddef>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace qldpc {

// Row-major binary matrix helper used for loading and CSS orthogonality checks.
struct BinaryMatrix {
    std::size_t      rows = 0;
    std::size_t      cols = 0;
    std::vector<Bit> data;

    Bit at(std::size_t r, std::size_t c) const noexcept { return data[r * cols + c]; }
    Bit& at(std::size_t r, std::size_t c) noexcept { return data[r * cols + c]; }

    // Load dense ASCII/CSV matrix (accepts spaces, commas, semicolons, tabs, or contiguous 0/1 strings).
    // Lines starting with '#' or blank lines are ignored.
    static BinaryMatrix load_ascii_csv(const std::string& filepath);
    static BinaryMatrix parse_ascii_csv(std::string_view text, std::string_view source_name = "<memory>");

    // Save matrix as clean CSV file.
    void save_csv(const std::string& filepath) const;

    // Returns true iff A * B^T == 0 mod 2.
    static bool orthogonal_mod2(const BinaryMatrix& a, const BinaryMatrix& b) noexcept;

    // Convert to flat CSR+CSC Tanner graph.
    TannerGraph to_tanner_graph() const { return TannerGraph::from_dense(rows, cols, data); }
};

struct CSSCode {
    std::string  name;
    std::size_t  num_qubits   = 0;
    std::size_t  num_logicals = 0;

    TannerGraph  hx;   // Detects Z errors (sx = Hx * e_z mod 2)
    TannerGraph  hz;   // Detects X errors (sz = Hz * e_x mod 2)
    BinaryMatrix lx;   // Logical X operators (k x n)
    BinaryMatrix lz;   // Logical Z operators (k x n)

    // Keep dense copies only for optional verification/inspection (not touched in decode()).
    BinaryMatrix hx_dense;
    BinaryMatrix hz_dense;

    // Verifies CSS constraints:
    //   1. CSR/CSC structural validity on hx and hz
    //   2. Hx * Hz^T == 0 (mod 2)
    //   3. Lx * Hz^T == 0 (mod 2) and Lz * Hx^T == 0 (mod 2)
    //   4. Lx * Lz^T == I_k (mod 2)
    bool verify_css_invariants(std::string* reason = nullptr) const;

    // Returns true if residual error (mod 2) flips any logical operator measured by `logicals`.
    // For X-type residual error, pass `lz`; for Z-type residual error, pass `lx`.
    static bool has_logical_error(std::span<const Bit> residual,
                                  const BinaryMatrix& anticommuting_logicals) noexcept;

    // Load a CSS code from 4 ASCII/CSV files (Hx, Hz, Lx, Lz).
    static CSSCode load_from_files(const std::string& name,
                                   const std::string& hx_path,
                                   const std::string& hz_path,
                                   const std::string& lx_path,
                                   const std::string& lz_path);

    // Built-in verified CSS codes:
    //   - [[7,1,3]] Steane code
    //   - [[9,1,3]] rotated surface code (d=3)
    //   - [[25,1,5]] rotated surface code (d=5)
    //   - [[72,12,6]] IBM Bivariate-Bicycle code (l=6, m=6, A=x^3+y+y^2, B=y^3+x+x^2)
    //   - [[144,12,12]] IBM Gross code (l=12, m=6, A=x^3+y+y^2, B=y^3+x+x^2)
    static CSSCode make_steane_7_1_3();
    static CSSCode make_rotated_surface(int d);
    static CSSCode make_bivariate_bicycle(
        const std::string& name,
        int l,
        int m,
        const std::vector<std::pair<int, int>>& a_terms,
        const std::vector<std::pair<int, int>>& b_terms);
    static CSSCode make_bb_72_12_6();
    static CSSCode make_bb_144_12_12();
};

} // namespace qldpc

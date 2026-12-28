#include "qldpc/css_code.hpp"
#include "qldpc/gf2.hpp"

#include <cctype>
#include <fstream>
#include <sstream>
#include <stdexcept>

namespace qldpc {

BinaryMatrix BinaryMatrix::parse_ascii_csv(std::string_view text, std::string_view source_name) {
    BinaryMatrix mat;
    std::size_t expected_cols = 0;

    std::size_t pos = 0;
    std::size_t line_no = 0;
    while (pos < text.size()) {
        std::size_t end = text.find('\n', pos);
        if (end == std::string_view::npos) {
            end = text.size();
        }
        std::string_view line = text.substr(pos, end - pos);
        pos = (end < text.size()) ? end + 1 : end;
        ++line_no;

        // Trim leading whitespace and ignore comments/blank lines.
        std::size_t i = 0;
        while (i < line.size() && std::isspace(static_cast<unsigned char>(line[i]))) ++i;
        if (i == line.size() || line[i] == '#') continue;

        std::vector<Bit> row;
        while (i < line.size()) {
            const char ch = line[i];
            if (ch == '0' || ch == '1') {
                row.push_back(static_cast<Bit>(ch - '0'));
                ++i;
            } else if (ch == ',' || ch == ';' || std::isspace(static_cast<unsigned char>(ch))) {
                ++i;
            } else if (ch == '#') {
                break;
            } else {
                std::ostringstream oss;
                oss << source_name << ":" << line_no << ": invalid character '" << ch
                    << "' in binary ASCII/CSV matrix";
                throw std::runtime_error(oss.str());
            }
        }

        if (row.empty()) continue;

        if (expected_cols == 0) {
            expected_cols = row.size();
        } else if (row.size() != expected_cols) {
            std::ostringstream oss;
            oss << source_name << ":" << line_no << ": ragged row (expected "
                << expected_cols << " cols, got " << row.size() << ")";
            throw std::runtime_error(oss.str());
        }

        mat.data.insert(mat.data.end(), row.begin(), row.end());
        ++mat.rows;
    }

    if (mat.rows == 0 || expected_cols == 0) {
        std::ostringstream oss;
        oss << source_name << ": matrix is empty";
        throw std::runtime_error(oss.str());
    }
    mat.cols = expected_cols;
    return mat;
}

BinaryMatrix BinaryMatrix::load_ascii_csv(const std::string& filepath) {
    std::ifstream ifs(filepath);
    if (!ifs.is_open()) {
        throw std::runtime_error("Failed to open matrix file: " + filepath);
    }
    std::ostringstream oss;
    oss << ifs.rdbuf();
    return parse_ascii_csv(oss.str(), filepath);
}

void BinaryMatrix::save_csv(const std::string& filepath) const {
    std::ofstream ofs(filepath);
    if (!ofs.is_open()) {
        throw std::runtime_error("Failed to open output CSV file: " + filepath);
    }
    for (std::size_t r = 0; r < rows; ++r) {
        for (std::size_t c = 0; c < cols; ++c) {
            if (c > 0) ofs << ',';
            ofs << static_cast<unsigned>(at(r, c) & 1u);
        }
        ofs << '\n';
    }
}

bool BinaryMatrix::orthogonal_mod2(const BinaryMatrix& a, const BinaryMatrix& b) noexcept {
    if (a.cols != b.cols) return false;
    for (std::size_t i = 0; i < a.rows; ++i) {
        for (std::size_t j = 0; j < b.rows; ++j) {
            Bit parity = 0;
            for (std::size_t c = 0; c < a.cols; ++c) {
                parity ^= static_cast<Bit>((a.at(i, c) & b.at(j, c)) & 1u);
            }
            if (parity != 0) return false;
        }
    }
    return true;
}

bool CSSCode::verify_css_invariants(std::string* reason) const {
    auto fail = [&](std::string msg) {
        if (reason) *reason = std::move(msg);
        return false;
    };

    if (!hx.validate()) return fail("Hx TannerGraph CSR/CSC validation failed");
    if (!hz.validate()) return fail("Hz TannerGraph CSR/CSC validation failed");
    if (hx.num_vars() != num_qubits || hz.num_vars() != num_qubits) {
        return fail("Hx/Hz column count does not match num_qubits");
    }
    if (lx.cols != num_qubits || lz.cols != num_qubits) {
        return fail("Lx/Lz column count does not match num_qubits");
    }
    if (lx.rows != num_logicals || lz.rows != num_logicals) {
        return fail("Lx/Lz row count does not match num_logicals");
    }
    if (!BinaryMatrix::orthogonal_mod2(hx_dense, hz_dense)) {
        return fail("CSS commutation violated: Hx * Hz^T != 0 (mod 2)");
    }
    if (!BinaryMatrix::orthogonal_mod2(lx, hz_dense)) {
        return fail("Logical X does not commute with Hz: Lx * Hz^T != 0 (mod 2)");
    }
    if (!BinaryMatrix::orthogonal_mod2(lz, hx_dense)) {
        return fail("Logical Z does not commute with Hx: Lz * Hx^T != 0 (mod 2)");
    }
    for (std::size_t i = 0; i < num_logicals; ++i) {
        for (std::size_t j = 0; j < num_logicals; ++j) {
            Bit parity = 0;
            for (std::size_t c = 0; c < num_qubits; ++c) {
                parity ^= static_cast<Bit>((lx.at(i, c) & lz.at(j, c)) & 1u);
            }
            const Bit expected = (i == j) ? 1u : 0u;
            if (parity != expected) {
                return fail("Logical symplectic pair check failed: Lx * Lz^T != I_k (mod 2)");
            }
        }
    }
    return true;
}

bool CSSCode::has_logical_error(std::span<const Bit> residual,
                                const BinaryMatrix& anticommuting_logicals) noexcept {
    if (residual.size() < anticommuting_logicals.cols) return false;
    for (std::size_t r = 0; r < anticommuting_logicals.rows; ++r) {
        Bit parity = 0;
        const std::size_t off = r * anticommuting_logicals.cols;
        for (std::size_t c = 0; c < anticommuting_logicals.cols; ++c) {
            parity ^= static_cast<Bit>((residual[c] & anticommuting_logicals.data[off + c]) & 1u);
        }
        if (parity != 0) return true;
    }
    return false;
}

CSSCode CSSCode::load_from_files(const std::string& name,
                                 const std::string& hx_path,
                                 const std::string& hz_path,
                                 const std::string& lx_path,
                                 const std::string& lz_path) {
    CSSCode code;
    code.name     = name;
    code.hx_dense = BinaryMatrix::load_ascii_csv(hx_path);
    code.hz_dense = BinaryMatrix::load_ascii_csv(hz_path);
    code.lx       = BinaryMatrix::load_ascii_csv(lx_path);
    code.lz       = BinaryMatrix::load_ascii_csv(lz_path);

    code.num_qubits   = code.hx_dense.cols;
    code.num_logicals = code.lx.rows;
    code.hx           = code.hx_dense.to_tanner_graph();
    code.hz           = code.hz_dense.to_tanner_graph();

    std::string err;
    if (!code.verify_css_invariants(&err)) {
        throw std::runtime_error("Loaded CSS code '" + name + "' failed validation: " + err);
    }
    return code;
}

CSSCode CSSCode::make_steane_7_1_3() {
    // Classic [[7,1,3]] Steane CSS code built from the [7,4,3] Hamming code.
    constexpr std::string_view kH =
        "1,0,1,0,1,0,1\n"
        "0,1,1,0,0,1,1\n"
        "0,0,0,1,1,1,1\n";
    constexpr std::string_view kL =
        "1,1,1,1,1,1,1\n";

    CSSCode code;
    code.name         = "Steane_[[7,1,3]]";
    code.hx_dense     = BinaryMatrix::parse_ascii_csv(kH, "steane_hx");
    code.hz_dense     = BinaryMatrix::parse_ascii_csv(kH, "steane_hz");
    code.lx           = BinaryMatrix::parse_ascii_csv(kL, "steane_lx");
    code.lz           = BinaryMatrix::parse_ascii_csv(kL, "steane_lz");
    code.num_qubits   = 7;
    code.num_logicals = 1;
    code.hx           = code.hx_dense.to_tanner_graph();
    code.hz           = code.hz_dense.to_tanner_graph();
    return code;
}

CSSCode CSSCode::make_rotated_surface(int d) {
    if (d < 3 || (d % 2) == 0) {
        throw std::invalid_argument("Rotated surface code distance d must be odd and >= 3");
    }

    const std::size_t n = static_cast<std::size_t>(d * d);
    auto qid = [d](int r, int c) -> std::size_t {
        return static_cast<std::size_t>(r * d + c);
    };

    std::vector<std::vector<std::size_t>> x_checks;
    std::vector<std::vector<std::size_t>> z_checks;

    // Bulk plaquettes: (r, c) spans corners (r,c), (r,c+1), (r+1,c), (r+1,c+1)
    for (int r = 0; r < d - 1; ++r) {
        for (int c = 0; c < d - 1; ++c) {
            std::vector<std::size_t> support = {
                qid(r, c), qid(r, c + 1), qid(r + 1, c), qid(r + 1, c + 1)
            };
            if (((r + c) & 1) == 0) {
                z_checks.push_back(std::move(support));
            } else {
                x_checks.push_back(std::move(support));
            }
        }
    }

    // Weight-2 boundary stabilizers matching the checkerboard orientation:
    // Top boundary (r = -1): Z checks on odd columns (c = 1, 3, ..., d-2)
    for (int c = 1; c < d - 1; c += 2) {
        z_checks.push_back({qid(0, c), qid(0, c + 1)});
    }
    // Bottom boundary (r = d-1): Z checks on even columns (c = 0, 2, ..., d-3)
    for (int c = 0; c < d - 1; c += 2) {
        z_checks.push_back({qid(d - 1, c), qid(d - 1, c + 1)});
    }
    // Left boundary (c = -1): X checks on even rows (r = 0, 2, ..., d-3)
    for (int r = 0; r < d - 1; r += 2) {
        x_checks.push_back({qid(r, 0), qid(r + 1, 0)});
    }
    // Right boundary (c = d-1): X checks on odd rows (r = 1, 3, ..., d-2)
    for (int r = 1; r < d - 1; r += 2) {
        x_checks.push_back({qid(r, d - 1), qid(r + 1, d - 1)});
    }

    auto build_mat = [n](const std::vector<std::vector<std::size_t>>& checks) {
        BinaryMatrix m;
        m.rows = checks.size();
        m.cols = n;
        m.data.assign(m.rows * n, 0);
        for (std::size_t r = 0; r < m.rows; ++r) {
            for (std::size_t q : checks[r]) {
                m.at(r, q) = 1;
            }
        }
        return m;
    };

    CSSCode code;
    code.name         = "RotatedSurface_[[" + std::to_string(n) + ",1," + std::to_string(d) + "]]";
    code.num_qubits   = n;
    code.num_logicals = 1;
    code.hx_dense     = build_mat(x_checks);
    code.hz_dense     = build_mat(z_checks);
    code.hx           = code.hx_dense.to_tanner_graph();
    code.hz           = code.hz_dense.to_tanner_graph();

    // Logical X along top row (commutes with all Z checks, anticommutes with left-col Lz at (0,0)).
    code.lx.rows = 1;
    code.lx.cols = n;
    code.lx.data.assign(n, 0);
    for (int c = 0; c < d; ++c) code.lx.at(0, qid(0, c)) = 1;

    // Logical Z along left column (commutes with all X checks, anticommutes with top-row Lx at (0,0)).
    code.lz.rows = 1;
    code.lz.cols = n;
    code.lz.data.assign(n, 0);
    for (int r = 0; r < d; ++r) code.lz.at(0, qid(r, 0)) = 1;

    std::string err;
    if (!code.verify_css_invariants(&err)) {
        throw std::logic_error("Internal error generating rotated surface code: " + err);
    }
    return code;
}

CSSCode CSSCode::make_bivariate_bicycle(
    const std::string& name,
    int l,
    int m,
    const std::vector<std::pair<int, int>>& a_terms,
    const std::vector<std::pair<int, int>>& b_terms) {
    if (l <= 0 || m <= 0) {
        throw std::invalid_argument("BB code dimensions l and m must be positive");
    }

    const std::size_t lm = static_cast<std::size_t>(l * m);
    const std::size_t n  = 2 * lm;

    auto mod_pos = [](int x, int mod) noexcept -> int {
        const int r = x % mod;
        return (r < 0) ? (r + mod) : r;
    };
    auto idx = [m, mod_pos, l](int i, int j) noexcept -> std::size_t {
        return static_cast<std::size_t>(mod_pos(i, l) * m + mod_pos(j, m));
    };

    // Place polynomial matrix M = sum_{(a,b)} x^a y^b (or M^T when transpose=true)
    // into block column offset `col_offset` of `mat`.
    auto add_poly_block = [&](BinaryMatrix& mat,
                              const std::vector<std::pair<int, int>>& terms,
                              std::size_t col_offset,
                              bool transpose) {
        for (int i = 0; i < l; ++i) {
            for (int j = 0; j < m; ++j) {
                const std::size_t row = idx(i, j);
                for (const auto& [a, b] : terms) {
                    const std::size_t col = transpose
                        ? col_offset + idx(i - a, j - b)
                        : col_offset + idx(i + a, j + b);
                    mat.at(row, col) ^= 1u;
                }
            }
        }
    };

    CSSCode code;
    code.name       = name;
    code.num_qubits = n;

    code.hx_dense.rows = lm;
    code.hx_dense.cols = n;
    code.hx_dense.data.assign(lm * n, 0);

    code.hz_dense.rows = lm;
    code.hz_dense.cols = n;
    code.hz_dense.data.assign(lm * n, 0);

    // Hx = [A | B],  Hz = [B^T | A^T]
    add_poly_block(code.hx_dense, a_terms, 0,  /*transpose=*/false);
    add_poly_block(code.hx_dense, b_terms, lm, /*transpose=*/false);
    add_poly_block(code.hz_dense, b_terms, 0,  /*transpose=*/true);
    add_poly_block(code.hz_dense, a_terms, lm, /*transpose=*/true);

    // Compute exact canonical symplectic logical operators (Lx, Lz) over GF(2).
    gf2::compute_css_logicals(code.hx_dense, code.hz_dense, code.lx, code.lz);
    code.num_logicals = code.lx.rows;

    code.hx = code.hx_dense.to_tanner_graph();
    code.hz = code.hz_dense.to_tanner_graph();

    std::string err;
    if (!code.verify_css_invariants(&err)) {
        throw std::logic_error("Internal error generating BB code '" + name + "': " + err);
    }
    return code;
}

CSSCode CSSCode::make_bb_72_12_6() {
    // IBM BB [[72,12,6]]: l=6, m=6, A = x^3 + y + y^2, B = y^3 + x + x^2
    return make_bivariate_bicycle(
        "BB_[[72,12,6]]",
        6, 6,
        {{3, 0}, {0, 1}, {0, 2}},
        {{0, 3}, {1, 0}, {2, 0}});
}

CSSCode CSSCode::make_bb_144_12_12() {
    // IBM Gross code [[144,12,12]]: l=12, m=6, A = x^3 + y + y^2, B = y^3 + x + x^2
    return make_bivariate_bicycle(
        "BB_[[144,12,12]]",
        12, 6,
        {{3, 0}, {0, 1}, {0, 2}},
        {{0, 3}, {1, 0}, {2, 0}});
}

} // namespace qldpc

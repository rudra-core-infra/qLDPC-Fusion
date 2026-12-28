#include "qldpc/gf2.hpp"

#include "qldpc/css_code.hpp"

#include <algorithm>
#include <stdexcept>
#include <utility>

namespace qldpc::gf2 {

namespace {

struct BitRows {
    std::size_t rows  = 0;
    std::size_t cols  = 0;
    std::size_t words = 0;
    std::vector<std::uint64_t> data;

    BitRows(std::size_t r, std::size_t c)
        : rows(r), cols(c), words((c + 63) / 64), data(r * ((c + 63) / 64), 0ULL) {}

    bool get(std::size_t r, std::size_t c) const noexcept {
        return ((data[r * words + (c >> 6)] >> (c & 63)) & 1ULL) != 0ULL;
    }

    void set(std::size_t r, std::size_t c) noexcept {
        data[r * words + (c >> 6)] |= (1ULL << (c & 63));
    }

    void xor_row(std::size_t dst, std::size_t src) noexcept {
        std::uint64_t* __restrict d = &data[dst * words];
        const std::uint64_t* __restrict s = &data[src * words];
        for (std::size_t w = 0; w < words; ++w) {
            d[w] ^= s[w];
        }
    }

    void swap_rows(std::size_t a, std::size_t b) noexcept {
        if (a == b) return;
        std::uint64_t* ra = &data[a * words];
        std::uint64_t* rb = &data[b * words];
        for (std::size_t w = 0; w < words; ++w) {
            std::swap(ra[w], rb[w]);
        }
    }

    static BitRows from_matrix(const BinaryMatrix& m) {
        BitRows br(m.rows, m.cols);
        for (std::size_t r = 0; r < m.rows; ++r) {
            for (std::size_t c = 0; c < m.cols; ++c) {
                if (m.at(r, c) & 1u) br.set(r, c);
            }
        }
        return br;
    }

    BinaryMatrix to_matrix() const {
        BinaryMatrix m;
        m.rows = rows;
        m.cols = cols;
        m.data.assign(rows * cols, 0);
        for (std::size_t r = 0; r < rows; ++r) {
            for (std::size_t c = 0; c < cols; ++c) {
                m.at(r, c) = get(r, c) ? 1u : 0u;
            }
        }
        return m;
    }
};

// Reduce matrix to RREF and return pivot column indices.
std::vector<std::size_t> rref(BitRows& m) {
    std::vector<std::size_t> pivots;
    std::size_t r = 0;
    for (std::size_t c = 0; c < m.cols && r < m.rows; ++c) {
        std::size_t piv = m.rows;
        for (std::size_t i = r; i < m.rows; ++i) {
            if (m.get(i, c)) {
                piv = i;
                break;
            }
        }
        if (piv == m.rows) continue;
        m.swap_rows(r, piv);
        for (std::size_t i = 0; i < m.rows; ++i) {
            if (i != r && m.get(i, c)) {
                m.xor_row(i, r);
            }
        }
        pivots.push_back(c);
        ++r;
    }
    return pivots;
}

// Extract vectors from `candidates` that are linearly independent modulo `span_basis`.
BinaryMatrix quotient_basis(const BinaryMatrix& candidates, const BinaryMatrix& span_basis) {
    const std::size_t n = candidates.cols;
    BitRows basis = BitRows::from_matrix(span_basis);
    std::vector<std::size_t> pivot_cols;
    std::vector<std::size_t> pivot_rows;

    // Echelonize existing stabilizer basis first.
    const std::size_t r_stab = basis.rows;
    std::size_t r = 0;
    for (std::size_t c = 0; c < n && r < r_stab; ++c) {
        std::size_t piv = r_stab;
        for (std::size_t i = r; i < r_stab; ++i) {
            if (basis.get(i, c)) {
                piv = i;
                break;
            }
        }
        if (piv == r_stab) continue;
        basis.swap_rows(r, piv);
        for (std::size_t i = r + 1; i < r_stab; ++i) {
            if (basis.get(i, c)) basis.xor_row(i, r);
        }
        pivot_cols.push_back(c);
        pivot_rows.push_back(r);
        ++r;
    }

    // Track extended echelon table of (stabilizers + selected logicals).
    const std::size_t words = (n + 63) / 64;
    struct PivotRow {
        std::size_t col;
        std::vector<std::uint64_t> bits;
    };
    std::vector<PivotRow> pivs;
    pivs.reserve(n);
    for (std::size_t i = 0; i < pivot_cols.size(); ++i) {
        PivotRow pr;
        pr.col = pivot_cols[i];
        const std::uint64_t* src = &basis.data[pivot_rows[i] * words];
        pr.bits.assign(src, src + words);
        pivs.push_back(std::move(pr));
    }

    BinaryMatrix out;
    out.cols = n;

    std::vector<std::uint64_t> work(words, 0ULL);
    for (std::size_t idx = 0; idx < candidates.rows; ++idx) {
        std::fill(work.begin(), work.end(), 0ULL);
        for (std::size_t c = 0; c < n; ++c) {
            if (candidates.at(idx, c) & 1u) {
                work[c >> 6] |= (1ULL << (c & 63));
            }
        }
        for (const auto& pr : pivs) {
            if ((work[pr.col >> 6] >> (pr.col & 63)) & 1ULL) {
                for (std::size_t w = 0; w < words; ++w) work[w] ^= pr.bits[w];
            }
        }
        // Find first non-zero bit in reduced vector.
        std::size_t lead = n;
        for (std::size_t c = 0; c < n; ++c) {
            if ((work[c >> 6] >> (c & 63)) & 1ULL) {
                lead = c;
                break;
            }
        }
        if (lead == n) continue; // In span already.

        // Independent logical generator found. Keep original clean row from candidates.
        for (std::size_t c = 0; c < n; ++c) {
            out.data.push_back(candidates.at(idx, c) & 1u);
        }
        ++out.rows;

        PivotRow pr;
        pr.col = lead;
        pr.bits = work;
        pivs.push_back(std::move(pr));
    }

    return out;
}

} // namespace

std::size_t rank(const BinaryMatrix& m) {
    BitRows br = BitRows::from_matrix(m);
    return rref(br).size();
}

BinaryMatrix nullspace(const BinaryMatrix& h) {
    const std::size_t n = h.cols;
    BitRows br = BitRows::from_matrix(h);
    const std::vector<std::size_t> pivots = rref(br);

    std::vector<std::uint8_t> is_pivot(n, 0);
    for (std::size_t p : pivots) is_pivot[p] = 1;

    std::vector<std::size_t> free_cols;
    for (std::size_t c = 0; c < n; ++c) {
        if (!is_pivot[c]) free_cols.push_back(c);
    }

    BinaryMatrix ns;
    ns.rows = free_cols.size();
    ns.cols = n;
    ns.data.assign(ns.rows * n, 0);

    for (std::size_t i = 0; i < free_cols.size(); ++i) {
        const std::size_t fc = free_cols[i];
        ns.at(i, fc) = 1;
        for (std::size_t pr = 0; pr < pivots.size(); ++pr) {
            if (br.get(pr, fc)) {
                ns.at(i, pivots[pr]) = 1;
            }
        }
    }
    return ns;
}

bool invert_square(const BinaryMatrix& mat, BinaryMatrix& inv_out) {
    if (mat.rows != mat.cols) return false;
    const std::size_t k = mat.rows;
    BitRows aug(k, 2 * k);
    for (std::size_t r = 0; r < k; ++r) {
        for (std::size_t c = 0; c < k; ++c) {
            if (mat.at(r, c) & 1u) aug.set(r, c);
        }
        aug.set(r, k + r);
    }

    for (std::size_t c = 0; c < k; ++c) {
        std::size_t piv = k;
        for (std::size_t r = c; r < k; ++r) {
            if (aug.get(r, c)) {
                piv = r;
                break;
            }
        }
        if (piv == k) return false;
        aug.swap_rows(c, piv);
        for (std::size_t r = 0; r < k; ++r) {
            if (r != c && aug.get(r, c)) aug.xor_row(r, c);
        }
    }

    inv_out.rows = k;
    inv_out.cols = k;
    inv_out.data.assign(k * k, 0);
    for (std::size_t r = 0; r < k; ++r) {
        for (std::size_t c = 0; c < k; ++c) {
            inv_out.at(r, c) = aug.get(r, k + c) ? 1u : 0u;
        }
    }
    return true;
}

BinaryMatrix mul_transpose(const BinaryMatrix& a, const BinaryMatrix& b) {
    if (a.cols != b.cols) {
        throw std::invalid_argument("gf2::mul_transpose: column mismatch");
    }
    BinaryMatrix c;
    c.rows = a.rows;
    c.cols = b.rows;
    c.data.assign(c.rows * c.cols, 0);
    for (std::size_t i = 0; i < a.rows; ++i) {
        for (std::size_t j = 0; j < b.rows; ++j) {
            Bit p = 0;
            for (std::size_t k = 0; k < a.cols; ++k) {
                p ^= static_cast<Bit>((a.at(i, k) & b.at(j, k)) & 1u);
            }
            c.at(i, j) = p;
        }
    }
    return c;
}

BinaryMatrix mul(const BinaryMatrix& a, const BinaryMatrix& b) {
    if (a.cols != b.rows) {
        throw std::invalid_argument("gf2::mul: inner dimension mismatch");
    }
    BinaryMatrix c;
    c.rows = a.rows;
    c.cols = b.cols;
    c.data.assign(c.rows * c.cols, 0);
    for (std::size_t i = 0; i < a.rows; ++i) {
        for (std::size_t k = 0; k < a.cols; ++k) {
            if (!(a.at(i, k) & 1u)) continue;
            for (std::size_t j = 0; j < b.cols; ++j) {
                c.at(i, j) ^= static_cast<Bit>(b.at(k, j) & 1u);
            }
        }
    }
    return c;
}

void compute_css_logicals(const BinaryMatrix& hx,
                          const BinaryMatrix& hz,
                          BinaryMatrix& lx_out,
                          BinaryMatrix& lz_out) {
    const BinaryMatrix ker_hz = nullspace(hz);
    const BinaryMatrix ker_hx = nullspace(hx);

    const BinaryMatrix lx0 = quotient_basis(ker_hz, hx);
    const BinaryMatrix lz0 = quotient_basis(ker_hx, hz);

    if (lx0.rows != lz0.rows || lx0.rows == 0) {
        throw std::logic_error("gf2::compute_css_logicals: mismatched logical dimension k");
    }

    // Pairing matrix M = lx0 * lz0^T is invertible over F2.
    // Set lz_out = (M^-1)^T * lz0 so that lx_out * lz_out^T = M * M^-1 = I_k.
    const BinaryMatrix m = mul_transpose(lx0, lz0);
    BinaryMatrix m_inv;
    if (!invert_square(m, m_inv)) {
        throw std::logic_error("gf2::compute_css_logicals: symplectic pairing matrix is singular");
    }
    BinaryMatrix m_inv_t;
    m_inv_t.rows = m_inv.cols;
    m_inv_t.cols = m_inv.rows;
    m_inv_t.data.assign(m_inv_t.rows * m_inv_t.cols, 0);
    for (std::size_t r = 0; r < m_inv.rows; ++r) {
        for (std::size_t c = 0; c < m_inv.cols; ++c) {
            m_inv_t.at(c, r) = m_inv.at(r, c);
        }
    }

    lx_out = lx0;
    lz_out = mul(m_inv_t, lz0);
}

} // namespace qldpc::gf2

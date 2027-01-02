#if defined(QLDPC_RUNTIME_DISPATCH)

#include "qldpc/simd_dispatch_internal.hpp"

#include <cstddef>
#include <cstdint>

namespace qldpc::simd::detail {

void gf2_xor_words_scalar(std::uint64_t* __restrict dst,
                          const std::uint64_t* __restrict src,
                          std::size_t n_words) noexcept {
    for (std::size_t w = 0u; w < n_words; ++w) {
        dst[w] ^= src[w];
    }
}

void clamp_f32_scalar(float* __restrict dst,
                      const float* __restrict src,
                      std::size_t count,
                      float limit) noexcept {
    for (std::size_t i = 0u; i < count; ++i) {
        const float x = src[i];
        dst[i] = (x > limit) ? limit : ((x < -limit) ? -limit : x);
    }
}

void blend_prior_f32_scalar(float* __restrict eff_out,
                            const float* __restrict prior,
                            const float* __restrict prev_post,
                            const float* __restrict gamma,
                            std::size_t count,
                            float clip) noexcept {
    for (std::size_t i = 0u; i < count; ++i) {
        const float g = gamma[i];
        const float x = (1.0f - g) * prior[i] + g * prev_post[i];
        eff_out[i] = (x > clip) ? clip : ((x < -clip) ? -clip : x);
    }
}

void min12_sign_f32_scalar(const float* __restrict q,
                           std::size_t deg,
                           float clip,
                           int& prod_sign_io,
                           float& min1_out,
                           float& min2_out,
                           std::size_t& min1_off_out) noexcept {
    float min1 = clip;
    float min2 = clip;
    std::size_t min1_off = 0u;
    int sign = prod_sign_io;

    for (std::size_t d = 0u; d < deg; ++d) {
        const float qv = q[d];
        if (qv < 0.0f) sign = -sign;
        const float mag = (qv < 0.0f) ? -qv : qv;
        if (mag < min1) {
            min2 = min1;
            min1 = mag;
            min1_off = d;
        } else if (mag < min2) {
            min2 = mag;
        }
    }
    prod_sign_io = sign;
    min1_out     = min1;
    min2_out     = min2;
    min1_off_out = min1_off;
}

void c2v_write_f32_scalar(float* __restrict r,
                          const float* __restrict q,
                          std::size_t deg,
                          int prod_sign,
                          float scaled_min1,
                          float scaled_min2,
                          std::size_t min1_off) noexcept {
    const float base_val = (prod_sign < 0) ? -scaled_min1 : scaled_min1;
    for (std::size_t d = 0u; d < deg; ++d) {
        r[d] = (q[d] < 0.0f) ? -base_val : base_val;
    }
    if (min1_off < deg) {
        const int sign_m = (q[min1_off] < 0.0f) ? -prod_sign : prod_sign;
        r[min1_off] = (sign_m < 0) ? -scaled_min2 : scaled_min2;
    }
}

namespace {

inline float fast_clip_s(float x, float limit) noexcept {
    return (x > limit) ? limit : ((x < -limit) ? -limit : x);
}

inline void update_parity_on_flip(std::uint32_t v,
                                  const std::uint32_t* __restrict csc_ptr,
                                  const std::uint32_t* __restrict csc_row,
                                  std::uint8_t* __restrict check_parity,
                                  std::uint32_t& unsat_checks_io) noexcept {
    const std::uint32_t ck0 = csc_ptr[v];
    const std::uint32_t ck1 = csc_ptr[v + 1u];
    for (std::uint32_t ck = ck0; ck < ck1; ++ck) {
        const std::uint32_t cc = csc_row[ck];
        const std::uint8_t np = static_cast<std::uint8_t>(check_parity[cc] ^ 1u);
        check_parity[cc] = np;
        if (np) {
            ++unsat_checks_io;
        } else {
            --unsat_checks_io;
        }
    }
}

template <typename ColIdx>
inline std::uint32_t layered_check_iter_impl_scalar(
    std::size_t m,
    const std::uint32_t* __restrict row_ptr,
    const ColIdx*        __restrict col_idx,
    const std::uint8_t*  __restrict syn,
    const std::uint32_t* __restrict csc_ptr,
    const std::uint32_t* __restrict csc_row,
    float*               __restrict r,
    float*               __restrict q_scratch,
    float*               __restrict post,
    std::uint8_t*        __restrict hard,
    std::uint32_t*       __restrict osc,
    std::uint8_t*        __restrict check_parity,
    std::uint32_t&       unsat_checks_io,
    float                alpha,
    float                clip,
    bool                 track_osc) noexcept {
    std::uint32_t flips_iter = 0u;
    for (std::size_t c = 0u; c < m; ++c) {
        const std::uint32_t start = row_ptr[c];
        const std::uint32_t end   = row_ptr[c + 1u];
        const std::uint32_t deg   = end - start;
        if (deg == 0u) continue;

        if (deg == 1u) {
            const std::uint32_t v = static_cast<std::uint32_t>(col_idx[start]);
            const float qv = fast_clip_s(post[v] - r[start], clip);
            const float rn = (syn[c] & 1u) ? -clip : clip;
            const float pn = fast_clip_s(qv + rn, clip);
            r[start] = rn;
            post[v]  = pn;
            const std::uint8_t h_new = (pn < 0.0f) ? 1u : 0u;
            if (h_new != hard[v]) {
                hard[v] = h_new;
                ++flips_iter;
                if (track_osc) ++osc[v];
                if (check_parity) update_parity_on_flip(v, csc_ptr, csc_row, check_parity, unsat_checks_io);
            }
            continue;
        }

        int prod_sign = (syn[c] & 1u) ? -1 : 1;
        float min1 = clip;
        float min2 = clip;
        std::uint32_t min1_off = 0u;
        for (std::uint32_t d = 0u; d < deg; ++d) {
            const std::uint32_t e = start + d;
            const float qv = fast_clip_s(post[col_idx[e]] - r[e], clip);
            q_scratch[d] = qv;
            if (qv < 0.0f) prod_sign = -prod_sign;
            const float mag = (qv < 0.0f) ? -qv : qv;
            if (mag < min1) {
                min2 = min1;
                min1 = mag;
                min1_off = d;
            } else if (mag < min2) {
                min2 = mag;
            }
        }

        const float scaled_min1 = fast_clip_s(alpha * min1, clip);
        const float scaled_min2 = fast_clip_s(alpha * min2, clip);
        const float base_val = (prod_sign < 0) ? -scaled_min1 : scaled_min1;
        const float m2_val   = (prod_sign < 0) ? -scaled_min2 : scaled_min2;

        for (std::uint32_t d = 0u; d < deg; ++d) {
            const std::uint32_t e = start + d;
            const std::uint32_t v = static_cast<std::uint32_t>(col_idx[e]);
            const float qv = q_scratch[d];
            const float mag_signed = (d == min1_off) ? m2_val : base_val;
            const float rn = (qv < 0.0f) ? -mag_signed : mag_signed;
            const float pn = fast_clip_s(qv + rn, clip);
            r[e]    = rn;
            post[v] = pn;

            const std::uint8_t h_new = (pn < 0.0f) ? 1u : 0u;
            if (h_new != hard[v]) {
                hard[v] = h_new;
                ++flips_iter;
                if (track_osc) ++osc[v];
                if (check_parity) update_parity_on_flip(v, csc_ptr, csc_row, check_parity, unsat_checks_io);
            }
        }
    }
    return flips_iter;
}

template <typename ColIdx>
inline std::uint32_t flooding_c2v_scatter_impl_scalar(
    std::size_t m,
    std::size_t n,
    const std::uint32_t* __restrict row_ptr,
    const ColIdx*        __restrict col_idx,
    const std::uint8_t*  __restrict syn,
    const float*         __restrict prior,
    const float*         __restrict prev_p,
    const float*         __restrict gam,
    float*               __restrict eff_p,
    const float*         __restrict q,
    float*               __restrict r,
    float*               __restrict post,
    std::uint8_t*        __restrict hard,
    std::uint8_t*        __restrict prev_h,
    std::uint32_t*       __restrict osc,
    std::uint32_t*       __restrict flipped_vars,
    float                alpha,
    float                clip,
    bool                 use_memory,
    bool                 track_osc) noexcept {
    if (use_memory) {
        for (std::size_t v = 0u; v < n; ++v) {
            const float g = gam[v];
            const float base = fast_clip_s((1.0f - g) * prior[v] + g * prev_p[v], clip);
            eff_p[v] = base;
            post[v]  = base;
        }
    } else {
        for (std::size_t v = 0u; v < n; ++v) {
            post[v] = prior[v];
        }
    }

    for (std::size_t c = 0u; c < m; ++c) {
        const std::uint32_t start = row_ptr[c];
        const std::uint32_t end   = row_ptr[c + 1u];
        const std::uint32_t deg   = end - start;
        if (deg == 0u) continue;
        if (deg == 1u) {
            const float rn = (syn[c] & 1u) ? -clip : clip;
            r[start] = rn;
            post[col_idx[start]] += rn;
            continue;
        }

        int prod_sign = (syn[c] & 1u) ? -1 : 1;
        float min1 = clip;
        float min2 = clip;
        std::size_t min1_off = 0u;
        min12_sign_f32_scalar(q + start, static_cast<std::size_t>(deg), clip,
                              prod_sign, min1, min2, min1_off);

        const float scaled_min1 = fast_clip_s(alpha * min1, clip);
        const float scaled_min2 = fast_clip_s(alpha * min2, clip);
        const float base_val = (prod_sign < 0) ? -scaled_min1 : scaled_min1;
        const float m2_val   = (prod_sign < 0) ? -scaled_min2 : scaled_min2;

        for (std::uint32_t d = 0u; d < deg; ++d) {
            const std::uint32_t e = start + d;
            const float mag_signed = (static_cast<std::size_t>(d) == min1_off) ? m2_val : base_val;
            const float rn = (q[e] < 0.0f) ? -mag_signed : mag_signed;
            r[e] = rn;
            post[col_idx[e]] += rn;
        }
    }

    std::uint32_t flips_iter = 0u;
    for (std::size_t v = 0u; v < n; ++v) {
        const float acc = post[v];
        const std::uint8_t h_new = (acc < 0.0f) ? 1u : 0u;
        if (h_new != prev_h[v]) {
            flipped_vars[flips_iter++] = static_cast<std::uint32_t>(v);
            if (track_osc) ++osc[v];
        }
        prev_h[v] = h_new;
        hard[v]   = h_new;
    }
    return flips_iter;
}

template <typename ColIdx>
inline void flooding_q_update_impl_scalar(
    std::size_t nnz,
    const ColIdx* __restrict col_idx,
    const float*  __restrict post,
    const float*  __restrict r,
    float*        __restrict q,
    float         clip) noexcept {
    for (std::size_t e = 0u; e < nnz; ++e) {
        q[e] = fast_clip_s(post[col_idx[e]] - r[e], clip);
    }
}

} // namespace

std::uint32_t layered_check_iter_f32_u16_scalar(
    std::size_t m,
    const std::uint32_t* __restrict row_ptr,
    const std::uint16_t* __restrict col_idx,
    const std::uint8_t*  __restrict syn,
    const std::uint32_t* __restrict csc_ptr,
    const std::uint32_t* __restrict csc_row,
    float*               __restrict r,
    float*               __restrict q_scratch,
    float*               __restrict post,
    std::uint8_t*        __restrict hard,
    std::uint32_t*       __restrict osc,
    std::uint8_t*        __restrict check_parity,
    std::uint32_t&       unsat_checks_io,
    float                alpha,
    float                clip,
    bool                 track_osc) noexcept {
    return layered_check_iter_impl_scalar(
        m, row_ptr, col_idx, syn, csc_ptr, csc_row, r, q_scratch, post, hard, osc,
        check_parity, unsat_checks_io, alpha, clip, track_osc);
}

std::uint32_t layered_check_iter_f32_u32_scalar(
    std::size_t m,
    const std::uint32_t* __restrict row_ptr,
    const std::uint32_t* __restrict col_idx,
    const std::uint8_t*  __restrict syn,
    const std::uint32_t* __restrict csc_ptr,
    const std::uint32_t* __restrict csc_row,
    float*               __restrict r,
    float*               __restrict q_scratch,
    float*               __restrict post,
    std::uint8_t*        __restrict hard,
    std::uint32_t*       __restrict osc,
    std::uint8_t*        __restrict check_parity,
    std::uint32_t&       unsat_checks_io,
    float                alpha,
    float                clip,
    bool                 track_osc) noexcept {
    return layered_check_iter_impl_scalar(
        m, row_ptr, col_idx, syn, csc_ptr, csc_row, r, q_scratch, post, hard, osc,
        check_parity, unsat_checks_io, alpha, clip, track_osc);
}

std::uint32_t flooding_c2v_scatter_f32_u16_scalar(
    std::size_t m,
    std::size_t n,
    const std::uint32_t* __restrict row_ptr,
    const std::uint16_t* __restrict col_idx,
    const std::uint8_t*  __restrict syn,
    const float*         __restrict prior,
    const float*         __restrict prev_p,
    const float*         __restrict gam,
    float*               __restrict eff_p,
    const float*         __restrict q,
    float*               __restrict r,
    float*               __restrict post,
    std::uint8_t*        __restrict hard,
    std::uint8_t*        __restrict prev_h,
    std::uint32_t*       __restrict osc,
    std::uint32_t*       __restrict flipped_vars,
    float                alpha,
    float                clip,
    bool                 use_memory,
    bool                 track_osc) noexcept {
    return flooding_c2v_scatter_impl_scalar(
        m, n, row_ptr, col_idx, syn, prior, prev_p, gam, eff_p, q, r, post,
        hard, prev_h, osc, flipped_vars, alpha, clip, use_memory, track_osc);
}

std::uint32_t flooding_c2v_scatter_f32_u32_scalar(
    std::size_t m,
    std::size_t n,
    const std::uint32_t* __restrict row_ptr,
    const std::uint32_t* __restrict col_idx,
    const std::uint8_t*  __restrict syn,
    const float*         __restrict prior,
    const float*         __restrict prev_p,
    const float*         __restrict gam,
    float*               __restrict eff_p,
    const float*         __restrict q,
    float*               __restrict r,
    float*               __restrict post,
    std::uint8_t*        __restrict hard,
    std::uint8_t*        __restrict prev_h,
    std::uint32_t*       __restrict osc,
    std::uint32_t*       __restrict flipped_vars,
    float                alpha,
    float                clip,
    bool                 use_memory,
    bool                 track_osc) noexcept {
    return flooding_c2v_scatter_impl_scalar(
        m, n, row_ptr, col_idx, syn, prior, prev_p, gam, eff_p, q, r, post,
        hard, prev_h, osc, flipped_vars, alpha, clip, use_memory, track_osc);
}

void flooding_q_update_f32_u16_scalar(
    std::size_t nnz,
    const std::uint16_t* __restrict col_idx,
    const float*         __restrict post,
    const float*         __restrict r,
    float*               __restrict q,
    float                clip) noexcept {
    flooding_q_update_impl_scalar(nnz, col_idx, post, r, q, clip);
}

void flooding_q_update_f32_u32_scalar(
    std::size_t nnz,
    const std::uint32_t* __restrict col_idx,
    const float*         __restrict post,
    const float*         __restrict r,
    float*               __restrict q,
    float                clip) noexcept {
    flooding_q_update_impl_scalar(nnz, col_idx, post, r, q, clip);
}

} // namespace qldpc::simd::detail

#endif // defined(QLDPC_RUNTIME_DISPATCH)

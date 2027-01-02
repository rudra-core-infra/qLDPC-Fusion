#if defined(QLDPC_RUNTIME_DISPATCH) && (defined(__x86_64__) || defined(_M_X64))

#include "qldpc/simd_dispatch_internal.hpp"

#include <bit>
#include <cstddef>
#include <cstdint>
#include <immintrin.h>

namespace qldpc::simd::detail {

void gf2_xor_words_avx512(std::uint64_t* __restrict dst,
                          const std::uint64_t* __restrict src,
                          std::size_t n_words) noexcept {
    std::size_t w = 0u;
    for (; w + 8u <= n_words; w += 8u) {
        const __m512i a = _mm512_loadu_si512(reinterpret_cast<const void*>(dst + w));
        const __m512i b = _mm512_loadu_si512(reinterpret_cast<const void*>(src + w));
        _mm512_storeu_si512(reinterpret_cast<void*>(dst + w), _mm512_xor_si512(a, b));
    }
    for (; w < n_words; ++w) {
        dst[w] ^= src[w];
    }
}

void clamp_f32_avx512(float* __restrict dst,
                      const float* __restrict src,
                      std::size_t count,
                      float limit) noexcept {
    std::size_t i = 0u;
    const __m512 hi = _mm512_set1_ps(limit);
    const __m512 lo = _mm512_set1_ps(-limit);
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wmaybe-uninitialized"
#endif
    for (; i + 16u <= count; i += 16u) {
        __m512 v = _mm512_loadu_ps(src + i);
        v = _mm512_min_ps(_mm512_max_ps(v, lo), hi);
        _mm512_storeu_ps(dst + i, v);
    }
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic pop
#endif
    for (; i < count; ++i) {
        const float x = src[i];
        dst[i] = (x > limit) ? limit : ((x < -limit) ? -limit : x);
    }
}

void blend_prior_f32_avx512(float* __restrict eff_out,
                            const float* __restrict prior,
                            const float* __restrict prev_post,
                            const float* __restrict gamma,
                            std::size_t count,
                            float clip) noexcept {
    std::size_t i = 0u;
    const __m512 one = _mm512_set1_ps(1.0f);
    const __m512 hi  = _mm512_set1_ps(clip);
    const __m512 lo  = _mm512_set1_ps(-clip);
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wmaybe-uninitialized"
#endif
    for (; i + 16u <= count; i += 16u) {
        const __m512 g  = _mm512_loadu_ps(gamma + i);
        const __m512 p  = _mm512_loadu_ps(prior + i);
        const __m512 pp = _mm512_loadu_ps(prev_post + i);
        const __m512 om = _mm512_sub_ps(one, g);
        // Preserve non-fused mul+add for bit-exact IEEE-754 parity with AVX2+FMA and Scalar.
        __m512 res = _mm512_add_ps(_mm512_mul_ps(om, p), _mm512_mul_ps(g, pp));
        res = _mm512_min_ps(_mm512_max_ps(res, lo), hi);
        _mm512_storeu_ps(eff_out + i, res);
    }
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic pop
#endif
    for (; i < count; ++i) {
        const float g = gamma[i];
        const float x = (1.0f - g) * prior[i] + g * prev_post[i];
        eff_out[i] = (x > clip) ? clip : ((x < -clip) ? -clip : x);
    }
}

void min12_sign_f32_avx512(const float* __restrict q,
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

    std::size_t d = 0u;
    if (deg >= 16u) {
        const __m512i abs_mask = _mm512_set1_epi32(0x7FFFFFFF);
        const __m512 zero      = _mm512_setzero_ps();
        const __m512 vclip     = _mm512_set1_ps(clip);
        __mmask16 neg_parity   = 0;
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wmaybe-uninitialized"
#endif
        for (; d + 16u <= deg; d += 16u) {
            const __m512 v  = _mm512_loadu_ps(q + d);
            neg_parity     ^= _mm512_cmp_ps_mask(v, zero, _CMP_LT_OQ);
            const __m512 av = _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(v), abs_mask));
            const float bmin1 = _mm512_reduce_min_ps(av);
            if (bmin1 < min2) {
                const __mmask16 eq_m = _mm512_cmp_ps_mask(av, _mm512_set1_ps(bmin1), _CMP_EQ_OQ);
                const unsigned int lane = static_cast<unsigned int>(std::countr_zero(static_cast<unsigned int>(eq_m)));
                const __mmask16 drop_one = static_cast<__mmask16>(1u << lane);
                const __m512 av_no1 = _mm512_mask_blend_ps(drop_one, av, vclip);
                const float bmin2 = _mm512_reduce_min_ps(av_no1);

                if (bmin1 < min1) {
                    const float prev_min1 = min1;
                    min1     = bmin1;
                    min1_off = d + lane;
                    min2     = (bmin2 < prev_min1) ? bmin2 : prev_min1;
                } else {
                    min2 = bmin1;
                }
            }
        }
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic pop
#endif
        if (std::popcount(static_cast<unsigned int>(neg_parity)) & 1) {
            sign = -sign;
        }
    }
    for (; d < deg; ++d) {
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

void c2v_write_f32_avx512(float* __restrict r,
                          const float* __restrict q,
                          std::size_t deg,
                          int prod_sign,
                          float scaled_min1,
                          float scaled_min2,
                          std::size_t min1_off) noexcept {
    std::size_t d = 0u;
    const float base_val = (prod_sign < 0) ? -scaled_min1 : scaled_min1;
    if (deg >= 16u) {
        const __m512 zero       = _mm512_setzero_ps();
        const __m512i vbase_i   = _mm512_castps_si512(_mm512_set1_ps(base_val));
        const __m512i sign_bit  = _mm512_set1_epi32(static_cast<int>(0x80000000u));
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wmaybe-uninitialized"
#endif
        for (; d + 16u <= deg; d += 16u) {
            const __m512 qv = _mm512_loadu_ps(q + d);
            const __mmask16 neg_m = _mm512_cmp_ps_mask(qv, zero, _CMP_LT_OQ);
            const __m512 rv = _mm512_castsi512_ps(_mm512_mask_xor_epi32(vbase_i, neg_m, vbase_i, sign_bit));
            _mm512_storeu_ps(r + d, rv);
        }
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic pop
#endif
    }
    for (; d < deg; ++d) {
        r[d] = (q[d] < 0.0f) ? -base_val : base_val;
    }
    if (min1_off < deg) {
        const int sign_m = (q[min1_off] < 0.0f) ? -prod_sign : prod_sign;
        r[min1_off] = (sign_m < 0) ? -scaled_min2 : scaled_min2;
    }
}

namespace {

inline float fast_clip_a512(float x, float limit) noexcept {
    return (x > limit) ? limit : ((x < -limit) ? -limit : x);
}

inline void update_parity_on_flip_a512(std::uint32_t v,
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

// Pure AVX-512F index widening (vpmovzxwd zmm, ymm is AVX-512F; zero DQ/BW/VL).
template <typename ColIdx>
inline __m512i load_idx16_avx512(const ColIdx* ptr) noexcept;

template <>
inline __m512i load_idx16_avx512<std::uint16_t>(const std::uint16_t* ptr) noexcept {
    return _mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(ptr)));
}

template <>
inline __m512i load_idx16_avx512<std::uint32_t>(const std::uint32_t* ptr) noexcept {
    return _mm512_loadu_si512(reinterpret_cast<const void*>(ptr));
}

template <typename ColIdx>
inline std::uint32_t layered_check_iter_impl_avx512(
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
    const __m512 hi       = _mm512_set1_ps(clip);
    const __m512 lo       = _mm512_set1_ps(-clip);
    const __m512 zero     = _mm512_setzero_ps();
    const __m512i abs_mask = _mm512_set1_epi32(0x7FFFFFFF);
    const __m512i sign_bit = _mm512_set1_epi32(static_cast<int>(0x80000000u));

    std::uint32_t flips_iter = 0u;
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wmaybe-uninitialized"
#endif
    for (std::size_t c = 0u; c < m; ++c) {
        const std::uint32_t start = row_ptr[c];
        const std::uint32_t end   = row_ptr[c + 1u];
        const std::uint32_t deg   = end - start;
        if (deg == 0u) continue;

        if (deg == 1u) {
            const std::uint32_t v = static_cast<std::uint32_t>(col_idx[start]);
            const float qv = fast_clip_a512(post[v] - r[start], clip);
            const float rn = (syn[c] & 1u) ? -clip : clip;
            const float pn = fast_clip_a512(qv + rn, clip);
            r[start] = rn;
            post[v]  = pn;
            const std::uint8_t h_new = (pn < 0.0f) ? 1u : 0u;
            if (h_new != hard[v]) {
                hard[v] = h_new;
                ++flips_iter;
                if (track_osc) ++osc[v];
                if (check_parity) update_parity_on_flip_a512(v, csc_ptr, csc_row, check_parity, unsat_checks_io);
            }
            continue;
        }

        int prod_sign = (syn[c] & 1u) ? -1 : 1;
        float min1 = clip;
        float min2 = clip;
        std::uint32_t min1_off = 0u;
        std::uint32_t d = 0u;

        if (deg >= 16u) {
            __mmask16 neg_parity = 0;
            for (; d + 16u <= deg; d += 16u) {
                const std::uint32_t e = start + d;
                const __m512i vidx = load_idx16_avx512(col_idx + e);
                const __m512 vp    = _mm512_i32gather_ps(vidx, post, 4);
                const __m512 vr    = _mm512_loadu_ps(r + e);
                const __m512 qv    = _mm512_min_ps(_mm512_max_ps(_mm512_sub_ps(vp, vr), lo), hi);
                _mm512_storeu_ps(q_scratch + d, qv);

                neg_parity ^= _mm512_cmp_ps_mask(qv, zero, _CMP_LT_OQ);
                const __m512 av = _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(qv), abs_mask));
                const float bmin1 = _mm512_reduce_min_ps(av);
                if (bmin1 < min2) {
                    const __mmask16 eq_m = _mm512_cmp_ps_mask(av, _mm512_set1_ps(bmin1), _CMP_EQ_OQ);
                    const unsigned int lane = static_cast<unsigned int>(std::countr_zero(static_cast<unsigned int>(eq_m)));
                    const __mmask16 drop_one = static_cast<__mmask16>(1u << lane);
                    const float bmin2 = _mm512_reduce_min_ps(_mm512_mask_blend_ps(drop_one, av, hi));
                    if (bmin1 < min1) {
                        const float prev_min1 = min1;
                        min1     = bmin1;
                        min1_off = d + lane;
                        min2     = (bmin2 < prev_min1) ? bmin2 : prev_min1;
                    } else {
                        min2 = bmin1;
                    }
                }
            }
            if (std::popcount(static_cast<unsigned int>(neg_parity)) & 1) prod_sign = -prod_sign;
        }
        for (; d < deg; ++d) {
            const std::uint32_t e = start + d;
            const float qv = fast_clip_a512(post[col_idx[e]] - r[e], clip);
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

        const float scaled_min1 = fast_clip_a512(alpha * min1, clip);
        const float scaled_min2 = fast_clip_a512(alpha * min2, clip);
        const float base_val = (prod_sign < 0) ? -scaled_min1 : scaled_min1;
        const float m2_val   = (prod_sign < 0) ? -scaled_min2 : scaled_min2;

        d = 0u;
        if (deg >= 16u) {
            const __m512 vbase = _mm512_set1_ps(base_val);
            const __m512 vm2   = _mm512_set1_ps(m2_val);
            for (; d + 16u <= deg; d += 16u) {
                const std::uint32_t e = start + d;
                const __m512i vidx = load_idx16_avx512(col_idx + e);
                const __m512 qv    = _mm512_loadu_ps(q_scratch + d);
                __m512 vmag        = vbase;
                if (min1_off >= d && min1_off < d + 16u) {
                    const __mmask16 m1_mask = static_cast<__mmask16>(1u << (min1_off - d));
                    vmag = _mm512_mask_blend_ps(m1_mask, vbase, vm2);
                }
                const __m512i vmag_i  = _mm512_castps_si512(vmag);
                const __mmask16 neg_m = _mm512_cmp_ps_mask(qv, zero, _CMP_LT_OQ);
                const __m512 rv       = _mm512_castsi512_ps(_mm512_mask_xor_epi32(vmag_i, neg_m, vmag_i, sign_bit));
                const __m512 vpn      = _mm512_min_ps(_mm512_max_ps(_mm512_add_ps(qv, rv), lo), hi);
                _mm512_storeu_ps(r + e, rv);
                _mm512_i32scatter_ps(post, vidx, vpn, 4);

                const unsigned int hnew_bits = static_cast<unsigned int>(_mm512_cmp_ps_mask(vpn, zero, _CMP_LT_OQ));
                for (std::uint32_t k = 0u; k < 16u; ++k) {
                    const std::uint32_t v = static_cast<std::uint32_t>(col_idx[e + k]);
                    const std::uint8_t h_new = static_cast<std::uint8_t>((hnew_bits >> k) & 1u);
                    if (h_new != hard[v]) {
                        hard[v] = h_new;
                        ++flips_iter;
                        if (track_osc) ++osc[v];
                        if (check_parity) update_parity_on_flip_a512(v, csc_ptr, csc_row, check_parity, unsat_checks_io);
                    }
                }
            }
        }
        for (; d < deg; ++d) {
            const std::uint32_t e = start + d;
            const std::uint32_t v = static_cast<std::uint32_t>(col_idx[e]);
            const float qv = q_scratch[d];
            const float mag_signed = (d == min1_off) ? m2_val : base_val;
            const float rn = (qv < 0.0f) ? -mag_signed : mag_signed;
            const float pn = fast_clip_a512(qv + rn, clip);
            r[e]    = rn;
            post[v] = pn;
            const std::uint8_t h_new = (pn < 0.0f) ? 1u : 0u;
            if (h_new != hard[v]) {
                hard[v] = h_new;
                ++flips_iter;
                if (track_osc) ++osc[v];
                if (check_parity) update_parity_on_flip_a512(v, csc_ptr, csc_row, check_parity, unsat_checks_io);
            }
        }
    }
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic pop
#endif
    return flips_iter;
}

template <typename ColIdx>
inline std::uint32_t flooding_c2v_scatter_impl_avx512(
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
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wmaybe-uninitialized"
#endif
    if (use_memory) {
        std::size_t i = 0u;
        const __m512 one = _mm512_set1_ps(1.0f);
        const __m512 hi  = _mm512_set1_ps(clip);
        const __m512 lo  = _mm512_set1_ps(-clip);
        for (; i + 16u <= n; i += 16u) {
            const __m512 g  = _mm512_loadu_ps(gam + i);
            const __m512 p  = _mm512_loadu_ps(prior + i);
            const __m512 pp = _mm512_loadu_ps(prev_p + i);
            const __m512 om = _mm512_sub_ps(one, g);
            // Non-fused mul+add for IEEE-754 parity with AVX2+FMA and Scalar.
            __m512 res = _mm512_add_ps(_mm512_mul_ps(om, p), _mm512_mul_ps(g, pp));
            res = _mm512_min_ps(_mm512_max_ps(res, lo), hi);
            _mm512_storeu_ps(eff_p + i, res);
            _mm512_storeu_ps(post + i, res);
        }
        for (; i < n; ++i) {
            const float g = gam[i];
            const float base = fast_clip_a512((1.0f - g) * prior[i] + g * prev_p[i], clip);
            eff_p[i] = base;
            post[i]  = base;
        }
    } else {
        std::size_t i = 0u;
        for (; i + 16u <= n; i += 16u) {
            _mm512_storeu_ps(post + i, _mm512_loadu_ps(prior + i));
        }
        for (; i < n; ++i) {
            post[i] = prior[i];
        }
    }

    const __m512 zero      = _mm512_setzero_ps();
    const __m512i sign_bit = _mm512_set1_epi32(static_cast<int>(0x80000000u));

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
        min12_sign_f32_avx512(q + start, static_cast<std::size_t>(deg), clip,
                              prod_sign, min1, min2, min1_off);

        const float scaled_min1 = fast_clip_a512(alpha * min1, clip);
        const float scaled_min2 = fast_clip_a512(alpha * min2, clip);
        const float base_val = (prod_sign < 0) ? -scaled_min1 : scaled_min1;
        const float m2_val   = (prod_sign < 0) ? -scaled_min2 : scaled_min2;

        std::size_t d = 0u;
        if (deg >= 16u) {
            const __m512 vbase = _mm512_set1_ps(base_val);
            const __m512 vm2   = _mm512_set1_ps(m2_val);
            for (; d + 16u <= deg; d += 16u) {
                const std::uint32_t e = start + static_cast<std::uint32_t>(d);
                const __m512i vidx = load_idx16_avx512(col_idx + e);
                const __m512 qv    = _mm512_loadu_ps(q + e);
                __m512 vmag        = vbase;
                if (min1_off >= d && min1_off < d + 16u) {
                    const __mmask16 m1_mask = static_cast<__mmask16>(1u << (min1_off - d));
                    vmag = _mm512_mask_blend_ps(m1_mask, vbase, vm2);
                }
                const __m512i vmag_i  = _mm512_castps_si512(vmag);
                const __mmask16 neg_m = _mm512_cmp_ps_mask(qv, zero, _CMP_LT_OQ);
                const __m512 rv       = _mm512_castsi512_ps(_mm512_mask_xor_epi32(vmag_i, neg_m, vmag_i, sign_bit));
                _mm512_storeu_ps(r + e, rv);
                const __m512 vp = _mm512_i32gather_ps(vidx, post, 4);
                _mm512_i32scatter_ps(post, vidx, _mm512_add_ps(vp, rv), 4);
            }
        }
        for (; d < deg; ++d) {
            const std::uint32_t e = start + static_cast<std::uint32_t>(d);
            const float mag_signed = (d == min1_off) ? m2_val : base_val;
            const float rn = (q[e] < 0.0f) ? -mag_signed : mag_signed;
            r[e] = rn;
            post[col_idx[e]] += rn;
        }
    }
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic pop
#endif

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
inline void flooding_q_update_impl_avx512(
    std::size_t nnz,
    const ColIdx* __restrict col_idx,
    const float*  __restrict post,
    const float*  __restrict r,
    float*        __restrict q,
    float         clip) noexcept {
    const __m512 hi = _mm512_set1_ps(clip);
    const __m512 lo = _mm512_set1_ps(-clip);
    std::size_t e = 0u;
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wmaybe-uninitialized"
#endif
    for (; e + 16u <= nnz; e += 16u) {
        const __m512i vidx = load_idx16_avx512(col_idx + e);
        const __m512 vp    = _mm512_i32gather_ps(vidx, post, 4);
        const __m512 vr    = _mm512_loadu_ps(r + e);
        const __m512 qv    = _mm512_min_ps(_mm512_max_ps(_mm512_sub_ps(vp, vr), lo), hi);
        _mm512_storeu_ps(q + e, qv);
    }
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic pop
#endif
    for (; e < nnz; ++e) {
        q[e] = fast_clip_a512(post[col_idx[e]] - r[e], clip);
    }
}

} // namespace

std::uint32_t layered_check_iter_f32_u16_avx512(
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
    return layered_check_iter_impl_avx512(
        m, row_ptr, col_idx, syn, csc_ptr, csc_row, r, q_scratch, post, hard, osc,
        check_parity, unsat_checks_io, alpha, clip, track_osc);
}

std::uint32_t layered_check_iter_f32_u32_avx512(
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
    return layered_check_iter_impl_avx512(
        m, row_ptr, col_idx, syn, csc_ptr, csc_row, r, q_scratch, post, hard, osc,
        check_parity, unsat_checks_io, alpha, clip, track_osc);
}

std::uint32_t flooding_c2v_scatter_f32_u16_avx512(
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
    return flooding_c2v_scatter_impl_avx512(
        m, n, row_ptr, col_idx, syn, prior, prev_p, gam, eff_p, q, r, post,
        hard, prev_h, osc, flipped_vars, alpha, clip, use_memory, track_osc);
}

std::uint32_t flooding_c2v_scatter_f32_u32_avx512(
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
    return flooding_c2v_scatter_impl_avx512(
        m, n, row_ptr, col_idx, syn, prior, prev_p, gam, eff_p, q, r, post,
        hard, prev_h, osc, flipped_vars, alpha, clip, use_memory, track_osc);
}

void flooding_q_update_f32_u16_avx512(
    std::size_t nnz,
    const std::uint16_t* __restrict col_idx,
    const float*         __restrict post,
    const float*         __restrict r,
    float*               __restrict q,
    float                clip) noexcept {
    flooding_q_update_impl_avx512(nnz, col_idx, post, r, q, clip);
}

void flooding_q_update_f32_u32_avx512(
    std::size_t nnz,
    const std::uint32_t* __restrict col_idx,
    const float*         __restrict post,
    const float*         __restrict r,
    float*               __restrict q,
    float                clip) noexcept {
    flooding_q_update_impl_avx512(nnz, col_idx, post, r, q, clip);
}

} // namespace qldpc::simd::detail

#endif // defined(QLDPC_RUNTIME_DISPATCH) && (defined(__x86_64__) || defined(_M_X64))

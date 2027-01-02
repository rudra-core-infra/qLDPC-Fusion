#if defined(QLDPC_RUNTIME_DISPATCH) && (defined(__x86_64__) || defined(_M_X64))

#include "qldpc/simd_dispatch_internal.hpp"

#include <bit>
#include <cstddef>
#include <cstdint>
#include <immintrin.h>

namespace qldpc::simd::detail {

void gf2_xor_words_avx2(std::uint64_t* __restrict dst,
                        const std::uint64_t* __restrict src,
                        std::size_t n_words) noexcept {
    std::size_t w = 0u;
    for (; w + 4u <= n_words; w += 4u) {
        const __m256i a = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + w));
        const __m256i b = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + w));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + w), _mm256_xor_si256(a, b));
    }
    for (; w < n_words; ++w) {
        dst[w] ^= src[w];
    }
}

void clamp_f32_avx2(float* __restrict dst,
                    const float* __restrict src,
                    std::size_t count,
                    float limit) noexcept {
    std::size_t i = 0u;
    const __m256 hi = _mm256_set1_ps(limit);
    const __m256 lo = _mm256_set1_ps(-limit);
    for (; i + 8u <= count; i += 8u) {
        __m256 v = _mm256_loadu_ps(src + i);
        v = _mm256_min_ps(_mm256_max_ps(v, lo), hi);
        _mm256_storeu_ps(dst + i, v);
    }
    for (; i < count; ++i) {
        const float x = src[i];
        dst[i] = (x > limit) ? limit : ((x < -limit) ? -limit : x);
    }
}

void blend_prior_f32_avx2(float* __restrict eff_out,
                          const float* __restrict prior,
                          const float* __restrict prev_post,
                          const float* __restrict gamma,
                          std::size_t count,
                          float clip) noexcept {
    std::size_t i = 0u;
    const __m256 one = _mm256_set1_ps(1.0f);
    const __m256 hi  = _mm256_set1_ps(clip);
    const __m256 lo  = _mm256_set1_ps(-clip);
    for (; i + 8u <= count; i += 8u) {
        const __m256 g  = _mm256_loadu_ps(gamma + i);
        const __m256 p  = _mm256_loadu_ps(prior + i);
        const __m256 pp = _mm256_loadu_ps(prev_post + i);
        const __m256 om = _mm256_sub_ps(one, g);
        // Preserve non-fused mul+add for bit-exact IEEE-754 parity with AVX-512F and Scalar.
        __m256 res = _mm256_add_ps(_mm256_mul_ps(om, p), _mm256_mul_ps(g, pp));
        res = _mm256_min_ps(_mm256_max_ps(res, lo), hi);
        _mm256_storeu_ps(eff_out + i, res);
    }
    for (; i < count; ++i) {
        const float g = gamma[i];
        const float x = (1.0f - g) * prior[i] + g * prev_post[i];
        eff_out[i] = (x > clip) ? clip : ((x < -clip) ? -clip : x);
    }
}

void min12_sign_f32_avx2(const float* __restrict q,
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
    if (deg >= 8u) {
        const __m256 abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
        const __m256 zero     = _mm256_setzero_ps();
        const __m256 vclip    = _mm256_set1_ps(clip);
        unsigned int neg_parity = 0u;
        auto hmin8 = [](__m256 x) noexcept -> float {
            const __m128 lo = _mm256_castps256_ps128(x);
            const __m128 hi = _mm256_extractf128_ps(x, 1);
            __m128 m = _mm_min_ps(lo, hi);
            m = _mm_min_ps(m, _mm_movehl_ps(m, m));
            m = _mm_min_ss(m, _mm_shuffle_ps(m, m, 0x55));
            return _mm_cvtss_f32(m);
        };
        for (; d + 8u <= deg; d += 8u) {
            const __m256 v = _mm256_loadu_ps(q + d);
            neg_parity ^= static_cast<unsigned int>(_mm256_movemask_ps(_mm256_cmp_ps(v, zero, _CMP_LT_OQ)));
            const __m256 av = _mm256_and_ps(v, abs_mask);
            const float bmin1 = hmin8(av);
            if (bmin1 < min2) {
                const unsigned int eq_m = static_cast<unsigned int>(
                    _mm256_movemask_ps(_mm256_cmp_ps(av, _mm256_set1_ps(bmin1), _CMP_EQ_OQ)));
                const unsigned int lane = static_cast<unsigned int>(std::countr_zero(eq_m));
                const __m256 lane_idx = _mm256_castsi256_ps(
                    _mm256_cmpeq_epi32(_mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7),
                                       _mm256_set1_epi32(static_cast<int>(lane))));
                const __m256 av_no1 = _mm256_blendv_ps(av, vclip, lane_idx);
                const float bmin2 = hmin8(av_no1);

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
        if (std::popcount(neg_parity) & 1) {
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

void c2v_write_f32_avx2(float* __restrict r,
                        const float* __restrict q,
                        std::size_t deg,
                        int prod_sign,
                        float scaled_min1,
                        float scaled_min2,
                        std::size_t min1_off) noexcept {
    std::size_t d = 0u;
    const float base_val = (prod_sign < 0) ? -scaled_min1 : scaled_min1;
    if (deg >= 8u) {
        const __m256 zero     = _mm256_setzero_ps();
        const __m256 vbase    = _mm256_set1_ps(base_val);
        const __m256 sign_bit = _mm256_castsi256_ps(_mm256_set1_epi32(static_cast<int>(0x80000000u)));
        for (; d + 8u <= deg; d += 8u) {
            const __m256 qv    = _mm256_loadu_ps(q + d);
            const __m256 neg_m = _mm256_cmp_ps(qv, zero, _CMP_LT_OQ);
            const __m256 rv    = _mm256_xor_ps(vbase, _mm256_and_ps(neg_m, sign_bit));
            _mm256_storeu_ps(r + d, rv);
        }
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

inline float fast_clip_a2(float x, float limit) noexcept {
    return (x > limit) ? limit : ((x < -limit) ? -limit : x);
}

inline void update_parity_on_flip_a2(std::uint32_t v,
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
inline __m256i load_idx8_avx2(const ColIdx* ptr) noexcept;

template <>
inline __m256i load_idx8_avx2<std::uint16_t>(const std::uint16_t* ptr) noexcept {
    return _mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(ptr)));
}

template <>
inline __m256i load_idx8_avx2<std::uint32_t>(const std::uint32_t* ptr) noexcept {
    return _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ptr));
}

inline float hmin8_avx2(__m256 x) noexcept {
    const __m128 lo = _mm256_castps256_ps128(x);
    const __m128 hi = _mm256_extractf128_ps(x, 1);
    __m128 m = _mm_min_ps(lo, hi);
    m = _mm_min_ps(m, _mm_movehl_ps(m, m));
    m = _mm_min_ss(m, _mm_shuffle_ps(m, m, 0x55));
    return _mm_cvtss_f32(m);
}

template <typename ColIdx>
inline std::uint32_t layered_check_iter_impl_avx2(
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
    const __m256 hi       = _mm256_set1_ps(clip);
    const __m256 lo       = _mm256_set1_ps(-clip);
    const __m256 zero     = _mm256_setzero_ps();
    const __m256 abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
    const __m256 sign_bit = _mm256_castsi256_ps(_mm256_set1_epi32(static_cast<int>(0x80000000u)));
    const __m256i lanes8  = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);

    std::uint32_t flips_iter = 0u;
    for (std::size_t c = 0u; c < m; ++c) {
        const std::uint32_t start = row_ptr[c];
        const std::uint32_t end   = row_ptr[c + 1u];
        const std::uint32_t deg   = end - start;
        if (deg == 0u) continue;

        if (deg == 1u) {
            const std::uint32_t v = static_cast<std::uint32_t>(col_idx[start]);
            const float qv = fast_clip_a2(post[v] - r[start], clip);
            const float rn = (syn[c] & 1u) ? -clip : clip;
            const float pn = fast_clip_a2(qv + rn, clip);
            r[start] = rn;
            post[v]  = pn;
            const std::uint8_t h_new = (pn < 0.0f) ? 1u : 0u;
            if (h_new != hard[v]) {
                hard[v] = h_new;
                ++flips_iter;
                if (track_osc) ++osc[v];
                if (check_parity) update_parity_on_flip_a2(v, csc_ptr, csc_row, check_parity, unsat_checks_io);
            }
            continue;
        }

        int prod_sign = (syn[c] & 1u) ? -1 : 1;
        float min1 = clip;
        float min2 = clip;
        std::uint32_t min1_off = 0u;
        std::uint32_t d = 0u;

        if (deg >= 8u) {
            unsigned int neg_parity = 0u;
            for (; d + 8u <= deg; d += 8u) {
                const std::uint32_t e = start + d;
                const __m256i vidx = load_idx8_avx2(col_idx + e);
                const __m256 vp    = _mm256_i32gather_ps(post, vidx, 4);
                const __m256 vr    = _mm256_loadu_ps(r + e);
                const __m256 qv    = _mm256_min_ps(_mm256_max_ps(_mm256_sub_ps(vp, vr), lo), hi);
                _mm256_storeu_ps(q_scratch + d, qv);

                neg_parity ^= static_cast<unsigned int>(_mm256_movemask_ps(_mm256_cmp_ps(qv, zero, _CMP_LT_OQ)));
                const __m256 av = _mm256_and_ps(qv, abs_mask);
                const float bmin1 = hmin8_avx2(av);
                if (bmin1 < min2) {
                    const unsigned int eq_m = static_cast<unsigned int>(
                        _mm256_movemask_ps(_mm256_cmp_ps(av, _mm256_set1_ps(bmin1), _CMP_EQ_OQ)));
                    const unsigned int lane = static_cast<unsigned int>(std::countr_zero(eq_m));
                    const __m256 lane_m = _mm256_castsi256_ps(
                        _mm256_cmpeq_epi32(lanes8, _mm256_set1_epi32(static_cast<int>(lane))));
                    const float bmin2 = hmin8_avx2(_mm256_blendv_ps(av, hi, lane_m));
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
            if (std::popcount(neg_parity) & 1) prod_sign = -prod_sign;
        }
        for (; d < deg; ++d) {
            const std::uint32_t e = start + d;
            const float qv = fast_clip_a2(post[col_idx[e]] - r[e], clip);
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

        const float scaled_min1 = fast_clip_a2(alpha * min1, clip);
        const float scaled_min2 = fast_clip_a2(alpha * min2, clip);
        const float base_val = (prod_sign < 0) ? -scaled_min1 : scaled_min1;
        const float m2_val   = (prod_sign < 0) ? -scaled_min2 : scaled_min2;

        d = 0u;
        if (deg >= 8u) {
            const __m256 vbase = _mm256_set1_ps(base_val);
            const __m256 vm2   = _mm256_set1_ps(m2_val);
            alignas(32) float pn_buf[8];
            for (; d + 8u <= deg; d += 8u) {
                const std::uint32_t e = start + d;
                const __m256 qv    = _mm256_loadu_ps(q_scratch + d);
                __m256 vmag        = vbase;
                if (min1_off >= d && min1_off < d + 8u) {
                    const __m256 lane_m = _mm256_castsi256_ps(
                        _mm256_cmpeq_epi32(lanes8, _mm256_set1_epi32(static_cast<int>(min1_off - d))));
                    vmag = _mm256_blendv_ps(vbase, vm2, lane_m);
                }
                const __m256 neg_m = _mm256_cmp_ps(qv, zero, _CMP_LT_OQ);
                const __m256 rv    = _mm256_xor_ps(vmag, _mm256_and_ps(neg_m, sign_bit));
                const __m256 vpn   = _mm256_min_ps(_mm256_max_ps(_mm256_add_ps(qv, rv), lo), hi);
                _mm256_storeu_ps(r + e, rv);
                _mm256_store_ps(pn_buf, vpn);
                const unsigned int hnew_bits = static_cast<unsigned int>(_mm256_movemask_ps(_mm256_cmp_ps(vpn, zero, _CMP_LT_OQ)));
                for (std::uint32_t k = 0u; k < 8u; ++k) {
                    const std::uint32_t v = static_cast<std::uint32_t>(col_idx[e + k]);
                    post[v] = pn_buf[k];
                    const std::uint8_t h_new = static_cast<std::uint8_t>((hnew_bits >> k) & 1u);
                    if (h_new != hard[v]) {
                        hard[v] = h_new;
                        ++flips_iter;
                        if (track_osc) ++osc[v];
                        if (check_parity) update_parity_on_flip_a2(v, csc_ptr, csc_row, check_parity, unsat_checks_io);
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
            const float pn = fast_clip_a2(qv + rn, clip);
            r[e]    = rn;
            post[v] = pn;
            const std::uint8_t h_new = (pn < 0.0f) ? 1u : 0u;
            if (h_new != hard[v]) {
                hard[v] = h_new;
                ++flips_iter;
                if (track_osc) ++osc[v];
                if (check_parity) update_parity_on_flip_a2(v, csc_ptr, csc_row, check_parity, unsat_checks_io);
            }
        }
    }
    return flips_iter;
}

template <typename ColIdx>
inline std::uint32_t flooding_c2v_scatter_impl_avx2(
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
        std::size_t i = 0u;
        const __m256 one = _mm256_set1_ps(1.0f);
        const __m256 hi  = _mm256_set1_ps(clip);
        const __m256 lo  = _mm256_set1_ps(-clip);
        for (; i + 8u <= n; i += 8u) {
            const __m256 g  = _mm256_loadu_ps(gam + i);
            const __m256 p  = _mm256_loadu_ps(prior + i);
            const __m256 pp = _mm256_loadu_ps(prev_p + i);
            const __m256 om = _mm256_sub_ps(one, g);
            // Non-fused mul+add for IEEE-754 parity with AVX-512F and Scalar.
            __m256 res = _mm256_add_ps(_mm256_mul_ps(om, p), _mm256_mul_ps(g, pp));
            res = _mm256_min_ps(_mm256_max_ps(res, lo), hi);
            _mm256_storeu_ps(eff_p + i, res);
            _mm256_storeu_ps(post + i, res);
        }
        for (; i < n; ++i) {
            const float g = gam[i];
            const float base = fast_clip_a2((1.0f - g) * prior[i] + g * prev_p[i], clip);
            eff_p[i] = base;
            post[i]  = base;
        }
    } else {
        std::size_t i = 0u;
        for (; i + 8u <= n; i += 8u) {
            _mm256_storeu_ps(post + i, _mm256_loadu_ps(prior + i));
        }
        for (; i < n; ++i) {
            post[i] = prior[i];
        }
    }

    const __m256 zero     = _mm256_setzero_ps();
    const __m256 sign_bit = _mm256_castsi256_ps(_mm256_set1_epi32(static_cast<int>(0x80000000u)));
    const __m256i lanes8  = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);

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
        min12_sign_f32_avx2(q + start, static_cast<std::size_t>(deg), clip,
                            prod_sign, min1, min2, min1_off);

        const float scaled_min1 = fast_clip_a2(alpha * min1, clip);
        const float scaled_min2 = fast_clip_a2(alpha * min2, clip);
        const float base_val = (prod_sign < 0) ? -scaled_min1 : scaled_min1;
        const float m2_val   = (prod_sign < 0) ? -scaled_min2 : scaled_min2;

        std::size_t d = 0u;
        if (deg >= 8u) {
            const __m256 vbase = _mm256_set1_ps(base_val);
            const __m256 vm2   = _mm256_set1_ps(m2_val);
            alignas(32) float rv_buf[8];
            for (; d + 8u <= deg; d += 8u) {
                const std::uint32_t e = start + static_cast<std::uint32_t>(d);
                const __m256 qv    = _mm256_loadu_ps(q + e);
                __m256 vmag        = vbase;
                if (min1_off >= d && min1_off < d + 8u) {
                    const __m256 lane_m = _mm256_castsi256_ps(
                        _mm256_cmpeq_epi32(lanes8, _mm256_set1_epi32(static_cast<int>(min1_off - d))));
                    vmag = _mm256_blendv_ps(vbase, vm2, lane_m);
                }
                const __m256 neg_m = _mm256_cmp_ps(qv, zero, _CMP_LT_OQ);
                const __m256 rv    = _mm256_xor_ps(vmag, _mm256_and_ps(neg_m, sign_bit));
                _mm256_storeu_ps(r + e, rv);
                _mm256_store_ps(rv_buf, rv);
                post[col_idx[e + 0u]] += rv_buf[0];
                post[col_idx[e + 1u]] += rv_buf[1];
                post[col_idx[e + 2u]] += rv_buf[2];
                post[col_idx[e + 3u]] += rv_buf[3];
                post[col_idx[e + 4u]] += rv_buf[4];
                post[col_idx[e + 5u]] += rv_buf[5];
                post[col_idx[e + 6u]] += rv_buf[6];
                post[col_idx[e + 7u]] += rv_buf[7];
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
inline void flooding_q_update_impl_avx2(
    std::size_t nnz,
    const ColIdx* __restrict col_idx,
    const float*  __restrict post,
    const float*  __restrict r,
    float*        __restrict q,
    float         clip) noexcept {
    const __m256 hi = _mm256_set1_ps(clip);
    const __m256 lo = _mm256_set1_ps(-clip);
    std::size_t e = 0u;
    for (; e + 8u <= nnz; e += 8u) {
        const __m256i vidx = load_idx8_avx2(col_idx + e);
        const __m256 vp    = _mm256_i32gather_ps(post, vidx, 4);
        const __m256 vr    = _mm256_loadu_ps(r + e);
        const __m256 qv    = _mm256_min_ps(_mm256_max_ps(_mm256_sub_ps(vp, vr), lo), hi);
        _mm256_storeu_ps(q + e, qv);
    }
    for (; e < nnz; ++e) {
        q[e] = fast_clip_a2(post[col_idx[e]] - r[e], clip);
    }
}

} // namespace

std::uint32_t layered_check_iter_f32_u16_avx2(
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
    return layered_check_iter_impl_avx2(
        m, row_ptr, col_idx, syn, csc_ptr, csc_row, r, q_scratch, post, hard, osc,
        check_parity, unsat_checks_io, alpha, clip, track_osc);
}

std::uint32_t layered_check_iter_f32_u32_avx2(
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
    return layered_check_iter_impl_avx2(
        m, row_ptr, col_idx, syn, csc_ptr, csc_row, r, q_scratch, post, hard, osc,
        check_parity, unsat_checks_io, alpha, clip, track_osc);
}

std::uint32_t flooding_c2v_scatter_f32_u16_avx2(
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
    return flooding_c2v_scatter_impl_avx2(
        m, n, row_ptr, col_idx, syn, prior, prev_p, gam, eff_p, q, r, post,
        hard, prev_h, osc, flipped_vars, alpha, clip, use_memory, track_osc);
}

std::uint32_t flooding_c2v_scatter_f32_u32_avx2(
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
    return flooding_c2v_scatter_impl_avx2(
        m, n, row_ptr, col_idx, syn, prior, prev_p, gam, eff_p, q, r, post,
        hard, prev_h, osc, flipped_vars, alpha, clip, use_memory, track_osc);
}

void flooding_q_update_f32_u16_avx2(
    std::size_t nnz,
    const std::uint16_t* __restrict col_idx,
    const float*         __restrict post,
    const float*         __restrict r,
    float*               __restrict q,
    float                clip) noexcept {
    flooding_q_update_impl_avx2(nnz, col_idx, post, r, q, clip);
}

void flooding_q_update_f32_u32_avx2(
    std::size_t nnz,
    const std::uint32_t* __restrict col_idx,
    const float*         __restrict post,
    const float*         __restrict r,
    float*               __restrict q,
    float                clip) noexcept {
    flooding_q_update_impl_avx2(nnz, col_idx, post, r, q, clip);
}

} // namespace qldpc::simd::detail

#endif // defined(QLDPC_RUNTIME_DISPATCH) && (defined(__x86_64__) || defined(_M_X64))

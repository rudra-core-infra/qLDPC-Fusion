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

} // namespace qldpc::simd::detail

#endif // defined(QLDPC_RUNTIME_DISPATCH) && (defined(__x86_64__) || defined(_M_X64))

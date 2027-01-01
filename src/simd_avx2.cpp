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

} // namespace qldpc::simd::detail

#endif // defined(QLDPC_RUNTIME_DISPATCH) && (defined(__x86_64__) || defined(_M_X64))

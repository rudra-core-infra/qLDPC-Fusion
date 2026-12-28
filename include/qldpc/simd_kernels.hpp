#pragma once

#include "qldpc/types.hpp"

#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>

#if defined(__AVX512F__) || defined(__AVX2__)
#include <immintrin.h>
#endif

namespace qldpc::simd {

// Human-readable label of the active compile-time SIMD dispatch tier.
inline constexpr const char* isa_name() noexcept {
#if defined(__AVX512F__)
    return "AVX-512F";
#elif defined(__AVX2__)
    return "AVX2";
#else
    return "Scalar";
#endif
}

// 64-bit word-packed bit-parallel GF(2) row XOR: dst[0..n_words) ^= src[0..n_words).
inline void gf2_xor_words(std::uint64_t* __restrict dst,
                          const std::uint64_t* __restrict src,
                          std::size_t n_words) noexcept {
    std::size_t w = 0;
#if defined(__AVX512F__)
    for (; w + 8u <= n_words; w += 8u) {
        const __m512i a = _mm512_loadu_si512(reinterpret_cast<const void*>(dst + w));
        const __m512i b = _mm512_loadu_si512(reinterpret_cast<const void*>(src + w));
        _mm512_storeu_si512(reinterpret_cast<void*>(dst + w), _mm512_xor_si512(a, b));
    }
#elif defined(__AVX2__)
    for (; w + 4u <= n_words; w += 4u) {
        const __m256i a = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dst + w));
        const __m256i b = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + w));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + w), _mm256_xor_si256(a, b));
    }
#endif
    for (; w < n_words; ++w) {
        dst[w] ^= src[w];
    }
}

// 64-bit word-packed bit-parallel GF(2) inner product (mod 2).
inline Bit gf2_dot_words(const std::uint64_t* __restrict a,
                         const std::uint64_t* __restrict b,
                         std::size_t n_words) noexcept {
    unsigned int parity = 0u;
    for (std::size_t w = 0; w < n_words; ++w) {
        const std::uint64_t prod = a[w] & b[w];
        if (prod) {
            parity ^= static_cast<unsigned int>(std::popcount(prod));
        }
    }
    return static_cast<Bit>(parity & 1u);
}

// Portable float32 clamp: dst[i] = clamp(src[i], -limit, +limit).
// Finite inputs assumed (matches sanitized LLR workspace contract).
inline void clamp_f32(float* __restrict dst,
                      const float* __restrict src,
                      std::size_t count,
                      float limit) noexcept {
    std::size_t i = 0;
#if defined(__AVX512F__)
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
#elif defined(__AVX2__)
    const __m256 hi = _mm256_set1_ps(limit);
    const __m256 lo = _mm256_set1_ps(-limit);
    for (; i + 8u <= count; i += 8u) {
        __m256 v = _mm256_loadu_ps(src + i);
        v = _mm256_min_ps(_mm256_max_ps(v, lo), hi);
        _mm256_storeu_ps(dst + i, v);
    }
#endif
    for (; i < count; ++i) {
        const float x = src[i];
        dst[i] = (x > limit) ? limit : ((x < -limit) ? -limit : x);
    }
}

// Fused Stage-2 Relay memory blend:
//   eff_out[i] = clamp((1 - gamma[i]) * prior[i] + gamma[i] * prev_post[i], -clip, +clip)
inline void blend_prior_f32(float* __restrict eff_out,
                            const float* __restrict prior,
                            const float* __restrict prev_post,
                            const float* __restrict gamma,
                            std::size_t count,
                            float clip) noexcept {
    std::size_t i = 0;
#if defined(__AVX512F__)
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
        __m512 res = _mm512_add_ps(_mm512_mul_ps(om, p), _mm512_mul_ps(g, pp));
        res = _mm512_min_ps(_mm512_max_ps(res, lo), hi);
        _mm512_storeu_ps(eff_out + i, res);
    }
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic pop
#endif
#elif defined(__AVX2__)
    const __m256 one = _mm256_set1_ps(1.0f);
    const __m256 hi  = _mm256_set1_ps(clip);
    const __m256 lo  = _mm256_set1_ps(-clip);
    for (; i + 8u <= count; i += 8u) {
        const __m256 g  = _mm256_loadu_ps(gamma + i);
        const __m256 p  = _mm256_loadu_ps(prior + i);
        const __m256 pp = _mm256_loadu_ps(prev_post + i);
        const __m256 om = _mm256_sub_ps(one, g);
        __m256 res = _mm256_add_ps(_mm256_mul_ps(om, p), _mm256_mul_ps(g, pp));
        res = _mm256_min_ps(_mm256_max_ps(res, lo), hi);
        _mm256_storeu_ps(eff_out + i, res);
    }
#endif
    for (; i < count; ++i) {
        const float g = gamma[i];
        const float x = (1.0f - g) * prior[i] + g * prev_post[i];
        eff_out[i] = (x > clip) ? clip : ((x < -clip) ? -clip : x);
    }
}

// Compute min1, min2, argmin (min1_off), and sign parity product across a contiguous float32 array.
// Register-only 16-lane AVX-512F / 8-lane AVX2 fast paths (zero stack spill), exact parity & ties.
inline void min12_sign_f32(const float* __restrict q,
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
#if defined(__AVX512F__)
    if (deg >= 16u) {
        const __m512 abs_mask = _mm512_castsi512_ps(_mm512_set1_epi32(0x7FFFFFFF));
        const __m512 zero     = _mm512_setzero_ps();
        const __m512 vclip    = _mm512_set1_ps(clip);
        __mmask16 neg_parity  = 0;
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wmaybe-uninitialized"
#endif
        for (; d + 16u <= deg; d += 16u) {
            const __m512 v  = _mm512_loadu_ps(q + d);
            neg_parity     ^= _mm512_cmp_ps_mask(v, zero, _CMP_LT_OQ);
            const __m512 av = _mm512_and_ps(v, abs_mask);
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
#elif defined(__AVX2__)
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
#endif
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

// Vectorized 16-lane AVX-512F / 8-lane AVX2 Flooding check-to-variable write pass:
//   sign_e = (q[d] < 0.0f) ? -prod_sign : prod_sign
//   mag    = (d == min1_off) ? scaled_min2 : scaled_min1
//   r[d]   = (sign_e < 0) ? -mag : mag
inline void c2v_write_f32(float* __restrict r,
                          const float* __restrict q,
                          std::size_t deg,
                          int prod_sign,
                          float scaled_min1,
                          float scaled_min2,
                          std::size_t min1_off) noexcept {
    std::size_t d = 0u;
    const float base_val = (prod_sign < 0) ? -scaled_min1 : scaled_min1;
#if defined(__AVX512F__)
    if (deg >= 16u) {
        const __m512 zero      = _mm512_setzero_ps();
        const __m512 vbase     = _mm512_set1_ps(base_val);
        const __m512 sign_bit  = _mm512_castsi512_ps(_mm512_set1_epi32(static_cast<int>(0x80000000u)));
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wmaybe-uninitialized"
#endif
        for (; d + 16u <= deg; d += 16u) {
            const __m512 qv = _mm512_loadu_ps(q + d);
            const __mmask16 neg_m = _mm512_cmp_ps_mask(qv, zero, _CMP_LT_OQ);
            const __m512 rv = _mm512_mask_xor_ps(vbase, neg_m, vbase, sign_bit);
            _mm512_storeu_ps(r + d, rv);
        }
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic pop
#endif
    }
#elif defined(__AVX2__)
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
#endif
    for (; d < deg; ++d) {
        r[d] = (q[d] < 0.0f) ? -base_val : base_val;
    }
    if (min1_off < deg) {
        const int sign_m = (q[min1_off] < 0.0f) ? -prod_sign : prod_sign;
        r[min1_off] = (sign_m < 0) ? -scaled_min2 : scaled_min2;
    }
}

// Numerically stable exact FP64 log(exp(a) + exp(b)) handling -inf safely.
inline double logaddexp_f64(double a, double b) noexcept {
    constexpr double kNegInf = -std::numeric_limits<double>::infinity();
    if (a == kNegInf) return b;
    if (b == kNegInf) return a;
    const double hi = (a >= b) ? a : b;
    const double lo = (a >= b) ? b : a;
    const double diff = lo - hi;
    if (diff < -745.0) return hi;
    return hi + std::log1p(std::exp(diff));
}

} // namespace qldpc::simd

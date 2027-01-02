#pragma once

#include "qldpc/types.hpp"

#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>

#if !defined(QLDPC_RUNTIME_DISPATCH)
#if defined(__AVX512F__) || defined(__AVX2__)
#include <immintrin.h>
#elif defined(__aarch64__) || defined(_M_ARM64)
#include <arm_neon.h>
#endif
#endif

namespace qldpc::simd {

#if defined(QLDPC_RUNTIME_DISPATCH)

struct DispatchTable {
    const char* isa_name;
    void (*gf2_xor_words)(std::uint64_t* __restrict, const std::uint64_t* __restrict, std::size_t) noexcept;
    void (*clamp_f32)(float* __restrict, const float* __restrict, std::size_t, float) noexcept;
    void (*blend_prior_f32)(float* __restrict, const float* __restrict, const float* __restrict, const float* __restrict, std::size_t, float) noexcept;
    void (*min12_sign_f32)(const float* __restrict, std::size_t, float, int&, float&, float&, std::size_t&) noexcept;
    void (*c2v_write_f32)(float* __restrict, const float* __restrict, std::size_t, int, float, float, std::size_t) noexcept;
    std::uint32_t (*layered_check_iter_f32_u16)(
        std::size_t, const std::uint32_t* __restrict, const std::uint16_t* __restrict, const std::uint8_t* __restrict,
        const std::uint32_t* __restrict, const std::uint32_t* __restrict,
        float* __restrict, float* __restrict, float* __restrict,
        std::uint8_t* __restrict, std::uint32_t* __restrict, std::uint8_t* __restrict, std::uint32_t&,
        float, float, bool) noexcept;
    std::uint32_t (*layered_check_iter_f32_u32)(
        std::size_t, const std::uint32_t* __restrict, const std::uint32_t* __restrict, const std::uint8_t* __restrict,
        const std::uint32_t* __restrict, const std::uint32_t* __restrict,
        float* __restrict, float* __restrict, float* __restrict,
        std::uint8_t* __restrict, std::uint32_t* __restrict, std::uint8_t* __restrict, std::uint32_t&,
        float, float, bool) noexcept;
    std::uint32_t (*flooding_c2v_scatter_f32_u16)(
        std::size_t, std::size_t, const std::uint32_t* __restrict, const std::uint16_t* __restrict,
        const std::uint8_t* __restrict, const float* __restrict, const float* __restrict, const float* __restrict,
        float* __restrict, const float* __restrict, float* __restrict, float* __restrict,
        std::uint8_t* __restrict, std::uint8_t* __restrict, std::uint32_t* __restrict, std::uint32_t* __restrict,
        float, float, bool, bool) noexcept;
    std::uint32_t (*flooding_c2v_scatter_f32_u32)(
        std::size_t, std::size_t, const std::uint32_t* __restrict, const std::uint32_t* __restrict,
        const std::uint8_t* __restrict, const float* __restrict, const float* __restrict, const float* __restrict,
        float* __restrict, const float* __restrict, float* __restrict, float* __restrict,
        std::uint8_t* __restrict, std::uint8_t* __restrict, std::uint32_t* __restrict, std::uint32_t* __restrict,
        float, float, bool, bool) noexcept;
    void (*flooding_q_update_f32_u16)(
        std::size_t, const std::uint16_t* __restrict, const float* __restrict,
        const float* __restrict, float* __restrict, float) noexcept;
    void (*flooding_q_update_f32_u32)(
        std::size_t, const std::uint32_t* __restrict, const float* __restrict,
        const float* __restrict, float* __restrict, float) noexcept;
};

const DispatchTable& get_dispatch() noexcept;

// Human-readable label of the active runtime-dispatched SIMD tier.
const char* active_isa_name() noexcept;

inline const char* isa_name() noexcept {
    return active_isa_name();
}

// 64-bit word-packed bit-parallel GF(2) row XOR: dst[0..n_words) ^= src[0..n_words).
inline void gf2_xor_words(std::uint64_t* __restrict dst,
                          const std::uint64_t* __restrict src,
                          std::size_t n_words) noexcept {
    get_dispatch().gf2_xor_words(dst, src, n_words);
}

// Portable float32 clamp: dst[i] = clamp(src[i], -limit, +limit).
inline void clamp_f32(float* __restrict dst,
                      const float* __restrict src,
                      std::size_t count,
                      float limit) noexcept {
    get_dispatch().clamp_f32(dst, src, count, limit);
}

// Fused Stage-2 Relay memory blend:
//   eff_out[i] = clamp((1 - gamma[i]) * prior[i] + gamma[i] * prev_post[i], -clip, +clip)
inline void blend_prior_f32(float* __restrict eff_out,
                            const float* __restrict prior,
                            const float* __restrict prev_post,
                            const float* __restrict gamma,
                            std::size_t count,
                            float clip) noexcept {
    get_dispatch().blend_prior_f32(eff_out, prior, prev_post, gamma, count, clip);
}

// Compute min1, min2, argmin (min1_off), and sign parity product across a contiguous float32 array.
inline void min12_sign_f32(const float* __restrict q,
                           std::size_t deg,
                           float clip,
                           int& prod_sign_io,
                           float& min1_out,
                           float& min2_out,
                           std::size_t& min1_off_out) noexcept {
    get_dispatch().min12_sign_f32(q, deg, clip, prod_sign_io, min1_out, min2_out, min1_off_out);
}

// Vectorized Flooding check-to-variable write pass.
inline void c2v_write_f32(float* __restrict r,
                          const float* __restrict q,
                          std::size_t deg,
                          int prod_sign,
                          float scaled_min1,
                          float scaled_min2,
                          std::size_t min1_off) noexcept {
    get_dispatch().c2v_write_f32(r, q, deg, prod_sign, scaled_min1, scaled_min2, min1_off);
}

inline std::uint32_t layered_check_iter_f32_u16(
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
    return get_dispatch().layered_check_iter_f32_u16(
        m, row_ptr, col_idx, syn, csc_ptr, csc_row, r, q_scratch, post, hard, osc,
        check_parity, unsat_checks_io, alpha, clip, track_osc);
}

inline std::uint32_t layered_check_iter_f32_u32(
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
    return get_dispatch().layered_check_iter_f32_u32(
        m, row_ptr, col_idx, syn, csc_ptr, csc_row, r, q_scratch, post, hard, osc,
        check_parity, unsat_checks_io, alpha, clip, track_osc);
}

inline std::uint32_t flooding_c2v_scatter_f32_u16(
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
    return get_dispatch().flooding_c2v_scatter_f32_u16(
        m, n, row_ptr, col_idx, syn, prior, prev_p, gam, eff_p, q, r, post,
        hard, prev_h, osc, flipped_vars, alpha, clip, use_memory, track_osc);
}

inline std::uint32_t flooding_c2v_scatter_f32_u32(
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
    return get_dispatch().flooding_c2v_scatter_f32_u32(
        m, n, row_ptr, col_idx, syn, prior, prev_p, gam, eff_p, q, r, post,
        hard, prev_h, osc, flipped_vars, alpha, clip, use_memory, track_osc);
}

inline void flooding_q_update_f32_u16(
    std::size_t nnz,
    const std::uint16_t* __restrict col_idx,
    const float*         __restrict post,
    const float*         __restrict r,
    float*               __restrict q,
    float                clip) noexcept {
    get_dispatch().flooding_q_update_f32_u16(nnz, col_idx, post, r, q, clip);
}

inline void flooding_q_update_f32_u32(
    std::size_t nnz,
    const std::uint32_t* __restrict col_idx,
    const float*         __restrict post,
    const float*         __restrict r,
    float*               __restrict q,
    float                clip) noexcept {
    get_dispatch().flooding_q_update_f32_u32(nnz, col_idx, post, r, q, clip);
}

#else // !defined(QLDPC_RUNTIME_DISPATCH)

// Human-readable label of the active compile-time SIMD tier.
inline constexpr const char* active_isa_name() noexcept {
#if defined(__AVX512F__)
    return "AVX-512F";
#elif defined(__AVX2__) && defined(__FMA__)
    return "AVX2+FMA";
#elif defined(__AVX2__)
    return "AVX2";
#elif defined(__aarch64__) || defined(_M_ARM64)
    return "NEON";
#else
    return "Scalar";
#endif
}

inline constexpr const char* isa_name() noexcept {
    return active_isa_name();
}

// 64-bit word-packed bit-parallel GF(2) row XOR: dst[0..n_words) ^= src[0..n_words).
inline void gf2_xor_words(std::uint64_t* __restrict dst,
                          const std::uint64_t* __restrict src,
                          std::size_t n_words) noexcept {
    std::size_t w = 0u;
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
#elif defined(__aarch64__) || defined(_M_ARM64)
    for (; w + 2u <= n_words; w += 2u) {
        const uint64x2_t a = vld1q_u64(reinterpret_cast<const std::uint64_t*>(dst + w));
        const uint64x2_t b = vld1q_u64(reinterpret_cast<const std::uint64_t*>(src + w));
        vst1q_u64(reinterpret_cast<std::uint64_t*>(dst + w), veorq_u64(a, b));
    }
#endif
    for (; w < n_words; ++w) {
        dst[w] ^= src[w];
    }
}

// Portable float32 clamp: dst[i] = clamp(src[i], -limit, +limit).
// Finite inputs assumed (matches sanitized LLR workspace contract).
inline void clamp_f32(float* __restrict dst,
                      const float* __restrict src,
                      std::size_t count,
                      float limit) noexcept {
    std::size_t i = 0u;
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
#elif defined(__aarch64__) || defined(_M_ARM64)
    const float32x4_t hi = vdupq_n_f32(limit);
    const float32x4_t lo = vdupq_n_f32(-limit);
    for (; i + 4u <= count; i += 4u) {
        float32x4_t v = vld1q_f32(src + i);
        v = vminq_f32(vmaxq_f32(v, lo), hi);
        vst1q_f32(dst + i, v);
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
    std::size_t i = 0u;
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
#elif defined(__aarch64__) || defined(_M_ARM64)
    const float32x4_t one = vdupq_n_f32(1.0f);
    const float32x4_t hi  = vdupq_n_f32(clip);
    const float32x4_t lo  = vdupq_n_f32(-clip);
    for (; i + 4u <= count; i += 4u) {
        const float32x4_t g   = vld1q_f32(gamma + i);
        const float32x4_t p   = vld1q_f32(prior + i);
        const float32x4_t pp  = vld1q_f32(prev_post + i);
        const float32x4_t om  = vsubq_f32(one, g);
        float32x4_t res = vfmaq_f32(vmulq_f32(om, p), g, pp);
        res = vminq_f32(vmaxq_f32(res, lo), hi);
        vst1q_f32(eff_out + i, res);
    }
#endif
    for (; i < count; ++i) {
        const float g = gamma[i];
        const float x = (1.0f - g) * prior[i] + g * prev_post[i];
        eff_out[i] = (x > clip) ? clip : ((x < -clip) ? -clip : x);
    }
}

// Compute min1, min2, argmin (min1_off), and sign parity product across a contiguous float32 array.
// Register-only 16-lane AVX-512F / 8-lane AVX2 / 4-lane ARM64 NEON fast paths, exact parity & ties.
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
#elif defined(__aarch64__) || defined(_M_ARM64)
    if (deg >= 4u) {
        const float32x4_t zero  = vdupq_n_f32(0.0f);
        const float32x4_t vclip = vdupq_n_f32(clip);
        const uint32x4_t lane_ids = {0u, 1u, 2u, 3u};
        uint32x4_t neg_parity = vdupq_n_u32(0u);
        for (; d + 4u <= deg; d += 4u) {
            const float32x4_t v  = vld1q_f32(q + d);
            neg_parity           = veorq_u32(neg_parity, vcltq_f32(v, zero));
            const float32x4_t av = vabsq_f32(v);
            const float bmin1    = vminvq_f32(av);
            if (bmin1 < min2) {
                const uint32x4_t eq_m = vceqq_f32(av, vdupq_n_f32(bmin1));
                const unsigned int lane = vgetq_lane_u32(eq_m, 0) ? 0u
                                        : (vgetq_lane_u32(eq_m, 1) ? 1u
                                        : (vgetq_lane_u32(eq_m, 2) ? 2u : 3u));
                const uint32x4_t drop_m = vceqq_u32(lane_ids, vdupq_n_u32(lane));
                const float32x4_t av_no1 = vbslq_f32(drop_m, vclip, av);
                const float bmin2 = vminvq_f32(av_no1);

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
        const std::uint32_t parity = vgetq_lane_u32(neg_parity, 0) ^
                                     vgetq_lane_u32(neg_parity, 1) ^
                                     vgetq_lane_u32(neg_parity, 2) ^
                                     vgetq_lane_u32(neg_parity, 3);
        if (parity & 1u) {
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

// Vectorized 16-lane AVX-512F / 8-lane AVX2 / 4-lane ARM64 NEON Flooding C2V write pass:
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
#elif defined(__aarch64__) || defined(_M_ARM64)
    if (deg >= 4u) {
        const float32x4_t zero     = vdupq_n_f32(0.0f);
        const float32x4_t vbase    = vdupq_n_f32(base_val);
        const uint32x4_t  sign_bit = vdupq_n_u32(0x80000000u);
        for (; d + 4u <= deg; d += 4u) {
            const float32x4_t qv    = vld1q_f32(q + d);
            const uint32x4_t  neg_m = vcltq_f32(qv, zero);
            const uint32x4_t  rv_u  = veorq_u32(vreinterpretq_u32_f32(vbase), vandq_u32(neg_m, sign_bit));
            vst1q_f32(r + d, vreinterpretq_f32_u32(rv_u));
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

namespace detail_native {

inline float fast_clip_n(float x, float limit) noexcept {
    return (x > limit) ? limit : ((x < -limit) ? -limit : x);
}

inline void update_parity_on_flip_n(std::uint32_t v,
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
inline std::uint32_t layered_check_iter_native(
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
            const float qv = fast_clip_n(post[v] - r[start], clip);
            const float rn = (syn[c] & 1u) ? -clip : clip;
            const float pn = fast_clip_n(qv + rn, clip);
            r[start] = rn;
            post[v]  = pn;
            const std::uint8_t h_new = (pn < 0.0f) ? 1u : 0u;
            if (h_new != hard[v]) {
                hard[v] = h_new;
                ++flips_iter;
                if (track_osc) ++osc[v];
                if (check_parity) update_parity_on_flip_n(v, csc_ptr, csc_row, check_parity, unsat_checks_io);
            }
            continue;
        }

        for (std::uint32_t d = 0u; d < deg; ++d) {
            const std::uint32_t e = start + d;
            q_scratch[d] = fast_clip_n(post[col_idx[e]] - r[e], clip);
        }

        int prod_sign = (syn[c] & 1u) ? -1 : 1;
        float min1 = clip;
        float min2 = clip;
        std::size_t min1_off = 0u;
        min12_sign_f32(q_scratch, static_cast<std::size_t>(deg), clip,
                       prod_sign, min1, min2, min1_off);

        const float scaled_min1 = fast_clip_n(alpha * min1, clip);
        const float scaled_min2 = fast_clip_n(alpha * min2, clip);
        const float base_val = (prod_sign < 0) ? -scaled_min1 : scaled_min1;
        const float m2_val   = (prod_sign < 0) ? -scaled_min2 : scaled_min2;

        for (std::uint32_t d = 0u; d < deg; ++d) {
            const std::uint32_t e = start + d;
            const std::uint32_t v = static_cast<std::uint32_t>(col_idx[e]);
            const float qv = q_scratch[d];
            const float mag_signed = (static_cast<std::size_t>(d) == min1_off) ? m2_val : base_val;
            const float rn = (qv < 0.0f) ? -mag_signed : mag_signed;
            const float pn = fast_clip_n(qv + rn, clip);
            r[e]    = rn;
            post[v] = pn;
            const std::uint8_t h_new = (pn < 0.0f) ? 1u : 0u;
            if (h_new != hard[v]) {
                hard[v] = h_new;
                ++flips_iter;
                if (track_osc) ++osc[v];
                if (check_parity) update_parity_on_flip_n(v, csc_ptr, csc_row, check_parity, unsat_checks_io);
            }
        }
    }
    return flips_iter;
}

template <typename ColIdx>
inline std::uint32_t flooding_c2v_scatter_native(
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
        blend_prior_f32(eff_p, prior, prev_p, gam, n, clip);
        for (std::size_t v = 0u; v < n; ++v) post[v] = eff_p[v];
    } else {
        for (std::size_t v = 0u; v < n; ++v) post[v] = prior[v];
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
        min12_sign_f32(q + start, static_cast<std::size_t>(deg), clip,
                       prod_sign, min1, min2, min1_off);
        const float scaled_min1 = fast_clip_n(alpha * min1, clip);
        const float scaled_min2 = fast_clip_n(alpha * min2, clip);
        c2v_write_f32(r + start, q + start, static_cast<std::size_t>(deg),
                      prod_sign, scaled_min1, scaled_min2, min1_off);
        for (std::uint32_t d = 0u; d < deg; ++d) {
            const std::uint32_t e = start + d;
            post[col_idx[e]] += r[e];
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
inline void flooding_q_update_native(
    std::size_t nnz,
    const ColIdx* __restrict col_idx,
    const float*  __restrict post,
    const float*  __restrict r,
    float*        __restrict q,
    float         clip) noexcept {
    std::size_t e = 0u;
#if defined(__aarch64__) || defined(_M_ARM64)
    const float32x4_t hi = vdupq_n_f32(clip);
    const float32x4_t lo = vdupq_n_f32(-clip);
    for (; e + 4u <= nnz; e += 4u) {
        const float32x4_t vp = {post[col_idx[e + 0u]], post[col_idx[e + 1u]],
                                post[col_idx[e + 2u]], post[col_idx[e + 3u]]};
        const float32x4_t vr = vld1q_f32(r + e);
        const float32x4_t qv = vminq_f32(vmaxq_f32(vsubq_f32(vp, vr), lo), hi);
        vst1q_f32(q + e, qv);
    }
#endif
    for (; e < nnz; ++e) {
        q[e] = fast_clip_n(post[col_idx[e]] - r[e], clip);
    }
}

} // namespace detail_native

inline std::uint32_t layered_check_iter_f32_u16(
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
    return detail_native::layered_check_iter_native(
        m, row_ptr, col_idx, syn, csc_ptr, csc_row, r, q_scratch, post, hard, osc,
        check_parity, unsat_checks_io, alpha, clip, track_osc);
}

inline std::uint32_t layered_check_iter_f32_u32(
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
    return detail_native::layered_check_iter_native(
        m, row_ptr, col_idx, syn, csc_ptr, csc_row, r, q_scratch, post, hard, osc,
        check_parity, unsat_checks_io, alpha, clip, track_osc);
}

inline std::uint32_t flooding_c2v_scatter_f32_u16(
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
    return detail_native::flooding_c2v_scatter_native(
        m, n, row_ptr, col_idx, syn, prior, prev_p, gam, eff_p, q, r, post,
        hard, prev_h, osc, flipped_vars, alpha, clip, use_memory, track_osc);
}

inline std::uint32_t flooding_c2v_scatter_f32_u32(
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
    return detail_native::flooding_c2v_scatter_native(
        m, n, row_ptr, col_idx, syn, prior, prev_p, gam, eff_p, q, r, post,
        hard, prev_h, osc, flipped_vars, alpha, clip, use_memory, track_osc);
}

inline void flooding_q_update_f32_u16(
    std::size_t nnz,
    const std::uint16_t* __restrict col_idx,
    const float*         __restrict post,
    const float*         __restrict r,
    float*               __restrict q,
    float                clip) noexcept {
    detail_native::flooding_q_update_native(nnz, col_idx, post, r, q, clip);
}

inline void flooding_q_update_f32_u32(
    std::size_t nnz,
    const std::uint32_t* __restrict col_idx,
    const float*         __restrict post,
    const float*         __restrict r,
    float*               __restrict q,
    float                clip) noexcept {
    detail_native::flooding_q_update_native(nnz, col_idx, post, r, q, clip);
}

#endif // defined(QLDPC_RUNTIME_DISPATCH)

// 64-bit word-packed bit-parallel GF(2) inner product (mod 2).
inline Bit gf2_dot_words(const std::uint64_t* __restrict a,
                         const std::uint64_t* __restrict b,
                         std::size_t n_words) noexcept {
    unsigned int parity = 0u;
    for (std::size_t w = 0u; w < n_words; ++w) {
        const std::uint64_t prod = a[w] & b[w];
        if (prod) {
            parity ^= static_cast<unsigned int>(std::popcount(prod));
        }
    }
    return static_cast<Bit>(parity & 1u);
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

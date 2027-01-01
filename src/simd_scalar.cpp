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

} // namespace qldpc::simd::detail

#endif // defined(QLDPC_RUNTIME_DISPATCH)

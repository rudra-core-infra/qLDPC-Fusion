#pragma once

#include <cstddef>
#include <cstdint>

namespace qldpc::simd::detail {

// Isolated per-ISA kernel entry points compiled with strict per-TU target flags
// under -DQLDPC_RUNTIME_DISPATCH (zero cross-ISA instruction leakage).

void gf2_xor_words_scalar(std::uint64_t* __restrict dst,
                          const std::uint64_t* __restrict src,
                          std::size_t n_words) noexcept;

void clamp_f32_scalar(float* __restrict dst,
                      const float* __restrict src,
                      std::size_t count,
                      float limit) noexcept;

void blend_prior_f32_scalar(float* __restrict eff_out,
                            const float* __restrict prior,
                            const float* __restrict prev_post,
                            const float* __restrict gamma,
                            std::size_t count,
                            float clip) noexcept;

void min12_sign_f32_scalar(const float* __restrict q,
                           std::size_t deg,
                           float clip,
                           int& prod_sign_io,
                           float& min1_out,
                           float& min2_out,
                           std::size_t& min1_off_out) noexcept;

void c2v_write_f32_scalar(float* __restrict r,
                          const float* __restrict q,
                          std::size_t deg,
                          int prod_sign,
                          float scaled_min1,
                          float scaled_min2,
                          std::size_t min1_off) noexcept;

#if defined(__x86_64__) || defined(_M_X64)

void gf2_xor_words_avx2(std::uint64_t* __restrict dst,
                        const std::uint64_t* __restrict src,
                        std::size_t n_words) noexcept;

void clamp_f32_avx2(float* __restrict dst,
                    const float* __restrict src,
                    std::size_t count,
                    float limit) noexcept;

void blend_prior_f32_avx2(float* __restrict eff_out,
                          const float* __restrict prior,
                          const float* __restrict prev_post,
                          const float* __restrict gamma,
                          std::size_t count,
                          float clip) noexcept;

void min12_sign_f32_avx2(const float* __restrict q,
                         std::size_t deg,
                         float clip,
                         int& prod_sign_io,
                         float& min1_out,
                         float& min2_out,
                         std::size_t& min1_off_out) noexcept;

void c2v_write_f32_avx2(float* __restrict r,
                        const float* __restrict q,
                        std::size_t deg,
                        int prod_sign,
                        float scaled_min1,
                        float scaled_min2,
                        std::size_t min1_off) noexcept;

void gf2_xor_words_avx512(std::uint64_t* __restrict dst,
                          const std::uint64_t* __restrict src,
                          std::size_t n_words) noexcept;

void clamp_f32_avx512(float* __restrict dst,
                      const float* __restrict src,
                      std::size_t count,
                      float limit) noexcept;

void blend_prior_f32_avx512(float* __restrict eff_out,
                            const float* __restrict prior,
                            const float* __restrict prev_post,
                            const float* __restrict gamma,
                            std::size_t count,
                            float clip) noexcept;

void min12_sign_f32_avx512(const float* __restrict q,
                           std::size_t deg,
                           float clip,
                           int& prod_sign_io,
                           float& min1_out,
                           float& min2_out,
                           std::size_t& min1_off_out) noexcept;

void c2v_write_f32_avx512(float* __restrict r,
                          const float* __restrict q,
                          std::size_t deg,
                          int prod_sign,
                          float scaled_min1,
                          float scaled_min2,
                          std::size_t min1_off) noexcept;

#endif // defined(__x86_64__) || defined(_M_X64)

} // namespace qldpc::simd::detail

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

// v8.0.0 APEX Core full-iteration kernels (scalar).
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
    bool                 track_osc) noexcept;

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
    bool                 track_osc) noexcept;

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
    bool                 track_osc) noexcept;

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
    bool                 track_osc) noexcept;

void flooding_q_update_f32_u16_scalar(
    std::size_t nnz,
    const std::uint16_t* __restrict col_idx,
    const float*         __restrict post,
    const float*         __restrict r,
    float*               __restrict q,
    float                clip) noexcept;

void flooding_q_update_f32_u32_scalar(
    std::size_t nnz,
    const std::uint32_t* __restrict col_idx,
    const float*         __restrict post,
    const float*         __restrict r,
    float*               __restrict q,
    float                clip) noexcept;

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
    bool                 track_osc) noexcept;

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
    bool                 track_osc) noexcept;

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
    bool                 track_osc) noexcept;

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
    bool                 track_osc) noexcept;

void flooding_q_update_f32_u16_avx2(
    std::size_t nnz,
    const std::uint16_t* __restrict col_idx,
    const float*         __restrict post,
    const float*         __restrict r,
    float*               __restrict q,
    float                clip) noexcept;

void flooding_q_update_f32_u32_avx2(
    std::size_t nnz,
    const std::uint32_t* __restrict col_idx,
    const float*         __restrict post,
    const float*         __restrict r,
    float*               __restrict q,
    float                clip) noexcept;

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
    bool                 track_osc) noexcept;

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
    bool                 track_osc) noexcept;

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
    bool                 track_osc) noexcept;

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
    bool                 track_osc) noexcept;

void flooding_q_update_f32_u16_avx512(
    std::size_t nnz,
    const std::uint16_t* __restrict col_idx,
    const float*         __restrict post,
    const float*         __restrict r,
    float*               __restrict q,
    float                clip) noexcept;

void flooding_q_update_f32_u32_avx512(
    std::size_t nnz,
    const std::uint32_t* __restrict col_idx,
    const float*         __restrict post,
    const float*         __restrict r,
    float*               __restrict q,
    float                clip) noexcept;

#endif // defined(__x86_64__) || defined(_M_X64)

} // namespace qldpc::simd::detail

#if defined(QLDPC_RUNTIME_DISPATCH)

#include "qldpc/simd_dispatch_internal.hpp"
#include "qldpc/simd_kernels.hpp"

#include <cctype>
#include <cstdlib>

namespace qldpc::simd {
namespace {

bool iequals(const char* a, const char* b) noexcept {
    if (!a || !b) return false;
    while (*a && *b) {
        const unsigned char ca = static_cast<unsigned char>(*a);
        const unsigned char cb = static_cast<unsigned char>(*b);
        if (std::tolower(ca) != std::tolower(cb)) return false;
        ++a;
        ++b;
    }
    return *a == '\0' && *b == '\0';
}

enum class IsaTier {
    Scalar,
    AVX2FMA,
    AVX512F,
};

IsaTier detect_isa_tier() noexcept {
#if defined(__x86_64__) || defined(_M_X64)
    __builtin_cpu_init();
    const bool has_avx512f = __builtin_cpu_supports("avx512f") != 0;
    const bool has_avx2fma = (__builtin_cpu_supports("avx2") != 0) &&
                             (__builtin_cpu_supports("fma") != 0);

    const char* env = std::getenv("QLDPC_FORCE_ISA");
    if (env && env[0] != '\0') {
        if (iequals(env, "scalar")) {
            return IsaTier::Scalar;
        }
        if (iequals(env, "avx2") || iequals(env, "avx2+fma")) {
            return has_avx2fma ? IsaTier::AVX2FMA : IsaTier::Scalar;
        }
        if (iequals(env, "avx512f") || iequals(env, "avx512") || iequals(env, "avx-512f")) {
            if (has_avx512f) return IsaTier::AVX512F;
            if (has_avx2fma) return IsaTier::AVX2FMA;
            return IsaTier::Scalar;
        }
    }

    if (has_avx512f) return IsaTier::AVX512F;
    if (has_avx2fma) return IsaTier::AVX2FMA;
    return IsaTier::Scalar;
#else
    return IsaTier::Scalar;
#endif
}

DispatchTable resolve_dispatch() noexcept {
    const IsaTier tier = detect_isa_tier();
#if defined(__x86_64__) || defined(_M_X64)
    if (tier == IsaTier::AVX512F) {
        return DispatchTable{
            "AVX-512F",
            &detail::gf2_xor_words_avx512,
            &detail::clamp_f32_avx512,
            &detail::blend_prior_f32_avx512,
            &detail::min12_sign_f32_avx512,
            &detail::c2v_write_f32_avx512,
            &detail::layered_check_iter_f32_u16_avx512,
            &detail::layered_check_iter_f32_u32_avx512,
            &detail::flooding_c2v_scatter_f32_u16_avx512,
            &detail::flooding_c2v_scatter_f32_u32_avx512,
            &detail::flooding_q_update_f32_u16_avx512,
            &detail::flooding_q_update_f32_u32_avx512,
        };
    }
    if (tier == IsaTier::AVX2FMA) {
        return DispatchTable{
            "AVX2+FMA",
            &detail::gf2_xor_words_avx2,
            &detail::clamp_f32_avx2,
            &detail::blend_prior_f32_avx2,
            &detail::min12_sign_f32_avx2,
            &detail::c2v_write_f32_avx2,
            &detail::layered_check_iter_f32_u16_avx2,
            &detail::layered_check_iter_f32_u32_avx2,
            &detail::flooding_c2v_scatter_f32_u16_avx2,
            &detail::flooding_c2v_scatter_f32_u32_avx2,
            &detail::flooding_q_update_f32_u16_avx2,
            &detail::flooding_q_update_f32_u32_avx2,
        };
    }
#else
    (void)tier;
#endif
    return DispatchTable{
        "Scalar",
        &detail::gf2_xor_words_scalar,
        &detail::clamp_f32_scalar,
        &detail::blend_prior_f32_scalar,
        &detail::min12_sign_f32_scalar,
        &detail::c2v_write_f32_scalar,
        &detail::layered_check_iter_f32_u16_scalar,
        &detail::layered_check_iter_f32_u32_scalar,
        &detail::flooding_c2v_scatter_f32_u16_scalar,
        &detail::flooding_c2v_scatter_f32_u32_scalar,
        &detail::flooding_q_update_f32_u16_scalar,
        &detail::flooding_q_update_f32_u32_scalar,
    };
}

} // namespace

const DispatchTable& get_dispatch() noexcept {
    static const DispatchTable kTable = resolve_dispatch();
    return kTable;
}

const char* active_isa_name() noexcept {
    return get_dispatch().isa_name;
}

} // namespace qldpc::simd

#endif // defined(QLDPC_RUNTIME_DISPATCH)

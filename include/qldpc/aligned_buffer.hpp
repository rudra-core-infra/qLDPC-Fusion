#pragma once

#include <cstddef>
#include <limits>
#include <new>
#include <string_view>
#include <vector>

namespace qldpc {

inline constexpr std::size_t kCacheLineBytes = 64;

inline constexpr std::size_t kL1BudgetBytes = 32ULL * 1024ULL;
inline constexpr std::size_t kL2BudgetBytes = 512ULL * 1024ULL;
inline constexpr std::size_t kL3BudgetBytes = 16ULL * 1024ULL * 1024ULL;

// Standard C++20 64-byte cache-line aligned allocator for hot decoder arrays.
template <typename T, std::size_t Alignment = kCacheLineBytes>
struct AlignedAllocator {
    using value_type = T;

    AlignedAllocator() noexcept = default;
    template <typename U>
    constexpr AlignedAllocator(const AlignedAllocator<U, Alignment>&) noexcept {}

    [[nodiscard]] T* allocate(std::size_t n) {
        if (n == 0) return nullptr;
        if (n > std::numeric_limits<std::size_t>::max() / sizeof(T)) {
            throw std::bad_array_new_length{};
        }
        const std::size_t bytes = n * sizeof(T);
        if constexpr (Alignment > __STDCPP_DEFAULT_NEW_ALIGNMENT__) {
            return static_cast<T*>(::operator new(bytes, std::align_val_t{Alignment}));
        } else {
            return static_cast<T*>(::operator new(bytes));
        }
    }

    void deallocate(T* p, std::size_t) noexcept {
        if (!p) return;
        if constexpr (Alignment > __STDCPP_DEFAULT_NEW_ALIGNMENT__) {
            ::operator delete(p, std::align_val_t{Alignment});
        } else {
            ::operator delete(p);
        }
    }

    template <typename U>
    struct rebind {
        using other = AlignedAllocator<U, Alignment>;
    };

    template <typename U>
    constexpr bool operator==(const AlignedAllocator<U, Alignment>&) const noexcept {
        return true;
    }
    template <typename U>
    constexpr bool operator!=(const AlignedAllocator<U, Alignment>&) const noexcept {
        return false;
    }
};

template <typename T, std::size_t Alignment = kCacheLineBytes>
using AlignedVector = std::vector<T, AlignedAllocator<T, Alignment>>;

inline constexpr std::string_view classify_cache_tier(std::size_t bytes) noexcept {
    if (bytes <= kL1BudgetBytes) return "L1";
    if (bytes <= kL2BudgetBytes) return "L2";
    if (bytes <= kL3BudgetBytes) return "L3";
    return "DRAM";
}

struct MemoryFootprint {
    std::size_t tanner_csr_csc_bytes = 0; // Read-only flat CSR + CSC graph arrays
    std::size_t bp_hot_bytes         = 0; // r_msg, q_msg, prior_f, posterior, prev/best_post, eff_prior, gamma, hard, osc, alpha_lut
    std::size_t stage0_lut_bytes     = 0; // Open-addressed single-qubit syndrome signature hash table
    std::size_t stage3_scratch_bytes = 0; // DSU, bitset GF(2) rows, BP-SF scratch
    std::size_t hot_working_set_bytes = 0; // tanner + bp_hot + stage0 (touched on typical shots)
    std::size_t total_working_set_bytes = 0; // hot + stage3 scratch (worst-case total)
    const char* hot_cache_tier       = "L1";
    const char* total_cache_tier     = "L1";
};

} // namespace qldpc

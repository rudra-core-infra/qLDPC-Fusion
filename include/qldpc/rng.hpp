#pragma once

#include <cstdint>

namespace qldpc {

// Deterministic SplitMix64 mixer used to seed Xoshiro256** cleanly.
struct SplitMix64 {
    std::uint64_t state;

    explicit constexpr SplitMix64(std::uint64_t seed = 0) noexcept : state(seed) {}

    constexpr std::uint64_t next() noexcept {
        std::uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }
};

// Fast, zero-allocation, deterministic Xoshiro256** PRNG.
// Provides 256-bit state, 2^256-1 period, and exact reproducibility across platforms.
class Xoshiro256StarStar {
public:
    explicit constexpr Xoshiro256StarStar(std::uint64_t seed = 0x123456789ABCDEF0ULL) noexcept {
        reseed(seed);
    }

    constexpr void reseed(std::uint64_t seed) noexcept {
        SplitMix64 sm(seed);
        s_[0] = sm.next();
        s_[1] = sm.next();
        s_[2] = sm.next();
        s_[3] = sm.next();
        if ((s_[0] | s_[1] | s_[2] | s_[3]) == 0) {
            s_[0] = 0x9E3779B97F4A7C15ULL;
        }
    }

    constexpr std::uint64_t next_u64() noexcept {
        const std::uint64_t result = rotl(s_[1] * 5ULL, 7) * 9ULL;
        const std::uint64_t t = s_[1] << 17;

        s_[2] ^= s_[0];
        s_[3] ^= s_[1];
        s_[1] ^= s_[2];
        s_[0] ^= s_[3];

        s_[2] ^= t;
        s_[3] = rotl(s_[3], 45);
        return result;
    }

    // Uniform double in [0.0, 1.0) using upper 53 mantissa bits.
    constexpr double next_uniform01() noexcept {
        return static_cast<double>(next_u64() >> 11) * (1.0 / 9007199254740992.0);
    }

    // Uniform double in [lo, hi).
    constexpr double next_uniform(double lo, double hi) noexcept {
        return lo + (hi - lo) * next_uniform01();
    }

private:
    static constexpr std::uint64_t rotl(std::uint64_t x, int k) noexcept {
        return (x << k) | (x >> (64 - k));
    }

    std::uint64_t s_[4]{0, 0, 0, 0};
};

} // namespace qldpc

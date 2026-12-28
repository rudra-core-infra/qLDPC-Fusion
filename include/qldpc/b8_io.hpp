#pragma once

#include "qldpc/dem_loader.hpp"
#include "qldpc/types.hpp"

#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <vector>

namespace qldpc {

// Exact byte stride per shot for Google Stim `.b8` little-endian bit-packed format.
constexpr std::size_t b8_bytes_per_shot(std::size_t num_bits) noexcept {
    return (num_bits + 7u) >> 3u;
}

// Bit-pack unpacked {0,1} bytes into Stim `.b8` little-endian byte order (bit i -> byte[i>>3] bit (i&7)).
void b8_pack_shot(std::span<const Bit> unpacked, std::span<std::uint8_t> packed_out) noexcept;

// Unpack Stim `.b8` little-endian bytes into {0,1} bytes (caller supplies unpacked_out of size num_bits).
void b8_unpack_shot(std::span<const std::uint8_t> packed,
                    std::size_t num_bits,
                    std::span<Bit> unpacked_out) noexcept;

// Read a single bit from a packed `.b8` shot buffer.
inline Bit b8_get_bit(std::span<const std::uint8_t> packed, std::size_t idx) noexcept {
    return static_cast<Bit>((packed[idx >> 3u] >> (idx & 7u)) & 1u);
}

// XOR-toggle or assign a single bit inside a packed `.b8` shot buffer.
inline void b8_set_bit(std::span<std::uint8_t> packed, std::size_t idx, Bit val) noexcept {
    const std::uint8_t mask = static_cast<std::uint8_t>(1u << (idx & 7u));
    if (val & 1u) packed[idx >> 3u] |= mask;
    else packed[idx >> 3u] &= static_cast<std::uint8_t>(~mask);
}

// Contiguous bit-packed multi-shot table matching Stim `.b8` on-disk layout.
struct B8Table {
    std::size_t               num_bits       = 0;
    std::size_t               bytes_per_shot = 0;
    std::size_t               num_shots      = 0;
    std::vector<std::uint8_t> data; // size == num_shots * bytes_per_shot

    std::span<const std::uint8_t> shot(std::size_t s) const noexcept {
        return std::span<const std::uint8_t>(data.data() + s * bytes_per_shot, bytes_per_shot);
    }

    std::span<std::uint8_t> shot_mut(std::size_t s) noexcept {
        return std::span<std::uint8_t>(data.data() + s * bytes_per_shot, bytes_per_shot);
    }

    static B8Table allocate(std::size_t num_shots, std::size_t num_bits);

    // Load exact Stim `.b8` binary file. Throws on missing file, overflow, or truncated trailing bytes.
    static B8Table load_file(const std::string& filepath, std::size_t num_bits, std::size_t max_shots = 0);

    // Write contiguous Stim `.b8` binary file.
    void save_file(const std::string& filepath) const;

    // Sample deterministic synthetic detector + observable `.b8` streams directly from a StimDEM.
    static void sample_dem_to_b8(const StimDEM& dem,
                                 std::size_t num_shots,
                                 std::uint64_t seed,
                                 B8Table& dets_out,
                                 B8Table& obs_out);
};

} // namespace qldpc

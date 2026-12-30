#include "qldpc/b8_io.hpp"

#include "qldpc/rng.hpp"

#include <algorithm>
#include <fstream>
#include <limits>
#include <stdexcept>

namespace qldpc {

void b8_pack_shot(std::span<const Bit> unpacked, std::span<std::uint8_t> packed_out) noexcept {
    const std::size_t num_bits = unpacked.size();
    const std::size_t nbytes = b8_bytes_per_shot(num_bits);
    if (packed_out.size() < nbytes) return;

    std::fill_n(packed_out.data(), nbytes, std::uint8_t{0});
    std::size_t i = 0;
    for (; i + 8u <= num_bits; i += 8u) {
        std::uint8_t byte = 0;
        byte |= static_cast<std::uint8_t>((unpacked[i + 0u] & 1u) << 0u);
        byte |= static_cast<std::uint8_t>((unpacked[i + 1u] & 1u) << 1u);
        byte |= static_cast<std::uint8_t>((unpacked[i + 2u] & 1u) << 2u);
        byte |= static_cast<std::uint8_t>((unpacked[i + 3u] & 1u) << 3u);
        byte |= static_cast<std::uint8_t>((unpacked[i + 4u] & 1u) << 4u);
        byte |= static_cast<std::uint8_t>((unpacked[i + 5u] & 1u) << 5u);
        byte |= static_cast<std::uint8_t>((unpacked[i + 6u] & 1u) << 6u);
        byte |= static_cast<std::uint8_t>((unpacked[i + 7u] & 1u) << 7u);
        packed_out[i >> 3u] = byte;
    }
    if (i < num_bits) {
        std::uint8_t byte = 0;
        for (std::size_t b = 0; i + b < num_bits; ++b) {
            byte |= static_cast<std::uint8_t>((unpacked[i + b] & 1u) << b);
        }
        packed_out[i >> 3u] = byte;
    }
}

void b8_unpack_shot(std::span<const std::uint8_t> packed,
                    std::size_t num_bits,
                    std::span<Bit> unpacked_out) noexcept {
    const std::size_t nbytes = b8_bytes_per_shot(num_bits);
    if (packed.size() < nbytes || unpacked_out.size() < num_bits) return;

    std::size_t i = 0;
    for (; i + 8u <= num_bits; i += 8u) {
        const std::uint8_t byte = packed[i >> 3u];
        unpacked_out[i + 0u] = static_cast<Bit>((byte >> 0u) & 1u);
        unpacked_out[i + 1u] = static_cast<Bit>((byte >> 1u) & 1u);
        unpacked_out[i + 2u] = static_cast<Bit>((byte >> 2u) & 1u);
        unpacked_out[i + 3u] = static_cast<Bit>((byte >> 3u) & 1u);
        unpacked_out[i + 4u] = static_cast<Bit>((byte >> 4u) & 1u);
        unpacked_out[i + 5u] = static_cast<Bit>((byte >> 5u) & 1u);
        unpacked_out[i + 6u] = static_cast<Bit>((byte >> 6u) & 1u);
        unpacked_out[i + 7u] = static_cast<Bit>((byte >> 7u) & 1u);
    }
    if (i < num_bits) {
        const std::uint8_t byte = packed[i >> 3u];
        for (std::size_t b = 0; i + b < num_bits; ++b) {
            unpacked_out[i + b] = static_cast<Bit>((byte >> b) & 1u);
        }
    }
}

B8Table B8Table::allocate(std::size_t num_shots, std::size_t num_bits) {
    B8Table tbl;
    tbl.num_bits       = num_bits;
    tbl.bytes_per_shot = b8_bytes_per_shot(num_bits);
    tbl.num_shots      = num_shots;
    if (tbl.bytes_per_shot > 0 && num_shots > std::numeric_limits<std::size_t>::max() / tbl.bytes_per_shot) {
        throw std::overflow_error("B8Table::allocate: buffer size overflow");
    }
    tbl.data.assign(num_shots * tbl.bytes_per_shot, std::uint8_t{0});
    return tbl;
}

B8Table B8Table::load_file(const std::string& filepath, std::size_t num_bits, std::size_t max_shots) {
    std::ifstream ifs(filepath, std::ios::binary | std::ios::ate);
    if (!ifs.is_open()) {
        throw std::runtime_error("Failed to open .b8 file: " + filepath);
    }
    const std::streampos end_pos = ifs.tellg();
    if (end_pos < 0) {
        throw std::runtime_error("Failed to determine size of .b8 file: " + filepath);
    }
    const std::uint64_t total_bytes = static_cast<std::uint64_t>(end_pos);
    ifs.seekg(0, std::ios::beg);

    const std::size_t bps = b8_bytes_per_shot(num_bits);
    if (bps == 0) {
        if (total_bytes != 0) {
            throw std::runtime_error("Non-empty .b8 file '" + filepath + "' for num_bits=0 (" +
                                     std::to_string(total_bytes) + " bytes)");
        }
        B8Table empty;
        empty.num_bits = num_bits;
        empty.bytes_per_shot = 0;
        empty.num_shots = max_shots;
        return empty;
    }

    if (total_bytes % bps != 0) {
        throw std::runtime_error("Truncated or mismatched .b8 file '" + filepath + "': " +
                                 std::to_string(total_bytes) + " bytes is not a multiple of bytes_per_shot=" +
                                 std::to_string(bps) + " (num_bits=" + std::to_string(num_bits) + ")");
    }

    std::size_t shots = static_cast<std::size_t>(total_bytes / bps);
    if (max_shots > 0 && max_shots < shots) {
        shots = max_shots;
    }

    B8Table tbl = B8Table::allocate(shots, num_bits);
    const std::size_t read_bytes = shots * bps;
    if (read_bytes > 0) {
        if (!ifs.read(reinterpret_cast<char*>(tbl.data.data()), static_cast<std::streamsize>(read_bytes))) {
            throw std::runtime_error("Short read while loading .b8 file: " + filepath);
        }
    }
    return tbl;
}

void B8Table::save_file(const std::string& filepath) const {
    std::ofstream ofs(filepath, std::ios::binary | std::ios::trunc);
    if (!ofs.is_open()) {
        throw std::runtime_error("Failed to open .b8 output file: " + filepath);
    }
    if (!data.empty()) {
        ofs.write(reinterpret_cast<const char*>(data.data()), static_cast<std::streamsize>(data.size()));
        if (!ofs.good()) {
            throw std::runtime_error("Failed while writing .b8 output file: " + filepath);
        }
    }
}

void B8Table::sample_dem_to_b8(const StimDEM& dem,
                               std::size_t num_shots,
                               std::uint64_t seed,
                               B8Table& dets_out,
                               B8Table& obs_out) {
    const std::size_t nd = dem.num_detectors;
    const std::size_t nm = dem.num_mechanisms;
    const std::size_t no = dem.num_observables;

    dets_out = B8Table::allocate(num_shots, nd);
    obs_out  = B8Table::allocate(num_shots, no);

    const Index* __restrict csc_ptr = dem.h.csc_col_ptr().data();
    const Index* __restrict csc_row = dem.h.csc_row_idx().data();

    // Precompute sparse observable columns per mechanism for fast sampling.
    std::vector<std::vector<Index>> obs_cols(nm);
    for (std::size_t r = 0; r < no; ++r) {
        for (std::size_t j = 0; j < nm; ++j) {
            if (dem.l.at(r, j) & 1u) {
                obs_cols[j].push_back(static_cast<Index>(r));
            }
        }
    }

    Xoshiro256StarStar rng(seed);
    for (std::size_t s = 0; s < num_shots; ++s) {
        std::span<std::uint8_t> drow = dets_out.shot_mut(s);
        std::span<std::uint8_t> orow = obs_out.shot_mut(s);
        for (std::size_t j = 0; j < nm; ++j) {
            const double pj = dem.error_probs[j];
            if (pj <= 0.0) continue;
            if (pj >= 1.0 || rng.next_uniform01() < pj) {
                for (Index k = csc_ptr[j]; k < csc_ptr[j + 1]; ++k) {
                    const Index d = csc_row[k];
                    drow[d >> 3u] ^= static_cast<std::uint8_t>(1u << (d & 7u));
                }
                for (Index obs_id : obs_cols[j]) {
                    orow[obs_id >> 3u] ^= static_cast<std::uint8_t>(1u << (obs_id & 7u));
                }
            }
        }
    }
}

} // namespace qldpc

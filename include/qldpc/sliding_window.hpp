#pragma once

#include "qldpc/decoder.hpp"
#include "qldpc/dem_loader.hpp"
#include "qldpc/types.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <vector>

namespace qldpc {

struct SlidingWindowResult {
    bool          converged       = false;
    std::uint32_t windows_run     = 0;
    std::uint32_t total_iters     = 0;
    std::uint32_t total_flips     = 0;
    std::uint32_t stage0_hits     = 0;
    std::uint32_t stage1_hits     = 0;
    std::uint32_t stage2_hits     = 0;
    std::uint32_t stage3a_hits    = 0;
    std::uint32_t stage3b_hits    = 0;
    std::uint32_t stage3c_hits    = 0;
    std::uint32_t feed_hits       = 0;
    std::uint32_t max_cluster_sz  = 0;
    float         confidence_gap  = 0.0f;
};

// Zero-allocation overlapping detector-time Sliding-Window decoder built on top
// of the 4-stage RelayBPDecoder engine.
//
// Each window covers detectors [w_start, w_end) of width W = window_size and
// commits mechanisms whose earliest detector lies in [w_start, c_end) of width
// C = commit_size (final window commits through num_detectors). Committed flips
// XOR both residual_syndrome (including lookahead/boundary edges crossing c_end)
// and predicted logical observables.
//
// All sub-graphs, workspaces, and scratch buffers are pre-allocated once at
// construction; decode() performs ZERO heap allocations.
class SlidingWindowDecoder {
public:
    SlidingWindowDecoder(const StimDEM& dem,
                         std::size_t window_size,
                         std::size_t commit_size,
                         DecoderConfig config = {});

    // Zero-allocation sliding-window decode.
    // obs_out (optional) must have size >= num_observables() when non-empty.
    // corr_out (optional) must have size >= num_mechanisms() when non-empty.
    SlidingWindowResult decode(std::span<const Bit> syndrome,
                               std::span<Bit> obs_out,
                               std::span<Bit> corr_out = {}) noexcept;

    void reseed(std::uint64_t seed) noexcept;

    std::size_t num_detectors()   const noexcept { return num_detectors_; }
    std::size_t num_mechanisms()  const noexcept { return num_mechanisms_; }
    std::size_t num_observables() const noexcept { return num_observables_; }
    std::size_t window_size()     const noexcept { return window_size_; }
    std::size_t commit_size()     const noexcept { return commit_size_; }
    std::size_t num_windows()     const noexcept { return windows_.size(); }

    std::size_t total_working_set_bytes() const noexcept;

private:
    struct Window {
        std::size_t                     w_start = 0;
        std::size_t                     w_end   = 0;
        std::size_t                     c_end   = 0;
        TannerGraph                     graph;
        std::vector<Scalar>             prior_llrs;
        std::vector<Index>              global_mech;
        std::vector<std::uint8_t>       commit_flag;
        std::vector<Bit>                win_syn;
        std::vector<Bit>                win_corr;
        std::unique_ptr<RelayBPDecoder> decoder;
    };

    std::size_t             num_detectors_   = 0;
    std::size_t             num_mechanisms_  = 0;
    std::size_t             num_observables_ = 0;
    std::size_t             window_size_     = 0;
    std::size_t             commit_size_     = 0;

    // Flat read-only copy of global mechanism -> detector (CSC) and -> observable maps.
    std::vector<Index>      csc_ptr_;
    std::vector<Index>      csc_row_;
    std::vector<Index>      obs_ptr_;
    std::vector<Index>      obs_idx_;

    std::vector<Bit>                     residual_syn_;
    std::vector<std::unique_ptr<Window>> windows_;
};

} // namespace qldpc

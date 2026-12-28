#pragma once

#include "qldpc/css_code.hpp"
#include "qldpc/tanner_graph.hpp"
#include "qldpc/types.hpp"

#include <cstddef>
#include <string>
#include <string_view>
#include <vector>

namespace qldpc {

// Parsed Stim Detector Error Model (.dem) for circuit-level non-uniform noise decoding.
// Supports:
//   - `error(p) D0 D1 ... L0 ...` (with optional `^` separators & mod-2 cancellation)
//   - `shift_detectors [ (dx, dy, ...) ] offset`
//   - `repeat N { ... }` blocks (arbitrary nesting)
//   - `detector(...)`, `logical_observable`, `tag`, and `#` comments
// Identical (detector_set, observable_set) mechanisms are merged using XOR probability:
//   p_merged = p1 * (1 - p2) + p2 * (1 - p1).
struct StimDEM {
    std::string         name;
    std::size_t         num_detectors   = 0;
    std::size_t         num_observables = 0;
    std::size_t         num_mechanisms  = 0;
    TannerGraph         h;           // (num_detectors x num_mechanisms) CSR/CSC check matrix
    BinaryMatrix        l;           // (num_observables x num_mechanisms) logical observable matrix
    std::vector<double> error_probs; // Per-mechanism physical error probability p_j
    std::vector<Scalar> prior_llrs;  // Per-mechanism LLR log((1 - p_j) / p_j), clipped

    static StimDEM parse_text(std::string_view text,
                              std::string_view name = "StimDEM",
                              Scalar llr_clip = kDefaultLLRClip);

    static StimDEM load_file(const std::string& filepath,
                             Scalar llr_clip = kDefaultLLRClip);
};

} // namespace qldpc

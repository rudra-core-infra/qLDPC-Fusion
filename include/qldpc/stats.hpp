#pragma once

#include "qldpc/types.hpp"

#include <cstddef>
#include <vector>

namespace qldpc {

// Wilson score confidence interval for binomial proportion k / n.
// Defaults to 95% two-sided interval (z = 1.959963984540054).
ConfidenceInterval wilson_interval(std::size_t successes,
                                   std::size_t total,
                                   double z = 1.959963984540054) noexcept;

// Computes avg, min, p50, p95, p99, max from per-shot durations (in microseconds).
// Sorts the input vector in place for zero extra allocation.
LatencySummary summarize_latencies(std::vector<double>& latencies_us) noexcept;

} // namespace qldpc

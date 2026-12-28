#include "qldpc/stats.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>

namespace qldpc {

ConfidenceInterval wilson_interval(std::size_t successes,
                                   std::size_t total,
                                   double z) noexcept {
    if (total == 0) {
        return {0.0, 0.0};
    }
    if (successes > total) {
        successes = total;
    }
    if (!std::isfinite(z) || z < 0.0) {
        z = 1.959963984540054;
    }
    const double n  = static_cast<double>(total);
    const double p  = static_cast<double>(successes) / n;
    const double z2 = z * z;
    const double denom  = 1.0 + z2 / n;
    const double center = (p + z2 / (2.0 * n)) / denom;
    const double rad    = (z / denom) * std::sqrt((p * (1.0 - p)) / n + z2 / (4.0 * n * n));
    double lower = (successes == 0) ? 0.0 : std::clamp(center - rad, 0.0, 1.0);
    double upper = (successes == total) ? 1.0 : std::clamp(center + rad, 0.0, 1.0);
    return {lower, upper};
}

LatencySummary summarize_latencies(std::vector<double>& latencies_us) noexcept {
    LatencySummary s;
    if (latencies_us.empty()) return s;

    std::sort(latencies_us.begin(), latencies_us.end());
    const std::size_t n = latencies_us.size();
    const double sum = std::accumulate(latencies_us.begin(), latencies_us.end(), 0.0);

    auto pct = [&](double q) -> double {
        const double pos = q * static_cast<double>(n - 1);
        const std::size_t lo = static_cast<std::size_t>(std::floor(pos));
        const std::size_t hi = static_cast<std::size_t>(std::ceil(pos));
        const double frac = pos - static_cast<double>(lo);
        return latencies_us[lo] * (1.0 - frac) + latencies_us[hi] * frac;
    };

    s.avg_us  = sum / static_cast<double>(n);
    s.min_us  = latencies_us.front();
    s.p50_us  = pct(0.50);
    s.p95_us  = pct(0.95);
    s.p99_us  = pct(0.99);
    s.p999_us = pct(0.999);
    s.max_us  = latencies_us.back();
    return s;
}

} // namespace qldpc

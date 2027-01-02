#include "qldpc/sliding_window.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>

namespace qldpc {

SlidingWindowDecoder::SlidingWindowDecoder(const StimDEM& dem,
                                           std::size_t window_size,
                                           std::size_t commit_size,
                                           DecoderConfig config)
    : num_detectors_(dem.num_detectors),
      num_mechanisms_(dem.num_mechanisms),
      num_observables_(dem.num_observables),
      window_size_(window_size),
      commit_size_(commit_size) {
    if (num_detectors_ == 0 || num_mechanisms_ == 0) {
        throw std::invalid_argument("SlidingWindowDecoder: DEM has zero detectors or mechanisms");
    }
    if (window_size_ == 0 || commit_size_ == 0) {
        throw std::invalid_argument("SlidingWindowDecoder: window_size and commit_size must be > 0");
    }
    if (commit_size_ > window_size_) {
        throw std::invalid_argument("SlidingWindowDecoder: commit_size must be <= window_size");
    }
    if (window_size_ > num_detectors_) {
        window_size_ = num_detectors_;
        commit_size_ = std::min(commit_size_, window_size_);
    }

    // Copy flat CSC (mechanism -> detectors) so the decoder owns its immutable topology.
    const auto src_ptr = dem.h.csc_col_ptr();
    const auto src_row = dem.h.csc_row_idx();
    csc_ptr_.assign(src_ptr.begin(), src_ptr.end());
    csc_row_.assign(src_row.begin(), src_row.end());

    // Build flat mechanism -> observable CSR-like index map.
    obs_ptr_.assign(num_mechanisms_ + 1u, 0u);
    for (std::size_t j = 0; j < num_mechanisms_; ++j) {
        std::size_t cnt = 0;
        for (std::size_t r = 0; r < num_observables_; ++r) {
            if (dem.l.at(r, j) & 1u) ++cnt;
        }
        obs_ptr_[j + 1u] = static_cast<Index>(obs_ptr_[j] + cnt);
    }
    obs_idx_.reserve(obs_ptr_[num_mechanisms_]);
    for (std::size_t j = 0; j < num_mechanisms_; ++j) {
        for (std::size_t r = 0; r < num_observables_; ++r) {
            if (dem.l.at(r, j) & 1u) obs_idx_.push_back(static_cast<Index>(r));
        }
    }

    // Precompute minimum detector index for each mechanism.
    std::vector<Index> min_det(num_mechanisms_, kInvalidIndex);
    for (std::size_t j = 0; j < num_mechanisms_; ++j) {
        const Index k0 = csc_ptr_[j];
        const Index k1 = csc_ptr_[j + 1u];
        if (k0 < k1) {
            Index md = csc_row_[k0];
            for (Index k = k0 + 1u; k < k1; ++k) {
                if (csc_row_[k] < md) md = csc_row_[k];
            }
            min_det[j] = md;
        }
    }

    // Bucket mechanisms by min_det for O(M + N) window construction (avoids scanning N per window).
    std::vector<std::size_t> det_mech_ptr(num_detectors_ + 1u, 0u);
    for (std::size_t j = 0; j < num_mechanisms_; ++j) {
        if (min_det[j] != kInvalidIndex && min_det[j] < num_detectors_) {
            ++det_mech_ptr[min_det[j] + 1u];
        }
    }
    for (std::size_t d = 0; d < num_detectors_; ++d) {
        det_mech_ptr[d + 1u] += det_mech_ptr[d];
    }
    std::vector<Index> det_mech_idx(det_mech_ptr[num_detectors_], 0u);
    std::vector<std::size_t> cursor = det_mech_ptr;
    for (std::size_t j = 0; j < num_mechanisms_; ++j) {
        if (min_det[j] != kInvalidIndex && min_det[j] < num_detectors_) {
            det_mech_idx[cursor[min_det[j]]++] = static_cast<Index>(j);
        }
    }

    residual_syn_.assign(num_detectors_, Bit{0});

    std::size_t w_start = 0;
    std::uint64_t win_seed = config.relay.seed;
    while (w_start < num_detectors_) {
        const std::size_t w_end = std::min(w_start + window_size_, num_detectors_);
        const std::size_t c_end = (w_end == num_detectors_) ? num_detectors_ : std::min(w_start + commit_size_, num_detectors_);
        const std::size_t w_len = w_end - w_start;

        auto win = std::make_unique<Window>();
        win->w_start = w_start;
        win->w_end   = w_end;
        win->c_end   = c_end;

        const std::size_t m_beg = det_mech_ptr[w_start];
        const std::size_t m_end = det_mech_ptr[w_end];
        const std::size_t n_local = m_end - m_beg;

        win->global_mech.reserve(n_local);
        win->prior_llrs.reserve(n_local);
        win->commit_flag.reserve(n_local);

        std::vector<std::pair<Index, Index>> edges;
        edges.reserve(n_local * 3u);

        for (std::size_t p = m_beg; p < m_end; ++p) {
            const Index gj = det_mech_idx[p];
            const Index lv = static_cast<Index>(win->global_mech.size());
            win->global_mech.push_back(gj);
            win->prior_llrs.push_back(dem.prior_llrs[gj]);
            win->commit_flag.push_back((min_det[gj] < c_end) ? std::uint8_t{1} : std::uint8_t{0});

            for (Index k = csc_ptr_[gj]; k < csc_ptr_[gj + 1u]; ++k) {
                const Index gd = csc_row_[k];
                if (gd >= w_start && gd < w_end) {
                    edges.emplace_back(static_cast<Index>(gd - w_start), lv);
                }
            }
        }

        win->win_syn.assign(w_len, Bit{0});
        win->win_corr.assign(n_local, Bit{0});

        if (n_local > 0) {
            win->graph = TannerGraph::from_edges(w_len, n_local, edges);
            DecoderConfig wcfg = config;
            wcfg.relay.seed = win_seed;
            win_seed = win_seed * 6364136223846793005ULL + 1442695040888963407ULL;
            win->decoder = std::make_unique<RelayBPDecoder>(win->graph, wcfg);
        }

        windows_.push_back(std::move(win));

        if (w_end == num_detectors_) break;
        w_start += commit_size_;
    }
}

void SlidingWindowDecoder::reseed(std::uint64_t seed) noexcept {
    std::uint64_t s = seed;
    for (auto& win_ptr : windows_) {
        if (win_ptr->decoder) win_ptr->decoder->reseed(s);
        s = s * 6364136223846793005ULL + 1442695040888963407ULL;
    }
}

SlidingWindowResult SlidingWindowDecoder::decode(std::span<const Bit> syndrome,
                                                 std::span<Bit> obs_out,
                                                 std::span<Bit> corr_out) noexcept {
    SlidingWindowResult out{};
    if (syndrome.size() < num_detectors_) return out;

    const bool write_obs  = (!obs_out.empty() && obs_out.size() >= num_observables_);
    const bool write_corr = (!corr_out.empty() && corr_out.size() >= num_mechanisms_);

    for (std::size_t d = 0; d < num_detectors_; ++d) {
        residual_syn_[d] = syndrome[d] & 1u;
    }
    if (write_obs) {
        std::fill_n(obs_out.data(), num_observables_, Bit{0});
    }
    if (write_corr) {
        std::fill_n(corr_out.data(), num_mechanisms_, Bit{0});
    }

    bool all_ok = true;
    bool any_window_decoded = false;
    float min_conf = 1e6f;
    for (auto& win_ptr : windows_) {
        Window& win = *win_ptr;
        const std::size_t w_len = win.w_end - win.w_start;
        const std::size_t c_len = win.c_end - win.w_start;
        bool any_commit_syn = false;
        for (std::size_t r = 0; r < c_len; ++r) {
            const Bit b = residual_syn_[win.w_start + r];
            win.win_syn[r] = b;
            any_commit_syn = any_commit_syn || (b != 0u);
        }
        if (!any_commit_syn) {
            ++out.stage0_hits;
            ++out.windows_run;
            continue;
        }
        for (std::size_t r = c_len; r < w_len; ++r) {
            win.win_syn[r] = residual_syn_[win.w_start + r];
        }

        if (!win.decoder) {
            all_ok = false;
            ++out.windows_run;
            continue;
        }

        const DecodeResult wr = win.decoder->decode(win.win_syn, win.prior_llrs, win.win_corr);
        any_window_decoded = true;
        if (std::isfinite(wr.confidence_gap) && wr.confidence_gap >= 0.0f) {
            if (wr.confidence_gap < min_conf) min_conf = wr.confidence_gap;
        } else {
            min_conf = 0.0f;
        }
        ++out.windows_run;
        out.total_iters += wr.total_iters;
        out.total_flips += wr.total_flips;
        if (wr.max_cluster_sz > out.max_cluster_sz) out.max_cluster_sz = wr.max_cluster_sz;

        switch (wr.stage) {
            case DecodeStage::Stage0:  ++out.stage0_hits; break;
            case DecodeStage::Stage1:  ++out.stage1_hits; break;
            case DecodeStage::Stage2:  ++out.stage2_hits; break;
            case DecodeStage::Stage3a: ++out.stage3a_hits; break;
            case DecodeStage::Stage3b: ++out.stage3b_hits; break;
            case DecodeStage::Stage3c: ++out.stage3c_hits; break;
            case DecodeStage::FEED:    ++out.feed_hits; break;
            default:                   all_ok = false; break;
        }
        if (!wr.converged) all_ok = false;

        // Commit only mechanisms whose earliest detector lies in [w_start, c_end).
        const std::size_t n_local = win.global_mech.size();
        for (std::size_t lv = 0; lv < n_local; ++lv) {
            if (!win.commit_flag[lv] || (win.win_corr[lv] & 1u) == 0u) continue;
            const Index gj = win.global_mech[lv];
            if (write_corr) corr_out[gj] ^= 1u;

            for (Index k = csc_ptr_[gj]; k < csc_ptr_[gj + 1u]; ++k) {
                residual_syn_[csc_row_[k]] ^= 1u;
            }
            if (write_obs) {
                for (Index k = obs_ptr_[gj]; k < obs_ptr_[gj + 1u]; ++k) {
                    obs_out[obs_idx_[k]] ^= 1u;
                }
            }
        }
    }

    // Exact global residual syndrome verification.
    if (all_ok) {
        for (std::size_t d = 0; d < num_detectors_; ++d) {
            if (residual_syn_[d] & 1u) {
                all_ok = false;
                break;
            }
        }
    }
    out.converged = all_ok;
    if (!all_ok) {
        out.confidence_gap = 0.0f;
    } else if (!any_window_decoded) {
        out.confidence_gap = 1e6f;
    } else {
        out.confidence_gap = (std::isfinite(min_conf) && min_conf >= 0.0f) ? min_conf : 0.0f;
    }
    return out;
}

std::size_t SlidingWindowDecoder::total_working_set_bytes() const noexcept {
    std::size_t bytes =
        (csc_ptr_.size() + csc_row_.size() + obs_ptr_.size() + obs_idx_.size()) * sizeof(Index) +
        residual_syn_.size() * sizeof(Bit);
    for (const auto& win_ptr : windows_) {
        const Window& win = *win_ptr;
        bytes += win.prior_llrs.size() * sizeof(Scalar) +
                 win.global_mech.size() * sizeof(Index) +
                 win.commit_flag.size() +
                 (win.win_syn.size() + win.win_corr.size()) * sizeof(Bit);
        if (win.decoder) {
            bytes += win.decoder->memory_footprint().total_working_set_bytes;
        }
    }
    return bytes;
}

} // namespace qldpc

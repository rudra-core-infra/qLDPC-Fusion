#include "qldpc/c_api.h"

#include "qldpc/b8_io.hpp"
#include "qldpc/decoder.hpp"
#include "qldpc/dem_loader.hpp"
#include "qldpc/simd_kernels.hpp"
#include "qldpc/sliding_window.hpp"
#include "qldpc/tanner_graph.hpp"
#include "qldpc/types.hpp"

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <exception>
#include <memory>
#include <mutex>
#include <span>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace {

using namespace qldpc;

void write_err(char* err_buf, size_t err_cap, const std::string& msg) noexcept {
    if (!err_buf || err_cap == 0) return;
    const size_t n = std::min(err_cap - 1u, msg.size());
    std::memcpy(err_buf, msg.data(), n);
    err_buf[n] = '\0';
}

DecoderConfig to_cpp_config(const qldpc_config_t* c) noexcept {
    DecoderConfig cfg{};
    if (!c) return cfg;

    cfg.stage0.enabled             = (c->enable_stage0 != 0u);
    cfg.relay.enabled              = (c->enable_relay != 0u);
    cfg.stage3.enabled             = (c->enable_stage3 != 0u);
    cfg.stage3.enable_bitflip      = (c->enable_bitflip != 0u);
    cfg.stage3.enable_cluster_osd  = (c->enable_cluster_osd != 0u);

    const BPSchedule sched         = (c->layered_schedule != 0u) ? BPSchedule::Layered : BPSchedule::Flooding;
    cfg.stage1.schedule            = sched;
    cfg.relay.schedule             = sched;

    cfg.stage1.max_iter            = c->stage1_max_iter;
    cfg.stage1.stall_limit         = c->stage1_stall_limit;
    cfg.stage1.adaptive_alpha      = (c->adaptive_alpha != 0u);
    cfg.stage1.fixed_alpha         = c->fixed_alpha;
    cfg.stage1.llr_clip            = c->llr_clip;

    cfg.relay.pre_iter             = c->pre_iter;
    cfg.relay.num_sets             = c->num_sets;
    cfg.relay.set_max_iter         = c->set_max_iter;
    cfg.relay.gamma0               = c->gamma0;
    cfg.relay.gamma_min            = c->gamma_min;
    cfg.relay.gamma_max            = c->gamma_max;
    cfg.relay.stop_nconv           = c->stop_nconv;
    cfg.relay.stall_limit          = c->stall_limit;
    cfg.relay.adaptive_budget      = (c->adaptive_budget != 0u);
    cfg.relay.leg_stagnation_limit = c->leg_stagnation_limit;
    cfg.relay.adaptive_alpha       = (c->adaptive_alpha != 0u);
    cfg.relay.fixed_alpha          = c->fixed_alpha;
    cfg.relay.llr_clip             = c->llr_clip;
    cfg.relay.seed                 = c->seed;
    cfg.accuracy_mode              = (c->accuracy_mode != 0u);
    cfg.stage3.osd_cs_order        = c->osd_cs_order;
    cfg.ensemble_size              = (c->ensemble_size > 0u) ? c->ensemble_size : 1u;
    cfg.ensemble_delta             = c->ensemble_delta;
    cfg.coset_marginalization      = (c->coset_marginalization != 0u);
    cfg.consensus_early_stop       = c->consensus_early_stop;
    cfg.race_slice_legs            = c->race_slice_legs;
    cfg.confidence_max_cluster     = c->confidence_max_cluster;
    cfg.confidence_min_margin      = c->confidence_min_margin;
    cfg.stage3.astar_beam_width    = c->astar_beam_width;
    cfg.stage3.astar_max_expansions = (c->astar_max_expansions > 0u) ? c->astar_max_expansions : 128u;
    cfg.enable_feed                = (c->enable_feed != 0u);
    cfg.feed_light_descent         = (c->feed_light_descent != 0u);
    cfg.feed_runs                  = (c->feed_runs > 0u) ? c->feed_runs : 16u;
    cfg.feed_osd_topk              = (c->feed_osd_topk > 0u) ? c->feed_osd_topk : 4u;
    cfg.feed_votes                 = (c->feed_votes > 0u) ? c->feed_votes : 4u;
    cfg.feed_first_iter            = (c->feed_first_iter > 0u) ? c->feed_first_iter : 25u;
    cfg.feed_pert_iter             = (c->feed_pert_iter > 0u) ? c->feed_pert_iter : 15u;
    cfg.feed_delta_skip            = (c->feed_delta_skip > 0.0) ? c->feed_delta_skip : 7.5;
    cfg.feed_class_window          = (c->feed_class_window > 0.0) ? c->feed_class_window : 10.0;
    cfg.feed_expand_limit          = (c->feed_expand_limit > 0.0) ? c->feed_expand_limit : 4.2;
    cfg.feed_entropy_limit         = (c->feed_entropy_limit > 0.0) ? c->feed_entropy_limit : 6.5;
    cfg.feed_max_bfs_states        = (c->feed_max_bfs_states > 0u) ? c->feed_max_bfs_states : 192u;
    if (cfg.enable_feed) {
        // v7.3.0 conservative adaptive confidence-gated early exit on clean Stage-1 convergence.
        // Preserves binary compatibility of qldpc_config_t (pure C++ config fields).
        if (cfg.feed_votes <= 3u && cfg.ensemble_size <= 2u) {
            // feed preset
            cfg.fast_conf_max_iters           = 8u;
            cfg.fast_conf_max_cluster         = 2u;
            cfg.fast_conf_min_margin          = 6.0;
            cfg.fast_conf_min_neighbor_margin = 4.0;
            cfg.fast_cons_min_legs            = 3u;
        } else if (cfg.feed_votes <= 5u && cfg.ensemble_size <= 4u) {
            // challenge preset
            cfg.fast_conf_max_iters           = 6u;
            cfg.fast_conf_max_cluster         = 2u;
            cfg.fast_conf_min_margin          = 8.0;
            cfg.fast_conf_min_neighbor_margin = 5.5;
            cfg.fast_cons_min_legs            = 5u;
        } else {
            // nuclear preset
            cfg.fast_conf_max_iters           = 4u;
            cfg.fast_conf_max_cluster         = 1u;
            cfg.fast_conf_min_margin          = 10.0;
            cfg.fast_conf_min_neighbor_margin = 7.0;
            cfg.fast_cons_min_legs            = 8u;
        }
    }
    return cfg;
}

} // namespace

struct qldpc_decoder {
    struct alignas(64) WorkerSlot {
        std::unique_ptr<qldpc::RelayBPDecoder>       full_dec;
        std::unique_ptr<qldpc::SlidingWindowDecoder> win_dec;
        std::vector<qldpc::Bit>                      det_buf;
        std::vector<qldpc::Bit>                      obs_buf;
        std::vector<qldpc::Bit>                      corr_buf;
        size_t                                       conv_count = 0;
        size_t                                       begin_shot = 0;
        size_t                                       end_shot   = 0;
        std::uint64_t                                job_gen    = 0;
    };

    size_t num_detectors   = 0;
    size_t num_mechanisms  = 0;
    size_t num_observables = 0;
    size_t window_size     = 0;
    size_t commit_size     = 0;
    bool   use_window      = false;

    qldpc::DecoderConfig        cfg_cpp{};
    std::uint64_t               base_seed = 0;
    qldpc::TannerGraph          graph;
    std::vector<qldpc::Scalar>  prior_llrs;
    std::unique_ptr<qldpc::StimDEM> saved_dem;

    // Flat mechanism -> observable map for O(nnz(L)) zero-alloc observable prediction.
    std::vector<qldpc::Index>   obs_ptr;
    std::vector<qldpc::Index>   obs_idx;

    std::unique_ptr<qldpc::RelayBPDecoder>       full_dec;
    std::unique_ptr<qldpc::SlidingWindowDecoder> win_dec;

    // Pre-allocated single-thread scratch buffers (zero heap allocation in decode_one / decode_batch).
    std::vector<qldpc::Bit> det_buf;
    std::vector<qldpc::Bit> obs_buf;
    std::vector<qldpc::Bit> corr_buf;

    // Persistent false-sharing-padded multi-core worker pool (zero allocations after warm-up).
    std::vector<std::unique_ptr<WorkerSlot>> worker_slots;
    std::vector<std::thread>                 worker_threads;
    std::mutex                               pool_mtx;
    std::condition_variable                  pool_cv;
    std::condition_variable                  done_cv;
    std::uint64_t                            current_gen  = 0;
    size_t                                   active_count = 0;
    size_t                                   done_count   = 0;
    bool                                     stop_pool    = false;

    // Read-only pointers for the currently dispatched batch job.
    const uint8_t* job_det_packed = nullptr;
    uint8_t*       job_obs_packed = nullptr;
    float*         job_out_conf   = nullptr;
    size_t         job_det_bps    = 0;
    size_t         job_obs_bps    = 0;

    std::string last_error;

    ~qldpc_decoder() {
        shutdown_pool();
    }

    void shutdown_pool() noexcept {
        if (worker_threads.empty()) return;
        {
            std::lock_guard<std::mutex> lk(pool_mtx);
            stop_pool = true;
            ++current_gen;
        }
        pool_cv.notify_all();
        for (std::thread& t : worker_threads) {
            if (t.joinable()) t.join();
        }
        worker_threads.clear();
        worker_slots.clear();
    }

    void init_from_dem(qldpc::StimDEM dem, const qldpc_config_t* cfg) {
        num_detectors   = dem.num_detectors;
        num_mechanisms  = dem.num_mechanisms;
        num_observables = dem.num_observables;

        cfg_cpp   = to_cpp_config(cfg);
        base_seed = cfg_cpp.relay.seed;
        const uint32_t wsize = cfg ? cfg->window_size : 0u;
        const uint32_t csize = cfg ? cfg->commit_size : 0u;

        det_buf.assign(num_detectors, qldpc::Bit{0});
        obs_buf.assign(num_observables, qldpc::Bit{0});
        corr_buf.assign(num_mechanisms, qldpc::Bit{0});

        if (wsize > 0u) {
            window_size = static_cast<size_t>(wsize);
            commit_size = (csize > 0u) ? static_cast<size_t>(csize)
                                       : std::max<size_t>(1u, window_size / 2u);
            saved_dem = std::make_unique<qldpc::StimDEM>(std::move(dem));
            win_dec = std::make_unique<qldpc::SlidingWindowDecoder>(*saved_dem, window_size, commit_size, cfg_cpp);
            use_window = true;
            return;
        }

        // Build flat mechanism -> observable CSR-like map once.
        obs_ptr.assign(num_mechanisms + 1u, 0u);
        for (size_t j = 0; j < num_mechanisms; ++j) {
            size_t cnt = 0;
            for (size_t r = 0; r < num_observables; ++r) {
                if (dem.l.at(r, j) & 1u) ++cnt;
            }
            obs_ptr[j + 1u] = static_cast<qldpc::Index>(obs_ptr[j] + cnt);
        }
        obs_idx.reserve(obs_ptr[num_mechanisms]);
        for (size_t j = 0; j < num_mechanisms; ++j) {
            for (size_t r = 0; r < num_observables; ++r) {
                if (dem.l.at(r, j) & 1u) obs_idx.push_back(static_cast<qldpc::Index>(r));
            }
        }

        graph = std::move(dem.h);
        prior_llrs = std::move(dem.prior_llrs);
        full_dec = std::make_unique<qldpc::RelayBPDecoder>(graph, cfg_cpp);
        if (num_observables > 0u) {
            full_dec->set_observable_csr(num_observables, obs_ptr, obs_idx);
        }
        use_window = false;
    }

    int decode_with_engine(qldpc::RelayBPDecoder* fdec,
                           qldpc::SlidingWindowDecoder* wdec,
                           std::span<const qldpc::Bit> syn,
                           std::span<qldpc::Bit> obs_out,
                           std::span<qldpc::Bit> corr_out,
                           std::vector<qldpc::Bit>& scratch_corr,
                           float* confidence_out = nullptr) const noexcept {
        if (use_window) {
            const auto wr = wdec->decode(syn, obs_out, corr_out);
            if (confidence_out) *confidence_out = wr.confidence_gap;
            return wr.converged ? 1 : 0;
        }

        const bool need_corr = !corr_out.empty();
        std::span<qldpc::Bit> target_corr = need_corr ? corr_out : std::span<qldpc::Bit>(scratch_corr);
        const auto dr = fdec->decode(syn, prior_llrs, target_corr);
        if (confidence_out) *confidence_out = dr.confidence_gap;

        if (!obs_out.empty() && obs_out.size() >= num_observables) {
            std::fill_n(obs_out.data(), num_observables, qldpc::Bit{0});
            for (size_t j = 0; j < num_mechanisms; ++j) {
                if (target_corr[j] & 1u) {
                    for (qldpc::Index k = obs_ptr[j]; k < obs_ptr[j + 1u]; ++k) {
                        obs_out[obs_idx[k]] ^= 1u;
                    }
                }
            }
        }
        return dr.converged ? 1 : 0;
    }

    int decode_internal(std::span<const qldpc::Bit> syn,
                        std::span<qldpc::Bit> obs_out,
                        std::span<qldpc::Bit> corr_out,
                        float* confidence_out = nullptr) noexcept {
        return decode_with_engine(full_dec.get(), win_dec.get(), syn, obs_out, corr_out, corr_buf, confidence_out);
    }

    void run_slot_range(WorkerSlot& slot) const noexcept {
        const size_t obs_bps = job_obs_bps;
        const size_t det_bps = job_det_bps;
        float* const out_conf = job_out_conf;
        std::span<qldpc::Bit> obs_span = (num_observables > 0)
            ? std::span<qldpc::Bit>(slot.obs_buf)
            : std::span<qldpc::Bit>{};

        size_t local_conv = 0;
        for (size_t s = slot.begin_shot; s < slot.end_shot; ++s) {
            std::span<const uint8_t> d_in(job_det_packed + s * det_bps, det_bps);
            qldpc::b8_unpack_shot(d_in, num_detectors, slot.det_buf);

            if (use_window) slot.win_dec->reseed(base_seed);
            else slot.full_dec->reseed(base_seed);

            float conf_val = 0.0f;
            const int conv = decode_with_engine(
                slot.full_dec.get(), slot.win_dec.get(),
                slot.det_buf, obs_span, {}, slot.corr_buf,
                out_conf ? &conf_val : nullptr);
            local_conv += static_cast<size_t>(conv != 0);
            if (out_conf) out_conf[s] = conf_val;

            if (obs_bps > 0) {
                std::span<uint8_t> o_out(job_obs_packed + s * obs_bps, obs_bps);
                qldpc::b8_pack_shot(obs_span, o_out);
            }
        }
        slot.conv_count = local_conv;
    }

    void ensure_workers(size_t need_threads) {
        if (worker_threads.size() >= need_threads) return;
        const size_t old_n = worker_slots.size();
        worker_slots.reserve(need_threads);
        worker_threads.reserve(need_threads);
        for (size_t tid = old_n; tid < need_threads; ++tid) {
            auto slot = std::make_unique<WorkerSlot>();
            slot->det_buf.assign(num_detectors, qldpc::Bit{0});
            slot->obs_buf.assign(num_observables, qldpc::Bit{0});
            slot->corr_buf.assign(num_mechanisms, qldpc::Bit{0});
            if (use_window) {
                slot->win_dec = std::make_unique<qldpc::SlidingWindowDecoder>(*saved_dem, window_size, commit_size, cfg_cpp);
            } else {
                slot->full_dec = std::make_unique<qldpc::RelayBPDecoder>(graph, cfg_cpp);
                if (num_observables > 0u) {
                    slot->full_dec->set_observable_csr(num_observables, obs_ptr, obs_idx);
                }
            }
            WorkerSlot* slot_ptr = slot.get();
            worker_slots.push_back(std::move(slot));

            worker_threads.emplace_back([this, slot_ptr]() {
                std::uint64_t seen_gen = 0;
                for (;;) {
                    {
                        std::unique_lock<std::mutex> lk(pool_mtx);
                        pool_cv.wait(lk, [&]() {
                            return stop_pool || (current_gen != seen_gen && slot_ptr->job_gen == current_gen);
                        });
                        if (stop_pool) return;
                        seen_gen = current_gen;
                    }
                    run_slot_range(*slot_ptr);
                    {
                        std::lock_guard<std::mutex> lk(pool_mtx);
                        if (++done_count == active_count) {
                            done_cv.notify_one();
                        }
                    }
                }
            });
        }
    }
};

extern "C" {

qldpc_config_t qldpc_default_config(void) {
    qldpc::DecoderConfig d{};
    qldpc_config_t c{};
    c.enable_stage0        = d.stage0.enabled ? 1u : 0u;
    c.enable_relay         = d.relay.enabled ? 1u : 0u;
    c.enable_stage3        = d.stage3.enabled ? 1u : 0u;
    c.enable_bitflip       = d.stage3.enable_bitflip ? 1u : 0u;
    c.enable_cluster_osd   = d.stage3.enable_cluster_osd ? 1u : 0u;
    c.layered_schedule     = (d.stage1.schedule == qldpc::BPSchedule::Layered) ? 1u : 0u;
    c.stage1_max_iter      = d.stage1.max_iter;
    c.stage1_stall_limit   = d.stage1.stall_limit;
    c.adaptive_alpha       = d.stage1.adaptive_alpha ? 1u : 0u;
    c.fixed_alpha          = d.stage1.fixed_alpha;
    c.llr_clip             = d.stage1.llr_clip;
    c.pre_iter             = d.relay.pre_iter;
    c.num_sets             = d.relay.num_sets;
    c.set_max_iter         = d.relay.set_max_iter;
    c.gamma0               = d.relay.gamma0;
    c.gamma_min            = d.relay.gamma_min;
    c.gamma_max            = d.relay.gamma_max;
    c.stop_nconv           = d.relay.stop_nconv;
    c.stall_limit          = d.relay.stall_limit;
    c.adaptive_budget      = d.relay.adaptive_budget ? 1u : 0u;
    c.leg_stagnation_limit = d.relay.leg_stagnation_limit;
    c.window_size          = 0u;
    c.commit_size          = 0u;
    c.accuracy_mode        = d.accuracy_mode ? 1u : 0u;
    c.osd_cs_order         = d.stage3.osd_cs_order;
    c.ensemble_size         = d.ensemble_size;
    c.ensemble_delta        = d.ensemble_delta;
    c.coset_marginalization  = 0u;  /* off in default fast mode */
    c.consensus_early_stop   = 0u;  /* disabled in default fast mode */
    c.race_slice_legs        = d.race_slice_legs;
    c.confidence_max_cluster = d.confidence_max_cluster;
    c.confidence_min_margin  = d.confidence_min_margin;
    c.astar_beam_width       = d.stage3.astar_beam_width;
    c.astar_max_expansions   = d.stage3.astar_max_expansions;
    c.enable_feed            = 0u;
    c.feed_light_descent     = 0u;
    c.feed_runs              = d.feed_runs;
    c.feed_osd_topk          = d.feed_osd_topk;
    c.feed_votes             = d.feed_votes;
    c.feed_first_iter        = d.feed_first_iter;
    c.feed_pert_iter         = d.feed_pert_iter;
    c.feed_delta_skip        = d.feed_delta_skip;
    c.feed_class_window      = d.feed_class_window;
    c.feed_expand_limit      = d.feed_expand_limit;
    c.feed_entropy_limit     = d.feed_entropy_limit;
    c.feed_max_bfs_states    = d.feed_max_bfs_states;
    c.seed                   = d.relay.seed;
    return c;
}

qldpc_config_t qldpc_feed_config(void) {
    qldpc_config_t c         = qldpc_default_config();
    c.enable_feed            = 1u;
    c.feed_light_descent     = 0u;
    c.feed_votes             = 3u;   /* Post-descent consensus early-stop */
    c.feed_delta_skip        = 7.5;
    c.feed_class_window      = 10.0;
    c.feed_expand_limit      = 4.2;
    c.feed_entropy_limit     = 6.5;
    c.feed_max_bfs_states    = 192u;
    c.accuracy_mode          = 1u;
    c.layered_schedule       = 0u;   /* Flooding */
    c.adaptive_budget        = 0u;
    c.adaptive_alpha         = 0u;
    c.fixed_alpha            = 1.0;
    c.ensemble_size          = 2u;   /* PanDEMonium speed+accuracy star */
    c.ensemble_delta         = 1e-4;
    c.race_slice_legs        = 4u;
    c.enable_relay           = 1u;
    c.pre_iter               = 20u;
    c.num_sets               = 20u;  /* ~57% of realtime's 35 legs */
    c.set_max_iter           = 25u;
    c.gamma0                 = 0.10;
    c.gamma_min              = -0.199;
    c.gamma_max              = 0.456;
    c.stop_nconv             = 3u;
    c.leg_stagnation_limit   = 20u;
    c.osd_cs_order           = 4u;
    c.coset_marginalization  = 1u;
    c.consensus_early_stop   = 2u;
    c.astar_beam_width       = 16u;
    c.astar_max_expansions   = 128u;
    return c;
}

qldpc_config_t qldpc_realtime_config(void) {
    qldpc_config_t c         = qldpc_default_config();
    c.enable_feed            = 0u;
    c.feed_light_descent     = 1u;   /* Optional lightweight Stage-2 greedy descent (0 extra BP runs) */
    c.accuracy_mode          = 1u;
    c.layered_schedule       = 0u;   /* Flooding */
    c.adaptive_budget        = 0u;
    c.adaptive_alpha         = 0u;
    c.fixed_alpha            = 1.0;
    c.ensemble_size          = 2u;
    c.ensemble_delta         = 1e-4;
    c.race_slice_legs        = 5u;
    c.pre_iter               = 30u;
    c.num_sets               = 35u;
    c.set_max_iter           = 30u;
    c.gamma0                 = 0.10;
    c.gamma_min              = -0.199;
    c.gamma_max              = 0.456;
    c.stop_nconv             = 5u;
    c.leg_stagnation_limit   = 35u;
    c.osd_cs_order           = 4u;
    c.coset_marginalization  = 1u;
    c.consensus_early_stop   = 2u;
    c.confidence_max_cluster = 2u;
    c.confidence_min_margin  = 4.0;
    c.astar_beam_width       = 16u;
    c.astar_max_expansions   = 128u;
    return c;
}

qldpc_config_t qldpc_challenge_config(void) {
    qldpc_config_t c         = qldpc_default_config();
    c.enable_feed            = 1u;
    c.feed_light_descent     = 0u;
    c.feed_votes             = 5u;   /* Post-descent consensus early-stop */
    c.feed_delta_skip        = 7.5;
    c.feed_class_window      = 10.0;
    c.feed_expand_limit      = 4.2;
    c.feed_entropy_limit     = 6.5;
    c.feed_max_bfs_states    = 192u;
    c.accuracy_mode          = 1u;
    c.layered_schedule       = 0u;   /* Flooding (fixes Layered divergence bug) */
    c.adaptive_budget        = 0u;
    c.adaptive_alpha         = 0u;
    c.fixed_alpha            = 1.0;
    c.ensemble_size          = 4u;   /* Exact v5.0.0 challenge PanDEMonium generator */
    c.ensemble_delta         = 1e-4;
    c.race_slice_legs        = 5u;
    c.enable_relay           = 1u;
    c.pre_iter               = 40u;
    c.num_sets               = 60u;
    c.set_max_iter           = 40u;
    c.gamma0                 = 0.10;
    c.gamma_min              = -0.199;
    c.gamma_max              = 0.456;
    c.stop_nconv             = 10u;
    c.leg_stagnation_limit   = 60u;
    c.osd_cs_order           = 4u;
    c.coset_marginalization  = 1u;
    c.consensus_early_stop   = 2u;
    c.astar_beam_width       = 16u;
    c.astar_max_expansions   = 128u;
    return c;
}

qldpc_config_t qldpc_nuclear_config(void) {
    qldpc_config_t c         = qldpc_default_config();
    c.enable_feed            = 1u;
    c.feed_light_descent     = 0u;
    c.feed_votes             = 7u;   /* Post-descent consensus early-stop */
    c.feed_delta_skip        = 7.5;
    c.feed_class_window      = 10.0;
    c.feed_expand_limit      = 4.2;
    c.feed_entropy_limit     = 6.5;
    c.feed_max_bfs_states    = 192u;
    c.accuracy_mode          = 1u;
    c.layered_schedule       = 0u;   /* Flooding */
    c.adaptive_budget        = 0u;
    c.adaptive_alpha         = 0u;
    c.fixed_alpha            = 1.0;
    c.ensemble_size          = 8u;   /* Exact v5.0.0 nuclear PanDEMonium generator */
    c.ensemble_delta         = 1e-4;
    c.race_slice_legs        = 8u;
    c.enable_relay           = 1u;
    c.pre_iter               = 60u;
    c.num_sets               = 120u;
    c.set_max_iter           = 50u;
    c.gamma0                 = 0.10;
    c.gamma_min              = -0.199;
    c.gamma_max              = 0.456;
    c.stop_nconv             = 15u;
    c.leg_stagnation_limit   = 120u;
    c.osd_cs_order           = 7u;
    c.coset_marginalization  = 1u;
    c.consensus_early_stop   = 3u;
    c.astar_beam_width       = 32u;
    c.astar_max_expansions   = 128u;
    return c;
}

const char* qldpc_version(void) {
    return "7.3.0";
}

const char* qldpc_simd_isa(void) {
    return qldpc::simd::isa_name();
}

qldpc_decoder_t* qldpc_create_from_dem_string(const char* dem_text,
                                              size_t dem_len,
                                              const qldpc_config_t* cfg,
                                              char* err_buf,
                                              size_t err_cap) {
    if (!dem_text) {
        write_err(err_buf, err_cap, "dem_text is NULL");
        return nullptr;
    }
    try {
        const qldpc::Scalar clip = cfg ? cfg->llr_clip : qldpc::kDefaultLLRClip;
        qldpc::StimDEM dem = qldpc::StimDEM::parse_text(std::string_view(dem_text, dem_len), "c_api_dem", clip);
        auto dec = std::make_unique<qldpc_decoder>();
        dec->init_from_dem(std::move(dem), cfg);
        return dec.release();
    } catch (const std::exception& ex) {
        write_err(err_buf, err_cap, ex.what());
        return nullptr;
    }
}

qldpc_decoder_t* qldpc_create_from_dem_file(const char* dem_path,
                                            const qldpc_config_t* cfg,
                                            char* err_buf,
                                            size_t err_cap) {
    if (!dem_path) {
        write_err(err_buf, err_cap, "dem_path is NULL");
        return nullptr;
    }
    try {
        const qldpc::Scalar clip = cfg ? cfg->llr_clip : qldpc::kDefaultLLRClip;
        qldpc::StimDEM dem = qldpc::StimDEM::load_file(std::string(dem_path), clip);
        auto dec = std::make_unique<qldpc_decoder>();
        dec->init_from_dem(std::move(dem), cfg);
        return dec.release();
    } catch (const std::exception& ex) {
        write_err(err_buf, err_cap, ex.what());
        return nullptr;
    }
}

qldpc_decoder_t* qldpc_create_from_csr(size_t num_checks,
                                       size_t num_vars,
                                       const uint32_t* row_ptr,
                                       const uint32_t* col_idx,
                                       const double* prior_llrs,
                                       size_t num_obs,
                                       const uint32_t* obs_row_ptr,
                                       const uint32_t* obs_col_idx,
                                       const qldpc_config_t* cfg,
                                       char* err_buf,
                                       size_t err_cap) {
    if (num_checks == 0 || num_vars == 0 || !row_ptr || !col_idx || !prior_llrs) {
        write_err(err_buf, err_cap, "Invalid NULL or zero-sized CSR arguments");
        return nullptr;
    }
    if (num_obs > 0 && (!obs_row_ptr || !obs_col_idx)) {
        write_err(err_buf, err_cap, "num_obs > 0 requires non-NULL obs_row_ptr and obs_col_idx");
        return nullptr;
    }
    try {
        if (row_ptr[0] != 0u) {
            throw std::invalid_argument("CSR row_ptr[0] must be 0");
        }
        for (size_t r = 0; r < num_checks; ++r) {
            if (row_ptr[r] > row_ptr[r + 1u]) {
                throw std::invalid_argument("CSR row_ptr is not non-decreasing");
            }
        }
        if (num_obs > 0) {
            if (obs_row_ptr[0] != 0u) {
                throw std::invalid_argument("CSR obs_row_ptr[0] must be 0");
            }
            for (size_t r = 0; r < num_obs; ++r) {
                if (obs_row_ptr[r] > obs_row_ptr[r + 1u]) {
                    throw std::invalid_argument("obs_row_ptr is not non-decreasing");
                }
            }
        }
        std::vector<std::pair<qldpc::Index, qldpc::Index>> edges;
        edges.reserve(row_ptr[num_checks]);
        for (size_t r = 0; r < num_checks; ++r) {
            for (uint32_t e = row_ptr[r]; e < row_ptr[r + 1u]; ++e) {
                if (col_idx[e] >= num_vars) {
                    throw std::out_of_range("CSR col_idx out of bounds");
                }
                edges.emplace_back(static_cast<qldpc::Index>(r), col_idx[e]);
            }
        }

        qldpc::StimDEM dem;
        dem.name            = "c_api_csr";
        dem.num_detectors   = num_checks;
        dem.num_mechanisms  = num_vars;
        dem.num_observables = num_obs;
        dem.h = qldpc::TannerGraph::from_edges(num_checks, num_vars, edges);
        dem.prior_llrs.assign(prior_llrs, prior_llrs + num_vars);
        dem.error_probs.assign(num_vars, 0.0);
        dem.l.rows = num_obs;
        dem.l.cols = num_vars;
        dem.l.data.assign(num_obs * num_vars, 0u);
        for (size_t r = 0; r < num_obs; ++r) {
            for (uint32_t e = obs_row_ptr[r]; e < obs_row_ptr[r + 1u]; ++e) {
                if (obs_col_idx[e] >= num_vars) {
                    throw std::out_of_range("obs_col_idx out of bounds");
                }
                dem.l.at(r, obs_col_idx[e]) ^= 1u;
            }
        }

        auto dec = std::make_unique<qldpc_decoder>();
        dec->init_from_dem(std::move(dem), cfg);
        return dec.release();
    } catch (const std::exception& ex) {
        write_err(err_buf, err_cap, ex.what());
        return nullptr;
    }
}

void qldpc_destroy(qldpc_decoder_t* dec) {
    delete dec;
}

size_t qldpc_num_detectors(const qldpc_decoder_t* dec) { return dec ? dec->num_detectors : 0u; }
size_t qldpc_num_mechanisms(const qldpc_decoder_t* dec) { return dec ? dec->num_mechanisms : 0u; }
size_t qldpc_num_observables(const qldpc_decoder_t* dec) { return dec ? dec->num_observables : 0u; }
size_t qldpc_det_bytes_per_shot(const qldpc_decoder_t* dec) { return dec ? qldpc::b8_bytes_per_shot(dec->num_detectors) : 0u; }
size_t qldpc_obs_bytes_per_shot(const qldpc_decoder_t* dec) { return dec ? qldpc::b8_bytes_per_shot(dec->num_observables) : 0u; }
const char* qldpc_last_error(const qldpc_decoder_t* dec) { return dec ? dec->last_error.c_str() : "NULL decoder"; }

void qldpc_reseed(qldpc_decoder_t* dec, uint64_t seed) {
    if (!dec) return;
    dec->base_seed = seed;
    if (dec->use_window) dec->win_dec->reseed(seed);
    else dec->full_dec->reseed(seed);
}

int qldpc_decode_one(qldpc_decoder_t* dec,
                     const uint8_t* det_bits_u8,
                     uint8_t* obs_pred_u8,
                     int* converged_out) {
    return qldpc_decode_one_corr(dec, det_bits_u8, obs_pred_u8, nullptr, converged_out);
}

int qldpc_decode_one_corr(qldpc_decoder_t* dec,
                          const uint8_t* det_bits_u8,
                          uint8_t* obs_pred_u8,
                          uint8_t* corr_out_u8,
                          int* converged_out) {
    if (!dec || !det_bits_u8) return -1;
    if (dec->num_observables > 0 && !obs_pred_u8) return -2;

    std::span<const qldpc::Bit> syn(det_bits_u8, dec->num_detectors);
    std::span<qldpc::Bit> obs_span = obs_pred_u8
        ? std::span<qldpc::Bit>(obs_pred_u8, dec->num_observables)
        : std::span<qldpc::Bit>{};
    std::span<qldpc::Bit> corr_span = corr_out_u8
        ? std::span<qldpc::Bit>(corr_out_u8, dec->num_mechanisms)
        : std::span<qldpc::Bit>{};

    const int conv = dec->decode_internal(syn, obs_span, corr_span);
    if (converged_out) *converged_out = conv;
    return 0;
}

int qldpc_decode_batch(qldpc_decoder_t* dec,
                       size_t num_shots,
                       const uint8_t* det_packed_b8,
                       uint8_t* obs_pred_packed_b8,
                       size_t* out_converged_count) {
    if (!dec) return -1;
    if (num_shots > 0 && !det_packed_b8) return -1;
    if (num_shots > 0 && dec->num_observables > 0 && !obs_pred_packed_b8) return -2;

    const size_t det_bps = qldpc::b8_bytes_per_shot(dec->num_detectors);
    const size_t obs_bps = qldpc::b8_bytes_per_shot(dec->num_observables);
    std::span<qldpc::Bit> obs_span = (dec->num_observables > 0)
        ? std::span<qldpc::Bit>(dec->obs_buf)
        : std::span<qldpc::Bit>{};

    size_t conv_total = 0;
    for (size_t s = 0; s < num_shots; ++s) {
        std::span<const uint8_t> d_in(det_packed_b8 + s * det_bps, det_bps);
        qldpc::b8_unpack_shot(d_in, dec->num_detectors, dec->det_buf);
        const int conv = dec->decode_internal(dec->det_buf, obs_span, {});
        conv_total += static_cast<size_t>(conv != 0);
        if (obs_bps > 0) {
            std::span<uint8_t> o_out(obs_pred_packed_b8 + s * obs_bps, obs_bps);
            qldpc::b8_pack_shot(obs_span, o_out);
        }
    }
    if (out_converged_count) *out_converged_count = conv_total;
    return 0;
}

int qldpc_decode_batch_mt(qldpc_decoder_t* dec,
                          size_t num_shots,
                          const uint8_t* det_packed_b8,
                          uint8_t* obs_pred_packed_b8,
                          size_t* out_converged_count,
                          int num_threads) {
    return qldpc_decode_batch_mt_conf(
        dec, num_shots, det_packed_b8, obs_pred_packed_b8, nullptr, out_converged_count, num_threads);
}

int qldpc_decode_one_conf(qldpc_decoder_t* dec,
                          const uint8_t* det_bits_u8,
                          uint8_t* obs_pred_u8,
                          int* converged_out,
                          float* confidence_out) {
    if (!dec || !det_bits_u8) return -1;
    if (dec->num_observables > 0 && !obs_pred_u8) return -2;

    std::span<const qldpc::Bit> syn(det_bits_u8, dec->num_detectors);
    std::span<qldpc::Bit> obs_span = obs_pred_u8
        ? std::span<qldpc::Bit>(obs_pred_u8, dec->num_observables)
        : std::span<qldpc::Bit>{};

    if (dec->use_window) dec->win_dec->reseed(dec->base_seed);
    else dec->full_dec->reseed(dec->base_seed);

    float conf_val = 0.0f;
    const int conv = dec->decode_internal(syn, obs_span, {}, confidence_out ? &conf_val : nullptr);
    if (converged_out) *converged_out = conv;
    if (confidence_out) *confidence_out = conf_val;
    return 0;
}

int qldpc_decode_batch_mt_conf(qldpc_decoder_t* dec,
                               size_t num_shots,
                               const uint8_t* det_packed_b8,
                               uint8_t* obs_pred_packed_b8,
                               float* out_confidence,
                               size_t* out_converged_count,
                               int num_threads) {
    if (!dec) return -1;
    if (num_shots > 0 && !det_packed_b8) return -1;
    if (num_shots > 0 && dec->num_observables > 0 && !obs_pred_packed_b8) return -2;
    if (num_shots == 0) {
        if (out_converged_count) *out_converged_count = 0u;
        return 0;
    }

    size_t n_threads = 1u;
    if (num_threads <= 0) {
        const unsigned hw = std::thread::hardware_concurrency();
        n_threads = (hw > 0u) ? static_cast<size_t>(hw) : 1u;
    } else {
        n_threads = static_cast<size_t>(num_threads);
    }
    n_threads = std::min<size_t>(n_threads, num_shots);

    const size_t det_bps = qldpc::b8_bytes_per_shot(dec->num_detectors);
    const size_t obs_bps = qldpc::b8_bytes_per_shot(dec->num_observables);

    if (n_threads <= 1u) {
        std::span<qldpc::Bit> obs_span = (dec->num_observables > 0)
            ? std::span<qldpc::Bit>(dec->obs_buf)
            : std::span<qldpc::Bit>{};
        size_t conv_total = 0;
        for (size_t s = 0; s < num_shots; ++s) {
            std::span<const uint8_t> d_in(det_packed_b8 + s * det_bps, det_bps);
            qldpc::b8_unpack_shot(d_in, dec->num_detectors, dec->det_buf);

            if (dec->use_window) dec->win_dec->reseed(dec->base_seed);
            else dec->full_dec->reseed(dec->base_seed);

            float conf_val = 0.0f;
            const int conv = dec->decode_internal(
                dec->det_buf, obs_span, {}, out_confidence ? &conf_val : nullptr);
            conv_total += static_cast<size_t>(conv != 0);
            if (out_confidence) out_confidence[s] = conf_val;
            if (obs_bps > 0) {
                std::span<uint8_t> o_out(obs_pred_packed_b8 + s * obs_bps, obs_bps);
                qldpc::b8_pack_shot(obs_span, o_out);
            }
        }
        if (out_converged_count) *out_converged_count = conv_total;
        return 0;
    }

    // Multi-threaded path: reuse persistent worker pool (zero allocations after warm-up).
    const size_t helper_count = n_threads - 1u; // Calling thread executes slot[0] range directly!
    try {
        dec->ensure_workers(helper_count);
    } catch (const std::exception& ex) {
        dec->last_error = ex.what();
        return -3;
    }

    dec->job_det_packed = det_packed_b8;
    dec->job_obs_packed = obs_pred_packed_b8;
    dec->job_out_conf   = out_confidence;
    dec->job_det_bps    = det_bps;
    dec->job_obs_bps    = obs_bps;

    const size_t base_chunk = num_shots / n_threads;
    const size_t rem        = num_shots % n_threads;
    size_t cursor = 0;

    // Assign calling thread range [0, main_end).
    const size_t main_end = base_chunk + (0u < rem ? 1u : 0u);
    cursor = main_end;

    {
        std::lock_guard<std::mutex> lk(dec->pool_mtx);
        ++dec->current_gen;
        dec->done_count   = 0u;
        dec->active_count = helper_count;
        for (size_t h = 0; h < helper_count; ++h) {
            const size_t len = base_chunk + ((h + 1u) < rem ? 1u : 0u);
            auto& slot = *dec->worker_slots[h];
            slot.begin_shot = cursor;
            slot.end_shot   = cursor + len;
            slot.conv_count = 0u;
            slot.job_gen    = dec->current_gen;
            cursor += len;
        }
    }
    dec->pool_cv.notify_all();

    // Calling thread executes [0, main_end) concurrently with worker pool using main decoder.
    size_t conv_total = 0;
    {
        std::span<qldpc::Bit> obs_span = (dec->num_observables > 0)
            ? std::span<qldpc::Bit>(dec->obs_buf)
            : std::span<qldpc::Bit>{};
        for (size_t s = 0; s < main_end; ++s) {
            std::span<const uint8_t> d_in(det_packed_b8 + s * det_bps, det_bps);
            qldpc::b8_unpack_shot(d_in, dec->num_detectors, dec->det_buf);

            if (dec->use_window) dec->win_dec->reseed(dec->base_seed);
            else dec->full_dec->reseed(dec->base_seed);

            float conf_val = 0.0f;
            const int conv = dec->decode_internal(
                dec->det_buf, obs_span, {}, out_confidence ? &conf_val : nullptr);
            conv_total += static_cast<size_t>(conv != 0);
            if (out_confidence) out_confidence[s] = conf_val;
            if (obs_bps > 0) {
                std::span<uint8_t> o_out(obs_pred_packed_b8 + s * obs_bps, obs_bps);
                qldpc::b8_pack_shot(obs_span, o_out);
            }
        }
    }

    {
        std::unique_lock<std::mutex> lk(dec->pool_mtx);
        dec->done_cv.wait(lk, [&]() { return dec->done_count == dec->active_count; });
    }
    dec->job_out_conf = nullptr;
    for (size_t h = 0; h < helper_count; ++h) {
        conv_total += dec->worker_slots[h]->conv_count;
    }
    if (out_converged_count) *out_converged_count = conv_total;
    return 0;
}

int qldpc_decode_batch_unpacked(qldpc_decoder_t* dec,
                                size_t num_shots,
                                const uint8_t* det_bits_u8,
                                uint8_t* obs_pred_u8,
                                size_t* out_converged_count) {
    if (!dec) return -1;
    if (num_shots > 0 && !det_bits_u8) return -1;
    if (num_shots > 0 && dec->num_observables > 0 && !obs_pred_u8) return -2;

    size_t conv_total = 0;
    for (size_t s = 0; s < num_shots; ++s) {
        std::span<const qldpc::Bit> syn(det_bits_u8 + s * dec->num_detectors, dec->num_detectors);
        std::span<qldpc::Bit> obs_span = (dec->num_observables > 0)
            ? std::span<qldpc::Bit>(obs_pred_u8 + s * dec->num_observables, dec->num_observables)
            : std::span<qldpc::Bit>{};
        const int conv = dec->decode_internal(syn, obs_span, {});
        conv_total += static_cast<size_t>(conv != 0);
    }
    if (out_converged_count) *out_converged_count = conv_total;
    return 0;
}

} // extern "C"

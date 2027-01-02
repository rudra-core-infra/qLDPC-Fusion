#ifndef QLDPC_C_API_H
#define QLDPC_C_API_H

#include <stddef.h>
#include <stdint.h>

#if defined(_WIN32)
  #if defined(QLDPC_BUILD_SHARED)
    #define QLDPC_API __declspec(dllexport)
  #else
    #define QLDPC_API __declspec(dllimport)
  #endif
#elif defined(__GNUC__) || defined(__clang__)
  #define QLDPC_API __attribute__((visibility("default")))
#else
  #define QLDPC_API
#endif

#ifdef __cplusplus
extern "C" {
#endif

typedef struct qldpc_decoder qldpc_decoder_t;

/* Plain-old-data configuration matching qldpc::DecoderConfig. */
typedef struct qldpc_config {
    uint32_t enable_stage0;        /* 0/1 (default 1) */
    uint32_t enable_relay;         /* 0/1 (default 1) */
    uint32_t enable_stage3;        /* 0/1 (default 1) */
    uint32_t enable_bitflip;       /* 0/1 (default 1) */
    uint32_t enable_cluster_osd;   /* 0/1 (default 1) */
    uint32_t layered_schedule;     /* 1 = Layered (default), 0 = Flooding */
    uint32_t stage1_max_iter;      /* default 18 */
    uint32_t stage1_stall_limit;   /* default 5 */
    uint32_t adaptive_alpha;       /* 0/1 (default 1) */
    double   fixed_alpha;          /* default 0.75 */
    double   llr_clip;             /* default 25.0 */
    uint32_t pre_iter;             /* default 6 */
    uint32_t num_sets;             /* default 16 */
    uint32_t set_max_iter;         /* default 18 */
    double   gamma0;               /* default 0.25 */
    double   gamma_min;            /* default -0.30 */
    double   gamma_max;            /* default 0.70 */
    uint32_t stop_nconv;           /* default 1 */
    uint32_t stall_limit;          /* default 4 */
    uint32_t adaptive_budget;      /* 0/1 (default 1) */
    uint32_t leg_stagnation_limit; /* default 2 */
    uint32_t window_size;          /* 0 = full graph; >0 = sliding window detector width W */
    uint32_t commit_size;          /* sliding window commit width C (1 <= C <= W) */
    uint32_t accuracy_mode;          /* 0 = fast default, 1 = multi-solution min-weight Relay voting */
    uint32_t osd_cs_order;           /* 0 = pure OSD-0, >0 = OSD-CS combination sweep order */
    uint32_t ensemble_size;          /* 1 = single unperturbed decoder; >1 = perturbed-prior ensemble */
    double   ensemble_delta;         /* relative probability perturbation amplitude (default 1e-4) */
    uint32_t coset_marginalization;  /* 0 = argmin W_true(e), 1 = degenerate coset Log-Sum-Exp voting */
    uint32_t consensus_early_stop;   /* 0 = disabled; >=2 = early-exit ensemble on unanimous BP consensus */
    uint32_t race_slice_legs;        /* 0 = sequential ensemble; >0 = interleaved PanDEMonium legs/slice */
    uint32_t confidence_max_cluster; /* 0 = disabled; >0 = Stage-1 short-circuit max flipped component size */
    double   confidence_min_margin;  /* 0.0 = disabled; >0 = min |post_llr| margin over flipped mechanisms */
    uint32_t astar_beam_width;       /* 0 = disabled; >0 = Stage-3c Residual Beam-A* beam width (<= 32) */
    uint32_t astar_max_expansions;   /* Stage-3c Residual Beam-A* max detector expansions (default 128) */
    uint32_t enable_feed;            /* 0 = off (fast/realtime default), 1 = FEED-SIMD (arXiv:2612.35012) */
    uint32_t feed_light_descent;     /* 0/1: optional lightweight Stage-2 greedy descent (realtime) */
    uint32_t feed_runs;              /* R: total Flooding BP runs (feed=16, challenge=32, nuclear=48) */
    uint32_t feed_osd_topk;          /* M: cheapest valid OSD-CS candidates kept per run (4/8/12) */
    uint32_t feed_votes;             /* v: class vote threshold for early stopping (4/6/8) */
    uint32_t feed_first_iter;        /* max Flooding BP iters for unperturbed Run 0 (default 25) */
    uint32_t feed_pert_iter;         /* max Flooding BP iters for perturbed runs r>=1 (default 15) */
    double   feed_delta_skip;        /* Stage-4 zero-search gap threshold (default 7.5) */
    double   feed_class_window;      /* Stage-4 competitive class window (default 10.0) */
    double   feed_expand_limit;      /* Stage-4 BFS expansion limit (default 4.2) */
    double   feed_entropy_limit;     /* Stage-4 entropy accumulation limit (default 6.5) */
    uint32_t feed_max_bfs_states;    /* Stage-4 max bounded best-first states (default 192) */
    uint64_t seed;                   /* deterministic RNG seed */
} qldpc_config_t;

/* Return default v7.3.0 fast configuration (enable_feed=0, 0 B FEED overhead). */
QLDPC_API qldpc_config_t qldpc_default_config(void);

/* Return v7.3.0 feed preset (PanDEMonium-FEED: ens=2, race=4, sets=20, v=3, Flooding, OSD-CS=4, Beam-A*=16). */
QLDPC_API qldpc_config_t qldpc_feed_config(void);

/* Return v7.3.0 realtime preset (Flooding ens=2, race=5, conf-gate 2/4.0, coset LSE, feed_light_descent=1, A*=16). */
QLDPC_API qldpc_config_t qldpc_realtime_config(void);

/* Return v7.3.0 challenge preset (exact v5.0.0 challenge PanDEMonium + FEED Stages 2-4, v=5, OSD-CS=4, Beam-A*=16). */
QLDPC_API qldpc_config_t qldpc_challenge_config(void);

/* Return v7.3.0 nuclear preset (exact v5.0.0 nuclear PanDEMonium + FEED Stages 2-4, v=7, OSD-CS=7, Beam-A*=32). */
QLDPC_API qldpc_config_t qldpc_nuclear_config(void);

/* Return library version string ("7.3.0"). */
QLDPC_API const char* qldpc_version(void);

/* Return active SIMD ISA string ("AVX-512F", "AVX2+FMA", "NEON", or "Scalar"). */
QLDPC_API const char* qldpc_simd_isa(void);

/* Create decoder from Stim DEM text buffer. Pass cfg == NULL for defaults. */
QLDPC_API qldpc_decoder_t* qldpc_create_from_dem_string(
    const char* dem_text,
    size_t dem_len,
    const qldpc_config_t* cfg,
    char* err_buf,
    size_t err_cap);

/* Create decoder from Stim DEM file path. Pass cfg == NULL for defaults. */
QLDPC_API qldpc_decoder_t* qldpc_create_from_dem_file(
    const char* dem_path,
    const qldpc_config_t* cfg,
    char* err_buf,
    size_t err_cap);

/*
 * Create decoder from flat CSR parity-check matrix (num_checks x num_vars),
 * per-variable prior LLRs log((1-p_j)/p_j), and optional CSR observable matrix.
 * Set num_obs = 0 and obs_row_ptr/obs_col_idx = NULL if no observables.
 */
QLDPC_API qldpc_decoder_t* qldpc_create_from_csr(
    size_t num_checks,
    size_t num_vars,
    const uint32_t* row_ptr,
    const uint32_t* col_idx,
    const double* prior_llrs,
    size_t num_obs,
    const uint32_t* obs_row_ptr,
    const uint32_t* obs_col_idx,
    const qldpc_config_t* cfg,
    char* err_buf,
    size_t err_cap);

QLDPC_API void qldpc_destroy(qldpc_decoder_t* dec);

QLDPC_API size_t qldpc_num_detectors(const qldpc_decoder_t* dec);
QLDPC_API size_t qldpc_num_mechanisms(const qldpc_decoder_t* dec);
QLDPC_API size_t qldpc_num_observables(const qldpc_decoder_t* dec);
QLDPC_API size_t qldpc_det_bytes_per_shot(const qldpc_decoder_t* dec);
QLDPC_API size_t qldpc_obs_bytes_per_shot(const qldpc_decoder_t* dec);
QLDPC_API const char* qldpc_last_error(const qldpc_decoder_t* dec);
QLDPC_API void qldpc_reseed(qldpc_decoder_t* dec, uint64_t seed);

/*
 * Zero-allocation single-shot decode (unpacked {0,1} bytes).
 * Returns 0 on success, non-zero on invalid arguments.
 * obs_pred_u8 may be NULL if num_observables == 0.
 * converged_out receives 1 if all checks satisfied, 0 otherwise (may be NULL).
 */
QLDPC_API int qldpc_decode_one(
    qldpc_decoder_t* dec,
    const uint8_t* det_bits_u8,
    uint8_t* obs_pred_u8,
    int* converged_out);

/*
 * Zero-allocation single-shot decode also returning full mechanism correction vector.
 * corr_out_u8 (size >= num_mechanisms) may be NULL.
 */
QLDPC_API int qldpc_decode_one_corr(
    qldpc_decoder_t* dec,
    const uint8_t* det_bits_u8,
    uint8_t* obs_pred_u8,
    uint8_t* corr_out_u8,
    int* converged_out);

/*
 * Zero-allocation, zero-Python-loop batch decode using Stim `.b8` little-endian
 * bit-packed detection events and predicted observable buffers.
 *   det_packed_b8      : num_shots * ((num_detectors + 7) / 8) bytes
 *   obs_pred_packed_b8 : num_shots * ((num_observables + 7) / 8) bytes (may be NULL if num_obs == 0)
 * Returns 0 on success, non-zero on invalid arguments.
 */
QLDPC_API int qldpc_decode_batch(
    qldpc_decoder_t* dec,
    size_t num_shots,
    const uint8_t* det_packed_b8,
    uint8_t* obs_pred_packed_b8,
    size_t* out_converged_count);

/*
 * Lock-free multi-core batch decode using Stim `.b8` little-endian bit-packed
 * buffers and std::thread workers (zero OpenMP dependency).
 *   num_threads : 1 = single-threaded, 0 = auto hardware_concurrency, >1 = N workers.
 * Each shot is deterministically reseeded from `base_seed` and its syndrome hash
 * so 1T, NT, chunked, and reversed-order outputs are bit-for-bit identical.
 * Returns 0 on success, non-zero on invalid arguments.
 */
QLDPC_API int qldpc_decode_batch_mt(
    qldpc_decoder_t* dec,
    size_t num_shots,
    const uint8_t* det_packed_b8,
    uint8_t* obs_pred_packed_b8,
    size_t* out_converged_count,
    int num_threads);

/*
 * Zero-allocation batch decode on unpacked {0,1} uint8_t arrays.
 */
QLDPC_API int qldpc_decode_batch_unpacked(
    qldpc_decoder_t* dec,
    size_t num_shots,
    const uint8_t* det_bits_u8,
    uint8_t* obs_pred_u8,
    size_t* out_converged_count);

/*
 * v7.3.0 non-breaking API: zero-allocation single-shot decode also returning
 * calibrated finite non-negative float32 logical gap / decoder confidence.
 * confidence_out may be NULL.
 */
QLDPC_API int qldpc_decode_one_conf(
    qldpc_decoder_t* dec,
    const uint8_t* det_bits_u8,
    uint8_t* obs_pred_u8,
    int* converged_out,
    float* confidence_out);

/*
 * v7.3.0 non-breaking API: lock-free multi-core Stim `.b8` batch decode also
 * writing per-shot finite non-negative float32 confidence scores.
 * out_confidence (size >= num_shots) may be NULL.
 */
QLDPC_API int qldpc_decode_batch_mt_conf(
    qldpc_decoder_t* dec,
    size_t num_shots,
    const uint8_t* det_packed_b8,
    uint8_t* obs_pred_packed_b8,
    float* out_confidence,
    size_t* out_converged_count,
    int num_threads);

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* QLDPC_C_API_H */

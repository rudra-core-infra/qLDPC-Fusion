# Forensic Core Audit Report (`qLDPC-Fusion` v7.1.0)

## Pass 2 Forensic Bug-Fix Ledger (Batches 1–3)

### Batch 1 — P0 Soundness Fixes (`F-01`..`F-05`) — **FIXED**
| ID | Severity | Location | Resolution |
|---|---|---|---|
| **F-01** | P0 | `include/qldpc/feed.hpp`, `src/feed.cpp` (`feed_disjoint_recombine`) | Snapshotted both parent candidates (`frag_words_a`, `frag_words_b`) into pre-allocated workspace buffers before calling `feed_insert_candidate()` in Direction A so pool eviction never corrupts Direction B or later `ib` iterations. Added delta-syndrome verification (`frag_det_parity`) with `assert` and runtime guard preserving `H * e == s`. |
| **F-02** | P0 | `src/feed.cpp` (`feed_insert_candidate`) | Reserved/evicted pool slot *before* mutating `fws.classes` so rejected inserts when the pool is full of saddles never create phantom classes. |
| **F-03** | P0 | `include/qldpc/feed.hpp`, `src/feed.cpp`, `src/decoder.cpp` | Orphans `pool_meta[s].class_id = kInvalidIndex` on class eviction, returns `*class_replaced_out = true`, and clears `feed_class_member_mask[cid]` in `decoder.cpp`. |
| **F-04** | P0 | `src/feed.cpp` (`feed_insert_candidate`) | Rebuilds `pool_seen` from live `pool_meta[0..pool_count)` entries upon eviction so deduplication stays intact past 512 inserts/evictions. |
| **F-05** | P0 | `include/qldpc/sliding_window.hpp`, `src/sliding_window.cpp` | Added `stage3c_hits`, `feed_hits`, and explicit `DecodeStage::Stage3c` / `DecodeStage::FEED` cases so sliding-window decoding treats both stages as converged. |

### Batch 2 — P1 Fixes (`F-06`..`F-11`) — **FIXED**
| ID | Severity | Location | Resolution |
|---|---|---|---|
| **F-06** | P1 | `src/feed.cpp` (`feed_greedy_valley_descent`) | Added explicit `q_count` circular queue counter eliminating `q_head == q_tail` full-vs-empty ambiguity when all `n` faults are active. |
| **F-07** | P1 | `src/decoder.cpp`, `src/c_api.cpp`, `include/qldpc/c_api.h` | Moved `ws_.rng.reseed(base_shot_seed)` outside `if (acc_mode)` and removed shot-index seeding (`kDetSeedSalt` / `shot_deterministic_seed`) so fast mode is bit-exact across `single == batch == unpacked == MT(1) == MT(N) == chunked == reversed`. |
| **F-08** | P1 | `src/decoder.cpp`, `src/c_api.cpp`, `tests/test_f08_sinter.py` | Verified Sinter fast-mode `chunk_size` (`0, 1, 17, 64`), thread-count (`1, 4`), and reversed-order bit-exact determinism in both pure-bytes and NumPy paths. |
| **F-09** | P1 | `src/c_api.cpp` (`qldpc_create_from_csr`) | Validated `row_ptr[0] == 0`, `row_ptr` monotonicity, `obs_row_ptr[0] == 0`, and `obs_row_ptr` monotonicity *before* `edges.reserve(row_ptr[num_checks])` or indexing `col_idx`/`obs_col_idx`. |
| **F-10** | P1 | `src/dem_loader.cpp` (`execute_dem_block`) | Tracked exact matching `close_col` in multi-line repeat blocks and executed trailing directives after closing `}` once outside the repeat loop for both inline and multi-line `repeat` blocks (including nested blocks sharing the closing line). |
| **F-11** | P1 | `src/dem_loader.cpp` (`execute_dem_block`) | Added `uint64_t` addition-overflow and `>= kInvalidIndex` checks throwing `std::overflow_error` in `detector` and `logical_observable`. |

### Batch 3 — P2/P3 Polish (`F-12`..`F-18`, `F-20`..`F-22`) — **FIXED**
| ID | Severity | Location | Resolution |
|---|---|---|---|
| **F-12** | P2 | `src/decoder.cpp` (`run_stage3c_residual_beam_astar`) | Shared a single non-negative `astar_step_cost(j)` lambda (`std::max(0.05, true_prior_d[j] - 0.25 * std::max(0.0, -bp_post[j]))`) for both `astar_min_inc_llr[d]` and `step_cost`, removing `std::fabs` so the heuristic remains strictly admissible when `p > 0.5` (`true_prior_d[j] < 0`). |
| **F-13** | P2 | `src/decoder.cpp` (`feed_lower_and_insert`, `feed_consensus_reached`) | Widened `feed_class_member_mask` to zero-alloc fixed `uint64_t[kMaxClasses][2]` (128 members) with `member < 128` overflow guard, eliminating `member & 63u` modulo aliasing for `ensemble_size > 64`. |
| **F-14** | P2 | `src/main.cpp` | Propagated CLI `--seed` into `opts.decoder.relay.seed` after argument parsing so `--batch-b8 --dets-b8 --seed <N>` controls the decoder seed regardless of `--preset` flag order. |
| **F-15** | P2 | `src/main.cpp` | Added `parse_u64_cli()` (rejecting leading `-` and trailing garbage) for `--shots`, `--max-errors`, `--warmup`, `--num-rounds`, `--window-size`, `--commit-size`, and `--seed`; added `parse_threads_cli()` rejecting `--threads < 0` while preserving `0 = auto`. |
| **F-16** | P2 | `src/main.cpp`, `src/benchmark.cpp` | Added `json_escape()` for `dem.name`, `code_name`, `config_label`, `hot_cache_tier`, and `total_cache_tier`. Replaced raw enum integer comparison in `worst_stage()` with explicit `stage_severity_rank()`. Changed unmeasured `"zero_alloc_verified": true` to `false` in CLI self-test and benchmark JSON. |
| **F-17** | P2 | `python/qldpc_fusion/sinter_decoder.py` | Initialized `self._handle = 0` / `self._lib = lib` at the start of `QLDPCFusionCompiledDecoder.__init__` so `__del__` never raises `AttributeError` (and assigned `handle` before validation to avoid leaking). Validated `0 <= n_threads <= 2**31 - 1`. Short-circuited `num_shots == 0` before checking `det_bytes_per_shot == 0` in both the pure-bytes fallback and `decode_via_files()`. |
| **F-18** | P2 | `src/dem_loader.cpp` (`parse_prob_in_parens`, `add_mechanism`, `parse_text`) | Replaced `std::stod` with `std::strtod` so subnormal underflow (e.g. `1e-400`, `errno == ERANGE && p == 0.0`) returns `0.0` cleanly. Erased XOR-cancelled zero-probability entries from `mech_probs` and extracted unique active entries in `parse_text()` (so cancel-then-readd emits exactly one mechanism). |
| **F-20** | P3 | `src/b8_io.cpp` (`B8Table::load_file`) | Rejected non-empty `.b8` files (`total_bytes != 0`) when `bps == 0` (`num_bits == 0`). |
| **F-21** | P3 | `CMakeLists.txt` | Scoped `-march=native` to `PRIVATE $<$<CONFIG:Release>:-march=native>` guarded by `QLDPC_NATIVE_OPT AND NOT QLDPC_PORTABLE` so it never leaks to downstream targets and supports multi-config generators. |
| **F-22** | P3 | `src/decoder.cpp` (Stage-0 fast path) | Computed `res.best_weight` using `clip_d(prior_llrs[matched_v], clip_d_v)` in full FP64 instead of truncating through `MsgScalar` (`float`). Removed the now-unused local `MsgScalar clip`. |

### Explicitly Skipped Items
- **F-19 (Skipped by design):** `src/c_api.cpp` `> 0.0` guards MUST remain as-is because zero-initialized C structs (`qldpc_config_t cfg = {0};`) rely on `0.0` as the default sentinel.
- **F-23 (Skipped by design):** `simd_kernels.hpp` direct-call NaN divergence is unreachable through `decode()` (inputs are NaN/Inf-safe clipped before entering SIMD kernels); no NaN branches were added to SIMD hot kernels.

### Pass 2 Final Verified Checks
- **Release (`AVX-512F`, `-std=c++20 -O3 -march=native -DNDEBUG -fno-math-errno -Wall -Wextra -Wpedantic -Wshadow -Werror -fPIC`):** `all shared` built with **0 warnings**; C++ tests **1,353 passed, 0 failed**; `tests/test_f08_sinter.py` **19 passed, 0 failed**; `tests/test_batch3_py.py` **29 passed, 0 failed**; `scripts/qldpc_sinter.py --self-test` **5/5 presets passed**.
- **Portable (`QLDPC_PORTABLE=1`, `Scalar`, `-Werror`):** `all shared` built with **0 warnings**; C++ tests **1,353 passed, 0 failed**; `tests/test_f08_sinter.py` **19 passed, 0 failed**; `tests/test_batch3_py.py` **29 passed, 0 failed**; `scripts/qldpc_sinter.py --self-test` **5/5 presets passed**.
- **ASan + UBSan + LSan (`Scalar`, `-DQLDPC_DISABLE_CUSTOM_NEW -O1 -g -fno-omit-frame-pointer -fsanitize=address,undefined -Wall -Wextra -Wpedantic -Wshadow -Werror`):** **0 warnings, 0 errors, 0 leaks**, **1,353 passed, 0 failed**.

---

## v7.1.0 Scope (`PanDEMonium-FEED`)
Surgical architectural fix upgrading `qLDPC-Fusion` from v7.0.0 (`FEED-SIMD`) to **v7.1.0 (`PanDEMonium-FEED`)** — implementing **FEED Section III.3 Hybrid-FEED**: removing the regressed standalone `run_feed_decode()` bypass (15–25 iter Flooding-BP + Cluster-OSD) and routing ALL FEED-enabled presets (`feed`, `challenge`, `nuclear`) through the verified **v5.0.0 Interleaved PanDEMonium + Flooding AVX-512F + OSD-CS + Residual Beam-A*** generator, passing every valid candidate through **FEED Stages 2–4** (Greedy Valley Descent before downstream scoring, post-descent consensus early-stop, Disjoint-Fragment Recombination, and Low-Temperature Free Energy Selector $F_\ell = E_\ell - S_\ell$).

## v7.1.0 Upgrades & Fixes
| Area | Change / Fix |
|---|---|
| **Bypass Removal** | Deleted dead `solve_local_gf2_osd_cs_topk()` and standalone `run_feed_decode()` (823 lines) from `include/qldpc/decoder.hpp` & `src/decoder.cpp`. Removed the `if (config_.enable_feed) return run_feed_decode(...)` early return. |
| **Unified `PanDEMonium-FEED` Helpers** | Added `compute_feed_obs()` (fixing subtle `obs_hash` mismatch vs v7.0.0 to match `src/feed.cpp`: `0xCBF29CE484222325ULL ^ splitmix64_mix(om_out)`), `feed_lower_and_insert()` (Stage-2 Greedy Valley Descent + pool $C$ insertion + class votes / `min_energy_votes` / `feed_class_member_mask` tracking), and `feed_finalize()` (Stage-3 `feed_disjoint_recombine(..., 12u)` + Stage-4 `feed_select_free_energy(..., Δ=7.5)` returning `DecodeStage::FEED`). Wired into both `record_ens_candidate()` (ensemble path) and `record_solution()` (single-decoder path) *before* `W_true(e)` / `sol_hash_table` / `coset_table`. |
| **Post-Descent Consensus Early-Stop & Gate Guard** | Added `feed_consensus_reached()` requiring `classes[best_cid].votes >= config_.feed_votes` AND `std::popcount(feed_class_member_mask[best_cid]) >= std::min(eff_ens, 2u)` inside both Interleaved Racing Phase B and Sequential Ensemble loops. Guarded Cluster-Norm Confidence Switching Gate with `!use_feed` so FEED presets never bypass Stages 2–4. |
| **Exact v7.1.0 Presets & Version Bump** | `fast` (untouched, 0 B FEED overhead); `realtime` (exact v7.0.0 behavior: `enable_feed=0, feed_light_descent=1`); `feed` (`enable_feed=1, feed_votes=3, ensemble_size=2, race_slice_legs=4, pre_iter=20, num_sets=20, set_max_iter=25, stop_nconv=3, leg_stagnation_limit=20, osd_cs_order=4, coset_marginalization=1, consensus_early_stop=2, astar_beam_width=16`); `challenge` (exact v5.0.0 `challenge` generator + `enable_feed=1, feed_votes=5`); `nuclear` (exact v5.0.0 `nuclear` generator + `enable_feed=1, feed_votes=7`). Updated C ABI, CLI, Python/Sinter, `CMakeLists.txt`, `setup.py`, `pyproject.toml` (`AGPL-3.0-only`), `CITATION.cff`, and `.github/workflows/wheels.yml` to `7.1.0`. |
| **Unit Test Coverage (`tests/test_decoder.cpp`)** | Added check 8b verifying `feed_plan().num_w3 > 0 && feed_plan().num_w4 > 0` and `verify_invariants()` on `data/rotated_surface_d5_r5.dem`, plus `challenge` routing multiple valid lowered candidates into FEED Stages 2–4 with `race_interleaved == true`. Updated check 9 to verify seamless Beam-A* fallback when pool $C$ is empty. |

## v7.1.0 Verified Checks
- **Release (`AVX-512F`, `-std=c++20 -O3 -march=native -DNDEBUG -fno-math-errno -Wall -Wextra -Wpedantic -Wshadow -fPIC`)**: `make -j` & `make shared` built with **0 warnings**; `make test` passed **520 passed, 0 failed**.
- **AVX2 (`-std=c++20 -O3 -mavx2 -mfma -DNDEBUG -fno-math-errno -Wall -Wextra -Wpedantic -Wshadow`)**: built with **0 warnings**; **520 passed, 0 failed**.
- **AddressSanitizer + UndefinedBehaviorSanitizer + LeakSanitizer (`Scalar`, `-O1 -g -fno-omit-frame-pointer -fsanitize=address,undefined -DQLDPC_DISABLE_CUSTOM_NEW -Wall -Wextra -Wpedantic -Wshadow -pthread`, `ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 UBSAN_OPTIONS=print_stacktrace=1:halt_on_error=1`)**: built with **0 warnings**; **520 passed, 0 failed, 0 ASan/UBSan/LSan errors, 0 leaks**.
- **Portable Shared Build (`QLDPC_PORTABLE=1 make clean shared`, omitting `-march=native`)**: built with **0 warnings**.
- **Zero Heap Allocations** verified inside `decode()` across `fast`, `realtime`, `feed`, `challenge`, and `nuclear`; `fast` allocates 0 B for all FEED buffers.
- **Python, CLI & Packaging Verification**: `scripts/qldpc_sinter.py --self-test`, `scripts/verify.py`, `py_compile`, and `tomllib` SPDX parse of `pyproject.toml` (`version = "7.1.0"`, `license = "AGPL-3.0-only"`) all passed (`SIMD=AVX-512F`, all 6 `custom_decoders()` exports verified, `chunk==rev==single==1T==2T` bit-for-bit across `feed`, `realtime`, `challenge`, and `nuclear`). Note: `stim`, `build`, and `setuptools` are not installed in this container VM, so live `sdist` generation was not executed locally (wheel/sdist build is configured in `.github/workflows/wheels.yml`).

## v7.1.0 Measured Surface d5 `.b8` Benchmarks (Container VM, `AVX-512F`, `-O3 -march=native`, 1,000 shots, `seed=20261228`)
`data/rotated_surface_d5_r5.dem` (`60 det / 176 mechs / 1 obs`, `num_rounds=5`):

| Preset (Threads) | Wall (s) | Shots/s | Conv% | LER (Errs/1k) | Wilson 95% CI | avg (µs) | p50 (µs) | p95 (µs) | p99 (µs) | p99.9 (µs) | max (µs) |
|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|
| `fast` (1T) | 0.004337 | 230,595.56 | 100.00% | 0.010000 (10) | `[0.005441, 0.018309]` | 4.206 | 0.240 | 13.520 | 88.115 | 167.312 | 220.989 |
| `realtime` (1T) | 0.058892 | 16,980.13 | 100.00% | 0.016000 (16) | `[0.009872, 0.025832]` | 58.797 | 0.260 | 346.462 | 690.828 | 2,618.267 | 16,017.384 |
| `feed` (1T) | 0.069090 | 14,473.86 | 100.00% | 0.014000 (14) | `[0.008358, 0.023362]` | 68.987 | 0.270 | 254.625 | 524.956 | 820.968 | 1,067.586 |
| `challenge` (1T) | 0.122288 | 8,177.44 | 100.00% | 0.015000 (15) | `[0.009111, 0.024601]` | 122.163 | 0.310 | 501.484 | 1,062.114 | 2,146.179 | 2,898.924 |
| `challenge` (2T) | 0.074093 | 13,496.59 | 100.00% | 0.015000 (15) | `[0.009111, 0.024601]` | 122.955 | 0.320 | 501.081 | 926.125 | 3,565.013 | 6,664.053 |
| `nuclear` (1T) | 0.177770 | 5,625.24 | 100.00% | 0.016000 (16) | `[0.009872, 0.025832]` | 177.651 | 0.330 | 593.584 | 1,358.673 | 3,286.038 | 3,811.644 |

---

## v7.0.0 History & Audit Details (`FEED-SIMD`)
Audit of the v7.0.0 upgrades (`include/qldpc/feed.hpp`, `src/feed.cpp`, `include/qldpc/types.hpp`, `include/qldpc/simd_kernels.hpp`, `include/qldpc/decoder.hpp`, `src/decoder.cpp`, `src/benchmark.cpp`, `include/qldpc/c_api.h`, `src/c_api.cpp`, `src/main.cpp`, `Makefile`, `CMakeLists.txt`, `setup.py`, `pyproject.toml`, `CITATION.cff`, `.github/workflows/wheels.yml`, `python/qldpc_fusion/`, `scripts/qldpc_sinter.py`, `scripts/verify.py`, `tests/test_decoder.cpp`) replacing the regressed v6.0.0 `WideBP-SIMD` pruning path (deleted `include/qldpc/widebp.hpp`, `src/widebp.cpp`) with **`FEED-SIMD`** (arXiv:2612.35012, Dec 2026) while preserving v6.0.0 `AGPL-3.0-only` dual licensing, wheel CI packaging, zero heap allocations across all presets, ASan/UBSan/LSan cleanliness, and portable builds.

## v7.0.0 Upgrades
| Area | Change / Fix |
|---|---|
| **WideBP Removal** | Removed `include/qldpc/widebp.hpp`, `src/widebp.cpp`, `widebp_check_update_16`/`widebp_var_update_16`, and all WideBP hot-path branches (`challenge`, `nuclear`, `widebp`). Preserved v5.0.0 Flooding AVX-512F FP32 BP + Interleaved PanDEMonium + Cluster-Norm Gate + Residual Beam-A*. |
| **Offline $S_\text{DEM}^{(3)} \cup S_\text{DEM}^{(4)}$ Discovery (`FeedPlan`)** | Added `include/qldpc/feed.hpp` & `src/feed.cpp`. Discovers weight-3 and paired exact-1-fault weight-4 DEM stabilizers (deduped, capped at 65,536) with exact detector/observable XOR verification, CSR `fault_to_stabs` adjacency, and 64-bit Zobrist keys. |
| **FEED Stages 1–4 (`run_feed_decode`)** | Natural LLR energy units ($E(e)=\sum w_j e_j$, $T_\text{eff}=1$). Stage 1: multi-class perturbed Flooding BP (`Run 0`: 25 iters $\alpha=0.85$; `r>=1`: 15 iters cycling $(\alpha,\sigma)$) + anti-false-convergence (`num_detectors<=1024`) + top-$M$ OSD-CS fallback (`solve_local_gf2_osd_cs_topk()`). Stage 2: zero-alloc $S_\text{DEM}^{(3)} \cup S_\text{DEM}^{(4)}$ Greedy Valley Descent (`maybe_light_descent()` also wired into `realtime`). Stage 3: disjoint-fragment recombination. Stage 4: Free Energy selector ($F_\ell=E_\ell-S_\ell$, `delta_skip=7.5`, `class_window=10.0`, `expand_limit=4.2`, `entropy_limit=6.5`, max 192 BFS states) with seamless **Residual Beam-A*** tail fallback when pool $C$ is empty. **0 B** allocated when `!enable_feed && !feed_light_descent`. |
| **Presets, C ABI, CLI & Python/Sinter** | Added `DecodeStage::FEED = 7`, 12 FEED config fields, `qldpc_feed_config()`, `--feed*` / `--preset feed` CLI flags, and replaced `"qldpc_fusion_widebp"` with `"qldpc_fusion_feed"` (6 Sinter decoders total). Presets: `fast` (untouched, 0 B), `realtime` (v5.0.0 fast path + `feed_light_descent=1`, `enable_feed=0`), `feed` (`R=16, M=4, v=4, osd_cs_order=4, astar_beam=16`), `challenge` (`R=32, M=8, v=6, osd_cs_order=4, astar_beam=16`), `nuclear` (`R=48, M=12, v=8, osd_cs_order=7, astar_beam=32`). Bumped version strings to `7.0.0`. |
| **Bug Fixed During Verification** | Guarded `run_osd_cs_topk()` call in `run_feed_decode()` with `config_.stage3.enabled && config_.stage3.enable_cluster_osd` so disabling Cluster OSD cleanly exercises the empty-pool -> Stage-3c Residual Beam-A* fallback path. |

## v7.0.0 Verified Checks
- **Release (`AVX-512F`, `-std=c++20 -O3 -march=native -DNDEBUG -fno-math-errno -Wall -Wextra -Wpedantic -Wshadow -fPIC`)**: `make -j` & `make shared` built with **0 warnings**; `make test` passed **519 passed, 0 failed**.
- **AVX2 (`-std=c++20 -O3 -mavx2 -mfma -DNDEBUG -fno-math-errno -Wall -Wextra -Wpedantic -Wshadow`)**: built with **0 warnings**; **519 passed, 0 failed**.
- **AddressSanitizer + UndefinedBehaviorSanitizer + LeakSanitizer (`Scalar`, `-O1 -g -fno-omit-frame-pointer -fsanitize=address,undefined -DQLDPC_DISABLE_CUSTOM_NEW -Wall -Wextra -Wpedantic -Wshadow -pthread`, `ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 UBSAN_OPTIONS=print_stacktrace=1:halt_on_error=1`)**: built with **0 warnings**; **519 passed, 0 failed, 0 ASan/UBSan/LSan errors, 0 leaks**.
- **Portable Shared Build (`QLDPC_PORTABLE=1 make clean shared`, omitting `-march=native`)**: built with **0 warnings**.
- **Zero Heap Allocations** verified inside `decode()` across `fast`, `realtime`, `feed`, `challenge`, and `nuclear`; `fast` allocates 0 B for all FEED buffers.
- **Python, CLI & Packaging Verification**: `scripts/qldpc_sinter.py --self-test`, `scripts/verify.py`, `py_compile`, and `tomllib` SPDX parse of `pyproject.toml` (`version = "7.0.0"`, `license = "AGPL-3.0-only"`) all passed (`SIMD=AVX-512F`, all 6 `custom_decoders()` exports verified, `chunk==rev==single==1T==2T` bit-for-bit across `feed`, `realtime`, `challenge`, and `nuclear`). Note: `stim`, `build`, and `setuptools` are not installed in this container VM, so live `sdist` generation was not executed locally (wheel/sdist build is configured in `.github/workflows/wheels.yml`).

## v7.0.0 Measured Surface d5 `.b8` Benchmarks (Container VM, `AVX-512F`, `-O3 -march=native`, 1,000 shots, 1T)
`data/rotated_surface_d5_r5.dem` (`60 det / 176 mechs / 1 obs`):

| Preset | Wall (s) | Shots/s | Conv% | LER (Errs/1k) | Wilson 95% CI | avg (µs) | p50 (µs) | p95 (µs) | p99 (µs) | p99.9 (µs) | max (µs) |
|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|
| `fast` | 0.006210 | 161,030.18 | 100.00% | 0.010000 (10) | `[0.005441, 0.018309]` | 6.114 | 0.335 | 12.989 | 130.687 | 195.434 | 1,178.032 |
| `realtime` | 0.054232 | 18,439.45 | 100.00% | 0.015000 (15) | `[0.009111, 0.024601]` | 54.112 | 0.385 | 371.021 | 586.300 | 1,087.692 | 11,450.550 |
| **`feed`** | **0.022051** | **45,350.36** | **100.00%** | **0.013000 (13)** | `[0.007613, 0.022114]` | **21.929** | **0.290** | **75.615** | **301.438** | **500.773** | **528.316** |
| `challenge` | 0.028219 | 35,436.92 | 100.00% | 0.013000 (13) | `[0.007613, 0.022114]` | 28.095 | 0.315 | 70.336 | 494.668 | 638.081 | 685.821 |
| `nuclear` | 0.034382 | 29,084.79 | 100.00% | 0.013000 (13) | `[0.007613, 0.022114]` | 34.248 | 0.305 | 68.910 | 648.780 | 921.416 | 1,143.355 |

---

## v6.0.0 History & Audit Details
Audit of the v6.0.0 upgrades (`include/qldpc/types.hpp`, `include/qldpc/widebp.hpp`, `src/widebp.cpp`, `include/qldpc/simd_kernels.hpp`, `include/qldpc/decoder.hpp`, `src/decoder.cpp`, `src/benchmark.cpp`, `include/qldpc/c_api.h`, `src/c_api.cpp`, `src/main.cpp`, `Makefile`, `CMakeLists.txt`, `setup.py`, `pyproject.toml`, `MANIFEST.in`, `LICENSE`, `CITATION.cff`, `.github/workflows/wheels.yml`, `python/qldpc_fusion/`, `scripts/qldpc_sinter.py`, `scripts/verify.py`, `tests/test_decoder.cpp`) covering zero-allocation 16-lane lockstep `WideBP-SIMD` (arXiv:2612.10436), offline Zobrist hash degenerate triple discovery & pruning safety invariant, `widebp` / WideBP-enabled `challenge` & `nuclear` presets, `AGPL-3.0-only` dual licensing, wheel CI workflow, zero-heap-allocation enforcement across all 5 presets, ASan/UBSan/LSan cleanliness, and portable builds.

## v6.0.0 Upgrades
| Area | Change / Fix |
|---|---|
| **Offline Zobrist Hash Degenerate Triple Discovery (`WideBPPlan`)** | Added `include/qldpc/widebp.hpp` & `src/widebp.cpp`. Runs $O(M \cdot \text{avg\_deg})$ Zobrist hash triple discovery with exact 3-way sorted detector-column XOR == 0 and exact observable XOR == 0 verification (capped `kMaxTriples=4096`, `kMaxCheckPairDeg=48`, `kMaxPairProbes=450000`). Supplements with high-overlap check-sharing pairs (`>= 2` shared detectors, `kMaxSuppPairs=2048`) when `triples_found < 16`. Greedy pruning-set builder enforces the strict invariant: **never prune `>= 2` mechanisms from the same triple/pair**, with Branch 0 strictly unpruned. Rebuilt cleanly in `set_observable_csr()`. |
| **Zero-Allocation 16-Lane Lockstep `WideBP-SIMD`** | Added `widebp_check_update_16()` and `widebp_var_update_16()` in `include/qldpc/simd_kernels.hpp` (`AVX-512F` `__m512` with `_mm512_mask_blend_ps`, `AVX2` `2x __m256`, and `Scalar` `QLDPC_PORTABLE=1`; zero gather/scatter). Pre-allocated 64B-aligned SOA buffers inside `DecodeWorkspace` (**0 B** when `!cfg.enable_widebp`), branch-free `uint16_t` syndrome parity accumulator, `q`-of-`B` early stop, and exact candidate preservation inside `sol_hash_table` / `coset_table` (Degenerate Coset LSE) on escalation to Relay-BP / Stage-3a/3b / Stage-3c Beam-A*. |
| **Presets, C ABI, CLI & Python/Sinter** | Added `DecodeStage::WideBP`, 5 `DecoderConfig` / `qldpc_config_t` fields, `qldpc_widebp_config()`, `--preset widebp` + `--widebp*` CLI flags, and exported `"qldpc_fusion_widebp"` (6 Sinter decoders total). Enabled WideBP in `challenge` (`B=48, q=7, iter=40, alpha=0.75`) and `nuclear` (`B=64, q=11, iter=50, alpha=0.75`); left `fast` and `realtime` with `enable_widebp=false` (**0 B** overhead). Bumped version strings to `6.0.0`. |
| **Dual Licensing & Wheel Packaging** | Added verbatim GNU AGPL-3.0 `LICENSE` (`AGPL-3.0-only` + optional commercial license for proprietary use), updated `pyproject.toml` to SPDX string `license = "AGPL-3.0-only"` (removed deprecated Apache classifier), added `MANIFEST.in` and `.github/workflows/wheels.yml` (`pypa/cibuildwheel@v2.22.0`, `cp312-manylinux_2_28_x86_64`, `QLDPC_PORTABLE=1`). |

## v6.0.0 Verified Checks
- **Release (`AVX-512F`, `-std=c++20 -O3 -march=native -DNDEBUG -fno-math-errno -Wall -Wextra -Wpedantic -Wshadow -fPIC`)**: `make -j` & `make shared` built with **0 warnings**; `make test` passed **541 passed, 0 failed**.
- **AVX2 (`-std=c++20 -O3 -mavx2 -mfma -DNDEBUG -fno-math-errno -Wall -Wextra -Wpedantic -Wshadow`)**: built with **0 warnings**; **541 passed, 0 failed**.
- **AddressSanitizer + UndefinedBehaviorSanitizer + LeakSanitizer (`Scalar`, `-O1 -g -fno-omit-frame-pointer -fsanitize=address,undefined -DQLDPC_DISABLE_CUSTOM_NEW -Wall -Wextra -Wpedantic -Wshadow -pthread`, `ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 UBSAN_OPTIONS=print_stacktrace=1:halt_on_error=1`)**: built with **0 warnings**; **541 passed, 0 failed, 0 ASan/UBSan/LSan errors, 0 leaks**.
- **Portable Shared Build (`QLDPC_PORTABLE=1 make clean shared`, omitting `-march=native`)**: built with **0 warnings**.
- **Zero Heap Allocations** verified inside `decode()` across `fast`, `widebp`, `realtime`, `challenge`, and `nuclear` (incl. WideBP-SIMD, Interleaved Racing, Cluster-Norm Gate, and Stage-3c Residual Beam-A*); `fast` and `realtime` allocate 0 B for all WideBP buffers.
- **Fixes During Verification**: Added `inline constexpr splitmix64_mix(uint64_t)` helper inside `src/widebp.cpp` anonymous namespace; added missing `#include <chrono>` in `tests/test_decoder.cpp`.
- **Python, CLI & Packaging Verification**: `scripts/qldpc_sinter.py --self-test`, `scripts/verify.py`, CLI `--preset widebp|realtime|challenge|nuclear --batch-b8 --shots 16 --json` on `data/rotated_surface_d5_r5.dem`, `py_compile`, and `tomllib` SPDX parse of `pyproject.toml` (`version = "6.0.0"`, `license = "AGPL-3.0-only"`) all passed (`SIMD=AVX-512F`, all 6 `custom_decoders()` exports verified, `chunk==rev==single==1T==2T` bit-for-bit across all presets). Note: `stim`, `build`, and `setuptools` are not installed in this container VM, so live `sdist` generation was not executed locally (wheel/sdist build is configured in `.github/workflows/wheels.yml`).

---

## v5.0.0 History & Audit Details
Audit of the v5.0.0 upgrades (`include/qldpc/types.hpp`, `include/qldpc/decoder.hpp`, `src/decoder.cpp`, `src/benchmark.cpp`, `include/qldpc/c_api.h`, `src/c_api.cpp`, `src/main.cpp`, `python/qldpc_fusion/`, `scripts/qldpc_sinter.py`, `scripts/verify.py`, `CMakeLists.txt`, `pyproject.toml`, `setup.py`, `CITATION.cff`, `tests/test_decoder.cpp`) covering Interleaved PanDEMonium Racing, Cluster-Norm Confidence Switching Gate, Zero-Allocation Stage-3c Residual Beam-A* Tail Solver, new `realtime` preset, zero-heap-allocation enforcement across `fast`/`realtime`/`challenge`/`nuclear`, ASan/UBSan/LSan cleanliness, and portable builds.

## v5.0.0 Upgrades
| Area | Change / Fix |
|---|---|
| **Interleaved PanDEMonium Racing** | Added `DecoderConfig::race_slice_legs` (`0` default/sequential, `5` in `realtime`/`challenge`, `8` in `nuclear`) and `DecodeResult::{race_interleaved, race_rounds}`. Lightweight per-member `O(n)` `RaceMemberState` (`Workspace::race_states`) is allocated only when `ensemble_size > 1 && race_slice_legs > 0` (**0 B** on `fast`/sequential paths). Slices legs round-robin into the shared Coset LSE table and early-stops once `consensus_early_stop` distinct members converge unanimously to the same coset with zero competing cosets AND `>= stop_nconv` valid solutions collected. |
| **Cluster-Norm Confidence Switching Gate** | Added `DecoderConfig::{confidence_max_cluster, confidence_min_margin}` (`0 / 0.0` default, `2 / 4.0` in `realtime`) and `DecodeResult::{confidence_short_circuited, confidence_max_cluster_wt, confidence_min_margin}`. Evaluates max connected component size of flipped mechanisms via pre-allocated DSU scratch and min `|posterior_llr[j]|` over flipped mechanisms after Stage-1 Flooding BP convergence, restoring touched DSU entries cleanly before returning or escalating. |
| **Stage-3c Zero-Allocation Residual Beam-A*** | Added `DecodeStage::Stage3c`, `Stage3Config::{astar_beam_width, astar_max_expansions}` (`0 / 128` default, `16 / 128` in `realtime`/`challenge`, `32 / 128` in `nuclear`), and `DecodeResult::{astar_triggered, astar_expansions, astar_solutions}`. Flat bounded beam (`<= 32` states, `kMaxAStarDepth=32`, **0 B** on `fast` path) with fail-first lowest-degree detector selection, BP-adjusted cost, admissible heuristic, optional `post < -4.0` flip locking + raw fallback, and exact FP64 `W_true(e)` scoring into Coset LSE. Triggers only on failed Stage-2/3a/3b or ambiguous competing cosets (`num_cosets >= 2`). |
| **C ABI, CLI, Python & Presets** | Exposed all 5 new config fields and `qldpc_realtime_config()` in C ABI (`qldpc_version() -> "5.0.0"`), CLI (`--race-slice`, `--conf-max-cluster`, `--conf-min-margin`, `--astar-beam`, `--astar-max-exp`, `--preset realtime`), and Python/Sinter (`"qldpc_fusion_realtime"` registered alongside the 4 existing exports). Bumped `CMakeLists.txt`, `pyproject.toml`, `setup.py`, and `CITATION.cff` to `5.0.0`. |

## v5.0.0 Verified Checks
- **Release (`AVX-512F`, `-std=c++20 -O3 -march=native -DNDEBUG -fno-math-errno -Wall -Wextra -Wpedantic -Wshadow -fPIC`)**: `make -j` & `make shared` built with **0 warnings**; `make test` passed **488 passed, 0 failed**.
- **AVX2 (`-std=c++20 -O3 -mavx2 -mfma -DNDEBUG -fno-math-errno -Wall -Wextra -Wpedantic -Wshadow`)**: built with **0 warnings**; **488 passed, 0 failed**.
- **AddressSanitizer + UndefinedBehaviorSanitizer + LeakSanitizer (`Scalar`, `-O1 -g -fno-omit-frame-pointer -fsanitize=address,undefined -DQLDPC_DISABLE_CUSTOM_NEW -Wall -Wextra -Wpedantic -Wshadow -pthread`, `ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 UBSAN_OPTIONS=print_stacktrace=1:halt_on_error=1`)**: built with **0 warnings**; **488 passed, 0 failed, 0 ASan/UBSan/LSan errors, 0 leaks**.
- **Portable Shared Build (`QLDPC_PORTABLE=1 make clean shared`, omitting `-march=native`)**: built with **0 warnings** (`PORTABLE: 5.0.0 Scalar`).
- **Zero Heap Allocations** verified inside `decode()` across `fast`, `realtime`, `challenge`, and `nuclear` (including Interleaved Racing, Cluster-Norm Gate, and Stage-3c Residual Beam-A*); `fast` path allocates 0 B for `race_states` and all `astar_*` buffers.
- **Fixes During Verification**: Added `case DecodeStage::Stage3c:` to both stage switches in `src/benchmark.cpp` to eliminate `-Wswitch` warnings; reported `res.race_interleaved = false` when Cluster-Norm Gate short-circuits on Stage-1 before Phase B racing starts; updated `test_v500_racing_confidence_gate_and_beam_astar()` to assert exact workspace member names and PanDEMonium round-1 consensus-stop invariants.
- **Python Verification & CLI Smoke Tests**: `scripts/qldpc_sinter.py --self-test`, `scripts/verify.py`, `qldpc_bench --self-test`, `qldpc_bench --dem data/rotated_surface_d5_r5.dem --batch-b8 --preset realtime|challenge|nuclear --json`, `py_compile`, and `tomllib` parse of `pyproject.toml` all passed (`version=5.0.0`, `SIMD=AVX-512F`, all 5 `custom_decoders()` exports verified, `chunk==rev==single==1T==2T` bit-for-bit across `realtime`, `challenge`, and `nuclear`; `stim` not installed in container VM, pure-stdlib `.b8` path verified).

---

## v4.0.0 History & Audit Details
Audit of the v4.0.0 upgrades (`include/qldpc/types.hpp`, `include/qldpc/simd_kernels.hpp`, `include/qldpc/decoder.hpp`, `src/decoder.cpp`, `src/benchmark.cpp`, `include/qldpc/c_api.h`, `src/c_api.cpp`, `src/main.cpp`, `python/qldpc_fusion/`, `scripts/qldpc_sinter.py`, `scripts/verify.py`, `CMakeLists.txt`, `pyproject.toml`, `CITATION.cff`, `tests/test_decoder.cpp`) covering register-only FP32 AVX-512F/AVX2 SIMD hot kernels, Degenerate Coset Log-Sum-Exp Marginalization, Adaptive Consensus Ensemble Early-Stop, zero-heap-allocation enforcement across `fast`/`challenge`/`nuclear`, ASan/UBSan/LSan cleanliness, and portable builds.

## v4.0.0 Upgrades
| Area | Change / Fix |
|---|---|
| **Register-Only FP32 AVX-512F / AVX2 Kernels** | Eliminated stack spills (`abuf[16]`/`abuf[8]`) in `simd::min12_sign_f32` using register-only 16-lane AVX-512F (`_mm512_reduce_min_ps`, `_mm512_mask_blend_ps`) and 8-lane AVX2 (`hmin8`) reductions with exact parity & tie-breaking. Added vectorized `simd::c2v_write_f32` for Flooding check-to-variable writes and ISO C++20 `simd::logaddexp_f64`. External C ABI / `DecoderConfig` params, `W_true(e)`, and `log_Z` accumulation stay in exact FP64 (`double`). |
| **Degenerate Coset Log-Sum-Exp Marginalization** | Added `coset_marginalization` (`DecoderConfig`, default `true`, explicitly `0` in `fast` preset) and `DecodeResult::{cosets_found, best_log_z}`. Added `set_observable_csr()` and fixed-capacity zero-alloc generation-stamped `sol_hash_table` (`>= 512` slots) + `coset_table` (`64` slots; `16` for `n > 65536`) + `orig_prior_d`, allocated only when accuracy/ensemble/multi-solution mode is enabled (**0 B** in `fast` mode). Deduplicates identical `e` (never double-counted), accumulates `log_Z(obs) = logaddexp(log_Z(obs), -W_true(e))` in FP64, and returns lowest-weight representative `e_rep(argmax_obs log_Z(obs))`. |
| **Adaptive Consensus Ensemble Early-Stop** | Added `consensus_early_stop` (`0` = disabled in `fast`, `2` in `challenge`, `3` in `nuclear`) and `DecodeResult::{ensemble_members_run, consensus_stopped}`. Exits early after member `m` (`m + 1 >= consensus_early_stop`) when all members `0..m` converged via BP/Relay (no OSD fallback) and unanimously agreed on the exact same observable coset with zero competing cosets found so far; otherwise escalates to all ensemble members. |
| **C ABI, CLI, Python & Docs** | Exposed `coset_marginalization` and `consensus_early_stop` in C ABI (`qldpc_version() -> "4.0.0"`), Python/Sinter (`_QLDPCConfig`, `QLDPCFusionSinterDecoder`), and CLI (`--coset-voting`, `--no-coset-voting`, `--consensus-stop <N>`). Updated `challenge` (`1/2`) and `nuclear` (`1/3`) presets; bumped `CMakeLists.txt`, `pyproject.toml`, and `CITATION.cff` to `4.0.0`. |

## v4.0.0 Verified Checks
- **Release (`AVX-512F`, `-std=c++20 -O3 -march=native -DNDEBUG -fno-math-errno -Wall -Wextra -Wpedantic -Wshadow -fPIC`)**: `make -j` & `make shared` built with **0 warnings**; `make test` passed **444 passed, 0 failed**.
- **AVX2 (`-std=c++20 -O3 -mavx2 -mfma -DNDEBUG -fno-math-errno -Wall -Wextra -Wpedantic -Wshadow`)**: built with **0 warnings**; **444 passed, 0 failed**.
- **AddressSanitizer + UndefinedBehaviorSanitizer + LeakSanitizer (`Scalar`, `-O1 -g -fno-omit-frame-pointer -fsanitize=address,undefined -DQLDPC_DISABLE_CUSTOM_NEW -Wall -Wextra -Wpedantic -Wshadow -pthread`, `ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 UBSAN_OPTIONS=print_stacktrace=1:halt_on_error=1`)**: built with **0 warnings**; **444 passed, 0 failed, 0 ASan/UBSan/LSan errors, 0 leaks**.
- **Portable Shared Build (`QLDPC_PORTABLE=1 make clean shared`, omitting `-march=native`)**: built with **0 warnings**.
- **Zero Heap Allocations** verified inside `decode()` across `fast`, `challenge` (`coset_marginalization=1, consensus_early_stop=2`), and `nuclear` (`coset_marginalization=1, consensus_early_stop=3, osd_cs_order=7`); `fast` path allocates 0 B for `orig_prior_d`, `sol_hash_table`, `coset_table`, and `coset_reps`.
- **Fixes During Verification**: Removed invalid `const` qualifiers from two local lambdas in `src/decoder.cpp` (`cur_obs_matches`, `pick_winning_coset`); updated `test_v400_simd_coset_lse_and_consensus()` to use `TannerGraph::from_edges` and `BinaryMatrix::rows/cols/at`.
- **Python Verification & CLI Smoke Tests**: `scripts/qldpc_sinter.py --self-test`, `scripts/verify.py`, `qldpc_bench --self-test`, `qldpc_bench --code bb72 --preset challenge --p 0.03 --shots 20 --warmup 2`, `qldpc_bench --code steane --preset nuclear --shots 10 --warmup 2`, `py_compile`, and `tomllib` parse of `pyproject.toml` all passed (`version=4.0.0`, `SIMD=AVX-512F`, `challenge` `1/2` and `nuclear` `1/3` confirmed Flooding with `chunk==rev==single==1T==2T` bit-for-bit; `stim` not installed in container VM, pure-stdlib `.b8` path verified).

---

## v3.2.0 History & Audit Details
Audit of the v3.2.0 upgrades (`include/qldpc/types.hpp`, `include/qldpc/decoder.hpp`, `src/decoder.cpp`, `include/qldpc/c_api.h`, `src/c_api.cpp`, `src/main.cpp`, `Makefile`, `CMakeLists.txt`, `pyproject.toml`, `setup.py`, `python/qldpc_fusion/`, `scripts/qldpc_sinter.py`, `scripts/verify.py`, `CITATION.cff`, `.github/workflows/ci.yml`, `tests/test_decoder.cpp`) covering the `preset="challenge"` Flooding fix, new `preset="nuclear"`, zero-allocation perturbed-prior ensemble, Ctrl+C-safe Python chunking, portable builds (`QLDPC_PORTABLE=1`), compiler warnings, ASan/UBSan/LSan cleanliness, and zero-heap-allocation enforcement across `fast`, `challenge`, and `nuclear`.

## v3.2.0 Upgrades
| Area | Change / Fix |
|---|---|
| **Flooding Fix on `preset="challenge"` & New `preset="nuclear"`** | Fixed `preset="challenge"` (`qldpc_challenge_config()`, CLI `--preset challenge`, Sinter `"qldpc_fusion_challenge"`) to use **Flooding** (`layered_schedule=false`) instead of Layered with `fixed_alpha=1.0`, with `ensemble_size=4, ensemble_delta=1e-4, pre_iter=40, num_sets=60, set_max_iter=40, stop_nconv=10, leg_stagnation_limit=60, osd_cs_order=4`. Added `preset="nuclear"` (`qldpc_nuclear_config()`, CLI `--preset nuclear`, Sinter `"qldpc_fusion_nuclear"`) with `layered_schedule=false, ensemble_size=8, ensemble_delta=1e-4, pre_iter=60, num_sets=120, set_max_iter=50, stop_nconv=15, leg_stagnation_limit=120, osd_cs_order=7`. Default `preset="fast"` remains 100% untouched. |
| **Zero-Allocation Perturbed-Prior Ensemble** | Added `ensemble_size = 1`, `ensemble_delta = 1e-4` to `DecoderConfig` and `ensemble_best_member`, `total_candidates_found` to `DecodeResult`. When `ensemble_size == 1`, zero extra scratch buffers are allocated and the exact single-decoder path runs. When `ensemble_size > 1`, `orig_prior_f`, `ens_best_hard`, `member_corr`, and `ens_seen_hashes` are pre-allocated once in `DecodeWorkspace::allocate()`. Member `0` runs unperturbed LLRs with the exact same per-shot seed as `ensemble_size == 1` (guaranteeing `W_true(e*_ens) <= W_true(e*_single)`); members `1..M-1` apply deterministic per-qubit probability perturbations scaled by `delta` and run Stage-1 + Stage-2 Relay-BP + Stage-3 OSD-CS fallback if needed. Every candidate is scored by true unperturbed prior weight `W_true(e)`. All-zero syndromes return `e = 0` immediately. |
| **C ABI, CLI & Packaging** | Exposed `ensemble_size`, `ensemble_delta`, `qldpc_nuclear_config()`, and `qldpc_version() -> "3.2.0"` in C ABI; added `--ensemble-size`, `--ensemble-delta`, and `--preset nuclear` to CLI. Added `QLDPC_PORTABLE=1` toggle to `Makefile` and `setup.py`. Created pure-stdlib pip-installable package `python/qldpc_fusion/` (`pyproject.toml`, `setup.py`) with Ctrl+C-safe chunked batching (`chunk_size=64` default in `accuracy_mode`/`ensemble_size > 1`), delegated from `scripts/qldpc_sinter.py`. Added `CITATION.cff` and `.github/workflows/ci.yml`. |

## v3.2.0 Verified Checks
- **Release (`AVX-512F`, `-std=c++20 -O3 -march=native -DNDEBUG -fno-math-errno -Wall -Wextra -Wpedantic -Wshadow -fPIC`)**: `make -j` & `make shared` built with **0 warnings**; `make test` passed **418 passed, 0 failed**.
- **Portable Shared Build (`QLDPC_PORTABLE=1 make clean shared`, omitting `-march=native`)**: built with **0 warnings**.
- **AddressSanitizer + UndefinedBehaviorSanitizer + LeakSanitizer (`Scalar`, `-O1 -g -fno-omit-frame-pointer -fsanitize=address,undefined -DQLDPC_DISABLE_CUSTOM_NEW -Wall -Wextra -Wpedantic -Wshadow -pthread`, `ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 UBSAN_OPTIONS=print_stacktrace=1:halt_on_error=1`)**: built with **0 warnings**; **418 passed, 0 failed, 0 ASan/UBSan/LSan errors, 0 leaks**.
- **Zero Heap Allocations** verified inside `decode()` across `fast`, `challenge` (`ensemble_size=4`, `osd_cs_order=4`), and `nuclear` (`ensemble_size=8`, `osd_cs_order=7`).
- **Fix During Verification**: Added missing `#include <algorithm>` in `tests/test_decoder.cpp` for `std::all_of` in `test_v320_nuclear_preset_and_ensemble()`.
- **Python Verification & Syntax Checks**: `scripts/qldpc_sinter.py --self-test`, `scripts/verify.py`, `qldpc_bench --self-test`, `qldpc_bench --code steane --preset nuclear --shots 10 --warmup 2`, `py_compile`, and `tomllib` parse of `pyproject.toml` all passed (`version=3.2.0`, `SIMD=AVX-512F`, `challenge` and `nuclear` confirmed Flooding `layered_schedule=0`, `chunk==rev==single==1T==2T` bit-for-bit; `stim` not installed in container VM, pure-stdlib `.b8` path verified).

---

## v3.1.0 History & Audit Details
Audit of the v3.1.0 upgrades (`include/qldpc/types.hpp`, `include/qldpc/decoder.hpp`, `src/decoder.cpp`, `include/qldpc/c_api.h`, `src/c_api.cpp`, `src/main.cpp`, `scripts/qldpc_sinter.py`, `scripts/verify.py`, `tests/test_decoder.cpp`) covering Accuracy Mode multi-solution min-weight Relay voting, shot-order independence, zero-allocation Stage-3b/3c OSD-CS (Combination Sweep), `--preset challenge` / `qldpc_challenge_config()` / `"qldpc_fusion_challenge"`, compiler warnings, ASan/UBSan/LSan cleanliness, and zero-heap-allocation enforcement across both default fast mode and challenge/OSD-CS mode.

## v3.1.0 Upgrades
| Area | Change / Fix |
|---|---|
| **Accuracy Mode & Multi-Solution Min-Weight Voting** | Added `DecoderConfig::accuracy_mode` (default `false`, zero fast-path change) and `DecodeResult::unique_solutions`. When enabled: zero syndrome returns `e = 0` immediately (`W = 0.0`); Stage-0/Stage-1 hits are recorded with exact prior weight `W(e) = sum_{j: e[j]=1} \|channel_llr[j]\|` without early exit; Stage-2 Relay-BP runs until `stop_nconv` solutions or `num_sets` legs (respecting `leg_stagnation_limit` only when `> 0 && < num_sets`), deduplicating via pre-allocated `seen_sol_hashes` and returning `argmin W(e)`. Per-shot RNG is seeded solely from `(base_seed_, syn_hash, syn_weight)` inside `decode()` for strict shot-order independence across CLI `--batch-b8`, C ABI, and `RelayBPDecoder::decode()`. |
| **Zero-Allocation Stage-3b/3c OSD-CS** | Added `Stage3Config::osd_cs_order` (default `0`, zero extra memory allocated on fast path). Inside `solve_local_gf2_osd0()`, after OSD-0 base `e_0`, sweeps up to `k` least-reliable free columns (all weight-1 flips + all weight-2 pairs) using homogeneous bit-parallel back-substitution delta vectors `d_i` (`A * d_i = 0, d_i[f_i] = 1`) with all scratch buffers pre-allocated inside `DecodeWorkspace::allocate()`. |
| **Challenge Preset, CLI, C ABI & Sinter** | Added `--accuracy-mode`, `--osd-cs <order>`, and `--preset fast \| challenge` in `src/main.cpp`. Added `accuracy_mode`, `osd_cs_order`, and `qldpc_challenge_config()` to `include/qldpc/c_api.h` + `src/c_api.cpp` (bumped `qldpc_version()` and `CMakeLists.txt` to `3.1.0`). Mirrored ABI struct fields in `scripts/qldpc_sinter.py` and registered `"qldpc_fusion_challenge"` in `custom_decoders()`. |

## v3.1.0 Verified Checks
- **Release (`AVX-512F`, `-std=c++20 -O3 -march=native -Wall -Wextra -Wpedantic -Wshadow`)**: `make -j` & `make shared` built with **0 warnings**; `make test` passed **382 passed, 0 failed**.
- **AVX2 (`-std=c++20 -O3 -mavx2 -mfma -Wall -Wextra -Wpedantic -Wshadow`)**: built with **0 warnings**; **382 passed, 0 failed**.
- **AddressSanitizer + UndefinedBehaviorSanitizer + LeakSanitizer (`Scalar`, `-fsanitize=address,undefined -DQLDPC_DISABLE_CUSTOM_NEW -Wall -Wextra -Wpedantic -Wshadow -pthread`, `ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 UBSAN_OPTIONS=print_stacktrace=1:halt_on_error=1`)**: built with **0 warnings**; **382 passed, 0 failed, 0 ASan/UBSan/LSan errors, 0 leaks**.
- **Zero Heap Allocations** verified via custom `operator new`/`delete` hooks in both default fast mode and `accuracy_mode` / full `challenge` preset (with OSD-CS order 4 active across BB72, BB144 Stage-3b, and steady-state `qldpc_decode_batch_mt()`).
- **New v3.1.0 Unit Tests**: `test_accuracy_mode_and_min_weight_voting`, `test_osd_cs_zero_alloc_and_weight`, `test_shot_order_independence_and_challenge_preset` (forward vs reversed vs shuffled batches bit-for-bit identical).
- **Python Verification (`scripts/qldpc_sinter.py --self-test` & `scripts/verify.py`)**: All passed — `version=3.1.0`, `SIMD=AVX-512F`, exports `"qldpc_fusion"`, `"qldpc_fusion_window"`, `"qldpc_fusion_challenge"`; `qldpc_fusion_challenge` verified 24/24 conv with reversed-order `1T == 2T` bit-for-bit (`stim` not installed in container VM; pure-stdlib `.b8` path verified).

---

## v3.0 History & Audit Details
Full audit of v3.0 (`include/qldpc/*.hpp`, `include/qldpc/c_api.h`, `src/*.cpp`, `scripts/qldpc_sinter.py`, `scripts/verify.py`) covering portable SIMD dispatch (`AVX-512F` / `AVX2` / `Scalar`), bit-parallel 64-bit word-packed Stage-3b GF(2) OSD-0, lock-free multi-core `std::thread` batch execution, hardened Stim `.dem` parsing, C ABI exception safety, memory/UB/leak safety, zero-allocation enforcement across Stages 0/1/2/3a/3b and steady-state `qldpc_decode_batch_mt`, and 64-byte cache-line alignment.

## v3.0 Upgrades
| Area | Change / Fix |
|---|---|
| **Lock-Free Multi-Core Batch Engine (`std::thread`)** | Added `--threads N` (default `1`, `0` = auto `hardware_concurrency()`) to `--batch-b8`, and `qldpc_decode_batch_mt(..., int num_threads)` to `libqldpc_fusion.so` backed by a persistent `alignas(64)` false-sharing-padded worker pool (zero OpenMP dependency, zero thread-spawn or heap allocation in steady-state calls). Deterministic per-shot reseeding (`base_seed ^ (s * 0x9E3779B97F4A7C15ULL)`) guarantees bit-for-bit identical output across `1T`, `2T`, `4T`, and `auto`. Wired optional `num_threads` into `scripts/qldpc_sinter.py`. |
| **Bit-Parallel Stage-3b GF(2) & Portable SIMD** | Added `include/qldpc/simd_kernels.hpp` (`AVX-512F` / `AVX2` / `Scalar` compile-time dispatch) with `isa_name()`, `gf2_xor_words()`, `gf2_dot_words()` (`std::popcount`), `clamp_f32()`, `blend_prior_f32()`, and `min12_sign_f32()` (exact `-0.0f` parity equivalence via `_CMP_LT_OQ`). Upgraded `solve_local_gf2_osd0()` to bit-parallel forward echelon elimination + zero-row-XOR `std::popcount` back-substitution (`gf2_xvec`). Exposed `qldpc_simd_isa()` in C ABI and Python wrapper. Silenced GCC 12 `avx512fintrin.h` `-Wmaybe-uninitialized` false positive cleanly via targeted `#pragma GCC diagnostic` push/pop. |
| **Production `.dem` Hardening** | Updated `src/dem_loader.cpp` to handle empty and single-line `repeat N { ... }` blocks, multi-line inline tails, `error(0)` skipping, `error(1)` deterministic `-clip` LLR & XOR merge (`1 - p1`), arbitrary multi-observable `L0..Lk`, `shift_detectors` inside nested `repeat`, CRLF/comments, and very large detector IDs (`D12000+`). |
| **Build System** | Added `-pthread` to `Makefile` `LDFLAGS` and bumped `CMakeLists.txt` to `3.0.0` with `find_package(Threads REQUIRED)` + `Threads::Threads`. |

## v3.0 Verified Checks
- **Release (`AVX-512F`, `-O3 -march=native -Wall -Wextra -Wpedantic -Wshadow`)**: **347 passed, 0 failed, 0 warnings.**
- **AVX2 (`-O3 -mavx2 -mfma -Wall -Wextra -Wpedantic -Wshadow`)**: **347 passed, 0 failed, 0 warnings.**
- **AddressSanitizer + UndefinedBehaviorSanitizer + LeakSanitizer (`Scalar`, `-DQLDPC_DISABLE_CUSTOM_NEW -pthread`)**: **347 passed, 0 failed, 0 warnings, 0 ASan/UBSan/LSan errors.**
- **Zero Heap Allocations** verified across `RelayBPDecoder::decode()`, `SlidingWindowDecoder::decode()`, bit-parallel Stage-3b Cluster OSD-0 (`BB144` forced multi-error syndrome), `qldpc_decode_one_corr()`, `qldpc_decode_batch()`, and steady-state **`qldpc_decode_batch_mt()` (1T & 4T)**.
- **Python Verification (`scripts/qldpc_sinter.py --self-test` & `scripts/verify.py`)**: All passed — `version=3.0.0`, `SIMD=AVX-512F`, `1T == 2T == CLI --batch-b8` bit-for-bit across full-graph and sliding-window `(W=36, C=12)` paths.

## v3.0 Measured Benchmarks (Container VM, 2 vCPUs, `AVX-512F`, `-O3 -march=native`)
### Stage-3b Bit-Parallel GF(2) + AVX-512F Speedup (Forced Stage-3b, `720 det / 12,705 raw mechs`, 100 shots)
| Version | Conv% | LER | avg (µs) | p50 (µs) | p95 (µs) | p99 (µs) |
|---|---:|---:|---:|---:|---:|---:|
| v2.0 Stage-3b (7,442 merged mechs) | 100.00% | — | 3,688.67 | 3,166.33 | 6,646.56 | 10,536.03 |
| **v3.0 Bit-Parallel Stage-3b (12,703 merged mechs)** | **100.00%** | **0.00000 (0/100)** | **945.72 (3.90×)** | **714.17 (4.43×)** | **991.74 (6.70×)** | **1,411.75 (7.46×)** |

### Lock-Free Multi-Core `.b8` Batch Scaling (`data/rotated_surface_d5_r5.dem`, 100,000 shots)
| Threads | Wall (s) | Throughput (shots/s) | Scaling | Conv% | LER (Errs/Shots) | Bit-for-Bit vs 1T |
|---:|---:|---:|---:|---:|---:|---|
| 1T (v2.0 baseline) | 0.5008 | 199,678.8 | — | 100.000% | 0.013720 (1,372/100k) | — |
| **1T (v3.0 `AVX-512F`)** | **0.4580** | **218,322.6** | **1.00×** | **100.000%** | **0.013220 (1,322/100k)** | Baseline |
| **2T (v3.0 `AVX-512F`)** | **0.2840** | **352,056.5** | **1.61× (1.99× on 20k)** | **100.000%** | **0.013220 (1,322/100k)** | **Exact (`cmp`)** |

---

## v2.0 History & Audit Details
Full audit of v2.0 (`include/qldpc/*.hpp`, `include/qldpc/c_api.h`, `src/*.cpp`, `scripts/qldpc_sinter.py`, `scripts/verify.py`) covering numerical safety, Tanner/CSS graph & Stim `.dem`/`.b8` binary parsing edge cases, C ABI exception safety, dangling-reference safety in sliding windows, memory/UB safety, zero-allocation enforcement across Stages 0/1/2/3a/3b, and 64-byte cache-line alignment.

## v2.0 Upgrades & Bug Caught by ASan
| Area | Change / Fix |
|---|---|
| **Stim Binary `.b8` I/O + `--batch-b8`** | Added zero-dependency `include/qldpc/b8_io.hpp` & `src/b8_io.cpp` (exact Stim little-endian bit packing `bit i -> byte[i>>3] bit (i&7)`, strict truncation/overflow checks, DEM-to-`.b8` sampler) plus `--batch-b8` throughput mode reporting `shots/s`, per-shot & per-round LER + Wilson 95% CI, and `avg/p50/p95/p99/p99.9/max` latency. |
| **C ABI Shared Library (`libqldpc_fusion.so`)** | Added `include/qldpc/c_api.h` & `src/c_api.cpp` (`extern "C"`, visibility exports, `make shared` / CMake `SHARED`), exposing `qldpc_create_from_dem_string/file`, `qldpc_create_from_csr`, `qldpc_decode_one[_corr]`, `qldpc_decode_batch` (zero-alloc bit-packed `.b8`), and `qldpc_decode_batch_unpacked`. Zero C++ exceptions escape the ABI boundary. |
| **Pure-Stdlib Sinter Wrapper** | Added `scripts/qldpc_sinter.py` (`QLDPCFusionSinterDecoder`, `QLDPCFusionCompiledDecoder`, `custom_decoders()`) supporting `sinter.collect(...)`, `numpy` zero-copy arrays when installed, and pure-stdlib `bytes`/`bytearray` fallback. Added `scripts/verify.py` end-to-end verification suite. |
| **Sliding-Window Multi-Round Decoding** | Added zero-allocation `include/qldpc/sliding_window.hpp` & `src/sliding_window.cpp` (`--window-size W --commit-size C`, also exposed via C ABI & Sinter) with `O(M+N)` bucketed construction, causal lookahead boundary handling, and commit-region empty-check skip (`any_commit_syn`). |
| **Bug Found & Fixed: Sliding-Window Dangling `TannerGraph&`** | First ASan run caught a `stack-buffer-underflow` because `Window` objects were pushed by value into `std::vector<Window>` after constructing `RelayBPDecoder(win.graph, wcfg)` (leaving `graph_` dangling). Fixed by heap-allocating each `Window` via `std::unique_ptr<Window>` so addresses remain stable forever. |

## v2.0 Verified Checks
- **AddressSanitizer + UndefinedBehaviorSanitizer + LeakSanitizer** (`-fsanitize=address,undefined -DQLDPC_DISABLE_CUSTOM_NEW -Wall -Wextra -Wpedantic -Wshadow`):
  - **Exit 0, 277 passed / 0 failed, 0 warnings, 0 ASan/UBSan/LSan errors.**
- **Release Build (`make -j`, `make shared`, `make test`)** (`-O3 -march=native -fPIC -Wall -Wextra -Wpedantic -Wshadow`):
  - **0 warnings, 277 passed / 0 failed.** `build/libqldpc_fusion.so` = 320 KB.
- **Zero Heap Allocations** verified across `RelayBPDecoder::decode()`, `SlidingWindowDecoder::decode()` (100 multi-round shots), `qldpc_decode_one_corr()`, and `qldpc_decode_batch()` (64 bit-packed `.b8` shots).
- **Python Verification (`scripts/qldpc_sinter.py --self-test` & `scripts/verify.py`)**:
  - **All passed:** bit-for-bit equality between `libqldpc_fusion.so` (`ctypes`) and `qldpc_bench --batch-b8` for both full-graph and sliding-window `(W=36, C=12)` decoding, plus raw CSR C ABI test (`stim` not installed in container VM; pure-stdlib path verified).

## v2.0 Measured Benchmarks (Container VM, `-O3 -march=native`)
- **100,000-shot Stim `.b8` Batch Throughput (`data/rotated_surface_d5_r5.dem`, 60 det / 176 mechs / 5 rounds):**
  - Wall: **`0.5008 s`**, Throughput: **`199,678.8 shots/s`** (single-threaded)
  - Convergence: **`100.000% (100,000/100,000)`**, per-shot LER: `0.013720 (1,372/100,000)`, per-round LER: `0.002759`
  - Latency: `avg = 4.91 µs`, `p50 = 0.25 µs`, `p95 = 11.44 µs`, `p99 = 126.76 µs`, `p99.9 = 247.43 µs`

### Full-Graph vs Sliding-Window (Synthetic Multi-Round DEMs; real `data/surface_d9_r9.dem` not bundled)
| DEM | Mode | Shots | Conv% | LER (Errs/Shots) | avg (µs) | p50 (µs) | p95 (µs) | p99 (µs) | max (µs) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `surface_d9_r9_synth` (720 det, 12,705 raw / 4,206 merged) | Full-graph | 500 | 100.00% | 0.00400 (2/500) | **1245.46** | **327.87** | 4933.32 | **6549.05** | **10254.63** |
| `surface_d9_r9_synth` (720 det) | Window `W=240, C=80` | 500 | 100.00% | 0.01000 (5/500) | 1717.52 | 1444.38 | **4501.88** | 6657.45 | 12083.09 |
| `surface_d9_r9_synth` (720 det) | Window `W=320, C=160` | 500 | 100.00% | 0.00600 (3/500) | 1904.68 | 1661.44 | 5129.49 | 6625.68 | 12917.17 |
| `bb144_r12_synth` (1,728 det, 6,624 mechs) | Full-graph | 300 | 100.00% | **0.00333 (1/300)** | 442.18 | 303.59 | **410.82** | 6215.98 | 6289.93 |
| `bb144_r12_synth` (1,728 det) | **Window `W=432, C=144`** | 300 | **100.00%** | 0.01333 (4/300) | **418.67** | **265.27** | 1438.38 | **2032.75 (3.06×)** | **5089.29** |

*Takeaway: At 720 detectors, the Phase-4 adaptive Relay cap + local Stage-3b Cluster OSD-0 already beats sliding-window on average/median latency with slightly lower LER. Sliding-window yields a **3.06× p99 tail speedup** (`6.22 → 2.03 ms`) and higher throughput (`2,257 → 2,383 shots/s`) once DEM scale reaches `1,728` detectors (12-round `BB144` scale).*

## Phase-4 (v3) History & Audit Details
Full audit of Phase 1–4 headers (`include/qldpc/*.hpp`) and sources (`src/*.cpp`) covering numerical safety, Tanner/CSS graph & Stim `.dem` parsing edge cases, memory/UB safety, zero-allocation enforcement across Stages 0/1/2/3a/3b (both Layered and Flooding schedules, compact BB codes, and large 720×12k+ circuit-level DEMs), and 64-byte cache-line alignment.

## Phase-4 (v3) Tail-Latency Fixes & Bug Caught by ASan
| Area | Change / Fix |
|---|---|
| **Adaptive Scale-Aware Stage-2 Relay Budget** | Added `adaptive_budget=true` (overridable via `--num-sets` or `--no-adaptive-budget`) with `large_graph_vars=1000`, `large_graph_max_sets=3` (also triggered when residual `syn_wt/m >= 0.25`), `compact_max_sets=8` (`n <= 512`), and `leg_stagnation_limit=2` early bailout (hands off immediately to Stage 3b Localized Cluster OSD-0 when min unsatisfied checks fail to improve across 2 consecutive legs). `--no-adaptive-budget` also resets `leg_stagnation_limit=0` for exact baseline ablations. |
| **Strictly Local Stage-3b Cluster OSD-0 (`O(\|active\| + \|used\|)`)** | Eliminated `O(m*n)` scans inside `try_solve_clusters()`. Replaced with BFS frontier expansion (`active_check_list`, `used_var_list`, `candidate_vars`, generation-stamped deduplication) and counting-sort bucket packing by DSU root (`comp_checks_packed`, `comp_vars_packed`). |
| **Bug Found & Fixed: Cross-Shot `root_to_comp` Heap Buffer Overflow** | Heavy-noise (`BB144 p=0.06`) benchmarking caught a stale `root_to_comp` entry surviving across consecutive Stage-3b calls (`active_roots.clear()` ran without resetting `root_to_comp[prev_root] = kInvalidIndex`), causing an ASan `heap-buffer-overflow` write past `comp_checks_packed`. Fixed in `src/decoder.cpp` and locked down with a 40-shot consecutive BB144 + 5-shot consecutive `720×12,000` Stage-3b regression test. |
| **Layered `kStackDeg` Bump (`16 -> 128`)** | Expanded stack-allocated `q_local` buffer (512 B) so high-degree circuit DEM check rows avoid `q_msg` L1 spills. |
| **Vectorized / Fixed `scripts/compare_baselines.py`** | Converted non-scalar `error_probs` (including `numpy.ndarray` / `tuple`) to strict Python `list[float]` for `quantumgizmos/ldpc` `error_channel` (`TypeError` fix). Replaced dense `O(m*n)` `matvec_mod2` with sparse column-XOR syndrome generation (`scipy.sparse.csc_matrix` when installed). Sparse prep on `720×12,705` DEM completes in **0.63 s**. |

## Phase-4 Verified Tail-Latency Ablations (Container VM, `-O3 -march=native`)
*Note: Container VM runs ~2–2.5× slower than Ryzen 5 8600G.*

### `BB_[[144,12,12]]` Heavy Noise (`p = 0.06`, 4,000 shots, `seed=0xc0dec0fe12345678`)
| Mode | Conv% | LER (Errs/Shots) | S2 / S3a / S3b (%) | Avg Iters | avg (µs) | p95 (µs) | p99 (µs) | p99.9 (µs) | max (µs) |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|
| Adaptive OFF (16 legs) | 100.00% | 0.09800 (392/4000) | 14.28 / 0.00 / 1.65 | 19.16 | 118.11 | 726.70 | **1831.22** | 2268.08 | 3996.87 |
| **Adaptive ON (default)** | **100.00%** | 0.10800 (432/4000) | 7.72 / 0.47 / 7.72 | **9.95** | **65.31 (-45%)** | **379.04 (-48%)** | **593.22 (-68%)** | **855.43 (-62%)** | **994.45 (-75%)** |
| **Adaptive ON (`--alpha 0.65`)** | **100.00%** | 0.11225 (449/4000) | 7.83 / 0.05 / 11.80 | 11.80 | **58.79** | **292.24** | **417.22 (-77%)** | **525.87** | **652.70** |

*On `BB_[[144,12,12]]` `p = 0.03` (10,000 shots, depolarizing `--ablate`), `S0+S1+S2+S3 (Fusion)` achieves **100.00% conv**, **`LER = 0.00060 (6/10,000)`**, `avg = 18.50 µs`, `p50 = 13.97 µs`, `p99 = 107.61 µs`. Independent-Z `p = 0.03` with `--alpha 0.65` achieves `LER = 0.00200 (20/10,000)`, `avg = 11.26 µs`, `p99 = 67.20 µs`.*

### Synthetic Large Circuit DEM (`720 det / 12,705 raw / 7,442 merged mechs`, 200 shots)
| Mode | Conv% | LER (Errs/Shots) | S1 / S2 / S3b (%) | Avg Iters | avg (ms) | p50 (ms) | p95 (ms) | p99 (ms) | max (ms) |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|
| Adaptive OFF (16 legs) | 100.00% | 0.46000 (92/200) | 45.50 / 32.00 / 22.50 | 118.19 | 22.06 | 10.42 | 61.97 | **65.45** | 80.86 |
| **Adaptive ON (default)** | **100.00%** | **0.42500 (85/200)** | 45.50 / 1.00 / 53.50 | **26.27** | **5.02 (4.4×)** | **6.96** | **10.37 (6.0×)** | **14.91 (4.4×)** | **18.75 (4.3×)** |
| **Stage-3b Only (100 shots)** | **100.00%** | — | 0.00 / 0.00 / 100.00 | 0.00 | **3.69** | **3.17** | 6.65 | 10.54 | 13.06 |

*On `data/rotated_surface_d5_r5.dem` (10,000 shots), Phase 4 achieves **100.000% conv**, **`LER = 0.012500 (125/10,000)`**, `avg = 4.837 µs`, `p50 = 0.120 µs`, `p99 = 125.648 µs`.*

## Phase-3 Upgrades & Fixed Edge Cases

| Area | Change / Fix |
|---|---|
| **Row-Wise Serial (Layered) BP** | Added `run_layered_check_iter()` updating `posterior[v]` immediately after each check row in flat CSR order, with a stack-allocated `q_local` fast path, branchless `fast_clip()` clamping, and clean leg-end `prev_posterior` relay updates (no double-counting). Flooding remains selectable via `--flooding` / `--schedule flooding`. |
| **Stage-1 Early Handoff** | Lowered default `stage1.max_iter` (`30 -> 18`), added `stage1.stall_limit = 5`, and tightened Relay-BP defaults (`pre_iter = 6`, `set_max_iter = 18`, `stall_limit = 4`) so trapped shots hand off quickly instead of burning flooding iterations. |
| **Native Stim `.dem` Parser** | Added zero-dependency `include/qldpc/dem_loader.hpp` & `src/dem_loader.cpp` supporting `error(p) D.. L..` (`^` separators + mod-2 cancellation), `repeat N { ... }` (nested up to depth 32), `shift_detectors`, `detector(...)`, `logical_observable`, `#` comments, and canonical XOR probability merging `p1*(1-p2) + p2*(1-p1)`. Overflow, probability-range `[0,1]`, and syntax errors throw cleanly. |
| **Non-Uniform Per-Column LLRs** | Verified all 4 stages (Stage 0 exact lookup, Layered/Flooding Stage 1, Relay Stage 2, Cluster OSD-0 Stage 3b) consume exact per-mechanism `priors[j] = log((1-p_j)/p_j)` with zero heap allocations inside `decode()`. |
| **Baseline Comparison & CLI** | Fixed `scripts/compare_baselines.py` to pass `ms_scaling_factor=0.0` to `quantumgizmos/ldpc`, added optional `--osd-cs10` (`OSD_CS` order 10) and `--dem <path>` mode, and added interactive CLI option `[6] Decode / Benchmark Stim .dem File`. |
| **Prior Phase-2 Audit Fixes Retained** | Stage-3b 32-bit generation stamp (eliminates 8-bit collision), Stage-0 stale `best_weight` read fix, `NaN`/`Inf`/degree-1 BP numerical safety, `TannerGraph`/`CSSCode`/`stats` bounds & overflow guards, and aligned `operator new`/`delete` zero-alloc test tracking. |

## Verified Checks (Phase 4 / v3)
- **AddressSanitizer + UndefinedBehaviorSanitizer + LeakSanitizer** (`-fsanitize=address,undefined -DQLDPC_DISABLE_CUSTOM_NEW -Wall -Wextra -Wpedantic -Wshadow`):
  - **Exit 0, 250 passed / 0 failed, 0 warnings, 0 ASan/UBSan/LSan errors.**
  - Additional ASan+UBSan runtime check on **`BB144 p=0.06` (500 shots)**: **clean exit 0, 0 errors.**
- **Release Build** (`-std=c++20 -O3 -march=native -DNDEBUG -fno-math-errno -Wall -Wextra -Wpedantic -Wshadow`):
  - **0 warnings, 250 passed / 0 failed.**
- **Zero Heap Allocations inside `decode()`**:
  - Verified **0 unaligned + 0 aligned (64B) allocations** across `BB_[[144,12,12]]` (Layered & Flooding, Stages 0–3b, including 40 consecutive Stage-3b shots), non-uniform circuit-level Stim `.dem`, and synthetic **`720 × 12,000` large graph** (forced Stage-3b Cluster OSD-0).
- **Python `compare_baselines.py` Unit Check**:
  - Verified `build_ldpc_kwargs` converts `list`, `tuple`, and array-like inputs to Python `list[float]` for `error_channel` (`ms_scaling_factor == 0.0`), and mocked `ldpc.BpOsdDecoder` via `try_run_ldpc_bposd()` passes cleanly.
- **Malformed Input Rejection**:
  - Verified empty/comment-only/ragged/non-binary CSV matrices and empty/`p>1`/unknown-target/unclosed-`repeat` `.dem` inputs all throw cleanly.

## Phase-3 Latency & LER Verification (Container VM, `-O3 -march=native`)

### Flooding vs Layered (`BB_[[144,12,12]]`, Depolarizing `p = 0.03`, 50,000 shots)
| Schedule / Alpha | LER (Errs/Shots) | Wilson 95% CI | S2 Hit% | Avg Iters | avg (µs) | p50 (µs) | p99 (µs) | p99.9 (µs) |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| Flooding (Phase-2) | 0.00012 (6/50k) | `[0.000055, 0.000262]` | 0.93% | 2.95 | 17.32 | 11.92 | **192.13** | 337.90 |
| Layered (`alpha=0.625`) | 0.00026 (13/50k) | `[0.000152, 0.000445]` | 0.38% | 2.31 | 14.69 | 13.23 | **51.70** | 211.31 |

*At 10,000 shots (`seed=0xc0dec0fe12345678`), Layered default (`adaptive_alpha=true`) achieves `p99 = 69.73 µs` (`47.64 µs` before turbo jitter), and `--alpha 0.65` achieves `p99 = 47.30 µs` (`LER 2/10k`). On `BB_[[72,12,6]] p=0.03`, Layered default drops `p99` from `125.49 µs` -> **`23.13 µs` (5.4× lower)** with lower LER (`0.0213` vs `0.0223`).*

### `BB_[[144,12,12]]` Z-Error via `compare_baselines.py` (`p = 0.03`, 1,000 shots)
| Decoder | Errs/Shots | LER | Conv% | avg (µs) | p50 (µs) | p99 (µs) |
|---|---:|---:|---:|---:|---:|---:|
| C++20 4-Stage (Flooding) | 1/1000 | 0.00100 | 100.00% | 15.89 | 10.10 | 146.14 |
| **C++20 4-Stage (Layered)** | **0/1000** | **0.00000** | **100.00%** | **12.46** | **11.18** | **49.44** |

### Circuit-Level Stim DEM (`data/rotated_surface_d5_r5.dem`, 60 det / 176 merged mechs / 1 obs, 10,000 shots)
- Convergence: **100.000% (10,000/10,000)** (`S0=86.55%`, `S1=10.61%`, `S2=2.81%`, `S3b=0.03%`)
- LER: **0.013100 (131/10,000)**, Wilson 95% CI `[0.011051, 0.015523]`
- Latency: `avg = 5.30 µs`, `p50 = 0.10 µs`, `p95 = 10.95 µs`, `p99 = 130.40 µs`
- Working Set: `hot = 30,284 B (L1)`, `total = 36,696 B (L2)`

## Cache-Hierarchy Footprint (Default Config; L1<=32KB, L2<=512KB, L3<=16MB)
| Code | Graph (B) | BP Hot (B) | S0 LUT (B) | S3 Scr (B) | Hot Set | Hot Tier | Total | Tot Tier |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `Steane_[[7,1,3]]` | 192 | 576 | 512 | 301 | 1.25 KB | L1 | 1.54 KB | L1 |
| `RotatedSurface_[[9,1,3]]` | 204 | 640 | 1,024 | 374 | 1.82 KB | L1 | 2.19 KB | L1 |
| `RotatedSurface_[[25,1,5]]` | 636 | 1,376 | 2,048 | 958 | 3.96 KB | L1 | 4.90 KB | L1 |
| `BB_[[72,12,6]]` | 3,032 | 4,288 | 8,192 | 2,980 | 15.15 KB | L1 | 18.06 KB | L1 |
| `BB_[[144,12,12]]` | 6,056 | 8,320 | 16,384 | 6,472 | 30.04 KB | L1 | 36.36 KB | L2 |
| `rotated_surface_d5_r5.dem` | — | — | — | — | 29.57 KB | L1 | 35.84 KB | L2 |

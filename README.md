# qLDPC-Fusion v8.0.0 — APEX Core (L2-Resident Fused SIMD BP + O(1) Incremental Parity + 3-Silicon CI)

Standalone, zero-dependency C++20 real-time CPU decoder targeting x86-64 (Runtime ISA Dispatch: **AVX-512F -> AVX2+FMA -> Scalar**, pure AVX-512F with zero DQ/BW/VL) and ARM64 (**NEON**, Linux `aarch64` & Apple Silicon `arm64`), fusing the **PanDEMonium-FEED** engine with **v8.0.0 APEX Core**:

- **Full-Iteration Runtime-Dispatched SIMD BP Kernels** (`layered_check_iter_f32`, `flooding_c2v_scatter_f32`, `flooding_q_update_f32`) executing inside per-ISA translation units (`simd_avx512.cpp`, `simd_avx2.cpp`, `simd_scalar.cpp`) with dynamic L1-resident `row_q_scratch` (no `kStackDeg=128` miss on high-degree qLDPC DEM rows).
- **Fused Flooding C2V + CSR Scatter-Accumulate**: Eliminates the `csc_to_csr` gather and Pass-2 variable sweep completely inside `run_dmem_check_var_iter()`.
- **Compact `uint16_t` CSR Column Indices**: 2x smaller L2-resident CSR columns whenever `num_vars <= 65535`, with transparent `uint32_t` fallback for `num_vars > 65535`.
- **O(1) Incremental Check-Parity Tracking**: Maintains `check_parity[]` and `unsat_checks` incrementally on bit flips across incident CSC checks — eliminating 91k-edge syndrome rescans in Stage 1, Stage 2 Relay, and Interleaved PanDEMonium Race.
- **Fast-Preset Stage-2 Smart Trim**: Trims `fast` (`qldpc_default_config()`) to `num_sets=4, set_max_iter=8` while keeping `realtime`, `feed`, `challenge`, and `nuclear` 100% unchanged.
- **3-Silicon Native Wheel CI** (`.github/workflows/wheels.yml`): `manylinux_2_28_x86_64`, `manylinux_2_28_aarch64`, and `macosx_11_0_arm64` with integer `(major, minor)` `GLIBC <= 2.28` validation.
- **A/B Benchmark Toggle**: Set `QLDPC_DISABLE_APEX_BP=1` to fall back to the legacy v7.3.0 BP loops for live hardware A/B comparisons.

## Built-in Verified Codes (Exported to `data/*.csv`)
- **Steane `[[7,1,3]]`** (`steane_{hx,hz,lx,lz}.csv`)
- **Rotated Surface `[[9,1,3]]`** (`surface_d3_{hx,hz,lx,lz}.csv`) & **`[[25,1,5]]`**
- **IBM Bivariate-Bicycle `[[72,12,6]]`** (`l=6, m=6, A=x^3+y+y^2, B=y^3+x+x^2`, `rank=30, k=12`, `bb72_*.csv`)
- **IBM Gross Code `[[144,12,12]]`** (`l=12, m=6, A=x^3+y+y^2, B=y^3+x+x^2`, `rank=66, k=12`, `bb144_*.csv`)

## 4-Stage Hybrid Fusion Architecture (Zero Heap Allocation in `decode()`)
- **Stage 0**: Exact single-qubit syndrome signature open-addressed hash table (with bit-for-bit CSC verification).
- **Stage 1**: Row-wise serial (Layered, default; Flooding via `--flooding`) adaptive-damped Normalized Min-Sum BP (`alpha(i)=1-2^-i`, LLR clip `±25`, `float` flat CSR/CSC, dynamic `row_q_scratch`, oscillation flip tracking, O(1) incremental check-parity).
- **Stage 2**: Disordered-memory Relay-BP ensemble (`gamma_v ~ Uniform[-0.30, 0.70]`, `pre_iter=6`, `num_sets=4` / `set_max_iter=8` in `fast` preset; `realtime`/`feed`/`challenge`/`nuclear` override explicitly).
- **Stage 3**: Triggered only if Stages 0–2 fail:
  - **Stage 3a**: Oscillation-guided bit-flip (BP-SF style) over top-K oscillating/ambiguous qubits with incremental CSC syndrome XOR + optional pair search.
  - **Stage 3b**: Strictly local Cluster OSD-0 (BFS frontier + DSU + counting-sort bucket packing + bitset-packed GF(2) Gaussian elimination ordered by signed ascending posterior LLR), plus optional zero-allocation **OSD-CS (Combination Sweep)** via `--osd-cs <order>` / `osd_cs_order` testing weight-1 and weight-2 combinations of the least-reliable free columns using homogeneous back-substitution delta vectors.

## v7.1.0 Upgrades, Presets & Production Packaging (`PanDEMonium-FEED`)
- **Surgical Root-Cause Fix (v7.0.0 → v7.1.0)**: Removed the standalone 15–25 iter Flooding-BP + Cluster-OSD bypass (`run_feed_decode()` and dead `solve_local_gf2_osd_cs_topk()`), which regressed severely on 16k-mechanism circuit-level DEMs (`5.90%/3.30%/6.30%`). **ALL** FEED-enabled presets (`feed`, `challenge`, `nuclear`) now run the full **v5.0.0 Interleaved PanDEMonium + Flooding AVX-512F + OSD-CS + Residual Beam-A*** generator and route every valid candidate through **FEED Stages 2–4** (FEED Section III.3 Hybrid-FEED):
  - **Offline $S_\text{DEM}^{(3)} \cup S_\text{DEM}^{(4)}$ Stabilizer Discovery** (`include/qldpc/feed.hpp`, `src/feed.cpp`): Discovers weight-3 and paired exact-1-fault weight-4 DEM stabilizer loops with exact detector/observable XOR verification, deduplication (capped at 65,536), CSR `fault_to_stabs` adjacency, and 64-bit Zobrist keys.
  - **Stage 2 — Greedy Valley Descent (Pre-Scoring)**: Every valid candidate from PanDEMonium BP/Relay/OSD-CS/Beam-A* is lowered into its local $S_\text{DEM}^{(3)} \cup S_\text{DEM}^{(4)}$ valley in natural LLR units ($E(e)=\sum w_j e_j$, $T_\text{eff}=1$) *before* `W_true(e)`, `sol_hash_table`, and `coset_table` (Coset LSE) scoring, using an aligned `obs_hash` formula matching `src/feed.cpp`.
  - **Post-Descent Consensus Early-Stop**: Inside both Interleaved PanDEMonium Phase B and Sequential Ensemble loops, early-stops once the lowest-saddle-point class reaches `feed_votes` with distinct-member guard (`popcount(member_mask) >= min(eff_ens, 2)`).
  - **Stage 3 — Disjoint-Fragment Recombination**: Combines disjoint low-energy candidate fragments across the lowered pool $C$ (up to 12 recombined candidates).
  - **Stage 4 — Free Energy Selector ($F_\ell = E_\ell - S_\ell$)**: Ranks logical classes with `delta_skip=7.5`, `class_window=10.0`, `expand_limit=4.2`, `entropy_limit=6.5`, and bounded BFS (`max_bfs_states=192`). Falls back seamlessly to **Stage-3c Residual Beam-A*** when candidate pool $C$ is empty. Cluster-Norm Confidence Gate is bypassed on full FEED presets (`!use_feed`) so Stages 2–4 always run. **0 bytes** allocated when `enable_feed=false && !feed_light_descent`.
- **Retained v5.0.0 / v4.0.0 Foundations**:
  - **Interleaved PanDEMonium Racing** (`--race-slice <N>`, arXiv:2612.17800), **Cluster-Norm Confidence Switching Gate** (`--conf-max-cluster <N>`, `--conf-min-margin <v>`, arXiv:2611.21906), and **Zero-Allocation Stage-3c Residual Beam-A* Tail Solver** (`--astar-beam <N>`, `--astar-max-exp <N>`, arXiv:2609.10056).
  - Register-only 16-lane AVX-512F / 8-lane AVX2 FP32 `simd::min12_sign_f32` and `simd::c2v_write_f32`; exact FP64 `W_true(e)` and `simd::logaddexp_f64` Degenerate Coset LSE marginalization.
- **Presets** (default `fast` path remains 100% untouched):
  - **`fast`** (`--preset fast` / `qldpc_default_config()` / Sinter `"qldpc_fusion"`): `enable_feed=0`, `feed_light_descent=0`, `accuracy_mode=0`, `ensemble_size=1`, `osd_cs_order=0`, `coset_marginalization=0`, `consensus_early_stop=0`, `race_slice_legs=0`, `confidence_max_cluster=0`, `astar_beam_width=0` (**0 B** FEED overhead).
  - **`realtime`** (`--preset realtime` / `qldpc_realtime_config()` / Sinter `"qldpc_fusion_realtime"`): exact v7.0.0 fast path (`enable_feed=0`, `feed_light_descent=1`), Flooding, `ensemble_size=2`, `race_slice_legs=5`, `pre_iter=30`, `num_sets=35`, `set_max_iter=30`, `stop_nconv=5`, `osd_cs_order=4`, `coset_marginalization=1`, `consensus_early_stop=2`, `confidence_max_cluster=2`, `confidence_min_margin=4.0`, `astar_beam_width=16`, `astar_max_expansions=128`.
  - **`feed`** (`--preset feed` / `qldpc_feed_config()` / Sinter `"qldpc_fusion_feed"`): PanDEMonium-FEED (`enable_feed=1`, `feed_votes=3`), Flooding, `ensemble_size=2`, `race_slice_legs=4`, `pre_iter=20`, `num_sets=20`, `set_max_iter=25`, `stop_nconv=3`, `leg_stagnation_limit=20`, `osd_cs_order=4`, `coset_marginalization=1`, `consensus_early_stop=2`, `astar_beam_width=16`, `astar_max_expansions=128`.
  - **`challenge`** (`--preset challenge` / `qldpc_challenge_config()` / Sinter `"qldpc_fusion_challenge"`): exact v5.0.0 `challenge` generator (`ensemble_size=4`, `race_slice_legs=5`, `pre_iter=40`, `num_sets=60`, `set_max_iter=40`, `stop_nconv=10`, `leg_stagnation_limit=60`, `osd_cs_order=4`, `consensus_early_stop=2`, `astar_beam_width=16`) + `enable_feed=1`, `feed_votes=5`.
  - **`nuclear`** (`--preset nuclear` / `qldpc_nuclear_config()` / Sinter `"qldpc_fusion_nuclear"`): exact v5.0.0 `nuclear` generator (`ensemble_size=8`, `race_slice_legs=8`, `pre_iter=60`, `num_sets=120`, `set_max_iter=50`, `stop_nconv=15`, `leg_stagnation_limit=120`, `osd_cs_order=7`, `consensus_early_stop=3`, `astar_beam_width=32`) + `enable_feed=1`, `feed_votes=7`.
- **Packaging, CI Wheels & Citation**:
  - Installable pure-stdlib Python package (`pyproject.toml` with SPDX `license = "AGPL-3.0-only"`, `MANIFEST.in`, `setup.py`, `python/qldpc_fusion/`) exporting all 6 decoders: `qldpc_fusion`, `qldpc_fusion_window`, `qldpc_fusion_feed`, `qldpc_fusion_realtime`, `qldpc_fusion_challenge`, and `qldpc_fusion_nuclear`; `scripts/qldpc_sinter.py` delegates to it.
  - Supports portable builds via `QLDPC_PORTABLE=1` (omits `-march=native`). Includes `CITATION.cff`, `.github/workflows/ci.yml`, and `.github/workflows/wheels.yml` (`pypa/cibuildwheel`, `cp312-manylinux_2_28_x86_64`, `QLDPC_PORTABLE=1`).

## Dual Licensing
- **Open Source (`AGPL-3.0-only`)**: `qLDPC-Fusion` is free and open-source under the GNU Affero General Public License v3.0 (`LICENSE`), including for academic research, benchmarking, and open-source projects (such as Unitary Foundation challenges).
- **Commercial License**: For proprietary, closed-source, or internal commercial deployment without AGPL-3.0-only copyleft obligations, a separate commercial license is available upon request from the maintainers.

## Build, Test & Run Commands (v7.1.0)
```bash
# Make (Release -O3 -march=native, zero dependencies, pthread only)
make -j            # builds build/qldpc_bench & build/qldpc_tests
make shared        # builds build/libqldpc_fusion.so (C ABI v7.1.0)
make test          # runs all 520 unit tests

# Portable build (no -march=native, suitable for redistribution / CI)
QLDPC_PORTABLE=1 make clean shared

# Pip-installable Python package (zero runtime dependencies)
pip install --no-build-isolation .
# Or portable wheel/editable install:
QLDPC_PORTABLE=1 pip install --no-build-isolation .

# Or CMake
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure

# Stim binary .b8 high-throughput multi-core batch mode (1T vs auto cores)
./build/qldpc_bench --dem data/rotated_surface_d5_r5.dem --batch-b8 --shots 100000 --threads 1
./build/qldpc_bench --dem data/rotated_surface_d5_r5.dem --batch-b8 --shots 100000 --threads 0

# PanDEMonium-FEED, Realtime, Challenge & Nuclear presets
./build/qldpc_bench --dem data/rotated_surface_d5_r5.dem --batch-b8 --preset feed --shots 1000 --threads 1 --json
./build/qldpc_bench --dem data/rotated_surface_d5_r5.dem --batch-b8 --preset realtime --shots 1000 --threads 1 --json
./build/qldpc_bench --dem data/rotated_surface_d5_r5.dem --batch-b8 --preset challenge --shots 1000 --threads 1 --json
./build/qldpc_bench --dem data/rotated_surface_d5_r5.dem --batch-b8 --preset nuclear --shots 1000 --threads 1 --json
# Optional overrides: --feed | --feed-light-descent | --feed-votes <V>
#                     --race-slice <N> | --conf-max-cluster <N> | --conf-min-margin <v> | --astar-beam <N> | --astar-max-exp <N>

# Overlapping sliding-window decoding for 1,000+ detector multi-round DEMs
./build/qldpc_bench --dem path/to/large.dem --batch-b8 --shots 500 --window-size 432 --commit-size 144 --threads 0

# Python ctypes Sinter integration & end-to-end verification
# Registers all 6 decoders: qldpc_fusion, qldpc_fusion_window, qldpc_fusion_feed, qldpc_fusion_realtime, qldpc_fusion_challenge, qldpc_fusion_nuclear
python3 scripts/qldpc_sinter.py --self-test
python3 scripts/verify.py

# Head-to-head Python baseline comparison (quantumgizmos/ldpc ms=0.0 & relay-bp when installed)
python3 scripts/compare_baselines.py --code bb144 --shots 2000 --p 0.03 --osd-cs10
python3 scripts/compare_baselines.py --dem data/rotated_surface_d5_r5.dem --shots 2000 --osd-cs10
```

See `FORENSIC_AUDIT.md` for v7.1.0 verification results (520/520 tests under Release `AVX-512F`, `AVX2`, and ASan/UBSan/LSan `Scalar`, plus zero-warning `QLDPC_PORTABLE=1`), measured Surface d5 `.b8` benchmark numbers across all 5 presets, historical v2.0–v7.0 audit entries, and L1/L2/L3 cache footprint breakdown.

## Measured Ablation Highlights (`BB_[[144,12,12]]`, Depolarizing, `-O3 -march=native`)
| p | Pipeline | LER | Conv% | S0/S1/S2/S3a/S3b (%) | avg (µs) | p50 (µs) | p99 (µs) | p99.9 (µs) |
|---:|---|---:|---:|---|---:|---:|---:|---:|
| 0.001 | S1 only | 0.00000 | 100.00 | 0.0/100.0/0.0/0.0/0.0 | 1.43 | 0.20 | 11.22 | 49.87 |
| 0.001 | S0+S1+S2+S3 | 0.00000 | 100.00 | 99.2/0.8/0.0/0.0/0.0 | 0.56 | 0.21 | 0.78 | 11.70 |
| 0.005 | S1 only | 0.00000 | 100.00 | 0.0/100.0/0.0/0.0/0.0 | 7.13 | 5.52 | 17.30 | 55.72 |
| 0.005 | S0+S1+S2+S3 | 0.00000 | 100.00 | 86.7/13.3/0.0/0.0/0.0 | 1.50 | 0.38 | 14.22 | 29.16 |
| 0.010 | S1 only | 0.00060 | 99.94 | 0.0/99.9/0.0/0.0/0.0 | 8.07 | 5.90 | 28.87 | 198.46 |
| 0.010 | S0+S1+S2+S3 | 0.00000 | 100.00 | 62.9/37.0/0.1/0.0/0.0 | 4.09 | 0.51 | 20.38 | 217.65 |
| 0.030 | S1 only | 0.00940 | 99.06 | 0.0/99.1/0.0/0.0/0.0 | 18.97 | 14.01 | 181.13 | 368.97 |
| 0.030 | S0+S1+S2+S3 | 0.00010 | 100.00 | 9.8/89.3/0.9/0.0/0.0 | 16.62 | 11.36 | 187.82 | 345.53 |

At higher stress (`BB_[[144,12,12]]`, `p=0.06`, 4,000 shots), Stage 3b (Localized Cluster OSD-0) rescues the remaining 0.10% tail (4/4000 unconverged → 0/4000, `100.00%` convergence, LER `0.01875 → 0.01850`) with virtually zero latency penalty (`avg 70.22 → 69.64 µs`, `p99 938.7 → 932.1 µs`).

## Verified Apples-to-Apples Benchmark (v8.0.0 APEX Core)

Official Unitary Foundation `decoder-challenge v0.2.0` `[[72,12,6]]` BB code (`p=0.004`, 1,000 shots: 500 X + 500 Z, `seed=20270102`, AMD Ryzen 5 8600G `AVX-512F`, SHA-256-pinned DEMs):

| Decoder | Threads | Wall Time | ms/shot | Raw LFR | Heralded @95% / @90% |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `ldpc 3.0.0` (`BP+OSD-0`) | 1T | 0.87s | 0.87 ms | 5.40% | — |
| `ldpc 3.0.0` (`BP+LSD-0`) | 1T | 0.92s | 0.92 ms | 5.40% | — |
| `ldpc 3.0.0` (`BP+OSD-CS 7`) | 1T | 1.92s | 1.92 ms | 4.80% | — |
| IBM `relay-bp 0.3.0` (`stop_nconv=5`, Rust) | 1T | 297.56s | 297.56 ms | 3.20% | — |
| **`qLDPC-Fusion 8.0.0` (`fast`)** | 1T | 5.11s | 5.11 ms | 5.70% | 5.68% / 5.78% |
| **`qLDPC-Fusion 8.0.0` (`fast`)** | 8T | **0.93s** | **0.93 ms** | 5.70% | 5.68% / 5.78% |
| **`qLDPC-Fusion 8.0.0` (`feed`)** | 1T | **66.03s** | 66.03 ms | **2.50%** | 1.68% / 1.78% |
| **`qLDPC-Fusion 8.0.0` (`feed`)** | 8T | **15.06s** | 15.06 ms | **2.50%** | 1.68% / 1.78% |
| **`qLDPC-Fusion 8.0.0` (`challenge`)** | 8T | **49.11s** | 49.11 ms | **1.50%** | **0.63% / 0.56%** |

*v8.0.0 APEX Core delivers 2.2x–3.01x speedup over v7.3.0 across all modes (`fast 1T`: 15.40s -> 5.11s; `fast 8T`: 2.64s -> 0.93s; `feed 1T`: 146.82s -> 66.03s; `challenge 8T`: 111.11s -> 49.11s), beating IBM `relay-bp 0.3.0` by **4.51x faster & -21.9% lower LFR** on 1T (`feed`) and **6.06x faster & -53.1% lower LFR** on 8T (`challenge`, **0.56%** at 90% heralded retention). 25,000-shot endurance (`fast 8T`): **1,147.4 shots/s**, `VmRSS +0.17 MB`. Baseline `ldpc 3.0.0` and `relay-bp 0.3.0` figures were measured on the same machine, DEMs, and seeds.*


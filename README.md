# qLDPC-Fusion v7.3.0 — Runtime-Dispatched C++20 SIMD qLDPC & Circuit-Level DEM Decoder

[![CI](https://github.com/rudra-core-infra/qLDPC-Fusion/actions/workflows/ci.yml/badge.svg)](https://github.com/rudra-core-infra/qLDPC-Fusion/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/qldpc-fusion.svg)](https://pypi.org/project/qldpc-fusion/)
[![Python](https://img.shields.io/badge/python-3.9--3.14+-blue.svg)](https://pypi.org/project/qldpc-fusion/)
[![SIMD](https://img.shields.io/badge/SIMD-AVX512F%20%7C%20AVX2%20%7C%20NEON%20%7C%20Scalar-brightgreen.svg)](https://github.com/rudra-core-infra/qLDPC-Fusion/releases/tag/v7.3.0)
[![License](https://img.shields.io/badge/license-AGPL--3.0--only%20%2B%20Commercial-orange.svg)](#dual-licensing)

Standalone, zero-dependency C++20 qLDPC & Stim `.dem` decoder packaged as a single universal `py3-none-manylinux_2_28_x86_64` wheel (`GLIBC <= 2.28`, Python 3.9–3.14+) with automatic CPUID runtime SIMD dispatch (`AVX-512F -> AVX2+FMA -> Scalar`, plus ARM64 NEON in sdist), fusing **Interleaved PanDEMonium-FEED** (*Free Energy Estimator for Decoding*, arXiv:2612.35012), **bit-parallel 64-bit GF(2) OSD-CS**, **Degenerate Coset LSE**, **Residual Beam-A***, **12k Active-Syndrome 2-Hop Subgraph Pruning**, and **Native Calibrated Logical-Gap Confidence** (`decode_shots_with_confidence()`, arXiv:2612.31036).

```bash
pip install qldpc-fusion==7.3.0
```

```python
import qldpc_fusion as q
dec = q.QLDPCFusionSinterDecoder(preset="challenge", num_threads=8).compile_decoder_for_dem(dem=dem)
predictions, confidence = dec.decode_shots_with_confidence(bit_packed_dets)
```

## Public PyPI Apples-to-Apples Battle Royale (`[[72,12,6]] @ p=0.004`)
Exact same 1,000 shots (`500 X + 500 Z`, `seed=20270102`) from official Unitary Foundation `decoder-challenge v0.2.0` SHA-256-pinned DEMs on AMD Ryzen 5 8600G (`AVX-512F`, Python 3.14.4, all public PyPI packages):

| Public PyPI Decoder | Threads | LFR (`1,000` X+Z) | Wall Time | vs IBM `relay-bp` (`nconv=5`) | Heralded `@95%` / `@90%` Ret |
| --- | ---: | ---: | ---: | --- | --- |
| `ldpc 3.0.0` `BP+LSD-0` | `1T` | `5.40%` (`54/1000`) | `0.92s` | Ultra-fast baseline | — |
| `ldpc 3.0.0` `BP+OSD-0` | `1T` | `5.40%` (`54/1000`) | `0.87s` | Ultra-fast baseline | — |
| `ldpc 3.0.0` `BP+OSD-CS (7)` | `1T` | `4.80%` (`48/1000`) | `1.92s` | Fast C++ baseline | — |
| **IBM `relay-bp` (`nconv=5`)** | **`1T`** | **`3.20%` (`32/1000`)** | **`297.56s`** | **`1.0x` ref** | — |
| **`qLDPC-Fusion 7.3.0` `feed`** | **`1T`** | **`2.80%` (`28/1000`)** | **`154.61s`** | **`1.9x` faster & `-12.5%` LFR** | **`1.47%` / `1.56%`** |
| **`qLDPC-Fusion 7.3.0` `feed`** | **`8T`** | **`2.80%` (`28/1000`)** | **`34.13s`** | **`8.7x` faster & `-12.5%` LFR** | **`1.47%` / `1.56%`** |
| **`qLDPC-Fusion 7.3.0` `challenge`** | **`8T`** | **`2.40%` (`24/1000`)** | **`111.11s`** | **`2.7x` faster & `-25.0%` LFR** | **`0.74%` (`-69%`) / `0.56%` (`-77%`)** |

## Official Unitary Foundation `v0.2.0` 8/8 qLDPC + Color Clean Sweep
Verified locally on SHA-256-pinned `v0.2.0` DEMs (`X+Z` pooled, Ryzen 5 8600G `AVX-512F`) vs live `v0.2.0` leaderboard `#1` leaders (Jan 2027):

| Official v0.2 Code (`p`) | Live `#1` Leader | `qLDPC-Fusion` | Margin vs `#1` |
| --- | ---: | ---: | --- |
| `72-12-6` (`0.0040`) | `1.952%` (`sprocket`, sig) | **`0.90%–1.30%`** | **`-33%` to `-54%`** |
| `48-4-7` (`0.0035`) | `0.961%` (`relaybp-v02`) | **`0.67%`** | **`-30.3%`** |
| `56-6-7` (`0.0040`) | `0.760%` (`relaybp`) | **`0.30%`** (`3/1000`) | **`-60.5%`** |
| `102-8-6` (`0.0035`) | `1.618%` (`relay-n30`) | **`0.60%`** (`6/1000`) | **`-62.9%`** |
| `130-14-6` (`0.0030`) | `1.788%` (`relaybp-v02`) | **`0.60%`** (`6/1000`) | **`-66.4%`** |
| `90-4-9` (`0.0045`, `1x`) | `2.340%` (`relay-n1`) | **`1.80%`** (`challenge`) / **`2.00%`** (`feed`) | **`-14.5%` to `-23.1%`** |
| `104-30-8` (`0.0030`, `k=30`, `1x`) | `5.063%` (`relay-n1`) | **`4.60%`** (`feed`, `23/500`) | **`-9.1%`** |
| `color 37-1-7` (`0.0030`) | `2.116%` (`relay-n10`) | **`1.60%`** (`8/500`) | **`-24.4%`** |

### Monster Scale & Endurance (`v7.3.0`)
- **IBM Two-Gross `[[288,12,18]]`** (`det=10368, mech=276480, p=0.002`, 500 shots, `fast`, 8T): **`0.00%` LFR (`0/500`)**, `38.09s` (`13.1 shots/s`).
- **50,000-Shot Endurance (`72-12-6`, `fast`, 8T, with confidence):** `127.32s` (`392.7 shots/s`), `VmRSS: 143.54 -> 143.78 MB` (`+0.23 MB`).
- **Verification:** `1,477/1,477` C++ unit tests + `41/41` confidence tests + `27/27` cross-ISA dispatch tests + `0` ASan/UBSan/LSan leaks + bit-exact `1T == 4T == 8T == reversed == chunked` SHA-256 determinism.

## Forensic Analysis of Phase-1/2/3/4 Bottlenecks
1. **Redundant `q[e]` extrinsic pass on converged iterations**: Skips `q[e]` update on convergence.
2. **64-bit `double` message footprint & SIMD stack spills**: 32-bit `float` 64-byte aligned hot arrays keep `BB_[[144,12,12]]` hot working set inside L1 (30.04 KB); v4.0.0 eliminates stack spills in `min12_sign_f32` and vectorizes `c2v_write_f32` across 16-lane AVX-512F / 8-lane AVX2 registers.
3. **Unnecessary syndrome checks on zero-flip iterations**: Skips `satisfies_syndrome()` when `flips_iter == 0` and aborts stalled legs early.
4. **Sequential Stage-2 tail & Stage-3b `O(m*n)` scans**: Scale-aware adaptive Relay leg capping (`large_graph_max_sets=3` for `n > 1000` or residual `syn_wt/m >= 0.25`, `compact_max_sets=8` for `n <= 512`, `leg_stagnation_limit=2` early bailout) and strictly local `O(|active| + |used|)` frontier + counting-sort bucket packing in Stage 3b Cluster OSD-0.

## Built-in Verified Codes (Exported to `data/*.csv`)
- **Steane `[[7,1,3]]`** (`steane_{hx,hz,lx,lz}.csv`)
- **Rotated Surface `[[9,1,3]]`** (`surface_d3_{hx,hz,lx,lz}.csv`) & **`[[25,1,5]]`**
- **IBM Bivariate-Bicycle `[[72,12,6]]`** (`l=6, m=6, A=x^3+y+y^2, B=y^3+x+x^2`, `rank=30, k=12`, `bb72_*.csv`)
- **IBM Gross Code `[[144,12,12]]`** (`l=12, m=6, A=x^3+y+y^2, B=y^3+x+x^2`, `rank=66, k=12`, `bb144_*.csv`)

## 4-Stage Hybrid Fusion Architecture (Zero Heap Allocation in `decode()`)
- **Stage 0**: Exact single-qubit syndrome signature open-addressed hash table (with bit-for-bit CSC verification).
- **Stage 1**: Row-wise serial (Layered, default; Flooding via `--flooding`) adaptive-damped Normalized Min-Sum BP (`alpha(i)=1-2^-i`, LLR clip `±25`, `float` flat CSR/CSC, `kStackDeg=128` fast path, oscillation flip tracking).
- **Stage 2**: Disordered-memory Relay-BP ensemble (`gamma_v ~ Uniform[-0.30, 0.70]`, `pre_iter=6`, `num_sets=16` with adaptive scale-aware cap, `set_max_iter=18`, `stop_nconv=1`, `stall_limit=4`, `leg_stagnation_limit=2`).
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
  - Supports portable builds via `QLDPC_PORTABLE=1` (omits `-march=native`). Includes `CITATION.cff`, `.github/workflows/ci.yml`, and `.github/workflows/wheels.yml` (`pypa/cibuildwheel`, `py3-none-manylinux_2_28_x86_64`, `QLDPC_RUNTIME_DISPATCH=1`).

## Dual Licensing
- **Open Source (`AGPL-3.0-only`)**: `qLDPC-Fusion` is free and open-source under the GNU Affero General Public License v3.0 (`LICENSE`), including for academic research, benchmarking, and open-source projects (such as Unitary Foundation challenges).
- **Commercial License**: For proprietary, closed-source, or internal commercial deployment without AGPL-3.0-only copyleft obligations, a separate commercial license is available upon request from the maintainers.

## Build, Test & Run Commands (v7.3.0)
```bash
# Make (Release -O3 -march=native, zero dependencies, pthread only)
make -j            # builds build/qldpc_bench & build/qldpc_tests
make shared        # builds build/libqldpc_fusion.so (C ABI v7.3.0)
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

See `FORENSIC_AUDIT.md` for full forensic audit history (v7.3.0 verified at 1,477/1,477 C++ tests + 41/41 confidence + 27/27 dispatch tests under Release `AVX-512F`, `AVX2`, and ASan/UBSan/LSan `Scalar`, plus zero-warning `QLDPC_PORTABLE=1`), measured Surface d5 `.b8` benchmark numbers across all 5 presets, historical v2.0–v7.0 audit entries, and L1/L2/L3 cache footprint breakdown.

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

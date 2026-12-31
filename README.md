# qLDPC-Fusion v7.1.1 — PanDEMonium-FEED + 4-Stage Hybrid Fusion qLDPC Decoder (Pure C++20)

[[https://github.com/rudra-core-infra/qLDPC-Fusion/actions/workflows/ci.yml/badge.svg]](https://github.com/rudra-core-infra/qLDPC-Fusion/actions/workflows/ci.yml)
[[https://img.shields.io/pypi/v/qldpc-fusion.svg]](https://pypi.org/project/qldpc-fusion/)
[[https://img.shields.io/badge/License-AGPL--3.0--only-blue.svg]](LICENSE)

### Quickstart (Python / Sinter)

```bash
pip install qldpc-fusion
```

```python
import sinter, qldpc_fusion

stats = sinter.collect(
    tasks=tasks,
    decoders=["qldpc_fusion_feed", "qldpc_fusion_challenge"],
    custom_decoders=qldpc_fusion.custom_decoders(),
)
```

### Circuit-Level `qldpc-memory` Benchmarks (`v7.1.0` PanDEMonium-FEED, 10,000 Pooled X+Z Shots)

Verified on AMD Ryzen 5 8600G (AVX-512F, `qldpc_bench --batch-b8 --threads 8`, `5,000 X + 5,000 Z = 10,000` pooled shots per code, `100.000%` convergence across all 60,000 shots) compared against official Unitary Foundation Decoder Challenge v0.1.0 `#1 baseline-relaybp`:

| Code (Circuit-Level) | `qldpc_fusion_feed` (10k shots, 95% CI) | `qldpc_fusion_challenge` (10k shots, 95% CI) | `#1 baseline-relaybp` (v0.1.0, 95% CI) |
| :--- | :--- | :--- | :--- |
| **`72-12-6` (`p=0.004`)** | **1.77%** (`177/10k`, `[1.53%, 2.05%]`) | **1.23%** (`123/10k`, `[1.03%, 1.47%]`) | 2.08% (`[1.88%, 2.31%]`) |
| **`56-6-7` (`p=0.004`)** | 1.39% (`139/10k`, `[1.18%, 1.64%]`) | **0.75%** (`75/10k`, `[0.60%, 0.94%]`) | 0.76% (`[0.65%, 0.89%]`) |
| **`48-4-7` (`p=0.0035`)** | 1.38% (`138/10k`, `[1.17%, 1.63%]`) | **0.67%** (`67/10k`, `[0.53%, 0.85%]`) | 1.01% (`[0.91%, 1.12%]`) |

> Per-basis `qldpc_fusion_challenge` rates (`5,000` shots each): `72-12-6` X `1.26%` / Z `1.20%`; `56-6-7` X `0.80%` / Z `0.70%`; `48-4-7` X `0.70%` / Z `0.64%`.


Standalone, zero-dependency C++20 real-time CPU decoder targeting x86-64 Linux/WSL (`-O3 -march=native` or `QLDPC_PORTABLE=1`), fusing the **v5.0.0 Interleaved PanDEMonium Flooding AVX-512F FP32 BP + OSD-CS + Coset LSE + Residual Beam-A*** generator with **FEED Stages 2–4** (*Free Energy Estimator for Decoding*, arXiv:2612.35012, Section III.3 Hybrid-FEED): offline Zobrist hash weight-3/weight-4 DEM stabilizer discovery, zero-alloc greedy valley descent before scoring/consensus, disjoint-fragment recombination, and low-temperature Free Energy class selection ($F_\ell = E_\ell - S_\ell$), alongside lock-free `std::thread` multi-core batch execution, bit-parallel 64-bit GF(2) Stage-3b OSD-0/OSD-CS, a **Cluster-Norm Confidence Switching Gate** (arXiv:2611.21906), native Stim `.b8` binary I/O, a C ABI shared library (`libqldpc_fusion.so`), a pip-installable zero-dependency Python/Sinter package (`python/qldpc_fusion/` + `scripts/qldpc_sinter.py`), and overlapping sliding-window multi-round decoding.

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

## Large-Scale Stress, Waterfall & 100k-Shot Endurance (v7.1.1)

Measured natively on **AMD Ryzen 5 8600G (`AVX-512F`, 8 threads)** after the `v7.1.1` Surface-to-DNA forensic audit (`F-01..F-22`, `1,353` C++ + `67` Python tests, 0 ASan/UBSan/LSan errors). Every run achieved **100.000% convergence**:

### 1. Massive Circuit-Level Hypergraph Scaling (`p = 0.002`, `fast`, 8T)

| Code (`[[n, k, d]]`) | DEM Size (`det` / `mech` / `obs`) | Shots | Wall Time | Throughput | Convergence | Logical Error Rate (95% Wilson CI) |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| **IBM Two-Gross `[[288, 12, 18]]`** | `10,368` / `276,480` / `12` | `2,000` | `123.73 s` | `16.2 shots/s` | `100.000%` | **0.050%** (`1/2,000`, `[0.009%, 0.283%]`) |
| **Distance-20 `[[288, 4, 20]]`** | `11,520` / `257,184` / `4` | `500` | `32.34 s` | `15.5 shots/s` | `100.000%` | **0.200%** (`1/500`, `[0.035%, 1.124%]`) |
| **High-Rate `[[300, 60, 14]]` (`k=60`)** | `10,080` / `289,380` / `60` | `200` | `28.51 s` | `7.0 shots/s` | `100.000%` | **14.50%** (`29/200`, `[10.29%, 20.05%]`) |
| **IBM Gross `[[144, 12, 12]]`** | `6,912` / `99,648` / `12` | `500` | `12.12 s` | `41.3 shots/s` | `100.000%` | **2.60%** (`13/500`, `[1.53%, 4.40%]`) |

### 2. Exponential Threshold Waterfall & `nuclear` Showcase (`72-12-6`, `det=432, mech=16,488`, 8T)

| Physical Noise `p` | Preset | Shots | Throughput | Convergence | Logical Error Rate (95% Wilson CI) |
| :--- | :--- | ---: | ---: | ---: | :--- |
| `0.005` | `feed` | `1,000` | `26.6 shots/s` | `100.000%` | **5.00%** (`50/1,000`, `[3.81%, 6.53%]`) |
| `0.004` | `feed` | `1,000` | `40.1 shots/s` | `100.000%` | **1.70%** (`17/1,000`, `[1.06%, 2.71%]`) |
| `0.004` | `challenge` | `5,000` | `20.5 shots/s` | `100.000%` | **0.92%** (`46/5,000`, `[0.69%, 1.22%]`) |
| `0.004` | `nuclear` | `1,000` | `11.4 shots/s` | `100.000%` | **0.90%** (`9/1,000`, `[0.47%, 1.70%]`) |
| `0.003` | `feed` | `1,000` | `76.0 shots/s` | `100.000%` | **0.20%** (`2/1,000`, `[0.05%, 0.73%]`) |
| `0.002` | `feed` | `1,000` | `128.6 shots/s` | `100.000%` | **0.00%** (`0/1,000`, `[0.00%, 0.38%]`) |

### 3. Determinism, Zero-Leak Endurance & Red-Team Gates
- **100,000-Shot Endurance (`72-12-6 @ p=0.004`, `fast`, 8T):** `100,000` consecutive shots decoded in `240.53 s` (**`415.8 shots/s`**) with **`VmRSS: 66.54 MB → 66.54 MB` (`+0.00 MB` leak)**.
- **Bit-Exact SHA-256 Determinism (`1,000` shots):** `1T == 4T == 8T == chunk_size=17 == reversed` verified bit-for-bit across both `qldpc_fusion` (`sha256=7fbe0f56b2209780`) and `qldpc_fusion_feed` (`sha256=6bd0a303f169fb35`).
- **Adversarial Input Fuzzer:** Cleanly handles `p=1e-400` subnormal underflow, inline `repeat { ... } <directive>`, duplicate `error(1.0)` XOR-cancellation, and `0`-shot batches; cleanly rejects negative CLI counts and `UINT64_MAX` detector ID overflows.

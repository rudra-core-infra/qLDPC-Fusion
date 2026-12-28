#!/usr/bin/env python3
"""
Head-to-head baseline comparison script (NOT a C++ build dependency).

Phase-4 upgrades:
  - Fixed `quantumgizmos/ldpc` BpOsdDecoder `error_channel` to pass a Python list of
    floats (`[float(x) for x in error_probs]`), NOT numpy.ndarray.
  - Replaced O(m*n) dense `matvec_mod2` with O(nnz) sparse row-index XOR (plus
    scipy.sparse CSC support when installed) so large DEMs (720 x 12,705) run in < 1 s.

Usage:
  python3 qldpc_decoder/scripts/compare_baselines.py --code bb144 --shots 2000 --p 0.03
  python3 qldpc_decoder/scripts/compare_baselines.py --dem qldpc_decoder/data/rotated_surface_d5_r5.dem --shots 5000
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import random
import re
import subprocess
import time
from typing import Dict, List, Sequence, Tuple

ROOT = pathlib.Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
BENCH_BIN = ROOT / "build" / "qldpc_bench"


def load_csv_sparse(path: pathlib.Path) -> Tuple[int, int, List[List[int]]]:
    """Load binary CSV into sparse row-index lists: (num_rows, num_cols, row_cols)."""
    row_cols: List[List[int]] = []
    num_cols = 0
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            vals = [int(tok) for tok in s.replace(" ", ",").split(",") if tok != ""]
            if num_cols == 0:
                num_cols = len(vals)
            row_cols.append([j for j, v in enumerate(vals) if v & 1])
    return len(row_cols), num_cols, row_cols


def _xor_cancel(ids: List[int]) -> Tuple[int, ...]:
    parity: Dict[int, int] = {}
    for x in ids:
        parity[x] = parity.get(x, 0) ^ 1
    return tuple(sorted(k for k, v in parity.items() if v == 1))


def load_stim_dem_sparse(
    path: pathlib.Path,
) -> Tuple[int, int, int, List[List[int]], List[List[int]], List[List[int]], List[float]]:
    """
    Zero-dependency sparse Stim DEM parser matching C++20 StimDEM semantics.
    Returns (num_detectors, num_obs, num_mechs, h_rows, h_cols, l_rows, error_probs).
    """
    raw_lines = []
    for line in path.read_text(encoding="utf-8").splitlines():
        s = line.split("#", 1)[0].strip()
        if s:
            raw_lines.append(s)

    det_offset = 0
    max_det = 0
    max_obs = 0
    mechs: Dict[Tuple[Tuple[int, ...], Tuple[int, ...]], float] = {}

    def exec_block(lines: List[str], start: int, end: int) -> None:
        nonlocal det_offset, max_det, max_obs
        i = start
        while i < end:
            line = lines[i]
            if line.startswith("repeat"):
                m = re.match(r"repeat\s+(\d+)\s*\{", line)
                if not m:
                    raise ValueError(f"Malformed repeat line: {line}")
                reps = int(m.group(1))
                nesting = 1
                j = i + 1
                while j < end and nesting > 0:
                    nesting += lines[j].count("{") - lines[j].count("}")
                    if nesting == 0:
                        break
                    j += 1
                for _ in range(reps):
                    exec_block(lines, i + 1, j)
                i = j + 1
                continue
            if line.startswith("shift_detectors"):
                m = re.match(r"shift_detectors(?:\([^)]*\))?\s+(\d+)", line)
                if m:
                    det_offset += int(m.group(1))
                i += 1
                continue
            if line.startswith("detector"):
                for tok in re.findall(r"[Dd](\d+)", re.sub(r"\([^)]*\)", "", line)):
                    max_det = max(max_det, det_offset + int(tok) + 1)
                i += 1
                continue
            if line.startswith("logical_observable"):
                for tok in re.findall(r"[Ll](\d+)", line):
                    max_obs = max(max_obs, int(tok) + 1)
                i += 1
                continue
            if line.startswith("error("):
                m = re.match(r"error\(([^)]+)\)\s*(.*)", line)
                if not m:
                    raise ValueError(f"Malformed error line: {line}")
                p = float(m.group(1))
                dets, obs = [], []
                for tok in m.group(2).replace("^", " ").split():
                    if tok[0] in ("D", "d"):
                        d = det_offset + int(tok[1:])
                        dets.append(d)
                        max_det = max(max_det, d + 1)
                    elif tok[0] in ("L", "l"):
                        l_id = int(tok[1:])
                        obs.append(l_id)
                        max_obs = max(max_obs, l_id + 1)
                dk = _xor_cancel(dets)
                ok = _xor_cancel(obs)
                if p > 0.0 and (dk or ok):
                    key = (dk, ok)
                    if key in mechs:
                        p1 = mechs[key]
                        mechs[key] = p1 * (1.0 - p) + p * (1.0 - p1)
                    else:
                        mechs[key] = p
            i += 1

    exec_block(raw_lines, 0, len(raw_lines))
    n_mech = len(mechs)
    h_rows: List[List[int]] = [[] for _ in range(max_det)]
    h_cols: List[List[int]] = [[] for _ in range(n_mech)]
    l_rows: List[List[int]] = [[] for _ in range(max_obs)]
    probs: List[float] = []
    for j, ((dk, ok), p) in enumerate(mechs.items()):
        probs.append(float(p))
        for d in dk:
            h_rows[d].append(j)
            h_cols[j].append(d)
        for o in ok:
            l_rows[o].append(j)
    return max_det, max_obs, n_mech, h_rows, h_cols, l_rows, probs


def sparse_matvec_mod2(row_cols: Sequence[Sequence[int]], vec: Sequence[int]) -> List[int]:
    """Fast O(nnz) sparse binary matrix-vector product mod 2."""
    out: List[int] = []
    for cols in row_cols:
        acc = 0
        for j in cols:
            acc ^= vec[j]
        out.append(acc & 1)
    return out


def sparse_syndrome_from_cols(
    num_rows: int, h_cols: Sequence[Sequence[int]], active_cols: Sequence[int]
) -> List[int]:
    """Ultra-fast O(weight(err) * avg_col_deg) syndrome computation."""
    syn = [0] * num_rows
    for j in active_cols:
        for r in h_cols[j]:
            syn[r] ^= 1
    return syn


def sparse_rows_to_cols(num_cols: int, row_cols: Sequence[Sequence[int]]) -> List[List[int]]:
    col_rows: List[List[int]] = [[] for _ in range(num_cols)]
    for r, cols in enumerate(row_cols):
        for j in cols:
            col_rows[j].append(r)
    return col_rows


def wilson_ci95(errors: int, total: int, z: float = 1.959963984540054) -> Tuple[float, float]:
    if total == 0:
        return (0.0, 0.0)
    p = errors / total
    z2 = z * z
    denom = 1.0 + z2 / total
    center = (p + z2 / (2.0 * total)) / denom
    rad = (z / denom) * math.sqrt((p * (1.0 - p)) / total + z2 / (4.0 * total * total))
    lo = 0.0 if errors == 0 else max(0.0, center - rad)
    hi = 1.0 if errors == total else min(1.0, center + rad)
    return (lo, hi)


def percentiles(vals_us: List[float]) -> dict:
    s = sorted(vals_us)
    n = len(s)

    def pct(q: float) -> float:
        pos = q * (n - 1)
        lo = int(math.floor(pos))
        hi = int(math.ceil(pos))
        frac = pos - lo
        return s[lo] * (1.0 - frac) + s[hi] * frac

    return {
        "avg": sum(s) / n,
        "p50": pct(0.50),
        "p95": pct(0.95),
        "p99": pct(0.99),
        "p999": pct(0.999),
        "max": s[-1],
    }


def evaluate_corrections_sparse(
    num_rows: int,
    h_cols: Sequence[Sequence[int]],
    active_errors: Sequence[Sequence[int]],
    corrections: Sequence[Sequence[int]],
    l_rows: Sequence[Sequence[int]],
) -> Tuple[int, float]:
    logical_errs = 0
    conv_cnt = 0
    for err_idx, corr, in zip(active_errors, corrections):
        ok, _ = corr
        if not ok:
            logical_errs += 1
            continue
        conv_cnt += 1
        c_bits = corr[1]
        # Verify sparse logical parity: (L * e) ^ (L * c) == 0 mod 2
        err_set = set(err_idx)
        log_fail = False
        for cols in l_rows:
            parity = 0
            for j in cols:
                parity ^= (1 if j in err_set else 0) ^ (c_bits[j] & 1)
            if parity:
                log_fail = True
                break
        if log_fail:
            logical_errs += 1
    return logical_errs, conv_cnt / len(active_errors)


def print_row(name: str, errs: int, total: int, conv: float, lat: dict) -> None:
    lo, hi = wilson_ci95(errs, total)
    print(
        f"{name:<30} {errs:>6}/{total:<6} {errs/total:>8.5f} "
        f"[{lo:.4f},{hi:.4f}] {conv*100:>6.2f}% "
        f"{lat['avg']:>8.2f} {lat['p50']:>8.2f} {lat['p99']:>8.2f} {lat['p999']:>8.2f} {lat['max']:>8.2f}"
    )


def run_cpp_stdin(
    target_flags: List[str],
    syndromes: List[List[int]],
    extra_flags: List[str],
) -> Tuple[List[Tuple[bool, List[int]]], List[float]]:
    cmd = [str(BENCH_BIN), *target_flags, "--decode-stdin", *extra_flags]
    payload = "\n".join("".join("1" if b else "0" for b in s) for s in syndromes) + "\n"
    proc = subprocess.run(cmd, input=payload, text=True, capture_output=True, check=True)
    results: List[Tuple[bool, List[int]]] = []
    lats: List[float] = []
    for line in proc.stdout.splitlines():
        obj = json.loads(line)
        results.append((bool(obj["conv"]), [int(ch) for ch in obj["corr"]]))
        lats.append(float(obj["us"]))
    return results, lats


def build_backend_matrix(num_rows: int, num_cols: int, h_rows: Sequence[Sequence[int]]):
    """Build scipy.sparse.csc_matrix when available, else dense numpy.uint8."""
    import numpy as np

    try:
        import scipy.sparse as sp

        row_idx: List[int] = []
        col_idx: List[int] = []
        for r, cols in enumerate(h_rows):
            for c in cols:
                row_idx.append(r)
                col_idx.append(c)
        data = np.ones(len(row_idx), dtype=np.uint8)
        return sp.csc_matrix((data, (row_idx, col_idx)), shape=(num_rows, num_cols), dtype=np.uint8)
    except ImportError:
        h_np = np.zeros((num_rows, num_cols), dtype=np.uint8)
        for r, cols in enumerate(h_rows):
            for c in cols:
                h_np[r, c] = 1
        return h_np


def build_ldpc_kwargs(
    error_probs: List[float] | float,
    osd_method: str = "OSD_0",
    osd_order: int = 0,
) -> dict:
    """Construct BpOsdDecoder kwargs with Python list error_channel (fixes ldpc TypeError)."""
    kwargs: dict = {
        "bp_method": "minimum_sum",
        "ms_scaling_factor": 0.0,
        "max_iter": 50,
        "osd_method": osd_method,
        "osd_order": osd_order,
    }
    if isinstance(error_probs, (int, float)):
        kwargs["error_rate"] = float(error_probs)
    else:
        # quantumgizmos/ldpc requires a Python list of floats (NOT numpy.ndarray).
        kwargs["error_channel"] = [float(x) for x in error_probs]
    return kwargs


def try_run_ldpc_bposd(
    num_rows: int,
    num_cols: int,
    h_rows: Sequence[Sequence[int]],
    syndromes: List[List[int]],
    error_probs: List[float] | float,
    osd_method: str = "OSD_0",
    osd_order: int = 0,
) -> Tuple[List[Tuple[bool, List[int]]], List[float]] | None:
    try:
        import numpy as np
        from ldpc import BpOsdDecoder
    except ImportError:
        return None
    h_mat = build_backend_matrix(num_rows, num_cols, h_rows)
    kwargs = build_ldpc_kwargs(error_probs, osd_method=osd_method, osd_order=osd_order)
    dec = BpOsdDecoder(h_mat, **kwargs)
    results: List[Tuple[bool, List[int]]] = []
    lats: List[float] = []
    for syn in syndromes:
        s_np = np.array(syn, dtype=np.uint8)
        t0 = time.perf_counter_ns()
        c_np = dec.decode(s_np)
        t1 = time.perf_counter_ns()
        lats.append((t1 - t0) / 1000.0)
        c_list = [int(v) & 1 for v in c_np.tolist()]
        syn_chk = sparse_matvec_mod2(h_rows, c_list)
        results.append((syn_chk == syn, c_list))
    return results, lats


def try_run_relay_bp(
    num_rows: int,
    num_cols: int,
    h_rows: Sequence[Sequence[int]],
    syndromes: List[List[int]],
    error_probs: List[float] | float,
) -> Tuple[List[Tuple[bool, List[int]]], List[float]] | None:
    try:
        import numpy as np
        import relay_bp
    except ImportError:
        return None
    h_mat = build_backend_matrix(num_rows, num_cols, h_rows)
    priors = (
        np.full(num_cols, float(error_probs), dtype=np.float64)
        if isinstance(error_probs, (int, float))
        else np.asarray([float(x) for x in error_probs], dtype=np.float64)
    )
    dec = relay_bp.RelayDecoderF64(
        h_mat,
        error_priors=priors,
        pre_iter=6,
        num_sets=16,
        set_max_iter=18,
        gamma0=0.25,
        gamma_dist_interval=(-0.30, 0.70),
        stop_nconv=1,
    )
    results: List[Tuple[bool, List[int]]] = []
    lats: List[float] = []
    for syn in syndromes:
        s_np = np.array(syn, dtype=np.uint8)
        t0 = time.perf_counter_ns()
        c_np = np.asarray(dec.decode(s_np), dtype=np.uint8)
        t1 = time.perf_counter_ns()
        lats.append((t1 - t0) / 1000.0)
        c_list = [int(v) & 1 for v in c_np.tolist()]
        syn_chk = sparse_matvec_mod2(h_rows, c_list)
        results.append((syn_chk == syn, c_list))
    return results, lats


def main() -> int:
    ap = argparse.ArgumentParser(description="Compare C++20 4-stage decoder against quantumgizmos/ldpc and relay-bp")
    ap.add_argument("--code", choices=["bb72", "bb144"], default="bb144")
    ap.add_argument("--dem", type=str, default="", help="Optional Stim .dem file for circuit-level noise comparison")
    ap.add_argument("--shots", type=int, default=2000)
    ap.add_argument("--p", type=float, default=0.03)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--osd-cs10", action="store_true", help="Include optional quantumgizmos/ldpc BP+OSD_CS (order=10) row")
    args = ap.parse_args()

    if not BENCH_BIN.exists():
        print("Missing compiled binary. Run: make -C qldpc_decoder -j")
        return 1

    t_gen0 = time.perf_counter()
    rng = random.Random(args.seed)
    active_errors: List[List[int]] = []
    syndromes: List[List[int]] = []

    if args.dem:
        dem_path = pathlib.Path(args.dem)
        if not dem_path.exists():
            print(f"DEM file not found: {dem_path}")
            return 1
        num_rows, num_obs, num_cols, h_rows, h_cols, l_rows, probs = load_stim_dem_sparse(dem_path)
        for _ in range(args.shots):
            err_idx = [j for j in range(num_cols) if rng.random() < probs[j]]
            active_errors.append(err_idx)
            syndromes.append(sparse_syndrome_from_cols(num_rows, h_cols, err_idx))
        target_flags = ["--dem", str(dem_path)]
        error_arg: List[float] | float = probs
        header = (
            f"Stim DEM: {dem_path.name} (det={num_rows}, mech={num_cols}, obs={num_obs}) "
            f"| shots={args.shots} | seed={args.seed}"
        )
    else:
        hx_path = DATA_DIR / f"{args.code}_hx.csv"
        lx_path = DATA_DIR / f"{args.code}_lx.csv"
        if not hx_path.exists():
            print("Missing exported CSV files. Run: ./qldpc_decoder/build/qldpc_bench --export-bb qldpc_decoder/data")
            return 1
        num_rows, num_cols, h_rows = load_csv_sparse(hx_path)
        _, _, l_rows = load_csv_sparse(lx_path)
        h_cols = sparse_rows_to_cols(num_cols, h_rows)
        for _ in range(args.shots):
            err_idx = [j for j in range(num_cols) if rng.random() < args.p]
            active_errors.append(err_idx)
            syndromes.append(sparse_syndrome_from_cols(num_rows, h_cols, err_idx))
        target_flags = ["--code", args.code, "--p", f"{args.p:.6f}"]
        error_arg = args.p
        header = f"{args.code.upper()} | Z-error p={args.p} | shots={args.shots} | seed={args.seed}"

    t_gen = time.perf_counter() - t_gen0
    print(f"\nHead-to-Head Baseline Comparison: {header} (sparse prep {t_gen:.2f}s)")
    print("-" * 120)
    print(f"{'Decoder':<30} {'Errs/Shots':>13} {'LER':>8} {'Wilson 95% CI':>17} {'Conv%':>7} {'avg':>8} {'p50':>8} {'p99':>8} {'p99.9':>8} {'max(us)':>8}")
    print("-" * 120)

    for label, flags in [
        ("C++20 S1 only (Layered)", ["--layered", "--no-stage0", "--no-relay", "--no-stage3"]),
        ("C++20 4-Stage (Flooding)", ["--flooding", "--stage0", "--relay", "--stage3"]),
        ("C++20 4-Stage (Layered)", ["--layered", "--stage0", "--relay", "--stage3"]),
    ]:
        res, lats = run_cpp_stdin(target_flags, syndromes, flags)
        errs, conv_rate = evaluate_corrections_sparse(num_rows, h_cols, active_errors, res, l_rows)
        print_row(label, errs, args.shots, conv_rate, percentiles(lats))

    ldpc_res = try_run_ldpc_bposd(num_rows, num_cols, h_rows, syndromes, error_arg, osd_method="OSD_0", osd_order=0)
    if ldpc_res is not None:
        errs, conv_rate = evaluate_corrections_sparse(num_rows, h_cols, active_errors, ldpc_res[0], l_rows)
        print_row("ldpc BP+OSD_0 (ms=0.0)", errs, args.shots, conv_rate, percentiles(ldpc_res[1]))
    else:
        print(f"{'ldpc BP+OSD_0 (ms=0.0)':<30} (not installed — install via `pip install ldpc`)")

    if args.osd_cs10:
        ldpc_cs = try_run_ldpc_bposd(num_rows, num_cols, h_rows, syndromes, error_arg, osd_method="OSD_CS", osd_order=10)
        if ldpc_cs is not None:
            errs, conv_rate = evaluate_corrections_sparse(num_rows, h_cols, active_errors, ldpc_cs[0], l_rows)
            print_row("ldpc BP+OSD_CS10 (ms=0.0)", errs, args.shots, conv_rate, percentiles(ldpc_cs[1]))
        else:
            print(f"{'ldpc BP+OSD_CS10 (ms=0.0)':<30} (not installed — install via `pip install ldpc`)")

    relay_res = try_run_relay_bp(num_rows, num_cols, h_rows, syndromes, error_arg)
    if relay_res is not None:
        errs, conv_rate = evaluate_corrections_sparse(num_rows, h_cols, active_errors, relay_res[0], l_rows)
        print_row("relay-bp (Rust/PyPI)", errs, args.shots, conv_rate, percentiles(relay_res[1]))
    else:
        print(f"{'relay-bp (Rust/PyPI)':<30} (not installed — install via `pip install relay-bp`)")

    print("-" * 120)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

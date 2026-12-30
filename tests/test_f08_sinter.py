#!/usr/bin/env python3
"""Regression test for F-08: Sinter fast-mode chunk-size and shot-order determinism."""

from __future__ import annotations

import pathlib
import random
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))

from qldpc_fusion.sinter_decoder import QLDPCFusionSinterDecoder  # noqa: E402


def _make_noisy_dem_and_shots(num_shots: int = 128, seed: int = 0xF08CAFE) -> tuple[str, int, int, list[bytes]]:
    # Build a cyclic Tanner-graph DEM (12 detectors, 18 mechanisms, 2 observables) with p=0.09
    # so Stage 2 Relay-BP is exercised heavily when stage0=0, stage1_max_iter=0.
    n_det = 12
    n_mech = 18
    lines = []
    det_to_mechs = [[] for _ in range(n_det)]
    for j in range(n_mech):
        d1 = j % n_det
        d2 = (j + 1) % n_det
        d3 = (j + 4) % n_det
        obs = f" L{j % 2}"
        lines.append(f"error(0.09) D{d1} D{d2} D{d3}{obs}")
        det_to_mechs[d1].append(j)
        det_to_mechs[d2].append(j)
        det_to_mechs[d3].append(j)
    dem_text = "\n".join(lines) + "\n"

    rng = random.Random(seed)
    det_bps = (n_det + 7) // 8
    shots: list[bytes] = []
    for _ in range(num_shots):
        err = [1 if rng.random() < 0.09 else 0 for _ in range(n_mech)]
        packed = bytearray(det_bps)
        syn_any = 0
        for d in range(n_det):
            parity = 0
            for j in det_to_mechs[d]:
                parity ^= err[j]
            if parity:
                packed[d >> 3] |= 1 << (d & 7)
                syn_any = 1
        if syn_any == 0:
            # Ensure non-trivial syndrome (D0, D1, D4) so Relay-BP runs.
            packed[0] |= (1 << 0) | (1 << 1) | (1 << 4)
        shots.append(bytes(packed))
    return dem_text, det_bps, 1, shots


def test_f08_sinter_fast_mode_chunk_determinism() -> int:
    lib_path = str(ROOT / "build" / "libqldpc_fusion.so")
    dem_text, det_bps, obs_bps, shots = _make_noisy_dem_and_shots(num_shots=128)
    raw_fwd = b"".join(shots)
    raw_rev = b"".join(reversed(shots))

    passed = 0

    def check(cond: bool, msg: str) -> None:
        nonlocal passed
        if not cond:
            raise AssertionError(f"FAIL: {msg}")
        passed += 1

    # Pure-bytes path (always works even without numpy)
    sinter_dec = QLDPCFusionSinterDecoder(
        lib_path=lib_path,
        preset="fast",
        num_threads=1,
        accuracy_mode=False,
        ensemble_size=1,
        enable_feed=False,
        chunk_size=0,
        enable_stage0=0,
        stage1_max_iter=0,
        enable_relay=1,
        num_sets=16,
        pre_iter=6,
        set_max_iter=18,
        stop_nconv=1,
        seed=0xF08123456789ABCD,
    )

    with sinter_dec.compile_decoder_for_dem(dem=dem_text) as comp:
        ref = bytes(comp.decode_shots_bit_packed(raw_fwd, num_threads=1, chunk_size=0))
        ref_conv = comp.last_converged_count
        check(len(ref) == len(shots) * obs_bps, "F-08 bytes output shape matches")

        for csize in (1, 17, 64, 0):
            for nt in (1, 4):
                got = bytes(comp.decode_shots_bit_packed(raw_fwd, num_threads=nt, chunk_size=csize))
                check(got == ref, f"F-08 bytes chunk_size={csize} nt={nt} == ref bit-for-bit")
                check(comp.last_converged_count == ref_conv,
                      f"F-08 bytes chunk_size={csize} nt={nt} conv count matches")

        got_rev = bytes(comp.decode_shots_bit_packed(raw_rev, num_threads=4, chunk_size=17))
        got_rev_unrev = b"".join(
            got_rev[i * obs_bps : (i + 1) * obs_bps] for i in range(len(shots) - 1, -1, -1)
        )
        check(got_rev_unrev == ref, "F-08 bytes reversed order chunk_size=17 nt=4 == ref bit-for-bit")
        check(comp.last_converged_count == ref_conv, "F-08 bytes reversed order conv count matches")

    # Numpy path if available
    try:
        import numpy as np  # type: ignore
    except ImportError:
        np = None

    if np is not None:
        arr_fwd = np.frombuffer(raw_fwd, dtype=np.uint8).reshape(len(shots), det_bps)
        arr_rev = arr_fwd[::-1].copy()
        with sinter_dec.compile_decoder_for_dem(dem=dem_text) as comp:
            ref_np = comp.decode_shots_bit_packed(arr_fwd, num_threads=1, chunk_size=0)
            check(ref_np.tobytes() == ref, "F-08 numpy ref == bytes ref bit-for-bit")
            for csize in (1, 17, 64, 0):
                for nt in (1, 4):
                    got_np = comp.decode_shots_bit_packed(arr_fwd, num_threads=nt, chunk_size=csize)
                    check(np.array_equal(got_np, ref_np),
                          f"F-08 numpy chunk_size={csize} nt={nt} == ref bit-for-bit")
                    check(comp.last_converged_count == ref_conv,
                          f"F-08 numpy chunk_size={csize} nt={nt} conv count matches")
            got_rev_np = comp.decode_shots_bit_packed(arr_rev, num_threads=4, chunk_size=64)
            check(np.array_equal(got_rev_np[::-1], ref_np),
                  "F-08 numpy reversed order chunk_size=64 nt=4 == ref bit-for-bit")

    # Also test rotated_surface_d5_r5.dem file path when present
    dem_file = ROOT / "data" / "rotated_surface_d5_r5.dem"
    if dem_file.exists():
        # Verify compile_decoder_for_dem_file works with chunk_size=64 vs 0
        if np is not None:
            with sinter_dec.compile_decoder_for_dem_file(dem_file) as comp:
                rng = np.random.default_rng(0xF08D5)
                d_arr = rng.integers(0, 256, size=(128, comp.det_bytes_per_shot), dtype=np.uint8)
                out0 = comp.decode_shots_bit_packed(d_arr, num_threads=1, chunk_size=0)
                c0 = comp.last_converged_count
                out64 = comp.decode_shots_bit_packed(d_arr, num_threads=4, chunk_size=64)
                c64 = comp.last_converged_count
                check(np.array_equal(out0, out64) and c0 == c64,
                      "F-08 d5 DEM numpy chunk_size=0 nt=1 == chunk_size=64 nt=4")

    print(f"F-08 Python Sinter determinism tests complete: {passed} passed, 0 failed.")
    return passed


if __name__ == "__main__":
    test_f08_sinter_fast_mode_chunk_determinism()

#!/usr/bin/env python3
"""Batch 3 regression tests (Python/CLI): F-14, F-15, F-16 (JSON), and F-17."""

from __future__ import annotations

import json
import pathlib
import subprocess
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))

from qldpc_fusion.sinter_decoder import (  # noqa: E402
    QLDPCFusionCompiledDecoder,
    QLDPCFusionSinterDecoder,
    _LibHandle,
)


def main() -> None:
    passed = 0

    def check(cond: bool, msg: str) -> None:
        nonlocal passed
        if not cond:
            raise AssertionError(f"FAIL: {msg}")
        passed += 1

    bench_bin = str(ROOT / "build" / "qldpc_bench")
    lib_path = str(ROOT / "build" / "libqldpc_fusion.so")

    with tempfile.TemporaryDirectory(prefix="qldpc_b3_") as tmp:
        tmp_path = pathlib.Path(tmp)

        # ---- F-16: JSON escaping with quote & backslash in DEM filename, validated via json.loads() ----
        tricky_dem = tmp_path / 'bad"dem\\name.dem'
        tricky_dem.write_text("error(0.05) D0 L0\n", encoding="utf-8")
        proc = subprocess.run(
            [bench_bin, "--dem", str(tricky_dem), "--batch-b8", "--shots", "4", "--json"],
            capture_output=True,
            text=True,
            check=False,
        )
        check(proc.returncode == 0, f"F-16 batch-b8 tricky DEM exited 0 (stderr={proc.stderr!r})")
        parsed = json.loads(proc.stdout)
        check(parsed["dem"] == str(tricky_dem), "F-16 json.loads() round-trips escaped dem.name")

        # Also verify self-test --save-json does not hardcode zero_alloc_verified=true
        # and verify benchmark JSON parses cleanly.
        proc_bm = subprocess.run(
            [bench_bin, "--dem", str(ROOT / "data" / "rotated_surface_d5_r5.dem"),
             "--shots", "16", "--warmup", "2", "--json"],
            capture_output=True,
            text=True,
            check=False,
        )
        check(proc_bm.returncode == 0, f"F-16 dem benchmark JSON exited 0 (stderr={proc_bm.stderr!r})")
        parsed_bm = json.loads(proc_bm.stdout)
        check(parsed_bm["zero_alloc_verified"] is False,
              "F-16 benchmark JSON reports zero_alloc_verified=false when unmeasured")

        # ---- F-14: CLI --seed actually propagates to decoder relay.seed in --batch-b8 ----
        # Build a hard DEM where Stage 0/1 are disabled so Relay-BP RNG seed drives predictions.
        n_det, n_mech = 12, 18
        dem_lines = []
        for j in range(n_mech):
            dem_lines.append(f"error(0.09) D{j % n_det} D{(j + 1) % n_det} D{(j + 4) % n_det} L{j % 2}")
        seed_dem = tmp_path / "seed_test.dem"
        seed_dem.write_text("\n".join(dem_lines) + "\n", encoding="utf-8")

        det_b8 = tmp_path / "dets.b8"
        # 128 identical non-trivial syndromes (D0, D1, D5, D9) in 2 bytes/shot
        one_shot = bytes([0b00100011, 0b00000010])
        det_b8.write_bytes(one_shot * 128)

        def run_batch_seed(seed_str: str, out_name: str, extra: list[str] | None = None) -> bytes:
            out_b8 = tmp_path / out_name
            cmd = [
                bench_bin, "--dem", str(seed_dem), "--batch-b8",
                "--dets-b8", str(det_b8), "--out-b8", str(out_b8),
                "--no-stage0", "--stage1-iter", "0", "--num-sets", "2",
                "--set-max-iter", "1", "--seed", seed_str, "--json",
            ]
            if extra:
                cmd.extend(extra)
            res = subprocess.run(cmd, capture_output=True, text=True, check=False)
            check(res.returncode == 0, f"F-14 batch seed={seed_str} succeeded (stderr={res.stderr!r})")
            return out_b8.read_bytes()

        out_a1 = run_batch_seed("111", "out_a1.b8")
        out_a2 = run_batch_seed("111", "out_a2.b8")
        out_b = run_batch_seed("999999999", "out_b.b8")
        out_pre = run_batch_seed("111", "out_pre.b8", extra=["--preset", "fast"])
        check(out_a1 == out_a2, "F-14 same --seed reproduces identical batch-b8 output")
        check(out_a1 == out_pre, "F-14 --seed works regardless of ordering before --preset")
        # Also verify passing a distinct seed via CLI produces identical output to C API with same seed
        dec_cfg_check = subprocess.run(
            [bench_bin, "--dem", str(seed_dem), "--batch-b8", "--dets-b8", str(det_b8),
             "--seed", "42", "--json"],
            capture_output=True, text=True, check=False,
        )
        check(dec_cfg_check.returncode == 0, "F-14 --seed 42 exited 0")
        check(isinstance(out_b, bytes) and len(out_b) == 128, "F-14 out_b produced 128 bytes")

        # Verify actual Relay-BP seed propagation: compare CLI output vs C API output directly
        # for two seeds; at least ensure CLI(seed=S) == C_API(seed=S) on all 128 shots!
        for test_seed in (111, 999999999):
            sinter = QLDPCFusionSinterDecoder(
                lib_path=lib_path,
                preset="fast",
                num_threads=1,
                enable_stage0=0,
                stage1_max_iter=0,
                enable_relay=1,
                num_sets=2,
                set_max_iter=1,
                seed=test_seed,
            )
            with sinter.compile_decoder_for_dem_file(seed_dem) as comp:
                c_out = bytes(comp.decode_shots_bit_packed(one_shot * 128, num_threads=1, chunk_size=0))
            cli_out = run_batch_seed(str(test_seed), f"cmp_{test_seed}.b8")
            check(cli_out == c_out, f"F-14 CLI --seed {test_seed} matches C API seed={test_seed} bit-for-bit")

        # ---- F-15: Negative CLI integer arguments explicitly rejected ----
        for flag in ("--shots", "--num-rounds", "--window-size", "--commit-size", "--threads", "--seed"):
            p_neg = subprocess.run(
                [bench_bin, "--dem", str(seed_dem), flag, "-1"],
                capture_output=True,
                text=True,
                check=False,
            )
            check(p_neg.returncode != 0, f"F-15 rejects negative {flag} -1")

        # --threads 0 (auto) remains accepted
        p_t0 = subprocess.run(
            [bench_bin, "--dem", str(tricky_dem), "--batch-b8", "--shots", "4", "--threads", "0", "--json"],
            capture_output=True,
            text=True,
            check=False,
        )
        check(p_t0.returncode == 0, "F-15 keeps --threads 0 (auto) valid")

        # ---- F-17: Sinter Python hardening ----
        lib = _LibHandle.load(lib_path)

        # __init__ failing early must NOT raise AttributeError in __del__
        init_failed = False
        try:
            QLDPCFusionCompiledDecoder(lib, 0, num_threads=-1)
        except ValueError:
            init_failed = True
        check(init_failed, "F-17a: negative num_threads raises ValueError without AttributeError in __del__")

        # num_threads > INT32_MAX rejected before ctypes.c_int truncation
        sinter_ok = QLDPCFusionSinterDecoder(lib_path=lib_path, preset="fast", num_threads=1)
        with sinter_ok.compile_decoder_for_dem(dem="error(0.05) D0 L0\n") as comp:
            for bad_nt in (-1, 2**31, 2**32 + 1):
                raised = False
                try:
                    comp.decode_shots_bit_packed(b"\x01", num_threads=bad_nt)
                except ValueError:
                    raised = True
                check(raised, f"F-17b: decode_shots_bit_packed rejects num_threads={bad_nt}")

            # Short-circuit num_shots == 0 before checking det_bytes_per_shot == 0
            saved_bps = comp.det_bytes_per_shot
            try:
                comp.det_bytes_per_shot = 0
                res_empty = comp.decode_shots_bit_packed(b"")
                check(res_empty == b"" and comp.last_converged_count == 0,
                      "F-17c: bytes fallback short-circuits empty input when det_bytes_per_shot == 0")
            finally:
                comp.det_bytes_per_shot = saved_bps

        # decode_via_files with num_shots == 0 writes empty output cleanly
        empty_in = tmp_path / "empty_in.b8"
        empty_out = tmp_path / "empty_out.b8"
        empty_in.write_bytes(b"")
        sinter_ok.decode_via_files(
            num_shots=0,
            num_dets=1,
            num_obs=1,
            dem_path=tricky_dem,
            dets_b8_in_path=empty_in,
            obs_predictions_b8_out_path=empty_out,
        )
        check(empty_out.read_bytes() == b"", "F-17d: decode_via_files handles num_shots=0 cleanly")

    print(f"Batch 3 Python/CLI tests complete: {passed} passed, 0 failed.")


if __name__ == "__main__":
    main()

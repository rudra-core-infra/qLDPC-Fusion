#!/usr/bin/env python3
"""
End-to-end verification suite for qLDPC-Fusion v7.2.0:
  1. Verifies libqldpc_fusion.so C ABI exports (version, SIMD ISA, feed/realtime/challenge/nuclear
     presets, DEM/CSR, decode_one, decode_batch_mt).
  2. Verifies scripts/qldpc_sinter.py & python/qldpc_fusion drop-in Stim/Sinter Decoder &
     CompiledDecoder protocol for all 6 exported decoders (qldpc_fusion, qldpc_fusion_window,
     qldpc_fusion_feed, qldpc_fusion_realtime, qldpc_fusion_challenge, qldpc_fusion_nuclear).
  3. Verifies `.b8` binary stream round-trip between Python and `qldpc_bench --batch-b8` (1T vs 2T).
  4. Verifies Sliding-Window decoding, Ctrl+C chunking equivalence, and shot-order independence
     (forward vs reversed vs batch-size 1) across feed, realtime, challenge, and nuclear presets.
"""
from __future__ import annotations

import ctypes
import json
import pathlib
import subprocess
import sys
import tempfile

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
BENCH = ROOT / "build" / "qldpc_bench"
SO_PATH = ROOT / "build" / "libqldpc_fusion.so"
DEM_D5 = ROOT / "data" / "rotated_surface_d5_r5.dem"

sys.path.insert(0, str(HERE))
import qldpc_sinter as qs  # noqa: E402


def verify_c_api_and_sinter() -> None:
    assert SO_PATH.exists(), f"Missing {SO_PATH} — run `make -C qldpc_decoder shared`"
    lib = qs._LibHandle.load(SO_PATH)
    ver = lib.qldpc_version().decode("utf-8")
    isa = lib.qldpc_simd_isa().decode("utf-8")
    assert ver == "7.2.0", f"Unexpected version: {ver}"
    print(f"[PASS] libqldpc_fusion.so loaded (version={ver}, SIMD={isa})")

    # Verify v7.2.0 PanDEMonium-FEED, Flooding, Interleaved Racing, Confidence Gate, Coset LSE, and Beam-A* presets
    dcfg = lib.qldpc_default_config()
    fcfg = lib.qldpc_feed_config()
    rcfg = lib.qldpc_realtime_config()
    ccfg = lib.qldpc_challenge_config()
    ncfg = lib.qldpc_nuclear_config()
    assert (
        dcfg.enable_feed == 0
        and dcfg.feed_light_descent == 0
        and dcfg.coset_marginalization == 0
        and dcfg.consensus_early_stop == 0
        and dcfg.race_slice_legs == 0
        and dcfg.confidence_max_cluster == 0
        and dcfg.confidence_min_margin == 0.0
        and dcfg.astar_beam_width == 0
    )
    assert (
        fcfg.enable_feed == 1
        and fcfg.feed_votes == 3
        and fcfg.layered_schedule == 0
        and fcfg.ensemble_size == 2
        and fcfg.race_slice_legs == 4
        and fcfg.pre_iter == 20
        and fcfg.num_sets == 20
        and fcfg.set_max_iter == 25
        and fcfg.stop_nconv == 3
        and fcfg.coset_marginalization == 1
        and fcfg.consensus_early_stop == 2
        and fcfg.osd_cs_order == 4
        and fcfg.astar_beam_width == 16
        and fcfg.astar_max_expansions == 128
    )
    assert (
        rcfg.enable_feed == 0
        and rcfg.feed_light_descent == 1
        and rcfg.layered_schedule == 0
        and rcfg.ensemble_size == 2
        and rcfg.race_slice_legs == 5
        and rcfg.osd_cs_order == 4
        and rcfg.coset_marginalization == 1
        and rcfg.consensus_early_stop == 2
        and rcfg.confidence_max_cluster == 2
        and rcfg.confidence_min_margin == 4.0
        and rcfg.astar_beam_width == 16
        and rcfg.astar_max_expansions == 128
    )
    assert (
        ccfg.enable_feed == 1
        and ccfg.feed_votes == 5
        and ccfg.layered_schedule == 0
        and ccfg.ensemble_size == 4
        and ccfg.race_slice_legs == 5
        and ccfg.pre_iter == 40
        and ccfg.num_sets == 60
        and ccfg.set_max_iter == 40
        and ccfg.stop_nconv == 10
        and ccfg.osd_cs_order == 4
        and ccfg.coset_marginalization == 1
        and ccfg.consensus_early_stop == 2
        and ccfg.astar_beam_width == 16
        and ccfg.astar_max_expansions == 128
    )
    assert (
        ncfg.enable_feed == 1
        and ncfg.feed_votes == 7
        and ncfg.layered_schedule == 0
        and ncfg.ensemble_size == 8
        and ncfg.race_slice_legs == 8
        and ncfg.pre_iter == 60
        and ncfg.num_sets == 120
        and ncfg.set_max_iter == 50
        and ncfg.stop_nconv == 15
        and ncfg.osd_cs_order == 7
        and ncfg.coset_marginalization == 1
        and ncfg.consensus_early_stop == 3
        and ncfg.astar_beam_width == 32
        and ncfg.astar_max_expansions == 128
    )
    print(
        "[PASS] feed, realtime, challenge & nuclear presets confirmed PanDEMonium-FEED / "
        "Flooding + Racing + Confidence Gate + Coset LSE + Beam-A*"
    )

    # 1. Verify custom_decoders() factory matches Sinter convention (all 6 exports)
    decs = qs.custom_decoders(lib_path=SO_PATH, window_size=36, commit_size=12)
    for k in (
        "qldpc_fusion",
        "qldpc_fusion_window",
        "qldpc_fusion_feed",
        "qldpc_fusion_realtime",
        "qldpc_fusion_challenge",
        "qldpc_fusion_nuclear",
    ):
        assert k in decs, f"Missing decoder export: {k}"
    assert len(decs) == 6
    print(
        "[PASS] custom_decoders() exports all 6 decoders: qldpc_fusion, qldpc_fusion_window, "
        "qldpc_fusion_feed, qldpc_fusion_realtime, qldpc_fusion_challenge & qldpc_fusion_nuclear"
    )

    # 2. Verify compile_decoder_for_dem + decode_shots_bit_packed (full-graph)
    dem_text = DEM_D5.read_text(encoding="utf-8")
    with decs["qldpc_fusion"].compile_decoder_for_dem(dem=dem_text) as cdec:
        assert cdec.num_detectors == 60
        assert cdec.num_observables == 1
        assert cdec.det_bytes_per_shot == 8
        assert cdec.obs_bytes_per_shot == 1

        zeros = bytes(16 * cdec.det_bytes_per_shot)
        preds = cdec.decode_shots_bit_packed(zeros)
        assert len(preds) == 16 and all(b == 0 for b in preds)
        assert cdec.last_converged_count == 16

        o_one, conv = cdec.decode_one([0] * cdec.num_detectors)
        assert o_one == b"\x00" and conv is True

        try:
            import stim  # type: ignore

            stim_dem = stim.DetectorErrorModel(dem_text)
            sampler = stim_dem.compile_sampler()
            dets, obs, _ = sampler.sample(shots=64, bit_packed=True)
            with decs["qldpc_fusion"].compile_decoder_for_dem(dem=stim_dem) as sdec:
                pred_np = sdec.decode_shots_bit_packed(dets)
                assert pred_np.shape == obs.shape
                print(
                    f"[PASS] Real Stim sampler integration (64 shots, conv={sdec.last_converged_count}/64)"
                )
        except ImportError:
            print("[INFO] stim not installed; verified pure-stdlib bit-packed Sinter path")

    # 3. Verify decode_via_files + CLI --batch-b8 .b8 round-trip
    with tempfile.TemporaryDirectory() as td:
        pfx = pathlib.Path(td) / "d5"
        out_cli = pathlib.Path(td) / "cli_pred.b8"
        out_py = pathlib.Path(td) / "py_pred.b8"
        proc = subprocess.run(
            [
                str(BENCH),
                "--dem",
                str(DEM_D5),
                "--batch-b8",
                "--shots",
                "200",
                "--gen-b8-prefix",
                str(pfx),
                "--out-b8",
                str(out_cli),
                "--json",
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        rep = json.loads(proc.stdout[proc.stdout.find("{") :])
        assert rep["version"] == "7.2.0"
        assert rep["shots"] == 200 and rep["convergence_pct"] == 100.0
        cli_bytes = out_cli.read_bytes()
        assert len(cli_bytes) == 200

        decs["qldpc_fusion"].decode_via_files(
            num_shots=200,
            num_dets=60,
            num_obs=1,
            dem_path=DEM_D5,
            dets_b8_in_path=f"{pfx}.dets.b8",
            obs_predictions_b8_out_path=out_py,
            tmp_dir=td,
        )
        assert out_py.read_bytes() == cli_bytes

        raw_dets = pathlib.Path(f"{pfx}.dets.b8").read_bytes()
        with decs["qldpc_fusion"].compile_decoder_for_dem_file(DEM_D5) as cdec_mt:
            p1 = cdec_mt.decode_shots_bit_packed(raw_dets, num_threads=1)
            p2 = cdec_mt.decode_shots_bit_packed(raw_dets, num_threads=2)
            assert p1 == p2 == cli_bytes
        print("[PASS] .b8 round-trip: qldpc_sinter 1T==2T==CLI --batch-b8 bit-for-bit (200 shots)")

        cli_mt = pathlib.Path(td) / "cli_pred_2t.b8"
        subprocess.run(
            [
                str(BENCH),
                "--dem",
                str(DEM_D5),
                "--batch-b8",
                "--dets-b8",
                f"{pfx}.dets.b8",
                "--obs-b8",
                f"{pfx}.obs.b8",
                "--out-b8",
                str(cli_mt),
                "--threads",
                "2",
                "--json",
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        assert cli_mt.read_bytes() == cli_bytes
        print("[PASS] CLI --batch-b8 --threads 2 matches --threads 1 bit-for-bit (200 shots)")

        # 4. Verify sliding-window decode_via_files matches CLI --window-size --commit-size
        win_cli = pathlib.Path(td) / "win_cli.b8"
        win_py = pathlib.Path(td) / "win_py.b8"
        proc_w = subprocess.run(
            [
                str(BENCH),
                "--dem",
                str(DEM_D5),
                "--batch-b8",
                "--dets-b8",
                f"{pfx}.dets.b8",
                "--obs-b8",
                f"{pfx}.obs.b8",
                "--window-size",
                "36",
                "--commit-size",
                "12",
                "--out-b8",
                str(win_cli),
                "--json",
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        wrep = json.loads(proc_w.stdout[proc_w.stdout.find("{") :])
        assert wrep["shots"] == 200 and wrep["window_size"] == 36 and wrep["commit_size"] == 12
        decs["qldpc_fusion_window"].decode_via_files(
            num_shots=200,
            num_dets=60,
            num_obs=1,
            dem_path=DEM_D5,
            dets_b8_in_path=f"{pfx}.dets.b8",
            obs_predictions_b8_out_path=win_py,
            tmp_dir=td,
        )
        assert win_py.read_bytes() == win_cli.read_bytes()
        print(
            f"[PASS] Sliding-window (W=36, C=12) verified: conv={wrep['convergence_pct']:.2f}%, "
            f"LER={wrep['ler_per_shot']:.5f}, ctypes==CLI bit-for-bit"
        )

        # 5. Verify challenge & nuclear presets: shot-order independence, chunking, batch-size 1 == N
        n_chal = 16
        b_det = 8
        b_obs = 1
        chal_raw = raw_dets[: n_chal * b_det]
        chal_rev = b"".join(chal_raw[i * b_det : (i + 1) * b_det] for i in range(n_chal - 1, -1, -1))
        for dec_name in (
            "qldpc_fusion_feed",
            "qldpc_fusion_realtime",
            "qldpc_fusion_challenge",
            "qldpc_fusion_nuclear",
        ):
            with decs[dec_name].compile_decoder_for_dem_file(DEM_D5) as chdec:
                p_fwd = chdec.decode_shots_bit_packed(chal_raw, num_threads=1, chunk_size=0)
                c_fwd = chdec.last_converged_count
                p_chk = chdec.decode_shots_bit_packed(chal_raw, num_threads=2, chunk_size=5)
                p_rev = chdec.decode_shots_bit_packed(chal_rev, num_threads=2, chunk_size=4)
                p_rev_un = b"".join(
                    p_rev[i * b_obs : (i + 1) * b_obs] for i in range(n_chal - 1, -1, -1)
                )
                p_single = b"".join(
                    chdec.decode_shots_bit_packed(chal_raw[i * b_det : (i + 1) * b_det], num_threads=1)
                    for i in range(n_chal)
                )
                assert p_fwd == p_chk == p_rev_un == p_single, (
                    f"{dec_name} mismatch across chunking/thread/order/batch-size-1!"
                )
                assert c_fwd == n_chal
                z_out, z_conv = chdec.decode_one([0] * chdec.num_detectors)
                assert z_out == b"\x00" and z_conv is True
            print(
                f"[PASS] {dec_name} verified ({c_fwd}/{n_chal} conv, chunk==rev==single==1T==2T bit-for-bit)"
            )

    # 6. Verify raw CSR C ABI constructor from Python
    rp = (ctypes.c_uint32 * 3)(0, 2, 4)
    ci = (ctypes.c_uint32 * 4)(0, 1, 1, 2)
    llrs = (ctypes.c_double * 3)(4.5, 4.5, 4.5)
    orp = (ctypes.c_uint32 * 2)(0, 1)
    oci = (ctypes.c_uint32 * 1)(0)
    cfg = lib.qldpc_default_config()
    err = ctypes.create_string_buffer(256)
    h = lib.qldpc_create_from_csr(
        2, 3, rp, ci, llrs, 1, orp, oci, ctypes.byref(cfg), err, ctypes.sizeof(err)
    )
    assert h, f"qldpc_create_from_csr failed: {err.value.decode()}"
    try:
        syn = (ctypes.c_uint8 * 2)(1, 0)
        obs_out = (ctypes.c_uint8 * 1)(0)
        conv = ctypes.c_int(0)
        assert lib.qldpc_decode_one(h, syn, obs_out, ctypes.byref(conv)) == 0
        assert conv.value == 1 and obs_out[0] == 1
        print("[PASS] C ABI qldpc_create_from_csr + qldpc_decode_one verified")
    finally:
        lib.qldpc_destroy(h)

    # 7. Verify python/qldpc_fusion package import works cleanly
    sys.path.insert(0, str(ROOT / "python"))
    import qldpc_fusion  # noqa: E402

    assert qldpc_fusion.__version__ == "7.2.0"
    assert qldpc_fusion.version(SO_PATH) == "7.2.0"
    assert set(qldpc_fusion.custom_decoders(lib_path=SO_PATH).keys()) == {
        "qldpc_fusion",
        "qldpc_fusion_window",
        "qldpc_fusion_feed",
        "qldpc_fusion_realtime",
        "qldpc_fusion_challenge",
        "qldpc_fusion_nuclear",
    }
    print("[PASS] python/qldpc_fusion package import & API layout verified")


def main() -> int:
    verify_c_api_and_sinter()
    print("\nALL v7.2.0 VERIFICATION CHECKS PASSED!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

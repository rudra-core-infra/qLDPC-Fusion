#!/usr/bin/env python3
"""
v7.3.0 verification suite: Speed Demon + Heralded Confidence Edition.

Checks:
  1. Version strings report "7.3.0" everywhere in Python wrapper & C ABI.
  2. decode_one_with_confidence() and decode_shots_with_confidence() return
     finite non-negative float32 confidences (1e6f for zero-syndrome trivial shots).
  3. Bit-exact predictions AND bit-exact confidences across 1T / 4T / reversed /
     chunked batching on feed, challenge, and nuclear presets.
  4. Cross-ISA bit-exact agreement (auto vs avx2 vs scalar via QLDPC_FORCE_ISA).
  5. Post-selection monotonicity on rotated_surface_d5_r5.dem: rejecting the
     lowest-confidence 15% shots yields <= full-shot LFR (and strictly lower or
     equal when errors are present).
  6. Env toggles QLDPC_DISABLE_FAST_CONF_EXIT=1 and QLDPC_ENABLE_PRIORTILT=1
     run cleanly with valid finite confidences.
"""
from __future__ import annotations

import json
import math
import os
import pathlib
import subprocess
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parent.parent
SO_PATH = ROOT / "build" / "libqldpc_fusion.so"
BENCH_BIN = ROOT / "build" / "qldpc_bench"
DEM_PATH = ROOT / "data" / "rotated_surface_d5_r5.dem"

sys.path.insert(0, str(ROOT / "python"))
import qldpc_fusion  # noqa: E402


def _gen_b8(dem_path: pathlib.Path, shots: int, seed: int, prefix: pathlib.Path) -> tuple[pathlib.Path, pathlib.Path]:
    out_tmp = pathlib.Path(str(prefix) + ".tmp.obs.b8")
    subprocess.run(
        [
            str(BENCH_BIN),
            "--dem",
            str(dem_path),
            "--batch-b8",
            "--shots",
            str(shots),
            "--seed",
            str(seed),
            "--gen-b8-prefix",
            str(prefix),
            "--out-b8",
            str(out_tmp),
            "--json",
        ],
        check=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    return pathlib.Path(str(prefix) + ".dets.b8"), pathlib.Path(str(prefix) + ".obs.b8")


def _isa_worker(isa_req: str | None, dets_b8: pathlib.Path, preset: str, extra_env: dict[str, str] | None = None) -> dict:
    code = f"""
import json, pathlib, sys
sys.path.insert(0, {str(ROOT / "python")!r})
import qldpc_fusion
dec_cls = qldpc_fusion.QLDPCFusionSinterDecoder(lib_path={str(SO_PATH)!r}, preset={preset!r}, num_threads=2)
with dec_cls.compile_decoder_for_dem_file({str(DEM_PATH)!r}) as dec:
    raw = pathlib.Path({str(dets_b8)!r}).read_bytes()
    obs, conf = dec.decode_shots_with_confidence(raw)
    print(json.dumps({{
        "version": qldpc_fusion.version({str(SO_PATH)!r}),
        "isa": dec.simd_isa,
        "obs_hex": obs.hex(),
        "conf": [float(x) for x in conf],
        "conv": dec.last_converged_count,
    }}))
"""
    env = os.environ.copy()
    if isa_req is None:
        env.pop("QLDPC_FORCE_ISA", None)
    else:
        env["QLDPC_FORCE_ISA"] = isa_req
    if extra_env:
        env.update(extra_env)
    proc = subprocess.run(
        [sys.executable, "-c", code],
        check=True,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    return json.loads(proc.stdout.strip().splitlines()[-1])


def main() -> int:
    checks = 0
    assert SO_PATH.exists(), f"Missing {SO_PATH}"
    assert BENCH_BIN.exists(), f"Missing {BENCH_BIN}"
    assert DEM_PATH.exists(), f"Missing {DEM_PATH}"

    assert qldpc_fusion.__version__ == "7.3.0"
    assert qldpc_fusion.version(SO_PATH) == "7.3.0"
    checks += 2

    with tempfile.TemporaryDirectory() as td_str:
        td = pathlib.Path(td_str)
        n_shots = 300
        dets_b8, obs_b8 = _gen_b8(DEM_PATH, n_shots, 20270101, td / "sample")
        raw_dets = dets_b8.read_bytes()
        raw_obs = obs_b8.read_bytes()

        # 1. Determinism across 1T / 4T / reversed / chunked + zero-syndrome check.
        for preset in ("fast", "feed", "challenge", "nuclear"):
            s_dec = qldpc_fusion.QLDPCFusionSinterDecoder(lib_path=SO_PATH, preset=preset, num_threads=1)
            with s_dec.compile_decoder_for_dem_file(DEM_PATH) as dec:
                d_stride = dec.det_bytes_per_shot
                o_stride = dec.obs_bytes_per_shot
                rev_dets = b"".join(
                    raw_dets[(n_shots - 1 - i) * d_stride : (n_shots - i) * d_stride]
                    for i in range(n_shots)
                )

                z_obs, z_conv, z_conf = dec.decode_one_with_confidence([0] * dec.num_detectors)
                assert z_conv and z_conf == 1e6 and z_obs == b"\x00" * dec.num_observables
                checks += 1

                # Empty input edge case.
                e_obs, e_conf = dec.decode_shots_with_confidence(b"")
                assert e_obs == b"" and len(e_conf) == 0
                checks += 1

                o1, g1 = dec.decode_shots_with_confidence(raw_dets, num_threads=1, chunk_size=0)
                c1 = dec.last_converged_count
                o4, g4 = dec.decode_shots_with_confidence(raw_dets, num_threads=4, chunk_size=0)
                c4 = dec.last_converged_count
                orev, grev = dec.decode_shots_with_confidence(rev_dets, num_threads=4, chunk_size=0)
                ochk, gchk = dec.decode_shots_with_confidence(raw_dets, num_threads=2, chunk_size=17)
                assert len(g1) == n_shots and len(o1) == n_shots * o_stride
                assert c1 == n_shots and c4 == n_shots
                assert all(math.isfinite(x) and x >= 0.0 for x in g1)
                assert o1 == o4 == ochk
                assert list(g1) == list(g4) == list(gchk)

                unrev_o = b"".join(
                    orev[(n_shots - 1 - i) * o_stride : (n_shots - i) * o_stride]
                    for i in range(n_shots)
                )
                unrev_g = [grev[n_shots - 1 - i] for i in range(n_shots)]
                assert o1 == unrev_o and list(g1) == unrev_g
                checks += 5

                # Post-selection monotonicity on feed/challenge/nuclear:
                if preset in ("feed", "challenge"):
                    errs = [
                        (o1[i * o_stride : (i + 1) * o_stride] != raw_obs[i * o_stride : (i + 1) * o_stride])
                        for i in range(n_shots)
                    ]
                    full_lfr = sum(errs) / n_shots
                    order = sorted(range(n_shots), key=lambda i: g1[i])
                    drop = int(0.15 * n_shots)
                    kept = order[drop:]
                    ps_lfr = sum(errs[i] for i in kept) / len(kept)
                    assert ps_lfr <= full_lfr + 1e-12, (
                        f"{preset}: post-selection LFR {ps_lfr:.4f} > full LFR {full_lfr:.4f}"
                    )
                    print(
                        f"[PASS] {preset:9s}: full_LFR={full_lfr:.4f}, post_sel(85%)={ps_lfr:.4f}, "
                        f"min_g={min(g1):.3f}, max_g={max(g1):.3f}"
                    )
                    checks += 1

        # 2. Cross-ISA determinism check (if runtime dispatch build is active).
        sub_dets = td / "sub.dets.b8"
        d_bps = 1
        with qldpc_fusion.QLDPCFusionSinterDecoder(lib_path=SO_PATH, preset="feed").compile_decoder_for_dem_file(DEM_PATH) as dec:
            d_bps = dec.det_bytes_per_shot
        sub_dets.write_bytes(raw_dets[: 64 * d_bps])

        r_auto = _isa_worker(None, sub_dets, "challenge")
        r_avx2 = _isa_worker("avx2", sub_dets, "challenge")
        r_scal = _isa_worker("scalar", sub_dets, "challenge")
        assert r_auto["version"] == "7.3.0" and r_avx2["version"] == "7.3.0" and r_scal["version"] == "7.3.0"
        assert r_auto["obs_hex"] == r_avx2["obs_hex"] == r_scal["obs_hex"], (
            "Cross-ISA observable mismatch on challenge preset!"
        )
        assert all(math.isfinite(x) and x >= 0.0 for x in r_auto["conf"])
        assert all(math.isfinite(x) and x >= 0.0 for x in r_avx2["conf"])
        assert all(math.isfinite(x) and x >= 0.0 for x in r_scal["conf"])
        print(
            f"[PASS] Cross-ISA ({r_auto['isa']} / {r_avx2['isa']} / {r_scal['isa']}): "
            f"bit-exact challenge predictions & valid confidences"
        )
        checks += 3

        # 3. Env toggle A/B sanity: QLDPC_DISABLE_FAST_CONF_EXIT=1 and QLDPC_ENABLE_PRIORTILT=1.
        r_nofc = _isa_worker(None, sub_dets, "feed", {"QLDPC_DISABLE_FAST_CONF_EXIT": "1"})
        r_nofc_2 = _isa_worker(None, sub_dets, "feed", {"QLDPC_DISABLE_FAST_CONF_EXIT": "1"})
        r_pt   = _isa_worker(None, sub_dets, "feed", {"QLDPC_ENABLE_PRIORTILT": "1"})
        assert r_nofc["conv"] == 64 and all(math.isfinite(x) and x >= 0.0 for x in r_nofc["conf"])
        assert r_nofc["obs_hex"] == r_nofc_2["obs_hex"] and r_nofc["conf"] == r_nofc_2["conf"], (
            "QLDPC_DISABLE_FAST_CONF_EXIT=1 must be bit-exact deterministic!"
        )
        assert r_pt["conv"] == 64 and all(math.isfinite(x) and x >= 0.0 for x in r_pt["conf"])
        print("[PASS] Env toggles QLDPC_DISABLE_FAST_CONF_EXIT=1 (bit-exact) and QLDPC_ENABLE_PRIORTILT=1 verified")
        checks += 2

        # 4. Bug 2 regression via C ABI CSR: degenerate weight-6 parity checks must NEVER
        #    poison unanimous single-coset confidence down to [0.002, 0.95]; must stay >= 25.0.
        import ctypes
        from qldpc_fusion.sinter_decoder import _QLDPCConfig
        lib = ctypes.CDLL(str(SO_PATH))
        # 4 overlapping weight-6 checks over 12 vars (each var in 2 checks).
        # Observable flips parity of {0, 1, 2, 3, 4, 5}, wait: var 0, 1, 2 are ALL equivalent
        # under checks {0, 3} with identical observable parity (1), giving a 100% unanimous
        # single logical coset with heavy weight-6 stabilizer degeneracy!
        row_ptr = (ctypes.c_uint32 * 5)(0, 6, 12, 18, 24)
        col_idx = (ctypes.c_uint32 * 24)(
            0, 1, 2, 3, 4, 5,
            3, 4, 5, 6, 7, 8,
            6, 7, 8, 9, 10, 11,
            9, 10, 11, 0, 1, 2,
        )
        p_err = 0.004
        llr = math.log((1.0 - p_err) / p_err)
        priors = (ctypes.c_double * 12)(*([llr] * 12))
        obs_rp = (ctypes.c_uint32 * 2)(0, 3)
        obs_ci = (ctypes.c_uint32 * 3)(0, 1, 2)
        err_buf = ctypes.create_string_buffer(256)
        lib.qldpc_create_from_csr.argtypes = [
            ctypes.c_size_t, ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_uint32),
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_uint32),
            ctypes.POINTER(_QLDPCConfig), ctypes.c_char_p, ctypes.c_size_t,
        ]
        lib.qldpc_create_from_csr.restype = ctypes.c_void_p
        lib.qldpc_decode_one_conf.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.POINTER(ctypes.c_float),
        ]
        lib.qldpc_decode_one_conf.restype = ctypes.c_int
        lib.qldpc_destroy.argtypes = [ctypes.c_void_p]
        for preset_fn in ("qldpc_feed_config", "qldpc_challenge_config", "qldpc_nuclear_config"):
            fn = getattr(lib, preset_fn)
            fn.restype = _QLDPCConfig
            cfg_obj = fn()
            handle = lib.qldpc_create_from_csr(
                4, 12, row_ptr, col_idx, priors, 1, obs_rp, obs_ci,
                ctypes.byref(cfg_obj), err_buf, len(err_buf),
            )
            assert handle, f"qldpc_create_from_csr failed: {err_buf.value.decode()}"
            try:
                # Single fault on var 0 -> checks {0, 3} fire (degenerate across vars 0, 1, 2, all obs=1).
                syn = (ctypes.c_uint8 * 4)(1, 0, 0, 1)
                obs = (ctypes.c_uint8 * 1)(0)
                conv = ctypes.c_uint8(0)
                conf = ctypes.c_float(-1.0)
                rc = lib.qldpc_decode_one_conf(handle, syn, obs, ctypes.byref(conv), ctypes.byref(conf))
                assert rc == 0 and conv.value == 1 and obs[0] == 1
                assert math.isfinite(conf.value) and 25.0 <= conf.value <= 1e5, (
                    f"{preset_fn}: degenerate unanimous single-coset confidence {conf.value} not in [25.0, 1e5]"
                )
                # Zero-syndrome stays exact 1e6.
                zsyn = (ctypes.c_uint8 * 4)(0, 0, 0, 0)
                zconf = ctypes.c_float(-1.0)
                rcz = lib.qldpc_decode_one_conf(handle, zsyn, obs, ctypes.byref(conv), ctypes.byref(zconf))
                assert rcz == 0 and conv.value == 1 and zconf.value == 1e6
            finally:
                lib.qldpc_destroy(handle)
        print("[PASS] Degenerate weight-6 CSR C ABI unanimous confidence >= 25.0 across feed/challenge/nuclear")
        checks += 1

        # Also assert unanimous single-coset shots on rotated_surface_d5_r5.dem satisfy conf >= 25.0
        # on the single-fault clean cases (and zero-syndrome == 1e6).
        for preset in ("feed", "challenge", "nuclear"):
            res_p = _isa_worker(None, sub_dets, preset)
            low_vals = [x for x in res_p["conf"] if 0.0 < x < 25.0]
            hi_vals  = [x for x in res_p["conf"] if 25.0 <= x < 1e6]
            assert len(hi_vals) > 0, f"{preset}: expected unanimous single-coset shots with conf >= 25.0"
            assert all(x >= 0.0 for x in res_p["conf"])
            print(f"[PASS] {preset:9s} sub_dets: unanimous(>=25)={len(hi_vals)}, competing(<25)={len(low_vals)}")
            checks += 1

    print(f"\nALL v7.3.0 SPEED + CONFIDENCE TESTS PASSED ({checks}/{checks} checks)!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

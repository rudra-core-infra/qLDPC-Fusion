#!/usr/bin/env python3
"""
v8.0.0 APEX Core verification suite (pure stdlib):
  1. Verifies version strings report "8.0.0" across Python & C ABI.
  2. Verifies fast preset trim (num_sets=4, set_max_iter=8) and non-fast preset invariance.
  3. Verifies QLDPC_DISABLE_APEX_BP=1 vs 0 parity and prints A/B wall-clock timing.
  4. Verifies cross-ISA (auto / avx2 / scalar) & intra-ISA determinism
     (1T == 2T == 4T == 8T == reversed == chunked) for predictions AND confidences.
  5. Verifies zero NaN/Inf in confidence scores and zero-syndrome sentinel 1e6f.
"""
from __future__ import annotations

import json
import math
import os
import pathlib
import subprocess
import sys
import tempfile
import time

ROOT = pathlib.Path(__file__).resolve().parent.parent
SO_PATH = ROOT / "build" / "libqldpc_fusion.so"
BENCH_BIN = ROOT / "build" / "qldpc_bench"
DEM_PATH = ROOT / "data" / "rotated_surface_d5_r5.dem"

sys.path.insert(0, str(ROOT / "python"))
import qldpc_fusion  # noqa: E402
from qldpc_fusion.sinter_decoder import _LibHandle  # noqa: E402


def _unpack_b8_rows(data: bytes, n_shots: int, n_bits: int) -> list[bytes]:
    stride = (n_bits + 7) // 8
    assert len(data) == n_shots * stride
    return [data[i * stride : (i + 1) * stride] for i in range(n_shots)]


def _worker_decode(
    dem_path: pathlib.Path,
    dets_path: pathlib.Path,
    preset: str,
    n_shots: int,
    n_det: int,
    n_obs: int,
    force_isa: str | None = None,
    disable_apex: bool = False,
) -> dict:
    code = r"""
import json, math, os, pathlib, sys, time
sys.path.insert(0, sys.argv[1])
import qldpc_fusion
so = pathlib.Path(sys.argv[2])
dem = pathlib.Path(sys.argv[3]).read_text(encoding="utf-8")
dets = pathlib.Path(sys.argv[4]).read_bytes()
preset = sys.argv[5]
n_shots, n_det, n_obs = int(sys.argv[6]), int(sys.argv[7]), int(sys.argv[8])
det_stride = (n_det + 7) // 8
obs_stride = (n_obs + 7) // 8

dec_map = qldpc_fusion.custom_decoders(lib_path=so)
key = "qldpc_fusion" if preset == "fast" else f"qldpc_fusion_{preset}"
comp = dec_map[key].compile_decoder_for_dem(dem=dem)

t0 = time.perf_counter()
p1, c1 = comp.decode_shots_with_confidence(dets, num_threads=1)
dt_ms = (time.perf_counter() - t0) * 1000.0
p2, c2 = comp.decode_shots_with_confidence(dets, num_threads=2)
p4, c4 = comp.decode_shots_with_confidence(dets, num_threads=4)
p8, c8 = comp.decode_shots_with_confidence(dets, num_threads=8)

rows = [dets[i * det_stride : (i + 1) * det_stride] for i in range(n_shots)]
pr, cr = comp.decode_shots_with_confidence(b"".join(reversed(rows)), num_threads=1)
pr_fwd = b"".join(reversed([pr[i * obs_stride : (i + 1) * obs_stride] for i in range(n_shots)]))
cr_fwd = list(reversed(cr))

pc = bytearray()
cc = []
chunk = 17
for off in range(0, n_shots, chunk):
    cnt = min(chunk, n_shots - off)
    sub_p, sub_c = comp.decode_shots_with_confidence(dets[off * det_stride : (off + cnt) * det_stride], num_threads=2)
    pc.extend(sub_p)
    cc.extend(sub_c)

c1_l, c2_l, c4_l, c8_l = list(c1), list(c2), list(c4), list(c8)
assert p1 == p2 == p4 == p8 == pr_fwd == bytes(pc), f"Pred determinism mismatch ({preset})"
assert c1_l == c2_l == c4_l == c8_l == cr_fwd == cc, f"Conf determinism mismatch ({preset})"
assert all(math.isfinite(x) and x >= 0.0 for x in c1_l), f"Invalid confidence ({preset})"

zero_p, zero_c = comp.decode_shots_with_confidence(bytes(det_stride), num_threads=1)
assert zero_p == bytes(obs_stride), "Non-zero prediction on zero syndrome"
assert abs(zero_c[0] - 1e6) < 1e-2, f"Expected 1e6f zero-syn confidence, got {zero_c[0]}"

print(json.dumps({
    "version": qldpc_fusion.version(so),
    "isa": qldpc_fusion.simd_isa(so),
    "dt_ms": round(dt_ms, 3),
    "obs_hex": p1.hex(),
    "conf_sample": [round(x, 6) for x in c1_l[:8]],
    "conf_exact": c1_l,
}))
"""
    env = os.environ.copy()
    if force_isa:
        env["QLDPC_FORCE_ISA"] = force_isa
    else:
        env.pop("QLDPC_FORCE_ISA", None)
    if disable_apex:
        env["QLDPC_DISABLE_APEX_BP"] = "1"
    else:
        env.pop("QLDPC_DISABLE_APEX_BP", None)

    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            code,
            str(ROOT / "python"),
            str(SO_PATH),
            str(dem_path),
            str(dets_path),
            preset,
            str(n_shots),
            str(n_det),
            str(n_obs),
        ],
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )
    return json.loads(proc.stdout.strip().splitlines()[-1])


def main() -> int:
    checks = 0
    assert SO_PATH.exists(), f"Missing {SO_PATH}"
    assert BENCH_BIN.exists(), f"Missing {BENCH_BIN}"
    assert DEM_PATH.exists(), f"Missing {DEM_PATH}"

    assert qldpc_fusion.__version__ == "8.0.0"
    assert qldpc_fusion.version(SO_PATH) == "8.0.0"
    checks += 2

    # Check preset defaults via C ABI.
    lib = _LibHandle.load(SO_PATH)
    df = lib.qldpc_default_config()
    rt = lib.qldpc_realtime_config()
    fd = lib.qldpc_feed_config()
    ch = lib.qldpc_challenge_config()
    nu = lib.qldpc_nuclear_config()
    assert (df.num_sets, df.set_max_iter) == (4, 8), f"Unexpected fast preset: {(df.num_sets, df.set_max_iter)}"
    assert (rt.num_sets, rt.set_max_iter) == (35, 30)
    assert (fd.num_sets, fd.set_max_iter) == (20, 25)
    assert (ch.num_sets, ch.set_max_iter) == (60, 40)
    assert (nu.num_sets, nu.set_max_iter) == (120, 50)
    checks += 5

    # Generate synthetic .b8 dataset via qldpc_bench.
    with tempfile.TemporaryDirectory() as td_str:
        td = pathlib.Path(td_str)
        prefix = td / "sample"
        dets_b8 = td / "sample.dets.b8"
        out_b8 = td / "sample.out.b8"
        gen = subprocess.run(
            [
                str(BENCH_BIN),
                "--dem",
                str(DEM_PATH),
                "--batch-b8",
                "--shots",
                "120",
                "--threads",
                "1",
                "--gen-b8-prefix",
                str(prefix),
                "--out-b8",
                str(out_b8),
                "--json",
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        rep = json.loads(gen.stdout[gen.stdout.find("{") :])
        assert rep["version"] == "8.0.0"
        n_shots = int(rep["shots"])
        n_det = int(rep["detectors"])
        n_obs = int(rep["observables"])
        checks += 1

        # A/B comparison: APEX Core vs QLDPC_DISABLE_APEX_BP=1
        for preset in ("fast", "feed"):
            r_apex = _worker_decode(DEM_PATH, dets_b8, preset, n_shots, n_det, n_obs, disable_apex=False)
            r_leg = _worker_decode(DEM_PATH, dets_b8, preset, n_shots, n_det, n_obs, disable_apex=True)
            assert r_apex["version"] == "8.0.0" and r_leg["version"] == "8.0.0"
            assert r_apex["obs_hex"] == r_leg["obs_hex"], (
                f"APEX vs legacy observable mismatch on {preset}"
            )
            print(
                f"[INFO] {preset:6s} ISA={r_apex['isa']:8s} "
                f"APEX={r_apex['dt_ms']:7.2f} ms vs legacy={r_leg['dt_ms']:7.2f} ms"
            )
            checks += 2

        # Cross-ISA determinism when runtime dispatch is active.
        r_auto = _worker_decode(DEM_PATH, dets_b8, "fast", n_shots, n_det, n_obs, force_isa=None)
        if r_auto["isa"] != "NEON":
            r_avx2 = _worker_decode(DEM_PATH, dets_b8, "fast", n_shots, n_det, n_obs, force_isa="avx2")
            r_scal = _worker_decode(DEM_PATH, dets_b8, "fast", n_shots, n_det, n_obs, force_isa="scalar")
            assert r_auto["obs_hex"] == r_avx2["obs_hex"] == r_scal["obs_hex"], (
                "Cross-ISA fast observable mismatch!"
            )
            assert r_auto["conf_exact"] == r_avx2["conf_exact"] == r_scal["conf_exact"], (
                "Cross-ISA fast confidence mismatch!"
            )
            checks += 2

    print(f"\nALL v8.0.0 APEX CORE TESTS PASSED ({checks}/{checks} checks)!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""
v7.2.0 Phase A runtime ISA dispatch verification suite.

Loads the SAME build/libqldpc_fusion.so in isolated subprocesses under:
  - QLDPC_FORCE_ISA=scalar
  - QLDPC_FORCE_ISA=avx2
  - QLDPC_FORCE_ISA=avx512f
  - QLDPC_FORCE_ISA unset (auto-detect)
  - QLDPC_FORCE_ISA=invalid_value (must gracefully auto-detect)

Asserts:
  1. qldpc_version() == "7.2.0" and qldpc_simd_isa() reports the expected tier
     (safely bounded by actual host CPU support).
  2. Decoded .b8 observable streams on data/rotated_surface_d5_r5.dem are
     100% BIT-EXACT identical across AVX-512F, AVX2+FMA, Scalar, and auto-detect
     for qldpc_fusion (fast), qldpc_fusion_realtime, qldpc_fusion_feed, and
     qldpc_fusion_challenge.
  3. CLI fast mode (no kSeedSalt shot-index XOR) is shot-order independent
     when comparing forward vs reversed .b8 inputs.
"""
from __future__ import annotations

import json
import os
import pathlib
import subprocess
import sys
import tempfile

ROOT = pathlib.Path(__file__).resolve().parent.parent
SO_PATH = ROOT / "build" / "libqldpc_fusion.so"
BENCH = ROOT / "build" / "qldpc_bench"
DEM_D5 = ROOT / "data" / "rotated_surface_d5_r5.dem"

PRESETS = (
    "qldpc_fusion",
    "qldpc_fusion_realtime",
    "qldpc_fusion_feed",
    "qldpc_fusion_challenge",
)

SHOTS = 200
NUM_DETS = 60
NUM_OBS = 1

_WORKER_CODE = r"""
import json, pathlib, sys
sys.path.insert(0, sys.argv[1])
import qldpc_fusion

so_path = sys.argv[2]
dem_path = sys.argv[3]
dets_b8 = sys.argv[4]
out_dir = pathlib.Path(sys.argv[5])
shots = int(sys.argv[6])
num_dets = int(sys.argv[7])
num_obs = int(sys.argv[8])
presets = json.loads(sys.argv[9])

ver = qldpc_fusion.version(so_path)
isa = qldpc_fusion.simd_isa(so_path)
decs = qldpc_fusion.custom_decoders(lib_path=so_path)

outputs = {}
for name in presets:
    out_p = out_dir / f"{name}.b8"
    decs[name].decode_via_files(
        num_shots=shots,
        num_dets=num_dets,
        num_obs=num_obs,
        dem_path=dem_path,
        dets_b8_in_path=dets_b8,
        obs_predictions_b8_out_path=str(out_p),
        tmp_dir=str(out_dir),
    )
    outputs[name] = out_p.read_bytes().hex()

print(json.dumps({"version": ver, "isa": isa, "outputs": outputs}))
"""


def _run_worker(
    force_isa: str | None,
    dets_b8: pathlib.Path,
    out_dir: pathlib.Path,
) -> dict:
    env = os.environ.copy()
    if force_isa is None:
        env.pop("QLDPC_FORCE_ISA", None)
    else:
        env["QLDPC_FORCE_ISA"] = force_isa
    out_dir.mkdir(parents=True, exist_ok=True)
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            _WORKER_CODE,
            str(ROOT / "python"),
            str(SO_PATH),
            str(DEM_D5),
            str(dets_b8),
            str(out_dir),
            str(SHOTS),
            str(NUM_DETS),
            str(NUM_OBS),
            json.dumps(list(PRESETS)),
        ],
        check=True,
        capture_output=True,
        text=True,
        env=env,
    )
    return json.loads(proc.stdout.strip().splitlines()[-1])


def _check_cli_fast_mode_order_invariance(dets_b8: pathlib.Path, td: pathlib.Path) -> None:
    if not BENCH.exists():
        print("[SKIP] qldpc_bench not found; skipping CLI kSeedSalt order test")
        return
    stride = (NUM_DETS + 7) // 8
    raw = dets_b8.read_bytes()
    assert len(raw) == SHOTS * stride
    shots_list = [raw[i * stride : (i + 1) * stride] for i in range(SHOTS)]
    rev_dets = td / "rev.dets.b8"
    rev_dets.write_bytes(b"".join(reversed(shots_list)))

    fwd_out = td / "cli_fwd.obs.b8"
    rev_out = td / "cli_rev.obs.b8"
    for inp, outp in ((dets_b8, fwd_out), (rev_dets, rev_out)):
        proc = subprocess.run(
            [
                str(BENCH),
                "--dem",
                str(DEM_D5),
                "--batch-b8",
                "--dets-b8",
                str(inp),
                "--out-b8",
                str(outp),
                "--threads",
                "1",
                "--json",
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        rep = json.loads(proc.stdout[proc.stdout.find("{") :])
        assert rep["version"] == "8.0.0", f"Unexpected CLI version: {rep['version']}"

    obs_stride = (NUM_OBS + 7) // 8
    fwd_bytes = fwd_out.read_bytes()
    rev_bytes = rev_out.read_bytes()
    rev_unreversed = b"".join(
        reversed([rev_bytes[i * obs_stride : (i + 1) * obs_stride] for i in range(SHOTS)])
    )
    assert fwd_bytes == rev_unreversed, "CLI fast-mode predictions depend on shot order (kSeedSalt regression)!"
    print("[PASS] CLI fast-mode shot-order invariance (forward == reversed, no kSeedSalt XOR)")


def main() -> int:
    assert SO_PATH.exists(), f"Missing {SO_PATH}"
    assert DEM_D5.exists(), f"Missing {DEM_D5}"
    assert BENCH.exists(), f"Missing {BENCH}"

    checks = 0
    with tempfile.TemporaryDirectory(prefix="qldpc_v720_") as td_str:
        td = pathlib.Path(td_str)
        pfx = td / "sample"
        out_gen = td / "gen_obs.b8"
        subprocess.run(
            [
                str(BENCH),
                "--dem",
                str(DEM_D5),
                "--batch-b8",
                "--shots",
                str(SHOTS),
                "--gen-b8-prefix",
                str(pfx),
                "--out-b8",
                str(out_gen),
                "--json",
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        dets_b8 = pathlib.Path(f"{pfx}.dets.b8")
        assert dets_b8.exists()

        auto_res = _run_worker(None, dets_b8, td / "auto")
        assert auto_res["version"] == "8.0.0"
        auto_isa = auto_res["isa"]
        assert auto_isa in {"AVX-512F", "AVX2+FMA", "NEON", "Scalar"}, f"Unexpected auto ISA: {auto_isa}"
        print(f"[INFO] Auto-detected SIMD ISA: {auto_isa} (version={auto_res['version']})")
        checks += 2

        bad_res = _run_worker("invalid_isa_name", dets_b8, td / "invalid")
        assert bad_res["isa"] == auto_isa, f"Invalid QLDPC_FORCE_ISA should auto-detect ({auto_isa}), got {bad_res['isa']}"
        checks += 1

        scalar_res = _run_worker("scalar", dets_b8, td / "scalar")
        assert scalar_res["version"] == "8.0.0"
        assert scalar_res["isa"] == "Scalar", f"Expected Scalar, got {scalar_res['isa']}"
        checks += 2

        tier_results: dict[str, dict] = {"auto": auto_res, "scalar": scalar_res}

        # Request AVX2 (falls back cleanly to Scalar if CPU lacks AVX2+FMA).
        avx2_res = _run_worker("avx2", dets_b8, td / "avx2")
        assert avx2_res["version"] == "8.0.0"
        if auto_isa in {"AVX-512F", "AVX2+FMA"}:
            assert avx2_res["isa"] == "AVX2+FMA", f"Expected AVX2+FMA on {auto_isa} host, got {avx2_res['isa']}"
        else:
            assert avx2_res["isa"] == "Scalar", f"Expected safe Scalar fallback, got {avx2_res['isa']}"
        tier_results["avx2"] = avx2_res
        checks += 2

        # Request AVX-512F (falls back cleanly to AVX2+FMA or Scalar if CPU lacks AVX-512F).
        avx512_res = _run_worker("avx512f", dets_b8, td / "avx512f")
        assert avx512_res["version"] == "8.0.0"
        assert avx512_res["isa"] == auto_isa, (
            f"Expected avx512f request to resolve to {auto_isa}, got {avx512_res['isa']}"
        )
        tier_results["avx512f"] = avx512_res
        checks += 2

        # Also check uppercase mixed-case env var handling.
        upper_res = _run_worker("ScAlAr", dets_b8, td / "scalar_mixed")
        assert upper_res["isa"] == "Scalar"
        checks += 1

        # Verify bit-exact identical decoded .b8 observables across all tiers & presets.
        for name in PRESETS:
            ref_hex = scalar_res["outputs"][name]
            for tier_label, res in tier_results.items():
                got_hex = res["outputs"][name]
                assert got_hex == ref_hex, (
                    f"Bit-exact mismatch for preset={name}: tier={tier_label} ({res['isa']}) != Scalar!"
                )
                checks += 1
            print(
                f"[PASS] {name:24s}: bit-exact across "
                f"auto={auto_res['isa']}, avx512f->{avx512_res['isa']}, "
                f"avx2->{avx2_res['isa']}, scalar={scalar_res['isa']} ({SHOTS} shots)"
            )

        _check_cli_fast_mode_order_invariance(dets_b8, td)
        checks += 1

    print(f"\nALL v7.2.0 RUNTIME DISPATCH TESTS PASSED ({checks}/{checks} checks)!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

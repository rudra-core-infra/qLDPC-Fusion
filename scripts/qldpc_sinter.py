#!/usr/bin/env python3
"""
Pure-stdlib Python ctypes wrapper for libqldpc_fusion.so implementing the
Google Stim + Sinter Decoder / CompiledDecoder interface (v7.2.0).

Single source of truth lives in `python/qldpc_fusion/sinter_decoder.py`.
This module re-exports everything for direct script/harness usage.
"""
from __future__ import annotations

import pathlib
import sys

_HERE = pathlib.Path(__file__).resolve().parent
_PY_ROOT = _HERE.parent / "python"
if str(_PY_ROOT) not in sys.path:
    sys.path.insert(0, str(_PY_ROOT))

from qldpc_fusion.sinter_decoder import (  # noqa: E402
    QLDPCFusionCompiledDecoder,
    QLDPCFusionSinterDecoder,
    _LibHandle,
    _QLDPCConfig,
    custom_decoders,
    simd_isa,
    version,
)

__all__ = [
    "QLDPCFusionCompiledDecoder",
    "QLDPCFusionSinterDecoder",
    "_LibHandle",
    "_QLDPCConfig",
    "custom_decoders",
    "simd_isa",
    "version",
]


def _self_test() -> int:
    dem_path = _HERE.parent / "data" / "rotated_surface_d5_r5.dem"
    dem_text = dem_path.read_text(encoding="utf-8")
    lib = _LibHandle.load()
    ver = lib.qldpc_version().decode("utf-8")
    isa = lib.qldpc_simd_isa().decode("utf-8")
    assert ver == "7.2.0", f"Expected version 7.2.0, got {ver}"
    print(f"Loaded libqldpc_fusion.so version {ver} (SIMD={isa})")

    # Verify v7.2.0 defaults, feed, realtime, challenge, and nuclear presets.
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
        and rcfg.pre_iter == 30
        and rcfg.num_sets == 35
        and rcfg.set_max_iter == 30
        and rcfg.stop_nconv == 5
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

    decs = custom_decoders()
    assert len(decs) == 6
    for name in (
        "qldpc_fusion",
        "qldpc_fusion_feed",
        "qldpc_fusion_realtime",
        "qldpc_fusion_challenge",
        "qldpc_fusion_nuclear",
    ):
        with decs[name].compile_decoder_for_dem(dem=dem_text) as dec:
            zeros = bytes(dec.det_bytes_per_shot * 8)
            preds_1 = dec.decode_shots_bit_packed(zeros, num_threads=1)
            preds_2 = dec.decode_shots_bit_packed(zeros, num_threads=2)
            assert len(preds_1) == dec.obs_bytes_per_shot * 8
            assert preds_1 == preds_2
            assert all(b == 0 for b in preds_1)
            assert dec.last_converged_count == 8
            print(
                f"[PASS] {name} smoke test: det={dec.num_detectors}, "
                f"mech={dec.num_mechanisms}, obs={dec.num_observables}, conv=8/8, "
                f"1T==2T bit-for-bit, SIMD={dec.simd_isa}"
            )
    return 0


if __name__ == "__main__":
    if "--self-test" in sys.argv:
        raise SystemExit(_self_test())
    print(
        "Import `custom_decoders` or `QLDPCFusionSinterDecoder` from qldpc_sinter, "
        "or run with --self-test."
    )

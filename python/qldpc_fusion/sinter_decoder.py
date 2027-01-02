"""
Pure-stdlib Python ctypes wrapper for libqldpc_fusion.so implementing the
Google Stim + Sinter Decoder / CompiledDecoder interface (v7.3.0).

Zero runtime dependencies. Includes Ctrl+C-safe chunked batching for
accuracy/ensemble modes while preserving bit-for-bit determinism across
thread counts, batch sizes, and chunk sizes.
"""
from __future__ import annotations

import array
import ctypes
import os
import pathlib
from typing import Any, Dict, Optional, Sequence, Tuple

_DEFAULT_ACC_CHUNK_SIZE = 64


class _QLDPCConfig(ctypes.Structure):
    _fields_ = [
        ("enable_stage0", ctypes.c_uint32),
        ("enable_relay", ctypes.c_uint32),
        ("enable_stage3", ctypes.c_uint32),
        ("enable_bitflip", ctypes.c_uint32),
        ("enable_cluster_osd", ctypes.c_uint32),
        ("layered_schedule", ctypes.c_uint32),
        ("stage1_max_iter", ctypes.c_uint32),
        ("stage1_stall_limit", ctypes.c_uint32),
        ("adaptive_alpha", ctypes.c_uint32),
        ("fixed_alpha", ctypes.c_double),
        ("llr_clip", ctypes.c_double),
        ("pre_iter", ctypes.c_uint32),
        ("num_sets", ctypes.c_uint32),
        ("set_max_iter", ctypes.c_uint32),
        ("gamma0", ctypes.c_double),
        ("gamma_min", ctypes.c_double),
        ("gamma_max", ctypes.c_double),
        ("stop_nconv", ctypes.c_uint32),
        ("stall_limit", ctypes.c_uint32),
        ("adaptive_budget", ctypes.c_uint32),
        ("leg_stagnation_limit", ctypes.c_uint32),
        ("window_size", ctypes.c_uint32),
        ("commit_size", ctypes.c_uint32),
        ("accuracy_mode", ctypes.c_uint32),
        ("osd_cs_order", ctypes.c_uint32),
        ("ensemble_size", ctypes.c_uint32),
        ("ensemble_delta", ctypes.c_double),
        ("coset_marginalization", ctypes.c_uint32),
        ("consensus_early_stop", ctypes.c_uint32),
        ("race_slice_legs", ctypes.c_uint32),
        ("confidence_max_cluster", ctypes.c_uint32),
        ("confidence_min_margin", ctypes.c_double),
        ("astar_beam_width", ctypes.c_uint32),
        ("astar_max_expansions", ctypes.c_uint32),
        ("enable_feed", ctypes.c_uint32),
        ("feed_light_descent", ctypes.c_uint32),
        ("feed_runs", ctypes.c_uint32),
        ("feed_osd_topk", ctypes.c_uint32),
        ("feed_votes", ctypes.c_uint32),
        ("feed_first_iter", ctypes.c_uint32),
        ("feed_pert_iter", ctypes.c_uint32),
        ("feed_delta_skip", ctypes.c_double),
        ("feed_class_window", ctypes.c_double),
        ("feed_expand_limit", ctypes.c_double),
        ("feed_entropy_limit", ctypes.c_double),
        ("feed_max_bfs_states", ctypes.c_uint32),
        ("seed", ctypes.c_uint64),
    ]


def _default_lib_path() -> pathlib.Path:
    env = os.environ.get("QLDPC_FUSION_LIB")
    if env:
        return pathlib.Path(env)
    here = pathlib.Path(__file__).resolve().parent
    # 1. Bundled inside installed qldpc_fusion wheel package.
    pkg_so = here / "libqldpc_fusion.so"
    if pkg_so.exists():
        return pkg_so
    # 2. Local source tree build/ directory.
    repo_root = here.parent.parent
    build_so = repo_root / "build" / "libqldpc_fusion.so"
    if build_so.exists():
        return build_so
    # Fallback path (caller gets helpful message if missing).
    return build_so


class _LibHandle:
    _cached: Optional[ctypes.CDLL] = None
    _cached_path: Optional[str] = None

    @classmethod
    def load(cls, lib_path: Optional[str | os.PathLike[str]] = None) -> ctypes.CDLL:
        p = str(pathlib.Path(lib_path) if lib_path else _default_lib_path())
        if cls._cached is not None and cls._cached_path == p:
            return cls._cached
        if not os.path.exists(p):
            raise FileNotFoundError(
                f"libqldpc_fusion.so not found at '{p}'. "
                "Build it with `make -C qldpc_decoder shared` or `pip install --no-build-isolation .`."
            )
        lib = ctypes.CDLL(p)
        lib.qldpc_default_config.argtypes = []
        lib.qldpc_default_config.restype = _QLDPCConfig
        lib.qldpc_feed_config.argtypes = []
        lib.qldpc_feed_config.restype = _QLDPCConfig
        lib.qldpc_realtime_config.argtypes = []
        lib.qldpc_realtime_config.restype = _QLDPCConfig
        lib.qldpc_challenge_config.argtypes = []
        lib.qldpc_challenge_config.restype = _QLDPCConfig
        lib.qldpc_nuclear_config.argtypes = []
        lib.qldpc_nuclear_config.restype = _QLDPCConfig
        lib.qldpc_version.argtypes = []
        lib.qldpc_version.restype = ctypes.c_char_p
        lib.qldpc_simd_isa.argtypes = []
        lib.qldpc_simd_isa.restype = ctypes.c_char_p

        lib.qldpc_create_from_dem_string.argtypes = [
            ctypes.c_char_p,
            ctypes.c_size_t,
            ctypes.POINTER(_QLDPCConfig),
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        lib.qldpc_create_from_dem_string.restype = ctypes.c_void_p

        lib.qldpc_create_from_dem_file.argtypes = [
            ctypes.c_char_p,
            ctypes.POINTER(_QLDPCConfig),
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        lib.qldpc_create_from_dem_file.restype = ctypes.c_void_p

        lib.qldpc_create_from_csr.argtypes = [
            ctypes.c_size_t,
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.POINTER(_QLDPCConfig),
            ctypes.c_char_p,
            ctypes.c_size_t,
        ]
        lib.qldpc_create_from_csr.restype = ctypes.c_void_p

        lib.qldpc_destroy.argtypes = [ctypes.c_void_p]
        lib.qldpc_destroy.restype = None

        for fn in (
            "qldpc_num_detectors",
            "qldpc_num_mechanisms",
            "qldpc_num_observables",
            "qldpc_det_bytes_per_shot",
            "qldpc_obs_bytes_per_shot",
        ):
            getattr(lib, fn).argtypes = [ctypes.c_void_p]
            getattr(lib, fn).restype = ctypes.c_size_t

        lib.qldpc_reseed.argtypes = [ctypes.c_void_p, ctypes.c_uint64]
        lib.qldpc_reseed.restype = None

        lib.qldpc_decode_one.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.POINTER(ctypes.c_int),
        ]
        lib.qldpc_decode_one.restype = ctypes.c_int

        lib.qldpc_decode_batch.argtypes = [
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.POINTER(ctypes.c_size_t),
        ]
        lib.qldpc_decode_batch.restype = ctypes.c_int

        lib.qldpc_decode_batch_mt.argtypes = [
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.POINTER(ctypes.c_size_t),
            ctypes.c_int,
        ]
        lib.qldpc_decode_batch_mt.restype = ctypes.c_int

        lib.qldpc_decode_batch_unpacked.argtypes = [
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.POINTER(ctypes.c_size_t),
        ]
        lib.qldpc_decode_batch_unpacked.restype = ctypes.c_int

        lib.qldpc_decode_one_conf.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_float),
        ]
        lib.qldpc_decode_one_conf.restype = ctypes.c_int

        lib.qldpc_decode_batch_mt_conf.argtypes = [
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_size_t),
            ctypes.c_int,
        ]
        lib.qldpc_decode_batch_mt_conf.restype = ctypes.c_int

        cls._cached = lib
        cls._cached_path = p
        return lib


def version(lib_path: Optional[str | os.PathLike[str]] = None) -> str:
    """Return the version string reported by libqldpc_fusion.so."""
    return _LibHandle.load(lib_path).qldpc_version().decode("utf-8")


def simd_isa(lib_path: Optional[str | os.PathLike[str]] = None) -> str:
    """Return the active SIMD ISA string ('AVX-512F', 'AVX2+FMA', 'NEON', or 'Scalar')."""
    return _LibHandle.load(lib_path).qldpc_simd_isa().decode("utf-8")


def _apply_overrides(cfg: _QLDPCConfig, **overrides: Any) -> _QLDPCConfig:
    for k, v in overrides.items():
        if v is None:
            continue
        if not hasattr(cfg, k):
            raise ValueError(f"Unknown qLDPC-Fusion config field: {k}")
        setattr(cfg, k, v)
    return cfg


class QLDPCFusionCompiledDecoder:
    """Drop-in Sinter CompiledDecoder backed by libqldpc_fusion.so."""

    def __init__(
        self,
        lib: ctypes.CDLL,
        handle: int,
        num_threads: int = 1,
        chunk_size: int = 0,
    ) -> None:
        self._handle = 0
        self._lib = lib
        self._handle = handle
        nt = int(num_threads)
        if not (0 <= nt <= 0x7FFFFFFF):
            raise ValueError(f"num_threads must be in [0, 2147483647], got {nt}")
        self._num_threads = nt
        self._chunk_size = int(chunk_size)
        self.num_detectors = int(lib.qldpc_num_detectors(handle))
        self.num_mechanisms = int(lib.qldpc_num_mechanisms(handle))
        self.num_observables = int(lib.qldpc_num_observables(handle))
        self.det_bytes_per_shot = int(lib.qldpc_det_bytes_per_shot(handle))
        self.obs_bytes_per_shot = int(lib.qldpc_obs_bytes_per_shot(handle))
        self.simd_isa = str(lib.qldpc_simd_isa().decode("utf-8"))
        self.last_converged_count = 0

    def close(self) -> None:
        if self._handle:
            self._lib.qldpc_destroy(self._handle)
            self._handle = 0

    def __del__(self) -> None:
        self.close()

    def __enter__(self) -> "QLDPCFusionCompiledDecoder":
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    def decode_one(self, det_bits_u8: Sequence[int]) -> Tuple[bytes, bool]:
        if len(det_bits_u8) < self.num_detectors:
            raise ValueError(f"Expected >= {self.num_detectors} detector bits, got {len(det_bits_u8)}")
        in_arr = (ctypes.c_uint8 * self.num_detectors)(*det_bits_u8[: self.num_detectors])
        out_arr = (ctypes.c_uint8 * max(1, self.num_observables))()
        conv = ctypes.c_int(0)
        obs_ptr = out_arr if self.num_observables > 0 else None
        rc = self._lib.qldpc_decode_one(self._handle, in_arr, obs_ptr, ctypes.byref(conv))
        if rc != 0:
            raise RuntimeError(f"qldpc_decode_one failed with code {rc}")
        return bytes(out_arr[: self.num_observables]), bool(conv.value)

    def decode_one_with_confidence(self, det_bits_u8: Sequence[int]) -> Tuple[bytes, bool, float]:
        """Decode one unpacked shot and return (obs_bytes, converged, confidence_gap_f32)."""
        if len(det_bits_u8) < self.num_detectors:
            raise ValueError(f"Expected >= {self.num_detectors} detector bits, got {len(det_bits_u8)}")
        in_arr = (ctypes.c_uint8 * self.num_detectors)(*det_bits_u8[: self.num_detectors])
        out_arr = (ctypes.c_uint8 * max(1, self.num_observables))()
        conv = ctypes.c_int(0)
        conf = ctypes.c_float(0.0)
        obs_ptr = out_arr if self.num_observables > 0 else None
        rc = self._lib.qldpc_decode_one_conf(
            self._handle, in_arr, obs_ptr, ctypes.byref(conv), ctypes.byref(conf)
        )
        if rc != 0:
            raise RuntimeError(f"qldpc_decode_one_conf failed with code {rc}")
        return bytes(out_arr[: self.num_observables]), bool(conv.value), float(conf.value)

    def decode_shots_bit_packed(
        self,
        bit_packed_detection_event_data: Any,
        num_threads: Optional[int] = None,
        chunk_size: Optional[int] = None,
    ) -> Any:
        """
        Match Sinter's CompiledDecoder.decode_shots_bit_packed signature, with optional
        `num_threads` (1 = single-thread, 0 = auto cores, >1 = lock-free C++ std::thread pool)
        and optional `chunk_size` for Ctrl+C-safe batching in accuracy/ensemble modes.
        """
        n_threads = self._num_threads if num_threads is None else int(num_threads)
        if not (0 <= n_threads <= 0x7FFFFFFF):
            raise ValueError(f"num_threads must be in [0, 2147483647], got {n_threads}")
        c_size = self._chunk_size if chunk_size is None else int(chunk_size)

        try:
            import numpy as np  # type: ignore

            has_np = True
        except ImportError:
            np = None
            has_np = False

        if has_np and isinstance(bit_packed_detection_event_data, np.ndarray):
            arr = np.ascontiguousarray(bit_packed_detection_event_data, dtype=np.uint8)
            if arr.ndim != 2 or arr.shape[1] != self.det_bytes_per_shot:
                raise ValueError(
                    f"Expected shape (shots, {self.det_bytes_per_shot}), got {arr.shape}"
                )
            num_shots = int(arr.shape[0])
            out = np.zeros((num_shots, self.obs_bytes_per_shot), dtype=np.uint8)
            total_conv = 0
            step = c_size if (c_size > 0 and num_shots > c_size) else max(1, num_shots)
            for start in range(0, num_shots, step):
                end = min(num_shots, start + step)
                n_sub = end - start
                conv_cnt = ctypes.c_size_t(0)
                in_ptr = arr[start:end].ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))
                out_ptr = (
                    out[start:end].ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))
                    if self.obs_bytes_per_shot > 0
                    else None
                )
                rc = self._lib.qldpc_decode_batch_mt(
                    self._handle, n_sub, in_ptr, out_ptr, ctypes.byref(conv_cnt), n_threads
                )
                if rc != 0:
                    raise RuntimeError(f"qldpc_decode_batch_mt failed with code {rc}")
                total_conv += int(conv_cnt.value)
            self.last_converged_count = total_conv
            return out

        # Pure-stdlib bytes / bytearray fallback (no numpy required).
        raw = bytes(bit_packed_detection_event_data)
        if len(raw) == 0:
            self.last_converged_count = 0
            return b""
        if self.det_bytes_per_shot == 0:
            raise ValueError("Decoder has 0 detector bytes per shot")
        if len(raw) % self.det_bytes_per_shot != 0:
            raise ValueError(
                f"Buffer length {len(raw)} not divisible by det_bytes_per_shot={self.det_bytes_per_shot}"
            )
        num_shots = len(raw) // self.det_bytes_per_shot

        in_buf = (ctypes.c_uint8 * len(raw)).from_buffer_copy(raw)
        out_len = num_shots * self.obs_bytes_per_shot
        out_buf = (ctypes.c_uint8 * max(1, out_len))()
        total_conv = 0
        step = c_size if (c_size > 0 and num_shots > c_size) else num_shots
        for start in range(0, num_shots, step):
            end = min(num_shots, start + step)
            n_sub = end - start
            in_off = start * self.det_bytes_per_shot
            out_off = start * self.obs_bytes_per_shot
            in_ptr = ctypes.cast(ctypes.byref(in_buf, in_off), ctypes.POINTER(ctypes.c_uint8))
            out_ptr = (
                ctypes.cast(ctypes.byref(out_buf, out_off), ctypes.POINTER(ctypes.c_uint8))
                if self.obs_bytes_per_shot > 0
                else None
            )
            conv_cnt = ctypes.c_size_t(0)
            rc = self._lib.qldpc_decode_batch_mt(
                self._handle, n_sub, in_ptr, out_ptr, ctypes.byref(conv_cnt), n_threads
            )
            if rc != 0:
                raise RuntimeError(f"qldpc_decode_batch_mt failed with code {rc}")
            total_conv += int(conv_cnt.value)

        self.last_converged_count = total_conv
        return bytes(out_buf[:out_len])

    def decode_shots_with_confidence(
        self,
        bit_packed_detection_event_data: Any,
        num_threads: Optional[int] = None,
        chunk_size: Optional[int] = None,
    ) -> Tuple[Any, Any]:
        """
        Decode bit-packed detection events and return (predictions_uint8, confidence_float32).

        When numpy is installed and input is a numpy.ndarray, returns
        (ndarray[uint8, (shots, obs_bytes)], ndarray[float32, (shots,)]).
        In pure-stdlib mode, returns (bytes, array.array('f')).
        """
        n_threads = self._num_threads if num_threads is None else int(num_threads)
        if not (0 <= n_threads <= 0x7FFFFFFF):
            raise ValueError(f"num_threads must be in [0, 2147483647], got {n_threads}")
        c_size = self._chunk_size if chunk_size is None else int(chunk_size)

        try:
            import numpy as np  # type: ignore

            has_np = True
        except ImportError:
            np = None
            has_np = False

        if has_np and isinstance(bit_packed_detection_event_data, np.ndarray):
            arr = np.ascontiguousarray(bit_packed_detection_event_data, dtype=np.uint8)
            if arr.ndim != 2 or arr.shape[1] != self.det_bytes_per_shot:
                raise ValueError(
                    f"Expected shape (shots, {self.det_bytes_per_shot}), got {arr.shape}"
                )
            num_shots = int(arr.shape[0])
            out = np.zeros((num_shots, self.obs_bytes_per_shot), dtype=np.uint8)
            conf = np.zeros((num_shots,), dtype=np.float32)
            total_conv = 0
            step = c_size if (c_size > 0 and num_shots > c_size) else max(1, num_shots)
            for start in range(0, num_shots, step):
                end = min(num_shots, start + step)
                n_sub = end - start
                conv_cnt = ctypes.c_size_t(0)
                in_ptr = arr[start:end].ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))
                out_ptr = (
                    out[start:end].ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))
                    if self.obs_bytes_per_shot > 0
                    else None
                )
                conf_ptr = conf[start:end].ctypes.data_as(ctypes.POINTER(ctypes.c_float))
                rc = self._lib.qldpc_decode_batch_mt_conf(
                    self._handle,
                    n_sub,
                    in_ptr,
                    out_ptr,
                    conf_ptr,
                    ctypes.byref(conv_cnt),
                    n_threads,
                )
                if rc != 0:
                    raise RuntimeError(f"qldpc_decode_batch_mt_conf failed with code {rc}")
                total_conv += int(conv_cnt.value)
            self.last_converged_count = total_conv
            return out, conf

        # Pure-stdlib bytes / bytearray fallback (no numpy required).
        raw = bytes(bit_packed_detection_event_data)
        if len(raw) == 0:
            self.last_converged_count = 0
            return b"", array.array("f")
        if self.det_bytes_per_shot == 0:
            raise ValueError("Decoder has 0 detector bytes per shot")
        if len(raw) % self.det_bytes_per_shot != 0:
            raise ValueError(
                f"Buffer length {len(raw)} not divisible by det_bytes_per_shot={self.det_bytes_per_shot}"
            )
        num_shots = len(raw) // self.det_bytes_per_shot

        in_buf = (ctypes.c_uint8 * len(raw)).from_buffer_copy(raw)
        out_len = num_shots * self.obs_bytes_per_shot
        out_buf = (ctypes.c_uint8 * max(1, out_len))()
        conf_buf = (ctypes.c_float * max(1, num_shots))()
        total_conv = 0
        step = c_size if (c_size > 0 and num_shots > c_size) else num_shots
        for start in range(0, num_shots, step):
            end = min(num_shots, start + step)
            n_sub = end - start
            in_off = start * self.det_bytes_per_shot
            out_off = start * self.obs_bytes_per_shot
            in_ptr = ctypes.cast(ctypes.byref(in_buf, in_off), ctypes.POINTER(ctypes.c_uint8))
            out_ptr = (
                ctypes.cast(ctypes.byref(out_buf, out_off), ctypes.POINTER(ctypes.c_uint8))
                if self.obs_bytes_per_shot > 0
                else None
            )
            conf_ptr = ctypes.cast(ctypes.byref(conf_buf, start * ctypes.sizeof(ctypes.c_float)), ctypes.POINTER(ctypes.c_float))
            conv_cnt = ctypes.c_size_t(0)
            rc = self._lib.qldpc_decode_batch_mt_conf(
                self._handle,
                n_sub,
                in_ptr,
                out_ptr,
                conf_ptr,
                ctypes.byref(conv_cnt),
                n_threads,
            )
            if rc != 0:
                raise RuntimeError(f"qldpc_decode_batch_mt_conf failed with code {rc}")
            total_conv += int(conv_cnt.value)

        self.last_converged_count = total_conv
        conf_arr = array.array("f")
        conf_arr.frombytes(ctypes.string_at(conf_buf, num_shots * ctypes.sizeof(ctypes.c_float)))
        return bytes(out_buf[:out_len]), conf_arr


class QLDPCFusionSinterDecoder:
    """Drop-in Stim + Sinter Decoder backed by libqldpc_fusion.so."""

    def __init__(
        self,
        lib_path: Optional[str | os.PathLike[str]] = None,
        window_size: int = 0,
        commit_size: int = 0,
        num_threads: int = 1,
        preset: str = "fast",
        accuracy_mode: Optional[bool] = None,
        osd_cs_order: Optional[int] = None,
        ensemble_size: Optional[int] = None,
        ensemble_delta: Optional[float] = None,
        coset_marginalization: Optional[bool] = None,
        consensus_early_stop: Optional[int] = None,
        race_slice_legs: Optional[int] = None,
        confidence_max_cluster: Optional[int] = None,
        confidence_min_margin: Optional[float] = None,
        astar_beam_width: Optional[int] = None,
        astar_max_expansions: Optional[int] = None,
        enable_feed: Optional[bool] = None,
        feed_light_descent: Optional[bool] = None,
        feed_runs: Optional[int] = None,
        feed_osd_topk: Optional[int] = None,
        feed_votes: Optional[int] = None,
        feed_first_iter: Optional[int] = None,
        feed_pert_iter: Optional[int] = None,
        feed_delta_skip: Optional[float] = None,
        feed_class_window: Optional[float] = None,
        feed_expand_limit: Optional[float] = None,
        feed_entropy_limit: Optional[float] = None,
        feed_max_bfs_states: Optional[int] = None,
        chunk_size: Optional[int] = None,
        **config_overrides: Any,
    ) -> None:
        if preset not in ("fast", "feed", "realtime", "challenge", "nuclear"):
            raise ValueError(
                f"Unknown preset '{preset}' (expected 'fast', 'feed', 'realtime', 'challenge', or 'nuclear')"
            )
        self._lib_path = lib_path
        self._window_size = window_size
        self._commit_size = commit_size
        self._num_threads = int(num_threads)
        self._preset = preset
        self._accuracy_mode = accuracy_mode
        self._osd_cs_order = osd_cs_order
        self._ensemble_size = ensemble_size
        self._ensemble_delta = ensemble_delta
        self._coset_marginalization = coset_marginalization
        self._consensus_early_stop = consensus_early_stop
        self._race_slice_legs = race_slice_legs
        self._confidence_max_cluster = confidence_max_cluster
        self._confidence_min_margin = confidence_min_margin
        self._astar_beam_width = astar_beam_width
        self._astar_max_expansions = astar_max_expansions
        self._enable_feed = enable_feed
        self._feed_light_descent = feed_light_descent
        self._feed_runs = feed_runs
        self._feed_osd_topk = feed_osd_topk
        self._feed_votes = feed_votes
        self._feed_first_iter = feed_first_iter
        self._feed_pert_iter = feed_pert_iter
        self._feed_delta_skip = feed_delta_skip
        self._feed_class_window = feed_class_window
        self._feed_expand_limit = feed_expand_limit
        self._feed_entropy_limit = feed_entropy_limit
        self._feed_max_bfs_states = feed_max_bfs_states
        self._chunk_size = chunk_size
        self._overrides = config_overrides

    def _make_config(self, lib: ctypes.CDLL) -> _QLDPCConfig:
        if self._preset == "nuclear":
            cfg = lib.qldpc_nuclear_config()
        elif self._preset == "challenge":
            cfg = lib.qldpc_challenge_config()
        elif self._preset == "realtime":
            cfg = lib.qldpc_realtime_config()
        elif self._preset == "feed":
            cfg = lib.qldpc_feed_config()
        else:
            cfg = lib.qldpc_default_config()
        if self._window_size > 0:
            cfg.window_size = int(self._window_size)
            cfg.commit_size = (
                int(self._commit_size)
                if self._commit_size > 0
                else max(1, int(self._window_size) // 2)
            )
        if self._accuracy_mode is not None:
            cfg.accuracy_mode = 1 if self._accuracy_mode else 0
        if self._osd_cs_order is not None:
            cfg.osd_cs_order = int(self._osd_cs_order)
        if self._ensemble_size is not None:
            cfg.ensemble_size = int(self._ensemble_size)
        if self._ensemble_delta is not None:
            cfg.ensemble_delta = float(self._ensemble_delta)
        if self._coset_marginalization is not None:
            cfg.coset_marginalization = 1 if self._coset_marginalization else 0
        if self._consensus_early_stop is not None:
            cfg.consensus_early_stop = int(self._consensus_early_stop)
        if self._race_slice_legs is not None:
            cfg.race_slice_legs = int(self._race_slice_legs)
        if self._confidence_max_cluster is not None:
            cfg.confidence_max_cluster = int(self._confidence_max_cluster)
        if self._confidence_min_margin is not None:
            cfg.confidence_min_margin = float(self._confidence_min_margin)
        if self._astar_beam_width is not None:
            cfg.astar_beam_width = int(self._astar_beam_width)
        if self._astar_max_expansions is not None:
            cfg.astar_max_expansions = int(self._astar_max_expansions)
        if self._enable_feed is not None:
            cfg.enable_feed = 1 if self._enable_feed else 0
        if self._feed_light_descent is not None:
            cfg.feed_light_descent = 1 if self._feed_light_descent else 0
        if self._feed_runs is not None:
            cfg.feed_runs = int(self._feed_runs)
        if self._feed_osd_topk is not None:
            cfg.feed_osd_topk = int(self._feed_osd_topk)
        if self._feed_votes is not None:
            cfg.feed_votes = int(self._feed_votes)
        if self._feed_first_iter is not None:
            cfg.feed_first_iter = int(self._feed_first_iter)
        if self._feed_pert_iter is not None:
            cfg.feed_pert_iter = int(self._feed_pert_iter)
        if self._feed_delta_skip is not None:
            cfg.feed_delta_skip = float(self._feed_delta_skip)
        if self._feed_class_window is not None:
            cfg.feed_class_window = float(self._feed_class_window)
        if self._feed_expand_limit is not None:
            cfg.feed_expand_limit = float(self._feed_expand_limit)
        if self._feed_entropy_limit is not None:
            cfg.feed_entropy_limit = float(self._feed_entropy_limit)
        if self._feed_max_bfs_states is not None:
            cfg.feed_max_bfs_states = int(self._feed_max_bfs_states)
        return _apply_overrides(cfg, **self._overrides)

    def _effective_chunk_size(self, cfg: _QLDPCConfig) -> int:
        if self._chunk_size is not None:
            return max(0, int(self._chunk_size))
        # Ctrl+C-safe chunked batching when accuracy_mode, ensemble_size > 1, or FEED enabled; zero overhead on fast mode.
        if cfg.accuracy_mode != 0 or cfg.ensemble_size > 1 or cfg.enable_feed != 0:
            return _DEFAULT_ACC_CHUNK_SIZE
        return 0

    def compile_decoder_for_dem(self, *, dem: Any) -> QLDPCFusionCompiledDecoder:
        lib = _LibHandle.load(self._lib_path)
        dem_text = str(dem)
        data = dem_text.encode("utf-8")
        cfg = self._make_config(lib)
        err = ctypes.create_string_buffer(512)
        handle = lib.qldpc_create_from_dem_string(
            data, len(data), ctypes.byref(cfg), err, ctypes.sizeof(err)
        )
        if not handle:
            raise RuntimeError(
                f"qldpc_create_from_dem_string failed: {err.value.decode('utf-8', 'replace')}"
            )
        return QLDPCFusionCompiledDecoder(
            lib,
            handle,
            num_threads=self._num_threads,
            chunk_size=self._effective_chunk_size(cfg),
        )

    def compile_decoder_for_dem_file(
        self, dem_path: str | os.PathLike[str]
    ) -> QLDPCFusionCompiledDecoder:
        lib = _LibHandle.load(self._lib_path)
        p = str(dem_path).encode("utf-8")
        cfg = self._make_config(lib)
        err = ctypes.create_string_buffer(512)
        handle = lib.qldpc_create_from_dem_file(p, ctypes.byref(cfg), err, ctypes.sizeof(err))
        if not handle:
            raise RuntimeError(
                f"qldpc_create_from_dem_file failed: {err.value.decode('utf-8', 'replace')}"
            )
        return QLDPCFusionCompiledDecoder(
            lib,
            handle,
            num_threads=self._num_threads,
            chunk_size=self._effective_chunk_size(cfg),
        )

    def decode_via_files(
        self,
        *,
        num_shots: int,
        num_dets: int,
        num_obs: int,
        dem_path: str | os.PathLike[str],
        dets_b8_in_path: str | os.PathLike[str],
        obs_predictions_b8_out_path: str | os.PathLike[str],
        tmp_dir: str | os.PathLike[str] = "",
    ) -> None:
        del tmp_dir
        with self.compile_decoder_for_dem_file(dem_path) as dec:
            if dec.num_detectors != num_dets or dec.num_observables != num_obs:
                raise ValueError(
                    f"DEM shape mismatch: expected ({num_dets}, {num_obs}), "
                    f"got ({dec.num_detectors}, {dec.num_observables})"
                )
            raw_dets = pathlib.Path(dets_b8_in_path).read_bytes()
            if num_shots == 0:
                if len(raw_dets) != 0:
                    raise ValueError(
                        f"Expected 0 bytes in {dets_b8_in_path} for num_shots=0, got {len(raw_dets)}"
                    )
                pathlib.Path(obs_predictions_b8_out_path).write_bytes(b"")
                return
            expected = num_shots * dec.det_bytes_per_shot
            if len(raw_dets) != expected:
                raise ValueError(
                    f"Expected {expected} bytes in {dets_b8_in_path}, got {len(raw_dets)}"
                )
            pred_bytes = dec.decode_shots_bit_packed(raw_dets)
            pathlib.Path(obs_predictions_b8_out_path).write_bytes(bytes(pred_bytes))


def custom_decoders(
    lib_path: Optional[str | os.PathLike[str]] = None,
    window_size: int = 0,
    commit_size: int = 0,
    num_threads: int = 1,
) -> Dict[str, QLDPCFusionSinterDecoder]:
    """Return dictionary suitable for `sinter.collect(..., custom_decoders=...)`."""
    return {
        "qldpc_fusion": QLDPCFusionSinterDecoder(
            lib_path=lib_path,
            num_threads=num_threads,
        ),
        "qldpc_fusion_window": QLDPCFusionSinterDecoder(
            lib_path=lib_path,
            window_size=window_size,
            commit_size=commit_size,
            num_threads=num_threads,
        ),
        "qldpc_fusion_feed": QLDPCFusionSinterDecoder(
            lib_path=lib_path,
            preset="feed",
            num_threads=num_threads,
        ),
        "qldpc_fusion_realtime": QLDPCFusionSinterDecoder(
            lib_path=lib_path,
            preset="realtime",
            num_threads=num_threads,
        ),
        "qldpc_fusion_challenge": QLDPCFusionSinterDecoder(
            lib_path=lib_path,
            preset="challenge",
            num_threads=num_threads,
        ),
        "qldpc_fusion_nuclear": QLDPCFusionSinterDecoder(
            lib_path=lib_path,
            preset="nuclear",
            num_threads=num_threads,
        ),
    }

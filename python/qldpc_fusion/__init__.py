"""qLDPC-Fusion v7.1.1 — Ultra-low-latency C++20 qLDPC & circuit-level DEM decoder."""
from __future__ import annotations

from .sinter_decoder import (
    QLDPCFusionCompiledDecoder,
    QLDPCFusionSinterDecoder,
    custom_decoders,
    simd_isa,
    version,
)

__version__ = "7.1.1"

__all__ = [
    "__version__",
    "QLDPCFusionCompiledDecoder",
    "QLDPCFusionSinterDecoder",
    "custom_decoders",
    "simd_isa",
    "version",
]

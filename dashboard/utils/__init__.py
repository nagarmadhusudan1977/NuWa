"""Utility helpers for the NuWa dashboard."""
from .formatting import (
    fmt_accuracy, fmt_params, fmt_mb, fmt_gflops,
    fmt_duration, fmt_latency, fmt_throughput,
    fmt_compression, fmt_delta_pp,
)
from .colors import STAGE_COLORS, MODEL_COLORS, MODEL_LABELS, LAYER_COLORSCALE

__all__ = [
    "fmt_accuracy", "fmt_params", "fmt_mb", "fmt_gflops",
    "fmt_duration", "fmt_latency", "fmt_throughput",
    "fmt_compression", "fmt_delta_pp",
    "STAGE_COLORS", "MODEL_COLORS", "MODEL_LABELS", "LAYER_COLORSCALE",
]

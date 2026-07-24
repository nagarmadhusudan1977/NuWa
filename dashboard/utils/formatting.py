"""Number formatters and unit converters for the NuWa dashboard."""

from __future__ import annotations


def fmt_accuracy(v: float | None) -> str:
    """Format accuracy as percentage string. Handles both 0–1 and 0–100 inputs."""
    if v is None:
        return "—"
    if v <= 1.0:
        v = v * 100.0
    return f"{v:.2f}%"


def fmt_params(n: int | float | None) -> str:
    """Format parameter count as human-readable string (M / B)."""
    if n is None:
        return "—"
    n = float(n)
    if n >= 1e9:
        return f"{n / 1e9:.2f}B"
    if n >= 1e6:
        return f"{n / 1e6:.1f}M"
    if n >= 1e3:
        return f"{n / 1e3:.1f}K"
    return str(int(n))


def fmt_mb(v: float | None) -> str:
    """Format megabytes. Auto-upgrades to GB if large."""
    if v is None:
        return "—"
    if v >= 1024:
        return f"{v / 1024:.2f} GB"
    return f"{v:.1f} MB"


def fmt_gflops(v: float | None) -> str:
    """Format GFLOPs value."""
    if v is None:
        return "—"
    return f"{v:.2f} GFLOPs"


def fmt_duration(seconds: float | None) -> str:
    """Format duration in seconds as human-readable string."""
    if seconds is None:
        return "—"
    seconds = float(seconds)
    if seconds < 60:
        return f"{seconds:.1f}s"
    minutes = int(seconds // 60)
    secs = seconds % 60
    if minutes < 60:
        return f"{minutes}m {secs:.0f}s"
    hours = int(minutes // 60)
    mins = minutes % 60
    return f"{hours}h {mins}m"


def fmt_latency(ms: float | None) -> str:
    """Format latency in milliseconds."""
    if ms is None:
        return "—"
    return f"{ms:.2f} ms"


def fmt_throughput(fps: float | None) -> str:
    """Format throughput as images/sec."""
    if fps is None:
        return "—"
    return f"{fps:.1f} img/s"


def fmt_compression(r: float | None) -> str:
    """Format compression ratio."""
    if r is None:
        return "—"
    return f"{r:.3f}×"


def fmt_delta_pp(v: float | None, *, invert: bool = False) -> str:
    """Format a percentage-point delta with sign and color hint.

    Args:
        v: The delta value in percentage points.
        invert: If True, positive values are bad (e.g., latency increase).

    Returns:
        Formatted string like '+2.1 pp' or '-5.3 pp'.
    """
    if v is None:
        return "—"
    sign = "+" if v >= 0 else ""
    return f"{sign}{v:.2f} pp"


def fmt_pct(v: float | None) -> str:
    """Format a ratio (0–1 or 0–100) as percentage."""
    if v is None:
        return "—"
    if v <= 1.0:
        v = v * 100.0
    return f"{v:.1f}%"


def fmt_rank(v: int | None) -> str:
    """Format an attention rank."""
    if v is None:
        return "—"
    return str(int(v))

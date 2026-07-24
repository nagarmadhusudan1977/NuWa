"""Color palettes and mappings for the NuWa dashboard."""

from __future__ import annotations

# Pipeline stage colors
STAGE_COLORS: dict[str, str] = {
    "skp":        "#58a6ff",   # blue
    "head_focus": "#bc8cff",   # purple
    "ofp":        "#3fb950",   # green
    "eval":       "#d29922",   # amber
    "dataset":    "#39d353",   # teal-green
    "complete":   "#3fb950",
    "failed":     "#f85149",
    "running":    "#58a6ff",
    "pending":    "#6e7681",
}

# Model variant colors (v_b = base, v_a = anchor/SKP-pruned, v_e = pruned/efficient)
MODEL_COLORS: dict[str, str] = {
    "v_b": "#58a6ff",   # blue  — baseline
    "v_a": "#bc8cff",   # purple — anchor (after SKP)
    "v_e": "#3fb950",   # green  — efficient (after OFP)
}

MODEL_LABELS: dict[str, str] = {
    "v_b": "Base Model (v_b)",
    "v_a": "Anchor Model (v_a)",
    "v_e": "Pruned Model (v_e)",
}

# Colorscale for heatmaps (dark → accent)
LAYER_COLORSCALE = [
    [0.0,  "#0d1117"],
    [0.25, "#1a3a5c"],
    [0.5,  "#1f6feb"],
    [0.75, "#388bfd"],
    [1.0,  "#79c0ff"],
]

# Energy colorscale (0 = red, 1 = green)
ENERGY_COLORSCALE = [
    [0.0,  "#f85149"],
    [0.5,  "#d29922"],
    [0.8,  "#3fb950"],
    [1.0,  "#39d353"],
]

# Reconstruction error colorscale (0 = good/green, 1 = bad/red)
ERROR_COLORSCALE = [
    [0.0,  "#3fb950"],
    [0.3,  "#d29922"],
    [0.7,  "#f78166"],
    [1.0,  "#f85149"],
]

# Plotly layout defaults
PLOTLY_BG = "#0d1117"
PLOTLY_PAPER_BG = "#0d1117"
PLOTLY_GRID_COLOR = "#21262d"
PLOTLY_FONT_COLOR = "#8b949e"
PLOTLY_TITLE_COLOR = "#e6edf3"

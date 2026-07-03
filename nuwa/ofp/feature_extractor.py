"""Calibration feature extraction for OFP (Phase 2).

Responsibility: sample K images and extract post-GELU hidden features H^(l)
with shape (K*N, e_l) per block for closed-form W2 solving.

Expected inputs: anchor model, calibration dataloader, sampling strategy.
Expected outputs: per-layer feature tensors H^(l).
"""

from __future__ import annotations

from typing import Any


class FeatureExtractor:
    """Placeholder for calibration feature extraction."""

    def __init__(self, config: dict[str, Any]) -> None:
        self.config = config

    def __repr__(self) -> str:
        return f"FeatureExtractor(config_keys={list(self.config.keys())})"

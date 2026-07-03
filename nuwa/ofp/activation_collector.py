"""Mean activation collection during calibration forward pass (Phase 2).

Responsibility: run forward propagation on D_S and accumulate per-neuron
mean activation values a^(l) used for neuron ranking in OFP.

Expected inputs: anchor model, calibration dataloader.
Expected outputs: list of activation score vectors, one per MLP block.
"""

from __future__ import annotations

from typing import Any


class ActivationCollector:
    """Placeholder for MLP activation statistics collection."""

    def __init__(self, config: dict[str, Any]) -> None:
        self.config = config

    def __repr__(self) -> str:
        return f"ActivationCollector(config_keys={list(self.config.keys())})"

"""Extension implementing activation diversity sampling for calibration subsets."""

from __future__ import annotations

import logging
import math
from typing import Any

import torch
from torch.utils.data import DataLoader, Dataset

from nuwa.core.interfaces import VitAdapter
from nuwa.registry import EXTENSION_REGISTRY, SAMPLING_REGISTRY

logger = logging.getLogger(__name__)


@EXTENSION_REGISTRY.register("activation_diverse")
@SAMPLING_REGISTRY.register("activation_diverse")
class ActivationDiverseSampling:
    """Greedy farthest-point sampling to select highly diverse calibration sets.

    Uses a cheap proxy forward pass to extract CLS token representations over
    the dataset, maximizing pairwise distance.
    """

    def __init__(self, adapter: VitAdapter | None = None) -> None:
        """Initialize the diversity sampler.

        Args:
            adapter: Optional VitAdapter instance.
        """
        self.adapter = adapter

    @property
    def key(self) -> str:
        """The registration key for this strategy.

        Returns:
            String key 'activation_diverse'.
        """
        return "activation_diverse"

    def __call__(
        self,
        dataset: Dataset,
        k: int,
        seed: int,
        adapter: VitAdapter | None = None,
        chunk_size: int = 16,
    ) -> list[int]:
        """Sample k diverse indices from the dataset.

        Args:
            dataset: The dataset to sample from.
            k: Number of samples to select.
            seed: Seed value for breaking ties / first sample.
            adapter: Optional VitAdapter override.
            chunk_size: Maximum VRAM micro-batch size.

        Returns:
            List of k selected indices.
        """
        n = len(dataset)
        if n < k:
            logger.warning(
                f"Dataset size n={n} is smaller than requested diverse sample count k={k}. "
                "Degrading to default random sampling."
            )
            from nuwa.data.calibration_sampler import RandomSampling
            return RandomSampling()(dataset, k, seed)

        active_adapter = adapter if adapter is not None else self.adapter
        if active_adapter is None:
            # Fallback to random if no model is available to generate embeddings
            logger.warning(
                "No VitAdapter provided for proxy embeddings. "
                "Degrading to default random sampling."
            )
            from nuwa.data.calibration_sampler import RandomSampling
            return RandomSampling()(dataset, k, seed)

        model = active_adapter.model
        model.eval()
        device = next(model.parameters()).device

        # 1. Build embeddings list
        loader = DataLoader(dataset, batch_size=chunk_size, shuffle=False)
        embeddings_list = []

        with torch.no_grad():
            for x, _ in loader:
                x = x.to(device)
                if hasattr(model, "forward_features"):
                    feats = model.forward_features(x)
                else:
                    feats = model(x)

                # Extract CLS token features [B, d]
                if len(feats.shape) == 3:
                    cls_tok = feats[:, 0, :]
                else:
                    cls_tok = feats

                embeddings_list.append(cls_tok.cpu())

        embeddings = torch.cat(embeddings_list, dim=0)

        # 2. Greedy farthest-point selection (FPS)
        min_distances = torch.full((n,), float("inf"), dtype=torch.float32)
        selected = []

        # Local generator for deterministic first index selection
        generator = torch.Generator(device="cpu")
        generator.manual_seed(seed)
        current_idx = torch.randint(0, n, (1,), generator=generator).item()
        selected.append(current_idx)

        for _ in range(1, k):
            dist = torch.norm(embeddings - embeddings[current_idx], dim=1)
            min_distances = torch.min(min_distances, dist)
            current_idx = torch.argmax(min_distances).item()
            selected.append(current_idx)

        return selected

"""Calibration dataset samplers for selecting subsets for OFP calibration."""

from __future__ import annotations

import torch
from torch.utils.data import Dataset

from nuwa.registry import SAMPLING_REGISTRY


@SAMPLING_REGISTRY.register("random")
class RandomSampling:
    """Random deterministic selection strategy for calibration samples.

    Ensures that the selection uses a local generator to keep the global RNG
    untouched, satisfying reproducibility criteria.
    """

    @property
    def key(self) -> str:
        """The registration key for this strategy.

        Returns:
            String key 'random'.
        """
        return "random"

    def __call__(self, dataset: Dataset, k: int, seed: int) -> list[int]:
        """Select k random indices from the dataset.

        Args:
            dataset: The dataset to sample from.
            k: Number of samples to select.
            seed: Seed value for deterministic sampling.

        Returns:
            List of k selected indices.

        Raises:
            ValueError: If k is greater than the total number of dataset items.
        """
        n = len(dataset)
        if k > n:
            raise ValueError(
                f"Requested k={k} calibration samples, but dataset only contains n={n} samples."
            )

        # Seed local generator to avoid perturbing global RNG state
        generator = torch.Generator(device="cpu")
        generator.manual_seed(seed)

        # Draw k random indices deterministically
        indices = torch.randperm(n, generator=generator)[:k].tolist()
        return indices


@SAMPLING_REGISTRY.register("max")
class MaxNormSampling:
    """Select calibration samples with the largest input L2 norm (deterministic tie-break)."""

    @property
    def key(self) -> str:
        return "max"

    def __call__(self, dataset: Dataset, k: int, seed: int) -> list[int]:
        n = len(dataset)
        if k > n:
            raise ValueError(
                f"Requested k={k} calibration samples, but dataset only contains n={n} samples."
            )

        from tqdm import tqdm
        scores: list[tuple[float, int]] = []
        for index in tqdm(range(n), desc="[Calibration] Scoring dataset samples by norm"):
            sample = dataset[index]
            image = sample[0] if isinstance(sample, (tuple, list)) else sample
            if not isinstance(image, torch.Tensor):
                image = torch.as_tensor(image)
            norm = image.float().norm().item()
            scores.append((norm, index))

        scores.sort(key=lambda item: (-item[0], item[1]))
        return [index for _, index in scores[:k]]

"""Feature extraction collector for gathering activation matrices post-GELU."""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from nuwa.core.config import OFPConfig
from nuwa.core.interfaces import HardwareBudgetExceededError, VitAdapter


class FeatureExtractor:
    """Extracts post-activation feature matrices H from MLP layers."""

    def __init__(self, adapter: VitAdapter, config: OFPConfig) -> None:
        """Initialize the feature extractor.

        Args:
            adapter: Model adapter instance.
            config: OFP config block.
        """
        self.adapter = adapter
        self.config = config

    def extract(self, dataloader: DataLoader) -> dict[int, torch.Tensor]:
        """Extract post-GELU hidden features H^(l) for exactly K calibration samples.

        Args:
            dataloader: DataLoader supplying calibration images.

        Returns:
            Dictionary mapping block index to CPU tensor of shape (K * N, e_l).

        Raises:
            HardwareBudgetExceededError: If CPU RAM or VRAM is exhausted.
        """
        model = self.adapter.model
        model.eval()

        device = next(model.parameters()).device

        # Get max chunk size from config (handling "auto")
        chunk_config = getattr(self.config, "max_calibration_chunk", "auto")
        if chunk_config == "auto" or chunk_config is None:
            chunk_size = 16
        else:
            chunk_size = int(chunk_config)

        # Retrieve calibration sample count K
        K_target = getattr(self.config, "calibration_samples", 128)

        features: dict[int, list[torch.Tensor]] = {}
        hooks = []

        # Hook creator helper
        def make_hook(block_idx: int):
            def hook(module: nn.Module, inp: Any, out: torch.Tensor) -> None:
                # out shape: [B, N, e_l]
                B_current = out.shape[0]
                # Slice to avoid over-collecting beyond target samples
                slice_b = min(B_current, K_target - collected_samples)
                if slice_b > 0:
                    try:
                        # Move to CPU immediately to prevent VRAM spikes
                        feat = out[:slice_b].detach().cpu()
                        # Reshape from [slice_b, N, e_l] to [slice_b * N, e_l]
                        feat = feat.reshape(-1, feat.shape[-1])
                        if block_idx not in features:
                            features[block_idx] = []
                        features[block_idx].append(feat)
                    except (MemoryError, RuntimeError) as e:
                        raise HardwareBudgetExceededError(
                            f"System memory exhausted during feature extraction (K={K_target}). "
                            f"Consider reducing 'ofp.calibration_samples' or 'hardware.max_calibration_chunk'."
                        ) from e
            return hook

        try:
            # 1. Register forward hooks on MLP activation layers
            for block in self.adapter.blocks():
                h = block.mlp.activation.register_forward_hook(make_hook(block.index))
                hooks.append(h)

            collected_samples = 0

            # 2. Iterate through dataloader batches
            from tqdm import tqdm
            total_batches = len(dataloader)
            with torch.no_grad():
                pbar = tqdm(enumerate(dataloader), total=total_batches, desc="[Features] Extracting features")
                for batch_idx, (x, _) in pbar:
                    pbar.set_description(f"[Features] Batch {batch_idx + 1}/{total_batches}")
                    if collected_samples >= K_target:
                        break

                    B = x.shape[0]
                    # Slice batch if it exceeds remaining required samples
                    slice_b = min(B, K_target - collected_samples)
                    x_slice = x[:slice_b].to(device)

                    # Micro-batching chunk loop to prevent VRAM spikes
                    num_chunks = math.ceil(slice_b / chunk_size)
                    chunks = torch.chunk(x_slice, num_chunks, dim=0)

                    for chunk in chunks:
                        # Run forward pass (triggers hooks)
                        model(chunk)

                    collected_samples += slice_b

        finally:
            # 3. Complete cleanup of all hooks
            for h in hooks:
                h.remove()

        # 4. Concatenate collected chunks per layer
        concatenated_features = {}
        for block_idx, list_tensors in features.items():
            try:
                concatenated_features[block_idx] = torch.cat(list_tensors, dim=0)
            except (MemoryError, RuntimeError) as e:
                raise HardwareBudgetExceededError(
                    f"System memory exhausted during feature concatenation. "
                    f"Consider reducing 'ofp.calibration_samples'."
                ) from e

        return concatenated_features

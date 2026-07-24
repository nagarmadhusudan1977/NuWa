"""Collector for mean absolute activation scores per MLP hidden unit."""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from nuwa.core.config import OFPConfig
from nuwa.core.interfaces import VitAdapter


class ActivationCollector:
    """Collects activation statistics from MLP GELU layers over a calibration dataset."""

    def __init__(self, adapter: VitAdapter, config: OFPConfig) -> None:
        """Initialize the collector.

        Args:
            adapter: Model adapter instance.
            config: OFP config block.
        """
        self.adapter = adapter
        self.config = config

    def collect(self, dataloader: DataLoader) -> dict[int, torch.Tensor]:
        """Run calibration forward passes to accumulate mean absolute activation vectors.

        Args:
            dataloader: DataLoader supplying calibration images.

        Returns:
            Dictionary mapping block index to CPU tensor of shape (e_l,).
        """
        model = self.adapter.model
        model.eval()

        device = next(model.parameters()).device

        # Get max chunk size from config (handling "auto")
        # default to 16 if auto or not set
        chunk_config = getattr(self.config, "max_calibration_chunk", "auto")
        if chunk_config == "auto" or chunk_config is None:
            chunk_size = 16
        else:
            chunk_size = int(chunk_config)

        # Retrieve calibration sample count K
        K_target = getattr(self.config, "calibration_samples", 128)

        raw_sums: dict[int, torch.Tensor] = {}
        total_tokens = 0

        hooks = []

        # Hook creator helper
        def make_hook(block_idx: int):
            def hook(module: nn.Module, inp: Any, out: torch.Tensor) -> None:
                nonlocal total_tokens
                # out shape: [B, N, e_l]
                abs_sum = out.abs().sum(dim=(0, 1))
                if block_idx not in raw_sums:
                    raw_sums[block_idx] = torch.zeros_like(abs_sum, device="cpu")
                raw_sums[block_idx] += abs_sum.detach().cpu()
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
                pbar = tqdm(enumerate(dataloader), total=total_batches, desc="[Features] Extracting activations")
                for batch_idx, (x, _) in pbar:
                    pbar.set_description(f"[Features] Batch {batch_idx + 1}/{total_batches}")
                    if collected_samples >= K_target:
                        break

                    B = x.shape[0]
                    # Slice batch if it exceeds K_target
                    slice_b = min(B, K_target - collected_samples)
                    x_slice = x[:slice_b].to(device)

                    # Micro-batching chunk loop to prevent VRAM spikes
                    num_chunks = math.ceil(slice_b / chunk_size)
                    chunks = torch.chunk(x_slice, num_chunks, dim=0)

                    for chunk in chunks:
                        B_chunk = chunk.shape[0]
                        # Compute number of tokens processed in this chunk
                        # N = num_patches()
                        N = self.adapter.num_patches()
                        total_tokens += B_chunk * N

                        # Run forward pass (triggers hooks)
                        model(chunk)

                    collected_samples += slice_b

        finally:
            # 3. Complete cleanup of all hooks
            for h in hooks:
                h.remove()

        # 4. Compute mean values
        scores = {}
        for block_idx, abs_sum in raw_sums.items():
            scores[block_idx] = abs_sum / total_tokens

        return scores

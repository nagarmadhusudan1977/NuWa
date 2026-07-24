"""Extension implementing adaptive block pruning allocation strategy."""

from __future__ import annotations

import logging
from typing import Any

import torch

from nuwa.core.config import OFPConfig
from nuwa.core.interfaces import VitAdapter
from nuwa.core.errors import PruningBudgetError
from nuwa.ofp.dimension_planner import UniformMlpPlanner, enforce_sum_constraint
from nuwa.registry import EXTENSION_REGISTRY, MLP_TARGET_REGISTRY

logger = logging.getLogger(__name__)


@EXTENSION_REGISTRY.register("adaptive")
@MLP_TARGET_REGISTRY.register("adaptive")
class AdaptiveBlockPlanner(UniformMlpPlanner):
    """MLP planner allocating block hidden sizes proportionally to block sensitivity.

    Inherits from UniformMlpPlanner to reuse registry contract and base planning logic,
    but distributes neurons proportionally to block sensitivity instead of uniformly.
    """

    @property
    def key(self) -> str:
        """The registration key for this strategy.

        Returns:
            String key 'adaptive'.
        """
        return "adaptive"

    def __call__(
        self,
        adapter: VitAdapter,
        config: OFPConfig,
        mha_results: dict[int, Any] | None = None,
        sensitivity: list[float] | torch.Tensor | None = None,
    ) -> list[int]:
        """Determine adaptive hidden sizes per block proportionally to sensitivity.

        Args:
            adapter: Model adapter instance.
            config: OFP configuration block.
            mha_results: Optional dictionary of pruned MHA blocks.
            sensitivity: Optional list or tensor of sensitivity scores per block.

        Returns:
            List of planned MLP hidden dimensions.

        Raises:
            PruningBudgetError: If target budget constraint cannot be met.
        """
        # 1. Reuse target_sum and base_dims calculation from baseline logic
        alpha = getattr(config, "pruning_rate", 0.40)
        if hasattr(config, "experiment") and hasattr(config.experiment, "pruning_rate"):
            alpha = config.experiment.pruning_rate
        elif hasattr(config, "pruning_rate"):
            alpha = config.pruning_rate

        align_to = config.align_to
        L = len(adapter.blocks())

        # Compute target budget flops
        base_gflops = adapter.gflops()
        target_budget_flops = (1.0 - alpha) * base_gflops * 1e9

        # Calculate non-MLP flops
        N = adapter.num_patches()
        d = adapter.embed_dim()

        # Embed projection flops
        in_channels = 3
        patch_h = 16
        patch_w = 16
        if hasattr(adapter.model, "patch_embed") and hasattr(adapter.model.patch_embed, "proj"):
            proj = adapter.model.patch_embed.proj
            if hasattr(proj, "weight") and proj.weight is not None:
                in_channels = proj.weight.shape[1]
                patch_h = proj.weight.shape[2]
                patch_w = proj.weight.shape[3]
        num_patches = N - 1
        embed_flops = 2 * in_channels * patch_h * patch_w * d * num_patches

        # Head projection flops
        head_view = adapter.head()
        C = head_view.weight.shape[0]
        head_flops = 2 * d * C

        # MHA complexity
        mha_flops = 0.0
        for block_idx, block in enumerate(adapter.blocks()):
            if mha_results is not None and block_idx in mha_results:
                pruned_mha = mha_results[block_idx]
                qk_dim = pruned_mha.new_qk_dim
                vo_dim = pruned_mha.new_vo_dim
            else:
                mha = block.mha
                qk_dim = mha.w_q.shape[0]
                vo_dim = mha.w_v.shape[0]

            mha_flops += (2 * N * d + N * N) * (qk_dim + vo_dim)

        # Remaining budget for MLP blocks
        mlp_budget_flops = target_budget_flops - (mha_flops + embed_flops + head_flops)

        if mlp_budget_flops <= 0:
            raise PruningBudgetError(
                f"Pruning rate {alpha} is too aggressive. The GFLOPs budget for MLP is negative."
            )

        target_sum = int(mlp_budget_flops // (2 * N * d))
        base_dims = [block.mlp.w_1.shape[0] for block in adapter.blocks()]

        # 2. Resolve sensitivity weights
        if sensitivity is None:
            # Fallback to uniform weights if no sensitivity is provided
            logger.warning(
                "No sensitivity vector provided for AdaptiveBlockPlanner. "
                "Defaulting to uniform allocation weights."
            )
            weights = [1.0] * L
        else:
            if isinstance(sensitivity, torch.Tensor):
                weights = sensitivity.cpu().tolist()
            else:
                weights = list(sensitivity)

        if len(weights) != L:
            raise ValueError(
                f"Sensitivity vector length {len(weights)} does not match number of blocks {L}."
            )

        # 3. Call the shared enforce_sum_constraint helper with custom weights
        return enforce_sum_constraint(target_sum, base_dims, align_to, weights=weights)

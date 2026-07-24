"""Dimension planning algorithms for allocating pruned MLP hidden layer sizes."""

from __future__ import annotations

import logging
from typing import Any

from nuwa.core.config import OFPConfig
from nuwa.core.errors import PruningBudgetError
from nuwa.core.interfaces import VitAdapter
from nuwa.models.flops import embed_flops, head_flops, infer_patch_shape, mha_block_flops
from nuwa.registry import MLP_TARGET_REGISTRY

logger = logging.getLogger(__name__)


def _adjust_to_target_sum(
    planned_dims: list[int],
    target_sum: int,
    base_dims: list[int],
    align_to: int,
) -> list[int]:
    """Adjust per-block dims in ``align_to`` steps until the global sum matches ``target_sum``."""
    dims = list(planned_dims)
    layer_count = len(dims)

    while sum(dims) < target_sum:
        candidates = [
            index
            for index in range(layer_count)
            if dims[index] + align_to <= (base_dims[index] // align_to) * align_to
        ]
        if not candidates:
            break
        best_idx = max(candidates, key=lambda index: base_dims[index] - dims[index])
        dims[best_idx] += align_to

    while sum(dims) > target_sum:
        candidates = [index for index in range(layer_count) if dims[index] > align_to]
        if not candidates:
            raise PruningBudgetError(
                f"Cannot satisfy target budget sum {target_sum} even at minimum block sizes."
            )
        best_idx = max(candidates, key=lambda index: dims[index])
        dims[best_idx] -= align_to

    if sum(dims) != target_sum:
        raise PruningBudgetError(
            f"Cannot satisfy Eq. 33 sum constraint: achieved {sum(dims)}, target {target_sum}."
        )
    return dims


def enforce_sum_constraint(
    target_sum: int,
    base_dims: list[int],
    align_to: int,
    weights: list[float] | None = None,
) -> list[int]:
    """Allocate a target sum of neurons across layers, enforcing block alignment rules.

    After uniform or weighted assignment, adjusts per-block sizes in ``align_to``
    steps so ``sum(planned_dims) == target_sum`` exactly (Suppl. Eq. 33).

    Args:
        target_sum: Target sum of all MLP hidden dimensions combined.
        base_dims: List of original hidden dimensions per block.
        align_to: Dimension alignment multiple (e.g. 8).
        weights: Optional list of relative sensitivity weights for proportional allocation.

    Returns:
        List of target hidden dimensions per block.

    Raises:
        PruningBudgetError: If target_sum is invalid or cannot be met after alignment.
    """
    if target_sum <= 0:
        raise PruningBudgetError(
            f"Target sum of neurons must be positive. Got {target_sum}."
        )

    layer_count = len(base_dims)
    aligned_base_sum = sum((b // align_to) * align_to for b in base_dims)
    if target_sum > aligned_base_sum:
        logger.info(
            "Target sum %d exceeds total available aligned neurons %d. "
            "Capping target_sum at %d since the model is already more pruned than the budget requires.",
            target_sum,
            aligned_base_sum,
            aligned_base_sum,
        )
        target_sum = aligned_base_sum

    # Sum of align_to-multiples must itself be a multiple of align_to.
    target_sum = (target_sum // align_to) * align_to
    if target_sum <= 0:
        raise PruningBudgetError(
            f"Target sum is too low after alignment rounding (align_to={align_to})."
        )

    if weights is None:
        target_per_block = target_sum // layer_count
        aligned_per_block = (target_per_block // align_to) * align_to

        if aligned_per_block <= 0:
            raise PruningBudgetError(
                f"Target sum {target_sum} is too low. Aligned size per block ({aligned_per_block}) "
                f"is below the minimum alignment block size {align_to}."
            )

        planned_dims = [
            max(align_to, min(aligned_per_block, (base_dim // align_to) * align_to))
            for base_dim in base_dims
        ]
        return _adjust_to_target_sum(planned_dims, target_sum, base_dims, align_to)

    total_w = sum(weights)
    if total_w <= 0:
        weights = [1.0] * layer_count
        total_w = float(layer_count)

    planned_dims = []
    for layer_index in range(layer_count):
        frac = weights[layer_index] / total_w
        block_target = target_sum * frac
        aligned = (int(block_target) // align_to) * align_to
        aligned = max(align_to, min(aligned, (base_dims[layer_index] // align_to) * align_to))
        planned_dims.append(aligned)

    return _adjust_to_target_sum(planned_dims, target_sum, base_dims, align_to)


def _compute_mlp_target_sum(
    adapter: VitAdapter,
    config: Any,
    mha_results: dict[int, Any] | None,
) -> tuple[int, list[int], int]:
    """Compute target sum of MLP hidden dims and per-block base sizes from GFLOPs budget."""
    alpha = getattr(config, "pruning_rate", 0.40)
    if hasattr(config, "experiment") and hasattr(config.experiment, "pruning_rate"):
        alpha = config.experiment.pruning_rate
    elif hasattr(config, "pruning_rate"):
        alpha = config.pruning_rate

    align_to = config.align_to

    budget_gflops = getattr(config, "budget_gflops", None)
    if budget_gflops is None:
        budget_gflops = adapter.gflops()
    target_budget_flops = (1.0 - alpha) * budget_gflops * 1e9

    N = adapter.num_patches()
    d = adapter.embed_dim()
    L = len(adapter.blocks())

    patch_shape = infer_patch_shape(adapter.model)
    e_flops = embed_flops(N - 1, d, patch_shape)

    C = adapter.head().weight.shape[0]
    h_flops = head_flops(d, C)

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

        mha_flops += mha_block_flops(N, d, qk_dim, vo_dim)

    mlp_budget_flops = target_budget_flops - (mha_flops + e_flops + h_flops)
    if mlp_budget_flops <= 0:
        raise PruningBudgetError(
            f"Pruning rate {alpha} is too aggressive. The GFLOPs budget for MLP is negative."
        )

    target_sum = int(mlp_budget_flops // (2 * N * d))
    base_dims = [block.mlp.w_1.shape[0] for block in adapter.blocks()]
    return target_sum, base_dims, align_to


@MLP_TARGET_REGISTRY.register("uniform")
class UniformMlpPlanner:
    """Default MLP dimension planner allocating unified pruned size per block."""

    @property
    def key(self) -> str:
        """The registry key for this strategy.

        Returns:
            String key 'uniform'.
        """
        return "uniform"

    def __call__(
        self,
        adapter: VitAdapter,
        config: OFPConfig,
        mha_results: dict[int, Any] | None = None,
    ) -> list[int]:
        """Determine a uniform hidden size per block that meets the global GFLOPs budget.

        Args:
            adapter: Model adapter instance.
            config: OFP configuration block.
            mha_results: Optional dictionary of pruned attention blocks from SVD.

        Returns:
            List of planned MLP hidden dimensions.

        Raises:
            PruningBudgetError: If the pruning rate is invalid or cannot be achieved.
        """
        target_sum, base_dims, align_to = _compute_mlp_target_sum(adapter, config, mha_results)
        return enforce_sum_constraint(target_sum, base_dims, align_to)


@MLP_TARGET_REGISTRY.register("proportion")
class ProportionMlpPlanner:
    """MLP planner allocating hidden sizes proportional to each block's current width."""

    @property
    def key(self) -> str:
        return "proportion"

    def __call__(
        self,
        adapter: VitAdapter,
        config: OFPConfig,
        mha_results: dict[int, Any] | None = None,
    ) -> list[int]:
        target_sum, base_dims, align_to = _compute_mlp_target_sum(adapter, config, mha_results)
        return enforce_sum_constraint(target_sum, base_dims, align_to, weights=base_dims)

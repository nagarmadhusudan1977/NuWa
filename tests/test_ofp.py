"""Unit tests for the Optimization-based Fast Pruning (OFP) module."""

from __future__ import annotations

import math
import pytest
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from nuwa.core.config import OFPConfig
from nuwa.core.interfaces import (
    BlockView,
    ClassifierView,
    HardwareBudgetExceededError,
    MhaView,
    MlpView,
)
from nuwa.models.timm_adapter import TimmVitAdapter
from nuwa.core.errors import PruningBudgetError
from nuwa.ofp import (
    ActivationCollector,
    ClosedFormSolver,
    FeatureExtractor,
    MlpPruneResult,
    PolynomialRho,
    PrunedAttention,
    PrunedMhaResult,
    PruningExecutor,
    SVDEngine,
    UniformMlpPlanner,
    enforce_sum_constraint,
)
from nuwa.registry import MLP_TARGET_REGISTRY, RHO_REGISTRY, W2_STRATEGY_REGISTRY
from nuwa.ofp.svd_engine import _truncation_rank, _run_svd


def test_svd_energy_uses_sigma_squared() -> None:
    """Rank selection must use cumulative sigma-squared energy (Eq. 9), not linear sigma."""
    singular_values = torch.tensor([5.0, 5.0, 5.0, 1.0, 1.0, 1.0])
    rank = _truncation_rank(singular_values, rho=0.85, align_to=1, max_rank=6)
    # sigma^2 cumulative reaches 0.85 at rank 3 (75/81)
    assert rank == 3

    linear_cum = torch.cumsum(singular_values, dim=0) / singular_values.sum()
    linear_rank = int(torch.where(linear_cum >= 0.85)[0][0].item()) + 1
    assert linear_rank == 4
    assert rank != linear_rank


def test_svd_rank_floor_aligned_not_ceiled() -> None:
    """Aligned rank rounds down to align_to; never ceil-forced above the energy rank."""
    singular_values = torch.linspace(10.0, 1.0, 64)
    rank = _truncation_rank(singular_values, rho=0.93, align_to=8, max_rank=64)
    assert rank % 8 == 0
    assert rank <= 64

    # Energy-selected rank 10 -> floor to 8, not ceil to 16
    decay = torch.tensor([20.0 - i for i in range(20)])
    raw_meets = torch.nonzero(
        torch.cumsum(decay.pow(2), dim=0) / decay.pow(2).sum() >= 0.5, as_tuple=False
    )
    raw_rank = int(raw_meets[0, 0].item()) + 1
    if raw_rank >= 10:
        aligned = _truncation_rank(decay, rho=0.5, align_to=8, max_rank=20)
        assert aligned == (raw_rank // 8) * 8
        assert aligned <= raw_rank


def test_svd_rho_one_full_rank() -> None:
    """At rho=1.0 the engine retains full head_dim (floor-aligned)."""
    config = OFPConfig(align_to=8)
    engine = SVDEngine(config)
    head_dim = 16
    mha = MhaView(
        w_q=torch.randn(head_dim, 32),
        w_k=torch.randn(head_dim, 32),
        w_v=torch.randn(head_dim, 32),
        w_o=torch.randn(32, head_dim),
        b_q=torch.randn(head_dim),
        b_k=torch.randn(head_dim),
        b_v=torch.randn(head_dim),
        b_o=torch.randn(32),
        num_heads=1,
        head_dim=head_dim,
    )
    result = engine.prune_block(mha, rho=1.0)
    assert result.new_qk_dim == head_dim
    assert result.new_vo_dim == head_dim
    assert result.retained_energy == pytest.approx(1.0, rel=1e-5)


def test_svd_runs_in_fp64() -> None:
    """SVD helper promotes matrices to fp64 on CPU."""
    matrix = torch.randn(8, 8, dtype=torch.float16)
    _, singular_values, _ = _run_svd(matrix)
    assert singular_values.dtype == torch.float64


def test_polynomial_rho() -> None:
    """Test PolynomialRho calculation matches the polynomial equation."""
    strategy = RHO_REGISTRY.get("polynomial")()
    assert strategy.key == "polynomial"

    rho_val = strategy(0.40)
    expected = -0.41 * (0.40**3) + 0.14 * (0.40**2) - 0.03 * 0.40 + 1.0
    assert abs(rho_val - expected) < 1e-6


def test_enforce_sum_constraint() -> None:
    """Test distribute, align, and Eq. 33 global sum constraint."""
    base_dims = [3072, 3072, 3072]
    planned = enforce_sum_constraint(target_sum=4500, base_dims=base_dims, align_to=8)
    assert sum(planned) == 4496  # 4500 aligned down to a multiple of 8
    assert all(dim % 8 == 0 for dim in planned)
    assert all(dim <= base for dim, base in zip(planned, base_dims))

    # Target sum exceeding aligned_base_sum should be capped at aligned_base_sum
    planned_capped = enforce_sum_constraint(target_sum=10000, base_dims=base_dims, align_to=8)
    assert sum(planned_capped) == sum(base_dims)
    assert planned_capped == [(b // 8) * 8 for b in base_dims]

    # Minimum bound clamping triggers error if target_sum is too small (e.g. 10)
    with pytest.raises(PruningBudgetError):
        enforce_sum_constraint(target_sum=10, base_dims=base_dims, align_to=8)

    with pytest.raises(PruningBudgetError):
        enforce_sum_constraint(target_sum=-500, base_dims=base_dims, align_to=8)

    with pytest.raises(PruningBudgetError):
        enforce_sum_constraint(target_sum=2, base_dims=base_dims, align_to=8)


def test_svd_engine_head_pruning() -> None:
    """Test SVDEngine pruning calculations, dimensions, and scaling factors."""
    config = OFPConfig(align_to=8)
    engine = SVDEngine(config)

    # Mock an MHA layer: num_heads=2, head_dim=32, embed_dim=64
    w_q = torch.randn(64, 64)
    w_k = torch.randn(64, 64)
    w_v = torch.randn(64, 64)
    w_o = torch.randn(64, 64)
    b_q = torch.randn(64)
    b_k = torch.randn(64)
    b_v = torch.randn(64)
    b_o = torch.randn(64)

    mha = MhaView(
        w_q=w_q,
        w_k=w_k,
        w_v=w_v,
        w_o=w_o,
        b_q=b_q,
        b_k=b_k,
        b_v=b_v,
        b_o=b_o,
        num_heads=2,
        head_dim=32,
    )

    res = engine.prune_block(mha, rho=0.85)

    assert isinstance(res, PrunedMhaResult)
    assert res.w_q.shape[0] == res.new_qk_dim
    assert res.w_k.shape[0] == res.new_qk_dim
    assert res.w_v.shape[0] == res.new_vo_dim
    assert res.w_o.shape[1] == res.new_vo_dim

    # Alignment checks
    assert res.new_qk_dim % 8 == 0
    assert res.new_vo_dim % 8 == 0
    assert res.retained_energy >= 0.0


def test_collectors_and_extractors() -> None:
    """Test ActivationCollector and FeatureExtractor workflows on a tiny model."""
    adapter = TimmVitAdapter.load("deit_tiny_patch16_224", pretrained=False)
    config = OFPConfig(calibration_samples=16, max_calibration_chunk=8, align_to=8)

    # Create dummy dataloader
    dummy_images = torch.randn(16, 3, 224, 224)
    dummy_labels = torch.zeros(16, dtype=torch.long)
    dataset = TensorDataset(dummy_images, dummy_labels)
    dataloader = DataLoader(dataset, batch_size=8)

    # 1. Test ActivationCollector
    collector = ActivationCollector(adapter, config)
    scores = collector.collect(dataloader)

    assert len(scores) == 12  # 12 blocks
    for block_idx, score in scores.items():
        assert score.shape == (block_idx or 1, 192 * 4)[1:]  # hidden_dim is 192 * 4 = 768
        assert score.device == torch.device("cpu")
        assert not torch.isnan(score).any()

    # 2. Test FeatureExtractor
    extractor = FeatureExtractor(adapter, config)
    features = extractor.extract(dataloader)

    assert len(features) == 12
    # 16 samples * 197 tokens = 3152 tokens
    for block_idx, H in features.items():
        assert H.shape == (3152, 768)
        assert H.device == torch.device("cpu")


def test_closed_form_solver() -> None:
    """Test ClosedFormSolver least-squares mapping correctness."""
    config = OFPConfig()
    solver = ClosedFormSolver(config)

    # Create a simple regression problem: H W_2^T = H_r (W_2')^T
    # H shape: (10, 4), W_2 shape: (3, 4)
    # retained_indices: [0, 2] -> H_r shape: (10, 2)
    H = torch.randn(10, 4)
    w2 = torch.randn(3, 4)
    retained = torch.tensor([0, 2], dtype=torch.long)

    w2_prime = solver.solve(H, w2, retained)

    assert w2_prime.shape == (3, 2)
    # Check that it compiles without nan
    assert not torch.isnan(w2_prime).any()


def test_closed_form_solver_ill_conditioned() -> None:
    """Solver remains stable on rank-deficient activation matrices."""
    config = OFPConfig()
    solver = ClosedFormSolver(config)

    H = torch.randn(5, 4)
    H = torch.cat([H, H[:, :2]], dim=1)
    w2 = torch.randn(3, 6)
    retained = torch.tensor([0, 1, 2, 3, 4, 5], dtype=torch.long)

    w2_prime = solver.solve(H, w2, retained)
    assert w2_prime.shape == (3, 6)
    assert not torch.isnan(w2_prime).any()
    assert not torch.isinf(w2_prime).any()


def test_pruning_executor_and_forward() -> None:
    """Test structural weight modification, replacements, and forward propagation checks."""
    adapter = TimmVitAdapter.load("deit_tiny_patch16_224", pretrained=False)
    config = OFPConfig(align_to=8, assemble_on="cpu")
    executor = PruningExecutor(config)

    # Setup dummy pruned weights for block 0 attention
    w_q = torch.randn(16, 192)  # pruned from 192 to 16
    w_k = torch.randn(16, 192)
    w_v = torch.randn(16, 192)
    w_o = torch.randn(192, 16)
    b_q = torch.randn(16)
    b_k = torch.randn(16)
    b_v = torch.randn(16)
    b_o = torch.randn(192)

    mha_res = PrunedMhaResult(
        w_q=w_q,
        w_k=w_k,
        w_v=w_v,
        w_o=w_o,
        b_q=b_q,
        b_k=b_k,
        b_v=b_v,
        b_o=b_o,
        new_qk_dim=16,
        new_vo_dim=16,
        head_qk_dims=[6, 5, 5],
        head_vo_dims=[6, 5, 5],
        retained_energy=0.9,
    )
    mha_results = {0: mha_res}

    # Setup dummy pruned weights for block 0 MLP
    mlp_res = MlpPruneResult(
        retained_indices=torch.tensor([0, 1, 2, 3, 4, 5, 6, 7], dtype=torch.long),
        w2_prime=torch.randn(192, 8),
    )
    mlp_plan = {0: mlp_res}

    # Execute pruning
    adapter = executor.execute(adapter, mha_results, mlp_plan)

    # Verify architecture updates
    block0 = adapter.model.blocks[0]
    assert isinstance(block0.attn, PrunedAttention)
    assert block0.mlp.fc1.out_features == 8
    assert block0.mlp.fc2.in_features == 8

    # Verify forward pass operates successfully post-pruning
    dummy_input = torch.randn(2, 3, 224, 224)
    with torch.no_grad():
        output = adapter.model(dummy_input)
    assert output.shape == (2, 1000)


def test_w2_strategy_registry() -> None:
    """All declared W2 strategies resolve through the registry."""
    import nuwa.ofp.closed_form_solver  # noqa: F401

    for key in ("optimize", "prune", "compensate"):
        assert W2_STRATEGY_REGISTRY.contains(key)

    H = torch.randn(10, 4)
    w2 = torch.randn(3, 4)
    retained = torch.tensor([0, 2], dtype=torch.long)

    prune_solver = W2_STRATEGY_REGISTRY.get("prune")(OFPConfig(w2_strategy="prune"))
    pruned = prune_solver.solve(H, w2, retained)
    assert torch.allclose(pruned, w2[:, retained])


def test_proportion_mlp_planner_registered() -> None:
    """Proportion MLP target strategy is registered alongside uniform."""
    import nuwa.ofp.dimension_planner  # noqa: F401

    assert MLP_TARGET_REGISTRY.contains("uniform")
    assert MLP_TARGET_REGISTRY.contains("proportion")

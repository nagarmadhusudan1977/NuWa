"""Unit tests for the Self-Knowledge Purification (SKP) module."""

from __future__ import annotations

import io
import math
from pathlib import Path
from typing import Any, Sequence

import pytest
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from nuwa.core.config import SKPConfig
from nuwa.core.interfaces import (
    BlockView,
    ClassifierView,
    HardwareBudgetExceededError,
    MhaView,
    MlpView,
    ResolvedHardwarePlan,
    SubTask,
    TrainingDivergenceError,
)
from nuwa.skp.binarizer import TopKBinarizer, apply_topk_binarize
from nuwa.skp.head_focus import apply_head_focus
from nuwa.skp.mask_learner import MaskLearner
from nuwa.skp.trainer import AnchorModelResult, SkpTrainer


# =====================================================================
# Mock Objects for Testing
# =====================================================================


class MockMlp(nn.Module):
    """Mock MLP block containing linear layers and activation."""

    def __init__(self, embed_dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.w_1_lin = nn.Linear(embed_dim, hidden_dim, bias=True)
        self.w_2_lin = nn.Linear(hidden_dim, embed_dim, bias=True)
        self.activation = nn.GELU()
        self.hidden_dim = hidden_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_2_lin(self.activation(self.w_1_lin(x)))


class MockBlock(nn.Module):
    """Mock transformer block containing MockMlp and attention weights."""

    def __init__(self, index: int, embed_dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.index = index
        self.mlp = MockMlp(embed_dim, hidden_dim)
        self.w_q_lin = nn.Linear(embed_dim, embed_dim)
        self.w_k_lin = nn.Linear(embed_dim, embed_dim)
        self.w_v_lin = nn.Linear(embed_dim, embed_dim)
        self.w_o_lin = nn.Linear(embed_dim, embed_dim)


class MockVitModel(nn.Module):
    """Mock ViT PyTorch module."""

    def __init__(
        self, embed_dim: int = 8, hidden_dim: int = 16, num_classes: 10 = 10
    ) -> None:
        super().__init__()
        self.blocks_list = nn.ModuleList([MockBlock(0, embed_dim, hidden_dim)])
        self.classifier = nn.Linear(embed_dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Input shape: [B, N, d]
        for block in self.blocks_list:
            x = block.mlp(x)
        # Global pool
        x = x.mean(dim=1)
        return self.classifier(x)


class MockVitAdapter:
    """Mock adapter conforming to VitAdapter Protocol."""

    def __init__(self, model: MockVitModel) -> None:
        self.model = model

    @property
    def name(self) -> str:
        return "mock_vit"

    def blocks(self) -> Sequence[BlockView]:
        views = []
        for block in self.model.blocks_list:
            mha_view = MhaView(
                w_q=block.w_q_lin.weight,
                w_k=block.w_k_lin.weight,
                w_v=block.w_v_lin.weight,
                w_o=block.w_o_lin.weight,
                b_q=block.w_q_lin.bias,
                b_k=block.w_k_lin.bias,
                b_v=block.w_v_lin.bias,
                b_o=block.w_o_lin.bias,
                num_heads=2,
                head_dim=4,
            )
            mlp_view = MlpView(
                w_1=block.mlp.w_1_lin.weight,
                w_2=block.mlp.w_2_lin.weight,
                b_1=block.mlp.w_1_lin.bias,
                b_2=block.mlp.w_2_lin.bias,
                activation=block.mlp.activation,
                hidden_dim=block.mlp.hidden_dim,
            )
            views.append(BlockView(index=block.index, mha=mha_view, mlp=mlp_view))
        return views

    def embed_dim(self) -> int:
        return 8

    def num_patches(self) -> int:
        return 5

    def mha(self, block: Any) -> MhaView:
        return self.blocks()[block.index].mha

    def mlp(self, block: Any) -> MlpView:
        return self.blocks()[block.index].mlp

    def head(self) -> ClassifierView:
        return ClassifierView(
            weight=self.model.classifier.weight,
            bias=self.model.classifier.bias,
        )

    def gflops(self) -> float:
        return 0.05

    def state_dict(self) -> dict[str, torch.Tensor]:
        return self.model.state_dict()

    def load_state_dict(self, state_dict: dict[str, torch.Tensor]) -> None:
        self.model.load_state_dict(state_dict)

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)


class MockCacheBackend:
    """Mock cache backend conforming to CacheBackend Protocol."""

    def __init__(self, enabled: bool = True) -> None:
        self.enabled = enabled
        self.store: dict[str, bytes] = {}
        self.get_calls = 0
        self.put_calls = 0

    def get(self, key: str) -> bytes | None:
        self.get_calls += 1
        if not self.enabled:
            return None
        return self.store.get(key)

    def put(self, key: str, value: bytes) -> None:
        self.put_calls += 1
        if not self.enabled:
            return
        self.store[key] = value

    def key_for(self, *parts: Hashable) -> str:
        import hashlib
        import json

        serialized = []
        for p in parts:
            if isinstance(p, dict):
                serialized.append(json.dumps(p, sort_keys=True))
            else:
                serialized.append(str(p))
        content = "|".join(serialized)
        return hashlib.sha256(content.encode("utf-8")).hexdigest()


# =====================================================================
# Unit Tests
# =====================================================================


def test_binarizer_forward_backward() -> None:
    """Test mathematical forward and backward correctness of TopKBinarizer."""
    # M has size 10, beta is -100.0 (sigmoid(beta) -> 0.0, k -> 0)
    M = torch.arange(10, dtype=torch.float32, requires_grad=True)
    beta = torch.tensor([-100.0], requires_grad=True)

    # 1. k = 0 boundary
    M_bin = apply_topk_binarize(M, beta)
    assert M_bin.sum().item() == 0.0

    # 2. k = 2 middle value
    beta.data.fill_(math.log(0.25 / 0.75))  # sigmoid(beta) = 0.25 -> k = floor(2.5) = 2
    M_bin = apply_topk_binarize(M, beta)
    assert M_bin.sum().item() == 2.0
    # Top 2 indices are 8, 9 since M = [0..9]
    assert torch.equal(M_bin, torch.tensor([0, 0, 0, 0, 0, 0, 0, 0, 1, 1], dtype=torch.float32))

    # 3. k = 10 boundary (beta -> +inf)
    beta.data.fill_(30.0)
    M_bin = apply_topk_binarize(M, beta)
    assert M_bin.sum().item() == 10.0

    # 4. Backward Pass (STE)
    beta.data.fill_(math.log(0.25 / 0.75))  # k = 2
    M_bin = apply_topk_binarize(M, beta)

    grad_out = torch.ones_like(M_bin)
    M_bin.backward(grad_out)

    # grad_M must be grad_output (ones)
    assert torch.equal(M.grad, grad_out)
    # grad_beta must be sum(grad_output * M_bin) = 2.0
    assert beta.grad.item() == 2.0


def test_mask_learner_hooks() -> None:
    """Test hook registration, binarization scaling, and removal in MaskLearner."""
    model = MockVitModel(embed_dim=8, hidden_dim=16)
    adapter = MockVitAdapter(model)
    config = SKPConfig(beta_init=0.0)  # sigmoid(0.0) = 0.5 -> k = 8
    learner = MaskLearner(adapter, config)

    # Check params initialization
    assert len(learner.mask_parameters()) == 1
    assert len(learner.beta_parameters()) == 1
    assert learner.masks["0"].shape[0] == 16
    assert torch.all(learner.masks["0"] == 1.0)
    assert learner.betas["0"].item() == 0.0

    # Register hooks
    handles = learner.install_hooks()
    assert len(handles) == 1

    # Run forward pass through the model and verify scaling
    # x shape [B, N, d]
    x = torch.randn(2, 5, 8)
    out1 = adapter(x)

    # Half of the channels are masked out (since k = 8 of 16)
    # We expect outputs to be different from unmasked output
    # Let's verify by manually changing a beta to a large negative number (k -> 0)
    learner.betas["0"].data.fill_(-10.0)
    out_masked_all = adapter(x)

    # If k=0, the outputs should be independent of features because MLP returns zero
    # Let's verify hook removal
    learner.remove_hooks()
    out_unmasked = adapter(x)

    # After hook removal, output must differ from the masked output
    assert not torch.allclose(out_masked_all, out_unmasked)


def test_apply_head_focus() -> None:
    """Test in-place classifier weight/bias mutation in apply_head_focus."""
    model = MockVitModel(embed_dim=8, hidden_dim=16, num_classes=10)
    adapter = MockVitAdapter(model)

    sub_task = SubTask(name="test_s1", class_ids=(2, 5), size=2)

    # Copy original parameters for comparison
    orig_weight = model.classifier.weight.clone()
    orig_bias = model.classifier.bias.clone()

    apply_head_focus(adapter, sub_task, non_target_bias=-100.0)

    # Target class weights and biases must be unmodified
    assert torch.equal(model.classifier.weight[2], orig_weight[2])
    assert torch.equal(model.classifier.weight[5], orig_weight[5])
    assert torch.equal(model.classifier.bias[2], orig_bias[2])
    assert torch.equal(model.classifier.bias[5], orig_bias[5])

    # Non-target weights must be zero
    for idx in range(10):
        if idx not in (2, 5):
            assert torch.all(model.classifier.weight[idx] == 0.0)
            assert model.classifier.bias[idx].item() == -100.0

    # Check out-of-bounds error
    invalid_sub_task = SubTask(name="invalid", class_ids=(12,), size=1)
    with pytest.raises(ValueError, match="out of bounds"):
        apply_head_focus(adapter, invalid_sub_task)


def test_skp_trainer_loop(tmp_path: Path) -> None:
    """Test the complete training step, checkpointing, and cache functionality."""
    model = MockVitModel(embed_dim=8, hidden_dim=16, num_classes=10)
    adapter = MockVitAdapter(model)
    config = SKPConfig(steps=5, eval_every=2, beta_init=0.0)
    learner = MaskLearner(adapter, config)

    # Create dummy dataloader
    images = torch.randn(10, 5, 8)
    labels = torch.randint(0, 10, (10,))
    dataset = TensorDataset(images, labels)
    dataloader = DataLoader(dataset, batch_size=1)

    plan = ResolvedHardwarePlan(
        amp_dtype=None,
        gradient_checkpointing=False,
        calibration_chunk_size=1,
        device=torch.device("cpu"),
    )

    cache = MockCacheBackend()

    trainer = SkpTrainer(
        adapter=adapter,
        mask_learner=learner,
        dataloader=dataloader,
        config=config,
        hardware_plan=plan,
        cache=cache,
        run_dir=tmp_path,
    )

    # 1. Run trainer (should execute training loop)
    result = trainer.run()
    assert isinstance(result, AnchorModelResult)
    assert len(result.training_loss_curve) == 5
    assert len(result.binarized_masks) == 1
    assert result.binarized_masks[0].shape[0] == 16

    # Verify check points are written (since steps=5 and eval_every=2, steps 2 and 4 should write checkpoints)
    checkpoint_dir = tmp_path / "skp_checkpoints"
    assert checkpoint_dir.exists()
    assert (checkpoint_dir / "step_2.pt").exists()
    assert (checkpoint_dir / "step_4.pt").exists()

    # 2. Test cache hit
    # Creating a new trainer with same cache should immediately return cached result
    new_learner = MaskLearner(adapter, config)
    new_trainer = SkpTrainer(
        adapter=adapter,
        mask_learner=new_learner,
        dataloader=dataloader,
        config=config,
        hardware_plan=plan,
        cache=cache,
        run_dir=tmp_path / "new_run",
    )
    cached_result = new_trainer.run()
    assert cache.get_calls > 1
    assert len(cached_result.training_loss_curve) == 5


def test_skp_cache_key_scoped_by_seed(tmp_path: Path) -> None:
    """Different experiment seeds must not share SKP cache entries."""
    model = MockVitModel(embed_dim=8, hidden_dim=16, num_classes=10)
    adapter = MockVitAdapter(model)
    config = SKPConfig(steps=3, eval_every=10, beta_init=0.0)
    images = torch.randn(10, 5, 8)
    labels = torch.randint(0, 10, (10,))
    dataloader = DataLoader(TensorDataset(images, labels), batch_size=1)
    plan = ResolvedHardwarePlan(
        amp_dtype=None,
        gradient_checkpointing=False,
        calibration_chunk_size=1,
        device=torch.device("cpu"),
    )
    cache = MockCacheBackend()

    for seed in (1, 2):
        learner = MaskLearner(adapter, config)
        trainer = SkpTrainer(
            adapter=adapter,
            mask_learner=learner,
            dataloader=dataloader,
            config=config,
            hardware_plan=plan,
            cache=cache,
            run_dir=tmp_path / f"seed_{seed}",
            cache_context={"seed": seed, "sub_task": "T1-10", "checkpoint": None},
        )
        trainer.run()

    assert cache.put_calls == 2


def test_skp_trainer_divergence() -> None:
    """Test that trainer halts and raises TrainingDivergenceError on NaN/Inf loss."""
    model = MockVitModel(embed_dim=8, hidden_dim=16, num_classes=10)
    adapter = MockVitAdapter(model)

    # Forces outputs to be NaN so loss will be NaN
    class BadModel(MockVitModel):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return torch.tensor([[float("nan")] * 10], device=x.device)

    bad_adapter = MockVitAdapter(BadModel())
    config = SKPConfig(steps=5, eval_every=5)
    learner = MaskLearner(bad_adapter, config)

    images = torch.randn(5, 5, 8)
    labels = torch.randint(0, 10, (5,))
    dataloader = DataLoader(TensorDataset(images, labels), batch_size=1)

    plan = ResolvedHardwarePlan(
        amp_dtype=None,
        gradient_checkpointing=False,
        calibration_chunk_size=1,
        device=torch.device("cpu"),
    )

    trainer = SkpTrainer(
        adapter=bad_adapter,
        mask_learner=learner,
        dataloader=dataloader,
        config=config,
        hardware_plan=plan,
    )

    with pytest.raises(TrainingDivergenceError, match="diverged"):
        trainer.run()


def test_skp_trainer_oom() -> None:
    """Test trainer raises HardwareBudgetExceededError on CUDA OOM."""
    model = MockVitModel(embed_dim=8, hidden_dim=16, num_classes=10)
    adapter = MockVitAdapter(model)

    # Force model forward pass to raise CUDA Out of Memory error
    class OomModel(MockVitModel):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            raise RuntimeError("CUDA out of memory. Tried to allocate...")

    oom_adapter = MockVitAdapter(OomModel())
    config = SKPConfig(steps=5, eval_every=5)
    learner = MaskLearner(oom_adapter, config)

    images = torch.randn(5, 5, 8)
    labels = torch.randint(0, 10, (5,))
    dataloader = DataLoader(TensorDataset(images, labels), batch_size=1)

    plan = ResolvedHardwarePlan(
        amp_dtype=None,
        gradient_checkpointing=False,
        calibration_chunk_size=1,
        device=torch.device("cpu"),
    )

    trainer = SkpTrainer(
        adapter=oom_adapter,
        mask_learner=learner,
        dataloader=dataloader,
        config=config,
        hardware_plan=plan,
    )

    with pytest.raises(HardwareBudgetExceededError, match="CUDA Out of Memory"):
        trainer.run()

"""Unit tests for the evaluation (eval) module."""

from __future__ import annotations

from typing import Any, Sequence
import pytest
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from nuwa.core.interfaces import BlockView, ClassifierView, VitAdapter
from nuwa.eval import EvalResult, Evaluator


class DummyModel(nn.Module):
    """Mock neural network model that always predicts class 0."""

    def __init__(self, num_classes: int = 1000) -> None:
        super().__init__()
        # Mock parameter to define device and satisfy next(parameters()).device
        self.param = nn.Parameter(torch.zeros(1))
        self.num_classes = num_classes

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B = x.shape[0]
        # Always output highest score at index 0
        logits = torch.zeros(B, self.num_classes, device=x.device)
        logits[:, 0] = 10.0
        return logits


class DummyAdapter(VitAdapter):
    """Mock VitAdapter wrapping the dummy model."""

    def __init__(self, model: nn.Module) -> None:
        self.model = model

    @property
    def name(self) -> str:
        return "dummy_model"

    def embed_dim(self) -> int:
        return 192

    def num_patches(self) -> int:
        return 197

    def gflops(self) -> float:
        return 1.23

    def _blocks_impl(self) -> Sequence[BlockView]:
        return []

    def _head_impl(self) -> ClassifierView:
        return ClassifierView(
            weight=torch.zeros(1000, 192),
            bias=torch.zeros(1000),
        )


def test_evaluator_synthetic_accuracy() -> None:
    """Test top-1 accuracy computation on a synthetic 3/10 label dataset."""
    model = DummyModel(num_classes=10)
    adapter = DummyAdapter(model)
    evaluator = Evaluator(adapter)

    # 3 out of 10 labels are 0. Predictions will always be class 0.
    # Expected accuracy should be exactly 0.3
    labels = torch.tensor([0, 0, 0, 1, 2, 3, 4, 5, 6, 7], dtype=torch.long)
    features = torch.randn(10, 3, 224, 224)
    dataset = TensorDataset(features, labels)
    dataloader = DataLoader(dataset, batch_size=4)

    res = evaluator.evaluate(dataloader)

    assert isinstance(res, EvalResult)
    assert abs(res.top1_accuracy - 0.3) < 1e-6
    assert res.gflops == 1.23
    assert res.num_samples == 10


def test_evaluator_label_no_remap() -> None:
    """Test that evaluator compares predictions against original labels (no remapping)."""
    # Create a model that always predicts class 105
    class ModelAlways105(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.param = nn.Parameter(torch.zeros(1))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            B = x.shape[0]
            logits = torch.zeros(B, 1000, device=x.device)
            logits[:, 105] = 10.0
            return logits

    model = ModelAlways105()
    adapter = DummyAdapter(model)
    evaluator = Evaluator(adapter)

    # Dataloader uses original ImageNet label 105
    # If it was remapped to 0, it would fail to match the prediction 105
    labels = torch.tensor([105, 105, 999], dtype=torch.long)
    features = torch.randn(3, 3, 224, 224)
    dataset = TensorDataset(features, labels)
    dataloader = DataLoader(dataset, batch_size=2)

    res = evaluator.evaluate(dataloader)

    # 2 out of 3 match label 105. Accuracy = 2/3 = 0.6666...
    assert abs(res.top1_accuracy - 2.0 / 3.0) < 1e-6
    assert res.num_samples == 3


def test_evaluator_subtask_masking(tmp_path: Path) -> None:
    """Verify that Evaluator masks non-target class logits when a sub-task is configured."""
    # Create a subtask file specifying classes 2 and 5
    sub_task_dir = tmp_path / "sub_tasks"
    sub_task_dir.mkdir()
    (sub_task_dir / "T1-2.txt").write_text("2,5", encoding="utf-8")

    # Create model that always predicts class 7 (unselected class)
    class ModelAlways7(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.param = nn.Parameter(torch.zeros(1))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            B = x.shape[0]
            logits = torch.zeros(B, 10, device=x.device)
            logits[:, 7] = 10.0   # unselected class
            logits[:, 2] = 2.0    # selected class
            return logits

    model = ModelAlways7()
    adapter = DummyAdapter(model)

    # DatasetConfig mock
    class DummyDatasetConfig:
        def __init__(self, sub_task: str, sub_task_file: str) -> None:
            self.sub_task = sub_task
            self.sub_task_file = sub_task_file

    config = DummyDatasetConfig("T1-2", str(sub_task_dir))
    evaluator = Evaluator(adapter, config)

    # Dataloader with label 2 (selected)
    labels = torch.tensor([2], dtype=torch.long)
    features = torch.randn(1, 3, 224, 224)
    dataset = TensorDataset(features, labels)
    dataloader = DataLoader(dataset, batch_size=1)

    res = evaluator.evaluate(dataloader)
    
    # Without masking, model predicts 7, so accuracy is 0.
    # With masking, logit at 7 is set to -1e9, so prediction shifts to 2 (selected class), matching the label, accuracy = 1.
    assert abs(res.top1_accuracy - 1.0) < 1e-6
    assert res.num_samples == 1

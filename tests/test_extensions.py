"""Unit tests for the NuWa extensions module."""

from __future__ import annotations

import sys
from unittest.mock import MagicMock, patch

import pytest
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from nuwa.core.config import OFPConfig
from nuwa.core.interfaces import ResolvedHardwarePlan
from nuwa.extensions import register_extensions
from nuwa.models.timm_adapter import TimmVitAdapter
from nuwa.registry import EXTENSION_REGISTRY, MLP_TARGET_REGISTRY, PIPELINE_STAGE_REGISTRY, SAMPLING_REGISTRY


def test_extensions_gated_import_and_registration() -> None:
    """Test gated import behavior and registration side effects using sys.modules check."""
    # Ensure modules are not in sys.modules to test clean import behavior
    submodules = [
        "nuwa.extensions.calibration_diversity",
        "nuwa.extensions.adaptive_block_pruning",
        "nuwa.extensions.post_ofp_lora_finetune",
    ]
    for s in submodules:
        sys.modules.pop(s, None)

    # 1. Test opt-out: register_extensions with empty list must not load anything
    register_extensions([])
    for s in submodules:
        assert s not in sys.modules

    # 2. Test registration: register_extensions with enabled keys should import them
    register_extensions(["activation_diverse", "adaptive", "post_ofp_lora_finetune"])
    for s in submodules:
        assert s in sys.modules

    # Check registries
    assert SAMPLING_REGISTRY.get("activation_diverse") is not None
    assert MLP_TARGET_REGISTRY.get("adaptive") is not None
    assert PIPELINE_STAGE_REGISTRY.get("post_ofp_lora_finetune") is not None


def test_activation_diverse_sampling() -> None:
    """Test ActivationDiverseSampling farthest-point selection and fallback logic."""
    from nuwa.extensions.calibration_diversity import ActivationDiverseSampling

    adapter = TimmVitAdapter.load("deit_tiny_patch16_224", pretrained=False)

    # Create dummy dataset: 10 samples
    dummy_images = torch.randn(10, 3, 224, 224)
    dummy_labels = torch.zeros(10, dtype=torch.long)
    dataset = TensorDataset(dummy_images, dummy_labels)

    sampler = ActivationDiverseSampling(adapter)

    # 1. Normal execution: select 4 diverse samples
    selected = sampler(dataset, k=4, seed=42)
    assert len(selected) == 4
    assert len(set(selected)) == 4
    assert all(0 <= idx < 10 for idx in selected)

    # 2. Fallback execution: dataset too small -> raises ValueError when random sampler is called
    with pytest.raises(ValueError):
        sampler(dataset, k=15, seed=42)


def test_adaptive_block_planner() -> None:
    """Test AdaptiveBlockPlanner proportional target allocation."""
    from nuwa.extensions.adaptive_block_pruning import AdaptiveBlockPlanner

    adapter = TimmVitAdapter.load("deit_tiny_patch16_224", pretrained=False)

    # 12 blocks, base hidden dim = 192 * 4 = 768
    planner = AdaptiveBlockPlanner()
    config = MagicMock()
    config.align_to = 8
    config.experiment.pruning_rate = 0.40  # budget Alpha = 40%

    # High sensitivity on block 0, low on others
    sensitivity = [10.0] + [1.0] * 11

    planned = planner(adapter, config, sensitivity=sensitivity)

    assert len(planned) == 12
    # Block 0 should receive significantly more neuron capacity than others
    assert planned[0] > planned[1]
    assert all(dim % 8 == 0 for dim in planned)


def test_lora_finetune_stage_contradiction_and_training() -> None:
    """Test LoraFinetuneStage config validation and backpropagation execution."""
    from nuwa.extensions.post_ofp_lora_finetune import ExtensionConfigError, LoraFinetuneStage

    stage = LoraFinetuneStage()

    # 1. Contradiction test: retrain=False must raise ExtensionConfigError
    ctx_invalid = MagicMock()
    ctx_invalid.config.experiment.retrain = False
    state = MagicMock()

    with pytest.raises(ExtensionConfigError):
        stage.run(ctx_invalid, state)

    # 2. Functional test: retrain=True should modify layers, train, and merge back
    adapter = TimmVitAdapter.load("deit_tiny_patch16_224", pretrained=False)

    # Create tiny training dataloader
    dummy_images = torch.randn(4, 3, 224, 224)
    dummy_labels = torch.zeros(4, dtype=torch.long)
    dataset = TensorDataset(dummy_images, dummy_labels)
    dataloader = DataLoader(dataset, batch_size=2)

    ctx_valid = MagicMock()
    ctx_valid.config.experiment.retrain = True
    # Setup lora config dict or mock
    ctx_valid.config.extensions.lora.rank = 4
    ctx_valid.config.extensions.lora.lr = 1e-3
    ctx_valid.config.extensions.lora.steps = 2
    ctx_valid.dataloader = dataloader

    state_valid = MagicMock()
    state_valid.v_e = adapter
    state_valid.dataloader = None
    state_valid.metrics = {}

    res_state = stage.run(ctx_valid, state_valid)

    # Verify updated adapter is saved back in state
    assert res_state.v_e is not None
    # Verify metrics log recorded losses
    assert "lora_finetune" in res_state.metrics
    assert len(res_state.metrics["lora_finetune"]["losses"]) == 2

"""Unit tests for NuWa Vision Transformer model adapters."""

from __future__ import annotations

import pytest
import torch

from nuwa.models.timm_adapter import TimmVitAdapter
from nuwa.registry import MODEL_REGISTRY


def test_model_registration() -> None:
    """Verify that all required backbone models are registered in MODEL_REGISTRY."""
    registered = MODEL_REGISTRY.list()
    assert "deit_base_patch16_224" in registered
    assert "deit_small_patch16_224" in registered
    assert "deit_tiny_patch16_224" in registered
    assert "vit_large_patch16_224" in registered


def test_timm_adapter_views_and_splits() -> None:
    """Verify that TimmVitAdapter constructs zero-copy views for QKV projections."""
    # Load model without pretrained weights to speed up test execution
    adapter = TimmVitAdapter.load("deit_tiny_patch16_224", pretrained=False)
    assert adapter.embed_dim() == 192
    assert adapter.num_patches() == 197  # 196 patches + 1 CLS token

    blocks = adapter.blocks()
    assert len(blocks) == 12

    # Check first block MHA views
    block_view = blocks[0]
    mha = block_view.mha
    mlp = block_view.mlp

    # Get underlying module
    underlying_block = adapter.model.blocks[0]

    # Verify attention splits share storage (zero-copy views)
    qkv_weight = underlying_block.attn.qkv.weight
    assert mha.w_q.untyped_storage().data_ptr() == qkv_weight.untyped_storage().data_ptr()
    assert mha.w_k.untyped_storage().data_ptr() == qkv_weight.untyped_storage().data_ptr()
    assert mha.w_v.untyped_storage().data_ptr() == qkv_weight.untyped_storage().data_ptr()

    # Reconstruct the original weight from views
    reconstructed_weight = torch.cat([mha.w_q, mha.w_k, mha.w_v], dim=0)
    assert torch.equal(reconstructed_weight, qkv_weight)

    # Verify MLP mappings
    assert mlp.w_1.untyped_storage().data_ptr() == underlying_block.mlp.fc1.weight.untyped_storage().data_ptr()
    assert mlp.w_2.untyped_storage().data_ptr() == underlying_block.mlp.fc2.weight.untyped_storage().data_ptr()


def test_deit_base_gflops() -> None:
    """Verify that unpruned DeiT-Base GFLOPs count matches the 17.57 GFLOPs target."""
    adapter = TimmVitAdapter.load("deit_base_patch16_224", pretrained=False)
    gflops_val = adapter.gflops()

    # Target: 17.57 GFLOPs (with +/- 1% tolerance)
    assert abs(gflops_val - 17.57) < (17.57 * 0.01)


def test_adapter_clone_preserves_architecture() -> None:
    """Deep-cloning an adapter must preserve pruned block dimensions."""
    adapter = TimmVitAdapter.load("deit_tiny_patch16_224", pretrained=False)
    original_hidden = adapter.model.blocks[0].mlp.fc1.out_features

    # Simulate SKP structural MLP pruning on block 0.
    block = adapter.model.blocks[0]
    keep = original_hidden // 2
    block.mlp.fc1 = torch.nn.Linear(adapter.embed_dim(), keep)
    block.mlp.fc2 = torch.nn.Linear(keep, adapter.embed_dim())

    cloned = adapter.clone()
    assert cloned.model.blocks[0].mlp.fc1.out_features == keep
    assert cloned is not adapter
    assert cloned.model is not adapter.model

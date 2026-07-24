"""Unit conformance tests for NuWa Vision Transformer model adapters."""

from __future__ import annotations

import pytest
import torch
from typing import runtime_checkable
from nuwa.core.interfaces import VitAdapter, BlockView, MhaView, MlpView, ClassifierView
from nuwa.registry import MODEL_REGISTRY


def test_timm_adapter_conformance() -> None:
    """Verify that all registered adapters in MODEL_REGISTRY conform to VitAdapter."""
    for model_name in MODEL_REGISTRY.list():
        # Load the model via the registry-registered factory function
        load_fn = MODEL_REGISTRY.get(model_name)
        adapter = load_fn(pretrained=False, checkpoint=None, device="cpu")
        
        # Conformance check using isinstance (now enabled by @runtime_checkable)
        assert isinstance(adapter, VitAdapter)
        
        # General properties
        assert isinstance(adapter.name, str)
        assert adapter.embed_dim() > 0
        assert adapter.num_patches() > 0
        
        # Verify block views properties
        blocks = adapter.blocks()
        assert len(blocks) > 0
        
        for block in blocks:
            assert isinstance(block.index, int)
            assert isinstance(block.mha, MhaView)
            assert isinstance(block.mlp, MlpView)
            
            # Check MHA tensors
            mha = block.mha
            assert mha.w_q is not None
            assert mha.w_k is not None
            assert mha.w_v is not None
            assert mha.w_o is not None
            
            # Verify they all have matching dtype and device
            device = mha.w_q.device
            dtype = mha.w_q.dtype
            
            for t in [mha.w_q, mha.w_k, mha.w_v, mha.w_o]:
                assert t.device == device
                assert t.dtype == dtype
                
            if mha.b_q is not None:
                assert mha.b_q.device == device
                assert mha.b_q.dtype == dtype
            if mha.b_k is not None:
                assert mha.b_k.device == device
                assert mha.b_k.dtype == dtype
            if mha.b_v is not None:
                assert mha.b_v.device == device
                assert mha.b_v.dtype == dtype
            if mha.b_o is not None:
                assert mha.b_o.device == device
                assert mha.b_o.dtype == dtype
                
            # Check MLP tensors
            mlp = block.mlp
            assert mlp.w_1 is not None
            assert mlp.w_2 is not None
            assert mlp.w_1.device == device
            assert mlp.w_1.dtype == dtype
            assert mlp.w_2.device == device
            assert mlp.w_2.dtype == dtype
            if mlp.b_1 is not None:
                assert mlp.b_1.device == device
                assert mlp.b_1.dtype == dtype
            if mlp.b_2 is not None:
                assert mlp.b_2.device == device
                assert mlp.b_2.dtype == dtype
                
            assert isinstance(mlp.hidden_dim, int)
            assert mlp.activation is not None
            
        # Check Classifier Head tensors
        head = adapter.head()
        assert isinstance(head, ClassifierView)
        assert head.weight is not None
        assert head.weight.device == device
        assert head.weight.dtype == dtype
        if head.bias is not None:
            assert head.bias.device == device
            assert head.bias.dtype == dtype

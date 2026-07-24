"""Timm backbone adapter wrapping timm Vision Transformer models."""

from __future__ import annotations

from typing import Any, Sequence

import timm
import torch
import torch.nn as nn

from nuwa.core.interfaces import (
    AdapterCompatibilityError,
    BlockView,
    ClassifierView,
    MhaView,
    MlpView,
)
from nuwa.models.adapter import BaseVitAdapter


class TimmVitAdapter(BaseVitAdapter):
    """Adapter wrapping timm Vision Transformer and DeiT backbones."""

    def __init__(self, model: nn.Module, name: str) -> None:
        """Initialize the timm adapter.

        Args:
            model: The underlying timm Vision Transformer model.
            name: Model name.
        """
        super().__init__(model)
        self._name = name

    @property
    def name(self) -> str:
        """Name of the backbone model.

        Returns:
            Name of the model.
        """
        return self._name

    def embed_dim(self) -> int:
        """Retrieve the embedding dimension size.

        Returns:
            Embedding dimension size.
        """
        if not hasattr(self.model, "embed_dim"):
            raise AdapterCompatibilityError(
                f"Model '{self._name}' is missing 'embed_dim' attribute."
            )
        return self.model.embed_dim

    def num_patches(self) -> int:
        """Retrieve total number of tokens (patches + prefix tokens like CLS).

        Returns:
            Total token count.
        """
        if not hasattr(self.model, "patch_embed") or not hasattr(self.model.patch_embed, "num_patches"):
            raise AdapterCompatibilityError(
                f"Model '{self._name}' is missing patch embedding token details."
            )
        prefix_tokens = getattr(self.model, "num_prefix_tokens", 0)
        return self.model.patch_embed.num_patches + prefix_tokens

    @staticmethod
    def load(
        name: str,
        pretrained: bool = True,
        checkpoint: str | None = None,
        device: str | torch.device = "cpu",
    ) -> TimmVitAdapter:
        """Factory method to load a timm model and wrap it in the adapter.

        Args:
            name: Model name (e.g. 'deit_base_patch16_224').
            pretrained: Whether to load ImageNet-1K pretrained weights.
            checkpoint: Optional path to local weights checkpoint.
            device: Target execution device.

        Returns:
            Wrapped TimmVitAdapter.
        """
        try:
            model = timm.create_model(name, pretrained=pretrained)
        except Exception as e:
            raise AdapterCompatibilityError(
                f"Failed loading model '{name}' from timm registry: {e}"
            ) from e

        if checkpoint is not None:
            checkpoint_path = Path(checkpoint)
            if not checkpoint_path.exists():
                raise FileNotFoundError(f"Checkpoint path not found: {checkpoint_path}")
            state_dict = torch.load(checkpoint_path, map_location="cpu")
            if "state_dict" in state_dict:
                state_dict = state_dict["state_dict"]
            model.load_state_dict(state_dict)

        model = model.to(device)
        return TimmVitAdapter(model, name)

    def _blocks_impl(self) -> Sequence[BlockView]:
        """Expose BlockView objects for all blocks."""
        if not hasattr(self.model, "blocks") or not isinstance(self.model.blocks, nn.Sequential):
            raise AdapterCompatibilityError(
                f"Underlying model '{self._name}' lacks sequential 'blocks' attribute."
            )

        views = []
        for idx, block in enumerate(self.model.blocks):
            mha_view = self._mha_impl(block)
            mlp_view = self._mlp_impl(block)
            views.append(BlockView(index=idx, mha=mha_view, mlp=mlp_view))
        return views

    def _mha_impl(self, block: Any) -> MhaView:
        """Expose MHA view for a transformer block."""
        if not hasattr(block, "attn"):
            raise AdapterCompatibilityError(
                f"Block is missing expected 'attn' submodule. Block attributes: {dir(block)}"
            )
        attn = block.attn
        
        is_pruned_attn = hasattr(attn, "q_proj")
        
        if not is_pruned_attn:
            if not hasattr(attn, "qkv") or not isinstance(attn.qkv, nn.Linear):
                raise AdapterCompatibilityError(
                    f"Block attention module is missing linear 'qkv'. Attn attributes: {dir(attn)}"
                )
        else:
            if not hasattr(attn, "q_proj") or not isinstance(attn.q_proj, nn.Linear):
                raise AdapterCompatibilityError(
                    f"Pruned attention module is missing linear 'q_proj'. Attn attributes: {dir(attn)}"
                )

        if not hasattr(attn, "proj") or not isinstance(attn.proj, nn.Linear):
            raise AdapterCompatibilityError(
                f"Block attention module is missing linear 'proj'. Attn attributes: {dir(attn)}"
            )
        if not hasattr(attn, "num_heads"):
            raise AdapterCompatibilityError(
                f"Block attention module is missing 'num_heads'. Attn attributes: {dir(attn)}"
            )

        d = self.embed_dim()
        num_heads = attn.num_heads

        if not is_pruned_attn:
            # Split fused QKV weights/biases into views using torch.split
            w_q, w_k, w_v = torch.split(attn.qkv.weight, d, dim=0)
            if attn.qkv.bias is not None:
                b_q, b_k, b_v = torch.split(attn.qkv.bias, d, dim=0)
            else:
                b_q, b_k, b_v = None, None, None
            head_dim = d // num_heads
        else:
            w_q = attn.q_proj.weight
            b_q = attn.q_proj.bias
            w_k = attn.k_proj.weight
            b_k = attn.k_proj.bias
            w_v = attn.v_proj.weight
            b_v = attn.v_proj.bias
            head_dim = w_q.shape[0] // num_heads

        w_o = attn.proj.weight
        b_o = attn.proj.bias

        return MhaView(
            w_q=w_q,
            w_k=w_k,
            w_v=w_v,
            w_o=w_o,
            b_q=b_q,
            b_k=b_k,
            b_v=b_v,
            b_o=b_o,
            num_heads=num_heads,
            head_dim=head_dim,
        )

    def _mlp_impl(self, block: Any) -> MlpView:
        """Expose MLP view for a transformer block."""
        if not hasattr(block, "mlp"):
            raise AdapterCompatibilityError(
                f"Block is missing expected 'mlp' submodule. Block attributes: {dir(block)}"
            )
        mlp = block.mlp
        if not hasattr(mlp, "fc1") or not isinstance(mlp.fc1, nn.Linear):
            raise AdapterCompatibilityError(
                f"Block MLP module is missing linear 'fc1'. MLP attributes: {dir(mlp)}"
            )
        if not hasattr(mlp, "fc2") or not isinstance(mlp.fc2, nn.Linear):
            raise AdapterCompatibilityError(
                f"Block MLP module is missing linear 'fc2'. MLP attributes: {dir(mlp)}"
            )
        if not hasattr(mlp, "act"):
            raise AdapterCompatibilityError(
                f"Block MLP module is missing activation module 'act'. MLP attributes: {dir(mlp)}"
            )

        w_1 = mlp.fc1.weight
        b_1 = mlp.fc1.bias
        w_2 = mlp.fc2.weight
        b_2 = mlp.fc2.bias
        activation = mlp.act
        hidden_dim = mlp.fc1.out_features

        return MlpView(
            w_1=w_1,
            w_2=w_2,
            b_1=b_1,
            b_2=b_2,
            activation=activation,
            hidden_dim=hidden_dim,
        )

    def _head_impl(self) -> ClassifierView:
        """Expose classifier head view for the model."""
        if not hasattr(self.model, "head") or not isinstance(self.model.head, nn.Linear):
            raise AdapterCompatibilityError(
                f"Model '{self._name}' is missing linear classifier 'head'."
            )
        return ClassifierView(
            weight=self.model.head.weight,
            bias=self.model.head.bias,
        )


# Import Path at the bottom to avoid top-level path dependency
from pathlib import Path

"""Executor for physically modifying weight shapes and assembling pruned architectures."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import torch
import torch.nn as nn

from nuwa.core.config import OFPConfig
from nuwa.core.interfaces import VitAdapter
from nuwa.ofp.svd_engine import PrunedMhaResult


@dataclass(frozen=True)
class MlpPruneResult:
    """Dataclass holding pruned MLP neuron indices and reconstructed W2 weight."""

    retained_indices: torch.Tensor
    w2_prime: torch.Tensor


class PrunedAttention(nn.Module):
    """Multi-Head Attention layer with varying pruned head dimensions."""

    def __init__(
        self,
        q_proj: nn.Linear,
        k_proj: nn.Linear,
        v_proj: nn.Linear,
        out_proj: nn.Linear,
        num_heads: int,
        head_dim_qk: list[int] | int,
        head_dim_vo: list[int] | int,
    ) -> None:
        """Initialize the pruned attention layer.

        Args:
            q_proj: Pruned Query linear layer.
            k_proj: Pruned Key linear layer.
            v_proj: Pruned Value linear layer.
            out_proj: Pruned Output projection linear layer.
            num_heads: Number of attention heads.
            head_dim_qk: List of projection sizes per Q/K head.
            head_dim_vo: List of projection sizes per V/O head.
        """
        super().__init__()
        self.q_proj = q_proj
        self.k_proj = k_proj
        self.v_proj = v_proj
        self.proj = out_proj
        self.num_heads = num_heads

        # Normalize projection dims to list-per-head format
        self.head_dim_qk = (
            [head_dim_qk] * num_heads if isinstance(head_dim_qk, int) else head_dim_qk
        )
        self.head_dim_vo = (
            [head_dim_vo] * num_heads if isinstance(head_dim_vo, int) else head_dim_vo
        )

    def forward(self, x: torch.Tensor, *args: Any, **kwargs: Any) -> torch.Tensor:
        """Run structural head-varying attention.

        Args:
            x: Input token activations of shape [B, N, C].
            *args: Additional positional arguments.
            **kwargs: Additional keyword arguments.

        Returns:
            Output activations of shape [B, N, C].
        """
        B, N, C = x.shape

        # 1. Project Q, K, V
        q = self.q_proj(x)  # [B, N, sum(head_dim_qk)]
        k = self.k_proj(x)  # [B, N, sum(head_dim_qk)]
        v = self.v_proj(x)  # [B, N, sum(head_dim_vo)]

        # 2. Split outputs into individual head slices
        q_heads = torch.split(q, self.head_dim_qk, dim=-1)
        k_heads = torch.split(k, self.head_dim_qk, dim=-1)
        v_heads = torch.split(v, self.head_dim_vo, dim=-1)

        out_heads = []
        for h in range(self.num_heads):
            qh = q_heads[h]
            kh = k_heads[h]
            vh = v_heads[h]

            # Compute attention score: QK^T / sqrt(qk_head_dim)
            scale = qh.shape[-1] ** -0.5
            attn = (qh @ kh.transpose(-2, -1)) * scale
            attn = attn.softmax(dim=-1)

            # Compute head output (A V)
            out_h = attn @ vh
            out_heads.append(out_h)

        # 3. Concatenate outputs across heads
        out = torch.cat(out_heads, dim=-1)  # [B, N, sum(head_dim_vo)]

        # 4. Final output projection
        x = self.proj(out)
        return x


class PruningExecutor:
    """Orchestrates structural replacements of weights/submodules to form V_E."""

    def __init__(self, config: OFPConfig) -> None:
        """Initialize the executor.

        Args:
            config: OFP config block.
        """
        self.config = config

    def execute(
        self,
        adapter: VitAdapter,
        mha_results: dict[int, PrunedMhaResult],
        mlp_plan: dict[int, MlpPruneResult],
    ) -> VitAdapter:
        """Apply SVD and MLP pruning results to the model, replacing weight parameters.

        Args:
            adapter: Model adapter instance.
            mha_results: Pruned MHA weights per block.
            mlp_plan: Pruned MLP weights and indices per block.

        Returns:
            VitAdapter: The updated model adapter containing the pruned model.
        """
        model = adapter.model
        d = adapter.embed_dim()

        # Target assembly device (CPU by default to avoid VRAM spikes)
        assemble_device = getattr(self.config, "assemble_on", "cpu")
        original_device = next(model.parameters()).device

        # Temporarily move model to assembly device
        model = model.to(assemble_device)

        # Iterate and reconstruct blocks
        from tqdm import tqdm
        blocks = list(adapter.blocks())
        pbar = tqdm(enumerate(blocks), total=len(blocks), desc="[OFP] Reconstructing modules")
        for block_idx, block in pbar:
            pbar.set_description(f"[OFP] Assembling block {block_idx + 1}/{len(blocks)}")
            underlying_block = model.blocks[block_idx]

            # 1. Structural Attention Pruning (MHA)
            if block_idx in mha_results:
                mha_res = mha_results[block_idx]

                # Create new Linear layers with pruned dimension shapes
                q_proj = nn.Linear(d, mha_res.new_qk_dim, bias=(mha_res.b_q is not None))
                q_proj.weight.data.copy_(mha_res.w_q.to(assemble_device))
                if mha_res.b_q is not None:
                    q_proj.bias.data.copy_(mha_res.b_q.to(assemble_device))

                k_proj = nn.Linear(d, mha_res.new_qk_dim, bias=(mha_res.b_k is not None))
                k_proj.weight.data.copy_(mha_res.w_k.to(assemble_device))
                if mha_res.b_k is not None:
                    k_proj.bias.data.copy_(mha_res.b_k.to(assemble_device))

                v_proj = nn.Linear(d, mha_res.new_vo_dim, bias=(mha_res.b_v is not None))
                v_proj.weight.data.copy_(mha_res.w_v.to(assemble_device))
                if mha_res.b_v is not None:
                    v_proj.bias.data.copy_(mha_res.b_v.to(assemble_device))

                proj = nn.Linear(mha_res.new_vo_dim, d, bias=(mha_res.b_o is not None))
                proj.weight.data.copy_(mha_res.w_o.to(assemble_device))
                if mha_res.b_o is not None:
                    proj.bias.data.copy_(mha_res.b_o.to(assemble_device))

                # Retrieve head dimension layouts for splitter
                num_heads = block.mha.num_heads

                # Retrieve exact dimensions per head from SVD result
                head_qk_dims = mha_res.head_qk_dims
                head_vo_dims = mha_res.head_vo_dims

                pruned_attn = PrunedAttention(
                    q_proj=q_proj,
                    k_proj=k_proj,
                    v_proj=v_proj,
                    out_proj=proj,
                    num_heads=num_heads,
                    head_dim_qk=head_qk_dims,
                    head_dim_vo=head_vo_dims,
                )
                underlying_block.attn = pruned_attn

            # 2. Structural MLP Pruning
            if block_idx in mlp_plan:
                mlp_res = mlp_plan[block_idx]
                retained = mlp_res.retained_indices.to(assemble_device)
                w2_prime = mlp_res.w2_prime.to(assemble_device)

                fc1 = underlying_block.mlp.fc1
                fc2 = underlying_block.mlp.fc2

                # Create pruned MLP Linear projections
                new_fc1 = nn.Linear(d, len(retained), bias=(fc1.bias is not None))
                new_fc1.weight.data.copy_(fc1.weight.data[retained, :])
                if fc1.bias is not None:
                    new_fc1.bias.data.copy_(fc1.bias.data[retained])

                new_fc2 = nn.Linear(len(retained), d, bias=(fc2.bias is not None))
                new_fc2.weight.data.copy_(w2_prime)
                if fc2.bias is not None:
                    new_fc2.bias.data.copy_(fc2.bias.data)

                # Swap module references
                underlying_block.mlp.fc1 = new_fc1
                underlying_block.mlp.fc2 = new_fc2

        # Move model back to target original device
        model = model.to(original_device)
        adapter.model = model
        return adapter

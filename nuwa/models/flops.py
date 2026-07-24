"""Single authoritative FLOPs formula for ViT-style backbones (paper Eq. 13).

This module exists so that GFLOPs are computed by exactly one piece of logic in
the codebase. Both :meth:`nuwa.models.adapter.BaseVitAdapter.gflops` (which
measures the *current* pruned/unpruned model) and
:mod:`nuwa.ofp.dimension_planner` (which needs to evaluate *hypothetical*
post-MHA-pruning FLOPs before the MLP planning step has run) call into these
pure functions rather than each re-deriving the formula, which previously let
the two implementations silently drift apart.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class PatchEmbedShape:
    """Patch embedding convolution shape parameters."""

    in_channels: int
    patch_h: int
    patch_w: int


def embed_flops(num_tokens_excluding_cls: int, embed_dim: int, shape: PatchEmbedShape) -> float:
    """Patch embedding projection FLOPs.

    ``2 * in_channels * patch_h * patch_w * embed_dim * num_patches``

    Args:
        num_tokens_excluding_cls: Number of patch tokens (sequence length minus
            the CLS token), i.e. ``N - 1``.
        embed_dim: Token embedding dimension ``d``.
        shape: Patch embedding convolution shape.

    Returns:
        FLOPs for the patch embedding projection.
    """
    return (
        2
        * shape.in_channels
        * shape.patch_h
        * shape.patch_w
        * embed_dim
        * num_tokens_excluding_cls
    )


def head_flops(embed_dim: int, num_classes: int) -> float:
    """Classifier head FLOPs: ``2 * d * C``."""
    return 2 * embed_dim * num_classes


def mha_block_flops(num_tokens: int, embed_dim: int, qk_dim: int, vo_dim: int) -> float:
    """Multi-head attention FLOPs for a single block.

    ``(2 * N * d + N^2) * (qk_dim + vo_dim)``, where ``qk_dim``/``vo_dim`` are the
    *summed* projection widths across all heads in the block.
    """
    return (2 * num_tokens * embed_dim + num_tokens * num_tokens) * (qk_dim + vo_dim)


def mlp_block_flops(num_tokens: int, embed_dim: int, hidden_dim: int) -> float:
    """MLP FLOPs for a single block: ``2 * N * d * e_l``."""
    return 2 * num_tokens * embed_dim * hidden_dim


def total_flops(
    num_tokens: int,
    embed_dim: int,
    num_classes: int,
    patch_shape: PatchEmbedShape,
    per_block_qk_vo_dims: list[tuple[int, int]],
    per_block_mlp_dims: list[int],
) -> float:
    """Total model FLOPs (Eq. 13): patch embedding + head + all MHA/MLP blocks.

    Args:
        num_tokens: Sequence length including the CLS token, ``N``.
        embed_dim: Token embedding dimension, ``d``.
        num_classes: Number of classifier output classes, ``C``.
        patch_shape: Patch embedding convolution shape.
        per_block_qk_vo_dims: Per-block ``(qk_dim, vo_dim)`` summed-over-heads
            projection widths.
        per_block_mlp_dims: Per-block MLP hidden dimension ``e_l``.

    Returns:
        Total FLOPs (not GFLOPs -- caller divides by 1e9).
    """
    flops = embed_flops(num_tokens - 1, embed_dim, patch_shape) + head_flops(
        embed_dim, num_classes
    )
    for (qk_dim, vo_dim), mlp_dim in zip(per_block_qk_vo_dims, per_block_mlp_dims):
        flops += mha_block_flops(num_tokens, embed_dim, qk_dim, vo_dim)
        flops += mlp_block_flops(num_tokens, embed_dim, mlp_dim)
    return flops


def infer_patch_shape(model: object) -> PatchEmbedShape:
    """Best-effort extraction of patch embedding shape from a timm-style model.

    Falls back to the DeiT/ViT default (3 channels, 16x16 patches) if the model
    does not expose a ``patch_embed.proj`` conv weight.
    """
    in_channels, patch_h, patch_w = 3, 16, 16
    patch_embed = getattr(model, "patch_embed", None)
    proj = getattr(patch_embed, "proj", None) if patch_embed is not None else None
    weight = getattr(proj, "weight", None) if proj is not None else None
    if weight is not None:
        in_channels = weight.shape[1]
        patch_h = weight.shape[2]
        patch_w = weight.shape[3]
    return PatchEmbedShape(in_channels=in_channels, patch_h=patch_h, patch_w=patch_w)

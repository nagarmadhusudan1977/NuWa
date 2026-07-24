"""SVD-based low-rank approximation engine for Multi-Head Attention (MHA) layers."""

from __future__ import annotations

from dataclasses import dataclass
import math

import torch
import torch.nn as nn

from nuwa.core.config import OFPConfig
from nuwa.core.errors import PruningBudgetError
from nuwa.core.interfaces import MhaView


@dataclass(frozen=True)
class PrunedMhaResult:
    """Dataclass holding structurally pruned attention weights and biases."""

    w_q: torch.Tensor
    w_k: torch.Tensor
    w_v: torch.Tensor
    w_o: torch.Tensor
    b_q: torch.Tensor | None
    b_k: torch.Tensor | None
    b_v: torch.Tensor | None
    b_o: torch.Tensor | None
    new_qk_dim: int
    new_vo_dim: int
    head_qk_dims: list[int]
    head_vo_dims: list[int]
    retained_energy: float


def _run_svd(matrix: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run SVD in fp64 on CPU; retry once with regularization on failure."""
    work = matrix.detach().cpu().double()
    try:
        return torch.linalg.svd(work, full_matrices=False)
    except torch.linalg.LinAlgError:
        eps = 1e-6 * work.norm()
        return torch.linalg.svd(work + eps, full_matrices=False)


def _truncation_rank(
    singular_values: torch.Tensor,
    rho: float,
    align_to: int,
    max_rank: int,
) -> int:
    """Select rank for a *single* singular-value vector using sigma-squared energy.

    This is a single-head primitive: cumulative sum of ``sigma**2`` against ``rho``,
    then floor-aligned to ``align_to``. It is retained as a standalone utility (and
    is still exact for a layer with a single head), but Eq. 9 defines rank selection
    as a *per-layer* decision that averages retained energy across all heads in the
    layer -- see :func:`_layer_truncation_rank`, which ``SVDEngine.prune_block`` uses
    for actual multi-head pruning.
    """
    energy = singular_values.pow(2)
    total = energy.sum()
    if total <= 0:
        raise PruningBudgetError(
            "SVD produced zero Frobenius energy; cannot truncate MHA block."
        )

    cumulative_ratio = torch.cumsum(energy, dim=0) / total
    meets = torch.nonzero(cumulative_ratio >= rho, as_tuple=False)
    rank = int(meets[0, 0].item()) + 1 if meets.numel() > 0 else max_rank

    aligned = (rank // align_to) * align_to
    if aligned < align_to:
        aligned = align_to
    return min(aligned, max_rank)


def _layer_truncation_rank(
    sigma_per_head: list[torch.Tensor],
    rho: float,
    align_to: int,
    max_rank: int,
) -> int:
    """Select a single shared rank for *all* heads in a layer (Eq. 9).

    Eq. 9 in the paper is defined at the layer level: for a candidate rank ``k``,
    the retained-energy ratio is computed per head and then *averaged across all
    heads H_l of the layer* --

        (1/H_l) * sum_h ( sum_{i<k} sigma_h_i^2 / sum_i sigma_h_i^2 )

    NuWa prunes q_l (or v_l) down to the smallest k for which this *average*
    ratio is still >= rho, then floor-aligns to ``align_to``. This matches the
    official reference implementation's decrement search (start at head_dim,
    decrement while the average ratio >= rho, then step back by one), which is
    reformulated here as a vectorized cumulative-energy computation for
    efficiency; the two are numerically equivalent.

    Every head in the layer is truncated to this *same* rank -- rank selection
    is per-layer, even though the SVD itself (and the resulting reconstruction)
    is still performed independently per head, per Eq. 7/8.

    Args:
        sigma_per_head: List of 1D singular-value tensors, one per head, all of
            length >= ``max_rank``.
        rho: Energy retention threshold.
        align_to: Alignment multiple for the returned rank.
        max_rank: Maximum permissible rank (typically ``head_dim``).

    Returns:
        A single rank, shared by every head in the layer, floor-aligned to
        ``align_to``.

    Raises:
        PruningBudgetError: If any head has zero Frobenius energy.
    """
    energies = [s.pow(2)[:max_rank] for s in sigma_per_head]
    totals = [e.sum() for e in energies]
    if any(t <= 0 for t in totals):
        raise PruningBudgetError(
            "SVD produced zero Frobenius energy in at least one head; cannot "
            "truncate MHA block."
        )

    # Per-head cumulative retained-energy ratio at every candidate rank 1..max_rank,
    # then averaged across heads (Eq. 9's (1/H_l) * sum_h term).
    per_head_ratio = torch.stack(
        [torch.cumsum(e, dim=0) / t for e, t in zip(energies, totals)], dim=0
    )
    avg_ratio = per_head_ratio.mean(dim=0)

    meets = torch.nonzero(avg_ratio >= rho, as_tuple=False)
    rank = int(meets[0, 0].item()) + 1 if meets.numel() > 0 else max_rank

    aligned = (rank // align_to) * align_to
    if aligned < align_to:
        aligned = align_to
    return min(aligned, max_rank)


class SVDEngine:
    """SVD low-rank compression engine for MHA parameters."""

    def __init__(self, config: OFPConfig) -> None:
        """Initialize the SVD engine.

        Args:
            config: OFP config block.
        """
        self.config = config

    def prune_block(self, mha: MhaView, rho: float) -> PrunedMhaResult:
        """Prune an MHA layer using SVD on QK and VO matrix spaces.

        Args:
            mha: Multi-Head Attention parameter view.
            rho: Energy retention ratio threshold (Eq. 9, sigma-squared energy).

        Returns:
            PrunedMhaResult: Structurally pruned and reconstructed weight/bias views.
        """
        num_heads = mha.num_heads
        head_dim = mha.head_dim
        align_to = self.config.align_to

        d = mha.w_q.shape[1]
        has_bias = mha.b_q is not None

        # ---- Pass 1: per-head SVD (Eq. 7/8 is per-head) ----------------------
        # Fused QK/VO matrices and their SVDs are computed independently per head,
        # but the *rank* used to truncate them is a single, shared, per-layer
        # value (Eq. 9), derived below from the energy profile of every head.
        qk_svds: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
        vo_svds: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []

        for h in range(num_heads):
            h_start = h * head_dim
            h_end = (h + 1) * head_dim

            w_q_h = mha.w_q[h_start:h_end, :]
            w_k_h = mha.w_k[h_start:h_end, :]
            if has_bias:
                b_q_h = mha.b_q[h_start:h_end]
                b_k_h = mha.b_k[h_start:h_end]
                w_q_ext = torch.cat([w_q_h, b_q_h.unsqueeze(1)], dim=1)
                w_k_ext = torch.cat([w_k_h, b_k_h.unsqueeze(1)], dim=1)
            else:
                w_q_ext = w_q_h
                w_k_ext = w_k_h

            w_qk_h = torch.matmul(w_q_ext.t(), w_k_ext)
            qk_svds.append(_run_svd(w_qk_h))

            w_v_h = mha.w_v[h_start:h_end, :]
            w_o_h = mha.w_o[:, h_start:h_end]
            if has_bias:
                b_v_h = mha.b_v[h_start:h_end]
                w_v_ext = torch.cat([w_v_h, b_v_h.unsqueeze(1)], dim=1)
            else:
                w_v_ext = w_v_h

            w_vo_h = torch.matmul(w_o_h, w_v_ext)
            vo_svds.append(_run_svd(w_vo_h))

        # ---- Pass 2: shared per-layer rank selection (Eq. 9) ------------------
        r_qk_aligned = _layer_truncation_rank(
            [S for _, S, _ in qk_svds], rho, align_to, head_dim
        )
        r_vo_aligned = _layer_truncation_rank(
            [S for _, S, _ in vo_svds], rho, align_to, head_dim
        )
        head_qk_dims = [r_qk_aligned] * num_heads
        head_vo_dims = [r_vo_aligned] * num_heads

        total_original_energy = 0.0
        total_retained_energy = 0.0

        # ---- Pass 3: reconstruct every head at the shared rank -----------------
        w_q_heads, w_k_heads, w_v_heads, w_o_heads = [], [], [], []
        b_q_heads, b_k_heads, b_v_heads = [], [], []

        orig_dtype = mha.w_q.dtype
        orig_device = mha.w_q.device

        for h in range(num_heads):
            U_q, S_q, Vh_q = qk_svds[h]
            qk_energy = S_q.pow(2)
            total_original_energy += qk_energy.sum().item()
            total_retained_energy += qk_energy[:r_qk_aligned].sum().item()

            S_q = S_q.to(device=orig_device, dtype=orig_dtype)
            U_q = U_q.to(device=orig_device, dtype=orig_dtype)
            Vh_q = Vh_q.to(device=orig_device, dtype=orig_dtype)

            # Reconstruct QK weights
            w_q_ext_pruned = (U_q[:, :r_qk_aligned] * torch.sqrt(S_q[:r_qk_aligned])).t()
            w_k_ext_pruned = Vh_q[:r_qk_aligned, :] * torch.sqrt(S_q[:r_qk_aligned]).unsqueeze(1)

            # Apply additional scale factor to Q branch ONLY
            scale_q = math.sqrt(r_qk_aligned / head_dim)
            w_q_ext_pruned = w_q_ext_pruned * scale_q

            # Split back into weights and biases
            if has_bias:
                w_q_heads.append(w_q_ext_pruned[:, :d])
                b_q_heads.append(w_q_ext_pruned[:, d])
                w_k_heads.append(w_k_ext_pruned[:, :d])
                b_k_heads.append(w_k_ext_pruned[:, d])
            else:
                w_q_heads.append(w_q_ext_pruned)
                w_k_heads.append(w_k_ext_pruned)

            U_vo, S_vo, Vh_vo = vo_svds[h]
            vo_energy = S_vo.pow(2)
            total_original_energy += vo_energy.sum().item()
            total_retained_energy += vo_energy[:r_vo_aligned].sum().item()

            S_vo = S_vo.to(device=orig_device, dtype=orig_dtype)
            U_vo = U_vo.to(device=orig_device, dtype=orig_dtype)
            Vh_vo = Vh_vo.to(device=orig_device, dtype=orig_dtype)

            # Reconstruct VO weights (No additional scaling for VO branch)
            w_o_pruned = U_vo[:, :r_vo_aligned] * torch.sqrt(S_vo[:r_vo_aligned])
            w_v_ext_pruned = Vh_vo[:r_vo_aligned, :] * torch.sqrt(S_vo[:r_vo_aligned]).unsqueeze(1)

            w_o_heads.append(w_o_pruned)
            if has_bias:
                w_v_heads.append(w_v_ext_pruned[:, :d])
                b_v_heads.append(w_v_ext_pruned[:, d])
            else:
                w_v_heads.append(w_v_ext_pruned)

        # 2. Concatenate parameters across all heads
        new_w_q = torch.cat(w_q_heads, dim=0)
        new_w_k = torch.cat(w_k_heads, dim=0)
        new_w_v = torch.cat(w_v_heads, dim=0)
        new_w_o = torch.cat(w_o_heads, dim=1)

        new_b_q = torch.cat(b_q_heads, dim=0) if has_bias else None
        new_b_k = torch.cat(b_k_heads, dim=0) if has_bias else None
        new_b_v = torch.cat(b_v_heads, dim=0) if has_bias else None
        new_b_o = mha.b_o  # Output projection bias is not per-head

        new_qk_dim = new_w_q.shape[0]
        new_vo_dim = new_w_v.shape[0]

        retained_energy_ratio = (
            total_retained_energy / total_original_energy if total_original_energy > 0 else 1.0
        )

        return PrunedMhaResult(
            w_q=new_w_q,
            w_k=new_w_k,
            w_v=new_w_v,
            w_o=new_w_o,
            b_q=new_b_q,
            b_k=new_b_k,
            b_v=new_b_v,
            b_o=new_b_o,
            new_qk_dim=new_qk_dim,
            new_vo_dim=new_vo_dim,
            head_qk_dims=head_qk_dims,
            head_vo_dims=head_vo_dims,
            retained_energy=retained_energy_ratio,
        )

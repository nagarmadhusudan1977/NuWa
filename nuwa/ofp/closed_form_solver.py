"""Closed-form least-squares solver for optimizing MLP W2 reconstruction."""

from __future__ import annotations

import torch

from nuwa.core.config import OFPConfig
from nuwa.registry import W2_STRATEGY_REGISTRY


@W2_STRATEGY_REGISTRY.register("optimize")
class ClosedFormSolver:
    """Least-squares solver for MLP W2 weight reconstruction."""

    def __init__(self, config: OFPConfig) -> None:
        """Initialize the solver.

        Args:
            config: OFP config block.
        """
        self.config = config

    def solve(
        self,
        h: torch.Tensor,
        w2: torch.Tensor,
        retained_indices: torch.Tensor,
    ) -> torch.Tensor:
        """Solve for optimal pruned W2 minimizing reconstruction Frobenius error (Eq. 12).

        Mathematically this is W_2' = W_2 * H^T * H_r * (H_r^T * H_r)^dagger, but it
        is computed here as W_2' = (H @ W_2^T)^T * pinv(H_r)^T, i.e. via a direct
        pseudoinverse of H_r rather than by explicitly forming and inverting the
        Gram matrix H_r^T H_r. Both are exact for well-conditioned H_r, but the
        direct-pinv route (matching the official reference implementation) avoids
        squaring H_r's condition number, which matters because H_r is built from
        calibration activations that are frequently rank-deficient or
        ill-conditioned (e.g. near-duplicate or saturated GELU outputs).

        Args:
            h: Original activation tensor of shape (K * N, e_l).
            w2: Original weight matrix of shape (d, e_l).
            retained_indices: 1D Tensor of indices of retained neurons.

        Returns:
            Optimized pruned weight matrix of shape (d, len(retained_indices)).
        """
        return _closed_form_solve_direct(h, w2, retained_indices)


@W2_STRATEGY_REGISTRY.register("prune")
class PruneW2Solver:
    """Column-select W2 without least-squares reconstruction."""

    def __init__(self, config: OFPConfig) -> None:
        self.config = config

    def solve(
        self,
        h: torch.Tensor,
        w2: torch.Tensor,
        retained_indices: torch.Tensor,
    ) -> torch.Tensor:
        return w2[:, retained_indices.to(device=w2.device)]


@W2_STRATEGY_REGISTRY.register("compensate")
class CompensateW2Solver:
    """Closed-form W2 solve with Tikhonov regularization for ill-conditioned covariances."""

    def __init__(self, config: OFPConfig) -> None:
        self.config = config

    def solve(
        self,
        h: torch.Tensor,
        w2: torch.Tensor,
        retained_indices: torch.Tensor,
    ) -> torch.Tensor:
        return _closed_form_solve(h, w2, retained_indices, ridge=1e-6)


def _closed_form_solve_direct(
    h: torch.Tensor,
    w2: torch.Tensor,
    retained_indices: torch.Tensor,
) -> torch.Tensor:
    """Closed-form W2 reconstruction (Eq. 12) via a direct pseudoinverse of H_r.

    Computes ``W_2' = (H @ W_2^T)^T @ pinv(H_r)^T`` in fp64 on CPU. ``torch.linalg.pinv``
    internally uses an SVD of ``H_r`` directly, so the condition number involved is
    that of ``H_r`` itself -- unlike the Gram-matrix route (``H_r^T H_r``) which
    squares it. This is the formulation used by the official NuWa reference
    implementation's ``optimize`` strategy and is mathematically equivalent to
    Eq. 12 for full-column-rank ``H_r``.
    """
    device = h.device
    h_cpu = h.cpu().double()
    w2_cpu = w2.cpu().double()
    retained_indices_cpu = retained_indices.cpu()

    H_r = h_cpu[:, retained_indices_cpu]
    Y = torch.matmul(h_cpu, w2_cpu.t())  # [K*N, d]

    try:
        H_r_pinv = torch.linalg.pinv(H_r)  # [e_l', K*N]
    except torch.linalg.LinAlgError:
        eps = 1e-6 * H_r.norm()
        H_r_pinv = torch.linalg.pinv(H_r + eps)

    w2_prime = torch.matmul(Y.t(), H_r_pinv.t())  # [d, e_l']
    return w2_prime.to(device=w2.device, dtype=w2.dtype)


def _closed_form_solve(
    h: torch.Tensor,
    w2: torch.Tensor,
    retained_indices: torch.Tensor,
    *,
    ridge: float,
) -> torch.Tensor:
    """Shared closed-form W2 reconstruction in fp64 on CPU (Gram-matrix / ridge route).

    Used by :class:`CompensateW2Solver`, where Tikhonov regularization requires
    explicitly forming ``H_r^T H_r`` to add ``ridge * I`` before inverting.
    :class:`ClosedFormSolver` (the paper's default ``optimize`` strategy) instead
    uses :func:`_closed_form_solve_direct`, which avoids this Gram matrix.
    """
    device = h.device
    h_cpu = h.cpu().double()
    w2_cpu = w2.cpu().double()
    retained_indices_cpu = retained_indices.cpu()

    H_r = h_cpu[:, retained_indices_cpu]
    cross = torch.matmul(h_cpu.t(), H_r)
    cov = torch.matmul(H_r.t(), H_r)

    def _solve_with_ridge(regularization: float) -> torch.Tensor:
        regularized = cov
        if regularization > 0.0:
            regularized = cov + regularization * torch.eye(
                cov.shape[0], dtype=cov.dtype, device=cov.device
            )
        try:
            cov_inv = torch.linalg.pinv(regularized)
            return torch.matmul(torch.matmul(w2_cpu, cross), cov_inv)
        except torch.linalg.LinAlgError:
            solution = torch.linalg.lstsq(regularized, cross.t()).solution
            return torch.matmul(w2_cpu, solution.t())

    try:
        w2_prime = _solve_with_ridge(ridge)
    except torch.linalg.LinAlgError:
        w2_prime = _solve_with_ridge(max(ridge, 1e-6))

    return w2_prime.to(device=w2.device, dtype=w2.dtype)


def build_w2_solver(config: OFPConfig) -> ClosedFormSolver | PruneW2Solver | CompensateW2Solver:
    """Resolve the configured W2 reconstruction strategy from the registry."""
    solver_cls = W2_STRATEGY_REGISTRY.get(config.w2_strategy)
    return solver_cls(config)

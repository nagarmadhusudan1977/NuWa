"""Top-K binarization autograd function with straight-through estimator (STE)."""

from __future__ import annotations

import math
import torch


class TopKBinarizer(torch.autograd.Function):
    """Top-k binarization function supporting straight-through estimation (STE).

    Equation 3 in NuWa paper.
    """

    @staticmethod
    def forward(ctx: Any, M: torch.Tensor, beta: torch.Tensor) -> torch.Tensor:
        """Forward pass of top-k binarization.

        Cast inputs to fp32 internally to prevent precision-induced sorting instabilities.

        Args:
            ctx: Autograd context.
            M: Continuous mask tensor.
            beta: Control factor parameter (scalar/shape compatible with R^1).

        Returns:
            Binary mask tensor with the same shape, dtype, and device as M.
        """
        # Detach and cast to float32 for stable top-k thresholding
        M_fp32 = M.detach().float()
        beta_fp32 = beta.detach().float()

        numel = M_fp32.numel()
        sigmoid_val = torch.sigmoid(beta_fp32).item()
        k = math.floor(sigmoid_val * numel)
        k = max(0, min(k, numel))

        M_bin_flat = torch.zeros(numel, dtype=torch.float32, device=M.device)

        if k >= numel:
            M_bin_flat.fill_(1.0)
        elif k > 0:
            M_flat = M_fp32.view(-1)
            # Find indices of the top-k values
            _, indices = torch.topk(M_flat, k=k, largest=True, sorted=False)
            M_bin_flat.scatter_(0, indices, 1.0)

        M_bin = M_bin_flat.view_as(M).to(M.dtype)

        # Save binary mask and beta for the backward pass
        ctx.save_for_backward(M_bin, beta)

        return M_bin

    @staticmethod
    def backward(ctx: Any, grad_output: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Backward pass of top-k binarization.

        Implements Straight-Through Estimator (STE).
        grad_M = grad_output
        grad_beta = sum(grad_output * M_bin)

        Args:
            ctx: Autograd context.
            grad_output: Gradient of the loss with respect to the output mask.

        Returns:
            Gradient with respect to M and beta.
        """
        M_bin, beta = ctx.saved_tensors

        # grad_M is straight-through
        grad_M = grad_output

        # grad_beta is sum(grad_output * M_bin) computed in float32 for accumulation stability
        # and reshaped to match beta
        grad_beta = (grad_output.float() * M_bin.float()).sum().view_as(beta)

        return grad_M, grad_beta.to(grad_output.dtype)


# Type hint for ctx argument in autograd functions
from typing import Any


def apply_topk_binarize(M: torch.Tensor, beta: torch.Tensor) -> torch.Tensor:
    """Convenience wrapper for TopKBinarizer.

    Args:
        M: Continuous mask tensor.
        beta: Control factor parameter.

    Returns:
        Binary mask tensor.
    """
    return TopKBinarizer.apply(M, beta)

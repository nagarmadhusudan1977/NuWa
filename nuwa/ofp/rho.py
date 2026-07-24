"""Energy threshold rho strategy definitions."""

from __future__ import annotations

import math

from nuwa.core.config import OFPConfig
from nuwa.registry import RHO_REGISTRY


@RHO_REGISTRY.register("polynomial")
class PolynomialRho:
    """Polynomial scaling strategy for the SVD energy threshold rho.

    Calculates the target energy retention ratio from the pruning rate alpha
    using the official cubic polynomial equation.
    """

    @property
    def key(self) -> str:
        """The registration key for this strategy.

        Returns:
            String key 'polynomial'.
        """
        return "polynomial"

    def __call__(self, alpha: float, config: OFPConfig | None = None) -> float:
        """Compute the energy threshold rho based on the global pruning rate.

        Args:
            alpha: Global pruning rate (e.g. 0.40).
            config: Optional OFPConfig parameter object.

        Returns:
            Calculated energy threshold ratio (rho).
        """
        return (
            -0.41 * math.pow(alpha, 3)
            + 0.14 * math.pow(alpha, 2)
            - 0.03 * alpha
            + 1.0
        )

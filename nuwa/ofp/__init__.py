"""Optimization-based Fast Pruning (OFP) module for structural ViT pruning."""

from __future__ import annotations

from typing import Any

__all__ = [
    "ActivationCollector",
    "ClosedFormSolver",
    "build_w2_solver",
    "ProportionMlpPlanner",
    "PruningBudgetError",
    "UniformMlpPlanner",
    "enforce_sum_constraint",
    "FeatureExtractor",
    "MlpPruneResult",
    "PrunedAttention",
    "PruningExecutor",
    "PolynomialRho",
    "PrunedMhaResult",
    "SVDEngine",
]

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "ActivationCollector": ("nuwa.ofp.activation_collector", "ActivationCollector"),
    "ClosedFormSolver": ("nuwa.ofp.closed_form_solver", "ClosedFormSolver"),
    "build_w2_solver": ("nuwa.ofp.closed_form_solver", "build_w2_solver"),
    "ProportionMlpPlanner": ("nuwa.ofp.dimension_planner", "ProportionMlpPlanner"),
    "PruningBudgetError": ("nuwa.core.errors", "PruningBudgetError"),
    "UniformMlpPlanner": ("nuwa.ofp.dimension_planner", "UniformMlpPlanner"),
    "enforce_sum_constraint": ("nuwa.ofp.dimension_planner", "enforce_sum_constraint"),
    "FeatureExtractor": ("nuwa.ofp.feature_extractor", "FeatureExtractor"),
    "MlpPruneResult": ("nuwa.ofp.pruning_executor", "MlpPruneResult"),
    "PrunedAttention": ("nuwa.ofp.pruning_executor", "PrunedAttention"),
    "PruningExecutor": ("nuwa.ofp.pruning_executor", "PruningExecutor"),
    "PolynomialRho": ("nuwa.ofp.rho", "PolynomialRho"),
    "PrunedMhaResult": ("nuwa.ofp.svd_engine", "PrunedMhaResult"),
    "SVDEngine": ("nuwa.ofp.svd_engine", "SVDEngine"),
}


def __getattr__(name: str) -> Any:
    if name not in _LAZY_EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attr_name = _LAZY_EXPORTS[name]
    from importlib import import_module

    module = import_module(module_name)
    value = getattr(module, attr_name)
    globals()[name] = value
    return value

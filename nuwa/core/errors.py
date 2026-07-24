"""Custom exceptions for the NuWa architecture."""

from __future__ import annotations


class NuWaError(Exception):
    """Base exception for all custom NuWa errors."""

    pass


class AdapterCompatibilityError(NuWaError):
    """Exception raised when a backbone model is incompatible with the VitAdapter."""

    pass


class TrainingDivergenceError(NuWaError):
    """Exception raised when training loss diverges (e.g. becomes NaN or Inf)."""

    pass


class HardwareBudgetExceededError(NuWaError):
    """Exception raised when hardware limits are exceeded (e.g. CUDA OOM)."""

    pass


class SubTaskIntegrityError(NuWaError, ValueError):
    """Exception raised when a subtask file fails format or integrity validation."""

    pass


class PruningBudgetError(NuWaError, ValueError):
    """Exception raised when the target GFLOPs or pruning rate cannot be met."""

    pass


class CacheCorruptionError(NuWaError):
    """Exception raised when file checksum or size is invalid in cache."""

    pass


class StageDependencyError(NuWaError):
    """Exception raised when a stage is run before its dependencies are complete."""

    pass


class PipelineConfigError(NuWaError):
    """Exception raised for invalid pipeline configurations (e.g. cycles)."""

    pass


class RegistryError(NuWaError, KeyError):
    """Exception raised for errors in registry operations."""

    pass


class ExtensionConfigError(NuWaError):
    """Exception raised for invalid extension configuration (e.g. LoRA with retrain=False)."""

    pass


class ConfigValidationError(NuWaError, ValueError):
    """Exception raised when required configuration values are missing for a run."""

    pass

"""YAML configuration loading, merging, and validation."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field, model_validator


class ExperimentConfig(BaseModel):
    name: str = "experiment"
    seed: int = 42
    output_dir: str = "runs/${experiment.name}"
    pruning_rate: float = Field(default=0.40, ge=0.0, lt=1.0)
    retrain: bool = False


class ModelConfig(BaseModel):
    name: str = "deit_base_patch16_224"
    pretrained: bool = True
    checkpoint: str | None = None


class DatasetConfig(BaseModel):
    name: str = "imagenet"
    root: str | None = None
    sub_task: str = "T1-10"
    sub_task_file: str | None = None


class SKPConfig(BaseModel):
    steps: int = Field(default=10000, gt=0)
    batch_size: int = Field(default=1, gt=0)
    lr_mask: float = Field(default=0.001, gt=0)
    lr_beta: float = Field(default=0.1, gt=0)
    weight_decay: float = Field(default=0.05, ge=0)
    beta_init: float = 5.0
    mask_init: Literal["ones"] = "ones"
    optimizer: Literal["adamw"] = "adamw"
    lr_scheduler: Literal["constant"] = "constant"
    apply_to: Literal["mlp"] = "mlp"
    eval_every: int = Field(default=1000, gt=0)
    head_focus: bool = True
    non_target_bias: float = -1e9


class OFPConfig(BaseModel):
    calibration_samples: int = Field(default=128, gt=0)
    sampling: Literal["random", "max"] = "random"
    mlp_target: Literal["uniform", "proportion", "adaptive"] = "uniform"
    align_to: int = Field(default=8, gt=0)
    w2_strategy: Literal["optimize", "prune", "compensate"] = "optimize"
    rho: float | None = None


class LoggingConfig(BaseModel):
    level: str = "INFO"
    log_to_file: bool = True


class NuWaConfig(BaseModel):
    experiment: ExperimentConfig = Field(default_factory=ExperimentConfig)
    model: ModelConfig = Field(default_factory=ModelConfig)
    dataset: DatasetConfig = Field(default_factory=DatasetConfig)
    skp: SKPConfig = Field(default_factory=SKPConfig)
    ofp: OFPConfig = Field(default_factory=OFPConfig)
    logging: LoggingConfig = Field(default_factory=LoggingConfig)

    @model_validator(mode="after")
    def derive_rho(self) -> "NuWaConfig":
        if self.ofp.rho is None:
            alpha = self.experiment.pruning_rate
            self.ofp.rho = (
                -0.41 * math.pow(alpha, 3)
                + 0.14 * math.pow(alpha, 2)
                - 0.03 * alpha
                + 1.0
            )
        return self

    def resolved_output_dir(self) -> Path:
        return Path(
            _interpolate(
                self.experiment.output_dir,
                {"experiment.name": self.experiment.name},
            )
        )


def _interpolate(value: str, variables: dict[str, str]) -> str:
    result = value
    for key, replacement in variables.items():
        result = result.replace(f"${{{key}}}", replacement)
    return result


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for key, value in override.items():
        if key in merged and isinstance(merged[key], dict) and isinstance(value, dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def _load_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ValueError(f"Config root must be a mapping: {path}")
    return data


def load_config(
    experiment_config_path: str | Path,
    base_config_path: str | Path | None = None,
) -> NuWaConfig:
    """Load base YAML, merge experiment override, validate, and derive rho."""
    experiment_path = Path(experiment_config_path)
    if base_config_path is None:
        base_path = experiment_path.parent.parent / "default.yaml"
    else:
        base_path = Path(base_config_path)

    if not base_path.exists():
        raise FileNotFoundError(f"Base config not found: {base_path}")
    if not experiment_path.exists():
        raise FileNotFoundError(f"Experiment config not found: {experiment_path}")

    merged = _deep_merge(_load_yaml(base_path), _load_yaml(experiment_path))
    return NuWaConfig.model_validate(merged)


def config_to_dict(config: NuWaConfig) -> dict[str, Any]:
    return config.model_dump(mode="json")

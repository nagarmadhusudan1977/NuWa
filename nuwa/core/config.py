"""YAML configuration loading, merging, and validation."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Literal

import torch
import yaml
from pydantic import BaseModel, Field, model_validator

logger = logging.getLogger(__name__)


class ExperimentConfig(BaseModel):
    name: str = "experiment"
    seed: int = 42
    output_dir: str = "runs/${experiment.name}"
    pruning_rate: float = Field(default=0.40, ge=0.0, lt=1.0)
    retrain: bool = False


class ModelConfig(BaseModel):
    family: str = "vit"
    variant: str = "deit_base_patch16_224"
    name: str = "deit_base_patch16_224"
    pretrained: bool = True
    checkpoint: str | None = None

    @model_validator(mode="before")
    @classmethod
    def sync_name_and_variant(cls, data: Any) -> Any:
        if isinstance(data, dict):
            if "variant" in data and "name" not in data:
                data["name"] = data["variant"]
            elif "name" in data and "variant" not in data:
                data["variant"] = data["name"]
        return data


class DatasetConfig(BaseModel):
    name: str = "imagenet"
    root: str | None = None
    sub_task: str = "T1-10"
    sub_task_file: str | None = None
    # Folder names under `dataset.root` for the two ImageNet splits. Configurable so the
    # same code works against differently-named layouts (e.g. "val" vs "validation")
    # without any source changes; imagenet.py also auto-detects the common alternate.
    train_split: str = "train"
    val_split: str = "val"
    # DataLoader worker count. `None` = auto-resolve from hardware (os.cpu_count());
    # an explicit integer (including 0) is always honored, so users can force
    # single-process loading for debugging/determinism.
    num_workers: int | None = None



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
    # Diagnostic instrumentation: log β / retention snapshot every N steps.
    # Set to 0 to disable diagnostics entirely (e.g. in fast unit tests).
    diag_every: int = Field(default=500, ge=0)


class OFPConfig(BaseModel):
    calibration_samples: int = Field(default=128, gt=0)
    sampling: Literal["random", "max"] = "random"
    mlp_target: Literal["uniform", "proportion", "adaptive"] = "uniform"
    align_to: int = Field(default=8, gt=0)
    w2_strategy: Literal["optimize", "prune", "compensate"] = "optimize"
    rho: float | None = None
    rho_strategy: str = "polynomial"


class LoggingConfig(BaseModel):
    level: str = "INFO"
    log_to_file: bool = True


class HardwareConfig(BaseModel):
    profile: str = "rtx3050_4gb"
    amp: Literal["auto", "fp16", "bf16", "off"] = "auto"
    gradient_checkpointing: Literal["auto", "on", "off"] = "auto"
    max_calibration_chunk: int | Literal["auto"] = "auto"
    # Profile-declared fields (default to None, populated from profile YAML)
    vram_gb: float | None = None
    gradient_checkpointing_threshold_gb: float | None = None
    default_amp: Literal["auto", "fp16", "bf16", "off"] | None = None
    default_calibration_chunk: int | None = None


class CacheConfig(BaseModel):
    backend: str = "disk"
    dir: str = ".cache/nuwa"
    enabled: bool = True


class PipelineConfig(BaseModel):
    stages: list[str] = Field(default_factory=lambda: ["skp", "head_focus", "ofp", "eval"])


class ExtensionsConfig(BaseModel):
    enabled: list[str] = Field(default_factory=list)


class NuWaConfig(BaseModel):
    experiment: ExperimentConfig = Field(default_factory=ExperimentConfig)
    model: ModelConfig = Field(default_factory=ModelConfig)
    dataset: DatasetConfig = Field(default_factory=DatasetConfig)
    skp: SKPConfig = Field(default_factory=SKPConfig)
    ofp: OFPConfig = Field(default_factory=OFPConfig)
    logging: LoggingConfig = Field(default_factory=LoggingConfig)
    hardware: HardwareConfig = Field(default_factory=HardwareConfig)
    cache: CacheConfig = Field(default_factory=CacheConfig)
    pipeline: PipelineConfig = Field(default_factory=PipelineConfig)
    extensions: ExtensionsConfig = Field(default_factory=ExtensionsConfig)

    @model_validator(mode="after")
    def derive_rho(self) -> "NuWaConfig":
        if self.ofp.rho is None:
            from importlib import import_module

            from nuwa.registry import RHO_REGISTRY

            # Import submodule directly to register strategies without loading all OFP deps.
            import_module("nuwa.ofp.rho")
            strategy_cls = RHO_REGISTRY.get(self.ofp.rho_strategy)
            self.ofp.rho = strategy_cls()(self.experiment.pruning_rate, self.ofp)
        return self

    def resolve_runtime_settings(self) -> None:
        """Apply environment discovery and hardware fallbacks before execution."""
        from nuwa.data.fixtures import ensure_dataset_available

        self.dataset.root = ensure_dataset_available(
            explicit_root=self.dataset.root,
            sub_task_name=self.dataset.sub_task,
            sub_task_root=self.dataset.sub_task_file,
            bootstrap_if_missing=True,
        )

        if self.hardware.profile != "cpu" and not torch.cuda.is_available():
            logger.warning(
                "CUDA is unavailable but hardware profile '%s' targets a GPU. "
                "Falling back to CPU execution profile.",
                self.hardware.profile,
            )
            self.hardware.profile = "cpu"
            self.hardware.vram_gb = None
            self.hardware.gradient_checkpointing_threshold_gb = None
            self.hardware.default_amp = "off"
            if self.hardware.max_calibration_chunk == "auto":
                self.hardware.default_calibration_chunk = 8

    def validate_for_run(self) -> None:
        """Ensure required runtime paths are configured before pipeline execution."""
        from nuwa.core.errors import ConfigValidationError

        self.resolve_runtime_settings()

        root = self.dataset.root
        if root is None or (isinstance(root, str) and not root.strip()):
            raise ConfigValidationError(
                "dataset.root must be set to the dataset root directory. "
                "Add e.g. `dataset.root: /path/to/imagenet` to your experiment YAML, "
                "or export NUWA_DATASET_ROOT."
            )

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


def _resolve_profile_path(profile: str) -> Path:
    """Resolve hardware profile path from either configs or nuwa modules."""
    project_root = Path(__file__).resolve().parent.parent.parent
    path_configs = project_root / "configs" / "hardware" / f"{profile}.yaml"
    if path_configs.exists():
        return path_configs
    path_nuwa = project_root / "nuwa" / "hardware" / "profiles" / f"{profile}.yaml"
    if path_nuwa.exists():
        return path_nuwa
    raise FileNotFoundError(
        f"Hardware profile '{profile}' not found in configs/hardware/ or nuwa/hardware/profiles/"
    )


def load_config(
    experiment_config_path: str | Path,
    base_config_path: str | Path | None = None,
    hardware_profile_path: str | Path | None = None,
) -> NuWaConfig:
    """Load base YAML, merge resolved hardware profile, merge experiment override, validate, and derive rho."""
    experiment_path = Path(experiment_config_path)
    if base_config_path is None:
        base_path = experiment_path.parent.parent / "default.yaml"
    else:
        base_path = Path(base_config_path)

    if not base_path.exists():
        raise FileNotFoundError(f"Base config not found: {base_path}")
    if not experiment_path.exists():
        raise FileNotFoundError(f"Experiment config not found: {experiment_path}")

    default_dict = _load_yaml(base_path)
    experiment_dict = _load_yaml(experiment_path)

    # Determine hardware profile path
    resolved_profile_path = None
    if hardware_profile_path is not None:
        resolved_profile_path = Path(hardware_profile_path)
    else:
        profile_name = None
        if "hardware" in experiment_dict and isinstance(experiment_dict["hardware"], dict):
            profile_name = experiment_dict["hardware"].get("profile")
        if profile_name is None and "hardware" in default_dict and isinstance(default_dict["hardware"], dict):
            profile_name = default_dict["hardware"].get("profile")

        if profile_name is not None:
            try:
                resolved_profile_path = _resolve_profile_path(profile_name)
            except FileNotFoundError:
                project_root = Path(__file__).resolve().parent.parent.parent
                profiles_dir1 = project_root / "configs" / "hardware"
                profiles_dir2 = project_root / "nuwa" / "hardware" / "profiles"
                available = []
                for p_dir in (profiles_dir1, profiles_dir2):
                    if p_dir.exists():
                        available.extend([p.stem for p in p_dir.glob("*.yaml")])
                available = sorted(list(set(available)))
                raise FileNotFoundError(
                    f"Hardware profile '{profile_name}' not found. "
                    f"Available profiles: {available}"
                )

    # Load hardware profile if found
    hardware_dict = {}
    if resolved_profile_path is not None:
        if not resolved_profile_path.exists():
            raise FileNotFoundError(f"Hardware profile not found: {resolved_profile_path}")
        profile_data = _load_yaml(resolved_profile_path)
        if profile_data:
            if "hardware" in profile_data:
                hardware_dict = profile_data
            else:
                hardware_dict = {"hardware": profile_data}

    # Three-way deep merge: default -> hardware profile -> experiment override
    merged = _deep_merge(default_dict, hardware_dict)
    merged = _deep_merge(merged, experiment_dict)

    return NuWaConfig.model_validate(merged)


def config_to_dict(config: NuWaConfig) -> dict[str, Any]:
    return config.model_dump(mode="json")

"""Smoke tests for config loading and experiment provenance."""

from __future__ import annotations

import json
from pathlib import Path

import yaml

from nuwa.core.config import NuWaConfig, load_config
from nuwa.core.experiment import ExperimentContext

PROJECT_ROOT = Path(__file__).resolve().parent.parent
EXPERIMENT_CONFIG = PROJECT_ROOT / "configs" / "experiments" / "deit_base_imagenet_s1.yaml"


def test_load_config_merges_defaults() -> None:
    config = load_config(EXPERIMENT_CONFIG)
    assert config.experiment.name == "deit_base_imagenet_s1"
    assert config.experiment.seed == 42
    assert config.skp.steps == 10000
    assert config.skp.lr_mask == 0.001
    assert config.ofp.calibration_samples == 128


def test_rho_derived_from_pruning_rate() -> None:
    config = load_config(EXPERIMENT_CONFIG)
    assert config.ofp.rho is not None
    assert 0.0 < config.ofp.rho <= 1.0
    # alpha=0.40 -> rho = -0.41*0.064 + 0.14*0.16 - 0.03*0.4 + 1.0 = 0.98416
    assert abs(config.ofp.rho - 0.98416) < 0.001


def test_experiment_context_writes_artifacts(tmp_path: Path) -> None:
    config = load_config(EXPERIMENT_CONFIG)
    config.experiment.output_dir = str(tmp_path / "runs" / config.experiment.name)
    ctx = ExperimentContext(config)

    assert ctx.run_dir.exists()
    assert (ctx.run_dir / "config.yaml").exists()
    assert (ctx.run_dir / "provenance.json").exists()
    assert (ctx.run_dir / "metrics.json").exists()
    assert (ctx.run_dir / "experiment.log").exists()

    with (ctx.run_dir / "config.yaml").open("r", encoding="utf-8") as handle:
        saved = yaml.safe_load(handle)
    assert saved["experiment"]["name"] == "deit_base_imagenet_s1"

    with (ctx.run_dir / "provenance.json").open("r", encoding="utf-8") as handle:
        provenance = json.load(handle)
    assert provenance["seed"] == 42
    assert "environment" in provenance
    assert "git" in provenance

    with (ctx.run_dir / "metrics.json").open("r", encoding="utf-8") as handle:
        metrics = json.load(handle)
    assert metrics == {}


def test_config_validation_rejects_invalid_pruning_rate() -> None:
    import pytest
    from pydantic import ValidationError

    with pytest.raises(ValidationError):
        NuWaConfig.model_validate({"experiment": {"pruning_rate": 1.5}})

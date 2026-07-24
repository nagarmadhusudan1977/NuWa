"""Unit tests for NuWa core configuration module and three-way merging."""

from __future__ import annotations

from pathlib import Path
import pytest
import yaml

from nuwa.core.config import NuWaConfig, load_config


def test_config_pydantic_defaults() -> None:
    """Verify that the new config blocks are populated with Pydantic default factories."""
    config = NuWaConfig()
    assert config.hardware.profile == "rtx3050_4gb"
    assert config.hardware.amp == "auto"
    assert config.cache.backend == "disk"
    assert config.cache.enabled is True
    assert "skp" in config.pipeline.stages
    assert config.extensions.enabled == []


def test_three_way_merge_order(tmp_path: Path) -> None:
    """Verify that configuration merging follows: default -> hardware profile -> experiment override.

    Later values must override earlier ones.
    """
    # 1. Base/default configuration
    default_content = {
        "experiment": {
            "name": "default_exp",
            "seed": 100,
        },
        "logging": {
            "level": "INFO",
        },
        "hardware": {
            "profile": "custom_profile",
            "amp": "auto",
        },
    }
    default_file = tmp_path / "default.yaml"
    with default_file.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(default_content, handle)

    # 2. Hardware profile (normally loaded by profile name, here passed explicitly)
    profile_content = {
        "vram_gb": 6.0,
        "gradient_checkpointing_threshold_gb": 8.0,
        "amp": "fp16",  # Overrides default_content "auto"
        "default_calibration_chunk": 32,
    }
    profile_file = tmp_path / "custom_profile.yaml"
    with profile_file.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(profile_content, handle)

    # 3. Experiment override configuration
    override_content = {
        "experiment": {
            "name": "override_exp",
        },
        "logging": {
            "level": "DEBUG",  # Overrides default_content "INFO"
        },
        "hardware": {
            "amp": "bf16",  # Overrides profile_content "fp16"
        },
    }
    override_file = tmp_path / "override.yaml"
    with override_file.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(override_content, handle)

    # Run three-way merge
    config = load_config(
        experiment_config_path=override_file,
        base_config_path=default_file,
        hardware_profile_path=profile_file,
    )

    # Assertions
    assert config.experiment.name == "override_exp"  # Override wins
    assert config.experiment.seed == 100  # Default preserved
    assert config.logging.level == "DEBUG"  # Override wins
    assert config.hardware.vram_gb == 6.0  # From profile
    assert config.hardware.default_calibration_chunk == 32  # From profile
    assert config.hardware.amp == "bf16"  # Override wins over profile


def test_invalid_profile_name_raises(tmp_path: Path) -> None:
    """Test that specifying an unknown hardware profile name raises a FileNotFoundError."""
    default_content = {
        "experiment": {"name": "default"},
        "hardware": {"profile": "nonexistent_profile_xyz"},
    }
    default_file = tmp_path / "default.yaml"
    with default_file.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(default_content, handle)

    override_file = tmp_path / "override.yaml"
    with override_file.open("w", encoding="utf-8") as handle:
        yaml.safe_dump({"experiment": {"name": "override"}}, handle)

    # Should raise FileNotFoundError listing available profiles or the missing profile
    with pytest.raises(FileNotFoundError, match="nonexistent_profile_xyz"):
        load_config(override_file, base_config_path=default_file)


def test_rho_derived_via_registry() -> None:
    """Verify rho is derived through RHO_REGISTRY when not explicitly set."""
    from importlib import import_module

    from nuwa.registry import RHO_REGISTRY

    import_module("nuwa.ofp.rho")

    config = NuWaConfig()
    assert config.ofp.rho_strategy == "polynomial"
    assert config.ofp.rho is not None
    assert RHO_REGISTRY.contains("polynomial")

    expected = RHO_REGISTRY.get("polynomial")()(config.experiment.pruning_rate)
    assert abs(config.ofp.rho - expected) < 1e-6


def test_validate_for_run_rejects_missing_explicit_root(tmp_path: Path) -> None:
    """An explicit but non-existent dataset root must fail validation."""
    from nuwa.core.errors import ConfigValidationError

    config = NuWaConfig()
    config.dataset.root = str(tmp_path / "missing_imagenet")
    with pytest.raises(FileNotFoundError):
        config.validate_for_run()


def test_validate_for_run_accepts_existing_explicit_root(tmp_path: Path) -> None:
    """Validation succeeds when an explicit dataset root exists."""
    dataset_root = tmp_path / "imagenet"
    dataset_root.mkdir()
    config = NuWaConfig()
    config.dataset.root = str(dataset_root)
    config.validate_for_run()
    assert config.dataset.root == str(dataset_root.resolve())


def test_validate_for_run_bootstraps_fixture_dataset() -> None:
    """When no dataset root is configured, a synthetic fixture is created automatically."""
    from nuwa.data.fixtures import default_fixture_root

    config = NuWaConfig()
    config.dataset.sub_task = "T1-10"
    config.hardware.profile = "cpu"
    config.validate_for_run()

    fixture_root = default_fixture_root()
    assert config.dataset.root == str(fixture_root.resolve())
    assert (fixture_root / "train").exists()
    assert (fixture_root / "val").exists()

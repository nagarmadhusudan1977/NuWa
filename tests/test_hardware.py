"""Unit tests for the hardware configuration profile and resolution logic."""

from __future__ import annotations

from unittest.mock import patch
import pytest
import torch

from nuwa.core.config import HardwareConfig, load_config
from nuwa.core.interfaces import ResolvedHardwarePlan
from nuwa.hardware import HardwareProfile, HardwareUnavailableError


def test_rtx3050_profile_schema_merges() -> None:
    """Test that the rtx3050_4gb.yaml profile can be merged and validated by load_config."""
    import tempfile
    from pathlib import Path

    project_root = Path(__file__).resolve().parent.parent
    base_config = project_root / "configs" / "default.yaml"

    with tempfile.TemporaryDirectory() as tmpdir:
        exp_file = Path(tmpdir) / "experiment.yaml"
        exp_file.write_text(
            """
experiment:
  name: "test_hw"
hardware:
  profile: "rtx3050_4gb"
""",
            encoding="utf-8",
        )

        config = load_config(experiment_config_path=exp_file, base_config_path=base_config)
        assert config.hardware.profile == "rtx3050_4gb"
        assert config.hardware.vram_gb == 4.0
        assert config.hardware.gradient_checkpointing_threshold_gb == 6.0
        assert config.hardware.default_amp == "fp16"
        assert config.hardware.default_calibration_chunk == 16


@patch("torch.cuda.is_available")
def test_hardware_unavailable_error(mock_cuda_avail) -> None:
    """Test that HardwareUnavailableError is raised when GPU is required but not visible."""
    mock_cuda_avail.return_value = False

    config = HardwareConfig(profile="rtx3050_4gb")
    with pytest.raises(HardwareUnavailableError):
        HardwareProfile.resolve(config)

    # If profile is explicitly "cpu", it should not raise error even if CUDA is not available
    cpu_config = HardwareConfig(profile="cpu")
    plan = HardwareProfile.resolve(cpu_config)
    assert plan.device == torch.device("cpu")


@patch("torch.cuda.is_available")
@patch("torch.cuda.get_device_capability")
@patch("torch.cuda.mem_get_info")
def test_amp_dtype_resolution(mock_mem_info, mock_capability, mock_cuda_avail) -> None:
    """Test that amp resolves to bfloat16 for capability >= 8 and float16 otherwise."""
    mock_cuda_avail.return_value = True
    # Provide dummy VRAM info to prevent triggering real cuda.mem_get_info
    mock_mem_info.return_value = (8 * 1024**3, 16 * 1024**3)

    # 1. Test Auto - Ampere+ GPU (Major capability 8) -> bfloat16
    mock_capability.return_value = (8, 0)
    config_auto = HardwareConfig(profile="custom", amp="auto", gradient_checkpointing="off")
    plan = HardwareProfile.resolve(config_auto)
    assert plan.amp_dtype == torch.bfloat16

    # 2. Test Auto - Pre-Ampere GPU (Major capability 7) -> float16
    mock_capability.return_value = (7, 5)
    plan = HardwareProfile.resolve(config_auto)
    assert plan.amp_dtype == torch.float16

    # 3. Test explicit fp16
    config_fp16 = HardwareConfig(profile="custom", amp="fp16", gradient_checkpointing="off")
    plan = HardwareProfile.resolve(config_fp16)
    assert plan.amp_dtype == torch.float16

    # 4. Test explicit bf16
    config_bf16 = HardwareConfig(profile="custom", amp="bf16", gradient_checkpointing="off")
    plan = HardwareProfile.resolve(config_bf16)
    assert plan.amp_dtype == torch.bfloat16

    # 5. Test explicit off
    config_off = HardwareConfig(profile="custom", amp="off", gradient_checkpointing="off")
    plan = HardwareProfile.resolve(config_off)
    assert plan.amp_dtype is None


@patch("torch.cuda.is_available")
@patch("torch.cuda.get_device_capability")
@patch("torch.cuda.mem_get_info")
def test_gradient_checkpointing_resolution(mock_mem_info, mock_capability, mock_cuda_avail) -> None:
    """Test that gradient checkpointing resolves based on free memory vs threshold."""
    mock_cuda_avail.return_value = True
    # Provide dummy capability to prevent triggering real cuda.get_device_capability
    mock_capability.return_value = (8, 0)

    # Setup config with 6.0 GB threshold
    config = HardwareConfig(
        profile="custom",
        amp="off",
        gradient_checkpointing="auto",
        gradient_checkpointing_threshold_gb=6.0,
    )

    # 1. Free memory is 4.0 GB (below 6.0 GB threshold) -> Resolve to True (enable GC)
    mock_mem_info.return_value = (4 * 1024**3, 8 * 1024**3)
    plan = HardwareProfile.resolve(config)
    assert plan.gradient_checkpointing is True

    # 2. Free memory is 8.0 GB (above 6.0 GB threshold) -> Resolve to False (disable GC)
    mock_mem_info.return_value = (8 * 1024**3, 16 * 1024**3)
    plan = HardwareProfile.resolve(config)
    assert plan.gradient_checkpointing is False

    # 3. Explicitly override GC to "on" -> always True
    config_on = HardwareConfig(profile="custom", amp="off", gradient_checkpointing="on")
    plan = HardwareProfile.resolve(config_on)
    assert plan.gradient_checkpointing is True

    # 4. Explicitly override GC to "off" -> always False
    config_off = HardwareConfig(profile="custom", amp="off", gradient_checkpointing="off")
    plan = HardwareProfile.resolve(config_off)
    assert plan.gradient_checkpointing is False

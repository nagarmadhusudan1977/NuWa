"""Hardware profiles resolver for configuring runtime execution knobs."""

from __future__ import annotations

import logging

import torch

from nuwa.core.config import HardwareConfig
from nuwa.core.interfaces import ResolvedHardwarePlan

logger = logging.getLogger(__name__)


class HardwareUnavailableError(Exception):
    """Exception raised when required hardware (e.g., CUDA GPU) is unavailable."""

    pass


class HardwareProfile:
    """Translates a declarative hardware config into concrete runtime flags."""

    @staticmethod
    def resolve(config: HardwareConfig) -> ResolvedHardwarePlan:
        """Resolve hardware plan variables based on device capabilities and free VRAM.

        Args:
            config: Hardware configuration block.

        Returns:
            ResolvedHardwarePlan: Concrete runtime switches.

        Raises:
            HardwareUnavailableError: If GPU profile is selected but CUDA is unavailable.
        """
        # 1. Resolve execution device
        if config.profile != "cpu" and not torch.cuda.is_available():
            raise HardwareUnavailableError(
                f"CUDA device not available, but hardware profile '{config.profile}' requires a GPU. "
                "Ensure PyTorch is compiled with CUDA support and a GPU is visible, "
                "or set hardware.profile to 'cpu'."
            )

        if torch.cuda.is_available() and config.profile != "cpu":
            device = torch.device("cuda:0")
        else:
            device = torch.device("cpu")

        # 2. Resolve AMP dtype
        amp_dtype: torch.dtype | None = None
        if config.amp == "off":
            amp_dtype = None
        elif config.amp == "fp16":
            amp_dtype = torch.float16
        elif config.amp == "bf16":
            amp_dtype = torch.bfloat16
        elif config.amp == "auto":
            # Check default from profile first, fall back to capability check
            default_amp = getattr(config, "default_amp", "auto")
            if default_amp == "fp16":
                amp_dtype = torch.float16
            elif default_amp == "bf16":
                amp_dtype = torch.bfloat16
            elif default_amp == "off":
                amp_dtype = None
            else:
                if torch.cuda.is_available():
                    # Query capability (bfloat16 supported on Ampere/capability >= 8)
                    major, minor = torch.cuda.get_device_capability()
                    if major >= 8:
                        amp_dtype = torch.bfloat16
                    else:
                        amp_dtype = torch.float16
                else:
                    amp_dtype = None

        # 3. Resolve gradient checkpointing
        gradient_checkpointing = False
        if config.gradient_checkpointing == "on":
            gradient_checkpointing = True
        elif config.gradient_checkpointing == "off":
            gradient_checkpointing = False
        elif config.gradient_checkpointing == "auto":
            # Determine based on VRAM threshold
            threshold_gb = getattr(config, "gradient_checkpointing_threshold_gb", 6.0)
            if threshold_gb is None:
                threshold_gb = 6.0

            if torch.cuda.is_available():
                free_memory, total_memory = torch.cuda.mem_get_info()
                free_gb = free_memory / (1024**3)
                # If free memory is below the threshold, force gradient checkpointing
                gradient_checkpointing = free_gb < threshold_gb
            else:
                gradient_checkpointing = False

        # 4. Resolve max calibration chunk size
        if config.max_calibration_chunk == "auto":
            default_chunk = getattr(config, "default_calibration_chunk", 16)
            calibration_chunk_size = default_chunk if default_chunk is not None else 16
        else:
            calibration_chunk_size = int(config.max_calibration_chunk)

        return ResolvedHardwarePlan(
            amp_dtype=amp_dtype,
            gradient_checkpointing=gradient_checkpointing,
            calibration_chunk_size=calibration_chunk_size,
            device=device,
        )

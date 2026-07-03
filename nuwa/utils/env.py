"""Runtime environment capture."""

from __future__ import annotations

import platform
import sys
from typing import Any


def capture_environment() -> dict[str, Any]:
    """Capture Python, platform, and optional PyTorch/CUDA versions."""
    env: dict[str, Any] = {
        "python_version": sys.version,
        "platform": platform.platform(),
        "hostname": platform.node(),
    }

    try:
        import torch

        env["torch_version"] = torch.__version__
        env["cuda_available"] = torch.cuda.is_available()
        if torch.cuda.is_available():
            env["cuda_version"] = torch.version.cuda
            env["cudnn_version"] = torch.backends.cudnn.version()
            env["gpu_name"] = torch.cuda.get_device_name(0)
    except ImportError:
        env["torch_version"] = None

    try:
        import timm

        env["timm_version"] = timm.__version__
    except ImportError:
        env["timm_version"] = None

    return env

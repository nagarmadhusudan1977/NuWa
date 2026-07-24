"""System hardware and runtime information for the dashboard."""

from __future__ import annotations

import platform
import subprocess
from typing import Any

import psutil
import torch


def get_gpu_vram_usage() -> tuple[float, float] | None:
    """Query nvidia-smi to get system-wide GPU memory used and total in GB."""
    try:
        cmd = ["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"]
        result = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=2.0)
        if result.returncode != 0:
            return None
        lines = result.stdout.strip().splitlines()
        if not lines:
            return None
        used_mib, total_mib = 0.0, 0.0
        for line in lines:
            parts = line.split(",")
            if len(parts) == 2:
                used_mib += float(parts[0].strip())
                total_mib += float(parts[1].strip())
        return used_mib / 1024.0, total_mib / 1024.0
    except Exception:
        return None


def get_system_info() -> dict[str, Any]:
    """Collect CPU, GPU, RAM, CUDA, and PyTorch runtime information."""
    info: dict[str, Any] = {
        "platform": platform.system(),
        "platform_release": platform.release(),
        "platform_version": platform.version(),
        "architecture": platform.machine(),
        "processor": platform.processor() or "Unknown",
        "python_version": platform.python_version(),
        "pytorch_version": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_version": torch.version.cuda if torch.cuda.is_available() else None,
        "cudnn_version": torch.backends.cudnn.version() if torch.cuda.is_available() else None,
        "cpu_count_logical": psutil.cpu_count(logical=True),
        "cpu_count_physical": psutil.cpu_count(logical=False),
        "ram_total_gb": round(psutil.virtual_memory().total / (1024**3), 2),
        "ram_available_gb": round(psutil.virtual_memory().available / (1024**3), 2),
        "ram_used_percent": psutil.virtual_memory().percent,
        "cpu_percent": psutil.cpu_percent(interval=0.1),
    }

    if torch.cuda.is_available():
        device_count = torch.cuda.device_count()
        gpus = []
        for i in range(device_count):
            props = torch.cuda.get_device_properties(i)
            gpus.append({
                "index": i,
                "name": props.name,
                "total_memory_gb": round(props.total_memory / (1024**3), 2),
                "compute_capability": f"{props.major}.{props.minor}",
                "multi_processor_count": props.multi_processor_count,
            })
        info["gpus"] = gpus
        info["gpu_count"] = device_count
        info["current_device"] = torch.cuda.current_device()
        info["current_device_name"] = torch.cuda.get_device_name()
        try:
            vram_usage = get_gpu_vram_usage()
            if vram_usage:
                info["vram_allocated_mb"] = round(vram_usage[0] * 1024.0, 1)
                info["vram_reserved_mb"] = round(vram_usage[1] * 1024.0, 1)
            else:
                info["vram_allocated_mb"] = round(
                    torch.cuda.memory_allocated() / (1024**2), 1
                )
                info["vram_reserved_mb"] = round(
                    torch.cuda.memory_reserved() / (1024**2), 1
                )
        except Exception:
            info["vram_allocated_mb"] = 0.0
            info["vram_reserved_mb"] = 0.0
    else:
        info["gpus"] = []
        info["gpu_count"] = 0

    return info


def format_gpu_summary(info: dict[str, Any]) -> str:
    if not info.get("cuda_available"):
        return "CUDA unavailable — CPU mode"
    gpus = info.get("gpus", [])
    if not gpus:
        return "CUDA available"
    names = [g["name"] for g in gpus]
    return ", ".join(names)

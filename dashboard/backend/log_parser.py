"""Experiment log parsing with correct NuWa pipeline stage format."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any


_STAGE_START = re.compile(
    r"Stage started: (\w+) \| Device: (.+?) \| Memory \(CPU: ([\d.]+) MB, GPU: ([\d.]+) MB\)"
)
_STAGE_COMPLETE = re.compile(
    r"Stage completed: (\w+) \| Duration: ([\d.]+)s \| "
    r"Memory \(CPU: ([\d.]+) MB, GPU: ([\d.]+) MB\)"
)
_LEGACY_START = re.compile(
    r"Starting pipeline stage: (\w+)"
)
_LEGACY_COMPLETE = re.compile(
    r"Completed pipeline stage: (\w+) \(duration: ([\d.]+)s\)"
)


def parse_timeline_from_log(log_path: Path) -> dict[str, Any]:
    """Parse pipeline stage timeline from experiment.log."""
    timeline: dict[str, Any] = {}
    if not log_path.exists():
        return timeline

    stage_data: dict[str, dict[str, Any]] = {}
    with log_path.open("r", encoding="utf-8", errors="ignore") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue

            timestamp = ""
            parts = line.split(" | ")
            if len(parts) >= 4:
                timestamp = parts[0].strip()

            m = _STAGE_START.search(line)
            if m:
                stage, device, cpu_mb, gpu_mb = m.groups()
                stage_data.setdefault(stage, {})
                stage_data[stage].update({
                    "start_time": timestamp,
                    "device": device,
                    "cpu_start_mb": float(cpu_mb),
                    "gpu_start_mb": float(gpu_mb),
                })
                continue

            m = _STAGE_COMPLETE.search(line)
            if m:
                stage, duration, cpu_mb, gpu_mb = m.groups()
                stage_data.setdefault(stage, {})
                stage_data[stage].update({
                    "end_time": timestamp,
                    "duration": float(duration),
                    "cpu_end_mb": float(cpu_mb),
                    "gpu_end_mb": float(gpu_mb),
                    "memory_mb": max(float(cpu_mb), float(gpu_mb)),
                })
                continue

            m = _LEGACY_START.search(line)
            if m:
                stage = m.group(1)
                stage_data.setdefault(stage, {})
                stage_data[stage]["start_time"] = timestamp
                continue

            m = _LEGACY_COMPLETE.search(line)
            if m:
                stage, duration = m.groups()
                stage_data.setdefault(stage, {})
                stage_data[stage].update({
                    "end_time": timestamp,
                    "duration": float(duration),
                    "memory_mb": 0.0,
                })

    for stage, data in stage_data.items():
        timeline[stage] = data
    return timeline


def parse_log_lines(
    log_path: Path,
    *,
    search: str = "",
    severity: str = "ALL",
    stage: str = "ALL",
    tail: int | None = None,
) -> list[dict[str, Any]]:
    """Parse structured log lines with optional filtering."""
    if not log_path.exists():
        return []

    parsed: list[dict[str, Any]] = []
    with log_path.open("r", encoding="utf-8", errors="ignore") as handle:
        for line_idx, raw in enumerate(handle):
            line = raw.strip()
            if not line:
                continue

            parts = line.split(" | ")
            if len(parts) >= 4:
                timestamp = parts[0]
                level = parts[1].upper()
                logger_name = parts[2]
                message = " | ".join(parts[3:])
            else:
                timestamp = ""
                level = "INFO"
                logger_name = ""
                message = line

            if severity != "ALL" and level != severity:
                continue
            if search and search.lower() not in message.lower() and search.lower() not in logger_name.lower():
                continue
            if stage != "ALL" and stage.lower() not in message.lower() and stage.lower() not in logger_name.lower():
                continue

            parsed.append({
                "id": line_idx,
                "timestamp": timestamp,
                "level": level,
                "logger": logger_name,
                "message": message,
            })

    if tail is not None and tail > 0:
        return parsed[-tail:]
    return parsed

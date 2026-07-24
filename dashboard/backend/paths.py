"""Central path resolution for the NuWa Streamlit dashboard."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path


@lru_cache(maxsize=1)
def project_root() -> Path:
    return Path(__file__).resolve().parent.parent.parent


@lru_cache(maxsize=1)
def dashboard_root() -> Path:
    return Path(__file__).resolve().parent.parent


def runs_root() -> Path:
    return project_root() / "runs"


def configs_root() -> Path:
    return project_root() / "configs"


def sub_task_root() -> Path:
    return project_root() / "data" / "sub_task" / "imagenet"


def scratch_root() -> Path:
    return project_root() / "scratch"


def cache_root() -> Path:
    return project_root() / ".cache" / "nuwa"


def dashboard_meta_root() -> Path:
    path = project_root() / ".nuwa_dashboard"
    path.mkdir(parents=True, exist_ok=True)
    return path


def reports_root() -> Path:
    path = dashboard_meta_root() / "reports"
    path.mkdir(parents=True, exist_ok=True)
    return path


def custom_tasks_root() -> Path:
    path = dashboard_meta_root() / "custom_tasks"
    path.mkdir(parents=True, exist_ok=True)
    return path


def run_metadata_path(run_id: str) -> Path:
    safe = run_id.replace("/", "__")
    return dashboard_meta_root() / "run_meta" / f"{safe}.json"


def load_settings() -> dict:
    import json
    settings_path = dashboard_meta_root() / "settings.json"
    default_settings = {
        "dataset_root": str(project_root() / "data" / "fixtures" / "imagenet" / "imagenet-mini"),
        "cache_dir": ".cache/nuwa",
        "custom_tasks_dir": ".nuwa_dashboard/custom_tasks",
        "hardware_profile": "rtx3050_4gb",
        "log_level": "INFO",
        "log_to_file": True,
    }
    if settings_path.exists():
        try:
            with settings_path.open("r", encoding="utf-8") as f:
                settings = json.load(f)
            # Merge missing defaults
            for k, v in default_settings.items():
                if k not in settings:
                    settings[k] = v
            return settings
        except Exception:
            return default_settings
    return default_settings


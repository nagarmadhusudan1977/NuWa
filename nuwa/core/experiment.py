"""Experiment context: provenance, artifacts, and run directory management."""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

from nuwa.core.config import NuWaConfig, config_to_dict
from nuwa.utils.env import capture_environment
from nuwa.utils.git import get_git_info
from nuwa.utils.logging import setup_logging
from nuwa.utils.seed import set_seed

logger = logging.getLogger(__name__)


class ExperimentContext:
    """Manages a single deterministic experiment run."""

    def __init__(self, config: NuWaConfig) -> None:
        self.config = config
        self.timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        self.run_dir = config.resolved_output_dir() / self.timestamp
        self.run_dir.mkdir(parents=True, exist_ok=True)

        set_seed(config.experiment.seed)
        self.provenance = self._build_provenance()
        self._write_config_snapshot()
        self._write_provenance()
        self._write_metrics_placeholder()
        setup_logging(
            level=config.logging.level,
            log_to_file=config.logging.log_to_file,
            log_file=self.run_dir / "experiment.log",
        )

    def _build_provenance(self) -> dict[str, Any]:
        return {
            "experiment_name": self.config.experiment.name,
            "seed": self.config.experiment.seed,
            "timestamp_utc": self.timestamp,
            "run_dir": str(self.run_dir),
            "git": get_git_info(),
            "environment": capture_environment(),
        }

    def _write_config_snapshot(self) -> None:
        path = self.run_dir / "config.yaml"
        with path.open("w", encoding="utf-8") as handle:
            yaml.safe_dump(config_to_dict(self.config), handle, sort_keys=False)

    def _write_provenance(self) -> None:
        path = self.run_dir / "provenance.json"
        with path.open("w", encoding="utf-8") as handle:
            json.dump(self.provenance, handle, indent=2)

    def _write_metrics_placeholder(self) -> None:
        path = self.run_dir / "metrics.json"
        with path.open("w", encoding="utf-8") as handle:
            json.dump({}, handle, indent=2)

    def log_startup(self) -> None:
        logger.info("Experiment: %s", self.config.experiment.name)
        logger.info("Run directory: %s", self.run_dir)
        logger.info("Seed: %s", self.config.experiment.seed)
        logger.info("Git commit: %s (dirty=%s)", self.provenance["git"]["commit"], self.provenance["git"]["dirty"])
        logger.info("Derived rho: %.6f", self.config.ofp.rho)
        logger.info("Phase 1 skeleton — no algorithm execution")

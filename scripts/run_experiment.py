#!/usr/bin/env python3
"""NuWa experiment entrypoint."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from nuwa.cache.disk_backend import DiskCacheBackend
from nuwa.core.config import load_config
from nuwa.core.errors import NuWaError
from nuwa.core.experiment import ExperimentContext
from nuwa.extensions import register_extensions
from nuwa.pipeline import PipelineRunner
from nuwa.pipeline.runner import JsonMetricSink
from nuwa.registry import CACHE_BACKEND_REGISTRY

# Populate stage and cache backend registries.
import nuwa.data.calibration_sampler  # noqa: F401
import nuwa.models.registry_entries  # noqa: F401
import nuwa.ofp.closed_form_solver  # noqa: F401
import nuwa.ofp.dimension_planner  # noqa: F401
import nuwa.ofp.rho  # noqa: F401
import nuwa.pipeline.stages  # noqa: F401

logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run a NuWa experiment from YAML config.")
    parser.add_argument(
        "--config",
        type=str,
        required=True,
        help="Path to experiment YAML (merged over configs/default.yaml).",
    )
    parser.add_argument(
        "--base-config",
        type=str,
        default=None,
        help="Optional base config path (default: configs/default.yaml).",
    )
    parser.add_argument(
        "--cache-dir",
        type=str,
        default=None,
        help="Optional override for cache.dir from config.",
    )
    return parser.parse_args()


def _build_cache(config, cache_dir_override: str | None):
    """Construct the configured cache backend."""
    cache_dir = cache_dir_override or config.cache.dir
    if config.cache.enabled:
        try:
            backend_cls = CACHE_BACKEND_REGISTRY.get(config.cache.backend)
            return backend_cls(cache_dir=cache_dir, enabled=True)
        except Exception:
            logger.warning(
                "Unknown cache backend '%s'; falling back to disk backend.",
                config.cache.backend,
            )
    return DiskCacheBackend(cache_dir=cache_dir, enabled=config.cache.enabled)


def main() -> int:
    args = parse_args()
    try:
        config = load_config(args.config, base_config_path=args.base_config)
        config.validate_for_run()
        register_extensions(config.extensions.enabled)

        ctx = ExperimentContext(config)
        cache = _build_cache(config, args.cache_dir)
        runner = PipelineRunner(ctx, cache, JsonMetricSink())
        runner.run()
        return 0
    except NuWaError as exc:
        logging.getLogger(__name__).exception("FATAL: %s", exc)
        return 1
    except Exception as exc:
        logging.getLogger(__name__).exception("FATAL: unexpected error: %s", exc)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""NuWa experiment entrypoint (Phase 1 skeleton)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from nuwa.core.config import load_config
from nuwa.core.experiment import ExperimentContext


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
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config = load_config(args.config, base_config_path=args.base_config)
    ctx = ExperimentContext(config)
    ctx.log_startup()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

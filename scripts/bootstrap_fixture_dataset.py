#!/usr/bin/env python3
"""Bootstrap a synthetic ImageNet fixture dataset for NuWa pipeline smoke tests."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from nuwa.data.fixtures import bootstrap_imagenet_fixture, default_fixture_root


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate a minimal ImageNet-style fixture dataset for NuWa."
    )
    parser.add_argument(
        "--root",
        type=str,
        default=None,
        help="Destination dataset root (default: data/fixtures/imagenet).",
    )
    parser.add_argument(
        "--sub-task",
        type=str,
        default="T1-10",
        help="Sub-task name whose class IDs should be populated.",
    )
    parser.add_argument(
        "--sub-task-root",
        type=str,
        default=None,
        help="Optional directory containing sub-task definition files.",
    )
    parser.add_argument(
        "--images-per-class",
        type=int,
        default=2,
        help="Synthetic images to create per class per split.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    root = Path(args.root) if args.root else default_fixture_root()
    sub_task_root = Path(args.sub_task_root) if args.sub_task_root else None
    bootstrap_imagenet_fixture(
        root=root,
        sub_task_name=args.sub_task,
        sub_task_root=sub_task_root,
        images_per_class=args.images_per_class,
    )
    print(f"Fixture dataset ready at: {root.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

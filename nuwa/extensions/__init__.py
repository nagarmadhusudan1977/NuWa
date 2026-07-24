"""Extensions registration loader for gated dynamic imports."""

from __future__ import annotations

import sys


def register_extensions(enabled_keys: list[str]) -> None:
    """Import and register submodules only if their keys appear in enabled_keys.

    Args:
        enabled_keys: List of extension key names that are allowed to load.
    """
    mapping = {
        "activation_diverse": "nuwa.extensions.calibration_diversity",
        "adaptive": "nuwa.extensions.adaptive_block_pruning",
        "post_ofp_lora_finetune": "nuwa.extensions.post_ofp_lora_finetune",
    }

    for key, module_name in mapping.items():
        if key in enabled_keys:
            # Dynamically import the module to trigger its registry side effects
            if module_name not in sys.modules:
                __import__(module_name)

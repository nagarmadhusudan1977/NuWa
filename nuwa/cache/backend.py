"""Cache backend interface narrowing and serialization helper."""

from __future__ import annotations

import hashlib
import json
from typing import Any

from nuwa.core.interfaces import CacheBackend


def canonical_key(*parts: Any) -> str:
    """Generate a deterministic content-addressed key from input parts.

    Encodes inputs as sorted-key canonical JSON, computing the SHA-256 hex digest.

    Args:
        *parts: Positional arguments to build the key from.

    Returns:
        SHA-256 hex string.

    Raises:
        TypeError: If any part is not JSON serializable.
    """
    try:
        # Enforce canonical sorted key JSON dumps
        serialized = json.dumps(parts, sort_keys=True)
    except TypeError as e:
        raise TypeError(
            f"All values passed to cache key builder must be JSON-serializable. "
            f"Got TypeError: {e}"
        ) from e

    sha256 = hashlib.sha256()
    sha256.update(serialized.encode("utf-8"))
    return sha256.hexdigest()

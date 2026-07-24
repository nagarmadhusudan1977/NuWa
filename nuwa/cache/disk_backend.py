"""Concrete disk-based content-addressed caching backend."""

from __future__ import annotations

import hashlib
import logging
import os
from pathlib import Path
import tempfile
from typing import Any, Hashable

from nuwa.cache.backend import canonical_key
from nuwa.registry import CACHE_BACKEND_REGISTRY

logger = logging.getLogger(__name__)


class CacheCorruptionError(Exception):
    """Exception raised when a cached artifact file is corrupted or truncated."""

    pass


@CACHE_BACKEND_REGISTRY.register("disk")
class DiskCacheBackend:
    """Content-addressed local filesystem caching backend."""

    def __init__(self, cache_dir: str | Path, enabled: bool = True) -> None:
        """Initialize the disk cache backend.

        Args:
            cache_dir: Path to directory holding cached blobs.
            enabled: Toggle switch to enable/disable cache checks globally.
        """
        self.cache_dir = Path(cache_dir)
        self.enabled = enabled

    def key_for(self, *parts: Hashable) -> str:
        """Compute the canonical cache key for parts.

        Args:
            *parts: Deterministic values defining the cache key.

        Returns:
            Canonical SHA-256 hash.
        """
        return canonical_key(*parts)

    def get(self, key: str) -> bytes | None:
        """Retrieve a byte blob from cache, verifying its checksum.

        Args:
            key: Canonical cache key.

        Returns:
            Decrypted value bytes or None if cache-miss / disabled.

        Raises:
            CacheCorruptionError: If file is truncated or checksum verification fails.
        """
        if not self.enabled:
            return None

        file_path = self.cache_dir / key[:2] / f"{key}.bin"
        if not file_path.exists():
            return None

        try:
            payload = file_path.read_bytes()
        except OSError as e:
            logger.warning(f"Failed to read cache file '{file_path}': {e}")
            return None

        # Check payload length: must contain at least a 32-byte SHA-256 prefix
        if len(payload) < 32:
            raise CacheCorruptionError(
                f"Cache file '{file_path}' is corrupted: file size {len(payload)} "
                f"is less than 32 bytes."
            )

        checksum = payload[:32]
        value = payload[32:]

        # Verify checksum
        actual_checksum = hashlib.sha256(value).digest()
        if checksum != actual_checksum:
            raise CacheCorruptionError(
                f"Cache entry '{key}' checksum mismatch. The file at '{file_path}' is corrupted."
            )

        return value

    def put(self, key: str, value: bytes) -> None:
        """Store a byte blob atomically under the key, prepending a checksum.

        Args:
            key: Canonical cache key.
            value: Byte blob to cache.
        """
        if not self.enabled:
            return

        target_path = self.cache_dir / key[:2] / f"{key}.bin"

        # Embed a 32-byte SHA-256 signature prefix for corruption validation
        checksum = hashlib.sha256(value).digest()
        payload = checksum + value

        tmp_file_path = None
        try:
            # Ensure folder shard exists
            target_path.parent.mkdir(parents=True, exist_ok=True)

            # Write to a temporary file in the same folder shard to guarantee atomic replace
            with tempfile.NamedTemporaryFile(
                "wb", dir=str(target_path.parent), delete=False
            ) as tmp:
                tmp.write(payload)
                tmp_file_path = Path(tmp.name)

            # Atomic swap
            os.replace(str(tmp_file_path), str(target_path))

        except OSError as e:
            # Handle disk full or OS permissions failure gracefully without crashing the experiment
            logger.warning(
                f"Failed to cache entry '{key}' due to write or OS error: {e}. "
                "Execution will continue without caching."
            )
            # Cleanup temp file if it was created
            if tmp_file_path is not None and tmp_file_path.exists():
                try:
                    os.remove(tmp_file_path)
                except OSError:
                    pass

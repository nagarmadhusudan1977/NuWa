"""Unit tests for the content-addressed disk caching backend."""

from __future__ import annotations

import logging
import os
import tempfile
from pathlib import Path
from unittest.mock import patch

import pytest
import torch

from nuwa.cache import CacheCorruptionError, DiskCacheBackend, canonical_key


def test_canonical_key_generation() -> None:
    """Test that canonical_key works deterministically and detects non-serializable objects."""
    # 1. Verification of hash consistency and sorted keys order-invariance
    key1 = canonical_key({"a": 1, "b": 2}, [1, 2, 3])
    key2 = canonical_key({"b": 2, "a": 1}, [1, 2, 3])
    assert key1 == key2
    assert len(key1) == 64

    # 2. Assert TypeError is raised for non-serializable inputs (e.g., Tensors)
    with pytest.raises(TypeError):
        canonical_key(torch.zeros(2, 2))


def test_disk_cache_roundtrip() -> None:
    """Test get/put operations and directory structure sharding."""
    with tempfile.TemporaryDirectory() as tmpdir:
        backend = DiskCacheBackend(tmpdir, enabled=True)

        key = backend.key_for("stage_skp", "deit_tiny", 42)
        value = b"weights_data_payload_123"

        # Initially must be a cache miss
        assert backend.get(key) is None

        # Store cache entry
        backend.put(key, value)

        # Verify sharded folder and file exist
        expected_path = Path(tmpdir) / key[:2] / f"{key}.bin"
        assert expected_path.exists()

        # Retrieve entry and assert matches
        retrieved = backend.get(key)
        assert retrieved == value


def test_disk_cache_disabled() -> None:
    """Test that cache operations are completely bypassed when disabled."""
    with tempfile.TemporaryDirectory() as tmpdir:
        backend = DiskCacheBackend(tmpdir, enabled=False)

        key = "dummykey123"
        value = b"somebytes"

        backend.put(key, value)
        expected_path = Path(tmpdir) / key[:2] / f"{key}.bin"
        assert not expected_path.exists()

        assert backend.get(key) is None


def test_disk_cache_corruption_detection() -> None:
    """Test that CacheCorruptionError is raised when file checksum or size is invalid."""
    with tempfile.TemporaryDirectory() as tmpdir:
        backend = DiskCacheBackend(tmpdir, enabled=True)
        key = "corruptedkey12345"
        shard_path = Path(tmpdir) / key[:2]
        shard_path.mkdir(parents=True, exist_ok=True)
        file_path = shard_path / f"{key}.bin"

        # 1. Test too short file (no checksum)
        file_path.write_bytes(b"short")
        with pytest.raises(CacheCorruptionError) as excinfo:
            backend.get(key)
        assert "less than 32 bytes" in str(excinfo.value)

        # 2. Test checksum mismatch
        dummy_checksum = b"0" * 32
        dummy_payload = b"legit_data_but_wrong_checksum"
        file_path.write_bytes(dummy_checksum + dummy_payload)

        with pytest.raises(CacheCorruptionError) as excinfo:
            backend.get(key)
        assert "checksum mismatch" in str(excinfo.value)


@patch("os.replace")
def test_disk_cache_disk_full_graceful(mock_replace) -> None:
    """Test that put handles disk-full OSError gracefully and logs a warning."""
    # Force os.replace to raise disk full error
    mock_replace.side_effect = OSError(28, "No space left on device")

    with tempfile.TemporaryDirectory() as tmpdir:
        backend = DiskCacheBackend(tmpdir, enabled=True)
        key = "diskfullkey123"
        value = b"val"

        # Using caplog to verify the warning log
        with patch("nuwa.cache.disk_backend.logger") as mock_logger:
            backend.put(key, value)

            # Ensure warning was logged and error was not propagated
            mock_logger.warning.assert_called_once()
            assert "No space left on device" in mock_logger.warning.call_args[0][0]

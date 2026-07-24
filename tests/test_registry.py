"""Unit tests for the generic implementation registry."""

from __future__ import annotations

import pytest

from nuwa.registry import Registry, RegistryError


def test_registry_registration_and_lookup() -> None:
    """Test standard registration and lookup of elements."""
    reg = Registry("test_namespace")

    # Register item using decorator
    @reg.register("entry_a")
    def func_a() -> str:
        return "func_a_result"

    # Verify membership
    assert reg.contains("entry_a") is True
    assert reg.contains("entry_b") is False

    # Verify retrieval
    resolved = reg.get("entry_a")
    assert resolved() == "func_a_result"


def test_registry_list_is_sorted() -> None:
    """Test that listing registry keys returns them in alphabetical order."""
    reg = Registry("test_namespace")

    reg.register("z_key")(lambda: None)
    reg.register("a_key")(lambda: None)
    reg.register("m_key")(lambda: None)

    assert reg.list() == ["a_key", "m_key", "z_key"]


def test_duplicate_registration_raises() -> None:
    """Test that registering the same key twice raises a RegistryError."""
    reg = Registry("test_namespace")

    reg.register("key_a")(lambda: "first")

    with pytest.raises(RegistryError, match="Duplicate registration"):
        reg.register("key_a")(lambda: "second")


def test_unknown_key_lookup_raises() -> None:
    """Test that lookup of a nonexistent key raises RegistryError and lists available keys."""
    reg = Registry("test_namespace")

    reg.register("valid_one")(lambda: None)
    reg.register("valid_two")(lambda: None)

    with pytest.raises(RegistryError) as exc_info:
        reg.get("nonexistent_key")

    err_msg = str(exc_info.value)
    assert "Unknown key 'nonexistent_key'" in err_msg
    assert "valid_one" in err_msg
    assert "valid_two" in err_msg

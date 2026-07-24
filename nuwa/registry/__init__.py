"""Generic implementation registry for pluggable strategies and capability services."""

from __future__ import annotations

from typing import Any, Callable, Generic, TypeVar

T = TypeVar("T")


class RegistryError(KeyError):
    """Exception raised for errors in registry operations."""

    pass


class Registry(Generic[T]):
    """Generic naming registry for registering and resolving module implementations."""

    def __init__(self, name: str) -> None:
        """Initialize the registry namespace.

        Args:
            name: Name of the registry namespace.
        """
        self.name = name
        self._entries: dict[str, T] = {}

    def register(self, key: str) -> Callable[[T], T]:
        """Decorator to register a class or callable under the specified key.

        Args:
            key: Unique string identifier for the registered item.

        Returns:
            The decorator function.

        Raises:
            RegistryError: If the key is already registered.
        """
        def decorator(entry: T) -> T:
            if key in self._entries:
                raise RegistryError(
                    f"Duplicate registration error in namespace '{self.name}': "
                    f"key '{key}' is already registered."
                )
            self._entries[key] = entry
            return entry
        return decorator

    def get(self, key: str) -> T:
        """Resolve the registered item for the given key.

        Args:
            key: Registry key.

        Returns:
            The registered class or callable.

        Raises:
            RegistryError: If the key is not found.
        """
        if key not in self._entries:
            valid_keys = self.list()
            raise RegistryError(
                f"Unknown key '{key}' in namespace '{self.name}'. "
                f"Available keys: {valid_keys}"
            )
        return self._entries[key]

    def list(self) -> list[str]:
        """List all registered keys in alphabetical order.

        Returns:
            Alphabetically sorted list of registered keys.
        """
        return sorted(list(self._entries.keys()))

    def contains(self, key: str) -> bool:
        """Check if the key is present in the registry.

        Args:
            key: Registry key.

        Returns:
            True if the key is registered, False otherwise.
        """
        return key in self._entries

    def __repr__(self) -> str:
        """Return the representation of the Registry."""
        return f"Registry(name='{self.name}', entries={self.list()})"


class ModelRegistry(Registry[Any]):
    """Specialized registry namespace for vision transformer models with lazy timm fallbacks."""

    def get(self, key: str) -> Any:
        if key not in self._entries:
            try:
                import timm
                if timm.is_model(key):
                    from nuwa.models.timm_adapter import TimmVitAdapter
                    def dynamic_load_fn(pretrained: bool = True, checkpoint: str | None = None, device: str = "cpu"):
                        return TimmVitAdapter.load(
                            key,
                            pretrained=pretrained,
                            checkpoint=checkpoint,
                            device=device,
                        )
                    return dynamic_load_fn
            except Exception:
                pass
        return super().get(key)

    def contains(self, key: str) -> bool:
        if super().contains(key):
            return True
        try:
            import timm
            return timm.is_model(key)
        except Exception:
            return False

    def list(self) -> list[str]:
        keys = set(self._entries.keys())
        target_models = {
            "deit_tiny_patch16_224",
            "deit_small_patch16_224",
            "deit_base_patch16_224",
            "vit_tiny_patch16_224",
            "vit_small_patch16_224",
            "vit_base_patch16_224",
            "vit_large_patch16_224",
            "vit_large_patch16_384",
        }
        keys.update(target_models)
        return sorted(list(keys))


# Module-level registry singletons
MODEL_REGISTRY: ModelRegistry = ModelRegistry("model")
RHO_REGISTRY: Registry[Any] = Registry("rho")
MLP_TARGET_REGISTRY: Registry[Any] = Registry("mlp_target")
SAMPLING_REGISTRY: Registry[Any] = Registry("sampling")
W2_STRATEGY_REGISTRY: Registry[Any] = Registry("w2_strategy")
PIPELINE_STAGE_REGISTRY: Registry[Any] = Registry("pipeline_stage")
CACHE_BACKEND_REGISTRY: Registry[Any] = Registry("cache_backend")
EXTENSION_REGISTRY: Registry[Any] = Registry("extension")

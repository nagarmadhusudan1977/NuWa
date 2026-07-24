"""Adapter layer wrapping diverse vision transformer backbones."""

from __future__ import annotations

from nuwa.models import registry_entries
from nuwa.models.adapter import BaseVitAdapter
from nuwa.models.timm_adapter import TimmVitAdapter

__all__ = ["BaseVitAdapter", "TimmVitAdapter"]

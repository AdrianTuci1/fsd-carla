"""Backward-compatibility re-export shim for models.common.uve_backbone."""

from models.common.uve_backbone import MultiCamBackbone, UniversalVisionEncoder, _TinyStubBackbone

__all__ = ["MultiCamBackbone", "UniversalVisionEncoder", "_TinyStubBackbone"]

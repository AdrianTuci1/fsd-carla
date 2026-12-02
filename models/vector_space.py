"""Backward-compatibility re-export shim for models.driving_policy.v1.vector_space."""

from models.driving_policy.v1.vector_space import (
    BEVResUNet,
    BEVTemporalFusion,
    SimpleBEVProjector,
    TemporalMemoryQueue,
    TrafficLightHazardHead,
    VectorSpaceEncoder,
    expand_legacy_bev_state_dict,
)

__all__ = [
    "BEVResUNet",
    "BEVTemporalFusion",
    "SimpleBEVProjector",
    "TemporalMemoryQueue",
    "TrafficLightHazardHead",
    "VectorSpaceEncoder",
    "expand_legacy_bev_state_dict",
]

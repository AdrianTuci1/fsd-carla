"""Dataset adapters mapping heterogeneous 6-camera datasets into unified FrameSample streams."""

from data_pipeline.adapters.bench2drive import Bench2DriveAdapter
from data_pipeline.adapters.nuscenes import NuScenesAdapter
from data_pipeline.adapters.synthetic import SyntheticDrivingAdapter

__all__ = [
    "Bench2DriveAdapter",
    "NuScenesAdapter",
    "SyntheticDrivingAdapter",
]

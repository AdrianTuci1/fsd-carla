"""Core neural modules and geometric primitives for Vision-Only Autonomous Driving."""

from models.backbone import MultiCamBackbone
from models.decision_policy import DecisionPolicy
from models.geometry import (
    CameraCalibration,
    carla_to_ego_rh,
    compute_static_camera_rays,
    extrinsics_from_ego_pose,
    intrinsics_from_fov,
    load_sensor_rig,
    orbital_camera_calibration,
    project_points_ego_to_image,
    relative_pose_se3,
)
from models.overlay_renderer import OverlayRenderer
from models.pid_controller import PIDController, PurePursuitPID
from models.reality_view_dit import FrozenCausalVAE, RealityViewDiT
from models.vector_space import TemporalMemoryQueue, VectorSpaceEncoder

__all__ = [
    "CameraCalibration",
    "carla_to_ego_rh",
    "compute_static_camera_rays",
    "extrinsics_from_ego_pose",
    "intrinsics_from_fov",
    "load_sensor_rig",
    "orbital_camera_calibration",
    "project_points_ego_to_image",
    "relative_pose_se3",
    "MultiCamBackbone",
    "VectorSpaceEncoder",
    "TemporalMemoryQueue",
    "DecisionPolicy",
    "PIDController",
    "PurePursuitPID",
    "FrozenCausalVAE",
    "RealityViewDiT",
    "OverlayRenderer",
]

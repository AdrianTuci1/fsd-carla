"""Shared geometry, Universal Vision Encoder (UVE), and HUD overlay renderer."""

from models.common.geometry import (
    BEV_GRID_SIZE,
    BEV_OUT_SIZE,
    BEV_SEM_CHANNELS,
    BEV_X_RANGE,
    BEV_Y_RANGE,
    BEV_Z_RANGE,
    SIGN_LABELS,
    VOXEL_Z_BINS,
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
from models.common.overlay_renderer import OverlayRenderer
from models.common.uve_backbone import MultiCamBackbone, UniversalVisionEncoder

__all__ = [
    "BEV_GRID_SIZE",
    "BEV_OUT_SIZE",
    "BEV_SEM_CHANNELS",
    "BEV_X_RANGE",
    "BEV_Y_RANGE",
    "BEV_Z_RANGE",
    "SIGN_LABELS",
    "VOXEL_Z_BINS",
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
    "UniversalVisionEncoder",
    "OverlayRenderer",
]

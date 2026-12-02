"""3D camera geometry, coordinate transforms, orbital camera rig, and static ray precomputation.

Coordinate Conventions:
- Ego frame (ISO 8855 right-handed): +X forward, +Y left, +Z up (ground plane z = 0).
- Optical camera frame (OpenCV): +X right, +Y down, +Z forward.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
import yaml

BEV_GRID_SIZE = 128
BEV_OUT_SIZE = 256
VOXEL_Z_BINS = 8
BEV_SEM_CHANNELS = 8          # vehicle, pedestrian, obstacle, drivable, construction, lane_dashed, lane_solid, crosswalk
BEV_X_RANGE = (-16.0, 48.0)   # 64m longitudinal -> 0.5m/cell @ 128, 0.25m/cell @ 256
BEV_Y_RANGE = (-24.0, 24.0)   # 48m lateral -> 0.375m/cell @ 128, 0.1875m/cell @ 256
BEV_Z_RANGE = (0.0, 4.0)      # 4.0m height -> 0.5m/voxel slice @ 8 bins
SIGN_LABELS = ("NONE", "STOP", "CONSTRUCTION", "SPEED_LIMIT", "YIELD")


@dataclass(frozen=True)
class CameraCalibration:
    """Pinhole camera intrinsics and ego-to-camera extrinsics."""

    name: str
    K: np.ndarray               # [3, 3] float32
    T_cam_from_ego: np.ndarray  # [4, 4] float32
    width: int
    height: int

    @property
    def T_ego_from_cam(self) -> np.ndarray:
        """Inverse rigid transform mapping camera optical points to ego frame."""
        R = self.T_cam_from_ego[:3, :3]
        t = self.T_cam_from_ego[:3, 3]
        T_inv = np.eye(4, dtype=np.float32)
        T_inv[:3, :3] = R.T
        T_inv[:3, 3] = -R.T @ t
        return T_inv


def intrinsics_from_fov(width: int, height: int, fov_deg: float) -> np.ndarray:
    """Build 3x3 pinhole intrinsic matrix K from horizontal FOV in degrees."""
    fx = width / (2.0 * math.tan(math.radians(fov_deg) / 2.0))
    fy = fx
    cx = width / 2.0
    cy = height / 2.0
    return np.array(
        [[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]],
        dtype=np.float32,
    )


def _rot_x(rad: float) -> np.ndarray:
    c, s = math.cos(rad), math.sin(rad)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=np.float64)


def _rot_y(rad: float) -> np.ndarray:
    c, s = math.cos(rad), math.sin(rad)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)


def _rot_z(rad: float) -> np.ndarray:
    c, s = math.cos(rad), math.sin(rad)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


# Maps camera mount frame (+X fwd, +Y left, +Z up) -> OpenCV optical (+X right, +Y down, +Z fwd)
_R_CV_FROM_MOUNT = np.array(
    [
        [0.0, -1.0, 0.0],
        [0.0, 0.0, -1.0],
        [1.0, 0.0, 0.0],
    ],
    dtype=np.float64,
)


def extrinsics_from_ego_pose(
    x: float,
    y: float,
    z: float,
    roll_deg: float = 0.0,
    pitch_deg: float = 0.0,
    yaw_deg: float = 0.0,
) -> np.ndarray:
    """Compute 4x4 T_cam_from_ego from camera mount pose in ISO right-handed ego frame.

    Positive yaw rotates counter-clockwise (+Y left). Positive pitch tilts nose down (+Y axis).
    """
    R_ego_from_mount = (
        _rot_z(math.radians(yaw_deg))
        @ _rot_y(math.radians(pitch_deg))
        @ _rot_x(math.radians(roll_deg))
    )
    R_cam_from_ego = _R_CV_FROM_MOUNT @ R_ego_from_mount.T
    pos_ego = np.array([x, y, z], dtype=np.float64)
    t_cam = -R_cam_from_ego @ pos_ego

    T = np.eye(4, dtype=np.float32)
    T[:3, :3] = R_cam_from_ego.astype(np.float32)
    T[:3, 3] = t_cam.astype(np.float32)
    return T


def carla_to_ego_rh(
    x: float,
    y: float,
    z: float,
    yaw_deg: float = 0.0,
    pitch_deg: float = 0.0,
    roll_deg: float = 0.0,
) -> tuple[float, float, float, float, float, float]:
    """Convert left-handed CARLA/Unreal coordinates (+Y right) to ISO right-handed (+Y left)."""
    return (
        float(x),
        float(-y),
        float(z),
        float(-yaw_deg),
        float(-pitch_deg),
        float(roll_deg),
    )


def orbital_camera_calibration(
    theta_rad: float,
    radius: float = 11.0,
    pitch_deg: float = -28.0,
    fov_deg: float = 60.0,
    width: int = 512,
    height: int = 288,
    target: tuple[float, float, float] = (0.0, 0.0, 1.0),
) -> CameraCalibration:
    """Build exact 3-DOF look-at calibration for the 360-degree Reality View orbital camera.

    At theta_rad = 0, the camera sits behind the ego vehicle looking forward (+X).
    Clamps radius to [4.5, 22.0]m, pitch_deg to [-82.0, -6.0] deg, and enforces z >= 0.65m above asphalt.
    """
    radius = float(np.clip(radius, 4.5, 22.0))
    pitch_deg = float(np.clip(pitch_deg, -82.0, -6.0))
    pitch_down = math.radians(-pitch_deg)
    horiz_dist = radius * math.cos(pitch_down)
    vert_height = radius * math.sin(pitch_down)

    tx, ty, tz = target
    cam_pos = np.array(
        [
            tx - horiz_dist * math.cos(theta_rad),
            ty - horiz_dist * math.sin(theta_rad),
            max(0.65, tz + vert_height),
        ],
        dtype=np.float64,
    )
    target_vec = np.array([tx, ty, tz], dtype=np.float64)
    z_cam = target_vec - cam_pos
    z_cam /= np.linalg.norm(z_cam) + 1e-8

    world_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    x_cam = np.cross(z_cam, world_up)
    norm_x = np.linalg.norm(x_cam)
    if norm_x < 1e-6:
        x_cam = np.array([0.0, -1.0, 0.0], dtype=np.float64)
    else:
        x_cam /= norm_x
    y_cam = np.cross(z_cam, x_cam)

    R_cam_from_ego = np.stack([x_cam, y_cam, z_cam], axis=0)
    t_cam = -R_cam_from_ego @ cam_pos

    T = np.eye(4, dtype=np.float32)
    T[:3, :3] = R_cam_from_ego.astype(np.float32)
    T[:3, 3] = t_cam.astype(np.float32)

    K = intrinsics_from_fov(width, height, fov_deg)
    return CameraCalibration(
        name=f"orbital_{math.degrees(theta_rad):.1f}",
        K=K,
        T_cam_from_ego=T,
        width=width,
        height=height,
    )


def compute_static_camera_rays(
    calibs: Sequence[CameraCalibration],
    feat_h: int,
    feat_w: int,
) -> torch.Tensor:
    """Precompute ego-frame 3D ray origin + unit direction per feature patch.

    Returns:
        Tensor of shape [N_cam, feat_h, feat_w, 6] containing [ox, oy, oz, dx, dy, dz].
    """
    rays_per_cam = []
    # Normalized pixel centers in feature grid
    ys = (np.arange(feat_h, dtype=np.float32) + 0.5) / feat_h
    xs = (np.arange(feat_w, dtype=np.float32) + 0.5) / feat_w
    grid_y, grid_x = np.meshgrid(ys, xs, indexing="ij")

    for calib in calibs:
        u = grid_x * calib.width
        v = grid_y * calib.height
        ones = np.ones_like(u)
        pixels = np.stack([u, v, ones], axis=-1)  # [Hf, Wf, 3]

        K_inv = np.linalg.inv(calib.K.astype(np.float64)).astype(np.float32)
        dirs_cam = pixels @ K_inv.T  # [Hf, Wf, 3]

        T_ego_cam = calib.T_ego_from_cam
        R_ego_cam = T_ego_cam[:3, :3]
        origin_ego = T_ego_cam[:3, 3]

        dirs_ego = dirs_cam @ R_ego_cam.T
        norms = np.linalg.norm(dirs_ego, axis=-1, keepdims=True) + 1e-8
        dirs_ego = dirs_ego / norms

        origins = np.broadcast_to(origin_ego[None, None, :], dirs_ego.shape).copy()
        rays = np.concatenate([origins, dirs_ego], axis=-1)  # [Hf, Wf, 6]
        rays_per_cam.append(rays)

    return torch.from_numpy(np.stack(rays_per_cam, axis=0)).float()


def project_points_ego_to_image(
    points_ego: np.ndarray,
    calib: CameraCalibration,
    min_depth: float = 0.2,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Project [N, 3] ego-frame points into image pixel coordinates (u, v).

    Returns:
        uv: [N, 2] float32 pixel coordinates
        depth: [N] float32 depth along camera Z
        valid: [N] bool mask where depth > min_depth and within image bounds
    """
    pts = np.asarray(points_ego, dtype=np.float32)
    R = calib.T_cam_from_ego[:3, :3]
    t = calib.T_cam_from_ego[:3, 3]
    pts_cam = pts @ R.T + t[None, :]
    depth = pts_cam[:, 2]

    safe_z = np.where(depth > min_depth, depth, min_depth)
    proj = (pts_cam / safe_z[:, None]) @ calib.K.T
    uv = proj[:, :2]
    valid = (
        (depth > min_depth)
        & (uv[:, 0] >= 0.0)
        & (uv[:, 0] < calib.width)
        & (uv[:, 1] >= 0.0)
        & (uv[:, 1] < calib.height)
    )
    return uv, depth, valid


def relative_pose_se3(pose_src: np.ndarray, pose_dst: np.ndarray) -> np.ndarray:
    """Compute 4x4 transform T_dst_from_src mapping points from src ego frame to dst ego frame.

    Both pose_src and pose_dst are 4x4 world_from_ego poses.
    """
    return (np.linalg.inv(pose_dst.astype(np.float64)) @ pose_src.astype(np.float64)).astype(
        np.float32
    )


def load_sensor_rig(
    sensors_yaml: str | Path = "configs/sensors.yaml",
    preset: str | None = None,
) -> tuple[list[CameraCalibration], dict]:
    """Load camera calibrations and orbital config from YAML."""
    with open(sensors_yaml, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    h, w = cfg["image_size"]
    preset_name = preset or cfg["default_preset"]
    cam_defs = cfg["presets"][preset_name]["cameras"]

    calibs: list[CameraCalibration] = []
    for c in cam_defs:
        K = intrinsics_from_fov(w, h, float(c["fov_deg"]))
        x, y, z = c["pos_xyz"]
        roll, pitch, yaw = c["rpy_deg"]
        T = extrinsics_from_ego_pose(x, y, z, roll, pitch, yaw)
        calibs.append(
            CameraCalibration(
                name=c["name"],
                K=K,
                T_cam_from_ego=T,
                width=w,
                height=h,
            )
        )
    return calibs, cfg["orbital_camera"]

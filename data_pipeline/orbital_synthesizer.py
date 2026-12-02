"""Zero-collection Reality View 360 supervision from existing 6-camera datasets.

Two complementary supervision sources requiring zero new simulator runs:
1. Pseudo-Orbital Splatting: unprojects existing 6 RGB+Depth views into ego 3D colored point cloud
   and splats into the virtual orbital camera (R=11m, pitch=-28 deg, theta) with a visibility mask.
2. Held-Out Camera NVS: holds out 1 of the 6 real cameras as an artifact-free target view.
"""

from __future__ import annotations

import math

import numpy as np

from data_pipeline.schema import FrameSample
from models.geometry import CameraCalibration, orbital_camera_calibration


class PseudoOrbitalSynthesizer:
    """Vectorized 3D point-cloud reprojector from 6 RGB+Depth cameras to any orbital angle theta."""

    def __init__(
        self,
        orbital_radius: float = 11.0,
        orbital_pitch_deg: float = -28.0,
        orbital_fov_deg: float = 60.0,
        width: int = 512,
        height: int = 288,
        pixel_stride: int = 2,
        max_depth_m: float = 85.0,
        splat_radius: int = 1,
    ) -> None:
        self.orbital_radius = orbital_radius
        self.orbital_pitch_deg = orbital_pitch_deg
        self.orbital_fov_deg = orbital_fov_deg
        self.width = width
        self.height = height
        self.pixel_stride = max(1, pixel_stride)
        self.max_depth_m = max_depth_m
        self.splat_radius = splat_radius

    def synthesize(
        self,
        rgb_6cam: np.ndarray,
        depth_6cam: np.ndarray,
        calibs: list[CameraCalibration],
        theta_rad: float,
        pitch_deg: float | None = None,
        radius: float | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Render pseudo-orbital RGB [H, W, 3] uint8 and visibility mask [H, W] float32."""
        orb_calib = orbital_camera_calibration(
            theta_rad=theta_rad,
            radius=self.orbital_radius if radius is None else float(radius),
            pitch_deg=self.orbital_pitch_deg if pitch_deg is None else float(pitch_deg),
            fov_deg=self.orbital_fov_deg,
            width=self.width,
            height=self.height,
        )

        pts_ego_list = []
        cols_list = []
        s = self.pixel_stride

        for i in range(min(len(calibs), rgb_6cam.shape[0])):
            calib = calibs[i]
            rgb = rgb_6cam[i]
            depth = depth_6cam[i]
            h, w = depth.shape[:2]

            ys = np.arange(0, h, s, dtype=np.float32)
            xs = np.arange(0, w, s, dtype=np.float32)
            grid_y, grid_x = np.meshgrid(ys, xs, indexing="ij")

            d_sub = depth[::s, ::s].reshape(-1)
            rgb_sub = rgb[::s, ::s].reshape(-1, 3)

            valid = (d_sub > 0.4) & (d_sub < self.max_depth_m) & np.isfinite(d_sub)
            if not np.any(valid):
                continue

            u = grid_x.reshape(-1)[valid]
            v = grid_y.reshape(-1)[valid]
            d = d_sub[valid]
            cols = rgb_sub[valid]

            K_inv = np.linalg.inv(calib.K.astype(np.float64)).astype(np.float32)
            pix = np.stack([u, v, np.ones_like(u)], axis=-1)
            pts_cam = (pix @ K_inv.T) * d[:, None]

            T_ego_cam = calib.T_ego_from_cam
            pts_ego = pts_cam @ T_ego_cam[:3, :3].T + T_ego_cam[:3, 3][None, :]
            pts_ego_list.append(pts_ego)
            cols_list.append(cols)

        out_rgb = np.zeros((self.height, self.width, 3), dtype=np.uint8)
        out_mask = np.zeros((self.height, self.width), dtype=np.float32)
        if not pts_ego_list:
            return out_rgb, out_mask

        all_pts = np.concatenate(pts_ego_list, axis=0)
        all_cols = np.concatenate(cols_list, axis=0)

        R_orb = orb_calib.T_cam_from_ego[:3, :3]
        t_orb = orb_calib.T_cam_from_ego[:3, 3]
        pts_orb = all_pts @ R_orb.T + t_orb[None, :]
        z = pts_orb[:, 2]
        in_front = z > 0.5
        if not np.any(in_front):
            return out_rgb, out_mask

        pts_orb = pts_orb[in_front]
        z = z[in_front]
        all_cols = all_cols[in_front]

        uv = (pts_orb / z[:, None]) @ orb_calib.K.T
        ui = np.rint(uv[:, 0]).astype(np.int32)
        vi = np.rint(uv[:, 1]).astype(np.int32)

        in_bounds = (ui >= 0) & (ui < self.width) & (vi >= 0) & (vi < self.height)
        ui, vi, z, all_cols = ui[in_bounds], vi[in_bounds], z[in_bounds], all_cols[in_bounds]

        # Sort far-to-near so nearer points naturally overwrite farther points
        order = np.argsort(-z)
        ui, vi, all_cols = ui[order], vi[order], all_cols[order]

        r = self.splat_radius
        for dy in range(-r, r + 1):
            for dx in range(-r, r + 1):
                ux = np.clip(ui + dx, 0, self.width - 1)
                vy = np.clip(vi + dy, 0, self.height - 1)
                out_rgb[vy, ux] = all_cols
                out_mask[vy, ux] = 1.0

        return out_rgb, out_mask


def make_heldout_nvs_pair(
    frame: FrameSample,
    heldout_idx: int | None = None,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, float, np.ndarray, np.ndarray]:
    """Hold out 1 real camera as clean Novel View Synthesis target conditioned on its ego yaw.

    Returns:
        (masked_6cam_rgb, target_theta_rad, target_rgb, valid_mask_ones)
    """
    if rng is None:
        rng = np.random.default_rng()
    idx = int(rng.integers(0, len(frame.calibs))) if heldout_idx is None else heldout_idx

    masked_cams = frame.rgb_6cam.copy()
    target_rgb = frame.rgb_6cam[idx].copy()
    masked_cams[idx] = 0

    # Derive camera optical forward direction in ego XY to compute yaw theta
    T_ego_cam = frame.calibs[idx].T_ego_from_cam
    fwd_ego = T_ego_cam[:3, :3] @ np.array([0.0, 0.0, 1.0], dtype=np.float32)
    theta_rad = float(math.atan2(fwd_ego[1], fwd_ego[0]))

    valid_mask = np.ones((target_rgb.shape[0], target_rgb.shape[1]), dtype=np.float32)
    return masked_cams, theta_rad, target_rgb, valid_mask

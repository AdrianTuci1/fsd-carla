"""Module 4: Deterministic Geometric Overlay (< 1 ms) for Reality View.

Projects predicted trajectory ribbon + directional arrows + a lightweight 3D ego car mesh
with steering front wheels and glowing brake lights onto any generated 512x288 orbital frame.
"""

from __future__ import annotations

import math
import time
from typing import Sequence

import cv2
import numpy as np

from models.geometry import CameraCalibration, orbital_camera_calibration, project_points_ego_to_image


def _box_faces(
    cx: float,
    cy: float,
    cz: float,
    lx: float,
    wy: float,
    hz: float,
    color_rgb: tuple[int, int, int],
    yaw_rad: float = 0.0,
) -> list[tuple[np.ndarray, tuple[int, int, int]]]:
    """Generate 6 quad faces of an oriented 3D box in ego frame."""
    hx, hy, hz2 = lx * 0.5, wy * 0.5, hz * 0.5
    local = np.array(
        [
            [-hx, -hy, -hz2],
            [+hx, -hy, -hz2],
            [+hx, +hy, -hz2],
            [-hx, +hy, -hz2],
            [-hx, -hy, +hz2],
            [+hx, -hy, +hz2],
            [+hx, +hy, +hz2],
            [-hx, +hy, +hz2],
        ],
        dtype=np.float32,
    )
    if abs(yaw_rad) > 1e-5:
        c, s = math.cos(yaw_rad), math.sin(yaw_rad)
        R = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32)
        local = local @ R.T
    pts = local + np.array([cx, cy, cz], dtype=np.float32)

    face_indices = [
        ([0, 1, 2, 3], 0.65),  # bottom
        ([4, 5, 6, 7], 1.00),  # top (brightest)
        ([0, 1, 5, 4], 0.80),  # right
        ([2, 3, 7, 6], 0.80),  # left
        ([1, 2, 6, 5], 0.90),  # front
        ([3, 0, 4, 7], 0.72),  # rear
    ]
    faces = []
    for idx, shade in face_indices:
        shaded = tuple(int(min(255, max(0, ch * shade))) for ch in color_rgb)
        faces.append((pts[idx], shaded))
    return faces


class OverlayRenderer:
    """Sub-millisecond 3D trajectory ribbon + directional chevron + 3D car overlay renderer."""

    def __init__(
        self,
        orbital_radius: float = 11.0,
        orbital_pitch_deg: float = -28.0,
        orbital_fov_deg: float = 60.0,
        width: int = 512,
        height: int = 288,
        lane_half_width_m: float = 0.88,
    ) -> None:
        self.orbital_radius = orbital_radius
        self.orbital_pitch_deg = orbital_pitch_deg
        self.orbital_fov_deg = orbital_fov_deg
        self.width = width
        self.height = height
        self.lane_half_width_m = lane_half_width_m

    def _status_color_rgb(self, brake: float, target_speed: float) -> tuple[int, int, int]:
        if brake > 0.25 or target_speed < 0.5:
            return (245, 70, 85)    # Braking / Red light stop
        if target_speed < 4.0:
            return (250, 190, 55)   # Slowing / Turning
        return (56, 215, 255)       # Autonomous cruising (Tesla/Waymo cyan)

    def render_trajectory_ribbon(
        self,
        frame_rgb: np.ndarray,
        waypoints_ego: np.ndarray,
        calib: CameraCalibration,
        brake: float = 0.0,
        target_speed: float = 8.0,
    ) -> np.ndarray:
        """Project predicted [N, 2] ego waypoints as a translucent ground ribbon + chevron arrows."""
        wps = np.asarray(waypoints_ego, dtype=np.float32)
        if len(wps) < 2:
            return frame_rgb

        # Prepend vehicle front bumper anchor (1.8m ahead) so ribbon flows naturally out of car
        pts_2d = np.vstack([np.array([[1.8, 0.0]], dtype=np.float32), wps])
        tangents = np.zeros_like(pts_2d)
        tangents[:-1] = pts_2d[1:] - pts_2d[:-1]
        tangents[-1] = tangents[-2]
        norms = np.linalg.norm(tangents, axis=-1, keepdims=True) + 1e-6
        tangents /= norms
        # Left normal (-ty, tx)
        normals = np.stack([-tangents[:, 1], tangents[:, 0]], axis=-1)

        tapers = np.linspace(1.0, 0.72, len(pts_2d), dtype=np.float32)[:, None]
        left_xy = pts_2d + normals * self.lane_half_width_m * tapers
        right_xy = pts_2d - normals * self.lane_half_width_m * tapers

        left_3d = np.column_stack([left_xy, np.full(len(pts_2d), 0.04, dtype=np.float32)])
        right_3d = np.column_stack([right_xy, np.full(len(pts_2d), 0.04, dtype=np.float32)])
        center_3d = np.column_stack([pts_2d, np.full(len(pts_2d), 0.06, dtype=np.float32)])

        uv_l, z_l, _ = project_points_ego_to_image(left_3d, calib)
        uv_r, z_r, _ = project_points_ego_to_image(right_3d, calib)
        uv_c, z_c, _ = project_points_ego_to_image(center_3d, calib)

        valid_mask = (z_l > 0.3) & (z_r > 0.3) & (z_c > 0.3)
        if np.count_nonzero(valid_mask) < 2:
            return frame_rgb

        uv_l = uv_l[valid_mask]
        uv_r = uv_r[valid_mask]
        uv_c = uv_c[valid_mask]
        tangents_v = tangents[valid_mask]
        normals_v = normals[valid_mask]
        pts_v = pts_2d[valid_mask]

        poly_pts = np.vstack([uv_l, uv_r[::-1]]).astype(np.int32)
        color = self._status_color_rgb(brake, target_speed)

        overlay = frame_rgb.copy()
        cv2.fillPoly(overlay, [poly_pts], color)
        cv2.addWeighted(overlay, 0.36, frame_rgb, 0.64, 0.0, dst=frame_rgb)

        # Crisp edge rails
        cv2.polylines(frame_rgb, [uv_l.astype(np.int32)], False, color, 2, cv2.LINE_AA)
        cv2.polylines(frame_rgb, [uv_r.astype(np.int32)], False, color, 2, cv2.LINE_AA)

        # Directional chevron arrows at every 2nd waypoint
        for idx in range(1, len(pts_v), 2):
            tip = np.array([[pts_v[idx, 0] + 0.55 * tangents_v[idx, 0], pts_v[idx, 1] + 0.55 * tangents_v[idx, 1], 0.08]], dtype=np.float32)
            wing_l = np.array([[pts_v[idx, 0] - 0.25 * tangents_v[idx, 0] + 0.42 * normals_v[idx, 0], pts_v[idx, 1] - 0.25 * tangents_v[idx, 1] + 0.42 * normals_v[idx, 1], 0.08]], dtype=np.float32)
            wing_r = np.array([[pts_v[idx, 0] - 0.25 * tangents_v[idx, 0] - 0.42 * normals_v[idx, 0], pts_v[idx, 1] - 0.25 * tangents_v[idx, 1] - 0.42 * normals_v[idx, 1], 0.08]], dtype=np.float32)
            chev_3d = np.vstack([wing_l, tip, wing_r])
            uv_ch, z_ch, _ = project_points_ego_to_image(chev_3d, calib)
            if np.all(z_ch > 0.3):
                cv2.polylines(frame_rgb, [uv_ch.astype(np.int32)], False, (255, 255, 255), 2, cv2.LINE_AA)

        return frame_rgb

    def render_ego_car_3d(
        self,
        frame_rgb: np.ndarray,
        calib: CameraCalibration,
        steer: float = 0.0,
        brake: float = 0.0,
    ) -> np.ndarray:
        """Render a clean, shaded 3D sedan mesh in the center with steered front wheels & brake lights."""
        steer_rad = float(np.clip(steer, -1.0, 1.0)) * 0.55  # max ~31.5 deg wheel lock
        faces: list[tuple[np.ndarray, tuple[int, int, int]]] = []

        # Lower body chassis + cabin + windshield accent
        faces.extend(_box_faces(0.0, 0.0, 0.52, 4.45, 1.88, 0.62, (228, 234, 244)))
        faces.extend(_box_faces(-0.22, 0.0, 1.04, 2.35, 1.56, 0.52, (210, 218, 232)))
        faces.extend(_box_faces(-0.22, 0.0, 1.05, 2.15, 1.48, 0.38, (45, 58, 78)))

        # 4 wheels (front-left, front-right steer; rear-left, rear-right fixed)
        wheel_color = (34, 38, 44)
        faces.extend(_box_faces(1.42, 0.92, 0.34, 0.68, 0.24, 0.68, wheel_color, yaw_rad=steer_rad))
        faces.extend(_box_faces(1.42, -0.92, 0.34, 0.68, 0.24, 0.68, wheel_color, yaw_rad=steer_rad))
        faces.extend(_box_faces(-1.42, 0.92, 0.34, 0.68, 0.24, 0.68, wheel_color, yaw_rad=0.0))
        faces.extend(_box_faces(-1.42, -0.92, 0.34, 0.68, 0.24, 0.68, wheel_color, yaw_rad=0.0))

        # Rear brake lights
        tail_color = (255, 35, 45) if brake > 0.1 else (120, 25, 30)
        faces.extend(_box_faces(-2.23, 0.66, 0.62, 0.08, 0.36, 0.14, tail_color))
        faces.extend(_box_faces(-2.23, -0.66, 0.62, 0.08, 0.36, 0.14, tail_color))

        # Headlights
        faces.extend(_box_faces(2.23, 0.66, 0.58, 0.08, 0.32, 0.12, (235, 245, 255)))
        faces.extend(_box_faces(2.23, -0.66, 0.58, 0.08, 0.32, 0.12, (235, 245, 255)))

        # Painter's algorithm sort by camera-space depth of each face centroid
        R = calib.T_cam_from_ego[:3, :3]
        t = calib.T_cam_from_ego[:3, 3]
        sortable = []
        for verts, col in faces:
            uv, depth, _ = project_points_ego_to_image(verts, calib)
            if np.any(depth <= 0.2):
                continue
            centroid_cam = (verts.mean(axis=0) @ R.T) + t
            sortable.append((float(centroid_cam[2]), uv.astype(np.int32), col))

        sortable.sort(key=lambda item: item[0], reverse=True)
        for _, poly, col in sortable:
            cv2.fillConvexPoly(frame_rgb, poly, col, cv2.LINE_AA)
            cv2.polylines(frame_rgb, [poly], True, (25, 30, 38), 1, cv2.LINE_AA)

        return frame_rgb

    def render(
        self,
        frame_rgb: np.ndarray,
        waypoints_ego: np.ndarray,
        theta_rad: float,
        steer: float = 0.0,
        brake: float = 0.0,
        target_speed: float = 8.0,
    ) -> tuple[np.ndarray, float]:
        """Apply deterministic trajectory + 3D car overlay on a 512x288 RGB frame.

        Returns:
            (composited_rgb_uint8, elapsed_ms)
        """
        t0 = time.perf_counter()
        out = frame_rgb.copy()
        calib = orbital_camera_calibration(
            theta_rad=theta_rad,
            radius=self.orbital_radius,
            pitch_deg=self.orbital_pitch_deg,
            fov_deg=self.orbital_fov_deg,
            width=out.shape[1],
            height=out.shape[0],
        )
        out = self.render_trajectory_ribbon(out, waypoints_ego, calib, brake=brake, target_speed=target_speed)
        out = self.render_ego_car_3d(out, calib, steer=steer, brake=brake)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return out, elapsed_ms

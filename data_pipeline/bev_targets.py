"""BEV semantic & velocity rasterizer converting 3D ego agents & route into [4, 64, 64] training targets."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Sequence

import cv2
import numpy as np

from models.geometry import BEV_GRID_SIZE, BEV_X_RANGE, BEV_Y_RANGE

if TYPE_CHECKING:
    from data_pipeline.schema import AgentBox3D

_CATEGORY_TO_CHANNEL = {
    "vehicle": 0,
    "pedestrian": 1,
    "obstacle": 2,
}


def ego_xy_to_bev_px(
    x: float,
    y: float,
    grid_size: int = BEV_GRID_SIZE,
    x_range: tuple[float, float] = BEV_X_RANGE,
    y_range: tuple[float, float] = BEV_Y_RANGE,
) -> tuple[float, float]:
    """Map ISO ego (x fwd, y left) to BEV image pixel (col, row).

    Convention: row 0 is +x_max (top = far ahead), col 0 is +y_max (left = ego left).
    """
    x_min, x_max = x_range
    y_min, y_max = y_range
    row = (x_max - x) / (x_max - x_min) * (grid_size - 1)
    col = (y_max - y) / (y_max - y_min) * (grid_size - 1)
    return float(col), float(row)


def rasterize_bev_targets(
    agents: Sequence[AgentBox3D],
    route_waypoints: np.ndarray,
    expert_waypoints: np.ndarray,
    grid_size: int = BEV_GRID_SIZE,
    x_range: tuple[float, float] = BEV_X_RANGE,
    y_range: tuple[float, float] = BEV_Y_RANGE,
) -> dict[str, np.ndarray]:
    """Rasterize vehicles, pedestrians, obstacles, drivable corridor, velocities & hazard flags.

    Returns dict with:
        bev_semantic: [4, G, G] float32 (ch0=vehicle, ch1=pedestrian, ch2=obstacle, ch3=drivable)
        bev_velocity: [2, G, G] float32 (vx, vy in m/s)
        bev_vel_mask: [1, G, G] float32 (1 where dynamic agent velocity is defined)
        hazard_obstacle: float32 scalar
        hazard_pedestrian: float32 scalar
    """
    sem = np.zeros((4, grid_size, grid_size), dtype=np.float32)
    vel = np.zeros((2, grid_size, grid_size), dtype=np.float32)
    vel_mask = np.zeros((1, grid_size, grid_size), dtype=np.float32)

    # Channel 3: Drivable corridor rasterized along ego -> expert/route polyline
    corridor = np.zeros((grid_size, grid_size), dtype=np.uint8)
    for poly_pts in (route_waypoints, expert_waypoints):
        if poly_pts is None or len(poly_pts) == 0:
            continue
        pts = np.vstack([np.array([[0.0, 0.0]], dtype=np.float32), np.asarray(poly_pts, dtype=np.float32)])
        px_pts = np.array(
            [ego_xy_to_bev_px(float(p[0]), float(p[1]), grid_size, x_range, y_range) for p in pts],
            dtype=np.int32,
        )
        cv2.polylines(corridor, [px_pts], isClosed=False, color=1, thickness=4)
    sem[3] = corridor.astype(np.float32)

    hazard_obs = 0.0
    hazard_ped = 0.0

    for ag in agents:
        ch = _CATEGORY_TO_CHANNEL.get(ag.category, 2)
        if not (x_range[0] - 4.0 <= ag.x <= x_range[1] + 4.0 and y_range[0] - 4.0 <= ag.y <= y_range[1] + 4.0):
            continue

        if ag.category in ("vehicle", "obstacle") and (0.0 <= ag.x <= 18.0) and (abs(ag.y) < 2.2):
            hazard_obs = 1.0
        if ag.category == "pedestrian" and (-2.0 <= ag.x <= 20.0) and (abs(ag.y) < 4.5):
            hazard_ped = 1.0

        if ag.category == "pedestrian":
            # Guarantee >= 2px radius so small pedestrians are never lost on 64x64 grid
            col, row = ego_xy_to_bev_px(ag.x, ag.y, grid_size, x_range, y_range)
            canvas = np.zeros((grid_size, grid_size), dtype=np.uint8)
            cv2.circle(canvas, (int(round(col)), int(round(row))), radius=2, color=1, thickness=-1)
        else:
            hl = max(0.4, ag.length * 0.5)
            hw = max(0.35, ag.width * 0.5)
            c, s = math.cos(ag.yaw), math.sin(ag.yaw)
            local_corners = np.array(
                [[hl, hw], [hl, -hw], [-hl, -hw], [-hl, hw]], dtype=np.float32
            )
            R = np.array([[c, -s], [s, c]], dtype=np.float32)
            ego_corners = local_corners @ R.T + np.array([ag.x, ag.y], dtype=np.float32)
            px_poly = np.array(
                [ego_xy_to_bev_px(float(p[0]), float(p[1]), grid_size, x_range, y_range) for p in ego_corners],
                dtype=np.int32,
            )
            canvas = np.zeros((grid_size, grid_size), dtype=np.uint8)
            cv2.fillConvexPoly(canvas, px_poly, color=1)

        mask_bool = canvas > 0
        sem[ch, mask_bool] = 1.0
        if ag.category in ("vehicle", "pedestrian"):
            vel[0, mask_bool] = float(ag.vx)
            vel[1, mask_bool] = float(ag.vy)
            vel_mask[0, mask_bool] = 1.0

    return {
        "bev_semantic": sem,
        "bev_velocity": vel,
        "bev_vel_mask": vel_mask,
        "hazard_obstacle": np.float32(hazard_obs),
        "hazard_pedestrian": np.float32(hazard_ped),
    }


def rasterize_nav_map(
    route_waypoints: np.ndarray,
    grid_size: int = BEV_GRID_SIZE,
    x_range: tuple[float, float] = BEV_X_RANGE,
    y_range: tuple[float, float] = BEV_Y_RANGE,
) -> np.ndarray:
    """Rasterize GPS navigation route polyline into [1, G, G] BEV map channel."""
    nav = np.zeros((grid_size, grid_size), dtype=np.uint8)
    if route_waypoints is not None and len(route_waypoints) > 0:
        pts = np.vstack(
            [np.array([[0.0, 0.0]], dtype=np.float32), np.asarray(route_waypoints, dtype=np.float32)]
        )
        px_pts = np.array(
            [ego_xy_to_bev_px(float(p[0]), float(p[1]), grid_size, x_range, y_range) for p in pts],
            dtype=np.int32,
        )
        cv2.polylines(nav, [px_pts], isClosed=False, color=1, thickness=3)
    return nav.astype(np.float32)[None, :, :]

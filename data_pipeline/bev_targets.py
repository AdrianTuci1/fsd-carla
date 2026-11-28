"""BEV semantic & velocity rasterizer converting 3D ego agents & route into [4, 64, 64] training targets."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Sequence

import cv2
import numpy as np

from models.geometry import (
    BEV_GRID_SIZE,
    BEV_OUT_SIZE,
    BEV_SEM_CHANNELS,
    BEV_X_RANGE,
    BEV_Y_RANGE,
    BEV_Z_RANGE,
    VOXEL_Z_BINS,
)

if TYPE_CHECKING:
    from data_pipeline.schema import AgentBox3D

_CATEGORY_TO_CHANNEL = {
    "vehicle": 0,
    "pedestrian": 1,
    "obstacle": 2,
    "construction": 4,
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
    sem_size: int = BEV_OUT_SIZE,
    vel_size: int = BEV_GRID_SIZE,
    voxel_z_bins: int = VOXEL_Z_BINS,
    x_range: tuple[float, float] = BEV_X_RANGE,
    y_range: tuple[float, float] = BEV_Y_RANGE,
    z_range: tuple[float, float] = BEV_Z_RANGE,
    map_bev: dict | None = None,
    sem_channels: int = BEV_SEM_CHANNELS,
    gaussian_ped: bool = False,
) -> dict[str, np.ndarray]:
    """Rasterize 256x256 8-ch BEV semantics, 128x128 velocity, and 128x128x8 3D voxel occupancy.

    Channels:
        0=vehicle, 1=pedestrian, 2=obstacle, 3=drivable, 4=construction,
        5=lane_dashed, 6=lane_solid, 7=crosswalk
    """
    sem = np.zeros((sem_channels, sem_size, sem_size), dtype=np.float32)
    vel = np.zeros((2, vel_size, vel_size), dtype=np.float32)
    vel_mask = np.zeros((1, vel_size, vel_size), dtype=np.float32)
    voxel_occ = np.zeros((voxel_z_bins, vel_size, vel_size), dtype=np.float32)

    # Channel 3 (sem) & Z=0 ground surface (voxel_occ): Drivable lanes + corridor
    corridor_sem = np.zeros((sem_size, sem_size), dtype=np.uint8)
    corridor_vox = np.zeros((vel_size, vel_size), dtype=np.uint8)
    if map_bev:
        d_segs = map_bev.get("drivable_lanes")
        if d_segs is not None and len(d_segs) > 0:
            for seg in d_segs:
                p0 = ego_xy_to_bev_px(float(seg[0]), float(seg[1]), sem_size, x_range, y_range)
                p1 = ego_xy_to_bev_px(float(seg[2]), float(seg[3]), sem_size, x_range, y_range)
                lw = float(seg[4]) if len(seg) >= 5 else 3.5
                th_s = max(4, round(lw * sem_size / 48.0))
                cv2.line(corridor_sem, (int(round(p0[0])), int(round(p0[1]))), (int(round(p1[0])), int(round(p1[1]))), 1, thickness=th_s)
                v0 = ego_xy_to_bev_px(float(seg[0]), float(seg[1]), vel_size, x_range, y_range)
                v1 = ego_xy_to_bev_px(float(seg[2]), float(seg[3]), vel_size, x_range, y_range)
                th_v = max(2, round(lw * vel_size / 48.0))
                cv2.line(corridor_vox, (int(round(v0[0])), int(round(v0[1]))), (int(round(v1[0])), int(round(v1[1]))), 1, thickness=th_v)

        if sem_channels >= 6 and map_bev.get("lane_dashed") is not None:
            dash_m = np.zeros((sem_size, sem_size), dtype=np.uint8)
            th_d = max(2, round(2 * sem_size / 256))
            for seg in map_bev["lane_dashed"]:
                p0 = ego_xy_to_bev_px(float(seg[0]), float(seg[1]), sem_size, x_range, y_range)
                p1 = ego_xy_to_bev_px(float(seg[2]), float(seg[3]), sem_size, x_range, y_range)
                cv2.line(dash_m, (int(round(p0[0])), int(round(p0[1]))), (int(round(p1[0])), int(round(p1[1]))), 1, thickness=th_d)
            sem[5] = dash_m.astype(np.float32)

        if sem_channels >= 7 and map_bev.get("lane_solid") is not None:
            solid_m = np.zeros((sem_size, sem_size), dtype=np.uint8)
            th_so = max(2, round(3 * sem_size / 256))
            for seg in map_bev["lane_solid"]:
                p0 = ego_xy_to_bev_px(float(seg[0]), float(seg[1]), sem_size, x_range, y_range)
                p1 = ego_xy_to_bev_px(float(seg[2]), float(seg[3]), sem_size, x_range, y_range)
                cv2.line(solid_m, (int(round(p0[0])), int(round(p0[1]))), (int(round(p1[0])), int(round(p1[1]))), 1, thickness=th_so)
            sem[6] = solid_m.astype(np.float32)

        if sem_channels >= 8 and map_bev.get("crosswalk_polys"):
            cw_m = np.zeros((sem_size, sem_size), dtype=np.uint8)
            for poly in map_bev["crosswalk_polys"]:
                pts_px = np.array(
                    [ego_xy_to_bev_px(float(p[0]), float(p[1]), sem_size, x_range, y_range) for p in poly],
                    dtype=np.int32,
                )
                if len(pts_px) >= 3:
                    cv2.fillPoly(cw_m, [pts_px], 1)
            sem[7] = cw_m.astype(np.float32)

    thick_sem = max(4, round(12 * sem_size / 256))
    thick_vox = max(3, round(6 * vel_size / 128))
    for poly_pts in (route_waypoints, expert_waypoints):
        if poly_pts is None or len(poly_pts) == 0:
            continue
        pts = np.vstack([np.array([[0.0, 0.0]], dtype=np.float32), np.asarray(poly_pts, dtype=np.float32)])
        px_sem = np.array(
            [ego_xy_to_bev_px(float(p[0]), float(p[1]), sem_size, x_range, y_range) for p in pts],
            dtype=np.int32,
        )
        px_vox = np.array(
            [ego_xy_to_bev_px(float(p[0]), float(p[1]), vel_size, x_range, y_range) for p in pts],
            dtype=np.int32,
        )
        cv2.polylines(corridor_sem, [px_sem], isClosed=False, color=1, thickness=thick_sem)
        cv2.polylines(corridor_vox, [px_vox], isClosed=False, color=1, thickness=thick_vox)
    sem[3] = corridor_sem.astype(np.float32)
    voxel_occ[0, corridor_vox > 0] = 1.0

    hazard_obs = 0.0
    hazard_ped = 0.0
    z_min, z_max = z_range
    dz = (z_max - z_min) / max(1, voxel_z_bins)
    canvas_sem = np.zeros((sem_size, sem_size), dtype=np.uint8)
    canvas_vox = np.zeros((vel_size, vel_size), dtype=np.uint8)

    for ag in agents:
        ch = _CATEGORY_TO_CHANNEL.get(ag.category, 2)
        if not (x_range[0] - 4.0 <= ag.x <= x_range[1] + 4.0 and y_range[0] - 4.0 <= ag.y <= y_range[1] + 4.0):
            continue

        if ag.category in ("vehicle", "obstacle", "construction") and (0.0 <= ag.x <= 18.0) and (abs(ag.y) < 2.2):
            hazard_obs = 1.0
        if ag.category == "pedestrian" and (-2.0 <= ag.x <= 20.0) and (abs(ag.y) < 4.5):
            hazard_ped = 1.0

        canvas_sem.fill(0)
        canvas_vox.fill(0)

        if ag.category == "pedestrian" or (ag.category == "construction" and max(ag.length, ag.width) < 1.0):
            # Minimum pixel radius so small pedestrians & construction cones remain sharp on 256/128 grids
            r_sem = max(3, round(5 * sem_size / 256))
            r_vox = max(2, round(2.5 * vel_size / 128))
            cs, rs = ego_xy_to_bev_px(ag.x, ag.y, sem_size, x_range, y_range)
            cv_x, rv_y = ego_xy_to_bev_px(ag.x, ag.y, vel_size, x_range, y_range)
            cv2.circle(canvas_sem, (int(round(cs)), int(round(rs))), radius=r_sem, color=1, thickness=-1)
            cv2.circle(canvas_vox, (int(round(cv_x)), int(round(rv_y))), radius=r_vox, color=1, thickness=-1)
        else:
            hl = max(0.4, ag.length * 0.5)
            hw = max(0.35, ag.width * 0.5)
            c, s = math.cos(ag.yaw), math.sin(ag.yaw)
            local_corners = np.array(
                [[hl, hw], [hl, -hw], [-hl, -hw], [-hl, hw]], dtype=np.float32
            )
            R = np.array([[c, -s], [s, c]], dtype=np.float32)
            ego_corners = local_corners @ R.T + np.array([ag.x, ag.y], dtype=np.float32)
            px_sem = np.array(
                [ego_xy_to_bev_px(float(p[0]), float(p[1]), sem_size, x_range, y_range) for p in ego_corners],
                dtype=np.int32,
            )
            px_vox = np.array(
                [ego_xy_to_bev_px(float(p[0]), float(p[1]), vel_size, x_range, y_range) for p in ego_corners],
                dtype=np.int32,
            )
            cv2.fillConvexPoly(canvas_sem, px_sem, color=1)
            cv2.fillConvexPoly(canvas_vox, px_vox, color=1)

        if ag.category == "pedestrian" and gaussian_ped:
            cs, rs = ego_xy_to_bev_px(ag.x, ag.y, sem_size, x_range, y_range)
            sig = max(1.8, 2.5 * sem_size / 256.0)
            rad = int(math.ceil(3.0 * sig))
            x0, x1 = max(0, int(round(cs)) - rad), min(sem_size, int(round(cs)) + rad + 1)
            y0, y1 = max(0, int(round(rs)) - rad), min(sem_size, int(round(rs)) + rad + 1)
            if x1 > x0 and y1 > y0:
                yy, xx = np.mgrid[y0:y1, x0:x1]
                g_patch = np.exp(-((xx - cs) ** 2 + (yy - rs) ** 2) / (2.0 * sig * sig)).astype(np.float32)
                sem[1, y0:y1, x0:x1] = np.maximum(sem[1, y0:y1, x0:x1], g_patch)
        else:
            sem[ch, canvas_sem > 0] = 1.0
        vox_bool = canvas_vox > 0
        if ag.category in ("vehicle", "pedestrian"):
            vel[0, vox_bool] = float(ag.vx)
            vel[1, vox_bool] = float(ag.vy)
            vel_mask[0, vox_bool] = 1.0

        # Populate overlapping height slices in 3D voxel grid [Z, 128, 128]
        box_z0 = max(z_min, ag.z - max(0.4, ag.height * 0.5))
        box_z1 = min(z_max - 1e-4, ag.z + max(0.4, ag.height * 0.5))
        zi0 = max(0, min(voxel_z_bins - 1, int((box_z0 - z_min) / dz)))
        zi1 = max(zi0, min(voxel_z_bins - 1, int((box_z1 - z_min) / dz)))
        voxel_occ[zi0 : zi1 + 1, vox_bool] = 1.0

    return {
        "bev_semantic": sem,
        "bev_velocity": vel,
        "bev_vel_mask": vel_mask,
        "voxel_occ": voxel_occ,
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
    thick = max(3, round(5 * grid_size / 128))
    if route_waypoints is not None and len(route_waypoints) > 0:
        pts = np.vstack(
            [np.array([[0.0, 0.0]], dtype=np.float32), np.asarray(route_waypoints, dtype=np.float32)]
        )
        px_pts = np.array(
            [ego_xy_to_bev_px(float(p[0]), float(p[1]), grid_size, x_range, y_range) for p in pts],
            dtype=np.int32,
        )
        cv2.polylines(nav, [px_pts], isClosed=False, color=1, thickness=thick)
    return nav.astype(np.float32)[None, :, :]


def rasterize_2d_front_heatmaps(
    tl_2d_pts: Sequence[Sequence[float]] | None,
    ped_2d_pts: Sequence[Sequence[float]] | None,
    hm_hw: tuple[int, int] = (24, 64),
    sigma_px: float = 2.2,
) -> dict[str, np.ndarray]:
    """Rasterize Gaussian 2D heatmaps on upper 62% crop of FRONT camera for TL & pedestrians.

    tl_2d_pts: entries (u_norm in [0,1], v_full_norm in [0,1], state in {1=GRN,2=YEL,3=RED})
    ped_2d_pts: entries (u_norm in [0,1], v_full_norm in [0,1])
    """
    h, w = int(hm_hw[0]), int(hm_hw[1])
    tl_hm = np.zeros((3, h, w), dtype=np.float32)
    ped_hm = np.zeros((1, h, w), dtype=np.float32)
    rad = int(math.ceil(3.0 * sigma_px))

    def _splat(canvas: np.ndarray, cx: float, cy: float) -> None:
        if not (-1.0 <= cx <= w and -1.0 <= cy <= h):
            return
        x0, x1 = max(0, int(round(cx)) - rad), min(w, int(round(cx)) + rad + 1)
        y0, y1 = max(0, int(round(cy)) - rad), min(h, int(round(cy)) + rad + 1)
        if x1 > x0 and y1 > y0:
            yy, xx = np.mgrid[y0:y1, x0:x1]
            g = np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2.0 * sigma_px * sigma_px)).astype(np.float32)
            canvas[y0:y1, x0:x1] = np.maximum(canvas[y0:y1, x0:x1], g)

    for pt in tl_2d_pts or ():
        u_n, v_n, st = float(pt[0]), float(pt[1]), int(pt[2])
        if st in (1, 2, 3) and 0.0 <= v_n <= 0.62:
            _splat(tl_hm[st - 1], u_n * (w - 1), (v_n / 0.62) * (h - 1))

    for pt in ped_2d_pts or ():
        u_n, v_n = float(pt[0]), float(pt[1])
        if 0.0 <= v_n <= 0.62:
            _splat(ped_hm[0], u_n * (w - 1), (v_n / 0.62) * (h - 1))

    return {"tl_2d_hm": tl_hm, "ped_2d_hm": ped_hm}

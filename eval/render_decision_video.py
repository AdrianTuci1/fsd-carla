"""HD FSD Bird's-Eye View + Driving Decision Cockpit Video & Front-Cam Resolution Check."""

from __future__ import annotations

import gzip
import json
import math
import shutil
import subprocess
import tarfile
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np
import torch
import yaml

from data_pipeline.adapters.bench2drive import Bench2DriveAdapter
from data_pipeline.bev_targets import rasterize_nav_map
from data_pipeline.schema import AgentBox3D, FrameSample
from models.geometry import (
    BEV_GRID_SIZE,
    BEV_X_RANGE,
    BEV_Y_RANGE,
    SIGN_LABELS,
    CameraCalibration,
    compute_static_camera_rays,
    project_points_ego_to_image,
    relative_pose_se3,
)
from models.pid_controller import ControlCommand, PurePursuitPID
from models.safety_shield import SafetyOutput, SafetyShield
from training.train_policy import PolicySystem

_NAV_CMD_NAMES = {
    1: "TURN LEFT",
    2: "TURN RIGHT",
    3: "STRAIGHT",
    4: "LANE FOLLOW",
    5: "CHANGE LEFT",
    6: "CHANGE RIGHT",
}

_TL_LABELS = ("NONE", "GREEN", "YELLOW", "RED")
_TL_COLORS_RGB = {
    0: (140, 150, 165),
    1: (50, 225, 110),
    2: (245, 200, 50),
    3: (245, 65, 75),
}

_SHIELD_COLORS = {
    "CLEAR": (42, 185, 95),
    "RED_LIGHT": (235, 55, 65),
    "STOP_SIGN": (245, 70, 80),
    "PEDESTRIAN_IN_PATH": (225, 60, 215),
    "OBSTACLE_IN_PATH": (240, 155, 35),
    "WORK_ZONE": (255, 130, 30),
}


def _bev_xy_to_px(x: float, y: float, panel_w: int, panel_h: int) -> tuple[int, int]:
    """Map ISO ego (x fwd, y left) into BEV panel pixel coordinates (col, row)."""
    x_min, x_max = BEV_X_RANGE
    y_min, y_max = BEV_Y_RANGE
    row = (x_max - x) / (x_max - x_min) * (panel_h - 1)
    col = (y_max - y) / (y_max - y_min) * (panel_w - 1)
    return int(round(col)), int(round(row))


def _draw_dashed_polyline(
    img: np.ndarray,
    pts: Sequence[tuple[int, int]],
    color: tuple[int, int, int],
    thickness: int = 2,
    dash_px: int = 10,
    gap_px: int = 7,
) -> None:
    if len(pts) < 2:
        return
    for i in range(len(pts) - 1):
        p0 = np.array(pts[i], dtype=np.float32)
        p1 = np.array(pts[i + 1], dtype=np.float32)
        seg_len = float(np.linalg.norm(p1 - p0))
        if seg_len < 1e-3:
            continue
        direction = (p1 - p0) / seg_len
        dist = 0.0
        while dist < seg_len:
            d_end = min(dist + dash_px, seg_len)
            a = tuple(np.round(p0 + direction * dist).astype(int))
            b = tuple(np.round(p0 + direction * d_end).astype(int))
            cv2.line(img, a, b, color, thickness, lineType=cv2.LINE_AA)
            dist += dash_px + gap_px


def _draw_front_trajectory_overlay(
    front_rgb: np.ndarray,
    front_calib: CameraCalibration,
    waypoints_ego: np.ndarray,
) -> np.ndarray:
    """Project predicted trajectory corridor onto the upscaled FRONT camera RGB image."""
    out = front_rgb.copy()
    h_out, w_out = out.shape[:2]
    wps = np.vstack([np.array([[2.2, 0.0]], dtype=np.float32), np.asarray(waypoints_ego, dtype=np.float32)])
    if len(wps) < 2:
        return out

    dense_pts = []
    for i in range(len(wps) - 1):
        for s in np.linspace(0.0, 1.0, 5, endpoint=(i == len(wps) - 2)):
            dense_pts.append((1.0 - s) * wps[i] + s * wps[i + 1])
    dense = np.asarray(dense_pts, dtype=np.float32)

    left_edge_ego, right_edge_ego = [], []
    half_w = 0.85
    for i, pt in enumerate(dense):
        nxt = dense[min(i + 1, len(dense) - 1)]
        prv = dense[max(i - 1, 0)]
        t = nxt - prv
        norm = float(np.linalg.norm(t))
        normal = np.array([-t[1], t[0]], dtype=np.float32) / max(norm, 1e-4)
        left_pt = pt + half_w * normal
        right_pt = pt - half_w * normal
        left_edge_ego.append([float(left_pt[0]), float(left_pt[1]), 0.0])
        right_edge_ego.append([float(right_pt[0]), float(right_pt[1]), 0.0])

    center_ego = np.stack([dense[:, 0], dense[:, 1], np.zeros(len(dense), dtype=np.float32)], axis=-1)
    uv_l, d_l, _ = project_points_ego_to_image(np.asarray(left_edge_ego, dtype=np.float32), front_calib)
    uv_r, d_r, _ = project_points_ego_to_image(np.asarray(right_edge_ego, dtype=np.float32), front_calib)
    uv_c, d_c, _ = project_points_ego_to_image(center_ego, front_calib)

    sx = w_out / float(front_calib.width)
    sy = h_out / float(front_calib.height)

    poly_l = [
        (int(round(u * sx)), int(round(v * sy)))
        for (u, v), d in zip(uv_l, d_l)
        if d > 1.8
    ]
    poly_r = [
        (int(round(u * sx)), int(round(v * sy)))
        for (u, v), d in zip(uv_r, d_r)
        if d > 1.8
    ]
    if len(poly_l) >= 2 and len(poly_r) >= 2:
        poly = np.array(poly_l + poly_r[::-1], dtype=np.int32)
        overlay = out.copy()
        cv2.fillPoly(overlay, [poly], (40, 215, 115))
        out = cv2.addWeighted(out, 0.72, overlay, 0.28, 0.0)
        cv2.polylines(out, [np.array(poly_l, dtype=np.int32)], False, (75, 245, 145), 2, lineType=cv2.LINE_AA)
        cv2.polylines(out, [np.array(poly_r, dtype=np.int32)], False, (75, 245, 145), 2, lineType=cv2.LINE_AA)

    center_px = [
        (int(round(u * sx)), int(round(v * sy)))
        for (u, v), d in zip(uv_c, d_c)
        if d > 1.8
    ]
    if len(center_px) >= 2:
        cv2.polylines(out, [np.array(center_px, dtype=np.int32)], False, (220, 255, 235), 2, lineType=cv2.LINE_AA)
    return out


class BEVVisualSmoother:
    """Temporal EMA smoother removing frame-to-frame flicker & speckle jitter in BEV maps."""

    def __init__(self, alpha: float = 0.65) -> None:
        self.alpha = float(alpha)
        self._sem: np.ndarray | None = None
        self._vox: np.ndarray | None = None

    def reset(self) -> None:
        self._sem = None
        self._vox = None

    def smooth(
        self, sem_probs: np.ndarray, vox_probs: np.ndarray | None = None
    ) -> tuple[np.ndarray, np.ndarray | None]:
        if self._sem is None or self._sem.shape != sem_probs.shape:
            self._sem = sem_probs.astype(np.float32).copy()
        else:
            self._sem = self.alpha * sem_probs.astype(np.float32) + (1.0 - self.alpha) * self._sem

        out_vox = vox_probs
        if vox_probs is not None:
            if self._vox is None or self._vox.shape != vox_probs.shape:
                self._vox = vox_probs.astype(np.float32).copy()
            else:
                self._vox = self.alpha * vox_probs.astype(np.float32) + (1.0 - self.alpha) * self._vox
            out_vox = self._vox
        return self._sem.copy(), (out_vox.copy() if out_vox is not None else None)


def _draw_bev_panel(
    panel_w: int,
    panel_h: int,
    pred_sem_probs: np.ndarray,
    gt_agents: Sequence[AgentBox3D],
    route_waypoints: np.ndarray,
    pred_waypoints: np.ndarray,
    gt_waypoints: np.ndarray,
    lookahead_pt: np.ndarray,
    steer: float,
    brake: float,
    pred_vox_probs: np.ndarray | None = None,
    tl_probs: np.ndarray | None = None,
    tl_dist_m: float = -1.0,
) -> np.ndarray:
    """Render an intuitive, true-to-scale HD Bird's-Eye View map with road edges, actors, ego & route."""
    canvas = np.full((panel_h, panel_w, 3), 16, dtype=np.uint8)

    # Subtle metric coordinate grid (every 8m) and forward distance rings
    for xm in range(-16, 49, 8):
        _, ry = _bev_xy_to_px(float(xm), 0.0, panel_w, panel_h)
        color = (42, 46, 56) if xm == 0 else (28, 31, 38)
        cv2.line(canvas, (0, ry), (panel_w - 1, ry), color, 1)
        if xm > 0:
            cv2.putText(canvas, f"+{xm}m", (8, max(14, ry - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (110, 120, 138), 1)
    for ym in (-16, -8, 0, 8, 16):
        cx, _ = _bev_xy_to_px(0.0, float(ym), panel_w, panel_h)
        cv2.line(canvas, (cx, 0), (cx, panel_h - 1), (28, 31, 38), 1)

    ego_cx, ego_ry = _bev_xy_to_px(0.0, 0.0, panel_w, panel_h)
    px_per_m = panel_h / float(BEV_X_RANGE[1] - BEV_X_RANGE[0])
    for r_m in (10, 20, 30, 40):
        cv2.circle(canvas, (ego_cx, ego_ry), int(round(r_m * px_per_m)), (32, 36, 46), 1, lineType=cv2.LINE_AA)

    # Smooth upsampled BEV masks from 256x256 -> (panel_h, panel_w) with Gaussian pre-filter
    c_sem, g_h, g_w = pred_sem_probs.shape
    up_sem = np.stack(
        [
            cv2.resize(
                cv2.GaussianBlur(pred_sem_probs[c].astype(np.float32), (3, 3), 0.7),
                (panel_w, panel_h),
                interpolation=cv2.INTER_LINEAR,
            )
            for c in range(c_sem)
        ],
        axis=0,
    )

    # 1. Clean Vectorized Drivable Road Corridor (morphological open/close + smoothed polygon contours)
    road_mask = (up_sem[3] > 0.42).astype(np.uint8)
    road_mask = cv2.morphologyEx(road_mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    road_mask = cv2.morphologyEx(road_mask, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    road_contours, _ = cv2.findContours(road_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    clean_road = np.zeros_like(road_mask)
    smooth_road_cnts = []
    for rc in road_contours:
        if cv2.contourArea(rc) >= 180.0:
            approx = cv2.approxPolyDP(rc, 2.5, True)
            smooth_road_cnts.append(approx)
            cv2.fillPoly(clean_road, [approx], 1)
    road_overlay = canvas.copy()
    road_overlay[clean_road > 0] = (32, 60, 106)
    canvas = cv2.addWeighted(canvas, 0.45, road_overlay, 0.55, 0.0)
    if smooth_road_cnts:
        cv2.drawContours(canvas, smooth_road_cnts, -1, (90, 160, 240), 2, lineType=cv2.LINE_AA)

    # 1b. Anti-Noise Vectorized Crosswalks (ch7), Dashed White Lanes (ch5), Solid Yellow Lines (ch6)
    if c_sem >= 8:
        sx_p = panel_w / float(max(1, g_w - 1))
        sy_p = panel_h / float(max(1, g_h - 1))

        # Crosswalks: morphological clean + road-masked contours to eliminate side zebra artifacts
        cw_raw = ((up_sem[7] > 0.62).astype(np.uint8) & clean_road)
        cw_raw = cv2.morphologyEx(cw_raw, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        cw_raw = cv2.morphologyEx(cw_raw, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
        cw_cnts, _ = cv2.findContours(cw_raw, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cw_clean = np.zeros_like(cw_raw)
        for cwc in cw_cnts:
            area_cw = cv2.contourArea(cwc)
            if 180.0 <= area_cw <= 12000.0:
                cv2.fillPoly(cw_clean, [cv2.approxPolyDP(cwc, 2.0, True)], 1)
        if cw_clean.any():
            zebra = ((np.arange(panel_h)[:, None] // 7) % 2 == 0).astype(np.uint8)
            cw_tint = canvas.copy()
            cw_tint[(cw_clean & zebra) > 0] = (205, 238, 255)
            canvas = cv2.addWeighted(canvas, 0.40, cw_tint, 0.60, 0.0)

        road_small = cv2.resize(cv2.dilate(clean_road, np.ones((15, 15), np.uint8)), (g_w, g_h), interpolation=cv2.INTER_NEAREST)

        # Dashed white lanes on native 256x256 -> smooth anti-aliased polylines (road-masked)
        d_bin = (cv2.GaussianBlur(pred_sem_probs[5].astype(np.float32), (3, 3), 0.6) >= 0.48).astype(np.uint8)
        d_bin = cv2.morphologyEx(d_bin, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)) & (road_small > 0).astype(np.uint8)
        d_cnts, _ = cv2.findContours(d_bin, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for dc in d_cnts:
            if cv2.arcLength(dc, False) < 12.0:
                continue
            eps = max(1.2, 0.015 * cv2.arcLength(dc, True))
            approx = cv2.approxPolyDP(dc, eps, False).reshape(-1, 2)
            pts_p = [(int(round(p[0] * sx_p)), int(round(p[1] * sy_p))) for p in approx]
            if len(pts_p) >= 2:
                _draw_dashed_polyline(canvas, pts_p, (215, 228, 245), thickness=2, dash_px=10, gap_px=8)

        # Solid yellow lines -> smooth anti-aliased polylines via minAreaRect spine / approxPolyDP (road-masked)
        s_bin = (cv2.GaussianBlur(pred_sem_probs[6].astype(np.float32), (3, 3), 0.6) >= 0.50).astype(np.uint8)
        s_bin = cv2.morphologyEx(s_bin, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
        s_bin = cv2.morphologyEx(s_bin, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)) & (road_small > 0).astype(np.uint8)
        s_cnts, _ = cv2.findContours(s_bin, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for sc in s_cnts:
            if cv2.arcLength(sc, False) < 16.0:
                continue
            eps = max(1.5, 0.018 * cv2.arcLength(sc, False))
            approx = cv2.approxPolyDP(sc, eps, False).reshape(-1, 2)
            if len(approx) >= 2:
                pts_p = np.array([[int(round(p[0] * sx_p)), int(round(p[1] * sy_p))] for p in approx], dtype=np.int32)
                cv2.polylines(canvas, [pts_p], False, (255, 208, 45), 2, lineType=cv2.LINE_AA)

    # 1c. Elevated 3D Voxel Occupancy overlay (Z > 0.5m bins 1..7, noise-filtered clusters only)
    if pred_vox_probs is not None and pred_vox_probs.shape[0] >= 2:
        elev_raw = (pred_vox_probs[1:].max(axis=0) > 0.60).astype(np.uint8)
        elev_raw = cv2.morphologyEx(elev_raw, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
        n_v, v_lbls, v_stats, _ = cv2.connectedComponentsWithStats(elev_raw, connectivity=8)
        clean_vox = np.zeros_like(elev_raw)
        for vi in range(1, n_v):
            if int(v_stats[vi, cv2.CC_STAT_AREA]) >= 8:
                clean_vox[v_lbls == vi] = 1
        if clean_vox.any():
            up_vox = cv2.resize(clean_vox, (panel_w, panel_h), interpolation=cv2.INTER_LINEAR)
            vox_m = (up_vox > 0.5).astype(np.uint8)
            vox_tint = canvas.copy()
            vox_tint[vox_m > 0] = (75, 165, 230)
            canvas = cv2.addWeighted(canvas, 0.86, vox_tint, 0.14, 0.0)
            vcnts, _ = cv2.findContours(vox_m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(canvas, vcnts, -1, (130, 225, 255), 1, lineType=cv2.LINE_AA)

    # 2. Predicted construction (ch4), obstacles (ch2), vehicles (ch0), pedestrians (ch1) — cleaned & vector-smoothed
    layer_specs = [
        (2, 0.50, 45.0, (235, 145, 30), (255, 195, 95)),    # Obstacles: amber
        (0, 0.50, 60.0, (205, 45, 55), (255, 110, 115)),    # Vehicles: red
        (1, 0.62, 20.0, (215, 45, 205), (255, 135, 245)),   # Pedestrians: magenta
    ]
    if c_sem >= 5:
        layer_specs.insert(0, (4, 0.48, 35.0, (255, 115, 25), (255, 210, 120)))  # Work zone: bright orange
    for ch, thr, min_area, fill_col, edge_col in layer_specs:
        mask = (up_sem[ch] > thr).astype(np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        if ch == 1 and mask.any():
            n_lbl, lbls, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
            filtered_ped = np.zeros_like(mask)
            for li in range(1, n_lbl):
                area = int(stats[li, cv2.CC_STAT_AREA])
                bw = max(1, int(stats[li, cv2.CC_STAT_WIDTH]))
                bh = max(1, int(stats[li, cv2.CC_STAT_HEIGHT]))
                aspect = max(bw / bh, bh / bw)
                if min_area <= area <= 450 and aspect <= 3.5:
                    filtered_ped[lbls == li] = 1
            mask = filtered_ped
        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        smooth_cnts = []
        clean_l = np.zeros_like(mask)
        for cnt in cnts:
            if cv2.contourArea(cnt) < min_area:
                continue
            if ch == 0:
                rect = cv2.minAreaRect(cnt)
                poly = np.int32(cv2.boxPoints(rect))
            else:
                poly = cv2.approxPolyDP(cnt, 2.0, True)
            smooth_cnts.append(poly)
            cv2.fillPoly(clean_l, [poly], 1)
        if clean_l.any():
            tint = canvas.copy()
            tint[clean_l > 0] = fill_col
            canvas = cv2.addWeighted(canvas, 0.35, tint, 0.65, 0.0)
            cv2.drawContours(canvas, smooth_cnts, -1, edge_col, 2, lineType=cv2.LINE_AA)

    # 3. Ground-truth 3D agents overlay (sharp geometric reference outlines + velocity vectors)
    for ag in gt_agents:
        if not (BEV_X_RANGE[0] - 2 <= ag.x <= BEV_X_RANGE[1] + 2 and BEV_Y_RANGE[0] - 2 <= ag.y <= BEV_Y_RANGE[1] + 2):
            continue
        if ag.category == "pedestrian":
            pc, pr = _bev_xy_to_px(ag.x, ag.y, panel_w, panel_h)
            cv2.circle(canvas, (pc, pr), 9, (255, 220, 255), 2, lineType=cv2.LINE_AA)
            cv2.putText(canvas, "PED", (pc + 10, pr + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 210, 255), 1)
        elif ag.category == "construction" and max(ag.length, ag.width) < 1.0:
            pc, pr = _bev_xy_to_px(ag.x, ag.y, panel_w, panel_h)
            tri = np.array([[pc, pr - 7], [pc - 6, pr + 5], [pc + 6, pr + 5]], dtype=np.int32)
            cv2.polylines(canvas, [tri], True, (255, 200, 90), 2, lineType=cv2.LINE_AA)
        else:
            hl = max(0.45, ag.length * 0.5)
            hw = max(0.35, ag.width * 0.5)
            c, s = math.cos(ag.yaw), math.sin(ag.yaw)
            local = np.array([[hl, hw], [hl, -hw], [-hl, -hw], [-hl, hw]], dtype=np.float32)
            R = np.array([[c, -s], [s, c]], dtype=np.float32)
            corners = local @ R.T + np.array([ag.x, ag.y], dtype=np.float32)
            pts_px = np.array([_bev_xy_to_px(float(p[0]), float(p[1]), panel_w, panel_h) for p in corners], dtype=np.int32)
            outline_col = (245, 245, 245) if ag.category == "vehicle" else (255, 215, 90)
            cv2.polylines(canvas, [pts_px], True, outline_col, 1, lineType=cv2.LINE_AA)
            spd = math.hypot(ag.vx, ag.vy)
            if spd > 0.6:
                p0 = _bev_xy_to_px(ag.x, ag.y, panel_w, panel_h)
                p1 = _bev_xy_to_px(ag.x + ag.vx * 0.6, ag.y + ag.vy * 0.6, panel_w, panel_h)
                cv2.arrowedLine(canvas, p0, p1, (255, 255, 255), 1, tipLength=0.35, line_type=cv2.LINE_AA)

    # 4. GPS Navigation Route (from simulation map) -> Cyan dashed polyline + destination arrow
    if route_waypoints is not None and len(route_waypoints) > 0:
        route_pts = np.vstack([np.array([[0.0, 0.0]], dtype=np.float32), np.asarray(route_waypoints, dtype=np.float32)])
        route_px = [_bev_xy_to_px(float(p[0]), float(p[1]), panel_w, panel_h) for p in route_pts]
        _draw_dashed_polyline(canvas, route_px, (0, 225, 255), thickness=2, dash_px=12, gap_px=8)
        if len(route_px) >= 2:
            cv2.arrowedLine(canvas, route_px[-2], route_px[-1], (0, 235, 255), 2, tipLength=0.45, line_type=cv2.LINE_AA)

    # 5. GT Expert Trajectory -> thin yellow dashed line
    if gt_waypoints is not None and len(gt_waypoints) > 0:
        gt_pts = np.vstack([np.array([[0.0, 0.0]], dtype=np.float32), np.asarray(gt_waypoints, dtype=np.float32)])
        gt_px = [_bev_xy_to_px(float(p[0]), float(p[1]), panel_w, panel_h) for p in gt_pts]
        _draw_dashed_polyline(canvas, gt_px, (250, 220, 60), thickness=2, dash_px=6, gap_px=6)

    # 6. Predicted Trajectory Ribbon + Waypoints + PurePursuit Lookahead target Ld
    pred_pts = np.vstack([np.array([[0.0, 0.0]], dtype=np.float32), np.asarray(pred_waypoints, dtype=np.float32)])
    pred_px = [_bev_xy_to_px(float(p[0]), float(p[1]), panel_w, panel_h) for p in pred_pts]
    for i in range(len(pred_px) - 1):
        cv2.line(canvas, pred_px[i], pred_px[i + 1], (60, 245, 130), 4, lineType=cv2.LINE_AA)
    for pt_px in pred_px[1:]:
        cv2.circle(canvas, pt_px, 4, (190, 255, 215), -1, lineType=cv2.LINE_AA)

    ld_px = _bev_xy_to_px(float(lookahead_pt[0]), float(lookahead_pt[1]), panel_w, panel_h)
    cv2.line(canvas, (ego_cx, ego_ry), ld_px, (255, 255, 255), 1, lineType=cv2.LINE_AA)
    cv2.circle(canvas, ld_px, 8, (255, 255, 255), 2, lineType=cv2.LINE_AA)
    cv2.putText(canvas, "Ld", (ld_px[0] + 10, ld_px[1] + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)

    # 6b. Illuminated Traffic Light stop-line + icon directly on BEV map
    if tl_probs is not None and len(tl_probs) >= 4:
        tl_idx = int(np.argmax(tl_probs))
        tl_conf = float(tl_probs[tl_idx])
        if tl_idx in (1, 2, 3) and tl_conf >= 0.40 and 0.5 <= tl_dist_m <= 42.0:
            tl_x = float(tl_dist_m)
            tl_y = 0.0
            if route_waypoints is not None and len(route_waypoints) > 0:
                dists_r = np.linalg.norm(np.asarray(route_waypoints, dtype=np.float32), axis=-1)
                best_i = int(np.argmin(np.abs(dists_r - tl_x)))
                tl_y = float(route_waypoints[best_i, 1])
            bar_l = _bev_xy_to_px(tl_x, tl_y + 1.9, panel_w, panel_h)
            bar_r = _bev_xy_to_px(tl_x, tl_y - 1.9, panel_w, panel_h)
            tl_col = _TL_COLORS_RGB.get(tl_idx, (245, 65, 75))
            cv2.line(canvas, bar_l, bar_r, tl_col, 4, lineType=cv2.LINE_AA)
            icx = min(panel_w - 64, max(24, bar_r[0] + 18))
            icy = max(36, min(panel_h - 36, bar_r[1]))
            cv2.rectangle(canvas, (icx - 10, icy - 22), (icx + 10, icy + 22), (28, 32, 40), -1)
            cv2.rectangle(canvas, (icx - 10, icy - 22), (icx + 10, icy + 22), (220, 230, 245), 1)
            for b_idx, b_dy, b_col in ((3, -13, (245, 65, 75)), (2, 0, (245, 200, 50)), (1, 13, (50, 225, 110))):
                lit = b_col if tl_idx == b_idx else (52, 56, 66)
                cv2.circle(canvas, (icx, icy + b_dy), 5 if tl_idx == b_idx else 4, lit, -1, lineType=cv2.LINE_AA)
            cv2.putText(canvas, f"{_TL_LABELS[tl_idx]} {tl_x:.0f}m", (icx + 14, icy + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.42, tl_col, 2)

    # 7. Crisp Ego Car Graphic at (0, 0): 4.6m long x 2.0m wide + turned front wheels + brake lights
    hl_m, hw_m = 2.3, 1.0
    ego_corners = [
        _bev_xy_to_px(hl_m, hw_m, panel_w, panel_h),
        _bev_xy_to_px(hl_m, -hw_m, panel_w, panel_h),
        _bev_xy_to_px(-hl_m, -hw_m, panel_w, panel_h),
        _bev_xy_to_px(-hl_m, hw_m, panel_w, panel_h),
    ]
    cv2.fillPoly(canvas, [np.array(ego_corners, dtype=np.int32)], (52, 165, 250))
    cv2.polylines(canvas, [np.array(ego_corners, dtype=np.int32)], True, (230, 245, 255), 2, lineType=cv2.LINE_AA)
    # Windshield
    ws_corners = [
        _bev_xy_to_px(0.95, 0.78, panel_w, panel_h),
        _bev_xy_to_px(0.95, -0.78, panel_w, panel_h),
        _bev_xy_to_px(0.10, -0.78, panel_w, panel_h),
        _bev_xy_to_px(0.10, 0.78, panel_w, panel_h),
    ]
    cv2.fillPoly(canvas, [np.array(ws_corners, dtype=np.int32)], (18, 35, 58))

    # Front wheels rotated according to steer angle (+steer is ISO left)
    wheel_yaw = float(steer) * 0.62
    for wy in (0.95, -0.95):
        wx = 1.45
        wc, ws = math.cos(wheel_yaw), math.sin(wheel_yaw)
        wlocal = np.array([[0.42, 0.18], [0.42, -0.18], [-0.42, -0.18], [-0.42, 0.18]], dtype=np.float32)
        wrot = np.array([[wc, -ws], [ws, wc]], dtype=np.float32)
        wpts = [
            _bev_xy_to_px(float(p[0] + wx), float(p[1] + wy), panel_w, panel_h)
            for p in (wlocal @ wrot.T)
        ]
        cv2.fillPoly(canvas, [np.array(wpts, dtype=np.int32)], (255, 225, 80))

    # Rear brake lights
    brake_col = (255, 45, 55) if brake > 0.1 else (110, 30, 35)
    for by in (0.70, -0.70):
        b_px = _bev_xy_to_px(-2.25, by, panel_w, panel_h)
        cv2.circle(canvas, b_px, 4 if brake > 0.1 else 3, brake_col, -1, lineType=cv2.LINE_AA)

    cv2.putText(canvas, "HD BIRD'S-EYE VIEW (48m x 64m)", (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (235, 242, 255), 2)
    return canvas


def _draw_telemetry_panel(
    panel_w: int,
    panel_h: int,
    tl_probs: np.ndarray,
    gt_tl_idx: int,
    tl_dist_m: float,
    ego_speed_mps: float,
    raw_target_speed: float,
    safe_out: SafetyOutput,
    cmd: ControlCommand,
    nav_cmd_name: str,
    lookahead_pt: np.ndarray,
    num_gt_veh: int,
    num_gt_ped: int,
    num_gt_obs: int,
    sign_probs: np.ndarray | None = None,
    gt_sign_idx: int = 0,
    sign_dist_m: float = -1.0,
) -> np.ndarray:
    """Render far-right decision & control cockpit panel (Traffic Light, Signs, Steering Wheel, Pedals, Logic)."""
    panel = np.full((panel_h, panel_w, 3), 20, dtype=np.uint8)
    y = 14

    # 1. Traffic Light + Traffic Sign Widget
    cv2.putText(panel, "TRAFFIC LIGHT & SIGNS", (16, y + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (215, 225, 240), 2)
    y += 30
    pred_tl = int(np.argmax(tl_probs))

    # Vertical lamp housing
    cv2.rectangle(panel, (18, y), (74, y + 122), (34, 38, 48), -1)
    cv2.rectangle(panel, (18, y), (74, y + 122), (80, 90, 110), 1)
    lamp_specs = [
        (3, y + 22, (245, 55, 65)),   # RED
        (2, y + 61, (245, 200, 45)),  # YELLOW
        (1, y + 100, (45, 225, 105)), # GREEN
    ]
    for tl_id, cy, on_col in lamp_specs:
        col = on_col if pred_tl == tl_id else (45, 48, 56)
        cv2.circle(panel, (46, cy), 13, col, -1, lineType=cv2.LINE_AA)
        if pred_tl == tl_id:
            cv2.circle(panel, (46, cy), 16, on_col, 1, lineType=cv2.LINE_AA)

    # Probability bars + GT label
    prob_items = [("RED", 3, (245, 65, 75)), ("YEL", 2, (245, 200, 45)), ("GRN", 1, (50, 225, 110)), ("NON", 0, (140, 150, 165))]
    for idx_i, (lbl, cls_i, col) in enumerate(prob_items):
        by = y + 12 + idx_i * 23
        p_val = float(tl_probs[cls_i])
        cv2.putText(panel, lbl, (88, by + 6), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (190, 200, 215), 1)
        cv2.rectangle(panel, (128, by - 6), (280, by + 7), (38, 42, 52), -1)
        cv2.rectangle(panel, (128, by - 6), (128 + int(152 * np.clip(p_val, 0.0, 1.0)), by + 7), col, -1)
        cv2.putText(panel, f"{int(round(p_val * 100)):3d}%", (286, by + 6), cv2.FONT_HERSHEY_SIMPLEX, 0.41, (210, 220, 230), 1)

    dist_txt = f"{tl_dist_m:.1f}m" if tl_dist_m > 0 else "--"
    cv2.putText(
        panel,
        f"TL: {_TL_LABELS[pred_tl]} ({dist_txt}) | GT: {_TL_LABELS[gt_tl_idx]}",
        (16, y + 140),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        _TL_COLORS_RGB.get(gt_tl_idx, (220, 220, 220)),
        1,
    )
    pred_sign = int(np.argmax(sign_probs)) if sign_probs is not None else 0
    s_dist = f"{sign_dist_m:.1f}m" if sign_dist_m > 0 else "--"
    cv2.putText(
        panel,
        f"SIGN: {SIGN_LABELS[pred_sign]} ({s_dist}) | GT: {SIGN_LABELS[gt_sign_idx]}",
        (16, y + 162),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.44,
        (255, 195, 95) if (pred_sign > 0 or gt_sign_idx > 0) else (175, 185, 200),
        1,
    )
    y += 174
    cv2.line(panel, (14, y), (panel_w - 14, y), (45, 50, 62), 1)
    y += 14

    # 2. Live Steering Wheel Gauge
    cv2.putText(panel, "STEERING COMMAND (PURE PURSUIT)", (16, y + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (215, 225, 240), 2)
    y += 28
    wheel_cx, wheel_cy, wheel_r = panel_w // 2, y + 72, 56
    cv2.circle(panel, (wheel_cx, wheel_cy), wheel_r, (90, 180, 255), 5, lineType=cv2.LINE_AA)
    cv2.circle(panel, (wheel_cx, wheel_cy), 11, (200, 215, 235), -1, lineType=cv2.LINE_AA)
    # ISO +steer is LEFT (counter-clockwise on screen -> negative OpenCV screen y)
    # 3-spoke layout: vertical bottom spoke at 6 o'clock (pi) + 9 & 3 o'clock spokes; unobstructed red top marker at 12 o'clock
    ang = -float(cmd.steer) * 2.1  # up to ~120 deg visual rotation
    for spoke_off in (math.pi, math.pi * 0.5, -math.pi * 0.5):
        a = ang - math.pi * 0.5 + spoke_off
        px = int(round(wheel_cx + math.cos(a) * (wheel_r - 4)))
        py = int(round(wheel_cy + math.sin(a) * (wheel_r - 4)))
        cv2.line(panel, (wheel_cx, wheel_cy), (px, py), (180, 210, 245), 4, lineType=cv2.LINE_AA)
    # Top red marker on rim
    top_a = ang - math.pi * 0.5
    cv2.circle(
        panel,
        (int(round(wheel_cx + math.cos(top_a) * wheel_r)), int(round(wheel_cy + math.sin(top_a) * wheel_r))),
        6,
        (255, 75, 85),
        -1,
    )

    steer_dir = "LEFT" if cmd.steer > 0.04 else ("RIGHT" if cmd.steer < -0.04 else "STRAIGHT")
    steer_deg = float(cmd.steer) * 40.0  # approximate front wheel angle scaling for display
    cv2.putText(
        panel,
        f"Steer: {cmd.steer:+.2f} ({steer_deg:+.1f} deg {steer_dir})",
        (36, y + 152),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (160, 230, 255),
        1,
    )
    y += 172
    cv2.line(panel, (14, y), (panel_w - 14, y), (45, 50, 62), 1)
    y += 16

    # 3. Speed & Pedals
    cv2.putText(panel, "LONGITUDINAL CONTROL (PID + SHIELD)", (16, y + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (215, 225, 240), 2)
    y += 30
    cv2.putText(panel, f"Ego Speed:     {ego_speed_mps * 3.6:5.1f} km/h ({ego_speed_mps:.1f} m/s)", (18, y + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (235, 240, 245), 1)
    cv2.putText(panel, f"Policy Target: {raw_target_speed * 3.6:5.1f} km/h", (18, y + 40), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (175, 220, 255), 1)
    cv2.putText(panel, f"Safe Target:   {safe_out.target_speed * 3.6:5.1f} km/h", (18, y + 64), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (110, 245, 165), 1)
    y += 80

    # Throttle & Brake bars
    for lbl, val, col in [("THROTTLE", cmd.throttle, (55, 220, 110)), ("BRAKE", cmd.brake, (245, 65, 75))]:
        cv2.putText(panel, lbl, (18, y + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 210, 225), 1)
        cv2.rectangle(panel, (110, y), (282, y + 18), (38, 42, 52), -1)
        cv2.rectangle(panel, (110, y), (110 + int(172 * np.clip(val, 0.0, 1.0)), y + 18), col, -1)
        cv2.putText(panel, f"{int(round(val * 100)):3d}%", (288, y + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (230, 235, 245), 1)
        y += 30

    cv2.line(panel, (14, y + 8), (panel_w - 14, y + 8), (45, 50, 62), 1)
    y += 24

    # 4. Decision Pipeline Summary (Answering "How does it drive from BEV?")
    cv2.putText(panel, "HOW CAR DECIDES FROM BEV", (16, y + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (90, 225, 255), 2)
    y += 34
    ld_dist = float(np.linalg.norm(lookahead_pt))
    lines = [
        f"1. Maps Route:  {nav_cmd_name}",
        f"2. GT Actors:   {num_gt_veh} veh | {num_gt_ped} ped | {num_gt_obs} obs",
        f"3. Lookahead:   Ld=({lookahead_pt[0]:.1f}m, {lookahead_pt[1]:+.1f}m) [{ld_dist:.1f}m]",
        f"4. Trajectory:  8 wps -> steer {cmd.steer:+.2f}",
        f"5. Safety:      {safe_out.reason}",
        f"6. Stop Prob:   {safe_out.stop_prob * 100:.0f}% -> {'BRAKING' if cmd.brake > 0.1 else 'DRIVING'}",
    ]
    for ln in lines:
        cv2.putText(panel, ln, (16, y + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (220, 228, 240), 1)
        y += 28

    return panel


def render_cockpit_frame(
    frame: FrameSample,
    rgb_6cam: np.ndarray,
    pred_sem_probs: np.ndarray,
    pred_waypoints: np.ndarray,
    raw_target_speed: float,
    tl_probs: np.ndarray,
    tl_dist_m: float,
    safe_out: SafetyOutput,
    cmd: ControlCommand,
    lookahead_pt: np.ndarray,
    scenario_title: str,
    split_tag: str,
    time_s: float,
    total_s: float,
    front_rgb_hr: np.ndarray | None = None,
    sign_probs: np.ndarray | None = None,
    sign_dist_m: float = -1.0,
    pred_vox_probs: np.ndarray | None = None,
) -> np.ndarray:
    """Render a crisp 1920x1080 HD driving-decision cockpit frame (RGB uint8)."""
    canvas = np.full((1080, 1920, 3), 14, dtype=np.uint8)

    # --- Top Bar (1920x54) ---
    cv2.rectangle(canvas, (0, 0), (1920, 54), (22, 26, 34), -1)
    cv2.line(canvas, (0, 53), (1920, 53), (52, 60, 76), 1)
    cv2.putText(
        canvas,
        f"FSD CARLA | {scenario_title} [{split_tag}]",
        (16, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.60,
        (240, 245, 255),
        2,
    )
    nav_name = _NAV_CMD_NAMES.get(int(frame.nav_command), "LANE FOLLOW")
    cv2.rectangle(canvas, (970, 10), (1240, 44), (16, 86, 118), -1)
    cv2.putText(canvas, f"MAPS: {nav_name}", (982, 33), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (180, 245, 255), 2)

    t_str = f"{int(time_s) // 60:02d}:{time_s % 60:04.1f} / {int(total_s) // 60:02d}:{total_s % 60:04.1f}"
    cv2.putText(canvas, t_str, (1270, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (215, 225, 240), 2)

    sh_col = _SHIELD_COLORS.get(safe_out.reason, (42, 185, 95))
    cv2.rectangle(canvas, (1570, 10), (1904, 44), sh_col, -1)
    cv2.putText(canvas, f"SHIELD: {safe_out.reason}", (1582, 33), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (15, 18, 22), 2)

    # --- Left Column: Cameras + Legend (x=0..960, y=54..1080) ---
    front_src = front_rgb_hr if front_rgb_hr is not None else rgb_6cam[0]
    front_big = cv2.resize(front_src, (960, 450), interpolation=cv2.INTER_CUBIC)
    front_big = _draw_front_trajectory_overlay(front_big, frame.calibs[0], pred_waypoints)
    cv2.rectangle(front_big, (8, 8), (245, 34), (15, 20, 28), -1)
    cv2.putText(
        front_big,
        f"FRONT {front_src.shape[1]}x{front_src.shape[0]} + TRAJ",
        (14, 27),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (120, 250, 175),
        1,
    )

    # Traffic light & sign 2.5x zoom inset from upper-center raw front cam
    fh, fw = front_src.shape[:2]
    crop_tl = front_src[0 : int(fh * 0.46), int(fw * 0.28) : int(fw * 0.72)]
    tl_zoom = cv2.resize(crop_tl, (256, 128), interpolation=cv2.INTER_CUBIC)
    cv2.rectangle(tl_zoom, (0, 0), (255, 127), (255, 210, 65), 2)
    cv2.rectangle(tl_zoom, (4, 4), (170, 24), (15, 18, 24), -1)
    cv2.putText(tl_zoom, "FRONT TL ZOOM (2.5x)", (8, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 220, 95), 1)
    front_big[10:138, 694:950] = tl_zoom
    canvas[54:504, 0:960] = front_big

    # Row 2 cameras: FRONT-LEFT (1), FRONT-RIGHT (2) -> 480x216 each
    for col_i, (cam_idx, cam_lbl) in enumerate(((1, "FRONT-LEFT (yaw +55)"), (2, "FRONT-RIGHT (yaw -55)"))):
        tile = cv2.resize(rgb_6cam[cam_idx], (480, 216), interpolation=cv2.INTER_LINEAR)
        cv2.rectangle(tile, (6, 6), (225, 28), (15, 20, 28), -1)
        cv2.putText(tile, cam_lbl, (12, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (235, 240, 250), 1)
        canvas[504:720, col_i * 480 : (col_i + 1) * 480] = tile

    # Row 3 cameras: BACK-LEFT (4), BACK (3), BACK-RIGHT (5) -> 320x180 each
    for col_i, (cam_idx, cam_lbl) in enumerate(((4, "BACK-LEFT"), (3, "BACK (yaw 180)"), (5, "BACK-RIGHT"))):
        tile = cv2.resize(rgb_6cam[cam_idx], (320, 180), interpolation=cv2.INTER_LINEAR)
        cv2.rectangle(tile, (6, 6), (148, 28), (15, 20, 28), -1)
        cv2.putText(tile, cam_lbl, (12, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (235, 240, 250), 1)
        canvas[720:900, col_i * 320 : (col_i + 1) * 320] = tile

    # Bottom-left BEV Legend (960x180, y=900..1080)
    legend = np.full((180, 960, 3), 20, dtype=np.uint8)
    cv2.putText(legend, "BIRD'S-EYE VIEW LEGEND (WHAT EVERY ELEMENT MEANS)", (16, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (230, 238, 250), 2)
    legend_entries = [
        ((34, 62, 108), "Drivable Road + Edges | Cyan Dashed: GPS Route"),
        ((255, 200, 45), "Yellow/White Lines: Solid & Dashed Lanes | Crosswalk"),
        ((60, 245, 130), "Green Path + 'Ld': Policy Trajectory & Lookahead"),
        ((95, 145, 235), "Teal/Purple 3D Voxels (Z>0.5m) + Illuminated BEV TL"),
        ((205, 45, 55), "Red Fill + White Box: Vehicles | Amber: Workzone/Obs"),
        ((215, 45, 205), "Magenta + 'PED': Pedestrians | Yellow Dashed: Expert"),
    ]
    for i, (col, text) in enumerate(legend_entries):
        col_x = 18 + (i % 2) * 480
        row_y = 54 + (i // 2) * 38
        cv2.rectangle(legend, (col_x, row_y - 12), (col_x + 22, row_y + 8), col, -1)
        cv2.rectangle(legend, (col_x, row_y - 12), (col_x + 22, row_y + 8), (210, 220, 235), 1)
        cv2.putText(legend, text, (col_x + 32, row_y + 3), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (215, 225, 235), 1)
    canvas[900:1080, 0:960] = legend

    # --- Center-Right Column: True-Scale 1:1 HD Bird's-Eye View (x=960..1580, y=54..1080) ---
    bev_panel = _draw_bev_panel(
        panel_w=612,
        panel_h=816,
        pred_sem_probs=pred_sem_probs,
        gt_agents=frame.agents,
        route_waypoints=frame.route_waypoints,
        pred_waypoints=pred_waypoints,
        gt_waypoints=frame.expert_waypoints,
        lookahead_pt=lookahead_pt,
        steer=cmd.steer,
        brake=cmd.brake,
        pred_vox_probs=pred_vox_probs,
        tl_probs=tl_probs,
        tl_dist_m=tl_dist_m,
    )
    canvas[54:870, 964:1576] = bev_panel

    # Footer directly under BEV (x=960..1580, y=870..1080)
    footer = np.full((210, 620, 3), 18, dtype=np.uint8)
    wp_ade = float(np.linalg.norm(pred_waypoints - frame.expert_waypoints, axis=-1).mean())
    num_veh = sum(1 for a in frame.agents if a.category == "vehicle")
    num_ped = sum(1 for a in frame.agents if a.category == "pedestrian")
    num_obs = sum(1 for a in frame.agents if a.category == "obstacle")
    cv2.putText(footer, "LIVE FRAME TELEMETRY & GEOMETRY", (14, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (140, 215, 255), 2)
    cv2.putText(footer, f"Trajectory ADE vs Expert: {wp_ade:.2f} m", (16, 66), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (120, 250, 175), 1)
    cv2.putText(footer, f"GT Actors in Range: {num_veh} Vehicles, {num_ped} Pedestrians, {num_obs} Obstacles", (16, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.47, (225, 232, 242), 1)
    cv2.putText(footer, "Ego Box: 4.6m x 2.0m (Yellow Front Wheels = Steering Angle)", (16, 134), cv2.FONT_HERSHEY_SIMPLEX, 0.47, (245, 220, 110), 1)
    cv2.putText(footer, "Metric Scale: 12.75 px/m | Range: -16m Rear .. +48m Ahead, +/-24m Lat", (16, 168), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (165, 175, 195), 1)
    canvas[870:1080, 960:1580] = footer

    # --- Far-Right Column: Telemetry & Control Decisions (x=1580..1920, y=54..1080) ---
    tele = _draw_telemetry_panel(
        panel_w=340,
        panel_h=1026,
        tl_probs=tl_probs,
        gt_tl_idx=int(frame.traffic_light_state),
        tl_dist_m=tl_dist_m,
        ego_speed_mps=float(frame.ego_speed_mps),
        raw_target_speed=raw_target_speed,
        safe_out=safe_out,
        cmd=cmd,
        nav_cmd_name=nav_name,
        lookahead_pt=lookahead_pt,
        num_gt_veh=num_veh,
        num_gt_ped=num_ped,
        num_gt_obs=num_obs,
        sign_probs=sign_probs,
        gt_sign_idx=int(getattr(frame, "sign_state", 0)),
        sign_dist_m=sign_dist_m,
    )
    canvas[54:1080, 1580:1920] = tele

    # Subtle vertical dividers
    cv2.line(canvas, (960, 54), (960, 1080), (50, 58, 74), 2)
    cv2.line(canvas, (1580, 54), (1580, 1080), (50, 58, 74), 2)
    return canvas


def _select_demo_clips(clips: Sequence[Sequence[FrameSample]]) -> list[tuple[str, str, list[FrameSample]]]:
    """Select up to 5 diverse OOD/safety-critical clips (RedLight, LeftTurn, Pedestrian, Construction, Stopsign)."""
    targets = [
        ("RedLight_Town05", lambda name: "Town05" in name and "RedLight" in name),
        ("LeftTurn_Town05", lambda name: "Town05" in name and "LeftTurn" in name),
        ("Pedestrian_OOD", lambda name: "Pedestrian" in name),
        ("Roadwork_OOD", lambda name: "Construction" in name),
        ("Stopsign_Town05", lambda name: "Town05" in name and "Stopsign" in name),
        ("Obstacle_OOD", lambda name: "Obstacle" in name or "Accident" in name),
    ]
    used_ids: set[str] = set()
    chosen: list[tuple[str, str, list[FrameSample]]] = []

    for label, pred in targets:
        match = next((c for c in clips if pred(c[0].clip_id) and c[0].clip_id not in used_ids and len(c) >= 20), None)
        if match is not None:
            used_ids.add(match[0].clip_id)
            split_tag = "OOD Town05" if match[0].town == "Town05" else f"Train {match[0].town}"
            chosen.append((label, split_tag, list(match)))

    for c in clips:
        total_avail = sum(max(0, len(item[2]) - 3) for item in chosen)
        if total_avail >= 600:
            break
        if c[0].clip_id not in used_ids and len(c) >= 20:
            used_ids.add(c[0].clip_id)
            split_tag = "OOD Town05" if c[0].town == "Town05" else f"Train {c[0].town}"
            chosen.append((c[0].clip_id[:24], split_tag, list(c)))

    return chosen


def generate_demo_video(
    data_dir: str | Path,
    policy_ckpt: str | Path,
    config_path: str | Path = "configs/train_policy.yaml",
    output_dir: str | Path = "./outputs/demo",
    fps: int = 10,
    target_frames: int = 600,
) -> dict:
    """Run trained PolicySystem + SafetyShield + PurePursuit on diverse clips & encode 60s H.264 MP4."""
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = PolicySystem(cfg, pretrained_backbone=False).to(device).eval()
    ckpt_path = Path(policy_ckpt)
    if ckpt_path.is_file():
        blob = torch.load(ckpt_path, map_location=device, weights_only=True)
        model.load_state_dict(blob["model"] if "model" in blob else blob, strict=False)

    adapter = Bench2DriveAdapter(root_dir=data_dir, split="all")
    all_clips = [adapter.load_clip(clip_dir, lazy=True) for clip_dir in adapter.clips]
    selected = _select_demo_clips(all_clips)
    if not selected:
        raise RuntimeError(f"No playable Bench2Drive clips found under {data_dir}")

    win_t = int(cfg["vector_space"]["temporal_frames"])
    feat_hw = (20, 36) if cfg["backbone"]["name"] == "dinov2_vits14" else ((18, 32) if cfg["backbone"]["name"] == "convnext_tiny" else (9, 16))
    static_rays = compute_static_camera_rays(selected[0][2][0].calibs, feat_hw[0], feat_hw[1]).to(device)

    pid_cfg = cfg.get("pid_controller", {})
    pid = PurePursuitPID(
        wheelbase_m=float(pid_cfg.get("wheelbase_m", 2.875)),
        lookahead_min_m=float(pid_cfg.get("lookahead_min_m", 3.5)),
        lookahead_max_m=float(pid_cfg.get("lookahead_max_m", 12.0)),
        lookahead_gain=float(pid_cfg.get("lookahead_gain", 0.55)),
        kp=float(pid_cfg.get("kp", 0.65)),
        ki=float(pid_cfg.get("ki", 0.05)),
        kd=float(pid_cfg.get("kd", 0.12)),
    )
    shield = SafetyShield()

    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    raw_mp4 = out_root / "fsd_decision_demo_raw.mp4"
    final_mp4 = out_root / "fsd_decision_demo_60s.mp4"

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(raw_mp4), fourcc, float(fps), (1920, 1080))
    if not writer.isOpened():
        raise RuntimeError(f"Failed to open OpenCV VideoWriter at {raw_mp4}")

    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16

    per_clip_budget = max(120, math.ceil(target_frames / max(1, min(4, len(selected)))))
    rendered_count = 0
    total_s = target_frames / float(fps)

    keyframes: dict[str, tuple[float, np.ndarray]] = {}
    clip_stats = []

    try:
        for label, split_tag, clip in selected:
            if rendered_count >= target_frames:
                break
            pid.reset()
            take_end = min(len(clip), (win_t - 1) + per_clip_budget)
            rgb_cache: dict[int, np.ndarray] = {}
            clip_ades: list[float] = []
            clip_frames_written = 0

            for fi in range(win_t - 1, take_end):
                if rendered_count >= target_frames:
                    break
                win_frames = clip[fi - win_t + 1 : fi + 1]
                win_rgbs = []
                rel_poses = [np.eye(4, dtype=np.float32)]
                for k, wf in enumerate(win_frames):
                    if wf.frame_idx not in rgb_cache:
                        rgb_cache[wf.frame_idx] = wf.load_rgb_6cam()
                    win_rgbs.append(rgb_cache[wf.frame_idx])
                    if k > 0:
                        rel_poses.append(relative_pose_se3(win_frames[k - 1].ego_pose_4x4, wf.ego_pose_4x4))
                # Drop older cached frames outside sliding window
                for old_k in [k for k in rgb_cache if k < win_frames[0].frame_idx]:
                    del rgb_cache[old_k]

                last = win_frames[-1]
                _, front_hr = last.load_rgb_6cam_and_front_hr()
                # win_rgbs stacks to [T, 6, H, W, 3] -> [1, T, 6, 3, H, W]
                imgs_t = (
                    torch.from_numpy(np.stack(win_rgbs, axis=0))
                    .permute(0, 1, 4, 2, 3)
                    .float()
                    .div(255.0)
                    .unsqueeze(0)
                    .to(device)
                )
                front_hr_t = (
                    torch.from_numpy(front_hr)
                    .permute(2, 0, 1)
                    .float()
                    .div(255.0)
                    .unsqueeze(0)
                    .to(device)
                )
                rel_t = torch.from_numpy(np.stack(rel_poses, axis=0)).unsqueeze(0).to(device)
                route_t = torch.from_numpy(last.route_waypoints).float().unsqueeze(0).to(device)
                spd_t = torch.tensor([last.ego_speed_mps], dtype=torch.float32, device=device)
                nav_t = torch.from_numpy(rasterize_nav_map(last.route_waypoints)).float().unsqueeze(0).to(device)

                with torch.no_grad(), torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                    pred, _, perc = model.forward_window(
                        imgs_t, rel_t, static_rays, route_t, spd_t, nav_map=nav_t, front_rgb_hr=front_hr_t
                    )

                sem_probs = torch.sigmoid(perc["bev_semantic_logits"][0]).float().cpu().numpy()
                vox_probs = torch.sigmoid(perc["voxel_occ_logits"][0]).float().cpu().numpy()
                pred_wps = pred["waypoints"][0].float().cpu().numpy()
                raw_target_speed = float(pred["target_speed"][0].item())
                stop_prob = float(torch.sigmoid(pred["stop_logit"][0]).item())
                tl_probs = torch.softmax(perc["tl_logits"][0].float(), dim=-1).cpu().numpy()
                tl_dist_m = float(perc["tl_dist"][0].item())
                sign_probs = torch.softmax(perc["sign_logits"][0].float(), dim=-1).cpu().numpy()
                sign_dist_m = float(perc["sign_dist"][0].item())

                safe_out = shield.filter_controls(
                    waypoints_ego=pred_wps,
                    target_speed=raw_target_speed,
                    stop_prob=stop_prob,
                    bev_semantic_probs=sem_probs,
                    tl_probs=tl_probs,
                    tl_dist_m=tl_dist_m,
                    sign_probs=sign_probs,
                    sign_dist_m=sign_dist_m,
                    voxel_occ_probs=vox_probs,
                )
                cmd = pid.step(
                    waypoints=pred_wps,
                    target_speed=safe_out.target_speed,
                    current_speed=float(last.ego_speed_mps),
                    stop_prob=safe_out.stop_prob,
                    dt=1.0 / float(fps),
                )
                lookahead_pt = pid._select_lookahead_point(pred_wps, float(last.ego_speed_mps))

                cockpit_rgb = render_cockpit_frame(
                    frame=last,
                    rgb_6cam=win_rgbs[-1],
                    pred_sem_probs=sem_probs,
                    pred_waypoints=pred_wps,
                    raw_target_speed=raw_target_speed,
                    tl_probs=tl_probs,
                    tl_dist_m=tl_dist_m,
                    safe_out=safe_out,
                    cmd=cmd,
                    lookahead_pt=lookahead_pt,
                    scenario_title=f"{label} | {last.clip_id[:28]}",
                    split_tag=split_tag,
                    time_s=rendered_count / float(fps),
                    total_s=total_s,
                    front_rgb_hr=front_hr,
                    sign_probs=sign_probs,
                    sign_dist_m=sign_dist_m,
                    pred_vox_probs=vox_probs,
                )
                writer.write(cv2.cvtColor(cockpit_rgb, cv2.COLOR_RGB2BGR))
                rendered_count += 1
                clip_frames_written += 1

                ade = float(np.linalg.norm(pred_wps - last.expert_waypoints, axis=-1).mean())
                clip_ades.append(ade)

                # Track best keyframe per category
                num_ped = sum(1 for a in last.agents if a.category == "pedestrian" and 0 <= a.x <= 35 and abs(a.y) <= 15)
                num_obs = sum(1 for a in last.agents if a.category in ("obstacle", "vehicle") and 0 <= a.x <= 30 and abs(a.y) <= 12)
                if "RedLight" in label:
                    score = (2.0 if last.traffic_light_state == 3 else 0.0) + float(tl_probs[3])
                    if score > keyframes.get("keyframe_01_red_light.png", (-1.0, None))[0]:
                        keyframes["keyframe_01_red_light.png"] = (score, cockpit_rgb)
                elif "LeftTurn" in label:
                    score = abs(cmd.steer) + (1.0 if int(last.nav_command) == 1 else 0.0)
                    if score > keyframes.get("keyframe_02_left_turn.png", (-1.0, None))[0]:
                        keyframes["keyframe_02_left_turn.png"] = (score, cockpit_rgb)
                elif "Pedestrian" in label:
                    score = float(num_ped) + float(sem_probs[1].max())
                    if score > keyframes.get("keyframe_03_pedestrian.png", (-1.0, None))[0]:
                        keyframes["keyframe_03_pedestrian.png"] = (score, cockpit_rgb)
                elif "Roadwork" in label or "Obstacle" in label or "Stopsign" in label:
                    score = float(num_obs) + float(sem_probs[0].max()) + (float(sem_probs[4].max()) if sem_probs.shape[0] >= 5 else 0.0)
                    if score > keyframes.get("keyframe_04_obstacle.png", (-1.0, None))[0]:
                        keyframes["keyframe_04_obstacle.png"] = (score, cockpit_rgb)

            clip_stats.append(
                {
                    "label": label,
                    "clip_id": clip[0].clip_id,
                    "split": split_tag,
                    "frames_rendered": clip_frames_written,
                    "mean_ade_m": round(float(np.mean(clip_ades)) if clip_ades else 0.0, 4),
                }
            )
    finally:
        writer.release()

    for kf_name, (_, kf_rgb) in keyframes.items():
        if kf_rgb is not None:
            cv2.imwrite(str(out_root / kf_name), cv2.cvtColor(kf_rgb, cv2.COLOR_RGB2BGR))

    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin:
        subprocess.run(
            [
                ffmpeg_bin,
                "-y",
                "-i",
                str(raw_mp4),
                "-c:v",
                "libx264",
                "-preset",
                "fast",
                "-crf",
                "22",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                str(final_mp4),
            ],
            check=True,
        )
        raw_mp4.unlink(missing_ok=True)
    else:
        raw_mp4.rename(final_mp4)

    summary = {
        "video_path": str(final_mp4),
        "frames": rendered_count,
        "fps": fps,
        "duration_s": round(rendered_count / float(fps), 2),
        "keyframes": sorted(keyframes.keys()),
        "clips": clip_stats,
    }
    with open(out_root / "demo_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return summary


def check_native_front_resolution(raw_tar_gz_path: str | Path, out_png_path: str | Path) -> dict:
    """Compare native Bench2Drive rgb_front vs 1024x576 vs 512x288 on a Traffic Light crop."""
    tmp_dir = Path("/tmp/raw_res_check")
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    with tarfile.open(raw_tar_gz_path, "r:gz") as tf:
        members = [m for m in tf.getmembers() if "/camera/rgb_front/" in m.name or "/anno/" in m.name]
        tf.extractall(tmp_dir, members=members)

    front_imgs = sorted(tmp_dir.rglob("camera/rgb_front/*.jpg")) or sorted(tmp_dir.rglob("camera/rgb_front/*.png"))
    annos = sorted(tmp_dir.rglob("anno/*.json*"))
    if not front_imgs:
        raise RuntimeError(f"No rgb_front images extracted from {raw_tar_gz_path}")

    chosen_idx = len(front_imgs) // 2
    for idx, af in enumerate(annos[: len(front_imgs)]):
        with gzip.open(af, "rt", encoding="utf-8") as gz:
            data = json.load(gz)
        objs = data.get("bounding_boxes", [])
        if any(
            ("traffic_light" in str(o.get("class", "")).lower() or "traffic.traffic_light" in str(o.get("type_id", "")).lower())
            and int(o.get("state", -1)) == 0
            for o in objs
        ):
            chosen_idx = idx
            break

    bgr_nat = cv2.imread(str(front_imgs[chosen_idx]), cv2.IMREAD_COLOR)
    rgb_nat = cv2.cvtColor(bgr_nat, cv2.COLOR_BGR2RGB)
    h_nat, w_nat = rgb_nat.shape[:2]

    rgb_1024 = cv2.resize(rgb_nat, (1024, 576), interpolation=cv2.INTER_AREA)
    rgb_512 = cv2.resize(rgb_nat, (512, 288), interpolation=cv2.INTER_AREA)

    variants = [
        (f"NATIVE ({w_nat}x{h_nat})", rgb_nat),
        ("FRONT HIGH-RES (1024x576)", rgb_1024),
        ("CURRENT TRAINING (512x288)", rgb_512),
    ]

    full_panels = []
    zoom_panels = []
    for label, img in variants:
        vh, vw = img.shape[:2]
        y0, y1 = int(vh * 0.05), int(vh * 0.45)
        x0, x1 = int(vw * 0.25), int(vw * 0.75)

        full_disp = cv2.resize(img, (512, 288), interpolation=cv2.INTER_LINEAR)
        dy0, dy1 = int(288 * 0.05), int(288 * 0.45)
        dx0, dx1 = int(512 * 0.25), int(512 * 0.75)
        cv2.rectangle(full_disp, (dx0, dy0), (dx1, dy1), (255, 220, 45), 2)
        cv2.rectangle(full_disp, (6, 6), (340, 32), (16, 20, 28), -1)
        cv2.putText(full_disp, label, (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (240, 245, 255), 1)
        full_panels.append(full_disp)

        crop = img[y0:y1, x0:x1]
        zoom_disp = cv2.resize(crop, (512, 288), interpolation=cv2.INTER_NEAREST)
        cv2.rectangle(zoom_disp, (0, 0), (511, 287), (255, 220, 45), 2)
        cv2.rectangle(zoom_disp, (6, 6), (370, 32), (16, 20, 28), -1)
        cv2.putText(zoom_disp, f"TL CROP ZOOM | {crop.shape[1]}x{crop.shape[0]} raw px", (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 225, 95), 1)
        zoom_panels.append(zoom_disp)

    gap_v = np.full((288, 12, 3), 24, dtype=np.uint8)
    row_top = np.hstack([full_panels[0], gap_v, full_panels[1], gap_v, full_panels[2]])
    row_bot = np.hstack([zoom_panels[0], gap_v, zoom_panels[1], gap_v, zoom_panels[2]])
    header = np.full((56, row_top.shape[1], 3), 18, dtype=np.uint8)
    cv2.putText(
        header,
        f"BENCH2DRIVE FRONT CAMERA RESOLUTION AUDIT | Native={w_nat}x{h_nat} vs 1024x576 vs 512x288 (Frame #{chosen_idx})",
        (18, 36),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.72,
        (160, 235, 255),
        2,
    )
    divider = np.full((12, row_top.shape[1], 3), 24, dtype=np.uint8)
    card = np.vstack([header, row_top, divider, row_bot])
    out_p = Path(out_png_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_p), cv2.cvtColor(card, cv2.COLOR_RGB2BGR))
    shutil.rmtree(tmp_dir, ignore_errors=True)

    return {
        "native_width": int(w_nat),
        "native_height": int(h_nat),
        "chosen_frame_idx": int(chosen_idx),
        "output_png": str(out_p),
    }

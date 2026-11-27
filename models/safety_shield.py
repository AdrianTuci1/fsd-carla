"""Deterministic Autonomous Safety Shield guarding speed & braking against RED lights, pedestrians & obstacles."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from data_pipeline.bev_targets import ego_xy_to_bev_px
from models.geometry import BEV_GRID_SIZE, BEV_X_RANGE, BEV_Y_RANGE


@dataclass(frozen=True)
class SafetyOutput:
    target_speed: float
    stop_prob: float
    reason: str               # "CLEAR" | "RED_LIGHT" | "STOP_SIGN" | "PEDESTRIAN_IN_PATH" | "OBSTACLE_IN_PATH" | "WORK_ZONE"
    min_hazard_dist_m: float


class SafetyShield:
    """Clamps policy speed or commands full stop when perception detects hazards in the ego path."""

    def __init__(
        self,
        max_decel_mps2: float = 2.6,
        red_light_prob_thresh: float = 0.55,
        red_light_max_dist_m: float = 24.0,
        stop_sign_prob_thresh: float = 0.55,
        stop_sign_max_dist_m: float = 14.0,
        ped_prob_thresh: float = 0.45,
        veh_obs_prob_thresh: float = 0.55,
        corridor_half_width_m: float = 1.15,
    ) -> None:
        self.max_decel_mps2 = max_decel_mps2
        self.red_light_prob_thresh = red_light_prob_thresh
        self.red_light_max_dist_m = red_light_max_dist_m
        self.stop_sign_prob_thresh = stop_sign_prob_thresh
        self.stop_sign_max_dist_m = stop_sign_max_dist_m
        self.ped_prob_thresh = ped_prob_thresh
        self.veh_obs_prob_thresh = veh_obs_prob_thresh
        self.corridor_half_width_m = corridor_half_width_m

    def _check_corridor_occupancy(
        self,
        waypoints_ego: np.ndarray,
        bev_semantic_probs: np.ndarray,
    ) -> tuple[str, float]:
        """Sample predicted BEV [4 or 5, G, G] along forward swept trajectory corridor."""
        c_dim, g, _ = bev_semantic_probs.shape
        pts = np.vstack([np.array([[1.8, 0.0]], dtype=np.float32), np.asarray(waypoints_ego, dtype=np.float32)])

        min_ped_dist = float("inf")
        min_obs_dist = float("inf")
        min_const_dist = float("inf")

        # Sample densely along predicted centerline + left/right bumper offsets
        for idx in range(len(pts) - 1):
            p0, p1 = pts[idx], pts[idx + 1]
            tangent = p1 - p0
            seg_len = float(np.linalg.norm(tangent))
            if seg_len < 1e-4:
                continue
            normal = np.array([-tangent[1], tangent[0]], dtype=np.float32) / seg_len
            for alpha in (0.0, 0.5, 1.0):
                c = p0 + alpha * tangent
                dist_m = float(np.linalg.norm(c))
                if dist_m > 14.0 or c[0] < 1.8:
                    continue
                for lat in (-self.corridor_half_width_m * 0.7, 0.0, self.corridor_half_width_m * 0.7):
                    q = c + lat * normal
                    col, row = ego_xy_to_bev_px(
                        float(q[0]), float(q[1]), grid_size=g, x_range=BEV_X_RANGE, y_range=BEV_Y_RANGE
                    )
                    ri = int(np.clip(round(row), 0, g - 1))
                    ci = int(np.clip(round(col), 0, g - 1))
                    if bev_semantic_probs[1, ri, ci] >= self.ped_prob_thresh and dist_m < min_ped_dist:
                        min_ped_dist = dist_m
                    if (
                        max(bev_semantic_probs[0, ri, ci], bev_semantic_probs[2, ri, ci])
                        >= self.veh_obs_prob_thresh
                        and dist_m < min_obs_dist
                    ):
                        min_obs_dist = dist_m
                    if c_dim >= 5 and bev_semantic_probs[4, ri, ci] >= self.veh_obs_prob_thresh and dist_m < min_const_dist:
                        min_const_dist = dist_m

        if min_ped_dist < 14.0:
            return "PEDESTRIAN_IN_PATH", min_ped_dist
        if min_obs_dist < 11.0:
            return "OBSTACLE_IN_PATH", min_obs_dist
        if min_const_dist < 14.0:
            return "WORK_ZONE", min_const_dist
        return "CLEAR", -1.0

    def filter_controls(
        self,
        waypoints_ego: np.ndarray,
        target_speed: float,
        stop_prob: float,
        bev_semantic_probs: np.ndarray,
        tl_probs: np.ndarray,
        tl_dist_m: float,
        sign_probs: np.ndarray | None = None,
        sign_dist_m: float = -1.0,
    ) -> SafetyOutput:
        """Apply deterministic braking envelope for red lights, signs, work zones, pedestrians & obstacles."""
        safe_speed = float(target_speed)
        safe_stop = float(stop_prob)
        reason = "CLEAR"
        min_dist = -1.0

        # 1. Traffic light check (index 3 == RED)
        p_red = float(tl_probs[3]) if len(tl_probs) > 3 else 0.0
        eff_tl_dist = tl_dist_m if tl_dist_m > 0.0 else 15.0
        if p_red >= self.red_light_prob_thresh and eff_tl_dist <= self.red_light_max_dist_m:
            stop_margin = max(0.0, eff_tl_dist - 4.0)
            v_limit = math.sqrt(2.0 * self.max_decel_mps2 * stop_margin)
            if eff_tl_dist < 6.5:
                v_limit = 0.0
                safe_stop = max(safe_stop, 0.95)
            else:
                safe_stop = max(safe_stop, 0.7 if v_limit < 1.0 else safe_stop)
            safe_speed = min(safe_speed, v_limit)
            reason = "RED_LIGHT"
            min_dist = eff_tl_dist

        # 2. Traffic sign check (1=STOP, 2=CONSTRUCTION)
        if sign_probs is not None and len(sign_probs) >= 3:
            p_stop_sign = float(sign_probs[1])
            p_work_sign = float(sign_probs[2])
            eff_sign_dist = sign_dist_m if sign_dist_m > 0.0 else 10.0
            if p_stop_sign >= self.stop_sign_prob_thresh and eff_sign_dist <= self.stop_sign_max_dist_m:
                stop_margin = max(0.0, eff_sign_dist - 3.0)
                v_limit = math.sqrt(2.0 * self.max_decel_mps2 * stop_margin)
                if eff_sign_dist < 5.5:
                    v_limit = 0.0
                    safe_stop = max(safe_stop, 0.92)
                if v_limit < safe_speed or reason == "CLEAR":
                    safe_speed = min(safe_speed, v_limit)
                    reason = "STOP_SIGN"
                    min_dist = eff_sign_dist if min_dist < 0 else min(min_dist, eff_sign_dist)
            elif p_work_sign >= 0.55 and eff_sign_dist <= 22.0:
                if safe_speed > 7.0:
                    safe_speed = 7.0
                if reason == "CLEAR":
                    reason = "WORK_ZONE"
                    min_dist = eff_sign_dist

        # 3. BEV Pedestrian / Vehicle / Obstacle / Construction corridor check
        bev_reason, bev_dist = self._check_corridor_occupancy(waypoints_ego, bev_semantic_probs)
        if bev_reason != "CLEAR":
            stop_margin = max(0.0, bev_dist - 3.8)
            v_limit = math.sqrt(2.0 * self.max_decel_mps2 * stop_margin)
            if bev_dist < 4.2:
                v_limit = 0.0
                safe_stop = max(safe_stop, 0.98)
            else:
                safe_stop = max(safe_stop, 0.70 if v_limit < 0.8 else safe_stop)
            if bev_reason == "WORK_ZONE":
                v_limit = min(v_limit, 7.0)
            if v_limit < safe_speed or reason == "CLEAR":
                safe_speed = min(safe_speed, v_limit)
                reason = bev_reason
                min_dist = bev_dist if min_dist < 0 else min(min_dist, bev_dist)

        return SafetyOutput(
            target_speed=float(safe_speed),
            stop_prob=float(safe_stop),
            reason=reason,
            min_hazard_dist_m=float(min_dist),
        )

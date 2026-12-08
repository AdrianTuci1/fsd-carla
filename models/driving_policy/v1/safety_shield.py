"""Deterministic Autonomous Safety Shield guarding speed & braking against RED lights, pedestrians & obstacles."""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

from models.common.geometry import BEV_GRID_SIZE, BEV_X_RANGE, BEV_Y_RANGE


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
        red_light_prob_thresh: float = 0.65,
        red_light_max_dist_m: float = 24.0,
        stop_sign_prob_thresh: float = 0.55,
        stop_sign_max_dist_m: float = 14.0,
        ped_prob_thresh: float = 0.60,
        veh_obs_prob_thresh: float = 0.55,
        corridor_half_width_m: float = 1.15,
        ped_corridor_half_width_m: float = 2.0,
        ped_max_dist_m: float = 20.0,
        min_obs_cluster_px: int = 6,
        vox_height_thresh: float = 0.35,
    ) -> None:
        self.max_decel_mps2 = max_decel_mps2
        self.red_light_prob_thresh = red_light_prob_thresh
        self.red_light_max_dist_m = red_light_max_dist_m
        self.stop_sign_prob_thresh = stop_sign_prob_thresh
        self.stop_sign_max_dist_m = stop_sign_max_dist_m
        self.ped_prob_thresh = ped_prob_thresh
        self.veh_obs_prob_thresh = veh_obs_prob_thresh
        self.corridor_half_width_m = corridor_half_width_m
        self.ped_corridor_half_width_m = ped_corridor_half_width_m
        self.ped_max_dist_m = ped_max_dist_m
        self.min_obs_cluster_px = min_obs_cluster_px
        self.vox_height_thresh = vox_height_thresh

    @staticmethod
    def _filter_connected_clusters(binary_mask: np.ndarray, min_area_px: int) -> np.ndarray:
        """Keep only connected spatial clusters >= min_area_px to reject salt-and-pepper noise."""
        if min_area_px <= 1 or not binary_mask.any():
            return binary_mask
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary_mask.astype(np.uint8), connectivity=8)
        out = np.zeros_like(binary_mask, dtype=bool)
        for lbl in range(1, num_labels):
            if int(stats[lbl, cv2.CC_STAT_AREA]) >= min_area_px:
                out |= labels == lbl
        return out

    @staticmethod
    def _filter_pedestrian_mask(binary_mask: np.ndarray, g: int) -> np.ndarray:
        """Drop giant/elongated curb smudges while keeping all compact human blobs (>= 1 px)."""
        if not binary_mask.any():
            return binary_mask
        max_area = max(40, round(220.0 * (g / 256.0) ** 2))
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary_mask.astype(np.uint8), connectivity=8)
        out = np.zeros_like(binary_mask, dtype=bool)
        for lbl in range(1, num_labels):
            area = int(stats[lbl, cv2.CC_STAT_AREA])
            bw = max(1, int(stats[lbl, cv2.CC_STAT_WIDTH]))
            bh = max(1, int(stats[lbl, cv2.CC_STAT_HEIGHT]))
            aspect = max(bw / bh, bh / bw)
            if area <= max_area and aspect <= 3.8:
                out |= labels == lbl
        return out

    def _check_corridor_occupancy(
        self,
        waypoints_ego: np.ndarray,
        bev_semantic_probs: np.ndarray,
        voxel_occ_probs: np.ndarray | None = None,
    ) -> tuple[str, float]:
        """Sample cluster-filtered & 3D-voxel-confirmed BEV hazards along forward corridors."""
        # Lazy import breaks models <-> data_pipeline circular dependency when importing models package eagerly.
        from data_pipeline.bev_targets import ego_xy_to_bev_px

        c_dim, g, _ = bev_semantic_probs.shape
        pts = np.vstack([np.array([[1.2, 0.0]], dtype=np.float32), np.asarray(waypoints_ego, dtype=np.float32)])

        min_obs_area = max(2, round(self.min_obs_cluster_px * (g / 256.0) ** 2))
        raw_obs = np.maximum(bev_semantic_probs[0], bev_semantic_probs[2]) >= self.veh_obs_prob_thresh
        valid_obs = self._filter_connected_clusters(raw_obs, min_obs_area)

        valid_const = (
            self._filter_connected_clusters(bev_semantic_probs[4] >= self.veh_obs_prob_thresh, max(2, min_obs_area // 2))
            if c_dim >= 5
            else np.zeros((g, g), dtype=bool)
        )

        # Gate vehicle/obstacle & construction with elevated 3D Voxel occupancy (Z > 0.5m) to kill wet-road reflections
        if voxel_occ_probs is not None and voxel_occ_probs.shape[0] >= 2:
            elev = voxel_occ_probs[1:].max(axis=0).astype(np.float32)
            if elev.shape != (g, g):
                elev = cv2.resize(elev, (g, g), interpolation=cv2.INTER_LINEAR)
            elev = cv2.dilate(elev, np.ones((3, 3), dtype=np.uint8), iterations=1)
            valid_obs &= elev >= self.vox_height_thresh
            valid_const &= elev >= 0.25

        ped_raw = self._filter_pedestrian_mask(bev_semantic_probs[1] >= self.ped_prob_thresh, g)
        if voxel_occ_probs is not None and voxel_occ_probs.shape[0] >= 4:
            human_vox = voxel_occ_probs[1:4].max(axis=0).astype(np.float32)
            if human_vox.shape != (g, g):
                human_vox = cv2.resize(human_vox, (g, g), interpolation=cv2.INTER_LINEAR)
            human_vox = cv2.dilate(human_vox, np.ones((5, 5), dtype=np.uint8), iterations=1)
            high_conf_ped = bev_semantic_probs[1] >= 0.72
            ped_mask = ped_raw & (high_conf_ped | (human_vox >= 0.20))
        else:
            ped_mask = ped_raw

        min_ped_dist = float("inf")
        min_obs_dist = float("inf")
        min_const_dist = float("inf")

        ped_lat_offsets = np.linspace(-self.ped_corridor_half_width_m, self.ped_corridor_half_width_m, 9)
        veh_lat_offsets = (-self.corridor_half_width_m * 0.75, 0.0, self.corridor_half_width_m * 0.75)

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

                # Wide pedestrian crosswalk corridor (0.8m .. 20.0m, +/-2.2m)
                if 0.8 <= c[0] and dist_m <= self.ped_max_dist_m:
                    for lat in ped_lat_offsets:
                        q = c + float(lat) * normal
                        col, row = ego_xy_to_bev_px(
                            float(q[0]), float(q[1]), grid_size=g, x_range=BEV_X_RANGE, y_range=BEV_Y_RANGE
                        )
                        ri = int(np.clip(round(row), 0, g - 1))
                        ci = int(np.clip(round(col), 0, g - 1))
                        if ped_mask[ri, ci] and dist_m < min_ped_dist:
                            min_ped_dist = dist_m

                # Vehicle / 3D obstacle / workzone forward lane corridor
                if 1.8 <= c[0] and dist_m <= 14.0:
                    for lat in veh_lat_offsets:
                        q = c + float(lat) * normal
                        col, row = ego_xy_to_bev_px(
                            float(q[0]), float(q[1]), grid_size=g, x_range=BEV_X_RANGE, y_range=BEV_Y_RANGE
                        )
                        ri = int(np.clip(round(row), 0, g - 1))
                        ci = int(np.clip(round(col), 0, g - 1))
                        if valid_obs[ri, ci] and dist_m < min_obs_dist:
                            min_obs_dist = dist_m
                        if valid_const[ri, ci] and dist_m < min_const_dist:
                            min_const_dist = dist_m

        if min_ped_dist < self.ped_max_dist_m:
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
        voxel_occ_probs: np.ndarray | None = None,
    ) -> SafetyOutput:
        """Apply deterministic braking envelope for red lights, signs, work zones, pedestrians & obstacles."""
        safe_speed = float(target_speed)
        safe_stop = float(stop_prob)
        reason = "CLEAR"
        min_dist = -1.0

        # 1. Traffic light check with temporal debounce/hysteresis (index 2 == YELLOW, index 3 == RED)
        if not hasattr(self, "_red_streak"):
            self._red_streak = 0
            self._red_hold = 0
        p_green = float(tl_probs[1]) if len(tl_probs) > 1 else 0.0
        p_yellow = float(tl_probs[2]) if len(tl_probs) > 2 else 0.0
        p_red = float(tl_probs[3]) if len(tl_probs) > 3 else 0.0
        eff_tl_dist = tl_dist_m if tl_dist_m > 0.0 else 15.0

        if p_red >= 0.85:
            self._red_streak = 2
            self._red_hold = 5
        elif p_red >= 0.55:
            self._red_streak += 1
            if self._red_streak >= 2:
                self._red_hold = 5
        else:
            self._red_streak = 0
            if p_green >= 0.50:
                self._red_hold = 0
            elif self._red_hold > 0:
                self._red_hold -= 1

        if self._red_hold > 0 and eff_tl_dist <= self.red_light_max_dist_m:
            # Progressive smooth braking envelope: gentle decel far (12..24m), firm stop near (<6m)
            decel = 1.9 if eff_tl_dist > 12.0 else self.max_decel_mps2
            stop_margin = max(0.0, eff_tl_dist - 4.0)
            v_limit = math.sqrt(2.0 * decel * stop_margin)
            if eff_tl_dist < 5.5:
                v_limit = 0.0
                safe_stop = max(safe_stop, 0.95)
            else:
                safe_stop = max(safe_stop, 0.72 if v_limit < 1.2 else safe_stop)
            safe_speed = min(safe_speed, v_limit)
            reason = "RED_LIGHT"
            min_dist = eff_tl_dist
        elif p_yellow >= 0.60 and 8.0 <= eff_tl_dist <= 22.0:
            stop_margin = max(0.0, eff_tl_dist - 4.5)
            v_limit = math.sqrt(2.0 * 2.1 * stop_margin)
            safe_speed = min(safe_speed, v_limit)
            reason = "RED_LIGHT"
            min_dist = eff_tl_dist

        # 2. Traffic sign check (1=STOP, 2=CONSTRUCTION, 3=SPEED_LIMIT, 4=YIELD)
        if sign_probs is not None and len(sign_probs) >= 3:
            p_stop_sign = float(sign_probs[1])
            p_work_sign = float(sign_probs[2])
            p_yield_sign = float(sign_probs[4]) if len(sign_probs) > 4 else 0.0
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
            elif p_yield_sign >= 0.55 and eff_sign_dist <= 18.0:
                if safe_speed > 6.0:
                    safe_speed = 6.0
                if reason == "CLEAR":
                    reason = "STOP_SIGN"
                    min_dist = eff_sign_dist

        # 3. BEV Pedestrian / Vehicle / Obstacle / Construction corridor check
        bev_reason, bev_dist = self._check_corridor_occupancy(
            waypoints_ego, bev_semantic_probs, voxel_occ_probs=voxel_occ_probs
        )
        if bev_reason != "CLEAR":
            margin_m = 4.5 if bev_reason == "PEDESTRIAN_IN_PATH" else 3.8
            full_stop_m = 5.5 if bev_reason == "PEDESTRIAN_IN_PATH" else 4.2
            stop_margin = max(0.0, bev_dist - margin_m)
            v_limit = math.sqrt(2.0 * self.max_decel_mps2 * stop_margin)
            if bev_dist < full_stop_m:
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

        # 4. Crosswalk (ch 7) proactive caution when a pedestrian is nearby (more sensitive threshold)
        if bev_semantic_probs is not None and bev_semantic_probs.shape[0] >= 8:
            if float(bev_semantic_probs[7].max()) >= 0.50 and float(bev_semantic_probs[1].max()) >= 0.35:
                if safe_speed > 5.0:
                    safe_speed = 5.0
                if reason == "CLEAR":
                    reason = "PEDESTRIAN_IN_PATH"
                    min_dist = 12.0

        return SafetyOutput(
            target_speed=float(safe_speed),
            stop_prob=float(safe_stop),
            reason=reason,
            min_hazard_dist_m=float(min_dist),
        )

    @staticmethod
    def compute_lane_steer_correction(
        bev_semantic_probs: np.ndarray,
        solid_thresh: float = 0.50,
        max_steer_nudge: float = 0.20,
    ) -> float:
        """Compute gentle steering correction away from solid lane boundaries (oncoming lane / road edge).

        In ISO ego frame (+X forward, +Y left), CARLA steering is +right / -left.
        If solid_lane (channel 6) appears immediately on the left (+Y in [0.6m, 1.8m]), nudge right (+steer)
        to prevent drifting into oncoming traffic.
        """
        if bev_semantic_probs is None or bev_semantic_probs.shape[0] <= 6:
            return 0.0
        from data_pipeline.bev_targets import ego_xy_to_bev_px

        solid = bev_semantic_probs[6]
        g = solid.shape[0]
        left_hits = 0
        right_hits = 0
        for x_m in (3.0, 5.0, 7.0, 9.0):
            for y_m in (0.7, 1.1, 1.5):
                col_l, row_l = ego_xy_to_bev_px(x_m, y_m, grid_size=g, x_range=BEV_X_RANGE, y_range=BEV_Y_RANGE)
                if solid[int(np.clip(round(row_l), 0, g - 1)), int(np.clip(round(col_l), 0, g - 1))] >= solid_thresh:
                    left_hits += 1
                col_r, row_r = ego_xy_to_bev_px(x_m, -y_m, grid_size=g, x_range=BEV_X_RANGE, y_range=BEV_Y_RANGE)
                if solid[int(np.clip(round(row_r), 0, g - 1)), int(np.clip(round(col_r), 0, g - 1))] >= solid_thresh:
                    right_hits += 1
        if left_hits >= 3 and left_hits > right_hits:
            return float(min(max_steer_nudge, 0.04 * (left_hits - right_hits)))
        if right_hits >= 3 and right_hits > left_hits:
            return float(-min(max_steer_nudge, 0.04 * (right_hits - left_hits)))
        return 0.0

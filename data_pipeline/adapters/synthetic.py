"""Zero-download procedural 6-camera + analytical depth generator with vehicles, pedestrians, obstacles & traffic lights."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from data_pipeline.bev_targets import rasterize_bev_targets
from data_pipeline.schema import AgentBox3D, FrameSample
from models.geometry import load_sensor_rig, project_points_ego_to_image


class SyntheticDrivingAdapter:
    """Renders deterministic urban road scenes with vehicles, crossing pedestrians, obstacles & traffic lights."""

    def __init__(
        self,
        num_clips: int = 4,
        frames_per_clip: int = 32,
        image_hw: tuple[int, int] = (288, 512),
        sensors_yaml: str | Path = "configs/sensors.yaml",
        preset: str = "bench2drive_6cam",
    ) -> None:
        self.num_clips = num_clips
        self.frames_per_clip = frames_per_clip
        self.image_hw = image_hw
        self.calibs, _ = load_sensor_rig(sensors_yaml, preset=preset)

    @staticmethod
    def _ego_trajectory(clip_idx: int, t_s: float) -> tuple[float, float, float, float, float, int, float]:
        """Return (x, y, yaw_rad, speed_mps, stop_flag, tl_state, tl_dist_m)."""
        phase = t_s % 6.0
        if 2.0 <= phase <= 2.9:
            tl_state = 3  # Red
            tl_dist = 14.0
            speed = 0.0
            stop_flag = 1.0
        elif 1.4 <= phase < 2.0:
            tl_state = 2  # Yellow
            tl_dist = 18.0
            speed = 3.5
            stop_flag = 0.0
        elif phase < 1.4:
            tl_state = 1  # Green
            tl_dist = 24.0
            speed = 8.5
            stop_flag = 0.0
        else:
            tl_state = 0  # None
            tl_dist = -1.0
            speed = 8.0 + 1.5 * math.sin(0.5 * t_s + clip_idx)
            stop_flag = 0.0

        s = t_s * 6.5
        amp = 6.0 + (clip_idx % 3) * 2.0
        freq = 0.06
        x = s
        y = amp * math.sin(freq * s + clip_idx)
        dy_dx = amp * freq * math.cos(freq * s + clip_idx)
        yaw = math.atan(dy_dx)
        return x, y, yaw, speed, stop_flag, tl_state, tl_dist

    @staticmethod
    def _build_synthetic_agents(clip_idx: int, frame_idx: int) -> list[AgentBox3D]:
        """Deterministic lead vehicle, crossing pedestrian, and roadside obstacle in ego frame."""
        t = frame_idx * 0.1
        lead_x = 16.0 + 2.5 * math.sin(0.6 * t + clip_idx)
        ped_y = 5.0 - ((frame_idx % 20) * 0.45)  # Pedestrian crossing left -> right
        obs_y = -2.1 if (clip_idx % 2 == 0) else 2.8
        return [
            AgentBox3D(
                category="vehicle",
                x=lead_x,
                y=0.2 * math.sin(t),
                z=0.75,
                length=4.4,
                width=1.9,
                height=1.5,
                yaw=0.0,
                vx=6.5,
                vy=0.0,
            ),
            AgentBox3D(
                category="pedestrian",
                x=11.5,
                y=ped_y,
                z=0.9,
                length=0.6,
                width=0.6,
                height=1.7,
                yaw=-math.pi / 2.0,
                vx=0.0,
                vy=-1.4,
            ),
            AgentBox3D(
                category="obstacle",
                x=21.0,
                y=obs_y,
                z=0.45,
                length=1.0,
                width=1.0,
                height=0.9,
                yaw=0.0,
                vx=0.0,
                vy=0.0,
            ),
        ]

    def _draw_3d_cues_on_camera(
        self,
        img: np.ndarray,
        depth: np.ndarray,
        calib,
        agents: list[AgentBox3D],
        tl_state: int,
        tl_dist_m: float,
    ) -> None:
        """Project simple colored boxes for vehicles/pedestrians/obstacles & traffic lights into camera."""
        import cv2

        h, w = img.shape[:2]
        color_map = {
            "vehicle": (40, 120, 245),
            "pedestrian": (235, 65, 220),
            "obstacle": (245, 165, 35),
        }
        for ag in agents:
            pts_3d = np.array(
                [
                    [ag.x - ag.length * 0.5, ag.y - ag.width * 0.5, 0.0],
                    [ag.x + ag.length * 0.5, ag.y + ag.width * 0.5, ag.height],
                ],
                dtype=np.float32,
            )
            uv, z, _ = project_points_ego_to_image(pts_3d, calib)
            if np.all(z > 0.5):
                x0, x1 = int(np.clip(min(uv[:, 0]) - 6, 0, w - 1)), int(np.clip(max(uv[:, 0]) + 6, 0, w - 1))
                y0, y1 = int(np.clip(min(uv[:, 1]) - 6, 0, h - 1)), int(np.clip(max(uv[:, 1]) + 6, 0, h - 1))
                if x1 > x0 + 2 and y1 > y0 + 2:
                    cv2.rectangle(img, (x0, y0), (x1, y1), color_map.get(ag.category, (200, 200, 200)), -1)
                    depth[y0:y1, x0:x1] = float(np.mean(z))

        if tl_state > 0 and tl_dist_m > 0.0:
            tl_colors = {1: (40, 235, 85), 2: (245, 210, 40), 3: (250, 45, 55)}
            tl_pt = np.array([[tl_dist_m, 2.2, 4.2]], dtype=np.float32)
            uv_tl, z_tl, valid_tl = project_points_ego_to_image(tl_pt, calib)
            if bool(valid_tl[0]):
                cx, cy = int(uv_tl[0, 0]), int(uv_tl[0, 1])
                cv2.rectangle(img, (max(0, cx - 10), max(0, cy - 16)), (min(w - 1, cx + 10), min(h - 1, cy + 16)), (25, 25, 30), -1)
                cv2.circle(img, (cx, cy), 7, tl_colors[tl_state], -1)

    def render_frame_from_pose(
        self,
        clip_id: str,
        town: str,
        frame_idx: int,
        x: float,
        y: float,
        yaw: float,
        speed: float,
        stop_flag: float,
        route_waypoints: np.ndarray,
        expert_waypoints: np.ndarray,
        controls: tuple[float, float, float] = (0.0, 0.4, 0.0),
        agents: list[AgentBox3D] | None = None,
        tl_state: int = 0,
        tl_dist_m: float = -1.0,
    ) -> FrameSample:
        """Render 6 camera views + exact analytical ground-plane & object depth."""
        h, w = self.image_hw
        c_yaw, s_yaw = math.cos(yaw), math.sin(yaw)
        T_world_ego = np.eye(4, dtype=np.float32)
        T_world_ego[0, 0], T_world_ego[0, 1] = c_yaw, -s_yaw
        T_world_ego[1, 0], T_world_ego[1, 1] = s_yaw, c_yaw
        T_world_ego[0, 3], T_world_ego[1, 3] = x, y

        if agents is None:
            agents = self._build_synthetic_agents(0, frame_idx)

        rgbs = []
        depths = []
        ys = np.arange(h, dtype=np.float32)
        xs = np.arange(w, dtype=np.float32)
        gy, gx = np.meshgrid(ys, xs, indexing="ij")
        pix = np.stack([gx, gy, np.ones_like(gx)], axis=-1)

        for calib in self.calibs:
            K_inv = np.linalg.inv(calib.K.astype(np.float64)).astype(np.float32)
            dirs_cam = pix @ K_inv.T
            T_ego_cam = calib.T_ego_from_cam
            dirs_ego = dirs_cam @ T_ego_cam[:3, :3].T
            ox, oy, oz = T_ego_cam[:3, 3]

            dz = dirs_ego[:, :, 2]
            is_ground = dz < -0.008
            t_ground = np.where(is_ground, -oz / np.where(is_ground, dz, -1.0), 120.0)
            t_ground = np.clip(t_ground, 0.5, 120.0)

            wx = ox + t_ground * dirs_ego[:, :, 0]
            wy = oy + t_ground * dirs_ego[:, :, 1]
            world_x = c_yaw * wx - s_yaw * wy + x
            world_y = s_yaw * wx + c_yaw * wy + y

            dist_from_road = np.abs(world_y - 6.0 * np.sin(0.06 * world_x))
            on_road = dist_from_road < 4.0
            center_dash = (np.abs(dist_from_road) < 0.14) & ((np.floor(world_x / 3.0) % 2) == 0)
            edge_line = np.abs(dist_from_road - 3.6) < 0.14
            checker = ((np.floor(world_x * 0.5) + np.floor(world_y * 0.5)) % 2) == 0

            img = np.zeros((h, w, 3), dtype=np.uint8)
            sky_grad = np.clip(185 - gy * 0.35, 100, 210).astype(np.uint8)
            img[:, :, 0] = sky_grad // 2
            img[:, :, 1] = sky_grad - 20
            img[:, :, 2] = sky_grad

            ground_rgb = np.zeros((h, w, 3), dtype=np.uint8)
            ground_rgb[:, :, 0] = np.where(on_road, np.where(checker, 58, 66), np.where(checker, 48, 60))
            ground_rgb[:, :, 1] = np.where(on_road, np.where(checker, 60, 68), np.where(checker, 98, 112))
            ground_rgb[:, :, 2] = np.where(on_road, np.where(checker, 66, 74), np.where(checker, 52, 62))
            ground_rgb[center_dash] = (235, 195, 65)
            ground_rgb[edge_line] = (230, 235, 240)

            img[is_ground] = ground_rgb[is_ground]
            depth = np.where(is_ground, t_ground, 95.0).astype(np.float32)

            self._draw_3d_cues_on_camera(img, depth, calib, agents, tl_state, tl_dist_m)
            rgbs.append(img)
            depths.append(depth)

        bev_meta = rasterize_bev_targets(agents, route_waypoints, expert_waypoints)
        return FrameSample(
            clip_id=clip_id,
            town=town,
            frame_idx=frame_idx,
            timestamp_s=frame_idx * 0.1,
            rgb_6cam=np.stack(rgbs, axis=0),
            calibs=self.calibs,
            ego_pose_4x4=T_world_ego,
            ego_speed_mps=speed,
            route_waypoints=route_waypoints,
            expert_waypoints=expert_waypoints,
            target_speed_mps=speed,
            stop_flag=stop_flag,
            controls=controls,
            depth_6cam=np.stack(depths, axis=0),
            agents=agents,
            traffic_light_state=tl_state,
            traffic_light_dist_m=tl_dist_m,
            hazard_obstacle=float(bev_meta["hazard_obstacle"]),
            hazard_pedestrian=float(bev_meta["hazard_pedestrian"]),
        )

    def load_clip(self, clip_idx: int = 0) -> list[FrameSample]:
        town = "Town05" if clip_idx == self.num_clips - 1 else f"Town0{(clip_idx % 4) + 1}"
        clip_id = f"SyntheticScenario_{town}_Route{clip_idx:02d}_Weather01"
        traj = [self._ego_trajectory(clip_idx, i * 0.1) for i in range(self.frames_per_clip)]

        frames: list[FrameSample] = []
        for i, (x, y, yaw, speed, stop_flag, tl_state, tl_dist) in enumerate(traj):
            c_yaw, s_yaw = math.cos(-yaw), math.sin(-yaw)

            def to_ego(px: float, py: float) -> np.ndarray:
                dx, dy = px - x, py - y
                return np.array([c_yaw * dx - s_yaw * dy, s_yaw * dx + c_yaw * dy], dtype=np.float32)

            future_wps = np.stack(
                [to_ego(*traj[min(i + k * 2, len(traj) - 1)][:2]) for k in range(1, 9)], axis=0
            )
            route_wps = np.stack(
                [to_ego(*traj[min(i + k * 3, len(traj) - 1)][:2]) for k in range(1, 11)], axis=0
            )
            steer = float(np.clip(future_wps[2, 1] / 10.0, -1.0, 1.0))
            throttle = 0.0 if stop_flag > 0.5 else 0.45
            brake = 1.0 if stop_flag > 0.5 else 0.0
            agents = self._build_synthetic_agents(clip_idx, i)

            frames.append(
                self.render_frame_from_pose(
                    clip_id=clip_id,
                    town=town,
                    frame_idx=i,
                    x=x,
                    y=y,
                    yaw=yaw,
                    speed=speed,
                    stop_flag=stop_flag,
                    route_waypoints=route_wps,
                    expert_waypoints=future_wps,
                    controls=(steer, throttle, brake),
                    agents=agents,
                    tl_state=tl_state,
                    tl_dist_m=tl_dist,
                )
            )
        return frames

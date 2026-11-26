"""Canonical frame and chunk data schemas shared across all dataset adapters."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from models.geometry import CameraCalibration


@dataclass(frozen=True)
class AgentBox3D:
    """3D bounding box & velocity in ISO right-handed ego frame (+X fwd, +Y left, +Z up)."""

    category: str       # "vehicle" | "pedestrian" | "obstacle"
    x: float
    y: float
    z: float
    length: float
    width: float
    height: float
    yaw: float = 0.0    # radians in ego frame
    vx: float = 0.0     # m/s in ego frame
    vy: float = 0.0     # m/s in ego frame


@dataclass
class FrameSample:
    """Normalized single-timestep 6-camera frame in ISO 8855 right-handed ego coordinates."""

    clip_id: str
    town: str
    frame_idx: int
    timestamp_s: float
    rgb_6cam: np.ndarray | None        # [6, H, W, 3] uint8 RGB (or None when lazy=True)
    calibs: list[CameraCalibration]    # length 6
    ego_pose_4x4: np.ndarray           # [4, 4] float32 world_from_ego
    ego_speed_mps: float
    route_waypoints: np.ndarray        # [10, 2] float32 ego-frame route points
    expert_waypoints: np.ndarray       # [8, 2] float32 future ego-frame trajectory
    target_speed_mps: float
    stop_flag: float                   # 1.0 if braking/red-light/obstacle stop, else 0.0
    controls: tuple[float, float, float] = (0.0, 0.0, 0.0)  # (steer, throttle, brake)
    depth_6cam: np.ndarray | None = None  # Optional [6, H, W] float32 metric depth (m)
    agents: list[AgentBox3D] = field(default_factory=list)
    traffic_light_state: int = 0       # 0=none, 1=green, 2=yellow, 3=red
    traffic_light_dist_m: float = -1.0
    sign_state: int = 0                # 0=none, 1=stop, 2=construction, 3=speed_limit, 4=yield
    sign_dist_m: float = -1.0
    hazard_obstacle: float = 0.0
    hazard_pedestrian: float = 0.0
    nav_command: int = 4               # CARLA RoadOption (4=LANEFOLLOW)
    rgb_paths: list[Path] | None = None
    image_hw: tuple[int, int] = (288, 512)
    front_hr_hw: tuple[int, int] = (576, 1024)
    metadata: dict = field(default_factory=dict)

    def load_rgb_6cam(self) -> np.ndarray:
        """Return [6, H, W, 3] uint8 RGB, decoding lazily from disk if needed."""
        if self.rgb_6cam is not None:
            return self.rgb_6cam
        if not self.rgb_paths:
            raise ValueError(f"FrameSample {self.clip_id}#{self.frame_idx} has neither rgb_6cam nor rgb_paths.")
        h, w = self.image_hw
        rgbs = []
        for p in self.rgb_paths:
            bgr = cv2.imread(str(p), cv2.IMREAD_COLOR)
            if bgr is None:
                raise FileNotFoundError(f"Failed to read camera frame: {p}")
            if (bgr.shape[0], bgr.shape[1]) != (h, w):
                bgr = cv2.resize(bgr, (w, h), interpolation=cv2.INTER_AREA)
            rgbs.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        return np.stack(rgbs, axis=0)

    def load_rgb_6cam_and_front_hr(self) -> tuple[np.ndarray, np.ndarray]:
        """Return ([6, H, W, 3], [H_hr, W_hr, 3]) reading each file at most once."""
        f_h, f_w = self.front_hr_hw
        if self.rgb_6cam is not None:
            front = self.rgb_6cam[0]
            if (front.shape[0], front.shape[1]) != (f_h, f_w):
                front_hr = cv2.resize(front, (f_w, f_h), interpolation=cv2.INTER_CUBIC)
            else:
                front_hr = front
            return self.rgb_6cam, front_hr

        if not self.rgb_paths:
            raise ValueError(f"FrameSample {self.clip_id}#{self.frame_idx} has neither rgb_6cam nor rgb_paths.")
        h, w = self.image_hw
        rgbs = []
        front_hr: np.ndarray | None = None
        for cam_idx, p in enumerate(self.rgb_paths):
            bgr = cv2.imread(str(p), cv2.IMREAD_COLOR)
            if bgr is None:
                raise FileNotFoundError(f"Failed to read camera frame: {p}")
            rgb_full = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            if cam_idx == 0:
                if (rgb_full.shape[0], rgb_full.shape[1]) != (f_h, f_w):
                    front_hr = cv2.resize(rgb_full, (f_w, f_h), interpolation=cv2.INTER_AREA)
                else:
                    front_hr = rgb_full
            if (rgb_full.shape[0], rgb_full.shape[1]) != (h, w):
                rgb_small = cv2.resize(rgb_full, (w, h), interpolation=cv2.INTER_AREA)
            else:
                rgb_small = rgb_full
            rgbs.append(rgb_small)
        return np.stack(rgbs, axis=0), front_hr


@dataclass
class ChunkSample:
    """8-frame temporal chunk for Reality View DiT training & evaluation."""

    clip_id: str
    frames: list[FrameSample]          # length 8
    theta_rad: np.ndarray              # [8] float32 orbital angles
    target_rgb: np.ndarray             # [8, H, W, 3] uint8 RGB
    valid_mask: np.ndarray             # [8, H, W] float32 in [0, 1]
    target_mode: str                   # "heldout_nvs" | "pseudo_orbital"

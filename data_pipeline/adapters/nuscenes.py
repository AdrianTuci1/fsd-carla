"""Adapter for real-world 6-camera nuScenes dataset tables."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from data_pipeline.schema import FrameSample
from models.geometry import CameraCalibration

NUSCENES_CAMS = [
    "CAM_FRONT",
    "CAM_FRONT_LEFT",
    "CAM_FRONT_RIGHT",
    "CAM_BACK",
    "CAM_BACK_LEFT",
    "CAM_BACK_RIGHT",
]


def _quat_to_rot(q_wxyz: list[float]) -> np.ndarray:
    w, x, y, z = q_wxyz
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def _pose_from_rt(trans: list[float], rot_wxyz: list[float]) -> np.ndarray:
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = _quat_to_rot(rot_wxyz)
    T[:3, 3] = np.array(trans, dtype=np.float64)
    return T


class NuScenesAdapter:
    """Parses nuScenes metadata JSONs (v1.0-mini / v1.0-trainval) into FrameSample lists."""

    def __init__(
        self,
        root_dir: str | Path,
        version: str = "v1.0-mini",
        image_hw: tuple[int, int] = (288, 512),
    ) -> None:
        self.root_dir = Path(root_dir)
        self.meta_dir = self.root_dir / version
        self.image_hw = image_hw

        self._scenes = self._read_table("scene.json")
        self._samples = {r["token"]: r for r in self._read_table("sample.json")}
        self._sample_data = {r["token"]: r for r in self._read_table("sample_data.json")}
        self._ego_poses = {r["token"]: r for r in self._read_table("ego_pose.json")}
        self._calib_sensors = {r["token"]: r for r in self._read_table("calibrated_sensor.json")}
        self._sensors = {r["token"]: r for r in self._read_table("sensor.json")}

        # Index keyframe sample_data by (sample_token, channel)
        self._cam_lookup: dict[tuple[str, str], dict] = {}
        for sd in self._sample_data.values():
            if not sd.get("is_key_frame", False):
                continue
            cs = self._calib_sensors[sd["calibrated_sensor_token"]]
            ch = self._sensors[cs["sensor_token"]]["channel"]
            if ch in NUSCENES_CAMS:
                self._cam_lookup[(sd["sample_token"], ch)] = sd

    def _read_table(self, name: str) -> list[dict]:
        p = self.meta_dir / name
        if not p.is_file():
            raise FileNotFoundError(f"Missing nuScenes table: {p}")
        with open(p, "r", encoding="utf-8") as f:
            return json.load(f)

    @property
    def scene_names(self) -> list[str]:
        return [s["name"] for s in self._scenes]

    def load_scene(self, scene_idx: int = 0) -> list[FrameSample]:
        scene = self._scenes[scene_idx]
        tok = scene["first_sample_token"]
        raw_samples = []
        while tok:
            s = self._samples[tok]
            raw_samples.append(s)
            tok = s["next"]

        h, w = self.image_hw
        poses_world: list[np.ndarray] = []
        timestamps: list[float] = []
        for s in raw_samples:
            sd_front = self._cam_lookup[(s["token"], "CAM_FRONT")]
            ep = self._ego_poses[sd_front["ego_pose_token"]]
            poses_world.append(_pose_from_rt(ep["translation"], ep["rotation"]))
            timestamps.append(sd_front["timestamp"] * 1e-6)

        frames: list[FrameSample] = []
        n = len(raw_samples)
        for i, s in enumerate(raw_samples):
            rgbs = []
            calibs = []
            for ch in NUSCENES_CAMS:
                sd = self._cam_lookup[(s["token"], ch)]
                cs = self._calib_sensors[sd["calibrated_sensor_token"]]
                img_path = self.root_dir / sd["filename"]
                bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
                orig_h, orig_w = bgr.shape[:2]
                rgb = cv2.cvtColor(cv2.resize(bgr, (w, h), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
                rgbs.append(rgb)

                K = np.array(cs["camera_intrinsic"], dtype=np.float32)
                K[0, :] *= w / float(orig_w)
                K[1, :] *= h / float(orig_h)
                T_ego_cam = _pose_from_rt(cs["translation"], cs["rotation"])
                T_cam_ego = np.linalg.inv(T_ego_cam).astype(np.float32)
                calibs.append(CameraCalibration(name=ch, K=K, T_cam_from_ego=T_cam_ego, width=w, height=h))

            dt = max(timestamps[min(i + 1, n - 1)] - timestamps[i], 0.5)
            p0 = poses_world[i][:2, 3]
            p1 = poses_world[min(i + 1, n - 1)][:2, 3]
            speed = float(np.linalg.norm(p1 - p0) / dt) if i < n - 1 else 0.0

            T_ego_w = np.linalg.inv(poses_world[i])
            future_wps = []
            for k in range(1, 9):
                j = min(i + k, n - 1)
                pw = np.array([poses_world[j][0, 3], poses_world[j][1, 3], 0.0, 1.0])
                future_wps.append((T_ego_w @ pw)[:2].astype(np.float32))

            route_wps = []
            for k in range(1, 11):
                j = min(i + k * 2, n - 1)
                pw = np.array([poses_world[j][0, 3], poses_world[j][1, 3], 0.0, 1.0])
                route_wps.append((T_ego_w @ pw)[:2].astype(np.float32))

            frames.append(
                FrameSample(
                    clip_id=scene["name"],
                    town="nuScenes",
                    frame_idx=i,
                    timestamp_s=timestamps[i],
                    rgb_6cam=np.stack(rgbs, axis=0),
                    calibs=calibs,
                    ego_pose_4x4=poses_world[i].astype(np.float32),
                    ego_speed_mps=speed,
                    route_waypoints=np.stack(route_wps, axis=0),
                    expert_waypoints=np.stack(future_wps, axis=0),
                    target_speed_mps=speed,
                    stop_flag=1.0 if speed < 0.3 else 0.0,
                )
            )
        return frames

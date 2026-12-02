"""Pluggable simulation backends for Cloud Run prototyping and GCE CARLA evaluation."""

from __future__ import annotations

import math
import os
from pathlib import Path

import cv2
import numpy as np

from data_pipeline.adapters.bench2drive import Bench2DriveAdapter
from data_pipeline.adapters.synthetic import SyntheticDrivingAdapter
from data_pipeline.schema import FrameSample
from models.geometry import load_sensor_rig


class ReplayKinematicBackend:
    """Cloud Run scale-to-zero prototyping backend.

    Uses real Bench2Drive clips (when mounted from GCS FUSE) or procedural SyntheticDrivingAdapter,
    and steps a live Kinematic Bicycle Model from the policy's (steer, throttle, brake).
    """

    def __init__(
        self,
        dataset_kind: str = "synthetic",
        data_dir: str | Path | None = None,
        split: str = "val",
        dt: float = 0.05,
    ) -> None:
        self.dt = dt
        self.synth = SyntheticDrivingAdapter(num_clips=4, frames_per_clip=80)
        self.clips: list[list[FrameSample]] = []

        if dataset_kind.startswith("bench2drive") and data_dir and Path(data_dir).is_dir():
            adapter = Bench2DriveAdapter(root_dir=data_dir, split=split)
            if adapter.clips:
                self.clips = [adapter.load_clip(c) for c in adapter.clips[:4]]

        if not self.clips:
            self.clips = [self.synth.load_clip(i) for i in range(self.synth.num_clips)]

        self.clip_idx = 0
        self.step_idx = 0
        self.x = 0.0
        self.y = 0.0
        self.yaw = 0.0
        self.speed = 5.0

    @property
    def scenario_names(self) -> list[str]:
        return [c[0].clip_id for c in self.clips]

    @property
    def num_frames(self) -> int:
        return len(self.clips[self.clip_idx])

    @property
    def frame_idx(self) -> int:
        return int(self.step_idx)

    def reset(self, clip_idx: int = 0) -> FrameSample:
        self.clip_idx = clip_idx % len(self.clips)
        self.step_idx = 0
        f0 = self.clips[self.clip_idx][0]
        self.x = float(f0.ego_pose_4x4[0, 3])
        self.y = float(f0.ego_pose_4x4[1, 3])
        self.yaw = math.atan2(float(f0.ego_pose_4x4[1, 0]), float(f0.ego_pose_4x4[0, 0]))
        self.speed = float(f0.ego_speed_mps)
        return f0

    def seek(self, frame_idx: int) -> FrameSample:
        clip = self.clips[self.clip_idx]
        self.step_idx = int(max(0, min(len(clip) - 1, frame_idx)))
        f = clip[self.step_idx]
        self.x = float(f.ego_pose_4x4[0, 3])
        self.y = float(f.ego_pose_4x4[1, 3])
        self.yaw = math.atan2(float(f.ego_pose_4x4[1, 0]), float(f.ego_pose_4x4[0, 0]))
        self.speed = float(f.ego_speed_mps)
        return f

    def step(self, steer: float, throttle: float, brake: float) -> FrameSample:
        clip = self.clips[self.clip_idx]
        self.step_idx = (self.step_idx + 1) % len(clip)
        ref = clip[self.step_idx]

        # Kinematic bicycle integration
        wheelbase = 2.875
        accel = throttle * 4.5 - brake * 7.5 - 0.05 * self.speed
        self.speed = max(0.0, min(22.0, self.speed + accel * self.dt))
        steer_angle = steer * 0.45
        self.yaw += (self.speed / wheelbase) * math.tan(steer_angle) * self.dt
        self.x += self.speed * math.cos(self.yaw) * self.dt
        self.y += self.speed * math.sin(self.yaw) * self.dt

        # If using procedural synthetic clip, re-render exact cameras from live kinematic pose
        if ref.clip_id.startswith("SyntheticScenario"):
            return self.synth.render_frame_from_pose(
                clip_id=ref.clip_id,
                town=ref.town,
                frame_idx=self.step_idx,
                x=self.x,
                y=self.y,
                yaw=self.yaw,
                speed=self.speed,
                stop_flag=ref.stop_flag,
                route_waypoints=ref.route_waypoints,
                expert_waypoints=ref.expert_waypoints,
                controls=(steer, throttle, brake),
            )

        return ref


class CarlaLiveBackend:
    """Connects to co-located or remote CARLA 0.9.16 headless server via CarlaClosedLoopEnv."""

    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 2000,
        town: str = "Town05",
        env=None,
    ) -> None:
        if env is not None:
            self.env = env
        else:
            from sim.carla_env import CarlaClosedLoopEnv

            self.env = CarlaClosedLoopEnv(host=host, port=port, town=town)
        self.town = town
        self.last_reward: float = 0.0
        self.last_done: bool = False
        self.last_info: dict = {}

    @property
    def scenario_names(self) -> list[str]:
        return [f"{self.town}_CARLA_Live"]

    @property
    def num_frames(self) -> int:
        return 1

    @property
    def frame_idx(self) -> int:
        return 0

    def seek(self, frame_idx: int) -> FrameSample:
        del frame_idx
        return self.reset(0)

    def reset(self, clip_idx: int = 0) -> FrameSample:
        sample, info = self.env.reset(route_idx=clip_idx, town=self.town)
        self.last_reward = 0.0
        self.last_done = False
        self.last_info = info
        return sample

    def step(self, steer: float, throttle: float, brake: float) -> FrameSample:
        sample, reward, done, info = self.env.step(steer, throttle, brake)
        self.last_reward = reward
        self.last_done = done
        self.last_info = info
        return sample

    def close(self) -> None:
        self.env.close()


class UE58ShardReplayBackend:
    """Streams recorded 6-cam CARLA UE 5.8 validation .npz shards with instant timeline seeking."""

    def __init__(
        self,
        data_dir: str | Path,
        sensors_yaml: str | Path = "configs/sensors.yaml",
    ) -> None:
        all_shards = sorted(Path(data_dir).glob("ep_*.npz"))
        val_shards = [s for i, s in enumerate(all_shards) if i % 8 == 7]
        self.shards = val_shards if val_shards else all_shards[:8]
        if not self.shards:
            raise FileNotFoundError(f"No ep_*.npz shards found in {data_dir}")
        self.calibs, _ = load_sensor_rig(sensors_yaml, preset="bench2drive_6cam")
        self.clip_idx = 0
        self.step_idx = 0
        self._blob: dict[str, np.ndarray] | None = None
        self._town = "Town10HD"
        self._n = 0
        self._names = [f"{s.stem}" for s in self.shards]
        self.reset(0)

    @property
    def scenario_names(self) -> list[str]:
        return self._names

    @property
    def num_frames(self) -> int:
        return self._n

    @property
    def frame_idx(self) -> int:
        return int(self.step_idx)

    def _load_shard(self, idx: int) -> None:
        self.clip_idx = idx % len(self.shards)
        sp = self.shards[self.clip_idx]
        with np.load(sp, allow_pickle=True) as z:
            self._blob = {k: z[k] for k in z.files}
        self._town = str(self._blob["town"].item()) if "town" in self._blob else "Town10HD"
        self._n = int(self._blob["ego_speeds"].shape[0])
        self._names[self.clip_idx] = f"{sp.stem} ({self._town})"
        self.step_idx = 0

    def _get_frame(self, idx: int) -> FrameSample:
        assert self._blob is not None
        fi = int(max(0, min(self._n - 1, idx)))
        cams = []
        for ci in range(6):
            raw_b = bytes(self._blob["cam_jpgs"][fi, ci])
            bgr = cv2.imdecode(np.frombuffer(raw_b, np.uint8), cv2.IMREAD_COLOR)
            cams.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        rgb_6cam = np.stack(cams, axis=0)
        d_low = self._blob["depths_low"][fi].astype(np.float32) if "depths_low" in self._blob else None
        depth_6cam = (
            np.stack([cv2.resize(d_low[ci], (512, 288), interpolation=cv2.INTER_NEAREST) for ci in range(6)], axis=0)
            if d_low is not None
            else None
        )
        return FrameSample(
            clip_id=self._names[self.clip_idx],
            town=self._town,
            frame_idx=fi,
            timestamp_s=float(fi) * 0.1,
            rgb_6cam=rgb_6cam,
            calibs=self.calibs,
            ego_pose_4x4=self._blob["ego_poses"][fi].astype(np.float32),
            ego_speed_mps=float(self._blob["ego_speeds"][fi]),
            route_waypoints=self._blob["routes"][fi].astype(np.float32),
            expert_waypoints=self._blob["expert_wps"][fi].astype(np.float32),
            target_speed_mps=float(self._blob["tgt_speeds"][fi]),
            stop_flag=float(self._blob["stop_flags"][fi]),
            depth_6cam=depth_6cam,
            traffic_light_state=int(self._blob["tl_states"][fi]),
            traffic_light_dist_m=float(self._blob["tl_dists"][fi]),
            sign_state=int(self._blob["sign_states"][fi]),
            sign_dist_m=float(self._blob["sign_dists"][fi]),
        )

    def reset(self, clip_idx: int = 0) -> FrameSample:
        self._load_shard(clip_idx)
        return self._get_frame(0)

    def seek(self, frame_idx: int) -> FrameSample:
        self.step_idx = int(max(0, min(self._n - 1, frame_idx)))
        return self._get_frame(self.step_idx)

    def step(self, steer: float, throttle: float, brake: float) -> FrameSample:
        del steer, throttle, brake
        self.step_idx = (self.step_idx + 1) % max(1, self._n)
        return self._get_frame(self.step_idx)


def create_sim_backend(
    kind: str | None = None,
    dataset_kind: str | None = None,
    data_dir: str | None = None,
    split: str = "val",
):
    backend_kind = kind or os.getenv("SIM_BACKEND", "replay_kinematic")
    ds_kind = dataset_kind or os.getenv("SIM_DATASET", "bench2drive_v004")
    ds_dir = data_dir or os.getenv("DATA_DIR", "/mnt/gcs/datasets")

    if backend_kind == "carla":
        host = os.getenv("CARLA_HOST", "127.0.0.1")
        port = int(os.getenv("CARLA_PORT", "2000"))
        return CarlaLiveBackend(host=host, port=port)
    if backend_kind == "ue58_v4" and ds_dir and any(Path(ds_dir).glob("ep_*.npz")):
        return UE58ShardReplayBackend(data_dir=ds_dir)
    if backend_kind == "synthetic":
        return ReplayKinematicBackend(dataset_kind="synthetic", split=split)
    return ReplayKinematicBackend(dataset_kind=ds_kind, data_dir=ds_dir, split=split)

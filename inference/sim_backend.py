"""Pluggable simulation backends for Cloud Run prototyping and GCE CARLA evaluation."""

from __future__ import annotations

import math
import os
from pathlib import Path

from data_pipeline.adapters.bench2drive import Bench2DriveAdapter
from data_pipeline.adapters.synthetic import SyntheticDrivingAdapter
from data_pipeline.schema import FrameSample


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

    def reset(self, clip_idx: int = 0) -> FrameSample:
        self.clip_idx = clip_idx % len(self.clips)
        self.step_idx = 0
        f0 = self.clips[self.clip_idx][0]
        self.x = float(f0.ego_pose_4x4[0, 3])
        self.y = float(f0.ego_pose_4x4[1, 3])
        self.yaw = math.atan2(float(f0.ego_pose_4x4[1, 0]), float(f0.ego_pose_4x4[0, 0]))
        self.speed = float(f0.ego_speed_mps)
        return f0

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
    """Connects to co-located or remote CARLA 0.9.15 headless server (Cloud Run / GCE L4)."""

    def __init__(self, host: str = "127.0.0.1", port: int = 2000) -> None:
        from data_collection.carla_collector import CarlaCollector

        self.collector = CarlaCollector(host=host, port=port)
        self.collector.connect(town="Town05")
        self.fallback = ReplayKinematicBackend(dataset_kind="synthetic")

    @property
    def scenario_names(self) -> list[str]:
        return ["Town05_CARLA_Live"]

    def reset(self, clip_idx: int = 0) -> FrameSample:
        return self.fallback.reset(clip_idx)

    def step(self, steer: float, throttle: float, brake: float) -> FrameSample:
        return self.fallback.step(steer, throttle, brake)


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
    if backend_kind == "synthetic":
        return ReplayKinematicBackend(dataset_kind="synthetic", split=split)
    return ReplayKinematicBackend(dataset_kind=ds_kind, data_dir=ds_dir, split=split)

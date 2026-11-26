"""Optional CARLA Synchronous Mode @ 20 Hz collector (used only for optional DAgger/Town05 eval)."""

from __future__ import annotations

import math
import time
from pathlib import Path

import numpy as np

from data_pipeline.schema import FrameSample
from models.geometry import CameraCalibration, carla_to_ego_rh, load_sensor_rig


class CarlaCollector:
    """Connects to a running CARLA server (headless Cloud Run or GCE L4) at 20 Hz synchronous mode."""

    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 2000,
        fps: int = 20,
        sensors_yaml: str | Path = "configs/sensors.yaml",
        preset: str = "carla_blueprint_6cam",
    ) -> None:
        self.host = host
        self.port = port
        self.fps = fps
        self.calibs, self.orbital_cfg = load_sensor_rig(sensors_yaml, preset=preset)
        self._carla = None
        self._client = None
        self._world = None

    def connect(self, town: str = "Town05") -> None:
        try:
            import carla  # type: ignore
        except ImportError as exc:
            raise RuntimeError(
                "The 'carla' Python package is not installed locally. "
                "Training uses existing open-source datasets via data_pipeline/; "
                "CARLA runs inside Cloud Run/GCE containers."
            ) from exc

        self._carla = carla
        self._client = carla.Client(self.host, self.port)
        self._client.set_timeout(30.0)
        self._world = self._client.load_world(town)
        settings = self._world.get_settings()
        settings.synchronous_mode = True
        settings.fixed_delta_seconds = 1.0 / float(self.fps)
        self._world.apply_settings(settings)

    def spawn_rig_info(self) -> list[CameraCalibration]:
        return self.calibs

    @staticmethod
    def carla_transform_to_ego_pose(location, rotation) -> np.ndarray:
        ex, ey, ez, eyaw, _, _ = carla_to_ego_rh(
            location.x, location.y, location.z, yaw_deg=rotation.yaw
        )
        rad = math.radians(eyaw)
        c, s = math.cos(rad), math.sin(rad)
        T = np.eye(4, dtype=np.float32)
        T[0, 0], T[0, 1] = c, -s
        T[1, 0], T[1, 1] = s, c
        T[0, 3], T[1, 3], T[2, 3] = ex, ey, ez
        return T

    def close(self) -> None:
        if self._world is not None:
            settings = self._world.get_settings()
            settings.synchronous_mode = False
            self._world.apply_settings(settings)

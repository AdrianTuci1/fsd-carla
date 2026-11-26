"""Pure Pursuit lateral + PID longitudinal controller converting waypoints & target_speed into controls."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass
class ControlCommand:
    steer: float     # [-1.0, 1.0] (negative = right, positive = left in ISO; caller converts if CARLA)
    throttle: float  # [0.0, 1.0]
    brake: float     # [0.0, 1.0]


class PIDController:
    """Discrete PID with anti-windup integral clamp and derivative smoothing."""

    def __init__(
        self,
        kp: float = 0.65,
        ki: float = 0.05,
        kd: float = 0.12,
        integral_limit: float = 5.0,
    ) -> None:
        self.kp = kp
        self.ki = ki
        self.kd = kd
        self.integral_limit = integral_limit
        self._integral = 0.0
        self._prev_error: float | None = None

    def reset(self) -> None:
        self._integral = 0.0
        self._prev_error = None

    def step(self, error: float, dt: float = 0.05) -> float:
        dt = max(dt, 1e-3)
        self._integral = float(
            np.clip(self._integral + error * dt, -self.integral_limit, self.integral_limit)
        )
        deriv = 0.0 if self._prev_error is None else (error - self._prev_error) / dt
        self._prev_error = error
        return self.kp * error + self.ki * self._integral + self.kd * deriv


class PurePursuitPID:
    """Converts predicted ego-frame waypoints [8, 2] + target_speed into (steer, throttle, brake).

    Conventions:
    - Ego waypoints use ISO right-handed (+X forward, +Y left).
    - Output `steer` is normalized in [-1.0, 1.0] where +steer turns LEFT (or set `carla_sign=True`
      to invert to CARLA's +steer=right convention).
    """

    def __init__(
        self,
        wheelbase_m: float = 2.875,
        lookahead_min_m: float = 3.5,
        lookahead_max_m: float = 12.0,
        lookahead_gain: float = 0.55,
        kp: float = 0.65,
        ki: float = 0.05,
        kd: float = 0.12,
        stop_speed_thresh_mps: float = 0.35,
        stop_prob_thresh: float = 0.55,
        max_steer_rad: float = 0.70,
        steer_smoothing: float = 0.35,
    ) -> None:
        self.wheelbase_m = wheelbase_m
        self.lookahead_min_m = lookahead_min_m
        self.lookahead_max_m = lookahead_max_m
        self.lookahead_gain = lookahead_gain
        self.stop_speed_thresh_mps = stop_speed_thresh_mps
        self.stop_prob_thresh = stop_prob_thresh
        self.max_steer_rad = max_steer_rad
        self.steer_smoothing = steer_smoothing
        self.speed_pid = PIDController(kp=kp, ki=ki, kd=kd)
        self._prev_steer = 0.0

    def reset(self) -> None:
        self.speed_pid.reset()
        self._prev_steer = 0.0

    def _select_lookahead_point(self, waypoints: np.ndarray, current_speed: float) -> np.ndarray:
        ld = float(
            np.clip(
                self.lookahead_gain * current_speed + self.lookahead_min_m,
                self.lookahead_min_m,
                self.lookahead_max_m,
            )
        )
        dists = np.linalg.norm(waypoints, axis=-1)
        idx = int(np.searchsorted(dists, ld))
        if idx >= len(waypoints):
            return waypoints[-1]
        if idx == 0:
            return waypoints[0]
        # Linear interpolation between idx-1 and idx for smooth steering
        d0, d1 = dists[idx - 1], dists[idx]
        alpha = (ld - d0) / max(d1 - d0, 1e-4)
        return (1.0 - alpha) * waypoints[idx - 1] + alpha * waypoints[idx]

    def step(
        self,
        waypoints: np.ndarray,
        target_speed: float,
        current_speed: float,
        stop_prob: float = 0.0,
        dt: float = 0.05,
        carla_sign: bool = False,
    ) -> ControlCommand:
        wps = np.asarray(waypoints, dtype=np.float32)
        target_pt = self._select_lookahead_point(wps, current_speed)

        tx, ty = float(target_pt[0]), float(target_pt[1])
        ld_sq = max(tx * tx + ty * ty, 0.25)
        # Curvature kappa = 2 * y / L^2 (+y is left in ISO)
        curvature = 2.0 * ty / ld_sq
        steer_angle = math.atan(self.wheelbase_m * curvature)
        raw_steer = float(np.clip(steer_angle / self.max_steer_rad, -1.0, 1.0))
        steer = (1.0 - self.steer_smoothing) * raw_steer + self.steer_smoothing * self._prev_steer
        self._prev_steer = steer

        if carla_sign:
            steer = -steer

        # Longitudinal control with emergency / red-light stop override
        if stop_prob >= self.stop_prob_thresh or target_speed < self.stop_speed_thresh_mps:
            self.speed_pid.reset()
            return ControlCommand(steer=float(steer), throttle=0.0, brake=1.0)

        accel_cmd = self.speed_pid.step(target_speed - current_speed, dt=dt)
        if accel_cmd >= 0.0:
            throttle = float(np.clip(accel_cmd, 0.0, 0.85))
            brake = 0.0
        else:
            throttle = 0.0
            brake = float(np.clip(-accel_cmd, 0.0, 1.0))

        return ControlCommand(steer=float(steer), throttle=throttle, brake=brake)

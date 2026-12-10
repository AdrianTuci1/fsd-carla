"""Live CARLA 0.9.16 Closed-Loop Environment, Automated Infraction Sensors, Reward & Privileged Expert."""

from __future__ import annotations

import math
import os
import queue
import socket
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import yaml

from data_pipeline.schema import AgentBox3D, FrameSample
from models.geometry import CameraCalibration, carla_to_ego_rh, load_sensor_rig, project_points_ego_to_image

_SIGN_LABEL_TO_INT = {
    "NONE": 0,
    "STOP": 1,
    "CONSTRUCTION": 2,
    "SPEED_LIMIT": 3,
    "YIELD": 4,
}


@dataclass
class StepMetrics:
    """Per-tick telemetry for automated closed-loop evaluation & RL reward calculation."""

    route_progress_m: float = 0.0
    route_completion_pct: float = 0.0
    lateral_error_m: float = 0.0
    speed_mps: float = 0.0
    speed_limit_mps: float = 11.11  # ~40 km/h urban default
    collision_intensity: float = 0.0
    collision_type: str = "none"    # "none" | "vehicle" | "pedestrian" | "static"
    lane_invasion_type: str = "none"  # "none" | "broken" | "solid"
    red_light_violation: bool = False
    stop_sign_violation: bool = False
    stuck_steps: int = 0
    steer_delta: float = 0.0
    completed: bool = False
    terminated: bool = False
    termination_reason: str = ""


def compute_closed_loop_reward(m: StepMetrics) -> float:
    """Compute shaped RL reward directly from CARLA simulator events & route progress."""
    reward = 1.0 * float(m.route_progress_m)

    if m.speed_mps <= m.speed_limit_mps:
        speed_compliance = 1.0 if m.speed_mps >= 0.8 else (0.2 if m.route_progress_m >= 0.0 else 0.0)
    else:
        overspeed = min(1.0, (m.speed_mps - m.speed_limit_mps) / 5.0)
        speed_compliance = -0.5 * overspeed
    reward += 0.15 * speed_compliance

    reward -= 0.30 * min(abs(float(m.lateral_error_m)), 4.0)
    reward -= 0.15 * abs(float(m.steer_delta))

    if m.collision_type == "pedestrian" or (m.collision_intensity > 0.0 and m.collision_type == "pedestrian"):
        reward -= 12.0
    elif m.collision_type != "none" or m.collision_intensity > 0.0:
        reward -= 8.0

    if m.lane_invasion_type == "solid":
        reward -= 4.0
    elif m.lane_invasion_type == "broken":
        reward -= 0.6

    if m.red_light_violation:
        reward -= 6.0
    if m.stop_sign_violation:
        reward -= 3.0

    if m.stuck_steps >= 15:
        reward -= 0.25
    if m.completed:
        reward += 15.0

    return float(reward)


class PrivilegedRouteExpert:
    """IDM + rule-based privileged expert operating purely on ego route geometry & world actors."""

    def __init__(
        self,
        max_cruise_mps: float = 10.5,
        time_headway_s: float = 1.5,
        min_gap_m: float = 2.8,
        max_accel_mps2: float = 2.4,
        comfort_decel_mps2: float = 3.5,
    ) -> None:
        self.max_cruise_mps = max_cruise_mps
        self.time_headway_s = time_headway_s
        self.min_gap_m = min_gap_m
        self.max_accel_mps2 = max_accel_mps2
        self.comfort_decel_mps2 = comfort_decel_mps2

    def compute_targets(
        self,
        route_waypoints_ego: np.ndarray,
        ego_speed_mps: float,
        speed_limit_mps: float = 11.11,
        agents: list[AgentBox3D] | None = None,
        tl_state: int = 0,
        tl_dist_m: float = -1.0,
        sign_state: int = 0,
        sign_dist_m: float = -1.0,
        in_junction: bool = False,
    ) -> tuple[np.ndarray, float, float]:
        """Return (expert_waypoints [8, 2], target_speed_mps, stop_flag)."""
        v_limit = min(self.max_cruise_mps, max(3.0, float(speed_limit_mps) * 0.92))
        v_ego = max(0.0, float(ego_speed_mps))

        # Reduce target speed into sharp route curves
        route = np.asarray(route_waypoints_ego, dtype=np.float32)
        if len(route) >= 4:
            lat_curv = float(np.max(np.abs(route[:5, 1])))
            if lat_curv > 3.0:
                v_limit = min(v_limit, 6.2)

        # Find nearest blocking actor or traffic control in ego forward corridor
        obs_gap = float("inf")
        obs_rel_v = 0.0
        for ag in agents or ():
            if ag.x < 0.5 or ag.x > 30.0:
                continue
            lat_band = 3.5 if ag.category == "pedestrian" else 2.2
            if abs(ag.y) > lat_band:
                continue
            dist = max(0.2, ag.x - max(0.5, ag.length * 0.5) - 2.3)
            if dist < obs_gap:
                obs_gap = dist
                obs_rel_v = v_ego - max(0.0, ag.vx)

        # Red / yellow light ahead (never stop mid-junction once committed)
        if not in_junction and tl_state in (2, 3) and 0.0 <= tl_dist_m <= 14.0:
            tl_gap = max(0.1, tl_dist_m - 1.2)
            if tl_gap < obs_gap:
                obs_gap = tl_gap
                obs_rel_v = v_ego

        # STOP sign or active construction work zone slowing
        if sign_state == 1 and 0.0 <= sign_dist_m <= 12.0:
            s_gap = max(0.1, sign_dist_m - 1.5)
            if s_gap < obs_gap:
                obs_gap = s_gap
                obs_rel_v = v_ego
        elif sign_state == 2 and 0.0 <= sign_dist_m <= 20.0:
            v_limit = min(v_limit, 6.0)

        target_speed = v_limit
        if obs_gap < float("inf"):
            if obs_gap < 2.2:
                target_speed = 0.0
            else:
                s_star = self.min_gap_m + max(
                    0.0,
                    v_ego * self.time_headway_s
                    + (v_ego * obs_rel_v) / (2.0 * math.sqrt(self.max_accel_mps2 * self.comfort_decel_mps2)),
                )
                acc = self.max_accel_mps2 * (1.0 - (v_ego / max(v_limit, 0.5)) ** 4 - (s_star / max(obs_gap, 0.3)) ** 2)
                target_speed = float(np.clip(v_ego + acc * 0.5, 0.0, v_limit))
                if target_speed < 0.7 and obs_gap < 8.5:
                    target_speed = 0.0

        stop_flag = 1.0 if target_speed < 0.4 else 0.0

        # Resample 8 future waypoints at 0.5s intervals along ego-frame route polyline
        pts = np.vstack([np.array([[0.0, 0.0]], dtype=np.float32), route])
        diffs = np.diff(pts, axis=0)
        seg_lens = np.linalg.norm(diffs, axis=-1)
        cum = np.concatenate([np.array([0.0], dtype=np.float32), np.cumsum(seg_lens)])
        total_len = float(cum[-1])
        step_v = max(0.5, target_speed) if stop_flag < 0.5 else 0.0

        wps = np.zeros((8, 2), dtype=np.float32)
        for k in range(8):
            s = min(total_len, step_v * 0.5 * (k + 1)) if total_len > 1e-3 else 0.0
            wps[k, 0] = float(np.interp(s, cum, pts[:, 0]))
            wps[k, 1] = float(np.interp(s, cum, pts[:, 1]))
        return wps, float(target_speed), float(stop_flag)


def _ensure_carla_api_on_path() -> None:
    """Expose CARLA PythonAPI agents (GlobalRoutePlanner) when running inside CARLA container."""
    candidates = [
        "/workspace/PythonAPI/carla",
        "/workspace/PythonAPI",
        "/home/carla/PythonAPI/carla",
        "/home/carla/PythonAPI",
        "/opt/carla-simulator/PythonAPI/carla",
    ]
    for p in candidates:
        if os.path.isdir(p) and p not in sys.path:
            sys.path.insert(0, p)


class CarlaServerProcess:
    """Context manager launching headless CARLA 1.0 (UE 5.8) or UE4 server as non-root `carla` user."""

    def __init__(
        self,
        port: int = 2000,
        carla_root: str = "/workspace",
        quality_level: str | None = None,
        startup_timeout_s: float = 150.0,
    ) -> None:
        self.port = int(port)
        self.carla_root = carla_root
        self.quality_level = quality_level
        self.startup_timeout_s = startup_timeout_s
        self._proc: subprocess.Popen | None = None
        self._log_path = "/tmp/carla_ue4.log"
        self._log_file = None

    @staticmethod
    def read_log_tail(log_path: str = "/tmp/carla_ue4.log", max_chars: int = 3000) -> str:
        p = Path(log_path)
        if not p.is_file():
            return "(no carla_ue4.log)"
        try:
            txt = p.read_text(encoding="utf-8", errors="replace")
            return txt[-max_chars:] if txt else "(empty carla_ue4.log)"
        except OSError as exc:
            return f"(failed to read carla_ue4.log: {exc})"

    def _port_open(self) -> bool:
        try:
            with socket.create_connection(("127.0.0.1", self.port), timeout=1.0):
                return True
        except OSError:
            return False

    def _resolve_carla_sh(self) -> tuple[str, str]:
        """Locate CarlaUnreal.sh (CARLA 1.0 / UE 5.8) first, then CarlaUE4.sh fallback."""
        candidates = (
            self.carla_root,
            "/workspace",
            "/workspace/carla_ue58",
            "/opt/carla_ue58",
            os.getcwd(),
            "/home/carla",
            "/home/carla/CARLA",
            "/opt/carla-simulator",
            "/opt/carla",
            "/carla",
            "/app",
        )
        for script_name in ("CarlaUnreal.sh", "CarlaUE4.sh"):
            for d in candidates:
                if not d:
                    continue
                cand = Path(d) / script_name
                if cand.is_file():
                    return str(cand), str(cand.parent)
            found = subprocess.run(
                ["bash", "-c", f"find / -maxdepth 4 -name '{script_name}' 2>/dev/null | head -n 5"],
                capture_output=True,
                text=True,
            ).stdout.strip().splitlines()
            if found:
                p = Path(found[0])
                return str(p), str(p.parent)
        ls_root = sorted(os.listdir("/"))
        ls_ws = sorted(os.listdir("/workspace")) if os.path.isdir("/workspace") else []
        raise FileNotFoundError(
            f"Neither CarlaUnreal.sh nor CarlaUE4.sh found. /={ls_root}, /workspace={ls_ws}"
        )

    def __enter__(self) -> "CarlaServerProcess":
        if self._port_open():
            return self

        sh_path, workdir = self._resolve_carla_sh()
        api_cand = str(Path(workdir) / "PythonAPI" / "carla")
        if os.path.isdir(api_cand) and api_cand not in sys.path:
            sys.path.insert(0, api_cand)

        # Probe headless Vulkan ICD: on headless hosts (e.g., driver 595+ without X11),
        # libGLX_nvidia.so.0 fails vk_icdNegotiateLoaderICDInterfaceVersion (-3) while libEGL_nvidia.so.0 succeeds (0).
        use_egl_icd = False
        try:
            import ctypes

            def _probe_icd(lib_name: str) -> bool:
                try:
                    lib = ctypes.CDLL(lib_name)
                    neg = getattr(lib, "vk_icdNegotiateLoaderICDInterfaceVersion", None)
                    if neg is None:
                        return False
                    ver = ctypes.c_uint32(5)
                    return int(neg(ctypes.byref(ver))) == 0
                except OSError:
                    return False

            if not _probe_icd("libGLX_nvidia.so.0") and _probe_icd("libEGL_nvidia.so.0"):
                use_egl_icd = True
        except Exception:
            pass

        # Ensure NVIDIA Vulkan ICD manifest exists with world-readable perms for user `carla`
        icd_dir = Path("/etc/vulkan/icd.d")
        icd_file = icd_dir / "nvidia_icd.json"
        if not icd_file.is_file() and not Path("/usr/share/vulkan/icd.d/nvidia_icd.json").is_file():
            try:
                icd_dir.mkdir(parents=True, exist_ok=True)
                icd_lib = "libEGL_nvidia.so.0" if use_egl_icd else "libGLX_nvidia.so.0"
                icd_file.write_text(
                    f'{{"file_format_version":"1.0.1","ICD":{{"library_path":"{icd_lib}","api_version":"1.4.329"}}}}\n',
                    encoding="utf-8",
                )
                os.chmod(icd_file, 0o644)
            except OSError:
                pass

        args = [
            "bash",
            sh_path,
            "-vulkan",
            "-RenderOffScreen",
            "-nosound",
            f"-carla-rpc-port={self.port}",
        ]
        if self.quality_level:
            args.append(f"-quality-level={self.quality_level}")
        if hasattr(os, "geteuid") and os.geteuid() == 0:
            import pwd

            try:
                pwd.getpwnam("carla")
                args = ["runuser", "-u", "carla", "--"] + args
            except KeyError:
                pass

        env = os.environ.copy()
        env.pop("SDL_VIDEODRIVER", None)  # Release.Dockerfile sets x11; unset for headless -RenderOffScreen
        env.setdefault("XDG_RUNTIME_DIR", "/tmp")
        if use_egl_icd:
            egl_icd_path = Path("/tmp/nvidia_egl_icd.json")
            egl_icd_path.write_text(
                '{"file_format_version":"1.0.1","ICD":{"library_path":"libEGL_nvidia.so.0","api_version":"1.4.329"}}\n',
                encoding="utf-8",
            )
            os.chmod(egl_icd_path, 0o644)
            env["VK_ICD_FILENAMES"] = str(egl_icd_path)
            env["VK_DRIVER_FILES"] = str(egl_icd_path)
        print(f"[CARLA] Launching: {args} (cwd={workdir})", flush=True)
        # Inherit container stdout/stderr directly so UE4/Vulkan output streams live without any pipe deadlock
        self._log_file = None
        self._proc = subprocess.Popen(
            args,
            cwd=workdir,
            env=env,
            stdout=None,
            stderr=None,
            start_new_session=True,
        )

        deadline = time.monotonic() + self.startup_timeout_s
        while time.monotonic() < deadline:
            if self._port_open():
                time.sleep(5.0)
                return self
            if self._proc.poll() is not None:
                raise RuntimeError(f"CARLA server exited early (code={self._proc.returncode})")
            time.sleep(1.0)

        self.__exit__(None, None, None)
        raise TimeoutError(f"Timed out waiting {self.startup_timeout_s:.0f}s for CARLA RPC port {self.port}.")

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        if self._proc is not None and self._proc.poll() is None:
            try:
                import signal

                os.killpg(os.getpgid(self._proc.pid), signal.SIGTERM)
                self._proc.wait(timeout=8.0)
            except Exception:
                try:
                    self._proc.kill()
                except Exception:
                    pass
        self._proc = None
        if self._log_file is not None:
            try:
                self._log_file.close()
            except Exception:
                pass
            self._log_file = None


class CarlaClosedLoopEnv:
    """Synchronous 10 Hz CARLA 1.0 (UE 5.8) environment emitting canonical FrameSamples & infraction metrics."""

    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 2000,
        town: str = "Town10HD",
        sensors_yaml: str | Path = "configs/sensors.yaml",
        fixed_delta_s: float = 0.1,
        front_hr_hw: tuple[int, int] = (576, 1024),
        image_hw: tuple[int, int] = (288, 512),
        client_timeout_s: float = 120.0,
        enable_depth: bool = False,
        enable_drone_cam: bool = False,
        drone_cam_hw: tuple[int, int] = (448, 768),
        drone_cam_pose: tuple[float, float, float, float, float] = (-14.5, 0.0, 9.0, -17.0, 84.0),
    ) -> None:
        import carla  # type: ignore

        _ensure_carla_api_on_path()
        self.carla = carla
        self.host = host
        self.port = int(port)
        self.town = town
        self.fixed_delta_s = float(fixed_delta_s)
        self.front_hr_hw = front_hr_hw
        self.image_hw = image_hw
        self.enable_depth = bool(enable_depth)
        self.enable_drone_cam = bool(enable_drone_cam)
        self.drone_cam_hw = (int(drone_cam_hw[0]), int(drone_cam_hw[1]))
        self.drone_cam_pose = tuple(float(v) for v in drone_cam_pose)
        self.calibs, _ = load_sensor_rig(sensors_yaml, preset="bench2drive_6cam")

        with open(sensors_yaml, "r", encoding="utf-8") as fp:
            s_cfg = yaml.safe_load(fp)
        self._cam_specs = s_cfg["presets"]["bench2drive_6cam"]["cameras"]

        self.client = carla.Client(self.host, self.port)
        self.client.set_timeout(float(client_timeout_s))
        cur_world = self.client.get_world()
        avail = list(self.client.get_available_maps())
        cur_name = cur_world.get_map().name
        matched = next((m for m in avail if m.endswith(self.town) or self.town.lower() in m.lower()), None)
        if matched and not (cur_name.endswith(self.town) or self.town.lower() in cur_name.lower()):
            self.world = self.client.load_world(matched)
        else:
            if not matched and avail:
                self.town = Path(cur_name).name or Path(avail[0]).name
                print(f"[CARLA] Available maps: {avail} -> keeping active map '{cur_name}' ({self.town})", flush=True)
            self.world = cur_world
        self.map = self.world.get_map()
        self.tm = self.client.get_trafficmanager(8000)

        self._apply_sync_settings(True)
        self.expert = PrivilegedRouteExpert()

        self._ego = None
        self._sensors: list = []
        self._npc_vehicles: list = []
        self._npc_walkers: list = []
        self._extra_obstacles: list = []
        self._walker_controllers: list = []
        self._cam_queues: list[queue.Queue] = []
        self._depth_queues: list[queue.Queue] = []
        self._drone_queue: queue.Queue | None = None
        self._col_queue: queue.Queue = queue.Queue()
        self._lane_queue: queue.Queue = queue.Queue()

        self._map_cache: dict | None = None
        self._build_map_cache()

        self._route_world: np.ndarray = np.zeros((0, 3), dtype=np.float32)
        self._cum_dist: np.ndarray = np.zeros(1, dtype=np.float32)
        self._prev_progress_m: float = 0.0
        self._prev_steer: float = 0.0
        self._stuck_steps: int = 0
        self._step_count: int = 0
        self._max_steps: int = 450
        self._last_red_tl_id: int | None = None
        self._stop_cleared_ids: set[int] = set()
        self._stop_wait_ticks: dict[int, int] = {}

    def _build_map_cache(self) -> None:
        """Cache OpenDRIVE drivable lanes, dashed/solid boundaries & crosswalk polygons in world XY."""
        drivable, dashed, solid = [], [], []
        try:
            wps = self.map.generate_waypoints(2.5)
        except Exception:
            wps = []
        driving_type = getattr(getattr(self.carla, "LaneType", None), "Driving", None)
        for wp in wps:
            if driving_type is not None and wp.lane_type != driving_type:
                continue
            nxts = wp.next(2.5)
            if not nxts:
                continue
            nwp = nxts[0]
            l0, l1 = wp.transform.location, nwp.transform.location
            w0 = float(getattr(wp, "lane_width", 3.5) or 3.5)
            drivable.append((l0.x, l0.y, l1.x, l1.y, w0))

            r0 = wp.transform.get_right_vector()
            r1 = nwp.transform.get_right_vector()
            hw0 = 0.5 * w0
            hw1 = 0.5 * float(getattr(nwp, "lane_width", w0) or w0)
            for side, m_attr in ((-1.0, "left_lane_marking"), (1.0, "right_lane_marking")):
                m = getattr(wp, m_attr, None)
                if m is None:
                    continue
                m_str = str(getattr(m, "type", "NONE")).lower()
                if "none" in m_str:
                    continue
                sx0 = l0.x + side * r0.x * hw0
                sy0 = l0.y + side * r0.y * hw0
                sx1 = l1.x + side * r1.x * hw1
                sy1 = l1.y + side * r1.y * hw1
                if "solid" in m_str:
                    solid.append((sx0, sy0, sx1, sy1))
                else:
                    dashed.append((sx0, sy0, sx1, sy1))

        crosswalk_polys: list[np.ndarray] = []
        try:
            cw_locs = list(self.map.get_crosswalks())
            cur_poly: list[tuple[float, float]] = []
            for loc in cw_locs:
                pt = (float(loc.x), float(loc.y))
                if cur_poly and math.hypot(pt[0] - cur_poly[0][0], pt[1] - cur_poly[0][1]) < 0.2:
                    if len(cur_poly) >= 3:
                        crosswalk_polys.append(np.asarray(cur_poly, dtype=np.float32))
                    cur_poly = []
                else:
                    cur_poly.append(pt)
            if len(cur_poly) >= 3:
                crosswalk_polys.append(np.asarray(cur_poly, dtype=np.float32))
        except Exception:
            crosswalk_polys = []

        self._map_cache = {
            "drivable": np.asarray(drivable, dtype=np.float32) if drivable else np.zeros((0, 5), dtype=np.float32),
            "dashed": np.asarray(dashed, dtype=np.float32) if dashed else np.zeros((0, 4), dtype=np.float32),
            "solid": np.asarray(solid, dtype=np.float32) if solid else np.zeros((0, 4), dtype=np.float32),
            "crosswalks": crosswalk_polys,
        }

    def _extract_local_map_bev(self, ego_tf, tl_ego_xy: list[float] | None = None) -> dict:
        """Project cached OpenDRIVE lanes & crosswalks within 56m into ISO ego XY frame."""
        if self._map_cache is None:
            return {}
        ex, ey = float(ego_tf.location.x), float(ego_tf.location.y)
        yaw_c = math.radians(ego_tf.rotation.yaw)
        c, s = math.cos(yaw_c), math.sin(yaw_c)
        r2 = 56.0 * 56.0

        def _tx_segs(segs: np.ndarray, has_w: bool = False) -> np.ndarray:
            if len(segs) == 0:
                return segs
            mx = 0.5 * (segs[:, 0] + segs[:, 2]) - ex
            my = 0.5 * (segs[:, 1] + segs[:, 3]) - ey
            keep = (mx * mx + my * my) <= r2
            sub = segs[keep]
            if len(sub) == 0:
                return sub
            dx0, dy0 = sub[:, 0] - ex, sub[:, 1] - ey
            dx1, dy1 = sub[:, 2] - ex, sub[:, 3] - ey
            out = np.empty_like(sub)
            out[:, 0] = c * dx0 + s * dy0
            out[:, 1] = s * dx0 - c * dy0
            out[:, 2] = c * dx1 + s * dy1
            out[:, 3] = s * dx1 - c * dy1
            if has_w:
                out[:, 4] = sub[:, 4]
            return out

        cw_local: list[np.ndarray] = []
        for poly in self._map_cache["crosswalks"]:
            dx = poly[:, 0] - ex
            dy = poly[:, 1] - ey
            if float((dx * dx + dy * dy).min()) <= r2:
                local_p = np.stack([c * dx + s * dy, s * dx - c * dy], axis=-1).astype(np.float32)
                cw_local.append(local_p)

        return {
            "drivable_lanes": _tx_segs(self._map_cache["drivable"], has_w=True),
            "lane_dashed": _tx_segs(self._map_cache["dashed"], has_w=False),
            "lane_solid": _tx_segs(self._map_cache["solid"], has_w=False),
            "crosswalk_polys": cw_local,
            "tl_ego_xy": np.asarray(tl_ego_xy, dtype=np.float32) if tl_ego_xy is not None else None,
        }

    def _apply_sync_settings(self, sync: bool) -> None:
        settings = self.world.get_settings()
        settings.synchronous_mode = sync
        settings.fixed_delta_seconds = self.fixed_delta_s if sync else None
        self.world.apply_settings(settings)
        self.tm.set_synchronous_mode(sync)

    def _cleanup_actors(self) -> None:
        for ctrl in self._walker_controllers:
            try:
                ctrl.stop()
                ctrl.destroy()
            except Exception:
                pass
        for sensor in self._sensors:
            try:
                sensor.stop()
                sensor.destroy()
            except Exception:
                pass
        for actor in self._npc_walkers + self._npc_vehicles + self._extra_obstacles:
            try:
                actor.destroy()
            except Exception:
                pass
        if self._ego is not None:
            try:
                self._ego.destroy()
            except Exception:
                pass

        self._walker_controllers.clear()
        self._sensors.clear()
        self._npc_walkers.clear()
        self._npc_vehicles.clear()
        self._extra_obstacles.clear()
        self._ego = None
        self._cam_queues.clear()
        self._depth_queues.clear()
        self._drone_queue = None
        while not self._col_queue.empty():
            self._col_queue.get_nowait()
        while not self._lane_queue.empty():
            self._lane_queue.get_nowait()

    def _plan_route(self, start_tf, end_tf) -> np.ndarray:
        try:
            from agents.navigation.global_route_planner import GlobalRoutePlanner  # type: ignore

            grp = GlobalRoutePlanner(self.map, 2.0)
            trace = grp.trace_route(start_tf.location, end_tf.location)
            if len(trace) >= 5:
                pts = [[wp.transform.location.x, wp.transform.location.y, wp.transform.location.z] for wp, _ in trace]
                return np.asarray(pts, dtype=np.float32)
        except Exception:
            pass

        # Fallback: follow road topology ahead 2.0m at a time
        wp = self.map.get_waypoint(start_tf.location, project_to_road=True)
        pts = []
        for _ in range(120):
            if wp is None:
                break
            pts.append([wp.transform.location.x, wp.transform.location.y, wp.transform.location.z])
            nxts = wp.next(2.0)
            wp = nxts[0] if nxts else None
        return np.asarray(pts, dtype=np.float32) if pts else np.zeros((10, 3), dtype=np.float32)

    def _spawn_sensors(self) -> None:
        bp_lib = self.world.get_blueprint_library()
        for idx, spec in enumerate(self._cam_specs):
            cam_bp = bp_lib.find("sensor.camera.rgb")
            if idx == 0:
                cam_bp.set_attribute("image_size_x", str(self.front_hr_hw[1]))
                cam_bp.set_attribute("image_size_y", str(self.front_hr_hw[0]))
            else:
                cam_bp.set_attribute("image_size_x", str(self.image_hw[1]))
                cam_bp.set_attribute("image_size_y", str(self.image_hw[0]))
            cam_bp.set_attribute("fov", str(float(spec["fov_deg"])))
            cam_bp.set_attribute("sensor_tick", str(self.fixed_delta_s))

            px, py, pz = [float(v) for v in spec["pos_xyz"]]
            roll_i, pitch_i, yaw_i = [float(v) for v in spec["rpy_deg"]]
            # Convert ISO (+Y left, +yaw CCW) -> CARLA (+Y right, +yaw CW)
            tf = self.carla.Transform(
                self.carla.Location(x=px, y=-py, z=pz),
                self.carla.Rotation(pitch=-pitch_i, yaw=-yaw_i, roll=roll_i),
            )
            cam = self.world.spawn_actor(cam_bp, tf, attach_to=self._ego)
            q: queue.Queue = queue.Queue()
            cam.listen(q.put)
            self._cam_queues.append(q)
            self._sensors.append(cam)

            if self.enable_depth:
                dbp = bp_lib.find("sensor.camera.depth")
                dbp.set_attribute("image_size_x", "128")
                dbp.set_attribute("image_size_y", "72")
                dbp.set_attribute("fov", str(float(spec["fov_deg"])))
                dbp.set_attribute("sensor_tick", str(self.fixed_delta_s))
                dcam = self.world.spawn_actor(dbp, tf, attach_to=self._ego)
                dq: queue.Queue = queue.Queue()
                dcam.listen(dq.put)
                self._depth_queues.append(dq)
                self._sensors.append(dcam)

        if self.enable_drone_cam:
            if len(self.drone_cam_pose) >= 6:
                dx, dy, dz, dpitch, dfov, dyaw = self.drone_cam_pose[:6]
            else:
                dx, dy, dz, dpitch, dfov = self.drone_cam_pose[:5]
                dyaw = 0.0
            dr_bp = bp_lib.find("sensor.camera.rgb")
            dr_bp.set_attribute("image_size_x", str(self.drone_cam_hw[1]))
            dr_bp.set_attribute("image_size_y", str(self.drone_cam_hw[0]))
            dr_bp.set_attribute("fov", str(dfov))
            dr_bp.set_attribute("sensor_tick", str(self.fixed_delta_s))
            dr_tf = self.carla.Transform(
                self.carla.Location(x=dx, y=-dy, z=dz),
                self.carla.Rotation(pitch=dpitch, yaw=float(dyaw), roll=0.0),
            )
            dr_cam = self.world.spawn_actor(dr_bp, dr_tf, attach_to=self._ego)
            dq_rgb: queue.Queue = queue.Queue()
            dr_cam.listen(dq_rgb.put)
            self._drone_queue = dq_rgb
            self._sensors.append(dr_cam)

        col_bp = bp_lib.find("sensor.other.collision")
        col_sensor = self.world.spawn_actor(col_bp, self.carla.Transform(), attach_to=self._ego)
        col_sensor.listen(self._col_queue.put)
        self._sensors.append(col_sensor)

        lane_bp = bp_lib.find("sensor.other.lane_invasion")
        lane_sensor = self.world.spawn_actor(lane_bp, self.carla.Transform(), attach_to=self._ego)
        lane_sensor.listen(self._lane_queue.put)
        self._sensors.append(lane_sensor)

    def _spawn_traffic(self, num_vehicles: int, num_pedestrians: int, seed: int) -> None:
        rng = np.random.default_rng(seed)
        bp_lib = self.world.get_blueprint_library()
        spawn_pts = list(self.map.get_spawn_points())
        ego_loc = self._ego.get_transform().location

        # NPC Vehicles
        veh_bps = [b for b in bp_lib.filter("vehicle.*") if int(b.get_attribute("number_of_wheels")) == 4]
        rng.shuffle(spawn_pts)
        for sp in spawn_pts:
            if len(self._npc_vehicles) >= num_vehicles:
                break
            if sp.location.distance(ego_loc) < 12.0:
                continue
            bp = veh_bps[int(rng.integers(0, len(veh_bps)))]
            actor = self.world.try_spawn_actor(bp, sp)
            if actor is not None:
                actor.set_autopilot(True, self.tm.get_port())
                self._npc_vehicles.append(actor)

        # NPC Pedestrians
        walker_bps = list(bp_lib.filter("walker.pedestrian.*"))
        ctrl_bp = bp_lib.find("controller.ai.walker")
        spawned_walkers = []
        for _ in range(num_pedestrians * 3):
            if len(spawned_walkers) >= num_pedestrians:
                break
            loc = self.world.get_random_location_from_navigation()
            if loc is None or loc.distance(ego_loc) < 10.0:
                continue
            wbp = walker_bps[int(rng.integers(0, len(walker_bps)))]
            if wbp.has_attribute("is_invincible"):
                wbp.set_attribute("is_invincible", "false")
            w = self.world.try_spawn_actor(wbp, self.carla.Transform(loc))
            if w is not None:
                spawned_walkers.append(w)

        self.world.tick()
        for w in spawned_walkers:
            ctrl = self.world.try_spawn_actor(ctrl_bp, self.carla.Transform(), attach_to=w)
            if ctrl is not None:
                ctrl.start()
                dest = self.world.get_random_location_from_navigation()
                if dest is not None:
                    ctrl.go_to_location(dest)
                ctrl.set_max_speed(float(rng.uniform(1.1, 1.8)))
                self._npc_walkers.append(w)
                self._walker_controllers.append(ctrl)
            else:
                w.destroy()

    def reset(
        self,
        route_idx: int = 0,
        town: str | None = None,
        num_vehicles: int = 24,
        num_pedestrians: int = 12,
        weather_idx: int = 0,
        max_steps: int = 450,
    ) -> tuple[FrameSample, dict]:
        """Reset CARLA world, spawn ego + 6 bench2drive cameras + NPCs, and return initial FrameSample."""
        self._cleanup_actors()
        if town is not None and town != self.town:
            avail = list(self.client.get_available_maps())
            base_town = town.removesuffix("_Opt").lower()
            matched = next(
                (m for m in avail if m.endswith(town) or town.lower() in m.lower() or base_town in m.lower()),
                None,
            )
            if matched:
                self.town = town
                self.world = self.client.load_world(matched)
                self.map = self.world.get_map()
                self._apply_sync_settings(True)
                self._build_map_cache()

        weathers = [
            self.carla.WeatherParameters.ClearNoon,
            self.carla.WeatherParameters.SoftRainNoon,
            self.carla.WeatherParameters.CloudySunset,
            self.carla.WeatherParameters.WetNoon,
        ]
        self.world.set_weather(weathers[weather_idx % len(weathers)])

        bp_lib = self.world.get_blueprint_library()
        ego_cands = (
            list(bp_lib.filter("vehicle.lincoln.mkz*"))
            or list(bp_lib.filter("vehicle.lincoln.*"))
            or list(bp_lib.filter("vehicle.tesla.*"))
            or list(bp_lib.filter("vehicle.audi.*"))
            or [b for b in bp_lib.filter("vehicle.*") if int(b.get_attribute("number_of_wheels")) == 4]
        )
        bp = ego_cands[0]
        bp.set_attribute("role_name", "hero")

        spawn_pts = list(self.map.get_spawn_points())
        start_sp = spawn_pts[route_idx % len(spawn_pts)]
        # Choose a destination 160m-320m away deterministically
        end_sp = spawn_pts[(route_idx + 17) % len(spawn_pts)]
        best_dist = 0.0
        for off in range(1, len(spawn_pts)):
            cand = spawn_pts[(route_idx + off * 7) % len(spawn_pts)]
            d = start_sp.location.distance(cand.location)
            if 160.0 <= d <= 320.0:
                end_sp = cand
                break
            if d > best_dist:
                best_dist = d
                end_sp = cand

        self._ego = self.world.spawn_actor(bp, start_sp)
        self._spawn_sensors()
        self._route_world = self._plan_route(start_sp, end_sp)
        diffs = np.diff(self._route_world[:, :2], axis=0)
        seg = np.linalg.norm(diffs, axis=-1) if len(diffs) > 0 else np.zeros(0, dtype=np.float32)
        self._cum_dist = np.concatenate([np.array([0.0], dtype=np.float32), np.cumsum(seg)])

        self._prev_progress_m = 0.0
        self._prev_steer = 0.0
        self._stuck_steps = 0
        self._step_count = 0
        self._max_steps = int(max_steps)
        self._last_red_tl_id = None
        self._stop_cleared_ids.clear()
        self._stop_wait_ticks.clear()

        self._spawn_traffic(num_vehicles=num_vehicles, num_pedestrians=num_pedestrians, seed=100 + route_idx)

        # Settle physics & flush initial camera frame
        for _ in range(3):
            self.world.tick()
        frame_id = self.world.get_snapshot().frame
        rgb_6cam, front_hr = self._read_synced_cameras(frame_id)
        depth_low = self._read_synced_depths(frame_id)
        drone_rgb = self._read_synced_drone(frame_id)
        sample, metrics = self._build_frame_and_metrics(
            rgb_6cam, front_hr, steer_delta=0.0, depth_6cam_low=depth_low, drone_rgb=drone_rgb
        )
        info = {"metrics": metrics, "route_length_m": float(self._cum_dist[-1])}
        return sample, info

    @staticmethod
    def _drain_rgb_queue(q: queue.Queue, target_frame: int) -> np.ndarray:
        raw = None
        deadline = time.monotonic() + 25.0
        while time.monotonic() < deadline:
            item = q.get(timeout=25.0)
            if item.frame >= target_frame:
                raw = item
                break
        if raw is None:
            raise TimeoutError(f"Timed out waiting for CARLA RGB frame >= {target_frame}")
        arr = np.frombuffer(raw.raw_data, dtype=np.uint8).reshape((raw.height, raw.width, 4))
        return arr[:, :, [2, 1, 0]].copy()  # BGRA -> RGB

    def _read_synced_drone(self, target_frame: int) -> np.ndarray | None:
        if not self.enable_drone_cam or self._drone_queue is None:
            return None
        rgb = self._drain_rgb_queue(self._drone_queue, target_frame)
        if (rgb.shape[0], rgb.shape[1]) != self.drone_cam_hw:
            rgb = cv2.resize(rgb, (self.drone_cam_hw[1], self.drone_cam_hw[0]), interpolation=cv2.INTER_AREA)
        return rgb

    def _read_synced_depths(self, target_frame: int) -> np.ndarray | None:
        """Drain optional 6-cam depth queues at 72x128 and decode metric meters [6, 72, 128]."""
        if not self.enable_depth or not self._depth_queues:
            return None
        depths = []
        for dq in self._depth_queues:
            raw = None
            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline:
                item = dq.get(timeout=5.0)
                if item.frame >= target_frame:
                    raw = item
                    break
            arr = np.frombuffer(raw.raw_data, dtype=np.uint8).reshape((raw.height, raw.width, 4)).astype(np.float32)
            # CARLA depth packing in BGRA: normalized = (R + G*256 + B*65536) / (256^3 - 1) -> meters * 1000.0
            norm = (arr[:, :, 2] + arr[:, :, 1] * 256.0 + arr[:, :, 0] * 65536.0) / 16777215.0
            depths.append((norm * 1000.0).astype(np.float32))
        return np.stack(depths, axis=0)

    def _read_synced_cameras(self, target_frame: int) -> tuple[np.ndarray, np.ndarray]:
        """Drain camera queues matching `target_frame` and convert BGRA -> RGB + downscaled 6-cam stack."""
        imgs = []
        front_hr = None
        h, w = self.image_hw
        for idx, q in enumerate(self._cam_queues):
            rgb = self._drain_rgb_queue(q, target_frame)
            if idx == 0:
                if (rgb.shape[0], rgb.shape[1]) != self.front_hr_hw:
                    front_hr = cv2.resize(rgb, (self.front_hr_hw[1], self.front_hr_hw[0]), interpolation=cv2.INTER_AREA)
                else:
                    front_hr = rgb
                small = cv2.resize(front_hr, (w, h), interpolation=cv2.INTER_AREA)
            else:
                small = cv2.resize(rgb, (w, h), interpolation=cv2.INTER_AREA) if (rgb.shape[0], rgb.shape[1]) != (h, w) else rgb
            imgs.append(small)
        return np.stack(imgs, axis=0), front_hr

    def _ego_pose_and_vel(self) -> tuple[np.ndarray, float, np.ndarray]:
        tf = self._ego.get_transform()
        ex, ey, ez, eyaw_deg, _, _ = carla_to_ego_rh(
            tf.location.x, tf.location.y, tf.location.z, yaw_deg=tf.rotation.yaw
        )
        rad = math.radians(eyaw_deg)
        c, s = math.cos(rad), math.sin(rad)
        T_world_from_ego = np.eye(4, dtype=np.float32)
        T_world_from_ego[0, 0], T_world_from_ego[0, 1] = c, -s
        T_world_from_ego[1, 0], T_world_from_ego[1, 1] = s, c
        T_world_from_ego[0, 3], T_world_from_ego[1, 3], T_world_from_ego[2, 3] = ex, ey, ez

        vel = self._ego.get_velocity()
        speed = math.sqrt(vel.x * vel.x + vel.y * vel.y + vel.z * vel.z)
        # Keep CARLA world_from_ego transformation for fast actor projection
        R_iso = np.array([[c, s], [-s, c]], dtype=np.float32)
        return T_world_from_ego, float(speed), R_iso

    def _world_to_ego_xy(self, wx: float, wy: float, ego_tf) -> tuple[float, float]:
        # World CARLA -> Ego CARLA -> ISO (+Y left)
        dx = wx - ego_tf.location.x
        dy = wy - ego_tf.location.y
        yaw_c = math.radians(ego_tf.rotation.yaw)
        c, s = math.cos(yaw_c), math.sin(yaw_c)
        x_carla_ego = c * dx + s * dy
        y_carla_ego = -s * dx + c * dy
        return float(x_carla_ego), float(-y_carla_ego)

    def _collect_agents_and_controls(
        self, ego_tf, speed: float
    ) -> tuple[list[AgentBox3D], int, float, int, float, bool, bool, bool, list[float] | None, list[list[float]], list[list[float]]]:
        ego_loc = ego_tf.location
        agents: list[AgentBox3D] = []

        for actor in self._npc_vehicles + self._npc_walkers + self._extra_obstacles:
            try:
                atf = actor.get_transform()
                if atf.location.distance(ego_loc) > 55.0:
                    continue
                ax, ay = self._world_to_ego_xy(atf.location.x, atf.location.y, ego_tf)
                az = float(atf.location.z - ego_loc.z)
                rel_yaw = -math.radians(atf.rotation.yaw - ego_tf.rotation.yaw)
                avel = actor.get_velocity()
                # Transform world velocity into ISO ego frame
                vx_e, vy_e = self._world_to_ego_xy(ego_loc.x + avel.x, ego_loc.y + avel.y, ego_tf)
                bb = actor.bounding_box
                tid_l = str(actor.type_id).lower()
                if "walker" in tid_l:
                    cat = "pedestrian"
                elif "cone" in tid_l or "barrier" in tid_l or "warning" in tid_l or "static.prop" in tid_l:
                    cat = "construction"
                else:
                    cat = "vehicle"
                agents.append(
                    AgentBox3D(
                        category=cat,
                        x=ax,
                        y=ay,
                        z=max(0.4, az + bb.extent.z),
                        length=max(0.5, float(bb.extent.x) * 2.0),
                        width=max(0.5, float(bb.extent.y) * 2.0),
                        height=max(0.8, float(bb.extent.z) * 2.0),
                        yaw=rel_yaw,
                        vx=vx_e,
                        vy=vy_e,
                    )
                )
            except Exception:
                continue

        # Traffic light state + automated red-light infraction check
        wp = self.map.get_waypoint(ego_loc, project_to_road=True)
        in_junction = bool(getattr(wp, "is_junction", False)) if wp is not None else False
        active_tl = None
        tl_state, tl_dist = 0, -1.0
        tl_ego_xy: list[float] | None = None
        red_violation = False
        if in_junction:
            # Never stop mid-intersection once ego has crossed into the junction
            tl_state, tl_dist = 0, -1.0
        elif self._ego.is_at_traffic_light():
            tl = self._ego.get_traffic_light()
            if tl is not None:
                active_tl = tl
                c_state = tl.get_state()
                tl_map = {
                    self.carla.TrafficLightState.Red: 3,
                    self.carla.TrafficLightState.Yellow: 2,
                    self.carla.TrafficLightState.Green: 1,
                }
                tl_state = tl_map.get(c_state, 0)
                stop_wps = []
                if hasattr(tl, "get_stop_waypoints"):
                    try:
                        stop_wps = list(tl.get_stop_waypoints())
                    except Exception:
                        stop_wps = []
                if stop_wps:
                    best_sw = min(stop_wps, key=lambda sw: sw.transform.location.distance(ego_loc))
                    tl_dist = float(best_sw.transform.location.distance(ego_loc))
                    tx, ty = self._world_to_ego_xy(best_sw.transform.location.x, best_sw.transform.location.y, ego_tf)
                    tl_ego_xy = [tx, ty]
                else:
                    tl_loc = tl.get_transform().location
                    tl_dist = float(tl_loc.distance(ego_loc))
                    tx, ty = self._world_to_ego_xy(tl_loc.x, tl_loc.y, ego_tf)
                    tl_ego_xy = [tx, ty]
                tid = int(tl.id)
                if tl_state == 3 and speed > 1.2:
                    if self._last_red_tl_id != tid:
                        red_violation = True
                        self._last_red_tl_id = tid
        elif wp is not None:
            # Look ahead for traffic light affecting ego lane (CARLA 1.0 / 0.9.x safe API)
            tl_cands = []
            if hasattr(self.world, "get_traffic_lights_from_waypoint"):
                try:
                    tl_cands = list(self.world.get_traffic_lights_from_waypoint(wp, 45.0))
                except Exception:
                    tl_cands = []
            if not tl_cands:
                for landmark in wp.get_landmarks(45.0, True):
                    ltype_s = f"{landmark.type} {getattr(landmark, 'name', '')}".lower()
                    if "light" in ltype_s or str(landmark.type) in ("1000001", "1000002"):
                        tl_obj = self.world.get_traffic_light(landmark)
                        if tl_obj is not None:
                            tl_cands.append(tl_obj)
            if tl_cands:
                tl_cands.sort(key=lambda t: t.get_transform().location.distance(ego_loc))
                tl = tl_cands[0]
                active_tl = tl
                tl_map = {
                    self.carla.TrafficLightState.Red: 3,
                    self.carla.TrafficLightState.Yellow: 2,
                    self.carla.TrafficLightState.Green: 1,
                }
                tl_state = tl_map.get(tl.get_state(), 0)
                stop_wps = []
                if hasattr(tl, "get_stop_waypoints"):
                    try:
                        stop_wps = list(tl.get_stop_waypoints())
                    except Exception:
                        stop_wps = []
                if stop_wps:
                    best_sw = min(stop_wps, key=lambda sw: sw.transform.location.distance(ego_loc))
                    tl_dist = float(best_sw.transform.location.distance(ego_loc))
                    tx, ty = self._world_to_ego_xy(best_sw.transform.location.x, best_sw.transform.location.y, ego_tf)
                    tl_ego_xy = [tx, ty]
                else:
                    tl_loc = tl.get_transform().location
                    tl_dist = float(tl_loc.distance(ego_loc))
                    tx, ty = self._world_to_ego_xy(tl_loc.x, tl_loc.y, ego_tf)
                    tl_ego_xy = [tx, ty]

        # Traffic signs (STOP / Speed Limit / Yield) + automated STOP violation check
        sign_state, sign_dist = 0, -1.0
        stop_violation = False
        wp = self.map.get_waypoint(ego_loc, project_to_road=True)
        if wp is not None:
            lt_cls = getattr(self.carla, "LandmarkType", None)
            stop_enum = getattr(lt_cls, "StopSign", None) if lt_cls else None
            spd_enum = getattr(lt_cls, "MaximumSpeed", None) if lt_cls else None
            yld_enum = getattr(lt_cls, "YieldSign", None) if lt_cls else None
            for lm in wp.get_landmarks(32.0, True):
                ltype = str(lm.type).lower()
                lname = str(getattr(lm, "name", "")).lower()
                l_id = int(lm.id)
                if (stop_enum is not None and lm.type == stop_enum) or "stop" in ltype or "stop" in lname or str(lm.type) == "206":
                    sign_state = 1
                    sign_dist = float(lm.distance)
                    if speed < 0.35 and lm.distance < 8.0:
                        self._stop_wait_ticks[l_id] = self._stop_wait_ticks.get(l_id, 0) + 1
                        if self._stop_wait_ticks[l_id] >= 5:
                            self._stop_cleared_ids.add(l_id)
                    elif lm.distance < 2.2 and l_id not in self._stop_cleared_ids and speed > 1.8:
                        self._stop_cleared_ids.add(l_id)
                        stop_violation = True
                    break
                if (spd_enum is not None and lm.type == spd_enum) or "speed" in ltype or "speed" in lname or str(lm.type) == "274":
                    sign_state = 3
                    sign_dist = float(lm.distance)
                elif (yld_enum is not None and lm.type == yld_enum) or "yield" in ltype or "giveway" in lname or str(lm.type) == "205":
                    sign_state = 4
                    sign_dist = float(lm.distance)

        # 2D image-plane projections for Traffic Light bulbs & Pedestrians in FRONT camera (normalized [0,1])
        front_calib = self.calibs[0]
        tl_2d_pts: list[list[float]] = []
        ped_2d_pts: list[list[float]] = []
        for ag in agents:
            if ag.category == "pedestrian" and 2.0 <= ag.x <= 42.0:
                uv, dep, val = project_points_ego_to_image(np.array([[ag.x, ag.y, ag.z + 0.3]], dtype=np.float32), front_calib)
                if bool(val[0]):
                    ped_2d_pts.append([float(uv[0, 0] / front_calib.width), float(uv[0, 1] / front_calib.height)])

        if tl_state in (1, 2, 3) and active_tl is not None:
            cand_pts_ego = []
            try:
                for lb in active_tl.get_light_boxes():
                    bx, by = self._world_to_ego_xy(lb.location.x, lb.location.y, ego_tf)
                    bz = float(lb.location.z - ego_tf.location.z)
                    cand_pts_ego.append([bx, by, bz])
            except Exception:
                pass
            if not cand_pts_ego:
                tl_loc3 = active_tl.get_transform().location
                tx3, ty3 = self._world_to_ego_xy(tl_loc3.x, tl_loc3.y, ego_tf)
                cand_pts_ego.append([tx3, ty3, 3.6])
            pts_arr = np.asarray(cand_pts_ego, dtype=np.float32)
            uvs, deps, vals = project_points_ego_to_image(pts_arr, front_calib)
            for ui in range(len(uvs)):
                if bool(vals[ui]) and float(deps[ui]) > 2.5:
                    tl_2d_pts.append([float(uvs[ui, 0] / front_calib.width), float(uvs[ui, 1] / front_calib.height), float(tl_state)])

        return agents, tl_state, tl_dist, sign_state, sign_dist, red_violation, stop_violation, in_junction, tl_ego_xy, tl_2d_pts, ped_2d_pts

    def _build_frame_and_metrics(
        self,
        rgb_6cam: np.ndarray,
        front_hr: np.ndarray,
        steer_delta: float,
        depth_6cam_low: np.ndarray | None = None,
        drone_rgb: np.ndarray | None = None,
    ) -> tuple[FrameSample, StepMetrics]:
        ego_tf = self._ego.get_transform()
        T_world_from_ego, speed, _ = self._ego_pose_and_vel()
        agents, tl_state, tl_dist, sign_state, sign_dist, red_viol, stop_viol, in_junction, tl_ego_xy, tl_2d_pts, ped_2d_pts = (
            self._collect_agents_and_controls(ego_tf, speed)
        )
        map_bev = self._extract_local_map_bev(ego_tf, tl_ego_xy=tl_ego_xy)

        # Project ego onto planned route to compute route progress & lateral error
        route_xy = self._route_world[:, :2]
        ego_xy = np.array([ego_tf.location.x, ego_tf.location.y], dtype=np.float32)
        dists = np.linalg.norm(route_xy - ego_xy[None, :], axis=-1) if len(route_xy) > 0 else np.array([0.0])
        nearest_idx = int(np.argmin(dists))
        lateral_err = float(dists[nearest_idx])
        cur_prog = float(self._cum_dist[min(nearest_idx, len(self._cum_dist) - 1)])
        progress_delta = max(-2.0, cur_prog - self._prev_progress_m)
        self._prev_progress_m = max(self._prev_progress_m, cur_prog)
        total_route_m = max(1.0, float(self._cum_dist[-1]))
        completion_pct = min(100.0, 100.0 * self._prev_progress_m / total_route_m)

        # Build [10, 2] future ego-frame route waypoints (every ~3.5m ahead)
        route_10 = np.zeros((10, 2), dtype=np.float32)
        for k in range(10):
            target_s = min(float(self._cum_dist[-1]), cur_prog + 3.5 * (k + 1))
            r_idx = int(np.searchsorted(self._cum_dist, target_s))
            r_idx = min(r_idx, len(route_xy) - 1)
            rx, ry = self._world_to_ego_xy(float(route_xy[r_idx, 0]), float(route_xy[r_idx, 1]), ego_tf)
            route_10[k] = [rx, ry]

        speed_limit_kmh = float(self._ego.get_speed_limit() or 40.0)
        speed_limit_mps = speed_limit_kmh / 3.6
        expert_wps, tgt_spd, stop_flag = self.expert.compute_targets(
            route_10,
            ego_speed_mps=speed,
            speed_limit_mps=speed_limit_mps,
            agents=agents,
            tl_state=tl_state,
            tl_dist_m=tl_dist,
            sign_state=sign_state,
            sign_dist_m=sign_dist,
            in_junction=in_junction,
        )

        # Drain collision sensor events
        col_intensity = 0.0
        col_type = "none"
        while not self._col_queue.empty():
            ev = self._col_queue.get_nowait()
            imp = ev.normal_impulse
            mag = math.sqrt(imp.x * imp.x + imp.y * imp.y + imp.z * imp.z)
            if mag > col_intensity:
                col_intensity = mag
            other_id = getattr(ev.other_actor, "type_id", "")
            if "walker" in other_id:
                col_type = "pedestrian"
            elif "vehicle" in other_id:
                if col_type != "pedestrian":
                    col_type = "vehicle"
            elif col_type == "none":
                col_type = "static"

        # Drain lane invasion events
        lane_type = "none"
        while not self._lane_queue.empty():
            lev = self._lane_queue.get_nowait()
            for lm in lev.crossed_lane_markings:
                lname = str(lm.type).lower()
                if "solid" in lname:
                    lane_type = "solid"
                elif lane_type != "solid":
                    lane_type = "broken"

        if speed < 0.25 and tl_state != 3:
            self._stuck_steps += 1
        else:
            self._stuck_steps = 0

        completed = completion_pct >= 95.0 or (nearest_idx >= len(route_xy) - 2 and lateral_err < 6.0)
        term_reason = ""
        if completed:
            term_reason = "route_completed"
        elif col_type != "none" and col_intensity > 2.0:
            term_reason = f"collision_{col_type}"
        elif lateral_err > 8.5:
            term_reason = "off_route"
        elif self._stuck_steps >= 120:
            term_reason = "stuck"
        elif self._step_count >= self._max_steps:
            term_reason = "max_steps"

        metrics = StepMetrics(
            route_progress_m=progress_delta,
            route_completion_pct=completion_pct,
            lateral_error_m=lateral_err,
            speed_mps=speed,
            speed_limit_mps=speed_limit_mps,
            collision_intensity=col_intensity,
            collision_type=col_type,
            lane_invasion_type=lane_type,
            red_light_violation=red_viol,
            stop_sign_violation=stop_viol,
            stuck_steps=self._stuck_steps,
            steer_delta=steer_delta,
            completed=completed,
            terminated=bool(term_reason),
            termination_reason=term_reason,
        )

        haz_obs = 1.0 if any(a.category in ("vehicle", "construction", "obstacle") and 0.0 <= a.x <= 16.0 and abs(a.y) < 2.2 for a in agents) else 0.0
        haz_ped = 1.0 if any(a.category == "pedestrian" and -1.0 <= a.x <= 18.0 and abs(a.y) < 3.5 for a in agents) else 0.0

        sample = FrameSample(
            clip_id=f"{self.town}_live",
            town=self.town,
            frame_idx=self._step_count,
            timestamp_s=self._step_count * self.fixed_delta_s,
            rgb_6cam=rgb_6cam,
            calibs=self.calibs,
            ego_pose_4x4=T_world_from_ego,
            ego_speed_mps=speed,
            route_waypoints=route_10,
            expert_waypoints=expert_wps,
            target_speed_mps=tgt_spd,
            stop_flag=stop_flag,
            agents=agents,
            traffic_light_state=tl_state,
            traffic_light_dist_m=tl_dist,
            sign_state=sign_state,
            sign_dist_m=sign_dist,
            hazard_obstacle=haz_obs,
            hazard_pedestrian=haz_ped,
            nav_command=4,
            metadata={
                "front_rgb_hr": front_hr,
                "drone_rgb": drone_rgb,
                "metrics": metrics,
                "map_bev": map_bev,
                "depth_6cam_low": depth_6cam_low,
                "tl_2d_pts": tl_2d_pts,
                "ped_2d_pts": ped_2d_pts,
            },
        )
        return sample, metrics

    def step(
        self, steer: float, throttle: float, brake: float, reverse: bool = False
    ) -> tuple[FrameSample, float, bool, dict]:
        """Apply ISO-convention controls (negating steer for CARLA) and tick synchronous simulation."""
        self._step_count += 1
        steer_delta = float(steer) - self._prev_steer
        self._prev_steer = float(steer)

        carla_steer = float(np.clip(-steer, -1.0, 1.0))
        ctrl = self.carla.VehicleControl(
            steer=carla_steer,
            throttle=float(np.clip(throttle, 0.0, 1.0)),
            brake=float(np.clip(brake, 0.0, 1.0)),
            reverse=bool(reverse),
        )
        self._ego.apply_control(ctrl)
        self.world.tick()
        frame_id = self.world.get_snapshot().frame
        rgb_6cam, front_hr = self._read_synced_cameras(frame_id)
        depth_low = self._read_synced_depths(frame_id)
        drone_rgb = self._read_synced_drone(frame_id)
        sample, metrics = self._build_frame_and_metrics(
            rgb_6cam, front_hr, steer_delta=steer_delta, depth_6cam_low=depth_low, drone_rgb=drone_rgb
        )
        reward = compute_closed_loop_reward(metrics)
        info = {"metrics": metrics, "route_length_m": float(self._cum_dist[-1])}
        return sample, reward, bool(metrics.terminated), info

    def close(self) -> None:
        self._cleanup_actors()
        try:
            self._apply_sync_settings(False)
        except Exception:
            pass

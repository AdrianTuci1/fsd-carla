"""Adapter for rethinklab/Bench2Drive and rethinklab/Bench2Drive-V0.0.4 (+ real anno & camera/rgb_* layout)."""

from __future__ import annotations

import gzip
import json
import math
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from data_pipeline.bev_targets import rasterize_bev_targets
from data_pipeline.schema import AgentBox3D, FrameSample
from models.geometry import carla_to_ego_rh, load_sensor_rig

# Supports Bench2Drive-V0.0.4 (`camera/rgb_front`), Base (`rgb_front`), and `rgb/FRONT`
_CAM_DIR_CANDIDATES: list[tuple[str, ...]] = [
    ("camera/rgb_front", "rgb/FRONT", "rgb_front", "FRONT"),
    ("camera/rgb_front_left", "rgb/FRONT_LEFT", "rgb_front_left", "FRONT_LEFT"),
    ("camera/rgb_front_right", "rgb/FRONT_RIGHT", "rgb_front_right", "FRONT_RIGHT"),
    ("camera/rgb_back", "rgb/BACK", "rgb_back", "BACK"),
    ("camera/rgb_back_left", "rgb/BACK_LEFT", "rgb_back_left", "BACK_LEFT"),
    ("camera/rgb_back_right", "rgb/BACK_RIGHT", "rgb_back_right", "BACK_RIGHT"),
]

_DEPTH_DIR_CANDIDATES: list[tuple[str, ...]] = [
    ("camera/depth_front", "depth/FRONT", "depth_front"),
    ("camera/depth_front_left", "depth/FRONT_LEFT", "depth_front_left"),
    ("camera/depth_front_right", "depth/FRONT_RIGHT", "depth_front_right"),
    ("camera/depth_back", "depth/BACK", "depth_back"),
    ("camera/depth_back_left", "depth/BACK_LEFT", "depth_back_left"),
    ("camera/depth_back_right", "depth/BACK_RIGHT", "depth_back_right"),
]

_TL_STR_MAP = {
    "none": 0,
    "off": 0,
    "unknown": 0,
    "green": 1,
    "yellow": 2,
    "amber": 2,
    "red": 3,
}

# CARLA Python API enum: carla.TrafficLightState (0=Red, 1=Yellow, 2=Green, 3=Off, 4=Unknown)
_CARLA_TL_INT_MAP = {
    0: 3,  # Red -> 3
    1: 2,  # Yellow -> 2
    2: 1,  # Green -> 1
    3: 0,  # Off -> 0
    4: 0,  # Unknown -> 0
}

# Reflection matrix converting CARLA left-handed (+Y right) <-> ISO right-handed (+Y left)
_S_CARLA_TO_ISO = np.diag([1.0, -1.0, 1.0, 1.0])

# Held-out safety-critical clips for OOD validation of pedestrians, construction zones & parked obstacles
_EXTRA_VAL_CLIPS = (
    "PedestrianCrossing_Town13_Route3830",
    "VehicleTurningRoutePedestrian_Town12_Route10783",
    "ConstructionObstacle_Town12_Route18429",
    "ParkedObstacle_Town12_Route19793",
)


def _resolve_subdir(clip_dir: Path, candidates: tuple[str, ...]) -> Path | None:
    for rel in candidates:
        p = clip_dir / rel
        if p.is_dir():
            return p
    return None


def _parse_town_from_name(name: str) -> str:
    m = re.search(r"(Town\d+(?:HD)?)", name)
    return m.group(1) if m else "Town01"


def _pose_matrix_2d(x: float, y: float, yaw_rad: float) -> np.ndarray:
    c, s = math.cos(yaw_rad), math.sin(yaw_rad)
    T = np.eye(4, dtype=np.float32)
    T[0, 0], T[0, 1] = c, -s
    T[1, 0], T[1, 1] = s, c
    T[0, 3], T[1, 3] = x, y
    return T


def _map_category(raw_cls: str, type_id: str = "") -> str | None:
    s = f"{raw_cls} {type_id}".lower()
    if "ego" in raw_cls.lower():
        return None  # Never treat ego_vehicle as an external obstacle
    if any(k in s for k in ("walker", "pedestrian", "person")):
        return "pedestrian"
    if any(k in s for k in ("traffic_light", "trafficlight", "traffic.traffic_light")):
        return "traffic_light"
    if any(k in s for k in ("traffic_sign", "traffic.stop", "traffic.yield", "speed_limit")):
        if any(k in s for k in ("construction", "warningconstruction", "trafficwarning", "cone")):
            return "construction_sign"
        return "traffic_sign"
    if any(k in s for k in ("vehicle", "car", "truck", "bus", "bike", "bicycle", "motorcycle")):
        return "vehicle"
    if any(k in s for k in ("constructioncone", "warningconstruction", "trafficwarning", "construction", "barrier")):
        return "construction"
    if any(k in s for k in ("static", "obstacle", "cone", "prop", "debris")):
        return "obstacle"
    return None


def _parse_sign_type(raw_cls: str, type_id: str) -> int:
    """Map Bench2Drive sign/warning type_id into 0=none, 1=stop, 2=construction, 3=speed_limit, 4=yield."""
    s = f"{raw_cls} {type_id}".lower()
    if "traffic.stop" in s or "stopsign" in s or s.endswith(".stop"):
        return 1
    if any(k in s for k in ("construction", "trafficwarning", "warningconstruction")):
        return 2
    if "speed_limit" in s or "speedlimit" in s:
        return 3
    if "yield" in s or "give_way" in s:
        return 4
    return 0


def _parse_tl_state(val, is_carla_enum: bool = False) -> int:
    if isinstance(val, (int, float)):
        iv = int(val)
        if is_carla_enum:
            return _CARLA_TL_INT_MAP.get(iv, 0)
        return iv if 0 <= iv <= 3 else 0
    if isinstance(val, str):
        return _TL_STR_MAP.get(val.strip().lower(), 0)
    return 0


class Bench2DriveAdapter:
    """Loads extracted Bench2Drive / Bench2Drive-V0.0.4 clips with 3D boxes & traffic-light labels."""

    def __init__(
        self,
        root_dir: str | Path,
        split: str = "train",
        val_towns: tuple[str, ...] = ("Town05",),
        image_hw: tuple[int, int] = (288, 512),
        sensors_yaml: str | Path = "configs/sensors.yaml",
    ) -> None:
        self.root_dir = Path(root_dir)
        self.split = split
        self.val_towns = set(val_towns)
        self.image_hw = image_hw
        self.default_calibs, _ = load_sensor_rig(sensors_yaml, preset="bench2drive_6cam")
        self.clips = self._discover_clips()

    def _discover_clips(self) -> list[Path]:
        if not self.root_dir.exists():
            return []
        candidates = []
        for p in sorted(self.root_dir.iterdir()):
            if not p.is_dir():
                continue
            if any(_resolve_subdir(p, c) is None for c in _CAM_DIR_CANDIDATES):
                continue
            town = _parse_town_from_name(p.name)
            is_val = (town in self.val_towns) or any(tok in p.name for tok in _EXTRA_VAL_CLIPS)
            if (self.split == "val" and is_val) or (self.split == "train" and not is_val) or (self.split == "all"):
                candidates.append(p)
        return candidates

    @staticmethod
    def _read_single_anno(f: Path) -> dict:
        if f.suffix == ".gz":
            with gzip.open(f, "rt", encoding="utf-8") as gz:
                return json.load(gz)
        with open(f, "r", encoding="utf-8") as fp:
            return json.load(fp)

    def _load_annotations(self, clip_dir: Path, num_frames: int) -> list[dict]:
        anno_dir = clip_dir / "anno"
        if anno_dir.is_dir():
            files = sorted(anno_dir.glob("*.json*"))[:num_frames]
            if files:
                with ThreadPoolExecutor(max_workers=8) as pool:
                    return list(pool.map(self._read_single_anno, files))

        for json_name in ("results.json", "results/results.json", "measurements.json"):
            p = clip_dir / json_name
            if p.is_file():
                with open(p, "r", encoding="utf-8") as fp:
                    data = json.load(fp)
                if isinstance(data, list):
                    return data[:num_frames]
                if isinstance(data, dict) and "frames" in data:
                    return data["frames"][:num_frames]

        return [{"x": float(i) * 0.5, "y": 0.0, "theta": 0.0, "speed": 5.0} for i in range(num_frames)]

    def _load_depth_frame(self, depth_dir: Path | None, stem: str) -> np.ndarray | None:
        if depth_dir is None:
            return None
        h, w = self.image_hw
        npz_path = depth_dir / f"{stem}.npz"
        if npz_path.is_file():
            arr = np.load(npz_path)
            key = "depth" if "depth" in arr else arr.files[0]
            d = arr[key].astype(np.float32)
            return cv2.resize(d, (w, h), interpolation=cv2.INTER_NEAREST)
        png_path = depth_dir / f"{stem}.png"
        if png_path.is_file():
            raw = cv2.imread(str(png_path), cv2.IMREAD_UNCHANGED)
            if raw is not None:
                if raw.ndim == 3:
                    b, g, r = raw[:, :, 0].astype(np.float32), raw[:, :, 1].astype(np.float32), raw[:, :, 2].astype(np.float32)
                    d = (r + g * 256.0 + b * 65536.0) / (256.0 ** 3 - 1.0) * 1000.0
                else:
                    d = raw.astype(np.float32) / 100.0
                return cv2.resize(d, (w, h), interpolation=cv2.INTER_NEAREST)
        return None

    @staticmethod
    def _extract_world_pose_iso(anno: dict) -> tuple[np.ndarray, np.ndarray | None]:
        """Extract ISO right-handed 4x4 world_from_ego pose + raw CARLA world2ego if available."""
        bboxes = anno.get("bounding_boxes", []) or []
        if bboxes and isinstance(bboxes[0], dict) and "world2ego" in bboxes[0]:
            w2e_carla = np.array(bboxes[0]["world2ego"], dtype=np.float64)
            e2w_carla = np.linalg.inv(w2e_carla)
            e2w_iso = (_S_CARLA_TO_ISO @ e2w_carla @ _S_CARLA_TO_ISO).astype(np.float32)
            return e2w_iso, w2e_carla

        cx = float(anno.get("x", anno.get("pos_global", [0.0, 0.0])[0]))
        cy = float(anno.get("y", anno.get("pos_global", [0.0, 0.0])[1]))
        yaw_carla_deg = math.degrees(float(anno.get("theta", anno.get("yaw", 0.0))))
        ex, ey, _, eyaw_deg, _, _ = carla_to_ego_rh(cx, cy, 0.0, yaw_deg=yaw_carla_deg)
        return _pose_matrix_2d(ex, ey, math.radians(eyaw_deg)), None

    def _parse_agents_and_tl(
        self,
        anno: dict,
        T_ego_from_world_iso: np.ndarray,
        w2e_carla: np.ndarray | None,
    ) -> tuple[list[AgentBox3D], int, float, int, float]:
        agents: list[AgentBox3D] = []
        tl_state = _parse_tl_state(anno.get("traffic_light_state", anno.get("affecting_light", 0)), is_carla_enum=False)
        if tl_state == 0 and anno.get("red_light", False):
            tl_state = 3
        tl_dist = float(anno.get("traffic_light_dist", -1.0))
        sign_state = 0
        sign_dist = -1.0

        boxes = anno.get("bounding_boxes", anno.get("boxes", [])) or []
        for box in boxes:
            raw_cls = str(box.get("class", box.get("base_type", "")))
            type_id = str(box.get("type_id", ""))
            cat = _map_category(raw_cls, type_id)
            if cat is None:
                continue

            if "position" in box:
                pos = box["position"]
                ex, ey, ez = float(pos[0]), float(pos[1]), float(pos[2]) if len(pos) > 2 else 0.0
                eyaw = float(box.get("yaw", 0.0))
            elif w2e_carla is not None:
                # Exact Bench2Drive world2ego -> CARLA ego -> negate Y for ISO ego
                loc = box.get("center", box.get("location", [0.0, 0.0, 0.0]))
                p_carla = w2e_carla @ np.array([float(loc[0]), float(loc[1]), float(loc[2]), 1.0], dtype=np.float64)
                ex, ey, ez = float(p_carla[0]), float(-p_carla[1]), float(p_carla[2])
                rot = box.get("rotation", [0.0, 0.0, 0.0])
                yaw_carla_deg = float(rot[2]) if isinstance(rot, (list, tuple)) and len(rot) >= 3 else 0.0
                # Exact relative yaw by transforming world forward unit vector via w2e_carla[:3, :3]
                fwd_w = np.array(
                    [math.cos(math.radians(yaw_carla_deg)), math.sin(math.radians(yaw_carla_deg)), 0.0],
                    dtype=np.float64,
                )
                fwd_carla_ego = w2e_carla[:3, :3] @ fwd_w
                eyaw = float(math.atan2(-fwd_carla_ego[1], fwd_carla_ego[0]))
            else:
                loc = box.get("location", [0.0, 0.0, 0.0])
                cx, cy, cz = float(loc[0]), float(loc[1]), float(loc[2]) if len(loc) > 2 else 0.0
                rot = box.get("rotation", [0.0, 0.0, 0.0])
                yaw_carla = float(rot[2]) if isinstance(rot, (list, tuple)) and len(rot) >= 3 else float(box.get("yaw", 0.0))
                wx, wy, wz, wyaw_deg, _, _ = carla_to_ego_rh(cx, cy, cz, yaw_deg=yaw_carla)
                p_ego = T_ego_from_world_iso @ np.array([wx, wy, wz, 1.0], dtype=np.float64)
                ex, ey, ez = float(p_ego[0]), float(p_ego[1]), float(p_ego[2])
                ego_yaw_world = math.atan2(T_ego_from_world_iso[0, 1], T_ego_from_world_iso[0, 0])
                eyaw = math.radians(wyaw_deg) + ego_yaw_world

            if cat == "traffic_light":
                # Strict affects_ego filter: never pick cross-street traffic lights
                dist = float(box.get("distance", math.hypot(ex, ey)))
                affects = box.get("affects_ego")
                is_relevant = bool(affects) if affects is not None else (0.0 <= ex <= 48.0 and abs(ey) < 6.0)
                if is_relevant and (tl_dist < 0.0 or dist < tl_dist):
                    raw_s = box.get("state", box.get("color", 4))
                    # Bench2Drive uses CARLA TrafficLightState int enum (0=Red,1=Yellow,2=Green,3=Off)
                    box_tl = _parse_tl_state(raw_s, is_carla_enum=isinstance(raw_s, (int, float)))
                    if box_tl > 0:
                        tl_state = box_tl
                        tl_dist = dist
                continue

            if cat in ("traffic_sign", "construction_sign"):
                dist = float(box.get("distance", math.hypot(ex, ey)))
                parsed_sign = _parse_sign_type(raw_cls, type_id)
                affects = box.get("affects_ego")
                in_corridor = bool(affects) or (0.0 <= ex <= 35.0 and abs(ey) < 10.0)
                if parsed_sign > 0 and in_corridor and (sign_dist < 0.0 or dist < sign_dist):
                    sign_state = parsed_sign
                    sign_dist = dist
                if cat == "traffic_sign":
                    continue
                cat = "construction"

            ext = box.get("extent", [2.0, 1.0, 0.8])
            length = float(ext[0]) * 2.0 if "extent" in box else float(box.get("length", 4.2))
            width = float(ext[1]) * 2.0 if "extent" in box else float(box.get("width", 1.9))
            height = float(ext[2]) * 2.0 if "extent" in box else float(box.get("height", 1.6))

            spd = float(box.get("speed", 0.0))
            vx = float(box.get("vx", spd * math.cos(eyaw)))
            vy = float(box.get("vy", spd * math.sin(eyaw)))

            agents.append(
                AgentBox3D(
                    category=cat,
                    x=ex,
                    y=ey,
                    z=ez,
                    length=length,
                    width=width,
                    height=height,
                    yaw=eyaw,
                    vx=vx,
                    vy=vy,
                )
            )

        return agents, tl_state, tl_dist, sign_state, sign_dist

    def load_clip(self, clip_dir: Path, lazy: bool = False) -> list[FrameSample]:
        cam_dirs = [_resolve_subdir(clip_dir, c) for c in _CAM_DIR_CANDIDATES]
        if any(d is None for d in cam_dirs):
            raise FileNotFoundError(f"Missing 6 camera directories under {clip_dir}")

        depth_dirs = [_resolve_subdir(clip_dir, c) for c in _DEPTH_DIR_CANDIDATES]
        front_imgs = sorted(p for p in cam_dirs[0].iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
        num_frames = len(front_imgs)
        if num_frames == 0:
            return []

        annos = self._load_annotations(clip_dir, num_frames)
        town = _parse_town_from_name(clip_dir.name)
        h, w = self.image_hw

        poses_world: list[np.ndarray] = []
        w2e_carla_list: list[np.ndarray | None] = []
        speeds: list[float] = []
        controls_list: list[tuple[float, float, float]] = []
        stops: list[float] = []

        for i in range(num_frames):
            a = annos[min(i, len(annos) - 1)]
            pose_iso, w2e_c = self._extract_world_pose_iso(a)
            poses_world.append(pose_iso)
            w2e_carla_list.append(w2e_c)

            spd = float(a.get("speed", 0.0))
            speeds.append(spd)
            steer = -float(a.get("steer", 0.0))
            throttle = float(a.get("throttle", 0.0))
            brake = float(a.get("brake", 0.0))
            controls_list.append((steer, throttle, brake))
            should_brake = bool(a.get("should_brake", False))
            stops.append(1.0 if (should_brake or brake > 0.3 or spd < 0.25) else 0.0)

        cam_files_per_cam = [
            sorted(p for p in cdir.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
            for cdir in cam_dirs
        ]
        samples: list[FrameSample] = []
        for i in range(num_frames):
            frame_paths = [cam_files[min(i, len(cam_files) - 1)] for cam_files in cam_files_per_cam]
            depth_stack = None
            rgb_stack = None

            if not lazy:
                rgbs = []
                depths = []
                has_all_depth = all(d is not None for d in depth_dirs)
                for cam_idx, img_path in enumerate(frame_paths):
                    bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
                    rgb = cv2.cvtColor(cv2.resize(bgr, (w, h), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
                    rgbs.append(rgb)
                    if has_all_depth:
                        d_arr = self._load_depth_frame(depth_dirs[cam_idx], img_path.stem)
                        if d_arr is not None:
                            depths.append(d_arr)
                rgb_stack = np.stack(rgbs, axis=0)
                depth_stack = np.stack(depths, axis=0) if len(depths) == 6 else None

            T_ego_from_world = np.linalg.inv(poses_world[i].astype(np.float64))
            future_wps = []
            for k in range(1, 9):
                j = min(i + k * 2, num_frames - 1)
                pt_w = np.array([poses_world[j][0, 3], poses_world[j][1, 3], poses_world[j][2, 3], 1.0], dtype=np.float64)
                future_wps.append((T_ego_from_world @ pt_w)[:2].astype(np.float32))

            route_wps = []
            for k in range(1, 11):
                j = min(i + k * 4, num_frames - 1)
                pt_w = np.array([poses_world[j][0, 3], poses_world[j][1, 3], poses_world[j][2, 3], 1.0], dtype=np.float64)
                route_wps.append((T_ego_from_world @ pt_w)[:2].astype(np.float32))

            future_arr = np.stack(future_wps, axis=0)
            route_arr = np.stack(route_wps, axis=0)

            anno_i = annos[min(i, len(annos) - 1)]
            agents, tl_state, tl_dist, sign_state, sign_dist = self._parse_agents_and_tl(
                anno_i, T_ego_from_world, w2e_carla_list[i]
            )
            if lazy:
                haz_obs = 1.0 if any(ag.category in ("vehicle", "obstacle", "construction") and (0.0 <= ag.x <= 18.0) and (abs(ag.y) < 2.2) for ag in agents) else 0.0
                haz_ped = 1.0 if any(ag.category == "pedestrian" and (-2.0 <= ag.x <= 20.0) and (abs(ag.y) < 4.5) for ag in agents) else 0.0
            else:
                bev_meta = rasterize_bev_targets(agents, route_arr, future_arr)
                haz_obs = float(bev_meta["hazard_obstacle"])
                haz_ped = float(bev_meta["hazard_pedestrian"])

            target_spd = float(anno_i.get("desired_speed", np.mean(speeds[i : min(i + 6, num_frames)])))
            nav_cmd = int(np.clip(int(anno_i.get("command_near", 4)), 0, 5))
            samples.append(
                FrameSample(
                    clip_id=clip_dir.name,
                    town=town,
                    frame_idx=i,
                    timestamp_s=i * 0.1,
                    rgb_6cam=rgb_stack,
                    calibs=self.default_calibs,
                    ego_pose_4x4=poses_world[i],
                    ego_speed_mps=speeds[i],
                    route_waypoints=route_arr,
                    expert_waypoints=future_arr,
                    target_speed_mps=target_spd,
                    stop_flag=stops[i],
                    controls=controls_list[i],
                    depth_6cam=depth_stack,
                    agents=agents,
                    traffic_light_state=tl_state,
                    traffic_light_dist_m=tl_dist,
                    sign_state=sign_state,
                    sign_dist_m=sign_dist,
                    hazard_obstacle=haz_obs,
                    hazard_pedestrian=haz_ped,
                    nav_command=nav_cmd,
                    rgb_paths=frame_paths if lazy else None,
                    image_hw=self.image_hw,
                )
            )
        return samples

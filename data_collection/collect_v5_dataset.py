"""Unified CARLA UE 5.8 Collector for FSD-v15 Driving Policy V2 (VLA) & Reality View V2 (SANA Self-Forcing)."""

from __future__ import annotations

import argparse
import json
import subprocess
import time
from pathlib import Path

import numpy as np
import yaml

from data_pipeline.bev_targets import rasterize_2d_front_heatmaps, rasterize_bev_targets
from data_pipeline.schema import AgentBox3D
from models.common.geometry import BEV_SEM_CHANNELS
from models.driving_policy.v1.pid_controller import PurePursuitPID
from models.driving_policy.v2_vla.system2_vlm import NAV_VOCAB
from sim.carla_env import CarlaClosedLoopEnv, CarlaServerProcess
from training.finetune_ue58_perception import (
    _encode_jpg_list,
    _spawn_crossing_pedestrians_ahead,
    _spawn_workzone_props_ahead,
)
from training.train_v4_pipeline import _discover_real_towns


def _upsample_waypoints_16(expert_wps_8: np.ndarray, route_10: np.ndarray) -> np.ndarray:
    """Extend 8-step [0.4s..3.2s] trajectory cleanly into 16 points over ego forward horizon."""
    wps8 = np.asarray(expert_wps_8, dtype=np.float32)
    base = np.vstack([np.zeros((1, 2), dtype=np.float32), wps8])
    s_in = np.linspace(0.0, 1.0, len(base), dtype=np.float32)
    s_out = np.linspace(1.0 / 16.0, 1.0, 16, dtype=np.float32)
    wx = np.interp(s_out, s_in, base[:, 0])
    wy = np.interp(s_out, s_in, base[:, 1])
    out = np.stack([wx, wy], axis=-1).astype(np.float32)
    # Blend far endpoint lightly toward route horizon when moving cleanly along road
    if len(route_10) >= 8 and float(np.linalg.norm(wps8[-1])) > 12.0:
        out[-1] = 0.7 * out[-1] + 0.3 * route_10[min(4, len(route_10) - 1)]
    return out


def synthesize_vla_annotations(
    route_waypoints: np.ndarray,
    agents: list[AgentBox3D] | None,
    tl_state: int,
    tl_dist_m: float,
    sign_state: int,
    sign_dist_m: float,
    ego_speed_mps: float,
    stop_flag: float,
) -> tuple[str, str, int]:
    """Generate deterministic (nav_command, scene_caption, nav_vocab_id) from privileged CARLA state."""
    route = np.asarray(route_waypoints, dtype=np.float32)
    lat_far = float(route[min(5, len(route) - 1), 1]) if len(route) > 0 else 0.0

    # 1. Primary navigation / safety action command
    has_ped_near = any(
        a.category == "pedestrian" and -1.0 <= a.x <= 20.0 and abs(a.y) < 3.5 for a in (agents or ())
    )
    has_workzone = sign_state == 2 or any(
        a.category == "construction" and 0.0 <= a.x <= 26.0 and abs(a.y) < 4.0 for a in (agents or ())
    )
    lead_veh = [
        a for a in (agents or ()) if a.category == "vehicle" and 1.0 <= a.x <= 25.0 and abs(a.y) < 2.2
    ]
    near_veh_dist = min((v.x for v in lead_veh), default=999.0)

    if tl_state == 3 and 0.0 <= tl_dist_m <= 18.0:
        nav_cmd = "STOP_RED_LIGHT"
        action_phrase = f"Stop smoothly for red traffic light at {tl_dist_m:.1f}m"
    elif has_ped_near:
        nav_cmd = "YIELD_PEDESTRIAN"
        action_phrase = "Yield to pedestrian near forward crosswalk corridor"
    elif has_workzone:
        nav_cmd = "WORK_ZONE_CAUTION"
        action_phrase = "Slow down with caution for construction work zone ahead"
    elif lat_far > 3.2:
        nav_cmd = "TURN_LEFT"
        action_phrase = "Prepare left turn following route curvature"
    elif lat_far < -3.2:
        nav_cmd = "TURN_RIGHT"
        action_phrase = "Prepare right turn following route curvature"
    else:
        nav_cmd = "FOLLOW_LANE"
        action_phrase = "Keep straight along current lane"

    nav_id = NAV_VOCAB.index(nav_cmd) if nav_cmd in NAV_VOCAB else 0
    tl_names = ("none", "green", "yellow", "red")
    tl_str = tl_names[tl_state] if 0 <= tl_state < len(tl_names) else "none"
    sign_names = ("none", "STOP", "construction", "speed_limit", "yield")
    sign_str = sign_names[sign_state] if 0 <= sign_state < len(sign_names) else "none"

    caption = (
        f"{action_phrase}. Speed {ego_speed_mps:.1f} m/s, stop={stop_flag:.1f}, "
        f"lead_vehicle={near_veh_dist:.1f}m, pedestrians={int(has_ped_near)}, "
        f"traffic_light={tl_str} ({tl_dist_m:.1f}m), sign={sign_str} ({sign_dist_m:.1f}m)."
    )
    return nav_cmd, caption, nav_id


def _build_weather_presets(carla_mod) -> list[tuple[str, object]]:
    wp = carla_mod.WeatherParameters
    night_clear = carla_mod.WeatherParameters(cloudiness=15.0, precipitation=0.0, sun_altitude_angle=-35.0)
    night_wet = carla_mod.WeatherParameters(cloudiness=75.0, precipitation=25.0, wetness=70.0, sun_altitude_angle=-30.0)
    night_rain = carla_mod.WeatherParameters(cloudiness=90.0, precipitation=75.0, wetness=95.0, sun_altitude_angle=-40.0)
    return [
        ("ClearNoon", wp.ClearNoon),
        ("WetNoon", wp.WetNoon),
        ("ClearSunset", wp.ClearSunset),
        ("HardRainSunset", wp.HardRainSunset),
        ("ClearNight", night_clear),
        ("WetCloudyNight", night_wet),
        ("HardRainNight", night_rain),
    ]


def sync_files_to_modal_volume(
    files: list[Path],
    volume_name: str,
    remote_dir: str = "/ue58_v5_dataset",
) -> int:
    """Upload finished episode shards/metadata incrementally to a persistent Modal Volume."""
    clean_remote = "/" + remote_dir.strip("/")
    uploaded = 0
    for fpath in files:
        if not fpath.is_file():
            continue
        res = subprocess.run(
            ["modal", "volume", "put", volume_name, str(fpath), f"{clean_remote}/{fpath.name}", "--force"],
            check=False,
            capture_output=True,
            text=True,
        )
        if res.returncode == 0:
            uploaded += 1
        else:
            err_msg = (res.stderr or res.stdout or "").strip()
            print(
                f"[V5 Collect][WARN] Modal upload failed for {fpath.name} (rc={res.returncode}): {err_msg}",
                flush=True,
            )
    return uploaded


def collect_v5_unified_dataset(
    output_dir: str | Path,
    total_episodes: int = 200,
    steps_per_ep: int = 240,
    host: str = "127.0.0.1",
    port: int = 2000,
    config_path: str | Path = "configs/collect_v5_ue58.yaml",
    policy_cfg_path: str | Path = "configs/train_policy_v4.yaml",
    ep_start: int = 0,
    ep_end: int | None = None,
    modal_volume: str = "",
    modal_remote_dir: str = "/ue58_v5_dataset",
    modal_sync_every: int = 10,
    spawn_server: bool = False,
    commit_fn=None,
    orbital_360: bool = False,
) -> dict:
    """Collect unified UE 5.8 episodes (6 cams + distant/orbital 360 drone cam + VLA text/controls)."""
    import math

    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    with open(config_path, "r", encoding="utf-8") as fp:
        col_cfg = yaml.safe_load(fp)
    with open(policy_cfg_path, "r", encoding="utf-8") as fp:
        pol_cfg = yaml.safe_load(fp)

    d_cfg = col_cfg.get("drone_cam", {})
    drone_hw = tuple(int(v) for v in d_cfg.get("hw", [448, 768]))
    drone_pose = tuple(float(v) for v in d_cfg.get("pose_xyz_pitch_fov", [-14.5, 0.0, 9.0, -17.0, 84.0]))
    drone_q = int(d_cfg.get("jpg_quality", 90))
    cam_q = int(col_cfg.get("ego_cams", {}).get("jpg_quality", 85))

    pid = PurePursuitPID(**pol_cfg["pid_controller"])

    def _connect_env(initial_town: str = "Town10HD") -> CarlaClosedLoopEnv:
        return CarlaClosedLoopEnv(
            host=host,
            port=port,
            town=initial_town,
            sensors_yaml=col_cfg.get("sensors_yaml", "configs/sensors.yaml"),
            fixed_delta_s=float(col_cfg.get("fixed_delta_s", 0.1)),
            enable_depth=bool(col_cfg.get("ego_cams", {}).get("enable_depth", True)),
            enable_drone_cam=bool(d_cfg.get("enable", True)),
            drone_cam_hw=drone_hw,  # type: ignore[arg-type]
            drone_cam_pose=drone_pose,  # type: ignore[arg-type]
        )

    srv: CarlaServerProcess | None = None
    if spawn_server:
        srv = CarlaServerProcess(port=port, quality_level=None, startup_timeout_s=300.0)
        srv.__enter__()

    env = _connect_env("Town10HD")
    towns = _discover_real_towns(env, tuple(col_cfg.get("towns", ["Town10HD", "Town15", "Town03_Opt", "Town04_Opt", "Town05_Opt"])))
    weathers = _build_weather_presets(env.carla)
    rng = np.random.default_rng(5050 + int(ep_start))

    # Group consecutive episodes per town so UE 5.8 switches maps minimally.
    span = max(1, int(total_episodes))
    if ep_end is not None and int(ep_end) > span:
        span = int(ep_end)
    ep_towns: list[str] = [towns[(i // 15 if orbital_360 else i // 40) % len(towns)] for i in range(span)]
    s_idx = max(0, int(ep_start))
    e_idx = len(ep_towns) if ep_end is None else min(len(ep_towns), int(ep_end))

    num_shards = 0
    total_frames = 0
    pending_sync: list[Path] = []
    restarts = 0
    max_restarts = 10
    ep = s_idx
    try:
        while ep < e_idx:
            town = ep_towns[ep]
            shard_file = out_root / f"ep_{ep:03d}.npz"
            if shard_file.is_file():
                num_shards += 1
                ep += 1
                continue

            cur_drone_pose = drone_pose
            if orbital_360:
                yaw_deg = float((ep * 15.0) % 360.0)
                rad = math.radians(yaw_deg)
                radius_m = 11.5 + float(ep % 3) * 1.5
                height_m = 4.5 + float(ep % 2) * 1.0
                pitch_deg = -16.5 - float(ep % 2) * 2.5
                dx = -radius_m * math.cos(rad)
                dy_iso = radius_m * math.sin(rad)  # carla y = -dy_iso = -R*sin(rad) -> looks toward ego at yaw=yaw_deg
                cur_drone_pose = (dx, dy_iso, height_m, pitch_deg, float(drone_pose[4]), yaw_deg)
                env.drone_cam_pose = cur_drone_pose

            try:
                pid.reset()
                sample, _ = env.reset(
                    route_idx=(ep * 5) % 140,
                    town=town,
                    num_vehicles=24 + (ep % 5) * 4,
                    num_pedestrians=20 + (ep % 3) * 6,
                    weather_idx=ep % 4,
                    max_steps=steps_per_ep + 20,
                )
            except RuntimeError as exc:
                if not spawn_server or restarts >= max_restarts:
                    raise
                restarts += 1
                print(
                    f"[V5 Collect][WARN] CARLA reset failed on ep={ep} town={town} ({exc}); "
                    f"restarting CARLA server ({restarts}/{max_restarts})...",
                    flush=True,
                )
                try:
                    env.close()
                except Exception:
                    pass
                if srv is not None:
                    srv.__exit__(None, None, None)
                subprocess.run(["pkill", "-9", "-f", "CarlaUnreal-Linux-Shipping"], check=False)
                time.sleep(3.0)
                reconnected = False
                for _rc_try in range(3):
                    try:
                        srv = CarlaServerProcess(port=port, quality_level=None, startup_timeout_s=300.0)
                        srv.__enter__()
                        env = _connect_env(town)
                        reconnected = True
                        break
                    except Exception as rc_exc:
                        print(f"[V5 Collect][WARN] Reconnect attempt {_rc_try + 1}/3 failed: {rc_exc}", flush=True)
                        if srv is not None:
                            srv.__exit__(None, None, None)
                        subprocess.run(["pkill", "-9", "-f", "CarlaUnreal-Linux-Shipping"], check=False)
                        time.sleep(4.0)
                if not reconnected:
                    raise RuntimeError(f"Failed to reconnect CARLA after 3 attempts on ep={ep} town={town}")
                continue
            w_name, w_param = weathers[ep % len(weathers)]
            env.world.set_weather(w_param)

            cross_walkers = []
            if ep % 2 == 0:
                cross_walkers = _spawn_crossing_pedestrians_ahead(env, rng, dist_ahead_m=float(rng.uniform(22.0, 34.0)))
            if ep % 3 == 0:
                _spawn_workzone_props_ahead(env, rng, dist_ahead_m=float(rng.uniform(24.0, 36.0)))

            cam_jpgs, hr_jpgs, drone_jpgs, depths_low = [], [], [], []
            ego_poses, ego_speeds, expert_ctrls = [], [], []
            routes, expert_wps, expert_wps_16 = [], [], []
            tgt_speeds, stop_flags = [], []
            bev_sems, vox_occs = [], []
            tl_states, tl_dists, sign_states, sign_dists, haz_flags = [], [], [], [], []
            tl_hms, ped_hms = [], []
            nav_cmds, nav_ids, scene_captions = [], [], []

            for step_i in range(steps_per_ep):
                if cross_walkers:
                    for pw, wdir in cross_walkers:
                        try:
                            wc = env.carla.WalkerControl()
                            wc.direction = wdir
                            wc.speed = 1.4 if 8 <= step_i <= 125 else 0.0
                            pw.apply_control(wc)
                        except Exception:
                            pass

                meta = sample.metadata or {}
                front_hr = meta.get("front_rgb_hr", sample.rgb_6cam[0])
                drone_rgb = meta.get("drone_rgb")
                d_low = meta.get("depth_6cam_low")
                if d_low is None:
                    d_low = np.zeros((6, 72, 128), dtype=np.float32)

                bev = rasterize_bev_targets(
                    sample.agents,
                    sample.route_waypoints,
                    sample.expert_waypoints,
                    map_bev=meta.get("map_bev"),
                    sem_channels=BEV_SEM_CHANNELS,
                    gaussian_ped=True,
                )
                hms = rasterize_2d_front_heatmaps(meta.get("tl_2d_pts"), meta.get("ped_2d_pts"), hm_hw=(24, 64))

                cmd = pid.step(
                    sample.expert_waypoints,
                    sample.target_speed_mps,
                    sample.ego_speed_mps,
                    stop_prob=sample.stop_flag,
                    dt=float(col_cfg.get("fixed_delta_s", 0.1)),
                )
                nav_cmd, caption, nav_id = synthesize_vla_annotations(
                    route_waypoints=sample.route_waypoints,
                    agents=sample.agents,
                    tl_state=sample.traffic_light_state,
                    tl_dist_m=sample.traffic_light_dist_m,
                    sign_state=sample.sign_state,
                    sign_dist_m=sample.sign_dist_m,
                    ego_speed_mps=sample.ego_speed_mps,
                    stop_flag=sample.stop_flag,
                )

                row_jpgs = np.empty(6, dtype=object)
                for ci in range(6):
                    row_jpgs[ci] = _encode_jpg_list(sample.rgb_6cam[ci], quality=cam_q)
                cam_jpgs.append(row_jpgs)
                hr_jpgs.append(_encode_jpg_list(front_hr, quality=88))
                if drone_rgb is not None:
                    drone_jpgs.append(_encode_jpg_list(drone_rgb, quality=drone_q))
                depths_low.append(np.clip(d_low, 0.0, 200.0).astype(np.float16))

                ego_poses.append(sample.ego_pose_4x4.astype(np.float32))
                ego_speeds.append(float(sample.ego_speed_mps))
                expert_ctrls.append([float(cmd.steer), float(cmd.throttle), float(cmd.brake)])
                routes.append(sample.route_waypoints.astype(np.float32))
                expert_wps.append(sample.expert_waypoints.astype(np.float32))
                expert_wps_16.append(_upsample_waypoints_16(sample.expert_waypoints, sample.route_waypoints))
                tgt_speeds.append(float(sample.target_speed_mps))
                stop_flags.append(float(sample.stop_flag))

                bev_sems.append(np.clip(bev["bev_semantic"] * 255.0, 0, 255).astype(np.uint8))
                vox_occs.append((bev["voxel_occ"] > 0.5).astype(np.uint8))
                tl_states.append(int(sample.traffic_light_state))
                tl_dists.append(float(sample.traffic_light_dist_m))
                sign_states.append(int(sample.sign_state))
                sign_dists.append(float(sample.sign_dist_m))
                haz_flags.append([float(bev["hazard_obstacle"]), float(bev["hazard_pedestrian"])])
                tl_hms.append(np.clip(hms["tl_2d_hm"] * 255.0, 0, 255).astype(np.uint8))
                ped_hms.append(np.clip(hms["ped_2d_hm"] * 255.0, 0, 255).astype(np.uint8))
                nav_cmds.append(nav_cmd)
                nav_ids.append(nav_id)
                scene_captions.append(caption)

                steer_exec = float(cmd.steer)
                if float(rng.random()) < 0.12 and sample.ego_speed_mps > 1.0:
                    steer_exec = float(np.clip(steer_exec + rng.normal(0.0, 0.035), -1.0, 1.0))
                sample, _r, done, _info = env.step(steer_exec, cmd.throttle, cmd.brake)
                if done:
                    break

            if len(cam_jpgs) >= 12:
                payload = {
                    "town": np.array(town),
                    "weather_name": np.array(w_name),
                    "drone_cam_pose": np.asarray(cur_drone_pose, dtype=np.float32),
                    "cam_jpgs": np.stack(cam_jpgs, axis=0),
                    "hr_jpgs": np.array(hr_jpgs, dtype=object),
                    "depths_low": np.stack(depths_low, axis=0),
                    "ego_poses": np.stack(ego_poses, axis=0),
                    "ego_speeds": np.asarray(ego_speeds, dtype=np.float32),
                    "expert_controls": np.asarray(expert_ctrls, dtype=np.float32),
                    "routes": np.stack(routes, axis=0),
                    "expert_wps": np.stack(expert_wps, axis=0),
                    "expert_wps_16": np.stack(expert_wps_16, axis=0),
                    "tgt_speeds": np.asarray(tgt_speeds, dtype=np.float32),
                    "stop_flags": np.asarray(stop_flags, dtype=np.float32),
                    "bev_sems": np.stack(bev_sems, axis=0),
                    "vox_occs": np.stack(vox_occs, axis=0),
                    "tl_states": np.asarray(tl_states, dtype=np.int64),
                    "tl_dists": np.asarray(tl_dists, dtype=np.float32),
                    "sign_states": np.asarray(sign_states, dtype=np.int64),
                    "sign_dists": np.asarray(sign_dists, dtype=np.float32),
                    "haz_flags": np.asarray(haz_flags, dtype=np.float32),
                    "tl_hms": np.stack(tl_hms, axis=0),
                    "ped_hms": np.stack(ped_hms, axis=0),
                    "nav_commands": np.asarray(nav_cmds),
                    "nav_ids": np.asarray(nav_ids, dtype=np.int64),
                    "scene_captions": np.asarray(scene_captions),
                }
                if drone_jpgs:
                    payload["drone_jpgs"] = np.array(drone_jpgs, dtype=object)
                np.savez_compressed(shard_file, **payload)
                num_shards += 1
                total_frames += len(cam_jpgs)
                pending_sync.append(shard_file)

                if modal_volume and modal_sync_every > 0 and len(pending_sync) >= modal_sync_every:
                    uploaded = sync_files_to_modal_volume(pending_sync, modal_volume, modal_remote_dir)
                    print(
                        f"[V5 Collect] Synced {uploaded}/{len(pending_sync)} shards to modal://{modal_volume}{modal_remote_dir}",
                        flush=True,
                    )
                    pending_sync.clear()

            if (ep + 1) % 5 == 0 or ep + 1 == e_idx:
                if commit_fn is not None:
                    commit_fn()
                print(
                    f"[V5 Collect] ep={ep + 1}/{e_idx} town={town} weather={w_name} total_frames={total_frames}",
                    flush=True,
                )
            ep += 1
    finally:
        try:
            env.close()
        except Exception:
            pass
        if srv is not None:
            srv.__exit__(None, None, None)
        if commit_fn is not None:
            try:
                commit_fn()
            except Exception:
                pass
        if modal_volume and pending_sync:
            uploaded = sync_files_to_modal_volume(pending_sync, modal_volume, modal_remote_dir)
            print(
                f"[V5 Collect] Flushed {uploaded}/{len(pending_sync)} remaining shards to modal://{modal_volume}{modal_remote_dir}",
                flush=True,
            )
            pending_sync.clear()

    summary = {
        "dataset_dir": str(out_root),
        "towns": towns,
        "num_shards": num_shards,
        "total_frames": total_frames,
    }
    summary_file = out_root / "v5_collect_summary.json"
    summary_file.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    if modal_volume:
        sync_files_to_modal_volume([summary_file], modal_volume, modal_remote_dir)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect Unified FSD-v15 UE 5.8 Dataset (6-Cam + Drone-Cam + VLA)")
    parser.add_argument("--config", default="configs/collect_v5_ue58.yaml")
    parser.add_argument("--output-dir", default="")
    parser.add_argument("--episodes", type=int, default=0)
    parser.add_argument("--steps-per-ep", type=int, default=0)
    parser.add_argument("--ep-start", type=int, default=0)
    parser.add_argument("--ep-end", type=int, default=-1)
    parser.add_argument("--port", type=int, default=2000)
    parser.add_argument("--spawn-server", action="store_true")
    parser.add_argument("--modal-volume", default="")
    parser.add_argument("--modal-remote-dir", default="/ue58_v5_dataset")
    parser.add_argument("--modal-sync-every", type=int, default=10)
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as fp:
        cfg = yaml.safe_load(fp)

    out_dir = args.output_dir or cfg["dataset_dir"]
    episodes = args.episodes if args.episodes > 0 else int(cfg["total_episodes"])
    steps_per_ep = args.steps_per_ep if args.steps_per_ep > 0 else int(cfg["steps_per_ep"])
    ep_end = None if args.ep_end < 0 else args.ep_end

    res = collect_v5_unified_dataset(
        output_dir=out_dir,
        total_episodes=episodes,
        steps_per_ep=steps_per_ep,
        port=args.port,
        config_path=args.config,
        ep_start=args.ep_start,
        ep_end=ep_end,
        modal_volume=args.modal_volume,
        modal_remote_dir=args.modal_remote_dir,
        modal_sync_every=args.modal_sync_every,
        spawn_server=args.spawn_server,
    )
    print("V5 COLLECT COMPLETE:", res, flush=True)


if __name__ == "__main__":
    main()

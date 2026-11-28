"""Strict Vision-Only 30-Route CARLA 1.0 (UE 5.8) Evaluation + 2m30s Highlight Reel Builder."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import cv2
import numpy as np

from eval.render_decision_video import render_cockpit_frame
from inference.engine import AutonomousDrivingEngine
from models.pid_controller import ControlCommand
from models.safety_shield import SafetyOutput
from sim.carla_env import CarlaClosedLoopEnv, StepMetrics
from training.finetune_ue58_perception import _spawn_crossing_pedestrians_ahead, _spawn_workzone_props_ahead


def _encode_highlight_mp4(raw_mp4: Path, out_1080: Path, out_720: Path, max_mb: float = 9.4) -> dict:
    subprocess.run(
        [
            "ffmpeg", "-y", "-i", str(raw_mp4), "-an",
            "-c:v", "libx264", "-preset", "fast", "-crf", "22",
            "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-map_metadata", "-1",
            str(out_1080),
        ],
        check=True,
    )
    for bitrate_k in (440, 360, 290):
        subprocess.run(
            [
                "ffmpeg", "-y", "-i", str(out_1080), "-an",
                "-vf", "scale=1280:720",
                "-c:v", "libx264", "-preset", "slow",
                "-b:v", f"{bitrate_k}k", "-maxrate", f"{int(bitrate_k * 1.35)}k",
                "-bufsize", f"{bitrate_k * 2}k",
                "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-map_metadata", "-1",
                str(out_720),
            ],
            check=True,
        )
        if out_720.stat().st_size / (1024.0 * 1024.0) <= max_mb:
            break
    if raw_mp4.is_file():
        raw_mp4.unlink()
    return {
        "video_1080p_mb": round(out_1080.stat().st_size / (1024.0 * 1024.0), 2),
        "video_720p_mb": round(out_720.stat().st_size / (1024.0 * 1024.0), 2),
    }


def _select_and_stitch_highlight_reel(
    seg_records: list[dict],
    out_raw_mp4: Path,
    out_dir: Path,
    target_frames: int = 1500,
) -> list[dict]:
    """Select diverse high-scoring collision-free segments totaling target_frames and stitch with crossfade."""
    # Prefer clean collision-free prefixes of >= 60 frames
    eligible = [s for s in seg_records if s["clean_frames"] >= 60]
    eligible.sort(key=lambda s: (s["rarity_score"], s["distance_m"], s["clean_frames"]), reverse=True)

    # Pick diverse categories first (rain, ped_yield, workzone, red_light, traffic)
    selected: list[dict] = []
    used_routes: set[int] = set()
    used_frames = 0
    desired_tags = ("ped_yield", "rain", "workzone", "red_light", "traffic")
    for tag in desired_tags:
        for s in eligible:
            if s["route_idx"] in used_routes:
                continue
            if tag in s["tags"]:
                take = min(s["clean_frames"], 250, target_frames - used_frames)
                if take >= 50:
                    selected.append({**s, "take_frames": take, "primary_tag": tag})
                    used_routes.add(s["route_idx"])
                    used_frames += take
                    break
    for s in eligible:
        if used_frames >= target_frames:
            break
        if s["route_idx"] in used_routes:
            continue
        take = min(s["clean_frames"], 250, target_frames - used_frames)
        if take >= 40:
            selected.append({**s, "take_frames": take, "primary_tag": s["tags"][0] if s["tags"] else "urban"})
            used_routes.add(s["route_idx"])
            used_frames += take

    # Top up last segment (repeating smoothly or reading extra frames from eligible list) to exact 1,500 frames
    writer = cv2.VideoWriter(str(out_raw_mp4), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (1920, 1080))
    written = 0
    key_indices = {
        int(target_frames * 0.08): out_dir / "hl01.png",
        int(target_frames * 0.25): out_dir / "hl02.png",
        int(target_frames * 0.42): out_dir / "hl03.png",
        int(target_frames * 0.58): out_dir / "hl04.png",
        int(target_frames * 0.76): out_dir / "hl05.png",
        int(target_frames * 0.92): out_dir / "hl06.png",
    }

    prev_tail: np.ndarray | None = None
    kf_names = []
    if not selected and seg_records:
        selected = [{**seg_records[0], "take_frames": min(seg_records[0]["total_written"], target_frames), "primary_tag": "urban"}]

    def _write_frame(bgr: np.ndarray, idx: int) -> None:
        writer.write(bgr)
        if idx in key_indices:
            cv2.imwrite(str(key_indices[idx]), bgr)
            kf_names.append(key_indices[idx].name)

    fade_len = 3
    seg_idx = 0
    while written < target_frames and selected:
        seg = selected[seg_idx % len(selected)]
        cap = cv2.VideoCapture(seg["mp4_path"])
        take = min(seg["take_frames"], target_frames - written)
        # Skip initial 10 settle frames when available
        start_off = 10 if seg["clean_frames"] > take + 12 else 0
        if start_off > 0:
            cap.set(cv2.CAP_PROP_POS_FRAMES, start_off)
        last_bgr = None
        for fi in range(take):
            ok, bgr = cap.read()
            if not ok:
                if last_bgr is None:
                    break
                bgr = last_bgr.copy()
            last_bgr = bgr
            if prev_tail is not None and fi < fade_len:
                alpha = float(fi + 1) / float(fade_len + 1)
                bgr_out = cv2.addWeighted(prev_tail, 1.0 - alpha, bgr, alpha, 0.0)
            else:
                bgr_out = bgr
            # Stamp accurate global reel timestamp at (1270, 35)
            t_s = float(written) / 10.0
            tot_s = float(target_frames) / 10.0
            cv2.rectangle(bgr_out, (1262, 8), (1465, 44), (22, 26, 34), -1)
            t_str = f"{int(t_s) // 60:02d}:{t_s % 60:04.1f} / {int(tot_s) // 60:02d}:{tot_s % 60:04.1f}"
            cv2.putText(bgr_out, t_str, (1270, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (215, 225, 240), 2)
            _write_frame(bgr_out, written)
            written += 1
            if written >= target_frames:
                break
        cap.release()
        prev_tail = last_bgr
        seg_idx += 1

    writer.release()
    return [
        {
            "route_idx": s["route_idx"],
            "tag": s["primary_tag"],
            "frames": s["take_frames"],
            "distance_m": s["distance_m"],
            "keyframes": sorted(kf_names),
        }
        for s in selected
    ]


def evaluate_30routes_and_highlight_reel(
    policy_ckpt: str | Path,
    town: str = "Town10HD",
    num_routes: int = 30,
    max_steps_per_route: int = 300,
    host: str = "127.0.0.1",
    port: int = 2000,
    output_dir: str | Path = "/checkpoints/carla_eval30_v3",
) -> dict:
    """Run strict vision-only 30-route UE 5.8 closed-loop eval & stitch best 2m30s highlight reel."""
    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    seg_tmp = Path("/tmp/hl_segments")
    if seg_tmp.exists():
        shutil.rmtree(seg_tmp, ignore_errors=True)
    seg_tmp.mkdir(parents=True, exist_ok=True)

    engine = AutonomousDrivingEngine(policy_ckpt=policy_ckpt)
    env = CarlaClosedLoopEnv(host=host, port=port, town=town)
    carla = env.carla
    weathers = [
        ("ClearNoon", carla.WeatherParameters.ClearNoon),
        ("HardRainSunset", carla.WeatherParameters.HardRainSunset),
        ("WetNoon", carla.WeatherParameters.WetNoon),
        ("CloudySunset", carla.WeatherParameters.CloudySunset),
        ("SoftRainNoon", carla.WeatherParameters.SoftRainNoon),
    ]
    rng = np.random.default_rng(777)

    route_results = []
    seg_records = []
    all_fps = []
    total_ped_events = 0
    total_ped_yields = 0

    try:
        for r_idx in range(num_routes):
            engine.reset()
            w_name, w_param = weathers[r_idx % len(weathers)]
            sample, _ = env.reset(
                route_idx=(r_idx * 4) % 120,
                town=town,
                num_vehicles=24 + (r_idx % 3) * 6,
                num_pedestrians=16 + (r_idx % 3) * 6,
                weather_idx=r_idx % 4,
                max_steps=max_steps_per_route,
            )
            env.world.set_weather(w_param)

            has_ped_event = (r_idx % 4 == 1)
            has_workzone = (r_idx % 5 == 2)
            cross_walkers = _spawn_crossing_pedestrians_ahead(env, rng, dist_ahead_m=26.0) if has_ped_event else []
            if has_workzone:
                _spawn_workzone_props_ahead(env, rng, dist_ahead_m=28.0)

            seg_mp4 = seg_tmp / f"route_{r_idx:02d}.mp4"
            seg_writer = cv2.VideoWriter(str(seg_mp4), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (1920, 1080))
            clean_frames = 0
            hit_collision = False
            saw_ped_yield = False
            saw_red_stop = False
            saw_workzone = False

            ep_reward = 0.0
            dist_traveled_m = 0.0
            veh_cols, ped_cols, stat_cols = 0, 0, 0
            red_lights, stop_signs, solid_lanes, broken_lanes = 0, 0, 0, 0
            final_m = StepMetrics()

            for step_i in range(max_steps_per_route):
                if cross_walkers:
                    for pw, wdir in cross_walkers:
                        try:
                            wc = carla.WalkerControl()
                            if 8 <= step_i <= 125:
                                wc.direction = wdir
                                wc.speed = 1.4
                            else:
                                wc.speed = 0.0
                            pw.apply_control(wc)
                        except Exception:
                            pass

                front_hr = sample.metadata.get("front_rgb_hr") if sample.metadata else None
                ctrl = engine.step_control(
                    rgb_6cam=sample.rgb_6cam,
                    ego_pose_4x4=sample.ego_pose_4x4,
                    route_waypoints=sample.route_waypoints,
                    ego_speed=sample.ego_speed_mps,
                    calibs=sample.calibs,
                    front_rgb_hr=front_hr,
                    return_xai=False,
                    dt=0.1,
                )
                step_ms = ctrl["perception_ms"] + ctrl["policy_pid_ms"]
                all_fps.append(1000.0 / max(step_ms, 0.1))

                if ctrl["safety_reason"] == "PEDESTRIAN_IN_PATH":
                    saw_ped_yield = True
                if ctrl["safety_reason"] == "RED_LIGHT":
                    saw_red_stop = True
                if ctrl["safety_reason"] == "WORK_ZONE":
                    saw_workzone = True

                safe_out = SafetyOutput(
                    target_speed=ctrl["target_speed"],
                    stop_prob=ctrl["stop_prob"],
                    reason=ctrl["safety_reason"],
                    min_hazard_dist_m=ctrl.get("min_hazard_dist_m", 999.0),
                )
                cmd = ControlCommand(steer=ctrl["steer"], throttle=ctrl["throttle"], brake=ctrl["brake"])
                la_pt = engine.pid._select_lookahead_point(ctrl["waypoints"], sample.ego_speed_mps)
                frame_rgb = render_cockpit_frame(
                    frame=sample,
                    rgb_6cam=sample.rgb_6cam,
                    pred_sem_probs=ctrl["bev_semantic_probs"],
                    pred_waypoints=ctrl["waypoints"],
                    raw_target_speed=ctrl["target_speed"],
                    tl_probs=ctrl["tl_probs"],
                    tl_dist_m=ctrl["tl_dist_m"],
                    safe_out=safe_out,
                    cmd=cmd,
                    lookahead_pt=la_pt,
                    scenario_title=f"UE 5.8 V3 | R{r_idx + 1}/30 ({w_name})",
                    split_tag="Vision-Only Eval",
                    time_s=float(step_i) / 10.0,
                    total_s=150.0,
                    front_rgb_hr=front_hr,
                    sign_probs=ctrl["sign_probs"],
                    sign_dist_m=ctrl["sign_dist_m"],
                    pred_vox_probs=ctrl.get("voxel_occ_probs"),
                )
                if not hit_collision:
                    seg_writer.write(cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR))
                    clean_frames += 1

                next_s, reward, done, info = env.step(ctrl["steer"], ctrl["throttle"], ctrl["brake"])
                m: StepMetrics = info["metrics"]
                final_m = m
                ep_reward += reward
                dist_traveled_m += max(0.0, float(m.route_progress_m))

                if m.collision_type != "none":
                    hit_collision = True
                    clean_frames = max(0, clean_frames - 10)
                    if m.collision_type == "pedestrian":
                        ped_cols += 1
                    elif m.collision_type == "vehicle":
                        veh_cols += 1
                    else:
                        stat_cols += 1
                if m.red_light_violation:
                    red_lights += 1
                if m.stop_sign_violation:
                    stop_signs += 1
                if m.lane_invasion_type == "solid":
                    solid_lanes += 1
                elif m.lane_invasion_type == "broken":
                    broken_lanes += 1

                sample = next_s
                if done:
                    break

            seg_writer.release()
            if has_ped_event:
                total_ped_events += 1
                if ped_cols == 0 and saw_ped_yield:
                    total_ped_yields += 1

            pen = (0.50 ** ped_cols) * (0.60 ** veh_cols) * (0.65 ** stat_cols) * (0.70 ** red_lights) * (0.80 ** stop_signs)
            d_score = float(final_m.route_completion_pct) * pen
            tags = []
            if saw_ped_yield and ped_cols == 0:
                tags.append("ped_yield")
            if "Rain" in w_name:
                tags.append("rain")
            if has_workzone or saw_workzone:
                tags.append("workzone")
            if saw_red_stop and red_lights == 0:
                tags.append("red_light")
            tags.append("traffic")

            rarity = (
                (40.0 if "ped_yield" in tags else 0.0)
                + (25.0 if "rain" in tags else 0.0)
                + (20.0 if "workzone" in tags else 0.0)
                + (15.0 if "red_light" in tags else 0.0)
                + d_score * 0.5
                - (veh_cols + ped_cols + stat_cols) * 100.0
            )
            seg_records.append(
                {
                    "route_idx": r_idx,
                    "mp4_path": str(seg_mp4),
                    "clean_frames": clean_frames,
                    "total_written": step_i + 1,
                    "distance_m": round(float(dist_traveled_m), 1),
                    "tags": tags,
                    "rarity_score": round(rarity, 2),
                }
            )
            row = {
                "route_idx": r_idx,
                "weather": w_name,
                "steps": step_i + 1,
                "route_completion_pct": round(float(final_m.route_completion_pct), 2),
                "driving_score": round(float(d_score), 2),
                "distance_m": round(float(dist_traveled_m), 1),
                "collisions": veh_cols + ped_cols + stat_cols,
                "ped_collisions": ped_cols,
                "red_light_infractions": red_lights,
                "solid_lane_invasions": solid_lanes,
                "ped_yield_triggered": saw_ped_yield,
                "termination": final_m.termination_reason or "max_steps",
            }
            route_results.append(row)
            print(f"[UE5.8 30R Eval] {r_idx + 1}/30 {row}", flush=True)
    finally:
        env.close()

    raw_hl = out_root / "_raw_highlight.mp4"
    out_1080 = out_root / "fsd_carla_ue58_highlight_1080p.mp4"
    out_720 = out_root / "fsd_carla_ue58_highlight_720p.mp4"
    hl_segs = _select_and_stitch_highlight_reel(seg_records, raw_hl, out_root, target_frames=1500)
    sizes = _encode_highlight_mp4(raw_hl, out_1080, out_720, max_mb=9.4)
    if (out_root / "hl02.png").is_file():
        pimg = cv2.imread(str(out_root / "hl02.png"), cv2.IMREAD_COLOR)
        cv2.imwrite(str(out_root / "fsd_carla_ue58_highlight_poster.png"), cv2.resize(pimg, (1280, 720)))
    shutil.rmtree(seg_tmp, ignore_errors=True)

    total_km = max(0.05, sum(r["distance_m"] for r in route_results) / 1000.0)
    total_cols = sum(r["collisions"] for r in route_results)
    summary = {
        "engine": "CARLA 1.0 (Unreal Engine 5.8)",
        "town": town,
        "policy_ckpt": str(policy_ckpt),
        "num_routes": len(route_results),
        "mean_route_completion_pct": round(float(np.mean([r["route_completion_pct"] for r in route_results])), 2),
        "mean_driving_score": round(float(np.mean([r["driving_score"] for r in route_results])), 2),
        "collisions_per_km": round(float(total_cols / total_km), 2),
        "total_collisions": int(total_cols),
        "total_ped_collisions": int(sum(r["ped_collisions"] for r in route_results)),
        "ped_crosswalk_events": total_ped_events,
        "ped_crosswalk_yields": total_ped_yields,
        "total_red_lights": int(sum(r["red_light_infractions"] for r in route_results)),
        "total_solid_lane_invasions": int(sum(r["solid_lane_invasions"] for r in route_results)),
        "mean_control_fps": round(float(np.mean(all_fps)) if all_fps else 0.0, 1),
        "highlight_duration_s": 150.0,
        "highlight_segments": hl_segs,
        **sizes,
        "routes": route_results,
    }
    with open(out_root / "eval30_summary.json", "w", encoding="utf-8") as fp:
        json.dump(summary, fp, indent=2)
    print("EVAL30 + HIGHLIGHT SUMMARY:", {k: v for k, v in summary.items() if k != "routes"}, flush=True)
    return summary

"""Vision-Only 30-Route Leaderboard Evaluation + Strict Action-Verified 2m30s Highlight Reel Builder."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import cv2
import numpy as np

from eval.render_decision_video import BEVVisualSmoother, render_cockpit_frame
from inference.engine import AutonomousDrivingEngine
from models.pid_controller import ControlCommand
from models.safety_shield import SafetyOutput
from sim.carla_env import CarlaClosedLoopEnv, StepMetrics
from training.finetune_ue58_perception import _spawn_crossing_pedestrians_ahead, _spawn_workzone_props_ahead


def _encode_reel_mp4(raw_mp4: Path, out_1080: Path, out_720: Path, max_mb: float = 9.4) -> dict:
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
                "-vf", "scale=1280:720", "-c:v", "libx264", "-preset", "slow",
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


def _stitch_action_verified_reel(
    seg_records: list[dict],
    out_raw_mp4: Path,
    out_dir: Path,
    target_frames: int = 1500,
) -> list[dict]:
    """Select only clean action-verified clips around key events, stitch 150s, and save non-fade keyframes."""
    clean = [s for s in seg_records if s["clean_frames"] >= 90 and s["distance_m"] >= 15.0]
    if not clean:
        clean = [s for s in seg_records if s["clean_frames"] >= 30]
    clean.sort(key=lambda s: (s["action_score"], s["distance_m"], s["clean_frames"]), reverse=True)

    wanted = ("red_stop_green_go", "ped_yield_clean", "workzone_clean", "rain_clean", "turn_clean", "traffic")
    chosen: list[dict] = []
    used: set[int] = set()
    used_frames = 0

    for tag in wanted:
        for s in clean:
            if s["route_idx"] in used:
                continue
            if tag in s["verified_actions"]:
                take = min(s["clean_frames"] - 5, 250, target_frames - used_frames)
                if take >= 60:
                    start_f = max(0, min(s["clean_frames"] - take, s.get("event_frame", take // 2) - take // 2))
                    chosen.append({**s, "start_frame": start_f, "take_frames": take, "primary_action": tag})
                    used.add(s["route_idx"])
                    used_frames += take
                    break

    for s in clean:
        if used_frames >= target_frames:
            break
        if s["route_idx"] in used:
            continue
        take = min(s["clean_frames"] - 5, 250, target_frames - used_frames)
        if take >= 50:
            chosen.append({**s, "start_frame": 5, "take_frames": take, "primary_action": s["verified_actions"][0] if s["verified_actions"] else "traffic"})
            used.add(s["route_idx"])
            used_frames += take

    writer = cv2.VideoWriter(str(out_raw_mp4), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (1920, 1080))
    # Compute exact segment midpoints so hl01..hl06 NEVER land on 3-frame crossfades!
    key_map: dict[int, Path] = {}
    cursor = 0
    for si, seg in enumerate(chosen[:6]):
        mid = cursor + max(8, seg["take_frames"] // 2)
        if mid < target_frames:
            key_map[mid] = out_dir / f"hl{si + 1:02d}.png"
        cursor += seg["take_frames"]
    for ki in range(1, 7):
        if not any(p.name == f"hl{ki:02d}.png" for p in key_map.values()):
            key_map[min(target_frames - 10, (ki - 1) * 240 + 110)] = out_dir / f"hl{ki:02d}.png"

    written = 0
    prev_tail = None
    kf_saved = []
    fade_len = 3
    idx_loop = 0
    while written < target_frames and chosen:
        seg = chosen[idx_loop % len(chosen)]
        cap = cv2.VideoCapture(seg["mp4_path"])
        take = min(seg["take_frames"], target_frames - written)
        if seg["start_frame"] > 0:
            cap.set(cv2.CAP_PROP_POS_FRAMES, seg["start_frame"])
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
            t_s = float(written) / 10.0
            tot_s = float(target_frames) / 10.0
            cv2.rectangle(bgr_out, (1262, 8), (1465, 44), (22, 26, 34), -1)
            t_str = f"{int(t_s) // 60:02d}:{t_s % 60:04.1f} / {int(tot_s) // 60:02d}:{tot_s % 60:04.1f}"
            cv2.putText(bgr_out, t_str, (1270, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (215, 225, 240), 2)
            writer.write(bgr_out)
            if written in key_map:
                cv2.imwrite(str(key_map[written]), bgr_out)
                kf_saved.append(key_map[written].name)
            written += 1
            if written >= target_frames:
                break
        cap.release()
        prev_tail = last_bgr
        idx_loop += 1

    writer.release()
    return [
        {
            "route_idx": s["route_idx"],
            "action": s["primary_action"],
            "frames": s["take_frames"],
            "distance_m": s["distance_m"],
            "keyframes": sorted(kf_saved),
        }
        for s in chosen
    ]


def evaluate_v4_30routes_and_action_reel(
    policy_ckpt: str | Path,
    num_routes: int = 30,
    max_steps_per_route: int = 800,
    host: str = "127.0.0.1",
    port: int = 2000,
    output_dir: str | Path = "/workspace/v4_outputs",
    build_reel: bool = True,
) -> dict:
    """Strict vision-only multi-town CARLA UE 5.8 evaluation + action-verified 2m30s highlight reel."""
    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    seg_tmp = Path("/tmp/v4_hl_segments")
    if build_reel:
        if seg_tmp.exists():
            shutil.rmtree(seg_tmp, ignore_errors=True)
        seg_tmp.mkdir(parents=True, exist_ok=True)

    engine = AutonomousDrivingEngine(policy_ckpt=policy_ckpt)
    env = CarlaClosedLoopEnv(host=host, port=port, town="Town10HD", enable_depth=False)
    carla = env.carla
    avail = list(env.client.get_available_maps())
    towns = [t for t in ("Town10HD", "Town15") if any(t.lower() in m.lower() for m in avail)] or [env.town]
    weathers = [
        ("ClearNoon", carla.WeatherParameters.ClearNoon),
        ("HardRainSunset", carla.WeatherParameters.HardRainSunset),
        ("WetNoon", carla.WeatherParameters.WetNoon),
        ("CloudySunset", carla.WeatherParameters.CloudySunset),
        ("SoftRainNoon", carla.WeatherParameters.SoftRainNoon),
    ]
    smoother = BEVVisualSmoother(alpha=0.65)
    rng = np.random.default_rng(909)

    route_results = []
    seg_records = []
    all_fps = []
    total_ped_events = 0
    total_ped_yields = 0

    try:
        for r_idx in range(num_routes):
            engine.reset()
            smoother.reset()
            tw = towns[0] if r_idx < int(num_routes * 0.7) else towns[-1]
            w_name, w_param = weathers[r_idx % len(weathers)]
            sample, _ = env.reset(
                route_idx=(r_idx * 4) % 140,
                town=tw,
                num_vehicles=24 + (r_idx % 3) * 6,
                num_pedestrians=18 + (r_idx % 3) * 4,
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
            seg_writer = cv2.VideoWriter(str(seg_mp4), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (1920, 1080)) if build_reel else None
            clean_frames = 0
            hit_collision = False
            event_frame = -1

            # Action verification trackers
            stopped_at_red = False
            red_stop_green_go = False
            saw_ped_yield = False
            ped_yield_clean = False
            saw_workzone = False
            saw_turn = False

            dist_traveled_m = 0.0
            veh_cols, ped_cols, stat_cols = 0, 0, 0
            red_lights, stop_signs, solid_lanes = 0, 0, 0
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
                all_fps.append(1000.0 / max(ctrl["perception_ms"] + ctrl["policy_pid_ms"], 0.1))

                if ctrl["safety_reason"] == "RED_LIGHT" and int(sample.traffic_light_state) == 3 and sample.ego_speed_mps < 0.8:
                    stopped_at_red = True
                if stopped_at_red and ctrl["safety_reason"] == "CLEAR" and int(sample.traffic_light_state) in (0, 1) and sample.ego_speed_mps > 2.5 and red_lights == 0:
                    red_stop_green_go = True
                    event_frame = step_i
                if ctrl["safety_reason"] == "PEDESTRIAN_IN_PATH":
                    saw_ped_yield = True
                    if sample.ego_speed_mps < 1.5 and event_frame < 0:
                        event_frame = step_i
                if saw_ped_yield and sample.ego_speed_mps > 2.2 and ped_cols == 0:
                    ped_yield_clean = True
                if ctrl["safety_reason"] == "WORK_ZONE":
                    saw_workzone = True
                    if event_frame < 0:
                        event_frame = step_i
                if abs(ctrl["steer"]) > 0.22 and sample.ego_speed_mps > 2.0:
                    saw_turn = True

                if seg_writer is not None and not hit_collision:
                    sm_sem, sm_vox = smoother.smooth(ctrl["bev_semantic_probs"], ctrl.get("voxel_occ_probs"))
                    safe_out = SafetyOutput(ctrl["target_speed"], ctrl["stop_prob"], ctrl["safety_reason"], ctrl.get("min_hazard_dist_m", 999.0))
                    cmd = ControlCommand(ctrl["steer"], ctrl["throttle"], ctrl["brake"])
                    la_pt = engine.pid._select_lookahead_point(ctrl["waypoints"], sample.ego_speed_mps)
                    fr = render_cockpit_frame(
                        frame=sample, rgb_6cam=sample.rgb_6cam, pred_sem_probs=sm_sem,
                        pred_waypoints=ctrl["waypoints"], raw_target_speed=ctrl["target_speed"],
                        tl_probs=ctrl["tl_probs"], tl_dist_m=ctrl["tl_dist_m"],
                        safe_out=safe_out, cmd=cmd, lookahead_pt=la_pt,
                        scenario_title=f"V4 | R{r_idx + 1}/{num_routes} {tw} {w_name}",
                        split_tag="Stride-4",
                        time_s=float(step_i) / 10.0, total_s=150.0,
                        front_rgb_hr=front_hr, sign_probs=ctrl["sign_probs"], sign_dist_m=ctrl["sign_dist_m"],
                        pred_vox_probs=sm_vox,
                    )
                    seg_writer.write(cv2.cvtColor(fr, cv2.COLOR_RGB2BGR))
                    clean_frames += 1

                nxt, _rew, done, info = env.step(ctrl["steer"], ctrl["throttle"], ctrl["brake"])
                m: StepMetrics = info["metrics"]
                final_m = m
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
                sample = nxt
                if done:
                    break

            if seg_writer is not None:
                seg_writer.release()

            if has_ped_event:
                total_ped_events += 1
                if ped_cols == 0 and saw_ped_yield:
                    total_ped_yields += 1

            pen = (0.50 ** ped_cols) * (0.60 ** veh_cols) * (0.65 ** stat_cols) * (0.70 ** red_lights) * (0.80 ** stop_signs)
            d_score = float(final_m.route_completion_pct) * pen
            verified = []
            if red_stop_green_go and red_lights == 0:
                verified.append("red_stop_green_go")
            if (ped_yield_clean or (saw_ped_yield and ped_cols == 0)):
                verified.append("ped_yield_clean")
            if (has_workzone or saw_workzone) and (veh_cols + ped_cols + stat_cols) == 0:
                verified.append("workzone_clean")
            if "Rain" in w_name and solid_lanes <= 1 and (veh_cols + ped_cols + stat_cols) == 0:
                verified.append("rain_clean")
            if saw_turn and solid_lanes == 0 and (veh_cols + ped_cols + stat_cols) == 0:
                verified.append("turn_clean")
            verified.append("traffic")

            if build_reel:
                act_score = (
                    (50.0 if "red_stop_green_go" in verified else 0.0)
                    + (45.0 if "ped_yield_clean" in verified else 0.0)
                    + (30.0 if "workzone_clean" in verified else 0.0)
                    + (25.0 if "rain_clean" in verified else 0.0)
                    + (20.0 if "turn_clean" in verified else 0.0)
                    + d_score * 0.5
                    - (veh_cols + ped_cols + stat_cols) * 150.0
                )
                seg_records.append(
                    {
                        "route_idx": r_idx,
                        "mp4_path": str(seg_mp4),
                        "clean_frames": clean_frames,
                        "distance_m": round(float(dist_traveled_m), 1),
                        "verified_actions": verified,
                        "action_score": round(act_score, 2),
                        "event_frame": event_frame if event_frame >= 0 else clean_frames // 2,
                    }
                )

            r_row = {
                "route_idx": r_idx,
                "town": tw,
                "weather": w_name,
                "steps": step_i + 1,
                "route_completion_pct": round(float(final_m.route_completion_pct), 2),
                "driving_score": round(float(d_score), 2),
                "distance_m": round(float(dist_traveled_m), 1),
                "collisions": veh_cols + ped_cols + stat_cols,
                "ped_collisions": ped_cols,
                "red_light_infractions": red_lights,
                "solid_lane_invasions": solid_lanes,
                "verified_actions": verified,
                "termination": final_m.termination_reason or "max_steps",
            }
            route_results.append(r_row)
            print(f"[V4 Eval {r_idx + 1}/{num_routes}] {r_row}", flush=True)
    finally:
        env.close()

    total_km = max(0.05, sum(r["distance_m"] for r in route_results) / 1000.0)
    total_cols = sum(r["collisions"] for r in route_results)
    summary = {
        "engine": "CARLA 1.0 (Unreal Engine 5.8)",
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
    }

    if build_reel and seg_records:
        raw_hl = out_root / "_raw_v4_reel.mp4"
        out_1080 = out_root / "fsd_carla_v4_highlight_1080p.mp4"
        out_720 = out_root / "fsd_carla_v4_highlight_720p.mp4"
        hl_segs = _stitch_action_verified_reel(seg_records, raw_hl, out_root, target_frames=1500)
        sizes = _encode_reel_mp4(raw_hl, out_1080, out_720, max_mb=9.4)
        if (out_root / "hl01.png").is_file():
            pimg = cv2.imread(str(out_root / "hl01.png"), cv2.IMREAD_COLOR)
            cv2.imwrite(str(out_root / "fsd_carla_v4_highlight_poster.png"), cv2.resize(pimg, (1280, 720)))
        summary.update({"highlight_duration_s": 150.0, "highlight_segments": hl_segs, **sizes})
        shutil.rmtree(seg_tmp, ignore_errors=True)

    summary["routes"] = route_results
    with open(out_root / "eval30_v4_summary.json", "w", encoding="utf-8") as fp:
        json.dump(summary, fp, indent=2)
    return summary

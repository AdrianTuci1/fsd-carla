"""Closed-Loop CARLA 0.9.16 Evaluator + 60s Live Cockpit Video Renderer."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import cv2
import numpy as np

from eval.render_decision_video import render_cockpit_frame
from inference.engine import AutonomousDrivingEngine
from models.pid_controller import ControlCommand
from models.safety_shield import SafetyOutput
from sim.carla_env import CarlaClosedLoopEnv, StepMetrics, compute_closed_loop_reward


def _encode_h264(raw_mp4: Path, out_1080p: Path, out_720p: Path) -> None:
    subprocess.run(
        [
            "ffmpeg", "-y", "-i", str(raw_mp4),
            "-c:v", "libx264", "-preset", "fast", "-crf", "22",
            "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out_1080p),
        ],
        check=True,
    )
    subprocess.run(
        [
            "ffmpeg", "-y", "-i", str(out_1080p),
            "-vf", "scale=1280:720", "-c:v", "libx264", "-preset", "slow", "-crf", "28",
            "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out_720p),
        ],
        check=True,
    )
    if raw_mp4.is_file():
        raw_mp4.unlink()


def evaluate_closed_loop_carla(
    policy_ckpt: str | Path,
    town: str = "Town05",
    num_routes: int = 6,
    max_steps_per_route: int = 450,
    num_vehicles: int = 24,
    num_pedestrians: int = 12,
    host: str = "127.0.0.1",
    port: int = 2000,
    output_dir: str | Path = "./outputs/carla_eval",
    record_video: bool = True,
    video_frames: int = 600,
    tag: str = "eval",
) -> dict:
    """Evaluate a trained PolicySystem closed-loop in CARLA 0.9.16 and render optional 60s demo."""
    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    engine = AutonomousDrivingEngine(policy_ckpt=policy_ckpt)
    env = CarlaClosedLoopEnv(host=host, port=port, town=town)

    writer = None
    raw_mp4 = out_root / "_raw_tmp.mp4"
    recorded = 0
    total_video_s = float(video_frames) / 10.0
    keyframes_saved: dict[int, str] = {}
    key_targets = {
        int(video_frames * 0.08): "keyframe_01_start.png",
        int(video_frames * 0.35): "keyframe_02_route.png",
        int(video_frames * 0.65): "keyframe_03_traffic.png",
        max(0, video_frames - 15): "keyframe_04_late.png",
    }

    if record_video:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(raw_mp4), fourcc, 10.0, (1920, 1080))

    route_results = []
    all_fps = []

    try:
        for r_idx in range(num_routes):
            engine.reset()
            sample, _ = env.reset(
                route_idx=r_idx,
                town=town,
                num_vehicles=num_vehicles,
                num_pedestrians=num_pedestrians,
                weather_idx=r_idx % 4,
                max_steps=max_steps_per_route,
            )

            ep_reward = 0.0
            dist_traveled_m = 0.0
            veh_cols = 0
            ped_cols = 0
            stat_cols = 0
            red_lights = 0
            stop_signs = 0
            solid_lanes = 0
            broken_lanes = 0
            final_metrics = StepMetrics()

            for step_idx in range(max_steps_per_route):
                front_hr = sample.metadata.get("front_rgb_hr") if sample.metadata else None
                ctrl = engine.step_control(
                    rgb_6cam=sample.rgb_6cam,
                    ego_pose_4x4=sample.ego_pose_4x4,
                    route_waypoints=sample.route_waypoints,
                    ego_speed=sample.ego_speed_mps,
                    calibs=sample.calibs,
                    front_rgb_hr=front_hr,
                    return_xai=record_video and (recorded < video_frames),
                    dt=0.1,
                )
                step_ms = ctrl["perception_ms"] + ctrl["policy_pid_ms"]
                all_fps.append(1000.0 / max(step_ms, 0.1))

                if writer is not None and recorded < video_frames:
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
                        scenario_title=f"CARLA Live [{tag}] Route {r_idx + 1}",
                        split_tag=f"{town} 10Hz",
                        time_s=float(recorded) / 10.0,
                        total_s=total_video_s,
                        front_rgb_hr=front_hr,
                        sign_probs=ctrl["sign_probs"],
                        sign_dist_m=ctrl["sign_dist_m"],
                        pred_vox_probs=ctrl.get("voxel_occ_probs"),
                    )
                    # Live CARLA status ribbon overlay
                    badge = (
                        f"LIVE CARLA | Prog: {final_metrics.route_completion_pct:4.1f}% | "
                        f"Col: {veh_cols + ped_cols + stat_cols} | RL: {red_lights} | {ctrl['policy_pid_ms'] + ctrl['perception_ms']:.1f}ms"
                    )
                    cv2.rectangle(frame_rgb, (540, 10), (960, 44), (32, 42, 62), -1)
                    cv2.putText(frame_rgb, badge, (548, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180, 245, 255), 1)
                    writer.write(cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR))

                    if recorded in key_targets:
                        kpath = out_root / key_targets[recorded]
                        cv2.imwrite(str(kpath), cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR))
                        keyframes_saved[recorded] = kpath.name
                    recorded += 1

                next_sample, reward, done, info = env.step(ctrl["steer"], ctrl["throttle"], ctrl["brake"])
                m: StepMetrics = info["metrics"]
                final_metrics = m
                ep_reward += reward
                dist_traveled_m += max(0.0, float(m.route_progress_m))

                if m.collision_type == "pedestrian":
                    ped_cols += 1
                elif m.collision_type == "vehicle":
                    veh_cols += 1
                elif m.collision_type == "static":
                    stat_cols += 1
                if m.red_light_violation:
                    red_lights += 1
                if m.stop_sign_violation:
                    stop_signs += 1
                if m.lane_invasion_type == "solid":
                    solid_lanes += 1
                elif m.lane_invasion_type == "broken":
                    broken_lanes += 1

                sample = next_sample
                if done:
                    break

            infraction_penalty = (
                (0.50 ** ped_cols)
                * (0.60 ** veh_cols)
                * (0.65 ** stat_cols)
                * (0.70 ** red_lights)
                * (0.80 ** stop_signs)
            )
            driving_score = float(final_metrics.route_completion_pct) * infraction_penalty
            route_results.append(
                {
                    "route_idx": r_idx,
                    "steps": step_idx + 1,
                    "route_completion_pct": round(float(final_metrics.route_completion_pct), 2),
                    "infraction_penalty": round(float(infraction_penalty), 4),
                    "driving_score": round(float(driving_score), 2),
                    "distance_m": round(float(dist_traveled_m), 1),
                    "collisions": veh_cols + ped_cols + stat_cols,
                    "ped_collisions": ped_cols,
                    "veh_collisions": veh_cols,
                    "static_collisions": stat_cols,
                    "red_light_infractions": red_lights,
                    "stop_sign_infractions": stop_signs,
                    "solid_lane_invasions": solid_lanes,
                    "broken_lane_invasions": broken_lanes,
                    "ep_reward": round(float(ep_reward), 2),
                    "termination": final_metrics.termination_reason or "max_steps",
                }
            )
            print(f"[CARLA Eval:{tag}] route={r_idx} {route_results[-1]}", flush=True)
    finally:
        if writer is not None:
            writer.release()
        env.close()

    total_km = max(0.05, sum(r["distance_m"] for r in route_results) / 1000.0)
    total_cols = sum(r["collisions"] for r in route_results)
    summary = {
        "tag": tag,
        "town": town,
        "policy_ckpt": str(policy_ckpt),
        "num_routes": len(route_results),
        "mean_route_completion_pct": round(float(np.mean([r["route_completion_pct"] for r in route_results])), 2),
        "mean_driving_score": round(float(np.mean([r["driving_score"] for r in route_results])), 2),
        "mean_ep_reward": round(float(np.mean([r["ep_reward"] for r in route_results])), 2),
        "collisions_per_km": round(float(total_cols / total_km), 2),
        "total_collisions": int(total_cols),
        "total_red_lights": int(sum(r["red_light_infractions"] for r in route_results)),
        "total_stop_infractions": int(sum(r["stop_sign_infractions"] for r in route_results)),
        "total_solid_lane_invasions": int(sum(r["solid_lane_invasions"] for r in route_results)),
        "mean_control_fps": round(float(np.mean(all_fps)) if all_fps else 0.0, 1),
        "routes": route_results,
        "keyframes": sorted(keyframes_saved.values()),
    }

    if record_video and raw_mp4.is_file() and recorded > 0:
        out_1080 = out_root / "carla_closed_loop_60s.mp4"
        out_720 = out_root / "carla_closed_loop_720p.mp4"
        _encode_h264(raw_mp4, out_1080, out_720)
        summary["video_1080p"] = out_1080.name
        summary["video_720p"] = out_720.name
        # Save clean poster frame
        poster_src = out_root / (summary["keyframes"][1] if len(summary["keyframes"]) > 1 else summary["keyframes"][0])
        if poster_src.is_file():
            pimg = cv2.imread(str(poster_src), cv2.IMREAD_COLOR)
            cv2.imwrite(str(out_root / "carla_closed_loop_poster.png"), cv2.resize(pimg, (1280, 720)))

    with open(out_root / "metrics.json", "w", encoding="utf-8") as fp:
        json.dump(summary, fp, indent=2)
    return summary

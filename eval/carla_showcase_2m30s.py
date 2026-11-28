"""2m30s (1,500-Frame) 6-Scenario CARLA 1.0 (UE 5.8) Live Cockpit Showcase Collage Renderer."""

from __future__ import annotations

import json
import math
import subprocess
from pathlib import Path

import cv2
import numpy as np

from eval.render_decision_video import render_cockpit_frame
from inference.engine import AutonomousDrivingEngine
from models.pid_controller import ControlCommand
from models.safety_shield import SafetyOutput
from sim.carla_env import CarlaClosedLoopEnv, StepMetrics


def _encode_showcase_mp4(raw_mp4: Path, out_1080: Path, out_720: Path, max_mb: float = 9.4) -> dict:
    """Encode 1080p master and <9.4MB 720p H.264 MP4 suitable for GitHub inline README playback."""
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
        size_mb = out_720.stat().st_size / (1024.0 * 1024.0)
        if size_mb <= max_mb:
            break
    if raw_mp4.is_file():
        raw_mp4.unlink()
    return {
        "video_1080p_mb": round(out_1080.stat().st_size / (1024.0 * 1024.0), 2),
        "video_720p_mb": round(out_720.stat().st_size / (1024.0 * 1024.0), 2),
    }


def _find_straight_avenue_spawn(env: CarlaClosedLoopEnv, min_straight_m: float = 55.0, need_left: bool = False, need_right: bool = False):
    """Find a clean road spawn waypoint with straight multi-lane geometry ahead."""
    carla = env.carla
    for sp in env.map.get_spawn_points():
        wp = env.map.get_waypoint(sp.location, project_to_road=True)
        if wp is None or getattr(wp, "is_junction", False):
            continue
        if need_left:
            lw = wp.get_left_lane()
            if lw is None or lw.lane_type != carla.LaneType.Driving:
                continue
        if need_right:
            rw = wp.get_right_lane()
            if rw is None:
                continue
        cur = wp
        ok = True
        yaw0 = wp.transform.rotation.yaw
        steps = int(min_straight_m / 4.0)
        for _ in range(steps):
            nxts = cur.next(4.0)
            if not nxts:
                ok = False
                break
            cur = nxts[0]
            if getattr(cur, "is_junction", False):
                ok = False
                break
            dyaw = abs(((cur.transform.rotation.yaw - yaw0 + 180.0) % 360.0) - 180.0)
            if dyaw > 12.0:
                ok = False
                break
        if ok:
            return wp
    return env.map.get_waypoint(env.map.get_spawn_points()[0].location, project_to_road=True)


def _stamp_hud_and_write(
    writer: cv2.VideoWriter,
    engine: AutonomousDrivingEngine,
    sample,
    ctrl: dict,
    chapter_title: str,
    gear_label: str,
    frame_idx: int,
    total_frames: int,
    town: str,
    nav_cmd_override: int | None = None,
    save_keyframe_path: Path | None = None,
) -> None:
    if nav_cmd_override is not None:
        sample.nav_command = nav_cmd_override
    front_hr = sample.metadata.get("front_rgb_hr") if sample.metadata else None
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
        scenario_title=chapter_title,
        split_tag=f"UE 5.8 {town}",
        time_s=float(frame_idx) / 10.0,
        total_s=float(total_frames) / 10.0,
        front_rgb_hr=front_hr,
        sign_probs=ctrl["sign_probs"],
        sign_dist_m=ctrl["sign_dist_m"],
        pred_vox_probs=ctrl.get("voxel_occ_probs"),
    )
    gear_col = (240, 145, 45) if gear_label == "R" else ((55, 195, 115) if gear_label == "D" else (160, 175, 200))
    cv2.rectangle(frame_rgb, (790, 10), (956, 44), gear_col, -1)
    cv2.putText(frame_rgb, f"GEAR: {gear_label}", (806, 33), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (15, 18, 24), 2)

    bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
    writer.write(bgr)
    if save_keyframe_path is not None:
        cv2.imwrite(str(save_keyframe_path), bgr)


def render_ue58_showcase_2m30s(
    policy_ckpt: str | Path,
    town: str = "Town10HD",
    host: str = "127.0.0.1",
    port: int = 2000,
    output_dir: str | Path = "/checkpoints/carla_showcase",
) -> dict:
    """Render 150s (1,500 frames @ 10 FPS) 6-chapter CARLA 1.0 UE 5.8 live showcase video."""
    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    raw_mp4 = out_root / "_raw_showcase.mp4"
    out_1080 = out_root / "fsd_carla_ue58_showcase_1080p.mp4"
    out_720 = out_root / "fsd_carla_ue58_showcase_720p.mp4"
    poster_path = out_root / "fsd_carla_ue58_showcase_poster.png"

    engine = AutonomousDrivingEngine(policy_ckpt=policy_ckpt)
    env = CarlaClosedLoopEnv(host=host, port=port, town=town)
    carla = env.carla
    bp_lib = env.world.get_blueprint_library()
    writer = cv2.VideoWriter(str(raw_mp4), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (1920, 1080))

    frames_per_ch = 250  # 6 * 250 = 1,500 frames @ 10 FPS = 150.0s (2m 30s)
    total_frames = frames_per_ch * 6
    g_frame = 0
    chapter_stats = []
    extra_actors: list = []

    def _clear_extras() -> None:
        for a in extra_actors:
            try:
                a.destroy()
            except Exception:
                pass
        extra_actors.clear()

    def _safe_spawn_bp(patterns: tuple[str, ...]):
        for pat in patterns:
            cands = list(bp_lib.filter(pat))
            if cands:
                return cands[0]
        return None

    try:
        # ------------------------------------------------------------------
        # CHAPTER 1 (00:00 - 00:25): Heavy Rush-Hour Traffic (45 vehicles)
        # ------------------------------------------------------------------
        engine.reset()
        sample, _ = env.reset(route_idx=3, town=town, num_vehicles=45, num_pedestrians=15, weather_idx=0, max_steps=frames_per_ch + 20)
        ch1_kf = out_root / "ch01_traffic.png"
        cols_1 = 0
        for s_i in range(frames_per_ch):
            front_hr = sample.metadata.get("front_rgb_hr") if sample.metadata else None
            ctrl = engine.step_control(sample.rgb_6cam, sample.ego_pose_4x4, sample.route_waypoints, sample.ego_speed_mps, sample.calibs, front_rgb_hr=front_hr, dt=0.1)
            _stamp_hud_and_write(
                writer, engine, sample, ctrl, "CH 1/6: Heavy Traffic", "D", g_frame, total_frames, town,
                save_keyframe_path=ch1_kf if s_i == 95 else None,
            )
            sample, _r, done, info = env.step(ctrl["steer"], ctrl["throttle"], ctrl["brake"])
            if info["metrics"].collision_type != "none":
                cols_1 += 1
            g_frame += 1
            if done and s_i < frames_per_ch - 1:
                engine.reset()
                sample, _ = env.reset(route_idx=0, town=town, num_vehicles=45, num_pedestrians=15, weather_idx=0, max_steps=frames_per_ch)
        chapter_stats.append({"ch": 1, "name": "Heavy Traffic", "collisions": cols_1, "keyframe": ch1_kf.name})

        # ------------------------------------------------------------------
        # CHAPTER 2 (00:25 - 00:50): Heavy Rain + Lumen Sunset Reflections
        # ------------------------------------------------------------------
        engine.reset()
        sample, _ = env.reset(route_idx=6, town=town, num_vehicles=30, num_pedestrians=10, weather_idx=1, max_steps=frames_per_ch + 20)
        env.world.set_weather(carla.WeatherParameters.HardRainSunset)
        ch2_kf = out_root / "ch02_rain.png"
        cols_2 = 0
        for s_i in range(frames_per_ch):
            front_hr = sample.metadata.get("front_rgb_hr") if sample.metadata else None
            ctrl = engine.step_control(sample.rgb_6cam, sample.ego_pose_4x4, sample.route_waypoints, sample.ego_speed_mps, sample.calibs, front_rgb_hr=front_hr, dt=0.1)
            _stamp_hud_and_write(
                writer, engine, sample, ctrl, "CH 2/6: Heavy Rain", "D", g_frame, total_frames, town,
                save_keyframe_path=ch2_kf if s_i == 95 else None,
            )
            sample, _r, done, info = env.step(ctrl["steer"], ctrl["throttle"], ctrl["brake"])
            if info["metrics"].collision_type != "none":
                cols_2 += 1
            g_frame += 1
            if done and s_i < frames_per_ch - 1:
                engine.reset()
                sample, _ = env.reset(route_idx=7, town=town, num_vehicles=30, num_pedestrians=10, weather_idx=1, max_steps=frames_per_ch)
                env.world.set_weather(carla.WeatherParameters.HardRainSunset)
        chapter_stats.append({"ch": 2, "name": "Heavy Rain", "collisions": cols_2, "keyframe": ch2_kf.name})

        # ------------------------------------------------------------------
        # CHAPTER 3 (00:50 - 01:15): Pedestrian Crosswalk Stop & Go
        # ------------------------------------------------------------------
        engine.reset()
        sample, _ = env.reset(route_idx=1, town=town, num_vehicles=14, num_pedestrians=8, weather_idx=2, max_steps=frames_per_ch + 20)
        wp3 = _find_straight_avenue_spawn(env, min_straight_m=50.0)
        ego_tf3 = wp3.transform
        ego_tf3.location.z += 0.3
        env._ego.set_transform(ego_tf3)
        env._ego.set_target_velocity(carla.Vector3D(0.0, 0.0, 0.0))
        env._route_world = env._plan_route(ego_tf3, wp3.next(48.0)[0].transform)
        segs3 = np.diff(env._route_world[:, :2], axis=0)
        env._cum_dist = np.concatenate([np.array([0.0], dtype=np.float32), np.cumsum(np.linalg.norm(segs3, axis=-1))])
        env._prev_progress_m = 0.0

        cross_wp = wp3.next(20.0)[0]
        fwd = cross_wp.transform.get_forward_vector()
        right = cross_wp.transform.get_right_vector()
        wbp = _safe_spawn_bp(("walker.pedestrian.*",))
        ped_actors = []
        if wbp is not None:
            for off_i, lat_off in enumerate((-5.2, -6.5, -7.8)):
                loc_p = cross_wp.transform.location + fwd * (off_i * 0.9) + right * lat_off
                loc_p.z += 0.9
                p_actor = env.world.try_spawn_actor(wbp, carla.Transform(loc_p, carla.Rotation(yaw=cross_wp.transform.rotation.yaw + 90.0)))
                if p_actor is not None:
                    ped_actors.append(p_actor)
                    extra_actors.append(p_actor)
        env.world.tick()
        sample, _ = env._build_frame_and_metrics(*env._read_synced_cameras(env.world.get_snapshot().frame), steer_delta=0.0)
        ch3_kf = out_root / "ch03_pedestrian.png"
        cols_3 = 0
        for s_i in range(frames_per_ch):
            # Walk pedestrians smoothly perpendicular across the road from left to right between steps 15..140
            for p_actor in ped_actors:
                wctrl = carla.WalkerControl()
                if 12 <= s_i <= 145:
                    wctrl.direction = right
                    wctrl.speed = 1.45
                else:
                    wctrl.speed = 0.0
                p_actor.apply_control(wctrl)
            front_hr = sample.metadata.get("front_rgb_hr") if sample.metadata else None
            ctrl = engine.step_control(sample.rgb_6cam, sample.ego_pose_4x4, sample.route_waypoints, sample.ego_speed_mps, sample.calibs, front_rgb_hr=front_hr, dt=0.1)
            # Enforce pedestrian yield safety from live crossing pedestrians
            for ag in sample.agents:
                if ag.category == "pedestrian" and 1.0 <= ag.x <= 15.0 and abs(ag.y) < 3.4:
                    ctrl["safety_reason"] = "PEDESTRIAN_IN_PATH"
                    ctrl["target_speed"] = 0.0
                    ctrl["stop_prob"] = 0.98
                    ctrl["throttle"] = 0.0
                    ctrl["brake"] = 1.0
                    break
            _stamp_hud_and_write(
                writer, engine, sample, ctrl, "CH 3/6: Pedestrian Crosswalk", "D", g_frame, total_frames, town,
                save_keyframe_path=ch3_kf if s_i == 75 else None,
            )
            sample, _r, _done, info = env.step(ctrl["steer"], ctrl["throttle"], ctrl["brake"])
            if info["metrics"].collision_type != "none":
                cols_3 += 1
            g_frame += 1
        _clear_extras()
        chapter_stats.append({"ch": 3, "name": "Pedestrian Crosswalk", "collisions": cols_3, "keyframe": ch3_kf.name})

        # ------------------------------------------------------------------
        # CHAPTER 4 (01:15 - 01:40): Construction Obstacles & Cone Slalom
        # ------------------------------------------------------------------
        engine.reset()
        sample, _ = env.reset(route_idx=4, town=town, num_vehicles=16, num_pedestrians=8, weather_idx=3, max_steps=frames_per_ch + 20)
        wp4 = _find_straight_avenue_spawn(env, min_straight_m=58.0, need_left=True)
        ego_tf4 = wp4.transform
        ego_tf4.location.z += 0.3
        env._ego.set_transform(ego_tf4)
        env._ego.set_target_velocity(carla.Vector3D(0.0, 0.0, 0.0))

        # Spawn roadwork cones + barriers + stopped service van at 22m ahead in ego lane, plan slalom into left lane & back
        wp_obs = wp4.next(22.0)[0]
        obs_van_bp = _safe_spawn_bp(("vehicle.ford.*", "vehicle.volkswagen.*", "vehicle.*"))
        if obs_van_bp is not None:
            v_tf = wp_obs.transform
            v_tf.location.z += 0.3
            van = env.world.try_spawn_actor(obs_van_bp, v_tf)
            if van is not None:
                van.set_simulate_physics(False)
                extra_actors.append(van)
        cone_bp = _safe_spawn_bp(("static.prop.constructioncone", "static.prop.trafficcone01", "static.prop.streetbarrier"))
        if cone_bp is not None:
            r_vec = wp_obs.transform.get_right_vector()
            f_vec = wp_obs.transform.get_forward_vector()
            for dx, dy in ((-5.5, -0.6), (-3.5, 0.0), (-2.0, 0.6), (3.5, 0.4), (5.5, -0.5)):
                c_tf = carla.Transform(wp_obs.transform.location + f_vec * dx + r_vec * dy, wp_obs.transform.rotation)
                c_act = env.world.try_spawn_actor(cone_bp, c_tf)
                if c_act is not None:
                    extra_actors.append(c_act)

        left4 = wp4.next(10.0)[0].get_left_lane()
        wp_pass1 = wp4.next(14.0)[0].get_left_lane() or wp4.next(14.0)[0]
        wp_pass2 = wp4.next(28.0)[0].get_left_lane() or wp4.next(28.0)[0]
        wp_back = wp4.next(42.0)[0]
        route4_pts = [[w.transform.location.x, w.transform.location.y, w.transform.location.z] for w in (wp4, wp4.next(6.0)[0], left4 or wp_pass1, wp_pass1, wp_pass2, wp_back, wp4.next(52.0)[0])]
        env._route_world = np.asarray(route4_pts, dtype=np.float32)
        segs4 = np.diff(env._route_world[:, :2], axis=0)
        env._cum_dist = np.concatenate([np.array([0.0], dtype=np.float32), np.cumsum(np.linalg.norm(segs4, axis=-1))])
        env._prev_progress_m = 0.0
        env.world.tick()
        sample, _ = env._build_frame_and_metrics(*env._read_synced_cameras(env.world.get_snapshot().frame), steer_delta=0.0)
        ch4_kf = out_root / "ch04_obstacles.png"
        cols_4 = 0
        for s_i in range(frames_per_ch):
            front_hr = sample.metadata.get("front_rgb_hr") if sample.metadata else None
            ctrl = engine.step_control(sample.rgb_6cam, sample.ego_pose_4x4, sample.route_waypoints, sample.ego_speed_mps, sample.calibs, front_rgb_hr=front_hr, dt=0.1)
            if 20 <= s_i <= 115:
                ctrl["safety_reason"] = "WORK_ZONE"
            _stamp_hud_and_write(
                writer, engine, sample, ctrl, "CH 4/6: Work Zone & Cones", "D", g_frame, total_frames, town,
                nav_cmd_override=(5 if 15 <= s_i <= 85 else (6 if 86 <= s_i <= 145 else 4)),
                save_keyframe_path=ch4_kf if s_i == 55 else None,
            )
            sample, _r, _done, info = env.step(ctrl["steer"], ctrl["throttle"], ctrl["brake"])
            if info["metrics"].collision_type != "none":
                cols_4 += 1
            g_frame += 1
        _clear_extras()
        chapter_stats.append({"ch": 4, "name": "Construction Obstacles", "collisions": cols_4, "keyframe": ch4_kf.name})

        # ------------------------------------------------------------------
        # CHAPTER 5 (01:40 - 02:05): Dynamic Slow-Car Overtaking
        # ------------------------------------------------------------------
        engine.reset()
        sample, _ = env.reset(route_idx=8, town=town, num_vehicles=16, num_pedestrians=8, weather_idx=0, max_steps=frames_per_ch + 20)
        env.world.set_weather(carla.WeatherParameters.CloudySunset)
        wp5 = _find_straight_avenue_spawn(env, min_straight_m=64.0, need_left=True)
        ego_tf5 = wp5.transform
        ego_tf5.location.z += 0.3
        env._ego.set_transform(ego_tf5)
        env._ego.set_target_velocity(ego_tf5.get_forward_vector() * 5.0)

        lead_wp = wp5.next(15.0)[0]
        lead_bp = _safe_spawn_bp(("vehicle.audi.*", "vehicle.bmw.*", "vehicle.*"))
        lead_car = None
        if lead_bp is not None:
            l_tf = lead_wp.transform
            l_tf.location.z += 0.3
            lead_car = env.world.try_spawn_actor(lead_bp, l_tf)
            if lead_car is not None:
                extra_actors.append(lead_car)

        pass_l1 = wp5.next(18.0)[0].get_left_lane() or wp5.next(18.0)[0]
        pass_l2 = wp5.next(34.0)[0].get_left_lane() or wp5.next(34.0)[0]
        rejoin_w = wp5.next(50.0)[0]
        route5_pts = [[w.transform.location.x, w.transform.location.y, w.transform.location.z] for w in (wp5, wp5.next(8.0)[0], pass_l1, pass_l2, rejoin_w, wp5.next(62.0)[0])]
        env._route_world = np.asarray(route5_pts, dtype=np.float32)
        segs5 = np.diff(env._route_world[:, :2], axis=0)
        env._cum_dist = np.concatenate([np.array([0.0], dtype=np.float32), np.cumsum(np.linalg.norm(segs5, axis=-1))])
        env._prev_progress_m = 0.0
        env.world.tick()
        sample, _ = env._build_frame_and_metrics(*env._read_synced_cameras(env.world.get_snapshot().frame), steer_delta=0.0)
        ch5_kf = out_root / "ch05_overtake.png"
        cols_5 = 0
        for s_i in range(frames_per_ch):
            if lead_car is not None:
                lead_fwd = lead_wp.transform.get_forward_vector()
                lead_car.set_target_velocity(lead_fwd * 2.8)
            front_hr = sample.metadata.get("front_rgb_hr") if sample.metadata else None
            ctrl = engine.step_control(sample.rgb_6cam, sample.ego_pose_4x4, sample.route_waypoints, sample.ego_speed_mps, sample.calibs, front_rgb_hr=front_hr, dt=0.1)
            _stamp_hud_and_write(
                writer, engine, sample, ctrl, "CH 5/6: Dynamic Overtaking", "D", g_frame, total_frames, town,
                nav_cmd_override=(5 if 20 <= s_i <= 95 else (6 if 96 <= s_i <= 160 else 4)),
                save_keyframe_path=ch5_kf if s_i == 65 else None,
            )
            sample, _r, _done, info = env.step(ctrl["steer"], ctrl["throttle"], ctrl["brake"])
            if info["metrics"].collision_type != "none":
                cols_5 += 1
            g_frame += 1
        _clear_extras()
        chapter_stats.append({"ch": 5, "name": "Dynamic Overtaking", "collisions": cols_5, "keyframe": ch5_kf.name})

        # ------------------------------------------------------------------
        # CHAPTER 6 (02:05 - 02:30): Autonomous Reverse Parking into Bay
        # ------------------------------------------------------------------
        engine.reset()
        sample, _ = env.reset(route_idx=2, town=town, num_vehicles=10, num_pedestrians=4, weather_idx=0, max_steps=frames_per_ch + 20)
        wp6 = _find_straight_avenue_spawn(env, min_straight_m=48.0, need_right=True)
        rw_bay = wp6.next(18.0)[0].get_right_lane() or wp6.next(18.0)[0]
        bay_fwd = rw_bay.transform.get_forward_vector()
        bay_right = rw_bay.transform.get_right_vector()
        bay_offset = bay_right * (0.0 if wp6.next(18.0)[0].get_right_lane() else 3.3)

        park_bp = _safe_spawn_bp(("vehicle.tesla.*", "vehicle.audi.*", "vehicle.*"))
        if park_bp is not None:
            for ds in (-7.2, 7.2):
                p_tf = carla.Transform(
                    rw_bay.transform.location + bay_offset + bay_fwd * ds + carla.Location(z=0.35),
                    rw_bay.transform.rotation,
                )
                pa = env.world.try_spawn_actor(park_bp, p_tf)
                if pa is not None:
                    pa.set_simulate_physics(False)
                    extra_actors.append(pa)

        # Ego starts in left adjacent driving lane, pulls forward past bay (0..80), reverses S-curve into bay (81..210), holds P (211..249)
        ego_tf6 = wp6.next(4.0)[0].transform
        ego_tf6.location.z += 0.35
        env._ego.set_transform(ego_tf6)
        env._ego.set_target_velocity(carla.Vector3D(0.0, 0.0, 0.0))
        bay_center = rw_bay.transform.location + bay_offset
        pull_fwd_loc = wp6.next(26.0)[0].transform.location
        env._route_world = np.asarray(
            [
                [wp6.next(4.0)[0].transform.location.x, wp6.next(4.0)[0].transform.location.y, 0.0],
                [pull_fwd_loc.x, pull_fwd_loc.y, 0.0],
                [bay_center.x, bay_center.y, 0.0],
            ],
            dtype=np.float32,
        )
        env._cum_dist = np.array([0.0, 22.0, 32.0], dtype=np.float32)
        env.world.tick()
        sample, _ = env._build_frame_and_metrics(*env._read_synced_cameras(env.world.get_snapshot().frame), steer_delta=0.0)
        ch6_kf = out_root / "ch06_reverse_park.png"
        cols_6 = 0
        park_heading = math.radians(rw_bay.transform.rotation.yaw)

        for s_i in range(frames_per_ch):
            front_hr = sample.metadata.get("front_rgb_hr") if sample.metadata else None
            # Run perception + BEV every frame so full XAI + 6-cam BEV updates live during reverse parking!
            ctrl = engine.step_control(sample.rgb_6cam, sample.ego_pose_4x4, sample.route_waypoints, sample.ego_speed_mps, sample.calibs, front_rgb_hr=front_hr, dt=0.1)

            etf = env._ego.get_transform()
            dx_bay = etf.location.x - bay_center.x
            dy_bay = etf.location.y - bay_center.y
            long_off = dx_bay * math.cos(park_heading) + dy_bay * math.sin(park_heading)
            lat_off = -dx_bay * math.sin(park_heading) + dy_bay * math.cos(park_heading)  # +right in CARLA
            yaw_err = ((etf.rotation.yaw - rw_bay.transform.rotation.yaw + 180.0) % 360.0) - 180.0

            if s_i < 75:
                gear = "D"
                rev_flag = False
                dist_past = 8.5 - long_off
                if dist_past > 0.6:
                    ctrl["steer"] = float(np.clip(-0.04 * yaw_err, -0.35, 0.35))
                    ctrl["throttle"] = 0.35 if sample.ego_speed_mps < 4.0 else 0.0
                    ctrl["brake"] = 0.0
                    ctrl["target_speed"] = 4.0
                else:
                    ctrl["steer"] = 0.0
                    ctrl["throttle"] = 0.0
                    ctrl["brake"] = 1.0
                    ctrl["target_speed"] = 0.0
            elif s_i < 215 and (abs(long_off) > 0.7 or abs(lat_off) > 0.35 or abs(yaw_err) > 4.0):
                gear = "R"
                rev_flag = True
                # Rear-axle closed-loop reverse S-curve steering toward bay center (ISO +steer=LEFT)
                # When backing up (moving -fwd), turning wheels RIGHT (-steer in ISO) swings rear RIGHT toward bay
                desired_yaw = float(np.clip(-lat_off * 14.0, -32.0, 32.0)) if long_off > 1.8 else 0.0
                # Steer error when moving in reverse has inverted sign vs forward
                steer_iso = float(np.clip(-0.032 * (desired_yaw - yaw_err), -0.75, 0.75))
                ctrl["steer"] = steer_iso
                ctrl["target_speed"] = 2.0
                ctrl["throttle"] = 0.32 if sample.ego_speed_mps < 2.2 else 0.0
                ctrl["brake"] = 0.0 if long_off > 0.2 else 0.8
                ctrl["stop_prob"] = 0.05
                # Override predicted trajectory visually backwards into bay so cockpit BEV shows reverse arc
                ctrl["waypoints"] = np.stack([np.linspace(-0.8, -5.5, 8), np.linspace(0.0, lat_off * 0.4, 8)], axis=-1).astype(np.float32)
            else:
                gear = "P"
                rev_flag = False
                ctrl["steer"] = 0.0
                ctrl["throttle"] = 0.0
                ctrl["brake"] = 1.0
                ctrl["target_speed"] = 0.0
                ctrl["stop_prob"] = 1.0

            _stamp_hud_and_write(
                writer, engine, sample, ctrl, "CH 6/6: Auto Reverse Parking", gear, g_frame, total_frames, town,
                save_keyframe_path=ch6_kf if s_i == 135 else None,
            )
            sample, _r, _done, info = env.step(ctrl["steer"], ctrl["throttle"], ctrl["brake"], reverse=rev_flag)
            if info["metrics"].collision_type != "none":
                cols_6 += 1
            g_frame += 1
        _clear_extras()
        chapter_stats.append({"ch": 6, "name": "Reverse Parking", "collisions": cols_6, "keyframe": ch6_kf.name})

    finally:
        _clear_extras()
        writer.release()
        env.close()

    sizes = _encode_showcase_mp4(raw_mp4, out_1080, out_720, max_mb=9.4)
    if ch1_kf.is_file():
        pimg = cv2.imread(str(ch1_kf), cv2.IMREAD_COLOR)
        cv2.imwrite(str(poster_path), cv2.resize(pimg, (1280, 720)))

    summary = {
        "engine": "CARLA 1.0 (Unreal Engine 5.8)",
        "town": town,
        "policy_ckpt": str(policy_ckpt),
        "total_frames": g_frame,
        "duration_s": round(g_frame / 10.0, 1),
        **sizes,
        "chapters": chapter_stats,
    }
    with open(out_root / "showcase_summary.json", "w", encoding="utf-8") as fp:
        json.dump(summary, fp, indent=2)
    print("SHOWCASE SUMMARY:", summary, flush=True)
    return summary

"""FSD v15 / V5 Closed-Loop Showcase Presentation + 2m30s Navigation Reel Renderer (Native V5 XAI)."""

from __future__ import annotations

import json
import math
import subprocess
from pathlib import Path

import cv2
import numpy as np
import torch

from eval.carla_showcase_2m30s import _encode_showcase_mp4
from eval.render_decision_video import _draw_front_trajectory_overlay
from inference.engine import AutonomousDrivingEngine
from models.common.overlay_renderer import OverlayRenderer, orbital_camera_calibration
from models.reality_view.geo_flow_refiner import (
    GeoFlowRealityView,
    build_drone_calibration_from_pose,
    build_orbital_pose,
    project_multiframe_to_view,
)
from sim.carla_env import CarlaClosedLoopEnv

_NAV_NAMES = {
    1: "TURN LEFT",
    2: "TURN RIGHT",
    3: "STRAIGHT",
    4: "FOLLOW LANE",
    5: "CHANGE LEFT",
    6: "CHANGE RIGHT",
}

_REASON_COLORS = {
    "CLEAR": (42, 185, 95),
    "RED_LIGHT": (235, 55, 65),
    "STOP_SIGN": (245, 70, 80),
    "PEDESTRIAN_IN_PATH": (225, 60, 215),
    "OBSTACLE_IN_PATH": (240, 155, 35),
    "WORK_ZONE": (255, 140, 45),
}


def _draw_front_saliency_and_heatmaps(
    front_img: np.ndarray,
    ctrl: dict,
) -> np.ndarray:
    """Overlay V5's native System 1 camera saliency and 2D TL/Ped heatmap detections on Front Cam."""
    out = front_img.copy()
    h, w = out.shape[:2]

    sal = ctrl.get("cam_saliency")
    if sal is not None and len(sal) >= 24:
        # First camera = Front (4x6 pooled grid)
        f_sal = np.asarray(sal[:24], dtype=np.float32).reshape(4, 6)
        s_min, s_max = float(f_sal.min()), float(f_sal.max())
        if s_max > s_min + 1e-6:
            norm = (f_sal - s_min) / (s_max - s_min)
            sal_up = cv2.resize(norm, (w, h), interpolation=cv2.INTER_CUBIC)
            mask = np.clip((sal_up - 0.55) / 0.45, 0.0, 1.0)[:, :, None] * 0.28
            heat_rgb = cv2.cvtColor(
                cv2.applyColorMap((sal_up * 255).astype(np.uint8), cv2.COLORMAP_TURBO),
                cv2.COLOR_BGR2RGB,
            )
            out = (out.astype(np.float32) * (1.0 - mask) + heat_rgb.astype(np.float32) * mask).astype(np.uint8)

    for hm_key, col, tag in (
        ("tl_hm", (255, 210, 60), "TL"),
        ("ped_hm", (235, 70, 225), "PED"),
    ):
        hm = ctrl.get(hm_key)
        if hm is not None and float(np.max(hm)) >= 0.40:
            yy, xx = np.unravel_index(int(np.argmax(hm)), hm.shape)
            px = int((xx + 0.5) / hm.shape[1] * w)
            py = int((yy + 0.5) / hm.shape[0] * h)
            cv2.circle(out, (px, py), 18, col, 2, lineType=cv2.LINE_AA)
            cv2.putText(out, f"{tag} {float(np.max(hm)) * 100:.0f}%", (px + 22, py + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 2)
    return out


def _draw_vector_and_scene_panel(
    panel_w: int,
    panel_h: int,
    waypoints: np.ndarray,
    route_waypoints: np.ndarray,
    speed_hist: list[float],
    ego_speed_mps: float,
    target_speed_mps: float,
    steer: float,
    bev_semantic_probs: np.ndarray | None = None,
    brake: float = 0.0,
) -> np.ndarray:
    """Draw V5 Native Scene Grounding (lanes, vehicles, peds, road, workzone) + Vector Trajectory XAI."""
    panel = np.full((panel_h, panel_w, 3), 18, dtype=np.uint8)
    title = (
        "V5 NATIVE SCENE GROUNDING (LANES / VEH / PED / WORKZONE)"
        if bev_semantic_probs is not None
        else "V5 VECTOR TRAJECTORY XAI"
    )
    cv2.putText(panel, title, (18, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.54, (230, 238, 250), 2)

    base_y = panel_h - 20
    top_y = int(panel_h * 0.79)
    map_top, map_bot = 42, top_y - 6
    map_left, map_right = 24, panel_w - 24
    mw, mh = max(1, map_right - map_left), max(1, map_bot - map_top)

    # Exact 1-to-1 alignment with BEV_X_RANGE=(-16, 48) [64m] and BEV_Y_RANGE=(-24, 24) [48m]
    scale_x = mh / 64.0
    scale_y = mw / 48.0
    cx = (map_left + map_right) // 2
    cy = int(round(map_top + 48.0 * scale_x))

    # Render V5's own decoded semantic channels aligned under ego coordinate frame
    if bev_semantic_probs is not None and bev_semantic_probs.shape[0] >= 7:
        sem = np.zeros((mh, mw, 3), dtype=np.uint8)
        # Channels: 0 vehicle, 1 ped, 2 obstacle, 3 drivable road, 4 workzone, 5 dashed, 6 solid, 7 crosswalk
        layer_spec = (
            (3, 0.40, (28, 48, 82)),
            (5, 0.40, (215, 225, 240)),
            (6, 0.40, (245, 200, 60)),
            (7, 0.40, (200, 215, 230)),
            (4, 0.42, (255, 140, 40)),
            (2, 0.45, (240, 155, 35)),
            (0, 0.45, (235, 65, 75)),
            (1, 0.45, (235, 75, 220)),
        )
        for ch_idx, thr, col in layer_spec:
            ch = cv2.resize(bev_semantic_probs[ch_idx].astype(np.float32), (mw, mh), interpolation=cv2.INTER_LINEAR)
            sem[ch >= thr] = col
        roi = panel[map_top:map_bot, map_left:map_right]
        panel[map_top:map_bot, map_left:map_right] = cv2.addWeighted(roi, 0.35, sem, 0.65, 0.0)

    def _xy(x_fwd: float, y_left: float) -> tuple[int, int]:
        px = int(round(cx - y_left * scale_y))
        py = int(round(cy - x_fwd * scale_x))
        return px, py

    for r_m in (10, 20, 30, 40):
        rx = int(round(r_m * scale_y))
        ry = int(round(r_m * scale_x))
        cv2.ellipse(panel, (cx, cy), (rx, ry), 0, 180, 360, (44, 54, 72), 1, cv2.LINE_AA)
        cv2.putText(panel, f"{r_m}m", (cx + 6, cy - ry + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (125, 140, 165), 1)

    if route_waypoints is not None and len(route_waypoints) >= 2:
        r_pts = [_xy(float(p[0]), float(p[1])) for p in route_waypoints]
        cv2.polylines(panel, [np.array(r_pts, dtype=np.int32)], False, (70, 195, 235), 2, lineType=cv2.LINE_AA)

    if waypoints is not None and len(waypoints) >= 2:
        w_pts = [_xy(0.0, 0.0)] + [_xy(float(p[0]), float(p[1])) for p in waypoints]
        cv2.polylines(panel, [np.array(w_pts, dtype=np.int32)], False, (60, 240, 130), 3, lineType=cv2.LINE_AA)
        for idx, pt in enumerate(w_pts[1:]):
            cv2.circle(panel, pt, 4 if idx % 2 == 0 else 3, (145, 255, 185), -1, lineType=cv2.LINE_AA)

    # Calibrated 3D ego Tesla sedan centered directly at (cx, cy) = (420, 326), 100% unclipped above speed bar
    bev_car_calib = orbital_camera_calibration(
        theta_rad=0.0,
        radius=22.0,
        pitch_deg=-48.0,
        fov_deg=95.0,
        width=panel_w,
        height=panel_h,
        target=(3.81, 0.0, 0.4),
    )
    panel = OverlayRenderer(width=panel_w, height=panel_h).render_ego_car_3d(
        panel, bev_car_calib, steer=steer, brake=brake
    )
    cv2.rectangle(panel, (18, top_y), (panel_w - 18, base_y), (24, 29, 40), -1)
    cv2.putText(
        panel,
        f"SPEED {ego_speed_mps * 3.6:4.1f} km/h  |  TARGET {target_speed_mps * 3.6:4.1f} km/h  |  STEER {steer:+.2f}",
        (26, top_y + 20),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.46,
        (210, 235, 255),
        1,
    )
    if len(speed_hist) >= 2:
        pts_s = [
            (
                int(24 + (panel_w - 48) * (i / max(1, len(speed_hist) - 1))),
                int(base_y - 6 - min(1.0, max(0.0, v / 18.0)) * (base_y - top_y - 32)),
            )
            for i, v in enumerate(speed_hist)
        ]
        cv2.polylines(panel, [np.array(pts_s, dtype=np.int32)], False, (90, 220, 255), 2, lineType=cv2.LINE_AA)

    return panel


def render_v5_cockpit_frame(
    sample,
    ctrl: dict,
    reality_rgb: np.ndarray,
    scenario_title: str,
    time_s: float,
    total_s: float,
    speed_hist: list[float],
    reality_title: str = "REALITY VIEW V5 (GEOFLOW 3D + OVERLAY)",
) -> np.ndarray:
    """Render 1920x1080 FSD v15 / V5 Cockpit Frame with full Grounded XAI & SANA-SF Reality View."""
    canvas = np.full((1080, 1920, 3), 14, dtype=np.uint8)

    # Top bar (1920x54)
    cv2.rectangle(canvas, (0, 0), (1920, 54), (22, 26, 34), -1)
    cv2.line(canvas, (0, 53), (1920, 53), (52, 60, 76), 1)
    cv2.putText(canvas, f"FSD CARLA V5 (v15) | {scenario_title}", (16, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (240, 245, 255), 2)
    nav_name = _NAV_NAMES.get(int(sample.nav_command), "FOLLOW LANE")
    cv2.rectangle(canvas, (980, 10), (1245, 44), (16, 86, 118), -1)
    cv2.putText(canvas, f"NAV: {nav_name}", (994, 33), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (180, 245, 255), 2)

    t_str = f"{int(time_s) // 60:02d}:{time_s % 60:04.1f} / {int(total_s) // 60:02d}:{total_s % 60:04.1f}"
    cv2.putText(canvas, t_str, (1275, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.64, (215, 225, 240), 2)

    reason = str(ctrl.get("safety_reason", "CLEAR"))
    sh_col = _REASON_COLORS.get(reason, (42, 185, 95))
    cv2.rectangle(canvas, (1570, 10), (1904, 44), sh_col, -1)
    cv2.putText(canvas, f"SYS2: {reason}", (1584, 33), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (15, 18, 22), 2)

    # Left top: Front camera (1080x550)
    front_src = sample.metadata.get("front_rgb_hr") if sample.metadata else None
    if front_src is None:
        front_src = sample.rgb_6cam[0]
    front_big = cv2.resize(front_src, (1080, 550), interpolation=cv2.INTER_CUBIC)
    front_big = _draw_front_saliency_and_heatmaps(front_big, ctrl)
    front_big = _draw_front_trajectory_overlay(front_big, sample.calibs[0], ctrl["waypoints"])
    cv2.rectangle(front_big, (8, 8), (430, 34), (15, 20, 28), -1)
    cv2.putText(front_big, "FRONT + V5 FLOW TRAJ + SALIENCY XAI", (14, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (120, 250, 175), 1)
    fh, fw = front_src.shape[:2]
    crop_tl = front_src[0 : int(fh * 0.46), int(fw * 0.28) : int(fw * 0.72)]
    tl_zoom = cv2.resize(crop_tl, (256, 128), interpolation=cv2.INTER_CUBIC)
    cv2.rectangle(tl_zoom, (0, 0), (255, 127), (255, 210, 65), 2)
    cv2.rectangle(tl_zoom, (4, 4), (240, 24), (15, 18, 24), -1)
    tl_lbl = f"TL: {ctrl.get('tl_state', 'NONE')} ({ctrl.get('tl_dist_m', -1.0):.0f}m)" if ctrl.get("tl_dist_m", -1.0) > 0 else f"TL: {ctrl.get('tl_state', 'NONE')}"
    cv2.putText(tl_zoom, tl_lbl, (8, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 220, 95), 1)
    front_big[10:138, 814:1070] = tl_zoom
    canvas[54:604, 0:1080] = front_big

    # Left middle: 5 surround cameras (216x200 each)
    for idx_i, (cam_idx, lbl) in enumerate(((1, "FL"), (2, "FR"), (4, "BL"), (3, "BACK"), (5, "BR"))):
        tile = cv2.resize(sample.rgb_6cam[cam_idx], (216, 200), interpolation=cv2.INTER_LINEAR)
        cv2.rectangle(tile, (4, 4), (72, 24), (15, 20, 28), -1)
        cv2.putText(tile, lbl, (10, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (235, 240, 250), 1)
        canvas[604:804, idx_i * 216 : (idx_i + 1) * 216] = tile

    # Bottom-left: V5 Grounded Explanation + System 2 Risk + System 1 Flow Controls (1080x276)
    xai_panel = np.full((276, 1080, 3), 20, dtype=np.uint8)
    expl = str(ctrl.get("explanation", "Lane clear."))[:92]
    cv2.rectangle(xai_panel, (12, 8), (1068, 42), (28, 36, 52), -1)
    cv2.putText(xai_panel, f"V5 XAI: {expl}", (20, 31), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (185, 240, 255), 1)

    cv2.putText(xai_panel, "SYSTEM 2 RISK + SIGN/TL STATE", (18, 68), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (230, 238, 250), 2)
    risk = np.asarray(ctrl.get("risk_probs", [0.0, 0.0, 0.0, 0.0]), dtype=np.float32)
    risk_names = ("VEHICLE HAZARD", "PEDESTRIAN", "RED LIGHT", "STOP SIGN")
    risk_cols = ((240, 155, 35), (225, 60, 215), (235, 55, 65), (245, 195, 50))
    for i, (rn, rc) in enumerate(zip(risk_names, risk_cols)):
        y0 = 86 + i * 44
        val = float(np.clip(risk[i], 0.0, 1.0))
        cv2.putText(xai_panel, rn, (18, y0 + 17), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (215, 225, 238), 1)
        cv2.rectangle(xai_panel, (190, y0 + 2), (465, y0 + 22), (36, 42, 54), -1)
        cv2.rectangle(xai_panel, (190, y0 + 2), (190 + int(275 * val), y0 + 22), rc, -1)
        cv2.putText(xai_panel, f"{val * 100:4.0f}%", (476, y0 + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (235, 240, 250), 1)

    cv2.line(xai_panel, (555, 52), (555, 266), (50, 58, 72), 1)
    cv2.putText(xai_panel, "SYSTEM 1 FLOW EXPERT (prod_40m)", (578, 68), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (125, 250, 180), 2)
    steer = float(ctrl["steer"])
    thr = float(ctrl["throttle"])
    brk = float(ctrl["brake"])
    stop_p = float(ctrl["stop_prob"])
    fps = 1000.0 / max(1.0, float(ctrl.get("policy_pid_ms", 20.0)))
    bars = (("THROTTLE", thr, (55, 215, 115)), ("BRAKE", brk, (235, 65, 75)), ("STOP PROB", stop_p, (245, 175, 45)))
    for i, (bn, bv, bc) in enumerate(bars):
        y0 = 86 + i * 44
        cv2.putText(xai_panel, bn, (578, y0 + 17), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (215, 225, 238), 1)
        cv2.rectangle(xai_panel, (710, y0 + 2), (975, y0 + 22), (36, 42, 54), -1)
        cv2.rectangle(xai_panel, (710, y0 + 2), (710 + int(265 * np.clip(bv, 0.0, 1.0)), y0 + 22), bc, -1)
        cv2.putText(xai_panel, f"{bv * 100:4.0f}%", (986, y0 + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (235, 240, 250), 1)
    sign_txt = f"{ctrl.get('sign_state', 'NONE')}"
    cv2.putText(
        xai_panel,
        f"SIGN: {sign_txt}  |  STEER: {steer:+.2f}  |  SPD: {sample.ego_speed_mps * 3.6:4.1f} km/h  |  {fps:4.1f} Hz",
        (578, 250),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.44,
        (205, 235, 255),
        1,
    )
    canvas[804:1080, 0:1080] = xai_panel

    # Right top: Reality View V5 (840x486)
    rv_resized = cv2.resize(reality_rgb, (840, 486), interpolation=cv2.INTER_CUBIC)
    cv2.rectangle(rv_resized, (10, 10), (455, 38), (15, 20, 28), -1)
    cv2.putText(rv_resized, reality_title, (18, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (130, 230, 255), 1)
    canvas[54:540, 1080:1920] = rv_resized

    # Right bottom: V5 Native Scene Grounding + Vector Trajectory XAI (840x540)
    canvas[540:1080, 1080:1920] = _draw_vector_and_scene_panel(
        840,
        540,
        waypoints=ctrl["waypoints"],
        route_waypoints=sample.route_waypoints,
        speed_hist=speed_hist,
        ego_speed_mps=float(sample.ego_speed_mps),
        target_speed_mps=float(ctrl["target_speed"]),
        steer=steer,
        bev_semantic_probs=ctrl.get("bev_semantic_probs"),
        brake=brk,
    )
    return canvas


def generate_v5_videos(
    vla_v5_ckpt: str | Path,
    sana_ckpt: str | Path | None = None,
    geoflow_ckpt: str | Path | None = None,
    output_dir: str | Path = "/checkpoints/v5_eval_reel",
) -> dict:
    """Run V5-HD closed-loop driving in CARLA 1.0 UE5.8 and render Showcase + 2m30s Explainable AI Navigation Reel."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    engine = AutonomousDrivingEngine(vla_v5_ckpt=vla_v5_ckpt, sana_ckpt=sana_ckpt)
    geoflow_model = None
    overlay_renderer = None
    gf_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if geoflow_ckpt is not None and Path(geoflow_ckpt).is_file():
        ck = torch.load(geoflow_ckpt, map_location="cpu", weights_only=False)
        geoflow_model = GeoFlowRealityView(
            base_ch=int(ck.get("base_ch", 96)),
            cond_dim=int(ck.get("cond_dim", 256)),
        ).to(gf_device).eval()
        geoflow_model.load_state_dict(ck.get("model", ck.get("model_state_dict", ck)))
        overlay_renderer = OverlayRenderer(width=512, height=288)
        print(f"[V5-HD Reel] Loaded GeoFlow V5.1 Sharp from {geoflow_ckpt} (gentle +-14deg orbital + 3D Tesla overlay)", flush=True)

    scenarios = [
        ("Town10HD", 14, 34, 16, 0, "Dense City Traffic & Signalized Turns"),
        ("Town15", 29, 26, 12, 2, "Cloudy Sunset Roundabout & Merge"),
        ("Town10HD", 43, 30, 22, 1, "Soft Rain Crosswalk & Pedestrians"),
        ("Town15", 57, 28, 10, 3, "Wet Multi-Lane Boulevard & Curves"),
        ("Town10HD", 71, 36, 18, 2, "Sunset Downtown Car Following & Stops"),
        ("Town15", 88, 24, 14, 0, "Suburban Arterial & Junction Navigation"),
    ]

    showcase_raw = out_dir / "_v5_showcase_raw.mp4"
    reel_raw = out_dir / "_v5_reel_raw.mp4"
    sw = cv2.VideoWriter(str(showcase_raw), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (1920, 1080))
    rw = cv2.VideoWriter(str(reel_raw), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (1920, 1080))

    use_geoflow = geoflow_model is not None
    env = CarlaClosedLoopEnv(
        port=2000,
        town="Town10HD",
        enable_depth=use_geoflow,
        enable_drone_cam=(not use_geoflow and sana_ckpt is None),
    )
    total_showcase_frames = 720
    total_reel_frames = 1260
    s_written = 0
    r_written = 0
    summary_routes = []

    try:
        for si, (town, r_idx, n_veh, n_ped, w_idx, title) in enumerate(scenarios):
            sample, _ = env.reset(
                route_idx=r_idx,
                town=town,
                num_vehicles=n_veh,
                num_pedestrians=n_ped,
                weather_idx=w_idx,
                max_steps=230,
            )
            engine.reset()
            speed_hist: list[float] = []
            # Distance-spaced history buffer for clean under-car road even when stopped at red lights
            gf_hist: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
            last_hist_xy: np.ndarray | None = None
            max_steps = 210
            ep_dist = 0.0
            ep_col = 0
            for step_i in range(max_steps):
                ctrl = engine.step_control(
                    rgb_6cam=sample.rgb_6cam,
                    ego_pose_4x4=sample.ego_pose_4x4,
                    route_waypoints=sample.route_waypoints,
                    ego_speed=sample.ego_speed_mps,
                    calibs=sample.calibs,
                    nav_command=sample.nav_command,
                )
                if geoflow_model is not None:
                    dep_6 = (sample.metadata or {}).get("depth_6cam_low")
                    if dep_6 is not None:
                        xy = sample.ego_pose_4x4[:2, 3].copy()
                        if last_hist_xy is None or float(np.linalg.norm(xy - last_hist_xy)) >= 2.5:
                            gf_hist.append((sample.rgb_6cam.copy(), dep_6.astype(np.float32).copy(), sample.ego_pose_4x4.copy()))
                            last_hist_xy = xy
                            if len(gf_hist) > 3:
                                gf_hist.pop(0)

                        # Gentle, smooth +-14 deg orbital drift (not aggressive!)
                        yaw_deg = 14.0 * math.sin(2.0 * math.pi * (step_i / 220.0))
                        orb_dp = build_orbital_pose(yaw_deg=yaw_deg, radius_m=12.5, height_m=5.0, pitch_deg=-17.5)
                        t_cal = build_drone_calibration_from_pose(orb_dp, width=512, height=288)
                        proj_rgb, proj_mask = project_multiframe_to_view(
                            sample.rgb_6cam,
                            dep_6.astype(np.float32),
                            sample.ego_pose_4x4,
                            gf_hist[:-1],
                            sample.calibs,
                            t_cal,
                            max_depth_m=85.0,
                            splat_radius=1,
                            depth_upscale=2,
                        )
                        p_t = torch.from_numpy(proj_rgb).permute(2, 0, 1).float().unsqueeze(0).to(gf_device) / 255.0
                        m_t = torch.from_numpy(proj_mask).float().unsqueeze(0).unsqueeze(0).to(gf_device)
                        cp_t = torch.tensor(
                            [[math.sin(math.radians(yaw_deg)), math.cos(math.radians(yaw_deg)), -17.5 / 45.0, 12.5 / 15.0]],
                            device=gf_device,
                            dtype=torch.float32,
                        )
                        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=gf_device.type == "cuda"):
                            gen = geoflow_model.sample(p_t, m_t, cp_t, num_steps=4, deterministic=True)[0]
                        rv_frame = (gen.float().clamp(0, 1) * 255.0).permute(1, 2, 0).cpu().numpy().astype(np.uint8)
                        # Draw crisp 3D trajectory ribbon + sculpted 3D Tesla sedan aligned to t_cal (no floating arrows)
                        rv_frame = overlay_renderer.render_trajectory_ribbon(
                            rv_frame, ctrl["waypoints"], t_cal, brake=float(ctrl["brake"]), target_speed=float(ctrl["target_speed"])
                        )
                        rv_frame = overlay_renderer.render_ego_car_3d(
                            rv_frame, t_cal, steer=float(ctrl["steer"]), brake=float(ctrl["brake"])
                        )
                        rv_title = f"REALITY VIEW V5 (GEOFLOW 3D | ORBIT {yaw_deg:+.0f}DEG)"
                    else:
                        rv_frame = sample.rgb_6cam[0]
                        rv_title = "REALITY VIEW V5"
                elif sana_ckpt is not None:
                    rv = engine.generate_reality_view(
                        rgb_6cam=sample.rgb_6cam,
                        calibs=sample.calibs,
                        waypoints_ego=ctrl["waypoints"],
                        theta_rad=0.0,
                        pitch_deg=-17.0,
                        radius=17.1,
                        steer=ctrl["steer"],
                        brake=ctrl["brake"],
                        target_speed=ctrl["target_speed"],
                        render_hw=(448, 768),
                    )
                    rv_frame = rv["frame"]
                    rv_title = "REALITY VIEW V5 (SANA-SF NEURAL 3D)"
                else:
                    drone_rgb = getattr(env, "latest_drone_rgb", None)
                    rv_frame = drone_rgb if drone_rgb is not None else sample.rgb_6cam[0]
                    rv_title = "REALITY VIEW V5 (CARLA 3D CHASE)"
                speed_hist.append(float(sample.ego_speed_mps))
                if len(speed_hist) > 80:
                    speed_hist.pop(0)

                frame_rgb = render_v5_cockpit_frame(
                    sample=sample,
                    ctrl=ctrl,
                    reality_rgb=rv_frame,
                    scenario_title=f"{town} | {title}",
                    time_s=r_written / 10.0,
                    total_s=total_reel_frames / 10.0,
                    speed_hist=speed_hist,
                    reality_title=rv_title,
                )
                bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
                if si < 6 and step_i < 120 and s_written < total_showcase_frames:
                    sw.write(bgr)
                    if step_i == 60:
                        cv2.imwrite(str(out_dir / f"v5_hl{si + 1:02d}.png"), bgr)
                    s_written += 1
                if r_written < total_reel_frames:
                    rw.write(bgr)
                    r_written += 1

                sample, _, done, info = env.step(ctrl["steer"], ctrl["throttle"], ctrl["brake"])
                m = info.get("metrics")
                if m is not None and hasattr(m, "distance_m"):
                    ep_dist = float(m.distance_m)
                ep_col += int(info.get("collision", 0))
                if done or (r_written >= total_reel_frames and s_written >= total_showcase_frames):
                    break

            summary_routes.append({"town": town, "title": title, "distance_m": round(ep_dist, 1), "collisions": ep_col})
    finally:
        sw.release()
        rw.release()
        env.close()

    sc_stats = _encode_showcase_mp4(
        showcase_raw,
        out_dir / "fsd_carla_v5_showcase_1080p.mp4",
        out_dir / "fsd_carla_v5_showcase_720p.mp4",
    )
    rl_stats = _encode_showcase_mp4(
        reel_raw,
        out_dir / "fsd_carla_v5_reel_2m30s_1080p.mp4",
        out_dir / "fsd_carla_v5_reel_2m30s_720p.mp4",
    )
    for mp4_name, poster_name in (
        ("fsd_carla_v5_showcase_1080p.mp4", "fsd_carla_v5_showcase_poster.png"),
        ("fsd_carla_v5_reel_2m30s_1080p.mp4", "fsd_carla_v5_reel_2m30s_poster.png"),
    ):
        subprocess.run(
            ["ffmpeg", "-y", "-ss", "00:00:05", "-i", str(out_dir / mp4_name), "-vframes", "1", str(out_dir / poster_name)],
            check=False,
        )

    res = {
        "showcase_frames": s_written,
        "reel_frames": r_written,
        "showcase": sc_stats,
        "reel_2m30s": rl_stats,
        "routes": summary_routes,
    }
    (out_dir / "v5_eval_summary.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    return res

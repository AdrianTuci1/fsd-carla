"""FastAPI + WebSocket Split-Screen Live UI with 360 Reality View & Vector Space XAI Heatmaps."""

from __future__ import annotations

import asyncio
import base64
import json
import os
from contextlib import asynccontextmanager

import cv2
import numpy as np
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse

from inference.engine import AutonomousDrivingEngine
from inference.sim_backend import create_sim_backend

_STATE: dict = {}


def get_runtime() -> tuple[AutonomousDrivingEngine, object]:
    """Lazily initialize inference engine and simulation backend (Cloud Run cold-start safe)."""
    if "engine" not in _STATE:
        policy_ckpt = os.getenv("POLICY_CKPT")
        sana_ckpt = os.getenv("SANA_CKPT")
        dit_ckpt = os.getenv("DIT_CKPT")
        _STATE["engine"] = AutonomousDrivingEngine(
            policy_ckpt=policy_ckpt,
            sana_ckpt=sana_ckpt,
            dit_ckpt=dit_ckpt,
            use_tiny_stub=(policy_ckpt is None),
        )
        _STATE["backend"] = create_sim_backend()
        _STATE["current_frame"] = _STATE["backend"].reset(0)
        _STATE["theta_rad"] = 0.0
        _STATE["pitch_deg"] = -19.0
        _STATE["radius"] = 16.5
    return _STATE["engine"], _STATE["backend"]


@asynccontextmanager
async def lifespan(_app: FastAPI):
    if os.getenv("PRELOAD_ON_STARTUP", "0") == "1":
        get_runtime()
    yield
    _STATE.clear()


app = FastAPI(title="Vision-Only Autonomous Driving & 360 Reality View", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _encode_jpeg_b64(rgb: np.ndarray, quality: int = 75) -> str:
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        return ""
    return base64.b64encode(buf.tobytes()).decode("ascii")


def _stitch_6cam_grid(
    rgb_6cam: np.ndarray,
    cam_attn_maps: np.ndarray | None = None,
    show_xai: bool = False,
) -> np.ndarray:
    """Tile 6 cameras [6, H, W, 3] into a 2x3 preview grid with optional XAI attention heatmaps."""
    thumbs = []
    for idx in range(min(6, rgb_6cam.shape[0])):
        thumb = cv2.resize(rgb_6cam[idx], (256, 144), interpolation=cv2.INTER_AREA)
        if show_xai and cam_attn_maps is not None and idx < cam_attn_maps.shape[0]:
            heat = cv2.resize(cam_attn_maps[idx], (256, 144), interpolation=cv2.INTER_CUBIC)
            heat_u8 = np.clip(heat * 255.0, 0, 255).astype(np.uint8)
            heat_bgr = cv2.applyColorMap(heat_u8, cv2.COLORMAP_JET)
            heat_rgb = cv2.cvtColor(heat_bgr, cv2.COLOR_BGR2RGB)
            thumb = cv2.addWeighted(thumb, 0.62, heat_rgb, 0.38, 0.0)
        thumbs.append(thumb)
    row1 = np.hstack(thumbs[:3])
    row2 = np.hstack(thumbs[3:6])
    return np.vstack([row1, row2])


def _render_bev_semantic_rgb(bev_probs: np.ndarray) -> np.ndarray:
    """Colorize [4..8, G, G] Vector Space semantic probabilities."""
    c_dim, g, w = bev_probs.shape
    canvas = np.full((g, w, 3), 12, dtype=np.uint8)
    canvas[bev_probs[3] > 0.35] = (34, 72, 128)    # Drivable corridor
    if c_dim >= 8:
        canvas[bev_probs[7] > 0.40] = (195, 235, 255)  # Crosswalk
        canvas[bev_probs[5] > 0.40] = (230, 236, 245)  # Dashed lane
        canvas[bev_probs[6] > 0.40] = (255, 210, 45)   # Solid lane
    if c_dim >= 5:
        canvas[bev_probs[4] > 0.45] = (255, 115, 25)  # Construction zone
    canvas[bev_probs[2] > 0.45] = (245, 165, 35)   # Obstacles
    canvas[bev_probs[0] > 0.45] = (235, 65, 65)    # Vehicles
    canvas[bev_probs[1] > 0.45] = (235, 65, 225)   # Pedestrians
    return cv2.resize(canvas, (256, 256), interpolation=cv2.INTER_NEAREST)


@app.get("/healthz")
def healthz() -> dict:
    return {"status": "ok"}


@app.get("/readyz")
def readyz() -> dict:
    engine, backend = get_runtime()
    return {
        "status": "ready",
        "device": str(engine.device),
        "has_trained_sana": engine.has_trained_sana,
        "has_trained_dit": engine.has_trained_dit,
        "scenarios": backend.scenario_names,
    }


@app.get("/api/status")
def api_status() -> JSONResponse:
    engine, backend = get_runtime()
    return JSONResponse(
        {
            "device": str(engine.device),
            "has_trained_sana": engine.has_trained_sana,
            "has_trained_dit": engine.has_trained_dit,
            "scenarios": backend.scenario_names,
            "theta_rad": _STATE.get("theta_rad", 0.0),
            "pitch_deg": _STATE.get("pitch_deg", -19.0),
            "radius": _STATE.get("radius", 16.5),
        }
    )


@app.post("/api/sim/reset")
def api_sim_reset(clip_idx: int = 0) -> JSONResponse:
    engine, backend = get_runtime()
    engine.reset()
    _STATE["current_frame"] = backend.reset(clip_idx)
    return JSONResponse({"status": "reset", "clip_idx": clip_idx, "clip_id": _STATE["current_frame"].clip_id})


@app.get("/", response_class=HTMLResponse)
def index() -> str:
    return _SPLIT_SCREEN_HTML


@app.websocket("/ws/stream")
async def ws_stream(websocket: WebSocket) -> None:
    await websocket.accept()
    engine, backend = get_runtime()
    theta_rad = float(_STATE.get("theta_rad", 0.0))
    pitch_deg = float(_STATE.get("pitch_deg", -19.0))
    radius = float(_STATE.get("radius", 16.5))
    auto_orbit = False
    paused = False
    show_xai = True
    render_res = "480p"
    frame_sample = _STATE.get("current_frame") or backend.reset(0)
    cached_ctrl: dict | None = None
    dirty_frame = True

    try:
        while True:
            while True:
                try:
                    raw = await asyncio.wait_for(websocket.receive_text(), timeout=0.005)
                    msg = json.loads(raw)
                    if "theta_rad" in msg:
                        theta_rad = float(msg["theta_rad"])
                        _STATE["theta_rad"] = theta_rad
                    if "pitch_deg" in msg:
                        pitch_deg = float(np.clip(float(msg["pitch_deg"]), -82.0, -6.0))
                        _STATE["pitch_deg"] = pitch_deg
                    if "radius" in msg:
                        radius = float(np.clip(float(msg["radius"]), 4.5, 22.0))
                        _STATE["radius"] = radius
                    if "auto_orbit" in msg:
                        auto_orbit = bool(msg["auto_orbit"])
                    if "paused" in msg:
                        paused = bool(msg["paused"])
                    if "show_xai" in msg:
                        show_xai = bool(msg["show_xai"])
                        dirty_frame = True
                    if msg.get("render_res") in ("480p", "720p"):
                        render_res = str(msg["render_res"])
                        dirty_frame = True
                    act = msg.get("action")
                    if act in ("reset", "select_clip"):
                        engine.reset()
                        frame_sample = backend.reset(int(msg.get("clip_idx", 0)))
                        _STATE["current_frame"] = frame_sample
                        dirty_frame = True
                    elif act == "seek":
                        target_fi = int(msg.get("frame_idx", 0))
                        if abs(target_fi - getattr(backend, "frame_idx", 0)) > 2:
                            engine.reset()
                        frame_sample = backend.seek(target_fi)
                        _STATE["current_frame"] = frame_sample
                        dirty_frame = True
                except asyncio.TimeoutError:
                    break

            if auto_orbit:
                theta_rad = (theta_rad + 0.05) % (2.0 * np.pi)

            if cached_ctrl is None or dirty_frame or not paused:
                cached_ctrl = engine.step_control(
                    rgb_6cam=frame_sample.rgb_6cam,
                    ego_pose_4x4=frame_sample.ego_pose_4x4,
                    route_waypoints=frame_sample.route_waypoints,
                    ego_speed=frame_sample.ego_speed_mps,
                    calibs=frame_sample.calibs,
                    return_xai=show_xai,
                )
                dirty_frame = False
            ctrl = cached_ctrl

            hd_render = ((720, 1280) if render_res == "720p" else (480, 854)) if (engine.has_trained_sana and engine.device.type == "cuda") else None
            rv = engine.generate_reality_view(
                rgb_6cam=frame_sample.rgb_6cam,
                calibs=frame_sample.calibs,
                waypoints_ego=ctrl["waypoints"],
                theta_rad=theta_rad,
                pitch_deg=pitch_deg,
                radius=radius,
                steer=ctrl["steer"],
                brake=ctrl["brake"],
                target_speed=ctrl["target_speed"],
                ego_pose_4x4=frame_sample.ego_pose_4x4,
                depth_6cam=frame_sample.depth_6cam,
                render_hw=hd_render,
            )
            rv_frame = rv["frame"]
            front_pip = cv2.resize(frame_sample.rgb_6cam[0], (320, 180), interpolation=cv2.INTER_AREA)
            cams_grid = _stitch_6cam_grid(
                frame_sample.rgb_6cam, cam_attn_maps=ctrl["cam_attn_maps"], show_xai=show_xai
            )
            bev_rgb = _render_bev_semantic_rgb(ctrl["bev_semantic_probs"])

            ctrl_ms = ctrl["perception_ms"] + ctrl["policy_pid_ms"]
            payload = {
                "clip_id": frame_sample.clip_id,
                "clip_idx": int(getattr(backend, "clip_idx", 0)),
                "scenarios": backend.scenario_names,
                "frame_idx": int(getattr(backend, "frame_idx", frame_sample.frame_idx)),
                "num_frames": int(getattr(backend, "num_frames", 1)),
                "town": frame_sample.town,
                "theta_rad": round(theta_rad, 4),
                "pitch_deg": round(pitch_deg, 1),
                "radius": round(radius, 2),
                "speed_mps": round(frame_sample.ego_speed_mps, 2),
                "target_speed_mps": round(ctrl["target_speed"], 2),
                "steer": round(ctrl["steer"], 3),
                "throttle": round(ctrl["throttle"], 3),
                "brake": round(ctrl["brake"], 3),
                "stop_prob": round(ctrl["stop_prob"], 3),
                "waypoints": np.round(ctrl["waypoints"], 2).tolist(),
                "route": np.round(frame_sample.route_waypoints, 2).tolist(),
                "xai": {
                    "show_xai": show_xai,
                    "safety_reason": ctrl.get("safety_reason", "CLEAR"),
                    "tl_state": ctrl["tl_state"],
                    "tl_conf": round(ctrl["tl_conf"], 2),
                    "tl_dist_m": round(ctrl["tl_dist_m"], 1),
                    "hazard_obstacle": round(float(ctrl["hazard_probs"][0]), 2),
                    "hazard_pedestrian": round(float(ctrl["hazard_probs"][1]), 2),
                    "top_policy_anchors": ctrl["top_policy_anchors"],
                },
                "latency": {
                    "perception_ms": round(ctrl["perception_ms"], 1),
                    "policy_pid_ms": round(ctrl["policy_pid_ms"], 1),
                    "reality_view_ms": round(rv["reality_view_ms"], 1),
                    "overlay_ms": round(rv["overlay_ms"], 2),
                    "reality_fps": round(rv["fps"], 1),
                    "reality_mode": rv["mode"],
                    "render_res": render_res,
                    "vram_mb": rv.get("vram_mb", 0.0),
                    "control_fps": round(1000.0 / max(ctrl_ms, 1.0), 1),
                },
                "reality_b64": _encode_jpeg_b64(rv_frame, quality=84),
                "front_b64": _encode_jpeg_b64(front_pip, quality=80),
                "cams_b64": _encode_jpeg_b64(cams_grid, quality=72),
                "bev_b64": _encode_jpeg_b64(bev_rgb, quality=80),
            }
            await websocket.send_text(json.dumps(payload))

            if not paused:
                frame_sample = backend.step(ctrl["steer"], ctrl["throttle"], ctrl["brake"])
                _STATE["current_frame"] = frame_sample
                dirty_frame = True

            await asyncio.sleep(0.016 if not paused else 0.03)
    except WebSocketDisconnect:
        return


_SPLIT_SCREEN_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>FSD-CARLA | DashSplat 3-DOF Reality View (SANA-SF)</title>
<style>
  :root { --bg: #070a10; --glass: rgba(13, 18, 28, 0.72); --border: rgba(255, 255, 255, 0.12); --accent: #38d7ff; --text: #f1f5f9; --muted: #94a3b8; }
  * { box-sizing: border-box; user-select: none; }
  html, body { margin: 0; padding: 0; width: 100%; height: 100%; overflow: hidden; background: var(--bg); color: var(--text); font-family: -apple-system, BlinkMacSystemFont, "SF Pro Display", Inter, system-ui, sans-serif; }
  .viewport { position: relative; width: 100vw; height: 100vh; background: radial-gradient(circle at 50% 45%, #121a2a 0%, #06090f 85%); }
  #rv-img { width: 100%; height: 100%; object-fit: cover; display: block; cursor: grab; touch-action: none; -webkit-user-drag: none; }
  #rv-img:active { cursor: grabbing; }
  .glass { background: var(--glass); backdrop-filter: blur(16px); -webkit-backdrop-filter: blur(16px); border: 1px solid var(--border); border-radius: 14px; box-shadow: 0 12px 36px rgba(0, 0, 0, 0.45); }

  /* Top-Left Tesla Cluster */
  .tesla-cluster { position: absolute; top: 16px; left: 16px; padding: 14px 18px; min-width: 256px; z-index: 10; }
  .cluster-top { display: flex; align-items: baseline; justify-content: space-between; gap: 16px; }
  .speed-num { font-size: 46px; font-weight: 700; line-height: 1; letter-spacing: -1.5px; color: #fff; }
  .speed-unit { font-size: 12px; color: var(--muted); font-weight: 600; margin-left: 4px; }
  .gears { display: flex; gap: 10px; font-size: 13px; font-weight: 700; color: #475569; letter-spacing: 0.5px; }
  .gears .active { color: #f8fafc; }
  .fsd-row { display: flex; align-items: center; gap: 8px; margin-top: 10px; flex-wrap: wrap; }
  .ap-dot { width: 18px; height: 18px; border-radius: 50%; border: 2.5px solid var(--accent); display: inline-flex; align-items: center; justify-content: center; font-size: 9px; font-weight: 800; color: var(--accent); box-shadow: 0 0 10px rgba(56, 215, 255, 0.55); }
  .badge { background: rgba(56, 215, 255, 0.14); color: var(--accent); padding: 3px 9px; border-radius: 999px; font-size: 11px; font-weight: 600; border: 1px solid rgba(56, 215, 255, 0.25); }
  .badge.red { background: rgba(244, 63, 94, 0.24); color: #fda4af; border-color: rgba(244, 63, 94, 0.4); }
  .badge.green { background: rgba(34, 197, 94, 0.2); color: #86efac; border-color: rgba(34, 197, 94, 0.35); }
  .badge.yellow { background: rgba(245, 158, 11, 0.24); color: #fcd34d; border-color: rgba(245, 158, 11, 0.4); }
  .subline { margin-top: 8px; font-size: 11px; color: var(--muted); display: flex; justify-content: space-between; gap: 10px; }

  /* Top-Right Compact PiP Dashcam */
  .pip-card { position: absolute; top: 16px; right: 16px; width: 312px; padding: 10px; z-index: 10; transition: opacity 0.2s; }
  .pip-tabs { display: flex; gap: 4px; margin-bottom: 8px; align-items: center; justify-content: space-between; }
  .pip-tabs button { flex: 1; padding: 4px 6px; font-size: 11px; border-radius: 7px; }
  .pip-media { width: 100%; border-radius: 9px; background: #05070c; overflow: hidden; }
  .pip-media img, .pip-media canvas { width: 100%; height: 170px; object-fit: cover; display: block; border-radius: 9px; }
  .pip-show-btn { position: absolute; top: 16px; right: 16px; z-index: 10; display: none; padding: 8px 12px; border-radius: 10px; }

  /* Bottom DashSplat Timeline & 3-DOF Dock */
  .dock { position: absolute; left: 50%; bottom: 16px; transform: translateX(-50%); width: min(94vw, 980px); padding: 10px 14px; z-index: 10; display: flex; flex-direction: column; gap: 8px; }
  .scrub-row { display: flex; align-items: center; gap: 10px; }
  input[type="range"]#scrubber { flex: 1; accent-color: var(--accent); cursor: pointer; height: 5px; }
  .ctrl-row { display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 8px; }
  .btn-group { display: flex; flex-wrap: wrap; gap: 6px; align-items: center; }
  button, select { background: rgba(25, 34, 52, 0.85); color: var(--text); border: 1px solid var(--border); border-radius: 8px; padding: 5px 10px; font-size: 11px; font-weight: 500; cursor: pointer; }
  button:hover, button.active { border-color: var(--accent); color: var(--accent); }
  .meta-pill { font-size: 11px; color: var(--muted); font-variant-numeric: tabular-nums; }
  .hidden { display: none !important; }
</style>
</head>
<body>
<div class="viewport">
  <img id="rv-img" alt="Interactive 3-DOF 3DGS Reality View" />

  <!-- Top-Left Tesla Cluster -->
  <div class="glass tesla-cluster">
    <div class="cluster-top">
      <div><span class="speed-num" id="spd-kmh">0</span><span class="speed-unit">KM/H</span></div>
      <div class="gears"><span>P</span><span>R</span><span>N</span><span class="active">D</span></div>
    </div>
    <div class="fsd-row">
      <span class="ap-dot" title="FSD Autopilot">FSD</span>
      <span id="tl-badge" class="badge">TL: NONE</span>
      <span id="haz-badge" class="badge green">CLEAR</span>
      <span id="status-badge" class="badge">SYNC</span>
    </div>
    <div class="subline">
      <span id="clip-label">-</span>
      <span id="ctrl-label">Steer +0.00</span>
    </div>
  </div>

  <!-- Top-Right Corner Dashcam PiP (Default: small Front camera) -->
  <div id="pip-card" class="glass pip-card">
    <div class="pip-tabs">
      <button id="tab-front" class="active" onclick="setPip('front')">Front</button>
      <button id="tab-cams" onclick="setPip('cams')">6-Cam</button>
      <button id="tab-bev" onclick="setPip('bev')">BEV</button>
      <button onclick="togglePip(false)">Hide</button>
    </div>
    <div class="pip-media">
      <img id="front-img" alt="Front Dashcam" />
      <img id="cams-img" class="hidden" alt="6 Cameras" />
      <canvas id="bev" class="hidden" width="256" height="256"></canvas>
    </div>
  </div>
  <button id="pip-show-btn" class="glass pip-show-btn" onclick="togglePip(true)">Show Cam</button>

  <!-- Bottom DashSplat Scrubber & 3-DOF Camera Dock -->
  <div class="glass dock">
    <div class="scrub-row">
      <button id="play-btn" onclick="togglePause()">Pause</button>
      <input id="scrubber" type="range" min="0" max="1" value="0" oninput="onScrub(this.value)" />
      <span class="meta-pill" id="frame-label">0 / 0</span>
      <select id="clip-select" onchange="selectClip(this.value)"></select>
    </div>
    <div class="ctrl-row">
      <div class="btn-group">
        <button onclick="setCam(0, -16, 16.5)">Chase -16°</button>
        <button onclick="setCam(0, -22, 17.5)">Orbit -22°</button>
        <button onclick="setCam(0, -58, 20.5)">High -58°</button>
        <button onclick="setCam(90, -20, 16.5)">Side 90°</button>
        <button onclick="setCam(180, -20, 16.5)">Front 180°</button>
        <button id="orbit-btn" onclick="toggleOrbit()">Auto-Orbit</button>
        <button id="res-btn" onclick="toggleRes()">480p</button>
        <button id="xai-btn" class="active" onclick="toggleXai()">XAI</button>
      </div>
      <div class="meta-pill">
        <span id="theta-label">θ=0° Pitch=-19° R=16.5m</span> &nbsp;|&nbsp; <span id="m-rv">3DGS: - ms</span>
      </div>
    </div>
  </div>
</div>

<script>
const proto = location.protocol === 'https:' ? 'wss://' : 'ws://';
const ws = new WebSocket(proto + location.host + '/ws/stream');
let theta = 0.0, pitchDeg = -19.0, radius = 16.5, dragging = false, lastX = 0, lastY = 0;
let autoOrbit = false, paused = false, showXai = true, pipMode = 'front', scrubbing = false, renderRes = '480p';

const rvImg = document.getElementById('rv-img');
const frontImg = document.getElementById('front-img');
const camsImg = document.getElementById('cams-img');
const bevCanvas = document.getElementById('bev');
const bev = bevCanvas.getContext('2d');
const bevBg = new Image();
const scrubber = document.getElementById('scrubber');
const clipSelect = document.getElementById('clip-select');

function sendCam() {
  ws.send(JSON.stringify({ theta_rad: theta, pitch_deg: pitchDeg, radius: radius }));
}

rvImg.addEventListener('pointerdown', (e) => { dragging = true; lastX = e.clientX; lastY = e.clientY; rvImg.setPointerCapture(e.pointerId); });
rvImg.addEventListener('pointermove', (e) => {
  if (!dragging) return;
  const dx = e.clientX - lastX, dy = e.clientY - lastY;
  lastX = e.clientX; lastY = e.clientY;
  theta = (theta - dx * 0.01 + 2 * Math.PI) % (2 * Math.PI);
  pitchDeg = Math.max(-82.0, Math.min(-6.0, pitchDeg - dy * 0.25));
  sendCam();
});
rvImg.addEventListener('pointerup', () => { dragging = false; });
rvImg.addEventListener('wheel', (e) => {
  e.preventDefault();
  radius = Math.max(4.5, Math.min(22.0, radius + e.deltaY * 0.01));
  sendCam();
}, { passive: false });

function setCam(deg, pDeg, rad) { theta = (deg * Math.PI) / 180.0; pitchDeg = pDeg; radius = rad; sendCam(); }
function toggleOrbit() {
  autoOrbit = !autoOrbit;
  document.getElementById('orbit-btn').classList.toggle('active', autoOrbit);
  ws.send(JSON.stringify({ auto_orbit: autoOrbit }));
}
function togglePause() {
  paused = !paused;
  document.getElementById('play-btn').textContent = paused ? 'Play' : 'Pause';
  ws.send(JSON.stringify({ paused }));
}
function onScrub(val) {
  ws.send(JSON.stringify({ action: 'seek', frame_idx: Number(val) }));
}
function selectClip(idx) {
  ws.send(JSON.stringify({ action: 'select_clip', clip_idx: Number(idx) }));
}
function toggleXai() {
  showXai = !showXai;
  document.getElementById('xai-btn').classList.toggle('active', showXai);
  ws.send(JSON.stringify({ show_xai: showXai }));
}
function toggleRes() {
  renderRes = renderRes === '480p' ? '720p' : '480p';
  const btn = document.getElementById('res-btn');
  btn.textContent = renderRes;
  btn.classList.toggle('active', renderRes === '720p');
  ws.send(JSON.stringify({ render_res: renderRes }));
}
function setPip(mode) {
  pipMode = mode;
  ['front', 'cams', 'bev'].forEach((m) => {
    document.getElementById('tab-' + m).classList.toggle('active', m === mode);
  });
  frontImg.classList.toggle('hidden', mode !== 'front');
  camsImg.classList.toggle('hidden', mode !== 'cams');
  bevCanvas.classList.toggle('hidden', mode !== 'bev');
}
function togglePip(show) {
  document.getElementById('pip-card').classList.toggle('hidden', !show);
  document.getElementById('pip-show-btn').style.display = show ? 'none' : 'block';
}

function egoToBevPx(ex, ey) {
  return [((24.0 - ey) / 48.0) * 255.0, ((48.0 - ex) / 64.0) * 255.0];
}
function drawBEV(route, wps, stopProb, anchors, bevB64) {
  bevBg.onload = () => {
    bev.clearRect(0, 0, 256, 256);
    bev.drawImage(bevBg, 0, 0, 256, 256);
    const [ex, ey] = egoToBevPx(0, 0);
    bev.strokeStyle = '#f59e0b'; bev.lineWidth = 2; bev.setLineDash([4, 4]); bev.beginPath();
    bev.moveTo(ex, ey);
    route.forEach(([px, py]) => { const [cx, cy] = egoToBevPx(px, py); bev.lineTo(cx, cy); });
    bev.stroke(); bev.setLineDash([]);
    bev.strokeStyle = stopProb > 0.5 ? '#f43f5e' : '#38d7ff'; bev.lineWidth = 3; bev.beginPath();
    bev.moveTo(ex, ey);
    wps.forEach(([px, py]) => { const [cx, cy] = egoToBevPx(px, py); bev.lineTo(cx, cy); });
    bev.stroke();
    if (showXai && anchors) {
      anchors.forEach(([ax, ay, w]) => {
        const [cx, cy] = egoToBevPx(ax, ay);
        bev.strokeStyle = 'rgba(255,255,255,0.85)'; bev.lineWidth = 1.5;
        bev.beginPath(); bev.arc(cx, cy, 4 + w * 25, 0, Math.PI * 2); bev.stroke();
      });
    }
    bev.fillStyle = '#e6edf7'; bev.fillRect(ex - 5, ey - 9, 10, 18);
  };
  bevBg.src = 'data:image/jpeg;base64,' + bevB64;
}

ws.onopen = () => { document.getElementById('status-badge').textContent = 'LIVE'; };
ws.onclose = () => { document.getElementById('status-badge').textContent = 'OFFLINE'; };
ws.onmessage = (ev) => {
  const d = JSON.parse(ev.data);
  rvImg.src = 'data:image/jpeg;base64,' + d.reality_b64;
  if (d.front_b64) frontImg.src = 'data:image/jpeg;base64,' + d.front_b64;
  camsImg.src = 'data:image/jpeg;base64,' + d.cams_b64;

  document.getElementById('spd-kmh').textContent = Math.round(d.speed_mps * 3.6);
  document.getElementById('clip-label').textContent = `${d.town} | ${d.clip_id}`;
  document.getElementById('ctrl-label').textContent = `Steer ${d.steer.toFixed(2)} | Brk ${d.brake.toFixed(2)}`;
  document.getElementById('theta-label').textContent = `θ=${Math.round((d.theta_rad * 180) / Math.PI)}° Pitch=${d.pitch_deg.toFixed(0)}° R=${d.radius.toFixed(1)}m`;
  const vramTxt = d.latency.vram_mb > 0 ? ` | ${(d.latency.vram_mb / 1024).toFixed(2)}GB` : '';
  document.getElementById('m-rv').textContent = `${(d.latency.reality_mode || 'sana_sf').toUpperCase()} ${d.latency.render_res || '480p'}: ${d.latency.reality_view_ms} ms (${d.latency.reality_fps} FPS${vramTxt})`;

  if (d.num_frames > 0) {
    scrubber.max = Math.max(0, d.num_frames - 1);
    scrubber.value = d.frame_idx;
    document.getElementById('frame-label').textContent = `${d.frame_idx} / ${d.num_frames}`;
  }
  if (d.scenarios && clipSelect.options.length !== d.scenarios.length) {
    clipSelect.innerHTML = '';
    d.scenarios.forEach((name, idx) => {
      const opt = document.createElement('option');
      opt.value = idx; opt.textContent = name;
      clipSelect.appendChild(opt);
    });
    clipSelect.value = d.clip_idx || 0;
  }

  if (d.xai) {
    const tl = document.getElementById('tl-badge');
    tl.textContent = `TL: ${d.xai.tl_state} (${Math.round(d.xai.tl_conf * 100)}%)`;
    tl.className = 'badge ' + (d.xai.tl_state === 'RED' ? 'red' : d.xai.tl_state === 'GREEN' ? 'green' : d.xai.tl_state === 'YELLOW' ? 'yellow' : '');

    const haz = document.getElementById('haz-badge');
    const sr = d.xai.safety_reason || 'CLEAR';
    const ped = d.xai.hazard_pedestrian > 0.5 || sr === 'PEDESTRIAN_IN_PATH';
    const obs = d.xai.hazard_obstacle > 0.5 || sr === 'OBSTACLE_IN_PATH';
    haz.textContent = sr !== 'CLEAR' ? sr : (ped ? 'PEDESTRIAN' : obs ? 'OBSTACLE' : 'CLEAR');
    haz.className = 'badge ' + (sr !== 'CLEAR' || ped || obs ? 'red' : 'green');
    if (pipMode === 'bev') drawBEV(d.route, d.waypoints, d.stop_prob, d.xai.top_policy_anchors, d.bev_b64);
  }
};
</script>
</body>
</html>"""

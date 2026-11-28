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
from fastapi.responses import HTMLResponse, JSONResponse

from inference.engine import AutonomousDrivingEngine
from inference.sim_backend import create_sim_backend

_STATE: dict = {}


def get_runtime() -> tuple[AutonomousDrivingEngine, object]:
    """Lazily initialize inference engine and simulation backend (Cloud Run cold-start safe)."""
    if "engine" not in _STATE:
        policy_ckpt = os.getenv("POLICY_CKPT")
        dit_ckpt = os.getenv("DIT_CKPT")
        _STATE["engine"] = AutonomousDrivingEngine(
            policy_ckpt=policy_ckpt,
            dit_ckpt=dit_ckpt,
            use_tiny_stub=(policy_ckpt is None),
        )
        _STATE["backend"] = create_sim_backend()
        _STATE["current_frame"] = _STATE["backend"].reset(0)
        _STATE["theta_rad"] = 0.0
    return _STATE["engine"], _STATE["backend"]


@asynccontextmanager
async def lifespan(_app: FastAPI):
    if os.getenv("PRELOAD_ON_STARTUP", "0") == "1":
        get_runtime()
    yield
    _STATE.clear()


app = FastAPI(title="Vision-Only Autonomous Driving & 360 Reality View", lifespan=lifespan)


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
        "has_trained_dit": engine.has_trained_dit,
        "scenarios": backend.scenario_names,
    }


@app.get("/api/status")
def api_status() -> JSONResponse:
    engine, backend = get_runtime()
    return JSONResponse(
        {
            "device": str(engine.device),
            "has_trained_dit": engine.has_trained_dit,
            "scenarios": backend.scenario_names,
            "theta_rad": _STATE.get("theta_rad", 0.0),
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
    auto_orbit = False
    paused = False
    show_xai = True
    frame_sample = _STATE.get("current_frame") or backend.reset(0)
    cached_chunk: list[np.ndarray] = []
    chunk_cursor = 0
    last_rv_ms = 0.0
    last_ov_ms = 0.0

    try:
        while True:
            while True:
                try:
                    raw = await asyncio.wait_for(websocket.receive_text(), timeout=0.005)
                    msg = json.loads(raw)
                    if "theta_rad" in msg:
                        theta_rad = float(msg["theta_rad"])
                        _STATE["theta_rad"] = theta_rad
                        cached_chunk = []
                    if "auto_orbit" in msg:
                        auto_orbit = bool(msg["auto_orbit"])
                    if "paused" in msg:
                        paused = bool(msg["paused"])
                    if "show_xai" in msg:
                        show_xai = bool(msg["show_xai"])
                    if msg.get("action") == "reset":
                        engine.reset()
                        frame_sample = backend.reset(int(msg.get("clip_idx", 0)))
                        cached_chunk = []
                except asyncio.TimeoutError:
                    break

            if auto_orbit and not paused:
                theta_rad = (theta_rad + 0.06) % (2.0 * np.pi)
                cached_chunk = []

            ctrl = engine.step_control(
                rgb_6cam=frame_sample.rgb_6cam,
                ego_pose_4x4=frame_sample.ego_pose_4x4,
                route_waypoints=frame_sample.route_waypoints,
                ego_speed=frame_sample.ego_speed_mps,
                calibs=frame_sample.calibs,
                return_xai=show_xai,
            )

            if not cached_chunk or chunk_cursor >= len(cached_chunk):
                rv = engine.generate_reality_chunk(
                    rgb_6cam=frame_sample.rgb_6cam,
                    depth_6cam=frame_sample.depth_6cam,
                    calibs=frame_sample.calibs,
                    vector_tokens=ctrl["vector_tokens"],
                    theta_rad=theta_rad,
                    waypoints_ego=ctrl["waypoints"],
                    steer=ctrl["steer"],
                    brake=ctrl["brake"],
                    target_speed=ctrl["target_speed"],
                )
                cached_chunk = rv["frames"]
                chunk_cursor = 0
                last_rv_ms = rv["reality_view_ms"]
                last_ov_ms = rv["overlay_ms"]

            rv_frame = cached_chunk[chunk_cursor]
            chunk_cursor += 1
            cams_grid = _stitch_6cam_grid(
                frame_sample.rgb_6cam, cam_attn_maps=ctrl["cam_attn_maps"], show_xai=show_xai
            )
            bev_rgb = _render_bev_semantic_rgb(ctrl["bev_semantic_probs"])

            ctrl_ms = ctrl["perception_ms"] + ctrl["policy_pid_ms"]
            payload = {
                "clip_id": frame_sample.clip_id,
                "town": frame_sample.town,
                "theta_rad": round(theta_rad, 4),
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
                    "reality_view_ms": round(last_rv_ms, 1),
                    "overlay_ms": round(last_ov_ms, 2),
                    "control_fps": round(1000.0 / max(ctrl_ms, 1.0), 1),
                },
                "reality_b64": _encode_jpeg_b64(rv_frame, quality=80),
                "cams_b64": _encode_jpeg_b64(cams_grid, quality=72),
                "bev_b64": _encode_jpeg_b64(bev_rgb, quality=80),
            }
            await websocket.send_text(json.dumps(payload))

            if not paused:
                frame_sample = backend.step(ctrl["steer"], ctrl["throttle"], ctrl["brake"])
                _STATE["current_frame"] = frame_sample

            await asyncio.sleep(0.03)
    except WebSocketDisconnect:
        return


_SPLIT_SCREEN_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>FSD-CARLA | Vision-Only Autonomous Driving & 360 Reality View</title>
<style>
  :root { --bg: #0b0f17; --card: #131a26; --border: #243044; --accent: #38d7ff; --text: #e6edf7; --muted: #8b9bb4; }
  * { box-sizing: border-box; }
  body { margin: 0; font-family: Inter, system-ui, sans-serif; background: var(--bg); color: var(--text); }
  header { display: flex; justify-content: space-between; align-items: center; padding: 12px 20px; border-bottom: 1px solid var(--border); background: #0e141f; }
  h1 { font-size: 16px; margin: 0; letter-spacing: 0.3px; }
  .pills { display: flex; gap: 8px; align-items: center; }
  .badge { background: rgba(56,215,255,0.14); color: var(--accent); padding: 4px 10px; border-radius: 999px; font-size: 12px; font-weight: 600; }
  .badge.red { background: rgba(244,63,94,0.22); color: #fb7185; }
  .badge.green { background: rgba(34,197,94,0.2); color: #4ade80; }
  .badge.yellow { background: rgba(245,158,11,0.22); color: #fbbf24; }
  .grid { display: grid; grid-template-columns: 1fr 1.35fr; gap: 14px; padding: 14px; height: calc(100vh - 54px); }
  .col { display: flex; flex-direction: column; gap: 14px; min-height: 0; }
  .panel { background: var(--card); border: 1px solid var(--border); border-radius: 12px; padding: 12px; display: flex; flex-direction: column; min-height: 0; }
  .panel-title { font-size: 12px; text-transform: uppercase; letter-spacing: 0.8px; color: var(--muted); margin-bottom: 8px; display: flex; justify-content: space-between; }
  img.feed { width: 100%; border-radius: 8px; object-fit: contain; background: #070a10; user-select: none; -webkit-user-drag: none; }
  #rv-img { cursor: grab; touch-action: none; flex: 1; max-height: 68vh; }
  #rv-img:active { cursor: grabbing; }
  canvas#bev { width: 100%; height: 240px; background: #070a10; border-radius: 8px; }
  .controls { display: flex; flex-wrap: wrap; gap: 8px; margin-top: 10px; align-items: center; }
  button { background: #1d2738; color: var(--text); border: 1px solid var(--border); border-radius: 8px; padding: 6px 12px; font-size: 12px; cursor: pointer; }
  button:hover, button.active { border-color: var(--accent); color: var(--accent); }
  .hud { display: grid; grid-template-columns: repeat(5, 1fr); gap: 8px; margin-top: 10px; }
  .metric { background: #0d131d; border: 1px solid var(--border); border-radius: 8px; padding: 8px; text-align: center; }
  .metric .k { font-size: 11px; color: var(--muted); }
  .metric .v { font-size: 15px; font-weight: 600; color: var(--accent); margin-top: 2px; }
</style>
</head>
<body>
<header>
  <h1>Vision-Only Autonomous Driving &amp; Interactive 3D Reality View</h1>
  <div class="pills">
    <span id="tl-badge" class="badge">TL: NONE</span>
    <span id="haz-badge" class="badge">CLEAR</span>
    <span id="status-badge" class="badge">Connecting...</span>
  </div>
</header>
<div class="grid">
  <div class="col">
    <div class="panel">
      <div class="panel-title"><span>6 Cameras + XAI Attention</span><span id="clip-label">-</span></div>
      <img id="cams-img" class="feed" alt="6 cameras" />
    </div>
    <div class="panel" style="flex:1;">
      <div class="panel-title"><span>Vector Space BEV (Veh/Ped/Obs + Policy XAI)</span><span id="ctrl-label">Steer 0.00 | Brake 0.00</span></div>
      <canvas id="bev" width="256" height="256"></canvas>
    </div>
  </div>
  <div class="panel">
    <div class="panel-title">
      <span>Interactive 360° Reality View (Drag horizontally to orbit)</span>
      <span id="theta-label">θ = 0°</span>
    </div>
    <img id="rv-img" class="feed" alt="Reality View 360" />
    <div class="controls">
      <button onclick="setDeg(0)">Chase 0°</button>
      <button onclick="setDeg(45)">Front-Left 45°</button>
      <button onclick="setDeg(90)">Side 90°</button>
      <button onclick="setDeg(180)">Front 180°</button>
      <button onclick="toggleOrbit()">Auto-Orbit</button>
      <button id="xai-btn" class="active" onclick="toggleXai()">XAI Heatmap: ON</button>
      <button onclick="togglePause()">Pause / Play</button>
      <button onclick="resetSim()">Reset Clip</button>
    </div>
    <div class="hud">
      <div class="metric"><div class="k">Perception</div><div class="v" id="m-perc">-</div></div>
      <div class="metric"><div class="k">Policy + PID</div><div class="v" id="m-pol">-</div></div>
      <div class="metric"><div class="k">Reality Chunk</div><div class="v" id="m-rv">-</div></div>
      <div class="metric"><div class="k">Overlay</div><div class="v" id="m-ov">-</div></div>
      <div class="metric"><div class="k">Speed</div><div class="v" id="m-spd">-</div></div>
    </div>
  </div>
</div>
<script>
const proto = location.protocol === 'https:' ? 'wss://' : 'ws://';
const ws = new WebSocket(proto + location.host + '/ws/stream');
let theta = 0.0, dragging = false, lastX = 0, autoOrbit = false, paused = false, showXai = true;

const rvImg = document.getElementById('rv-img');
const camsImg = document.getElementById('cams-img');
const bev = document.getElementById('bev').getContext('2d');
const bevBg = new Image();

rvImg.addEventListener('pointerdown', (e) => { dragging = true; lastX = e.clientX; rvImg.setPointerCapture(e.pointerId); });
rvImg.addEventListener('pointermove', (e) => {
  if (!dragging) return;
  const dx = e.clientX - lastX; lastX = e.clientX;
  theta = (theta - dx * 0.01 + 2 * Math.PI) % (2 * Math.PI);
  ws.send(JSON.stringify({ theta_rad: theta }));
});
rvImg.addEventListener('pointerup', () => { dragging = false; });

function setDeg(d) { theta = (d * Math.PI) / 180.0; ws.send(JSON.stringify({ theta_rad: theta })); }
function toggleOrbit() { autoOrbit = !autoOrbit; ws.send(JSON.stringify({ auto_orbit: autoOrbit })); }
function togglePause() { paused = !paused; ws.send(JSON.stringify({ paused })); }
function resetSim() { ws.send(JSON.stringify({ action: 'reset', clip_idx: Math.floor(Math.random() * 4) })); }
function toggleXai() {
  showXai = !showXai;
  const btn = document.getElementById('xai-btn');
  btn.textContent = showXai ? 'XAI Heatmap: ON' : 'XAI Heatmap: OFF';
  btn.classList.toggle('active', showXai);
  ws.send(JSON.stringify({ show_xai: showXai }));
}

function egoToBevPx(ex, ey) {
  const row = ((48.0 - ex) / 64.0) * 255.0;
  const col = ((24.0 - ey) / 48.0) * 255.0;
  return [col, row];
}

function drawBEV(route, wps, stopProb, anchors, bevB64) {
  bevBg.onload = () => {
    bev.clearRect(0, 0, 256, 256);
    bev.drawImage(bevBg, 0, 0, 256, 256);
    const [ex, ey] = egoToBevPx(0, 0);

    // Route (amber dashed)
    bev.strokeStyle = '#f59e0b'; bev.lineWidth = 2; bev.setLineDash([4, 4]); bev.beginPath();
    bev.moveTo(ex, ey);
    route.forEach(([px, py]) => { const [cx, cy] = egoToBevPx(px, py); bev.lineTo(cx, cy); });
    bev.stroke(); bev.setLineDash([]);

    // Predicted waypoints (cyan/red)
    bev.strokeStyle = stopProb > 0.5 ? '#f43f5e' : '#38d7ff'; bev.lineWidth = 3; bev.beginPath();
    bev.moveTo(ex, ey);
    wps.forEach(([px, py]) => { const [cx, cy] = egoToBevPx(px, py); bev.lineTo(cx, cy); });
    bev.stroke();

    // Top XAI policy attention anchors (white rings)
    if (showXai && anchors) {
      anchors.forEach(([ax, ay, w]) => {
        const [cx, cy] = egoToBevPx(ax, ay);
        bev.strokeStyle = 'rgba(255, 255, 255, 0.85)';
        bev.lineWidth = 1.5;
        bev.beginPath(); bev.arc(cx, cy, 4 + w * 25, 0, Math.PI * 2); bev.stroke();
      });
    }

    // Ego box
    bev.fillStyle = '#e6edf7'; bev.fillRect(ex - 5, ey - 9, 10, 18);
  };
  bevBg.src = 'data:image/jpeg;base64,' + bevB64;
}

ws.onopen = () => { document.getElementById('status-badge').textContent = 'LIVE STREAM'; };
ws.onclose = () => { document.getElementById('status-badge').textContent = 'DISCONNECTED'; };
ws.onmessage = (ev) => {
  const d = JSON.parse(ev.data);
  rvImg.src = 'data:image/jpeg;base64,' + d.reality_b64;
  camsImg.src = 'data:image/jpeg;base64,' + d.cams_b64;
  document.getElementById('clip-label').textContent = `${d.town} | ${d.clip_id}`;
  document.getElementById('theta-label').textContent = `θ = ${Math.round((d.theta_rad * 180) / Math.PI)}°`;
  document.getElementById('ctrl-label').textContent = `Steer ${d.steer.toFixed(2)} | Throttle ${d.throttle.toFixed(2)} | Brake ${d.brake.toFixed(2)}`;
  document.getElementById('m-perc').textContent = `${d.latency.perception_ms} ms`;
  document.getElementById('m-pol').textContent = `${d.latency.policy_pid_ms} ms`;
  document.getElementById('m-rv').textContent = `${d.latency.reality_view_ms} ms`;
  document.getElementById('m-ov').textContent = `${d.latency.overlay_ms} ms`;
  document.getElementById('m-spd').textContent = `${d.speed_mps} m/s`;

  if (d.xai) {
    const tl = document.getElementById('tl-badge');
    tl.textContent = `TL: ${d.xai.tl_state} (${Math.round(d.xai.tl_conf * 100)}%, ${d.xai.tl_dist_m}m)`;
    tl.className = 'badge ' + (d.xai.tl_state === 'RED' ? 'red' : d.xai.tl_state === 'GREEN' ? 'green' : d.xai.tl_state === 'YELLOW' ? 'yellow' : '');

    const haz = document.getElementById('haz-badge');
    const sr = d.xai.safety_reason || 'CLEAR';
    const ped = d.xai.hazard_pedestrian > 0.5 || sr === 'PEDESTRIAN_IN_PATH';
    const obs = d.xai.hazard_obstacle > 0.5 || sr === 'OBSTACLE_IN_PATH';
    haz.textContent = sr !== 'CLEAR' ? `SHIELD: ${sr}` : (ped ? 'PEDESTRIAN NEAR' : obs ? 'OBSTACLE IN PATH' : 'PATH CLEAR');
    haz.className = 'badge ' + (sr !== 'CLEAR' || ped || obs ? 'red' : 'green');
    drawBEV(d.route, d.waypoints, d.stop_prob, d.xai.top_policy_anchors, d.bev_b64);
  }
};
</script>
</body>
</html>"""

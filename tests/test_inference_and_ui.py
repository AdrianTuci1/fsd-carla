"""Tests for Inference Engine (with XAI), ReplayKinematicBackend, and FastAPI + WebSocket Split-Screen UI."""

from __future__ import annotations

from fastapi.testclient import TestClient

from inference.app_ui import app
from inference.engine import AutonomousDrivingEngine
from inference.sim_backend import ReplayKinematicBackend
from eval.render_decision_video import BEVVisualSmoother, render_cockpit_frame
from models.pid_controller import ControlCommand
from models.safety_shield import SafetyOutput


def test_engine_xai_and_replay_backend() -> None:
    engine = AutonomousDrivingEngine(use_tiny_stub=True, device="cpu")
    backend = ReplayKinematicBackend(dataset_kind="synthetic")
    frame = backend.reset(0)

    ctrl = engine.step_control(
        rgb_6cam=frame.rgb_6cam,
        ego_pose_4x4=frame.ego_pose_4x4,
        route_waypoints=frame.route_waypoints,
        ego_speed=frame.ego_speed_mps,
        calibs=frame.calibs,
        return_xai=True,
    )
    assert ctrl["waypoints"].shape == (8, 2)
    assert -1.0 <= ctrl["steer"] <= 1.0
    assert ctrl["bev_semantic_probs"].shape == (8, 256, 256)
    assert ctrl["voxel_occ_probs"].shape == (8, 128, 128)
    assert ctrl["tl_state"] in ("NONE", "GREEN", "YELLOW", "RED")
    assert ctrl["sign_state"] in ("NONE", "STOP", "CONSTRUCTION", "SPEED_LIMIT", "YIELD")
    assert ctrl["cam_attn_maps"] is not None and ctrl["cam_attn_maps"].shape[0] == 6
    assert ctrl["safety_reason"] in ("CLEAR", "RED_LIGHT", "STOP_SIGN", "PEDESTRIAN_IN_PATH", "OBSTACLE_IN_PATH", "WORK_ZONE")
    assert len(ctrl["top_policy_anchors"]) == 10

    chunk = engine.generate_reality_chunk(
        rgb_6cam=frame.rgb_6cam,
        depth_6cam=frame.depth_6cam,
        calibs=frame.calibs,
        vector_tokens=ctrl["vector_tokens"],
        theta_rad=0.7,
        waypoints_ego=ctrl["waypoints"],
        steer=ctrl["steer"],
        brake=ctrl["brake"],
        target_speed=ctrl["target_speed"],
        chunk_frames=8,
    )
    assert len(chunk["frames"]) == 8
    assert chunk["frames"][0].shape == (288, 512, 3)

    rv = engine.generate_reality_view(
        rgb_6cam=frame.rgb_6cam,
        calibs=frame.calibs,
        waypoints_ego=ctrl["waypoints"],
        theta_rad=1.5,
        pitch_deg=-65.0,
        radius=14.0,
        steer=ctrl["steer"],
        brake=ctrl["brake"],
        target_speed=ctrl["target_speed"],
        ego_pose_4x4=frame.ego_pose_4x4,
        depth_6cam=frame.depth_6cam,
    )
    assert rv["frame"].shape == (288, 512, 3)
    assert rv["fps"] > 0.0


def test_fastapi_endpoints_and_websocket_xai_stream(monkeypatch) -> None:
    monkeypatch.setenv("SIM_BACKEND", "synthetic")
    with TestClient(app) as client:
        assert client.get("/healthz").status_code == 200
        assert client.get("/readyz").status_code == 200
        assert "DashSplat 3-DOF Reality View" in client.get("/").text

        with client.websocket_connect("/ws/stream") as ws:
            ws.send_json({"theta_rad": 1.25, "pitch_deg": -45.0, "radius": 13.5, "show_xai": True, "action": "seek", "frame_idx": 5})
            msg = ws.receive_json()
            assert "reality_b64" in msg and len(msg["reality_b64"]) > 100
            assert "front_b64" in msg and len(msg["front_b64"]) > 100
            assert "cams_b64" in msg and len(msg["cams_b64"]) > 100
            assert "bev_b64" in msg and len(msg["bev_b64"]) > 50
            assert msg["frame_idx"] == 5
            assert abs(msg["pitch_deg"] - (-45.0)) < 1e-3
            assert abs(msg["radius"] - 13.5) < 1e-3
            assert msg["xai"]["tl_state"] in ("NONE", "GREEN", "YELLOW", "RED")
            assert len(msg["xai"]["top_policy_anchors"]) == 10
            assert len(msg["waypoints"]) == 8


def test_render_cockpit_frame_shape() -> None:
    import numpy as np

    backend = ReplayKinematicBackend(dataset_kind="synthetic")
    frame = backend.reset(0)
    smoother = BEVVisualSmoother(alpha=0.65)
    sm_sem, sm_vox = smoother.smooth(
        np.zeros((8, 256, 256), dtype=np.float32),
        np.ones((8, 128, 128), dtype=np.float32) * 0.6,
    )
    hd = render_cockpit_frame(
        frame=frame,
        rgb_6cam=frame.rgb_6cam,
        pred_sem_probs=sm_sem,
        pred_waypoints=frame.expert_waypoints,
        raw_target_speed=5.5,
        tl_probs=np.array([0.1, 0.1, 0.1, 0.7], dtype=np.float32),
        tl_dist_m=14.2,
        safe_out=SafetyOutput(target_speed=2.5, stop_prob=0.7, reason="RED_LIGHT", min_hazard_dist_m=14.2),
        cmd=ControlCommand(steer=0.25, throttle=0.0, brake=0.8),
        lookahead_pt=frame.expert_waypoints[2],
        scenario_title="Synthetic Smoke",
        split_tag="Test",
        time_s=1.2,
        total_s=60.0,
        sign_probs=np.array([0.1, 0.7, 0.1, 0.05, 0.05], dtype=np.float32),
        sign_dist_m=11.0,
        pred_vox_probs=sm_vox,
    )
    assert hd.shape == (1080, 1920, 3)
    assert hd.dtype == np.uint8

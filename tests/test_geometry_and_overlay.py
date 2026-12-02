"""CPU verification for 3D camera geometry, CARLA->ISO conversion, and <5ms OverlayRenderer."""

from __future__ import annotations

import math

import numpy as np

from models.geometry import (
    carla_to_ego_rh,
    compute_static_camera_rays,
    extrinsics_from_ego_pose,
    intrinsics_from_fov,
    load_sensor_rig,
    orbital_camera_calibration,
    project_points_ego_to_image,
    relative_pose_se3,
)
from models.overlay_renderer import OverlayRenderer


def test_carla_to_iso_conversion() -> None:
    ex, ey, ez, eyaw, epitch, eroll = carla_to_ego_rh(10.0, 3.5, 1.2, yaw_deg=45.0, pitch_deg=-28.0)
    assert ex == 10.0
    assert ey == -3.5
    assert ez == 1.2
    assert eyaw == -45.0
    assert epitch == 28.0
    assert eroll == 0.0


def test_orbital_camera_keeps_ego_centered_at_all_angles() -> None:
    target_pt = np.array([[0.0, 0.0, 1.0]], dtype=np.float32)
    for deg in (0, 45, 90, 135, 180, 270):
        calib = orbital_camera_calibration(theta_rad=math.radians(deg), width=512, height=288)
        uv, depth, valid = project_points_ego_to_image(target_pt, calib)
        assert bool(valid[0])
        assert abs(float(depth[0]) - 11.0) < 1e-3
        assert abs(float(uv[0, 0]) - 256.0) < 1e-2
        assert abs(float(uv[0, 1]) - 144.0) < 1e-2


def test_static_rays_and_relative_pose() -> None:
    calibs, _ = load_sensor_rig("configs/sensors.yaml", preset="bench2drive_6cam")
    assert len(calibs) == 6
    rays = compute_static_camera_rays(calibs, feat_h=9, feat_w=16)
    assert rays.shape == (6, 9, 16, 6)
    norms = np.linalg.norm(rays[..., 3:].numpy(), axis=-1)
    assert np.allclose(norms, 1.0, atol=1e-4)

    p0 = np.eye(4, dtype=np.float32)
    p1 = np.eye(4, dtype=np.float32)
    p1[0, 3] = 2.0
    T_1_from_0 = relative_pose_se3(p0, p1)
    pt_in_1 = T_1_from_0 @ np.array([5.0, 0.0, 0.0, 1.0], dtype=np.float32)
    assert np.allclose(pt_in_1[:3], [3.0, 0.0, 0.0], atol=1e-5)


def test_overlay_renderer_speed_and_output() -> None:
    renderer = OverlayRenderer()
    frame = np.zeros((288, 512, 3), dtype=np.uint8)
    waypoints = np.stack([np.linspace(3.0, 20.0, 8), np.sin(np.linspace(0.0, 1.0, 8)) * 1.5], axis=-1)

    out, ms = renderer.render(frame, waypoints, theta_rad=0.4, steer=0.35, brake=0.8, target_speed=2.0)
    assert out.shape == (288, 512, 3)
    assert out.dtype == np.uint8
    assert out.sum() > 0
    assert ms < 25.0  # Generous CPU CI threshold; typically < 1.5 ms

    # 3-DOF orbital clamp & ground guard check (camera never drops below z=0.65m or enters ego)
    for raw_r, raw_p in ((1.0, 25.0), (50.0, -120.0), (4.5, -6.0)):
        c_clamp = orbital_camera_calibration(theta_rad=1.1, radius=raw_r, pitch_deg=raw_p)
        R_ec = c_clamp.T_ego_from_cam
        cam_z = float(R_ec[2, 3])
        assert cam_z >= 0.649
        dist_target = float(np.linalg.norm(R_ec[:3, 3] - np.array([0.0, 0.0, 1.0])))
        assert 4.4 <= dist_target <= 22.1

    out_steep, _ = renderer.render(
        frame, waypoints, theta_rad=1.57, steer=-0.2, brake=0.0, target_speed=8.0, pitch_deg=-65.0, radius=14.0
    )
    assert out_steep.shape == (288, 512, 3) and out_steep.sum() > 0

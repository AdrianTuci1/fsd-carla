"""CPU-only dry-run forward/loss/XAI checks for Modules 1, 2, 3, PID, and Audit (ZERO training)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from eval.explainability_audit import run_vector_space_audit
from models.backbone import MultiCamBackbone
from models.decision_policy import DecisionPolicy
from models.geometry import compute_static_camera_rays, load_sensor_rig
from models.pid_controller import PurePursuitPID
from models.reality_view_dit import FrozenCausalVAE, RealityViewDiT
from models.safety_shield import SafetyShield
from models.vector_space import SimpleBEVProjector, VectorSpaceEncoder, expand_legacy_bev_state_dict


def test_simple_bev_projection_and_safety_shield() -> None:
    # Verify exact SimpleBEV projection sign: point directly ahead of CAM_FRONT maps to (grid_x≈0, grid_y≈0)
    proj = SimpleBEVProjector(in_channels=8, bev_channels=16, grid_size=128)
    # Row corresponding to x≈15.5m (from x_max=48 to x_min=-16), col corresponding to y≈0m, z_idx=2 (1.25m)
    row_x15 = int(round((48.0 - 15.5) / 64.0 * 127))
    col_y0 = 64
    gx, gy = proj.proj_grid[0, 2, row_x15, col_y0].tolist()
    assert abs(gx) < 0.05 and abs(gy) < 0.2
    assert float(proj.proj_valid[0, 2, row_x15, col_y0]) == 1.0

    # Verify SafetyShield brakes on RED_LIGHT, STOP_SIGN, WORK_ZONE, and PEDESTRIAN_IN_PATH
    shield = SafetyShield()
    wps = np.stack([np.linspace(2.0, 16.0, 8), np.zeros(8)], axis=-1)
    clear_bev = np.zeros((8, 256, 256), dtype=np.float32)

    out_red = shield.filter_controls(
        wps, target_speed=10.0, stop_prob=0.1, bev_semantic_probs=clear_bev,
        tl_probs=np.array([0.05, 0.05, 0.05, 0.85]), tl_dist_m=6.0,
    )
    assert out_red.reason == "RED_LIGHT"
    assert out_red.target_speed == 0.0 and out_red.stop_prob >= 0.9

    out_stop = shield.filter_controls(
        wps, target_speed=10.0, stop_prob=0.1, bev_semantic_probs=clear_bev,
        tl_probs=np.array([0.85, 0.05, 0.05, 0.05]), tl_dist_m=-1.0,
        sign_probs=np.array([0.05, 0.85, 0.05, 0.03, 0.02]), sign_dist_m=5.0,
    )
    assert out_stop.reason == "STOP_SIGN"
    assert out_stop.target_speed == 0.0

    r_x4_256 = int(round((48.0 - 4.0) / 64.0 * 255))
    c_y0_256 = int(round((24.0 - 0.0) / 48.0 * 255))
    ped_bev = np.zeros((8, 256, 256), dtype=np.float32)
    ped_bev[1, r_x4_256 - 3 : r_x4_256 + 4, c_y0_256 - 3 : c_y0_256 + 4] = 0.9
    out_ped = shield.filter_controls(
        wps, target_speed=10.0, stop_prob=0.1, bev_semantic_probs=ped_bev,
        tl_probs=np.array([0.8, 0.1, 0.05, 0.05]), tl_dist_m=-1.0,
    )
    assert out_ped.reason == "PEDESTRIAN_IN_PATH"
    assert out_ped.target_speed == 0.0 and out_ped.stop_prob >= 0.9

    # Reject isolated 2-px flat road reflection when elevated 3D voxels are empty
    r_x8_256 = int(round((48.0 - 8.0) / 64.0 * 255))
    noise_bev = np.zeros((8, 256, 256), dtype=np.float32)
    noise_bev[2, r_x8_256 : r_x8_256 + 2, c_y0_256] = 0.9
    zero_vox = np.zeros((8, 128, 128), dtype=np.float32)
    out_noise = shield.filter_controls(
        wps, target_speed=10.0, stop_prob=0.1, bev_semantic_probs=noise_bev,
        tl_probs=np.array([0.9, 0.05, 0.03, 0.02]), tl_dist_m=-1.0, voxel_occ_probs=zero_vox,
    )
    assert out_noise.reason == "CLEAR"

    # Trigger OBSTACLE_IN_PATH for >=6-px cluster confirmed by elevated 3D voxel occupancy (Z > 0.5m)
    obs_bev = np.zeros((8, 256, 256), dtype=np.float32)
    obs_bev[2, r_x8_256 - 2 : r_x8_256 + 2, c_y0_256 - 1 : c_y0_256 + 2] = 0.9
    r_x8_128 = int(round((48.0 - 8.0) / 64.0 * 127))
    c_y0_128 = int(round((24.0 - 0.0) / 48.0 * 127))
    elev_vox = np.zeros((8, 128, 128), dtype=np.float32)
    elev_vox[2, r_x8_128 - 1 : r_x8_128 + 2, c_y0_128 - 1 : c_y0_128 + 2] = 0.8
    out_obs = shield.filter_controls(
        wps, target_speed=10.0, stop_prob=0.1, bev_semantic_probs=obs_bev,
        tl_probs=np.array([0.9, 0.05, 0.03, 0.02]), tl_dist_m=-1.0, voxel_occ_probs=elev_vox,
    )
    assert out_obs.reason == "OBSTACLE_IN_PATH"

    # Catch pedestrian stepping off curb at x=12.0m, y=1.75m (outside narrow +-1.15m corridor, inside +-2.0m)
    r_ped = int(round((48.0 - 12.0) / 64.0 * 255))
    c_ped = int(round((24.0 - 1.75) / 48.0 * 255))
    curb_ped_bev = np.zeros((8, 256, 256), dtype=np.float32)
    curb_ped_bev[1, r_ped - 1 : r_ped + 2, c_ped - 1 : c_ped + 2] = 0.80
    out_curb_ped = shield.filter_controls(
        wps, target_speed=10.0, stop_prob=0.1, bev_semantic_probs=curb_ped_bev,
        tl_probs=np.array([0.9, 0.05, 0.03, 0.02]), tl_dist_m=-1.0, voxel_occ_probs=zero_vox,
    )
    assert out_curb_ped.reason == "PEDESTRIAN_IN_PATH"

    # Reject elongated curb-fringe pedestrian smudge (40px long x 3px wide, borderline prob 0.60)
    smudge_ped_bev = np.zeros((8, 256, 256), dtype=np.float32)
    smudge_ped_bev[1, r_ped - 20 : r_ped + 20, c_ped - 1 : c_ped + 2] = 0.60
    out_smudge = shield.filter_controls(
        wps, target_speed=10.0, stop_prob=0.1, bev_semantic_probs=smudge_ped_bev,
        tl_probs=np.array([0.9, 0.05, 0.03, 0.02]), tl_dist_m=-1.0, voxel_occ_probs=zero_vox,
    )
    assert out_smudge.reason == "CLEAR"

    # Verify legacy 5-ch -> 8-ch weight expansion preserves channels 0..4 verbatim
    w5 = torch.arange(5 * 4 * 3 * 3, dtype=torch.float32).reshape(5, 4, 3, 3)
    b5 = torch.tensor([0.1, 0.2, 0.3, 0.4, 0.5])
    exp = expand_legacy_bev_state_dict({"vector_space.bev_unet.sem_up.3.weight": w5, "vector_space.bev_unet.sem_up.3.bias": b5})
    assert exp["vector_space.bev_unet.sem_up.3.weight"].shape == (8, 4, 3, 3)
    assert exp["vector_space.bev_unet.sem_up.3.bias"].shape == (8,)
    assert torch.equal(exp["vector_space.bev_unet.sem_up.3.weight"][:5], w5)
    assert torch.equal(exp["vector_space.bev_unet.sem_up.3.bias"][:5], b5)


def test_module1_vector_space_perception_and_xai() -> None:
    calibs, _ = load_sensor_rig("configs/sensors.yaml")
    backbone = MultiCamBackbone(name="tiny_stub", out_dim=64, pretrained=False)
    vs = VectorSpaceEncoder(
        num_queries=64, d_model=64, n_layers=2, n_heads=4, temporal_frames=4,
        bev_grid_size=128, bev_out_size=256, voxel_z_bins=8,
    )

    imgs = torch.rand(2, 4, 6, 3, 288, 512)
    feats = backbone(imgs.reshape(8, 6, 3, 288, 512))
    assert feats.shape == (8, 6, 64, 9, 16)

    rays = compute_static_camera_rays(calibs, 9, 16)
    rel_poses = torch.eye(4).view(1, 1, 4, 4).expand(2, 4, 4, 4).clone()
    rel_poses[:, 1:, 0, 3] = -0.5

    feats_seq = feats.reshape(2, 4, 6, 64, 9, 16)
    nav_map = torch.ones(2, 1, 128, 128)
    tokens, cam_attn = vs(feats_seq, rays, rel_poses_step=rel_poses, return_attn=True, nav_map=nav_map)
    assert tokens.shape == (2, 64, 64)
    assert cam_attn.shape == (2, 6, 9, 16)
    assert float(cam_attn.min()) >= 0.0 and float(cam_attn.max()) <= 1.0001

    front_hr = torch.rand(2, 3, 576, 1024)
    perc = vs.predict_perception(tokens, front_cam_feats=feats_seq[:, -1, 0], front_rgb=front_hr)
    assert perc["bev_semantic_logits"].shape == (2, 8, 256, 256)
    assert perc["bev_velocity"].shape == (2, 2, 128, 128)
    assert perc["voxel_occ_logits"].shape == (2, 8, 128, 128)
    assert perc["tl_logits"].shape == (2, 4)
    assert perc["sign_logits"].shape == (2, 5)
    assert perc["tl_dist"].shape == (2, 1)
    assert perc["hazard_logits"].shape == (2, 2)
    assert perc["semantic_tokens"].shape == (2, 3, 64)

    dummy_batch = {
        "bev_semantic": torch.zeros(2, 8, 256, 256),
        "bev_velocity": torch.zeros(2, 2, 128, 128),
        "bev_vel_mask": torch.ones(2, 1, 128, 128),
        "voxel_occ": torch.zeros(2, 8, 128, 128),
        "traffic_light_state": torch.tensor([1, 3], dtype=torch.long),
        "traffic_light_dist": torch.tensor([[20.0], [14.0]]),
        "sign_state": torch.tensor([1, 2], dtype=torch.long),
        "sign_dist": torch.tensor([[12.0], [18.0]]),
        "hazard_flags": torch.tensor([[0.0, 1.0], [1.0, 0.0]]),
    }
    p_loss, p_metrics = vs.compute_perception_loss(perc, dummy_batch)
    assert torch.isfinite(p_loss)
    assert "loss_tl" in p_metrics and "loss_sign" in p_metrics and "loss_voxel_occ" in p_metrics

    # V4 checks: BEVDepth lifting + 2D TL/Ped heatmap loss + ConvNeXt Stride-4 FPN (72x128)
    vs_v4 = VectorSpaceEncoder(
        num_queries=64, d_model=64, n_layers=1, n_heads=4, temporal_frames=4,
        bev_grid_size=128, bev_out_size=256, voxel_z_bins=8, in_feat_dim=64,
        lift_channels=32, use_depth_lifting=True,
    )
    f_stride4 = torch.rand(1, 1, 6, 64, 72, 128)
    rays_s4 = compute_static_camera_rays(calibs, 72, 128)
    t_v4 = vs_v4(f_stride4, rays_s4, nav_map=nav_map[:1])
    p_v4 = vs_v4.predict_perception(t_v4, front_cam_feats=f_stride4[:, -1, 0], front_rgb=front_hr[:1])
    assert "tl_2d_logits" in p_v4 and "ped_2d_logits" in p_v4 and "depth_logits" in p_v4
    v4_batch = {
        k: v[:1] for k, v in dummy_batch.items()
    }
    v4_batch["depth_6cam_low"] = torch.full((1, 6, 72, 128), 12.0)
    v4_batch["tl_2d_hm"] = torch.zeros(1, 3, 24, 64)
    v4_batch["ped_2d_hm"] = torch.zeros(1, 1, 24, 64)
    v4_loss, v4_m = vs_v4.compute_perception_loss(p_v4, v4_batch)
    assert torch.isfinite(v4_loss) and "loss_depth" in v4_m and "loss_tl_2d" in v4_m

    import importlib.util
    if importlib.util.find_spec("timm") is not None:
        bb_s4 = MultiCamBackbone(name="convnext_tiny", out_dim=128, pretrained=False, fpn_stride=4)
        f_bb4 = bb_s4(torch.rand(1, 6, 3, 288, 512))
        assert f_bb4.shape == (1, 6, 128, 72, 128)

    # Streaming inference step with SE(3) BEV warping
    vs.temporal_queue.reset()
    s1 = vs.encode_single_frame(feats_seq[:, -1], rays, nav_map=nav_map, use_streaming_temporal=True)
    s2 = vs.encode_single_frame(
        feats_seq[:, -1], rays, nav_map=nav_map, T_curr_from_prev=rel_poses[:, 1], use_streaming_temporal=True
    )
    assert s1.shape == (2, 64, 64)
    assert s2.shape == (2, 64, 64)


def test_module2_decision_policy_with_xai_and_pid() -> None:
    vs_tokens = torch.randn(2, 34, 64)  # 32 spatial + 2 TL/hazard tokens
    route = torch.randn(2, 10, 2)
    speed = torch.tensor([[6.0], [0.2]])
    gt_wp = torch.randn(2, 8, 2)
    gt_spd = torch.tensor([[7.0], [0.0]])
    gt_stop = torch.tensor([[0.0], [1.0]])

    for mode in ("transformer", "flow"):
        policy = DecisionPolicy(d_model=64, n_layers=2, n_heads=4, mode=mode, flow_steps=2)
        out = policy(vs_tokens, route, speed, num_vs_tokens=32, return_attn=True)
        assert out["waypoints"].shape == (2, 8, 2)
        assert out["target_speed"].shape == (2, 1)
        assert out["stop_logit"].shape == (2, 1)
        assert out["policy_query_attn"].shape == (2, 32)

        loss, metrics = policy.compute_loss(vs_tokens, route, speed, gt_wp, gt_spd, gt_stop)
        assert torch.isfinite(loss)
        assert "loss_wp" in metrics

    pid = PurePursuitPID()
    wps = np.stack([np.linspace(2.0, 16.0, 8), np.linspace(0.0, 2.0, 8)], axis=-1)
    cmd_turn = pid.step(wps, target_speed=8.0, current_speed=4.0, stop_prob=0.1)
    assert -1.0 <= cmd_turn.steer <= 1.0
    assert cmd_turn.steer > 0.0

    cmd_stop = pid.step(wps, target_speed=0.0, current_speed=4.0, stop_prob=0.9)
    assert cmd_stop.throttle == 0.0 and cmd_stop.brake == 1.0


def test_module3_reality_view_dit_flow_and_distill() -> None:
    vae = FrozenCausalVAE(backend="stub", latent_channels=16)
    dit = RealityViewDiT(
        preset="tiny",
        in_channels=16,
        vector_space_dim=64,
        num_cameras=6,
        patch_size=(1, 2, 2),
        latent_h=36,
        latent_w=64,
        chunk_frames=8,
    )

    frames = torch.rand(1, 3, 8, 288, 512)
    x1 = vae.encode(frames)
    cam_lat = torch.randn(1, 6, 16, 36, 64)
    vs_tok = torch.randn(1, 32, 64)
    theta = torch.tensor([[0.0, 1.0]]).unsqueeze(1).expand(1, 8, 2)
    last_lat = torch.randn(1, 16, 1, 36, 64)
    mask = torch.ones(1, 1, 8, 288, 512)

    assert torch.isfinite(dit.rectified_flow_loss(x1, cam_lat, vs_tok, theta, last_latent=last_lat, valid_mask=mask))
    assert torch.isfinite(dit.shortcut_distill_loss(dit, x1, cam_lat, vs_tok, theta, last_latent=last_lat, target_steps=4))
    sampled = dit.sample(cam_lat, vs_tok, theta, latent_shape=(1, 16, 8, 36, 64), last_latent=last_lat, num_steps=2)
    assert vae.decode(sampled).shape == (1, 3, 8, 288, 512)


def test_explainability_audit_pipeline(tmp_path: Path) -> None:
    report = run_vector_space_audit(
        policy_ckpt=None,
        dataset="synthetic",
        max_clips=1,
        output_dir=str(tmp_path / "audit"),
    )
    assert "val_veh_iou" in report["metrics"]
    assert "val_tl_acc" in report["metrics"]
    assert "drop_front" in report["camera_ablations"]
    assert (tmp_path / "audit" / "audit_report.json").is_file()
    assert (tmp_path / "audit" / "xai_sample_00.png").is_file()

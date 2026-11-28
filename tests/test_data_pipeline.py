"""Tests for existing-dataset adapters (Bench2Drive bounding_boxes + TL, nuScenes, Synthetic) & BEV rasterizer."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from data_pipeline.adapters.bench2drive import Bench2DriveAdapter
from data_pipeline.adapters.nuscenes import NUSCENES_CAMS, NuScenesAdapter
from data_pipeline.adapters.synthetic import SyntheticDrivingAdapter
from data_pipeline.bev_targets import rasterize_bev_targets
from data_pipeline.dataset import PolicyWindowDataset, RealityViewChunkDataset
from data_pipeline.orbital_synthesizer import PseudoOrbitalSynthesizer, make_heldout_nvs_pair


def _write_dummy_jpg(path: Path, color: tuple[int, int, int]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    img = np.full((72, 128, 3), color, dtype=np.uint8)
    cv2.imwrite(str(path), img)


def test_bench2drive_v004_adapter_with_boxes_and_traffic_lights(tmp_path: Path) -> None:
    for clip_name in ("ScenarioA_Town01_Route01_Weather01", "ScenarioB_Town05_Route02_Weather02"):
        cdir = tmp_path / clip_name
        annos = []
        for idx in range(6):
            stem = f"{idx:05d}"
            for cam in ("FRONT", "FRONT_LEFT", "FRONT_RIGHT", "BACK", "BACK_LEFT", "BACK_RIGHT"):
                _write_dummy_jpg(cdir / "rgb" / cam / f"{stem}.jpg", (80, 100, 120))
                d_dir = cdir / "depth" / cam
                d_dir.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(d_dir / f"{stem}.npz", depth=np.full((72, 128), 12.0, dtype=np.float32))
            annos.append(
                {
                    "x": float(idx) * 1.2,
                    "y": 0.0,
                    "theta": 0.0,
                    "speed": 6.0,
                    "steer": 0.0,
                    "throttle": 0.4,
                    "brake": 0.0,
                    "traffic_light_state": "Red" if idx >= 3 else "Green",
                    "traffic_light_dist": 15.0,
                    "bounding_boxes": [
                        {
                            "class": "vehicle",
                            "position": [12.0, 0.0, 0.5],
                            "extent": [2.2, 0.9, 0.7],
                            "speed": 5.0,
                        },
                        {
                            "class": "pedestrian",
                            "position": [9.0, 1.8, 0.8],
                            "extent": [0.3, 0.3, 0.85],
                            "speed": 1.2,
                        },
                        {
                            "class": "traffic_cone_obstacle",
                            "type_id": "static.prop.constructioncone",
                            "position": [16.0, -1.0, 0.4],
                            "extent": [0.4, 0.4, 0.4],
                        },
                        {
                            "class": "traffic_sign",
                            "type_id": "traffic.stop",
                            "position": [14.0, -2.5, 2.1],
                            "extent": [0.5, 0.1, 0.5],
                            "affects_ego": True,
                        },
                    ],
                }
            )
        with open(cdir / "results.json", "w", encoding="utf-8") as f:
            json.dump(annos, f)

    train_ad = Bench2DriveAdapter(tmp_path, split="train")
    val_ad = Bench2DriveAdapter(tmp_path, split="val")
    assert len(train_ad.clips) == 1
    assert len(val_ad.clips) == 1

    frames = val_ad.load_clip(val_ad.clips[0])
    assert len(frames) == 6
    assert frames[0].traffic_light_state == 1  # Green
    assert frames[4].traffic_light_state == 3  # Red
    assert frames[0].sign_state == 1           # STOP sign
    assert len(frames[0].agents) == 3
    assert frames[0].hazard_obstacle == 1.0
    assert frames[0].hazard_pedestrian == 1.0

    # Verify lazy loading + PolicyWindowDataset on-the-fly decoding (+ high-res front + 3D voxels)
    lazy_frames = val_ad.load_clip(val_ad.clips[0], lazy=True)
    assert lazy_frames[0].rgb_6cam is None
    assert lazy_frames[0].load_rgb_6cam().shape == (6, 288, 512, 3)
    lazy_ds = PolicyWindowDataset([lazy_frames], window_size=4)
    item = lazy_ds[0]
    assert item["images"].shape == (4, 6, 3, 288, 512)
    assert item["front_rgb_hr"].shape == (3, 576, 1024)
    assert item["voxel_occ"].shape == (8, 128, 128)
    assert int(item["sign_state"].item()) == 1

    mock_map_bev = {
        "drivable_lanes": np.array([[2.0, 0.0, 22.0, 0.0, 3.6]], dtype=np.float32),
        "lane_dashed": np.array([[2.0, -1.8, 22.0, -1.8]], dtype=np.float32),
        "lane_solid": np.array([[2.0, 1.8, 22.0, 1.8]], dtype=np.float32),
        "crosswalk_polys": [np.array([[10.0, -2.0], [13.0, -2.0], [13.0, 2.0], [10.0, 2.0]], dtype=np.float32)],
    }
    bev = rasterize_bev_targets(frames[0].agents, frames[0].route_waypoints, frames[0].expert_waypoints, map_bev=mock_map_bev)
    assert bev["bev_semantic"].shape == (8, 256, 256)
    assert bev["bev_velocity"].shape == (2, 128, 128)
    assert bev["voxel_occ"].shape == (8, 128, 128)
    assert bev["bev_semantic"][0].sum() > 0  # vehicle
    assert bev["bev_semantic"][1].sum() > 0  # pedestrian
    assert bev["bev_semantic"][3].sum() > 0  # drivable corridor
    assert bev["bev_semantic"][4].sum() > 0  # construction zone
    assert bev["bev_semantic"][5].sum() > 0  # dashed lane
    assert bev["bev_semantic"][6].sum() > 0  # solid lane
    assert bev["bev_semantic"][7].sum() > 0  # crosswalk


def test_nuscenes_adapter_mock(tmp_path: Path) -> None:
    meta = tmp_path / "v1.0-mini"
    meta.mkdir(parents=True)

    scenes = [{"token": "sc0", "name": "scene-0001", "first_sample_token": "s0"}]
    samples = [{"token": "s0", "next": "s1"}, {"token": "s1", "next": ""}]
    ego_poses = [
        {"token": "ep0", "translation": [0.0, 0.0, 0.0], "rotation": [1.0, 0.0, 0.0, 0.0]},
        {"token": "ep1", "translation": [2.0, 0.0, 0.0], "rotation": [1.0, 0.0, 0.0, 0.0]},
    ]
    sensors = [{"token": f"sen_{c}", "channel": c} for c in NUSCENES_CAMS]
    calibs = [
        {
            "token": f"cs_{c}",
            "sensor_token": f"sen_{c}",
            "translation": [1.0, 0.0, 1.5],
            "rotation": [0.5, -0.5, 0.5, -0.5],
            "camera_intrinsic": [[400.0, 0.0, 64.0], [0.0, 400.0, 36.0], [0.0, 0.0, 1.0]],
        }
        for c in NUSCENES_CAMS
    ]
    sample_data = []
    for si, s_tok in enumerate(["s0", "s1"]):
        for ch in NUSCENES_CAMS:
            rel = f"samples/{ch}/{s_tok}.jpg"
            _write_dummy_jpg(tmp_path / rel, (40, 80, 120))
            sample_data.append(
                {
                    "token": f"sd_{s_tok}_{ch}",
                    "sample_token": s_tok,
                    "ego_pose_token": f"ep{si}",
                    "calibrated_sensor_token": f"cs_{ch}",
                    "filename": rel,
                    "timestamp": si * 500000,
                    "is_key_frame": True,
                }
            )

    for name, data in [
        ("scene.json", scenes),
        ("sample.json", samples),
        ("sample_data.json", sample_data),
        ("ego_pose.json", ego_poses),
        ("calibrated_sensor.json", calibs),
        ("sensor.json", sensors),
    ]:
        with open(meta / name, "w", encoding="utf-8") as f:
            json.dump(data, f)

    ns = NuScenesAdapter(tmp_path, version="v1.0-mini")
    frames = ns.load_scene(0)
    assert len(frames) == 2
    assert frames[0].rgb_6cam.shape == (6, 288, 512, 3)


def test_synthetic_pseudo_orbital_and_datasets() -> None:
    synth = SyntheticDrivingAdapter(num_clips=2, frames_per_clip=32)
    clips = [synth.load_clip(0), synth.load_clip(1)]
    f0 = clips[0][0]
    assert f0.depth_6cam is not None
    assert len(f0.agents) == 3

    splatter = PseudoOrbitalSynthesizer(pixel_stride=4, splat_radius=1)
    orb_rgb, mask = splatter.synthesize(f0.rgb_6cam, f0.depth_6cam, f0.calibs, theta_rad=0.5)
    assert orb_rgb.shape == (288, 512, 3)
    assert float(mask.mean()) > 0.05

    masked, theta, tgt, m_full = make_heldout_nvs_pair(f0, heldout_idx=0)
    assert masked[0].sum() == 0
    assert tgt.shape == (288, 512, 3)

    p_ds = PolicyWindowDataset(clips, window_size=4)
    p_item = p_ds[0]
    assert p_item["images"].shape == (4, 6, 3, 288, 512)
    assert p_item["front_rgb_hr"].shape == (3, 576, 1024)
    assert p_item["bev_semantic"].shape == (8, 256, 256)
    assert p_item["bev_velocity"].shape == (2, 128, 128)
    assert p_item["voxel_occ"].shape == (8, 128, 128)
    assert p_item["hazard_flags"].shape == (2,)
    assert p_item["traffic_light_state"].dtype == p_item["traffic_light_state"].long().dtype
    assert p_item["sign_state"].dtype == p_item["sign_state"].long().dtype

    rv_ds = RealityViewChunkDataset(clips, chunk_frames=8, heldout_nvs_prob=0.5)
    rv_item = rv_ds[0]
    assert rv_item["cam_images"].shape == (8, 6, 3, 288, 512)
    assert rv_item["target_chunk"].shape == (3, 8, 288, 512)

"""PyTorch Datasets for Policy Window (T=4 + BEV/TL/Hazard labels) and Reality View Chunk (F=8)."""

from __future__ import annotations

import math
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from torch.utils.data import Dataset

from data_pipeline.adapters.bench2drive import Bench2DriveAdapter
from data_pipeline.adapters.nuscenes import NuScenesAdapter
from data_pipeline.adapters.synthetic import SyntheticDrivingAdapter
from data_pipeline.bev_targets import rasterize_bev_targets, rasterize_nav_map
from data_pipeline.orbital_synthesizer import PseudoOrbitalSynthesizer, make_heldout_nvs_pair
from data_pipeline.schema import FrameSample
from models.geometry import compute_static_camera_rays, relative_pose_se3


def build_clips_from_source(
    dataset_kind: str = "synthetic",
    data_dir: str | Path | None = None,
    split: str = "train",
    max_clips: int | None = None,
    image_hw: tuple[int, int] = (288, 512),
    lazy: bool = False,
) -> list[list[FrameSample]]:
    """Load clips from Bench2Drive, nuScenes, or SyntheticDrivingAdapter."""
    if dataset_kind == "synthetic":
        n_clips = max_clips or (2 if split == "val" else 4)
        adapter = SyntheticDrivingAdapter(num_clips=n_clips, frames_per_clip=24, image_hw=image_hw)
        return [adapter.load_clip(i) for i in range(n_clips)]

    if dataset_kind.startswith("bench2drive"):
        if data_dir is None:
            raise ValueError("data_dir is required for Bench2Drive datasets.")
        t0 = time.perf_counter()
        adapter = Bench2DriveAdapter(root_dir=data_dir, split=split, image_hw=image_hw)
        clips = adapter.clips[:max_clips] if max_clips else adapter.clips
        with ThreadPoolExecutor(max_workers=8) as pool:
            loaded = list(pool.map(lambda c: adapter.load_clip(c, lazy=lazy), clips))
        print(
            f"[{split}] Indexed {len(loaded)} Bench2Drive clips (lazy={lazy}) in {time.perf_counter() - t0:.2f}s",
            flush=True,
        )
        return loaded

    if dataset_kind.startswith("nuscenes"):
        if data_dir is None:
            raise ValueError("data_dir is required for nuScenes datasets.")
        adapter = NuScenesAdapter(root_dir=data_dir, image_hw=image_hw)
        n = min(len(adapter.scene_names), max_clips or len(adapter.scene_names))
        return [adapter.load_scene(i) for i in range(n)]

    raise ValueError(f"Unsupported dataset kind: {dataset_kind}")


class PolicyWindowDataset(Dataset):
    """Yields T=4 temporally aligned 6-cam windows + trajectory + BEV/TL/pedestrian/obstacle targets."""

    def __init__(
        self,
        clips: Sequence[Sequence[FrameSample]],
        window_size: int = 4,
        feat_hw: tuple[int, int] = (18, 32),
    ) -> None:
        self.window_size = window_size
        self.feat_hw = feat_hw
        self.clips = [c for c in clips if len(c) >= window_size]
        self.index: list[tuple[int, int]] = []
        for ci, clip in enumerate(self.clips):
            for fi in range(window_size - 1, len(clip)):
                self.index.append((ci, fi))

        if self.clips:
            self.static_rays = compute_static_camera_rays(self.clips[0][0].calibs, feat_hw[0], feat_hw[1])
        else:
            self.static_rays = torch.zeros(6, feat_hw[0], feat_hw[1], 6, dtype=torch.float32)

    def __len__(self) -> int:
        return len(self.index)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        ci, end_fi = self.index[idx]
        clip = self.clips[ci]
        window = clip[end_fi - self.window_size + 1 : end_fi + 1]

        imgs_list = [f.load_rgb_6cam() for f in window[:-1]]
        last = window[-1]
        last_6cam, front_hr = last.load_rgb_6cam_and_front_hr()
        imgs_list.append(last_6cam)
        imgs = np.stack(imgs_list, axis=0)
        imgs_t = torch.from_numpy(imgs).permute(0, 1, 4, 2, 3).float() / 255.0
        front_hr_t = torch.from_numpy(front_hr).permute(2, 0, 1).float() / 255.0

        rel_poses = [np.eye(4, dtype=np.float32)]
        for k in range(1, len(window)):
            rel_poses.append(relative_pose_se3(window[k - 1].ego_pose_4x4, window[k].ego_pose_4x4))

        bev = rasterize_bev_targets(last.agents, last.route_waypoints, last.expert_waypoints)
        nav_map = rasterize_nav_map(last.route_waypoints)

        return {
            "images": imgs_t,
            "front_rgb_hr": front_hr_t,
            "rel_poses": torch.from_numpy(np.stack(rel_poses, axis=0)),
            "static_rays": self.static_rays,
            "route_waypoints": torch.from_numpy(last.route_waypoints).float(),
            "ego_speed": torch.tensor([last.ego_speed_mps], dtype=torch.float32),
            "expert_waypoints": torch.from_numpy(last.expert_waypoints).float(),
            "target_speed": torch.tensor([last.target_speed_mps], dtype=torch.float32),
            "stop_flag": torch.tensor([last.stop_flag], dtype=torch.float32),
            "bev_semantic": torch.from_numpy(bev["bev_semantic"]).float(),
            "bev_velocity": torch.from_numpy(bev["bev_velocity"]).float(),
            "bev_vel_mask": torch.from_numpy(bev["bev_vel_mask"]).float(),
            "voxel_occ": torch.from_numpy(bev["voxel_occ"]).float(),
            "nav_map": torch.from_numpy(nav_map).float(),
            "nav_command": torch.tensor(int(last.nav_command), dtype=torch.long),
            "traffic_light_state": torch.tensor(int(last.traffic_light_state), dtype=torch.long),
            "traffic_light_dist": torch.tensor([float(last.traffic_light_dist_m)], dtype=torch.float32),
            "sign_state": torch.tensor(int(last.sign_state), dtype=torch.long),
            "sign_dist": torch.tensor([float(last.sign_dist_m)], dtype=torch.float32),
            "hazard_flags": torch.tensor(
                [float(last.hazard_obstacle), float(last.hazard_pedestrian)], dtype=torch.float32
            ),
        }


class RealityViewChunkDataset(Dataset):
    """Yields 8-frame chunks with zero-collection hybrid Held-Out NVS + Pseudo-Orbital targets."""

    def __init__(
        self,
        clips: Sequence[Sequence[FrameSample]],
        chunk_frames: int = 8,
        heldout_nvs_prob: float = 0.5,
        sweep_theta_prob: float = 0.5,
        seed: int = 42,
    ) -> None:
        self.chunk_frames = chunk_frames
        self.heldout_nvs_prob = heldout_nvs_prob
        self.sweep_theta_prob = sweep_theta_prob
        self.rng = np.random.default_rng(seed)
        self.synthesizer = PseudoOrbitalSynthesizer()

        self.clips = [c for c in clips if len(c) >= chunk_frames + 1]
        self.index: list[tuple[int, int]] = []
        for ci, clip in enumerate(self.clips):
            for start_fi in range(1, len(clip) - chunk_frames + 1):
                self.index.append((ci, start_fi))

    def __len__(self) -> int:
        return len(self.index)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        ci, start_fi = self.index[idx]
        clip = self.clips[ci]
        prev_frame = clip[start_fi - 1]
        chunk = clip[start_fi : start_fi + self.chunk_frames]

        has_depth = all(f.depth_6cam is not None for f in chunk)
        use_heldout = (not has_depth) or (float(self.rng.random()) < self.heldout_nvs_prob)

        cam_imgs = []
        target_imgs = []
        masks = []
        thetas = []

        if use_heldout:
            held_idx = int(self.rng.integers(0, len(chunk[0].calibs)))
            for f in chunk:
                f.rgb_6cam = f.load_rgb_6cam()
                masked_6, theta, tgt, m = make_heldout_nvs_pair(f, heldout_idx=held_idx, rng=self.rng)
                cam_imgs.append(masked_6)
                target_imgs.append(tgt)
                masks.append(m)
                thetas.append(theta)
            prev_frame.rgb_6cam = prev_frame.load_rgb_6cam()
            _, _, last_tgt, _ = make_heldout_nvs_pair(prev_frame, heldout_idx=held_idx, rng=self.rng)
        else:
            theta0 = float(self.rng.uniform(-math.pi, math.pi))
            omega = float(self.rng.uniform(-0.18, 0.18)) if self.rng.random() < self.sweep_theta_prob else 0.0
            for t_i, f in enumerate(chunk):
                theta_t = theta0 + omega * t_i
                rgb6 = f.load_rgb_6cam()
                tgt, m = self.synthesizer.synthesize(rgb6, f.depth_6cam, f.calibs, theta_t)
                cam_imgs.append(rgb6)
                target_imgs.append(tgt)
                masks.append(m)
                thetas.append(theta_t)
            if prev_frame.depth_6cam is not None:
                last_tgt, _ = self.synthesizer.synthesize(
                    prev_frame.load_rgb_6cam(), prev_frame.depth_6cam, prev_frame.calibs, theta0
                )
            else:
                last_tgt = target_imgs[0]

        cam_t = torch.from_numpy(np.stack(cam_imgs, axis=0)).permute(0, 1, 4, 2, 3).float() / 255.0
        tgt_t = torch.from_numpy(np.stack(target_imgs, axis=0)).permute(3, 0, 1, 2).float() / 255.0
        mask_t = torch.from_numpy(np.stack(masks, axis=0)).unsqueeze(0).float()
        theta_arr = np.array(thetas, dtype=np.float32)
        theta_sincos = torch.from_numpy(
            np.stack([np.sin(theta_arr), np.cos(theta_arr)], axis=-1)
        ).float()
        last_t = torch.from_numpy(last_tgt).permute(2, 0, 1).unsqueeze(1).float() / 255.0

        return {
            "cam_images": cam_t,
            "target_chunk": tgt_t,
            "valid_mask": mask_t,
            "theta_sincos": theta_sincos,
            "last_frame": last_t,
        }

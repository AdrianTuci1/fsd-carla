"""FSD-CARLA V4 End-to-End Pipeline: Multi-Town Collect -> Stride-4 BF16 Train -> Balanced DAgger -> KL-PPO -> Eval+Reel."""

from __future__ import annotations

import argparse
import copy
import json
import math
import sys
import time
from collections import OrderedDict
from pathlib import Path

import cv2
import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader, Dataset, Sampler, TensorDataset

from data_pipeline.bev_targets import rasterize_2d_front_heatmaps, rasterize_bev_targets, rasterize_nav_map
from models.geometry import (
    BEV_SEM_CHANNELS,
    CameraCalibration,
    compute_static_camera_rays,
    load_sensor_rig,
    relative_pose_se3,
)
from models.pid_controller import PurePursuitPID
from models.safety_shield import SafetyShield
from sim.carla_env import CarlaClosedLoopEnv, CarlaServerProcess, StepMetrics
from training.finetune_ue58_perception import (
    _decode_jpg_rgb,
    _encode_jpg_list,
    _spawn_crossing_pedestrians_ahead,
    _spawn_workzone_props_ahead,
)
from training.train_policy import PolicySystem, _worker_init_fn
from training.train_rl_ppo import RLPolicyWrapper, compute_gae, ppo_update


def _discover_real_towns(env: CarlaClosedLoopEnv, preferred: tuple[str, ...] = ("Town10HD", "Town15", "Town12")) -> list[str]:
    avail = list(env.client.get_available_maps())
    out = []
    for t in preferred:
        if any(t.lower() in m.lower() for m in avail):
            out.append(t)
    return out or [env.town]


def collect_v4_dataset(
    output_dir: str | Path,
    total_episodes: int = 150,
    steps_per_ep: int = 240,
    host: str = "127.0.0.1",
    port: int = 2000,
    config_path: str | Path = "configs/train_policy_v4.yaml",
    ep_start: int = 0,
    ep_end: int | None = None,
    commit_fn=None,
) -> dict:
    """Collect multi-town UE 5.8 episodes with 6-cam RGB, 72x128 Depth, 8-ch BEV, Voxels & 2D TL/Ped maps."""
    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    with open(config_path, "r", encoding="utf-8") as fp:
        cfg = yaml.safe_load(fp)

    pid = PurePursuitPID(**cfg["pid_controller"])
    env = CarlaClosedLoopEnv(host=host, port=port, town="Town10HD", enable_depth=True)
    carla = env.carla
    towns = _discover_real_towns(env)
    weathers = [
        carla.WeatherParameters.ClearNoon,
        carla.WeatherParameters.HardRainSunset,
        carla.WeatherParameters.WetNoon,
        carla.WeatherParameters.CloudySunset,
        carla.WeatherParameters.SoftRainNoon,
        carla.WeatherParameters.ClearSunset,
    ]
    rng = np.random.default_rng(4040 + int(ep_start))

    # Group episodes cleanly per town to minimize load_world switches (70 Town10HD + split Town15/Town12)
    ep_towns: list[str] = []
    if len(towns) == 1:
        ep_towns = [towns[0]] * total_episodes
    else:
        n_main = int(total_episodes * 0.55)
        rem = total_episodes - n_main
        ep_towns.extend([towns[0]] * n_main)
        for ti, tw in enumerate(towns[1:]):
            cnt = rem // len(towns[1:]) + (1 if ti < rem % len(towns[1:]) else 0)
            ep_towns.extend([tw] * cnt)

    start_idx = max(0, int(ep_start))
    end_idx = len(ep_towns) if ep_end is None else min(len(ep_towns), int(ep_end))
    total_frames = 0
    total_ped_frames = 0
    total_red_frames = 0
    num_shards = 0

    try:
        for ep in range(start_idx, end_idx):
            town = ep_towns[ep]
            shard_file = out_root / f"ep_{ep:03d}.npz"
            if shard_file.is_file():
                num_shards += 1
                continue

            pid.reset()
            sample, _ = env.reset(
                route_idx=(ep * 5) % 140,
                town=town,
                num_vehicles=26 + (ep % 4) * 5,
                num_pedestrians=22 + (ep % 3) * 6,
                weather_idx=ep % 4,
                max_steps=steps_per_ep + 20,
            )
            env.world.set_weather(weathers[ep % len(weathers)])

            cross_walkers = []
            if ep % 2 == 0:
                cross_walkers = _spawn_crossing_pedestrians_ahead(env, rng, dist_ahead_m=float(rng.uniform(22.0, 34.0)))
            if ep % 3 == 0:
                _spawn_workzone_props_ahead(env, rng, dist_ahead_m=float(rng.uniform(24.0, 36.0)))

            cam_jpgs, hr_jpgs, depths_low = [], [], []
            ego_poses, ego_speeds, routes, expert_wps = [], [], [], []
            tgt_speeds, stop_flags = [], []
            bev_sems, bev_vels, bev_masks, vox_occs = [], [], [], []
            tl_states, tl_dists, sign_states, sign_dists, haz_flags = [], [], [], [], []
            tl_hms, ped_hms = [], []

            for step_i in range(steps_per_ep):
                if cross_walkers:
                    for pw, wdir in cross_walkers:
                        try:
                            wc = carla.WalkerControl()
                            if 8 <= step_i <= 125:
                                wc.direction = wdir
                                wc.speed = 1.4
                            else:
                                wc.speed = 0.0
                            pw.apply_control(wc)
                        except Exception:
                            pass

                meta = sample.metadata or {}
                front_hr = meta.get("front_rgb_hr", sample.rgb_6cam[0])
                map_bev = meta.get("map_bev")
                d_low = meta.get("depth_6cam_low")
                if d_low is None:
                    d_low = np.zeros((6, 72, 128), dtype=np.float32)

                bev = rasterize_bev_targets(
                    sample.agents,
                    sample.route_waypoints,
                    sample.expert_waypoints,
                    map_bev=map_bev,
                    sem_channels=BEV_SEM_CHANNELS,
                    gaussian_ped=True,
                )
                hms = rasterize_2d_front_heatmaps(
                    meta.get("tl_2d_pts"),
                    meta.get("ped_2d_pts"),
                    hm_hw=(24, 64),
                )

                row_jpgs = np.empty(6, dtype=object)
                for ci in range(6):
                    row_jpgs[ci] = _encode_jpg_list(sample.rgb_6cam[ci], quality=85)
                cam_jpgs.append(row_jpgs)
                hr_jpgs.append(_encode_jpg_list(front_hr, quality=88))
                depths_low.append(np.clip(d_low, 0.0, 200.0).astype(np.float16))

                ego_poses.append(sample.ego_pose_4x4.astype(np.float32))
                ego_speeds.append(float(sample.ego_speed_mps))
                routes.append(sample.route_waypoints.astype(np.float32))
                expert_wps.append(sample.expert_waypoints.astype(np.float32))
                tgt_speeds.append(float(sample.target_speed_mps))
                stop_flags.append(float(sample.stop_flag))

                bev_u8 = np.clip(bev["bev_semantic"] * 255.0, 0, 255).astype(np.uint8)
                bev_sems.append(bev_u8)
                bev_vels.append(bev["bev_velocity"].astype(np.float16))
                bev_masks.append((bev["bev_vel_mask"] > 0.5).astype(np.uint8))
                vox_occs.append((bev["voxel_occ"] > 0.5).astype(np.uint8))

                tl_states.append(int(sample.traffic_light_state))
                tl_dists.append(float(sample.traffic_light_dist_m))
                sign_states.append(int(sample.sign_state))
                sign_dists.append(float(sample.sign_dist_m))
                haz_flags.append([float(bev["hazard_obstacle"]), float(bev["hazard_pedestrian"])])
                tl_hms.append(np.clip(hms["tl_2d_hm"] * 255.0, 0, 255).astype(np.uint8))
                ped_hms.append(np.clip(hms["ped_2d_hm"] * 255.0, 0, 255).astype(np.uint8))

                if float(bev["hazard_pedestrian"]) > 0.5 or bev["bev_semantic"][1].max() > 0.5:
                    total_ped_frames += 1
                if int(sample.traffic_light_state) == 3:
                    total_red_frames += 1

                cmd = pid.step(
                    sample.expert_waypoints,
                    sample.target_speed_mps,
                    sample.ego_speed_mps,
                    stop_prob=sample.stop_flag,
                    dt=0.1,
                )
                if float(rng.random()) < 0.15 and sample.ego_speed_mps > 1.0:
                    cmd.steer = float(np.clip(cmd.steer + rng.normal(0.0, 0.045), -1.0, 1.0))

                sample, _r, done, _info = env.step(cmd.steer, cmd.throttle, cmd.brake)
                if done:
                    break

            if len(cam_jpgs) >= 12:
                np.savez_compressed(
                    shard_file,
                    town=np.array(town),
                    cam_jpgs=np.stack(cam_jpgs, axis=0),
                    hr_jpgs=np.array(hr_jpgs, dtype=object),
                    depths_low=np.stack(depths_low, axis=0),
                    ego_poses=np.stack(ego_poses, axis=0),
                    ego_speeds=np.asarray(ego_speeds, dtype=np.float32),
                    routes=np.stack(routes, axis=0),
                    expert_wps=np.stack(expert_wps, axis=0),
                    tgt_speeds=np.asarray(tgt_speeds, dtype=np.float32),
                    stop_flags=np.asarray(stop_flags, dtype=np.float32),
                    bev_sems=np.stack(bev_sems, axis=0),
                    bev_vels=np.stack(bev_vels, axis=0),
                    bev_masks=np.stack(bev_masks, axis=0),
                    vox_occs=np.stack(vox_occs, axis=0),
                    tl_states=np.asarray(tl_states, dtype=np.int64),
                    tl_dists=np.asarray(tl_dists, dtype=np.float32),
                    sign_states=np.asarray(sign_states, dtype=np.int64),
                    sign_dists=np.asarray(sign_dists, dtype=np.float32),
                    haz_flags=np.asarray(haz_flags, dtype=np.float32),
                    tl_hms=np.stack(tl_hms, axis=0),
                    ped_hms=np.stack(ped_hms, axis=0),
                )
                num_shards += 1
                total_frames += len(cam_jpgs)
            if commit_fn is not None and ((ep + 1) % 10 == 0 or ep + 1 == end_idx):
                commit_fn()
            if (ep + 1) % 5 == 0 or ep + 1 == end_idx:
                print(
                    f"[V4 Collect] ep={ep + 1}/{end_idx} ({town}) frames={total_frames} ped={total_ped_frames} red={total_red_frames}",
                    flush=True,
                )
    finally:
        env.close()

    return {
        "towns": towns,
        "num_shards": num_shards,
        "total_frames": total_frames,
        "ped_frames": total_ped_frames,
        "red_frames": total_red_frames,
        "dataset_dir": str(out_root),
    }


class UE58V4Dataset(Dataset):
    """T=4 temporal window dataset for V4 Stride-4 + Depth + 2D TL/Ped Heatmaps with LRU shard cache."""

    def __init__(
        self,
        shard_paths: list[Path],
        calibs: list[CameraCalibration],
        window_size: int = 4,
        feat_hw: tuple[int, int] = (72, 128),
        max_cache_shards: int = 8,
    ) -> None:
        self.window_size = window_size
        self.static_rays = compute_static_camera_rays(calibs, feat_hw[0], feat_hw[1])
        self.shard_paths: list[Path] = []
        self.index: list[tuple[int, int]] = []
        self.shard_to_indices: list[list[int]] = []
        self._cache: OrderedDict[int, dict[str, np.ndarray]] = OrderedDict()
        self.max_cache_shards = max(1, int(max_cache_shards))

        for sp in shard_paths:
            with np.load(sp, allow_pickle=True) as blob:
                n = int(blob["ego_speeds"].shape[0])
            if n < window_size:
                continue
            ei = len(self.shard_paths)
            self.shard_paths.append(sp)
            ep_idx_list: list[int] = []
            for fi in range(window_size - 1, n):
                ep_idx_list.append(len(self.index))
                self.index.append((ei, fi))
            self.shard_to_indices.append(ep_idx_list)

    def _get_ep(self, ei: int) -> dict[str, np.ndarray]:
        if ei in self._cache:
            self._cache.move_to_end(ei)
            return self._cache[ei]
        with np.load(self.shard_paths[ei], allow_pickle=True) as blob:
            ep_dict = {k: blob[k] for k in blob.files}
        self._cache[ei] = ep_dict
        while len(self._cache) > self.max_cache_shards:
            self._cache.popitem(last=False)
        return ep_dict

    def __len__(self) -> int:
        return len(self.index)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        ei, end_fi = self.index[idx]
        ep = self._get_ep(ei)
        start_fi = end_fi - self.window_size + 1

        imgs = []
        rel_poses = [np.eye(4, dtype=np.float32)]
        poses = ep["ego_poses"][start_fi : end_fi + 1]
        for ti, fi in enumerate(range(start_fi, end_fi + 1)):
            cams = np.stack([_decode_jpg_rgb(ep["cam_jpgs"][fi, ci]) for ci in range(6)], axis=0)
            imgs.append(cams)
            if ti > 0:
                rel_poses.append(relative_pose_se3(poses[ti - 1], poses[ti]))

        imgs_t = torch.from_numpy(np.stack(imgs, axis=0)).permute(0, 1, 4, 2, 3).float() / 255.0
        front_hr_t = torch.from_numpy(_decode_jpg_rgb(ep["hr_jpgs"][end_fi])).permute(2, 0, 1).float() / 255.0
        route = ep["routes"][end_fi].astype(np.float32)

        return {
            "images": imgs_t,
            "front_rgb_hr": front_hr_t,
            "depth_6cam_low": torch.from_numpy(ep["depths_low"][end_fi].astype(np.float32)),
            "rel_poses": torch.from_numpy(np.stack(rel_poses, axis=0)),
            "static_rays": self.static_rays,
            "route_waypoints": torch.from_numpy(route).float(),
            "ego_speed": torch.tensor([float(ep["ego_speeds"][end_fi])], dtype=torch.float32),
            "expert_waypoints": torch.from_numpy(ep["expert_wps"][end_fi]).float(),
            "target_speed": torch.tensor([float(ep["tgt_speeds"][end_fi])], dtype=torch.float32),
            "stop_flag": torch.tensor([float(ep["stop_flags"][end_fi])], dtype=torch.float32),
            "bev_semantic": torch.from_numpy(ep["bev_sems"][end_fi].astype(np.float32)) / 255.0,
            "bev_velocity": torch.from_numpy(ep["bev_vels"][end_fi].astype(np.float32)),
            "bev_vel_mask": torch.from_numpy(ep["bev_masks"][end_fi].astype(np.float32)),
            "voxel_occ": torch.from_numpy(ep["vox_occs"][end_fi].astype(np.float32)),
            "nav_map": torch.from_numpy(rasterize_nav_map(route)).float(),
            "traffic_light_state": torch.tensor(int(ep["tl_states"][end_fi]), dtype=torch.long),
            "traffic_light_dist": torch.tensor([float(ep["tl_dists"][end_fi])], dtype=torch.float32),
            "sign_state": torch.tensor(int(ep["sign_states"][end_fi]), dtype=torch.long),
            "sign_dist": torch.tensor([float(ep["sign_dists"][end_fi])], dtype=torch.float32),
            "hazard_flags": torch.from_numpy(ep["haz_flags"][end_fi]).float(),
            "tl_2d_hm": torch.from_numpy(ep["tl_hms"][end_fi].astype(np.float32)) / 255.0,
            "ped_2d_hm": torch.from_numpy(ep["ped_hms"][end_fi].astype(np.float32)) / 255.0,
        }


@torch.no_grad()
def evaluate_v4_perception(model: PolicySystem, loader: DataLoader, device: torch.device) -> dict[str, float]:
    model.eval()
    total = 0
    ade_sum = 0.0
    inter = np.zeros(BEV_SEM_CHANNELS, dtype=np.float64)
    union = np.zeros(BEV_SEM_CHANNELS, dtype=np.float64)
    ped_tp, ped_fp, ped_fn = 0.0, 0.0, 0.0
    vox_inter, vox_union = 0.0, 0.0
    tl_correct, red_tp, red_tot, red_pred = 0, 0, 0, 0
    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16

    for batch in loader:
        imgs = batch["images"].to(device, non_blocking=True)
        rel_poses = batch["rel_poses"].to(device, non_blocking=True)
        rays = batch["static_rays"][0].to(device, non_blocking=True)
        route = batch["route_waypoints"].to(device, non_blocking=True)
        speed = batch["ego_speed"].to(device, non_blocking=True)
        gt_wp = batch["expert_waypoints"].to(device, non_blocking=True)
        nav_map = batch["nav_map"].to(device, non_blocking=True)
        front_hr = batch["front_rgb_hr"].to(device, non_blocking=True)

        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
            pred, _, perc = model.forward_window(imgs, rel_poses, rays, route, speed, nav_map=nav_map, front_rgb_hr=front_hr)

        ade_sum += float(torch.linalg.norm(pred["waypoints"].float() - gt_wp.float(), dim=-1).mean(dim=-1).sum().item())
        total += imgs.shape[0]

        sem_p = (torch.sigmoid(perc["bev_semantic_logits"].float()).cpu().numpy() > 0.45)
        sem_g = (batch["bev_semantic"].numpy() > 0.40)
        for ch in range(BEV_SEM_CHANNELS):
            inter[ch] += float(np.logical_and(sem_p[:, ch], sem_g[:, ch]).sum())
            union[ch] += float(np.logical_or(sem_p[:, ch], sem_g[:, ch]).sum())

        ped_tp += float(np.logical_and(sem_p[:, 1], sem_g[:, 1]).sum())
        ped_fp += float(np.logical_and(sem_p[:, 1], ~sem_g[:, 1]).sum())
        ped_fn += float(np.logical_and(~sem_p[:, 1], sem_g[:, 1]).sum())

        vp = (torch.sigmoid(perc["voxel_occ_logits"].float()).cpu().numpy() > 0.45)
        vg = (batch["voxel_occ"].numpy() > 0.5)
        vox_inter += float(np.logical_and(vp, vg).sum())
        vox_union += float(np.logical_or(vp, vg).sum())

        tl_p = perc["tl_logits"].argmax(dim=-1).cpu()
        tl_g = batch["traffic_light_state"]
        tl_correct += int((tl_p == tl_g).sum().item())
        rm = tl_g == 3
        red_tot += int(rm.sum().item())
        red_pred += int((tl_p == 3).sum().item())
        red_tp += int(((tl_p == 3) & rm).sum().item())

    names = ("veh", "ped", "obs", "drivable", "const", "lane_dashed", "lane_solid", "crosswalk")
    metrics = {f"val_{names[c]}_iou": round(float(inter[c] / max(1.0, union[c])), 4) for c in range(BEV_SEM_CHANNELS)}
    red_prec = red_tp / max(1, red_pred)
    red_rec = red_tp / max(1, red_tot)
    red_f1 = 2.0 * red_prec * red_rec / max(1e-6, red_prec + red_rec)
    metrics.update(
        {
            "val_ped_recall": round(float(ped_tp / max(1.0, ped_tp + ped_fn)), 4),
            "val_ped_precision": round(float(ped_tp / max(1.0, ped_tp + ped_fp)), 4),
            "val_vox_iou": round(float(vox_inter / max(1.0, vox_union)), 4),
            "val_tl_acc": round(tl_correct / max(1, total), 4),
            "val_red_light_recall": round(red_rec, 4),
            "val_red_light_precision": round(red_prec, 4),
            "val_red_light_f1": round(red_f1, 4),
            "val_ade_m": round(ade_sum / max(1, total), 4),
        }
    )
    return metrics


class GroupedShardSampler(Sampler[int]):
    """Yield frame indices grouped by small shard chunks so LRU shard cache hits >98%."""

    def __init__(self, dataset: UE58V4Dataset, group_size: int = 4, shuffle: bool = True, seed: int = 42) -> None:
        self.dataset = dataset
        self.group_size = max(1, int(group_size))
        self.shuffle = shuffle
        self.seed = seed
        self.epoch = 0

    def __iter__(self):
        rng = np.random.default_rng(self.seed + self.epoch)
        self.epoch += 1
        shard_ids = np.arange(len(self.dataset.shard_to_indices))
        if self.shuffle:
            rng.shuffle(shard_ids)
        order: list[int] = []
        for start in range(0, len(shard_ids), self.group_size):
            chunk: list[int] = []
            for sid in shard_ids[start : start + self.group_size]:
                chunk.extend(self.dataset.shard_to_indices[int(sid)])
            arr = np.asarray(chunk, dtype=np.int64)
            if self.shuffle:
                rng.shuffle(arr)
            order.extend(arr.tolist())
        return iter(order)

    def __len__(self) -> int:
        return len(self.dataset)


def build_mmap_cache(shard_paths: list[Path], cache_dir: str | Path) -> dict:
    """Unpack compressed .npz shards once into bit-packed .npy + flat JPEG .bin files for 100% i.i.d. mmap loading."""
    cdir = Path(cache_dir)
    cdir.mkdir(parents=True, exist_ok=True)
    sentinel = cdir / "_COMPLETE"
    meta_path = cdir / "meta.json"
    shard_names = [p.name for p in shard_paths]
    if sentinel.is_file() and meta_path.is_file():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if meta.get("shard_names") == shard_names:
            return meta

    t0 = time.perf_counter()
    episodes: list[dict] = []
    total_rows = 0
    for sp in shard_paths:
        with np.load(sp, allow_pickle=True) as blob:
            n = int(blob["ego_speeds"].shape[0])
        if n > 0:
            episodes.append({"name": sp.name, "path": str(sp), "start": total_rows, "n": n})
            total_rows += n
    if total_rows == 0:
        raise RuntimeError("No frames found across shards for mmap cache")

    specs = {
        "depths_low": (np.float16, (total_rows, 6, 72, 128)),
        "ego_poses": (np.float32, (total_rows, 4, 4)),
        "ego_speeds": (np.float32, (total_rows,)),
        "routes": (np.float32, (total_rows, 10, 2)),
        "expert_wps": (np.float32, (total_rows, 8, 2)),
        "tgt_speeds": (np.float32, (total_rows,)),
        "stop_flags": (np.float32, (total_rows,)),
        "bev_sems_bits": (np.uint8, (total_rows, 8, 256, 32)),
        "bev_vels": (np.float16, (total_rows, 2, 128, 128)),
        "bev_masks_bits": (np.uint8, (total_rows, 1, 128, 16)),
        "vox_occs_bits": (np.uint8, (total_rows, 8, 128, 16)),
        "tl_states": (np.int64, (total_rows,)),
        "tl_dists": (np.float32, (total_rows,)),
        "sign_states": (np.int64, (total_rows,)),
        "sign_dists": (np.float32, (total_rows,)),
        "haz_flags": (np.float32, (total_rows, 2)),
        "tl_hms": (np.uint8, (total_rows, 3, 24, 64)),
        "ped_hms": (np.uint8, (total_rows, 1, 24, 64)),
        "cam_offsets": (np.uint64, (total_rows, 6, 2)),
        "hr_offsets": (np.uint64, (total_rows, 2)),
    }
    mmaps = {k: np.lib.format.open_memmap(cdir / f"{k}.npy", mode="w+", dtype=dt, shape=sh) for k, (dt, sh) in specs.items()}

    cam_off = 0
    hr_off = 0
    with open(cdir / "cam_jpgs.bin", "wb") as f_cam, open(cdir / "hr_jpgs.bin", "wb") as f_hr:
        for ep in episodes:
            s, n = ep["start"], ep["n"]
            e = s + n
            with np.load(ep["path"], allow_pickle=True) as blob:
                mmaps["depths_low"][s:e] = blob["depths_low"].astype(np.float16)
                mmaps["ego_poses"][s:e] = blob["ego_poses"].astype(np.float32)
                mmaps["ego_speeds"][s:e] = blob["ego_speeds"].astype(np.float32)
                mmaps["routes"][s:e] = blob["routes"].astype(np.float32)
                mmaps["expert_wps"][s:e] = blob["expert_wps"].astype(np.float32)
                mmaps["tgt_speeds"][s:e] = blob["tgt_speeds"].astype(np.float32)
                mmaps["stop_flags"][s:e] = blob["stop_flags"].astype(np.float32)
                mmaps["bev_sems_bits"][s:e] = np.packbits(blob["bev_sems"] > 127, axis=-1)
                mmaps["bev_vels"][s:e] = blob["bev_vels"].astype(np.float16)
                mmaps["bev_masks_bits"][s:e] = np.packbits(blob["bev_masks"] > 0, axis=-1)
                mmaps["vox_occs_bits"][s:e] = np.packbits(blob["vox_occs"] > 0, axis=-1)
                mmaps["tl_states"][s:e] = blob["tl_states"].astype(np.int64)
                mmaps["tl_dists"][s:e] = blob["tl_dists"].astype(np.float32)
                mmaps["sign_states"][s:e] = blob["sign_states"].astype(np.int64)
                mmaps["sign_dists"][s:e] = blob["sign_dists"].astype(np.float32)
                mmaps["haz_flags"][s:e] = blob["haz_flags"].astype(np.float32)
                mmaps["tl_hms"][s:e] = blob["tl_hms"].astype(np.uint8)
                mmaps["ped_hms"][s:e] = blob["ped_hms"].astype(np.uint8)
                cam_arr = blob["cam_jpgs"]
                hr_arr = blob["hr_jpgs"]
                for fi in range(n):
                    for ci in range(6):
                        raw = bytes(cam_arr[fi, ci])
                        ln = len(raw)
                        f_cam.write(raw)
                        mmaps["cam_offsets"][s + fi, ci] = (cam_off, ln)
                        cam_off += ln
                    hraw = bytes(hr_arr[fi])
                    hln = len(hraw)
                    f_hr.write(hraw)
                    mmaps["hr_offsets"][s + fi] = (hr_off, hln)
                    hr_off += hln

    for arr in mmaps.values():
        arr.flush()
    meta = {
        "total_rows": total_rows,
        "shard_names": shard_names,
        "episodes": [{"name": ep["name"], "start": ep["start"], "n": ep["n"]} for ep in episodes],
    }
    meta_path.write_text(json.dumps(meta), encoding="utf-8")
    sentinel.write_text("ok", encoding="utf-8")
    print(f"[MmapCache] Built {total_rows} frames across {len(episodes)} shards in {time.perf_counter() - t0:.1f}s -> {cdir}", flush=True)
    return meta


class MmapV4Dataset(Dataset):
    """Zero-zlib, <1.5GB RAM mmap V4 dataset supporting 100% global i.i.d. shuffle=True."""

    def __init__(
        self,
        cache_dir: str | Path,
        shard_names: set[str],
        calibs: list[CameraCalibration],
        window_size: int = 2,
        feat_hw: tuple[int, int] = (72, 128),
    ) -> None:
        self.cache_dir = Path(cache_dir)
        self.window_size = window_size
        self.static_rays = compute_static_camera_rays(calibs, feat_hw[0], feat_hw[1])
        meta = json.loads((self.cache_dir / "meta.json").read_text(encoding="utf-8"))
        self.indices: list[int] = []
        for ep in meta["episodes"]:
            if ep["name"] not in shard_names:
                continue
            for offset in range(window_size - 1, int(ep["n"])):
                self.indices.append(int(ep["start"]) + offset)
        self._arrays: dict[str, np.ndarray] | None = None
        self._cam_fp = None
        self._hr_fp = None

    def _ensure_open(self) -> None:
        if self._arrays is not None:
            return
        keys = (
            "depths_low", "ego_poses", "ego_speeds", "routes", "expert_wps",
            "tgt_speeds", "stop_flags", "bev_sems_bits", "bev_vels",
            "bev_masks_bits", "vox_occs_bits", "tl_states", "tl_dists",
            "sign_states", "sign_dists", "haz_flags", "tl_hms", "ped_hms",
            "cam_offsets", "hr_offsets",
        )
        self._arrays = {k: np.load(self.cache_dir / f"{k}.npy", mmap_mode="r") for k in keys}
        self._cam_fp = open(self.cache_dir / "cam_jpgs.bin", "rb")
        self._hr_fp = open(self.cache_dir / "hr_jpgs.bin", "rb")

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        self._ensure_open()
        a = self._arrays
        end_row = self.indices[idx]
        start_row = end_row - self.window_size + 1

        imgs = []
        rel_poses = [np.eye(4, dtype=np.float32)]
        poses = np.array(a["ego_poses"][start_row : end_row + 1], dtype=np.float32)
        for ti, r in enumerate(range(start_row, end_row + 1)):
            cams = []
            for ci in range(6):
                off, ln = int(a["cam_offsets"][r, ci, 0]), int(a["cam_offsets"][r, ci, 1])
                self._cam_fp.seek(off)
                cams.append(_decode_jpg_rgb(self._cam_fp.read(ln)))
            imgs.append(np.stack(cams, axis=0))
            if ti > 0:
                rel_poses.append(relative_pose_se3(poses[ti - 1], poses[ti]))

        hoff, hln = int(a["hr_offsets"][end_row, 0]), int(a["hr_offsets"][end_row, 1])
        self._hr_fp.seek(hoff)
        front_hr_t = torch.from_numpy(_decode_jpg_rgb(self._hr_fp.read(hln))).permute(2, 0, 1).float() / 255.0
        imgs_t = torch.from_numpy(np.stack(imgs, axis=0)).permute(0, 1, 4, 2, 3).float() / 255.0
        route = np.array(a["routes"][end_row], dtype=np.float32)

        bev_sem = np.unpackbits(a["bev_sems_bits"][end_row], axis=-1)[..., :256].astype(np.float32)
        bev_mask = np.unpackbits(a["bev_masks_bits"][end_row], axis=-1)[..., :128].astype(np.float32)
        vox_occ = np.unpackbits(a["vox_occs_bits"][end_row], axis=-1)[..., :128].astype(np.float32)

        return {
            "images": imgs_t,
            "front_rgb_hr": front_hr_t,
            "depth_6cam_low": torch.from_numpy(np.array(a["depths_low"][end_row], dtype=np.float32)),
            "rel_poses": torch.from_numpy(np.stack(rel_poses, axis=0)),
            "static_rays": self.static_rays,
            "route_waypoints": torch.from_numpy(route).float(),
            "ego_speed": torch.tensor([float(a["ego_speeds"][end_row])], dtype=torch.float32),
            "expert_waypoints": torch.from_numpy(np.array(a["expert_wps"][end_row], dtype=np.float32)).float(),
            "target_speed": torch.tensor([float(a["tgt_speeds"][end_row])], dtype=torch.float32),
            "stop_flag": torch.tensor([float(a["stop_flags"][end_row])], dtype=torch.float32),
            "bev_semantic": torch.from_numpy(bev_sem),
            "bev_velocity": torch.from_numpy(np.array(a["bev_vels"][end_row], dtype=np.float32)),
            "bev_vel_mask": torch.from_numpy(bev_mask),
            "voxel_occ": torch.from_numpy(vox_occ),
            "nav_map": torch.from_numpy(rasterize_nav_map(route)).float(),
            "traffic_light_state": torch.tensor(int(a["tl_states"][end_row]), dtype=torch.long),
            "traffic_light_dist": torch.tensor([float(a["tl_dists"][end_row])], dtype=torch.float32),
            "sign_state": torch.tensor(int(a["sign_states"][end_row]), dtype=torch.long),
            "sign_dist": torch.tensor([float(a["sign_dists"][end_row])], dtype=torch.float32),
            "hazard_flags": torch.from_numpy(np.array(a["haz_flags"][end_row], dtype=np.float32)).float(),
            "tl_2d_hm": torch.from_numpy(np.array(a["tl_hms"][end_row], dtype=np.float32)) / 255.0,
            "ped_2d_hm": torch.from_numpy(np.array(a["ped_hms"][end_row], dtype=np.float32)) / 255.0,
        }


def train_v4_perception(
    dataset_dir: str | Path,
    output_ckpt: str | Path,
    metrics_out: str | Path,
    config_path: str | Path = "configs/train_policy_v4.yaml",
    sensors_yaml: str | Path = "configs/sensors.yaml",
    wandb_project: str | None = "fsd-carla",
    mmap_cache_dir: str | Path | None = None,
    warm_start_ckpt: str | Path | None = None,
    epochs_override: int | None = None,
    lr_override: float | None = None,
    batch_size_override: int | None = None,
) -> dict:
    """Train V4 Stride-4 FPN + BEVDepth + 2D Spatial TL/Ped Heatmaps on UE 5.8 dataset."""
    with open(config_path, "r", encoding="utf-8") as fp:
        cfg = yaml.safe_load(fp)
    tr = dict(cfg["training"])
    if epochs_override is not None:
        tr["epochs"] = int(epochs_override)
    if lr_override is not None:
        tr["lr"] = float(lr_override)
    if batch_size_override is not None:
        tr["batch_size"] = int(batch_size_override)
    bb = cfg["backbone"]
    perc_w = cfg["perception_heads"]["loss_weights"]

    shards = sorted(Path(dataset_dir).glob("ep_*.npz"))
    if len(shards) < 8:
        raise RuntimeError(f"Expected >=8 shards in {dataset_dir}, got {len(shards)}")
    # Stratified split by shard modulo so all towns & scenario mixes appear in val
    train_shards = [s for i, s in enumerate(shards) if i % 8 != 7]
    val_shards = [s for i, s in enumerate(shards) if i % 8 == 7]

    calibs, _ = load_sensor_rig(sensors_yaml, preset="bench2drive_6cam")
    win_t = int(tr.get("train_window_size", cfg["vector_space"]["temporal_frames"]))
    stride = int(bb.get("fpn_stride", 4))
    feat_hw = (288 // stride, 512 // stride) if bb["name"] == "convnext_tiny" else (20, 36)

    if mmap_cache_dir:
        build_mmap_cache(shards, mmap_cache_dir)
        train_ds: Dataset = MmapV4Dataset(mmap_cache_dir, {s.name for s in train_shards}, calibs, window_size=win_t, feat_hw=feat_hw)
        val_ds: Dataset = MmapV4Dataset(mmap_cache_dir, {s.name for s in val_shards}, calibs, window_size=win_t, feat_hw=feat_hw)
        train_sampler = None
        train_shuffle = True
    else:
        train_ds = UE58V4Dataset(train_shards, calibs, window_size=win_t, feat_hw=feat_hw, max_cache_shards=2)
        val_ds = UE58V4Dataset(val_shards, calibs, window_size=win_t, feat_hw=feat_hw, max_cache_shards=2)
        train_sampler = GroupedShardSampler(train_ds, group_size=2, shuffle=True)
        train_shuffle = False

    nw = int(tr.get("num_workers", 6))
    pf = int(tr.get("prefetch_factor", 2))
    train_loader = DataLoader(
        train_ds,
        batch_size=int(tr["batch_size"]),
        sampler=train_sampler,
        shuffle=train_shuffle,
        num_workers=nw,
        pin_memory=True,
        persistent_workers=(nw > 0),
        prefetch_factor=(pf if nw > 0 else None),
        worker_init_fn=_worker_init_fn,
    )
    val_nw = min(2, nw)
    val_loader = DataLoader(
        val_ds,
        batch_size=int(tr["batch_size"]),
        shuffle=False,
        num_workers=val_nw,
        pin_memory=True,
        persistent_workers=False,
        prefetch_factor=(2 if val_nw > 0 else None),
        worker_init_fn=_worker_init_fn,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    if use_amp:
        torch.backends.cudnn.benchmark = True
        torch.set_float32_matmul_precision("high")
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16

    model = PolicySystem(cfg, pretrained_backbone=True).to(device)
    if warm_start_ckpt and Path(warm_start_ckpt).is_file():
        blob = torch.load(warm_start_ckpt, map_location="cpu", weights_only=True)
        src_sd = blob["model"] if isinstance(blob, dict) and "model" in blob else blob
        dst_sd = model.state_dict()
        matched = {k: v for k, v in src_sd.items() if k in dst_sd and dst_sd[k].shape == v.shape}
        model.load_state_dict(matched, strict=False)
        print(f"[WarmStart] Loaded {len(matched)}/{len(dst_sd)} shape-matching tensors from {warm_start_ckpt}", flush=True)

    model.vector_space.requires_grad_(True)
    model.policy.requires_grad_(True)
    bb_params = [p for p in model.backbone.parameters() if p.requires_grad]

    base_lr = float(tr["lr"])
    optimizer = torch.optim.AdamW(
        [
            {"params": model.vector_space.parameters(), "lr": base_lr},
            {"params": model.policy.parameters(), "lr": base_lr * 0.8},
            {"params": bb_params, "lr": base_lr * float(tr.get("backbone_lr_scale", 0.20))},
        ],
        weight_decay=float(tr.get("weight_decay", 1e-2)),
    )
    epochs = int(tr["epochs"])
    grad_accum = max(1, int(tr.get("grad_accum_steps", 1)))
    total_steps = max(2, (epochs * len(train_loader)) // grad_accum)
    warmup_steps = min(int(tr.get("warmup_steps", 300)), max(1, total_steps // 4))
    sched_warm = torch.optim.lr_scheduler.LinearLR(optimizer, start_factor=0.1, total_iters=warmup_steps)
    sched_cos = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, total_steps - warmup_steps), eta_min=1e-6)
    scheduler = torch.optim.lr_scheduler.SequentialLR(optimizer, schedulers=[sched_warm, sched_cos], milestones=[warmup_steps])

    if wandb_project:
        import wandb

        wandb.init(project=wandb_project, config={"stage": "ue58_v4_stride4", **cfg}, name="ue58-v4-stride4")

    out_p = Path(output_ckpt)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    Path(metrics_out).parent.mkdir(parents=True, exist_ok=True)
    best_score = -1e9
    best_metrics: dict = {}
    history = []

    for epoch in range(1, epochs + 1):
        t0 = time.perf_counter()
        model.train()
        loss_sum = 0.0
        comp_sums = {"bev": 0.0, "vox": 0.0, "tl": 0.0, "d": 0.0}
        n_steps = 0
        optimizer.zero_grad(set_to_none=True)

        for s_i, batch in enumerate(train_loader):
            imgs = batch["images"].to(device, non_blocking=True)
            rel_poses = batch["rel_poses"].to(device, non_blocking=True)
            rays = batch["static_rays"][0].to(device, non_blocking=True)
            route = batch["route_waypoints"].to(device, non_blocking=True)
            speed = batch["ego_speed"].to(device, non_blocking=True)
            gt_wp = batch["expert_waypoints"].to(device, non_blocking=True)
            gt_spd = batch["target_speed"].to(device, non_blocking=True)
            gt_stop = batch["stop_flag"].to(device, non_blocking=True)
            nav_map = batch["nav_map"].to(device, non_blocking=True)
            front_hr = batch["front_rgb_hr"].to(device, non_blocking=True)

            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                b, t_len, n_cam, c, h, w = imgs.shape
                if t_len > 1:
                    with torch.no_grad():
                        hist_f = model.backbone(imgs[:, :-1].reshape(b * (t_len - 1), n_cam, c, h, w))
                    _, _, df, hf, wf = hist_f.shape
                    curr_f = model.backbone(imgs[:, -1]).unsqueeze(1)
                    feats_seq = torch.cat([hist_f.reshape(b, t_len - 1, n_cam, df, hf, wf), curr_f], dim=1)
                else:
                    feats_seq = model.backbone(imgs[:, -1]).unsqueeze(1)

                # Light camera shift + gain robustness during training
                gain = torch.empty(b, 1, 1, 1, device=device, dtype=front_hr.dtype).uniform_(0.88, 1.12)
                front_in = (front_hr * gain).clamp(0.0, 1.0)
                vs_tokens = model.vector_space(feats_seq, rays, rel_poses_step=rel_poses, nav_map=nav_map)
                perc_out = model.vector_space.predict_perception(vs_tokens, front_cam_feats=feats_seq[:, -1, 0], front_rgb=front_in)
                perc_loss, pm = model.vector_space.compute_perception_loss(perc_out, batch, loss_weights=perc_w)
                pol_ctx = torch.cat([vs_tokens, perc_out["semantic_tokens"]], dim=1)
                pol_loss, _ = model.policy.compute_loss(pol_ctx, route, speed, gt_wp, gt_spd, gt_stop)
                loss = perc_loss + 1.5 * pol_loss

            (loss / grad_accum).backward()
            if (s_i + 1) % grad_accum == 0 or (s_i + 1) == len(train_loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)

            loss_sum += float(loss.item())
            comp_sums["bev"] += float(pm["loss_bev_occ"])
            comp_sums["vox"] += float(pm["loss_voxel_occ"])
            comp_sums["tl"] += float(pm["loss_tl"])
            comp_sums["d"] += float(pm["loss_depth"])
            n_steps += 1
            if (s_i + 1) % 100 == 0 or (s_i + 1) == len(train_loader):
                d_n = max(1, n_steps)
                print(
                    f"[V4 Ep {epoch}/{epochs} | {s_i + 1}/{len(train_loader)}] loss={loss_sum / d_n:.4f} "
                    f"(bev={comp_sums['bev'] / d_n:.3f} vox={comp_sums['vox'] / d_n:.3f} tl={comp_sums['tl'] / d_n:.3f} d={comp_sums['d'] / d_n:.3f}) "
                    f"elapsed={time.perf_counter() - t0:.1f}s",
                    flush=True,
                )

        val_m = evaluate_v4_perception(model, val_loader, device)
        d_n = max(1, n_steps)
        row = {
            "epoch": epoch,
            "train_loss": round(loss_sum / d_n, 4),
            "loss_bev": round(comp_sums["bev"] / d_n, 4),
            "loss_vox": round(comp_sums["vox"] / d_n, 4),
            "loss_tl": round(comp_sums["tl"] / d_n, 4),
            "loss_depth": round(comp_sums["d"] / d_n, 4),
            "sec": round(time.perf_counter() - t0, 1),
            **val_m,
        }
        history.append(row)
        print(f"[V4 Perc Ep {epoch}/{epochs}] {row}", flush=True)
        if wandb_project:
            import wandb

            wandb.log({f"v4_perc/{k}": v for k, v in row.items()})

        score = (
            2.0 * val_m["val_tl_acc"]
            + 2.0 * val_m["val_red_light_f1"]
            + 2.5 * val_m["val_ped_iou"]
            + 1.8 * val_m["val_veh_iou"]
            + 1.2 * val_m["val_drivable_iou"]
            + 1.0 * val_m["val_vox_iou"]
            + 0.8 * (val_m["val_lane_dashed_iou"] + val_m["val_lane_solid_iou"] + val_m["val_crosswalk_iou"])
            - 0.6 * val_m["val_ade_m"]
        )
        if score >= best_score:
            best_score = score
            best_metrics = row
            torch.save({"model": model.state_dict(), "config": cfg, "v4_metrics": row}, out_p)

    summary = {
        "stage": "ue58_v4_stride4",
        "train_windows": len(train_ds),
        "val_windows": len(val_ds),
        "output_ckpt": str(out_p),
        "best_metrics": best_metrics,
        "history": history,
    }
    with open(metrics_out, "w", encoding="utf-8") as fp:
        json.dump(summary, fp, indent=2)
    return summary


def run_v4_balanced_dagger_and_ppo(
    base_ckpt: str | Path,
    dagger_ckpt: str | Path,
    rl_ckpt: str | Path,
    config_path: str | Path = "configs/train_policy_v4.yaml",
    host: str = "127.0.0.1",
    port: int = 2000,
    wandb_project: str | None = "fsd-carla",
    skip_dagger_if_exists: bool = False,
    commit_fn=None,
) -> dict:
    """Run stationary-capped interactive DAgger (max 25% standstill) + KL-PPO on frozen Perception V4."""
    with open(config_path, "r", encoding="utf-8") as fp:
        cfg = yaml.safe_load(fp)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    blob = torch.load(base_ckpt, map_location=device, weights_only=True)
    model = PolicySystem(cfg, pretrained_backbone=False).to(device)
    model.load_state_dict(blob["model"] if "model" in blob else blob, strict=False)
    model.backbone.eval().requires_grad_(False)
    model.vector_space.eval().requires_grad_(False)
    init_pol = copy.deepcopy(model.policy.state_dict())

    bb = cfg["backbone"]
    stride = int(bb.get("fpn_stride", 4))
    feat_hw = (288 // stride, 512 // stride) if bb["name"] == "convnext_tiny" else (20, 36)
    win_t = int(cfg["training"].get("train_window_size", 2))
    pid = PurePursuitPID(**cfg["pid_controller"])
    shield = SafetyShield()
    rng = np.random.default_rng(888)

    dagger_hist = []
    towns = ["Town10HD"]
    rays = None
    if not (skip_dagger_if_exists and Path(dagger_ckpt).is_file()):
        env = CarlaClosedLoopEnv(host=host, port=port, town="Town10HD", enable_depth=False)
        towns = _discover_real_towns(env)
        rays = compute_static_camera_rays(env.calibs, feat_hw[0], feat_hw[1]).to(device)
        buf_moving: list[tuple] = []
        buf_stopped: list[tuple] = []
        optimizer = torch.optim.AdamW(model.policy.parameters(), lr=1.2e-4, weight_decay=1e-2)
        best_dg_score = -1.0

        try:
            beta_sched = (0.45, 0.30, 0.15, 0.05, 0.0)
            for it in range(5):
                beta = beta_sched[it]
                ep_scores = []
                tw = towns[0] if it < 3 else towns[-1]
                model.policy.eval()
                for ep in range(8):
                    sample, _ = env.reset(route_idx=(it * 11 + ep * 3) % 140, town=tw, num_vehicles=24, num_pedestrians=14, weather_idx=ep % 4, max_steps=340)
                    pid.reset()
                    win = [sample] * win_t
                    cols, reds = 0, 0
                    fm = StepMetrics()
                    for _s in range(340):
                        with torch.no_grad():
                            imgs = torch.stack([torch.from_numpy(f.rgb_6cam).permute(0, 3, 1, 2).float() / 255.0 for f in win], dim=0).unsqueeze(0).to(device)
                            rel_l = [np.eye(4, dtype=np.float32)] + [relative_pose_se3(win[k - 1].ego_pose_4x4, win[k].ego_pose_4x4) for k in range(1, len(win))]
                            rel_t = torch.from_numpy(np.stack(rel_l, axis=0)).unsqueeze(0).to(device)
                            last = win[-1]
                            nav_t = torch.from_numpy(rasterize_nav_map(last.route_waypoints)).unsqueeze(0).to(device)
                            fhr = last.metadata.get("front_rgb_hr") if last.metadata else None
                            fhr_t = torch.from_numpy(fhr).permute(2, 0, 1).unsqueeze(0).float().to(device) / 255.0 if fhr is not None else imgs[:, -1, 0]
                            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
                                b, t_l, n_c, c, h, w = imgs.shape
                                feats = model.backbone(imgs.reshape(b * t_l, n_c, c, h, w)).reshape(b, t_l, n_c, -1, feat_hw[0], feat_hw[1])
                                vs = model.vector_space(feats, rays, rel_poses_step=rel_t, nav_map=nav_t)
                                perc = model.vector_space.predict_perception(vs, front_cam_feats=feats[:, -1, 0], front_rgb=fhr_t)
                                pctx = torch.cat([vs, perc["semantic_tokens"]], dim=1).float()
                            rt_t = torch.from_numpy(last.route_waypoints).unsqueeze(0).float().to(device)
                            sp_t = torch.tensor([[last.ego_speed_mps]], dtype=torch.float32, device=device)
                            pred = model.policy(pctx, rt_t, sp_t, num_vs_tokens=vs.shape[1])

                        row_item = (
                            pctx[0].cpu(), rt_t[0].cpu(), sp_t[0].cpu(),
                            torch.from_numpy(sample.expert_waypoints).float(),
                            torch.tensor([sample.target_speed_mps], dtype=torch.float32),
                            torch.tensor([sample.stop_flag], dtype=torch.float32),
                            torch.tensor([2.5 if (sample.stop_flag > 0.5 or sample.traffic_light_state == 3 or fm.lateral_error_m > 0.4) else 1.0], dtype=torch.float32),
                        )
                        if sample.stop_flag > 0.5 and sample.ego_speed_mps < 0.5:
                            buf_stopped.append(row_item)
                        else:
                            buf_moving.append(row_item)

                        if float(rng.random()) < beta:
                            cmd = pid.step(sample.expert_waypoints, sample.target_speed_mps, sample.ego_speed_mps, stop_prob=sample.stop_flag, dt=0.1)
                        else:
                            wps_p = pred["waypoints"][0].cpu().numpy()
                            safe = shield.filter_controls(
                                wps_p, float(pred["target_speed"][0, 0].item()), float(torch.sigmoid(pred["stop_logit"][0, 0]).item()),
                                torch.sigmoid(perc["bev_semantic_logits"][0].float()).cpu().numpy(),
                                torch.softmax(perc["tl_logits"][0].float(), dim=-1).cpu().numpy(), float(perc["tl_dist"][0, 0].item()),
                                torch.softmax(perc["sign_logits"][0].float(), dim=-1).cpu().numpy(), float(perc["sign_dist"][0, 0].item()),
                                voxel_occ_probs=torch.sigmoid(perc["voxel_occ_logits"][0].float()).cpu().numpy(),
                            )
                            ts, stp = safe.target_speed, safe.stop_prob
                            if safe.reason == "CLEAR" and sample.ego_speed_mps < 1.2 and float(wps_p[-1, 0]) > 2.5:
                                ts, stp = max(ts, 3.2), min(stp, 0.30)
                            cmd = pid.step(wps_p, ts, sample.ego_speed_mps, stop_prob=stp, dt=0.1)

                        nxt, _rew, done, info = env.step(cmd.steer, cmd.throttle, cmd.brake)
                        fm = info["metrics"]
                        if fm.collision_type != "none":
                            cols += 1
                        if fm.red_light_violation:
                            reds += 1
                        win = win[1:] + [nxt]
                        sample = nxt
                        if done:
                            break
                    ep_scores.append(float(fm.route_completion_pct) * (0.6 ** cols) * (0.7 ** reds))

                # Cap stationary examples <= 25% of training replay buffer to prevent standstill collapse!
                max_stop = max(16, int(len(buf_moving) * 0.33))
                stop_sample = buf_stopped[-max_stop:] if len(buf_stopped) > max_stop else buf_stopped
                combined = buf_moving + stop_sample
                ds = TensorDataset(*(torch.stack([r[k] for r in combined]) for k in range(7)))
                dl = DataLoader(ds, batch_size=64, shuffle=True)
                model.policy.train()
                ref_p = {k: v.to(device) for k, v in init_pol.items()}
                for _ep in range(5):
                    for b_c, b_r, b_s, b_w, b_gtsp, b_st, b_wt in dl:
                        b_c, b_r, b_s = b_c.to(device), b_r.to(device), b_s.to(device)
                        b_w, b_gtsp, b_st, b_wt = b_w.to(device), b_gtsp.to(device), b_st.to(device), b_wt.to(device)
                        pr = model.policy(b_c, b_r, b_s, num_vs_tokens=cfg["vector_space"]["num_queries"])
                        wpl = torch.nn.functional.smooth_l1_loss(pr["waypoints"][..., 0], b_w[..., 0], reduction="none").mean(dim=1) + 3.0 * torch.nn.functional.smooth_l1_loss(pr["waypoints"][..., 1], b_w[..., 1], reduction="none").mean(dim=1)
                        spl = torch.nn.functional.smooth_l1_loss(pr["target_speed"], b_gtsp, reduction="none").squeeze(-1)
                        stl = torch.nn.functional.binary_cross_entropy_with_logits(pr["stop_logit"], b_st, reduction="none").squeeze(-1)
                        sup = ((wpl + 0.5 * spl + 0.5 * stl) * b_wt.squeeze(-1)).mean()
                        anc = sum((p - ref_p[n]).pow(2).mean() for n, p in model.policy.named_parameters()) * 1e-3
                        optimizer.zero_grad(set_to_none=True)
                        (sup + anc).backward()
                        torch.nn.utils.clip_grad_norm_(model.policy.parameters(), 1.0)
                        optimizer.step()

                sc = float(np.mean(ep_scores))
                dg_row = {"iter": it + 1, "town": tw, "beta": beta, "moving": len(buf_moving), "stopped_kept": len(stop_sample), "mean_driving_score": round(sc, 2)}
                dagger_hist.append(dg_row)
                print(f"[V4 DAgger {it + 1}/5] {dg_row}", flush=True)
                if sc >= best_dg_score or not Path(dagger_ckpt).is_file():
                    best_dg_score = sc
                    torch.save({"model": model.state_dict(), "config": cfg, "dagger": dg_row}, dagger_ckpt)
            if commit_fn is not None:
                commit_fn()
        finally:
            env.close()
    else:
        print(f"[V4 DAgger] Skipping DAgger; reusing existing {dagger_ckpt}", flush=True)

    # Stage 3b: KL-Anchored PPO RL from best balanced DAgger checkpoint
    dg_blob = torch.load(dagger_ckpt, map_location=device, weights_only=True)
    model.load_state_dict(dg_blob["model"] if "model" in dg_blob else dg_blob, strict=False)
    wrapper = RLPolicyWrapper(model, num_vs_tokens=int(cfg["vector_space"]["num_queries"])).to(device)
    init_stds = [math.log(0.10)] * 16 + [math.log(0.45), math.log(0.50)]
    wrapper.log_std = torch.nn.Parameter(torch.tensor(init_stds, dtype=torch.float32, device=device))
    ppo_opt = torch.optim.AdamW(list(wrapper.system.policy.parameters()) + list(wrapper.value_head.parameters()) + [wrapper.log_std], lr=8e-5, weight_decay=1e-3)

    env_rl = CarlaClosedLoopEnv(host=host, port=port, town="Town10HD", enable_depth=False)
    towns = _discover_real_towns(env_rl)
    if rays is None:
        rays = compute_static_camera_rays(env_rl.calibs, feat_hw[0], feat_hw[1]).to(device)
    best_rl_score = -1.0
    ppo_hist = []
    try:
        ep_idx = 0
        for upd in range(12):
            tw_ppo = towns[0] if upd < 8 else towns[-1]
            ctx_l, rt_l, sp_l, act_l, lp_l, rew_l, done_l, val_l = [], [], [], [], [], [], [], []
            ep_scores, ep_cols = [], []
            sample, _ = env_rl.reset(route_idx=(ep_idx * 4) % 140, town=tw_ppo, num_vehicles=24, num_pedestrians=14, weather_idx=ep_idx % 4, max_steps=340)
            pid.reset()
            win = [sample] * win_t
            cur_cols, cur_reds, last_m = 0, 0, StepMetrics()
            wrapper.eval()
            for _s in range(512):
                with torch.no_grad():
                    imgs = torch.stack([torch.from_numpy(f.rgb_6cam).permute(0, 3, 1, 2).float() / 255.0 for f in win], dim=0).unsqueeze(0).to(device)
                    rel_l = [np.eye(4, dtype=np.float32)] + [relative_pose_se3(win[k - 1].ego_pose_4x4, win[k].ego_pose_4x4) for k in range(1, len(win))]
                    rel_t = torch.from_numpy(np.stack(rel_l, axis=0)).unsqueeze(0).to(device)
                    nav_t = torch.from_numpy(rasterize_nav_map(sample.route_waypoints)).unsqueeze(0).to(device)
                    fhr = sample.metadata.get("front_rgb_hr") if sample.metadata else None
                    fhr_t = torch.from_numpy(fhr).permute(2, 0, 1).unsqueeze(0).float().to(device) / 255.0 if fhr is not None else imgs[:, -1, 0]
                    with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
                        b, t_l, n_c, c, h, w = imgs.shape
                        feats = wrapper.system.backbone(imgs.reshape(b * t_l, n_c, c, h, w)).reshape(b, t_l, n_c, -1, feat_hw[0], feat_hw[1])
                        vs = wrapper.system.vector_space(feats, rays, rel_poses_step=rel_t, nav_map=nav_t)
                        perc = wrapper.system.vector_space.predict_perception(vs, front_cam_feats=feats[:, -1, 0], front_rgb=fhr_t)
                        pctx = torch.cat([vs, perc["semantic_tokens"]], dim=1).float()
                    rt_t = torch.from_numpy(sample.route_waypoints).unsqueeze(0).float().to(device)
                    sp_t = torch.tensor([[sample.ego_speed_mps]], dtype=torch.float32, device=device)
                    adict, ract, lp, val = wrapper.act(pctx, rt_t, sp_t, deterministic=False)
                    safe = shield.filter_controls(
                        adict["waypoints"], adict["target_speed"], adict["stop_prob"],
                        torch.sigmoid(perc["bev_semantic_logits"][0].float()).cpu().numpy(),
                        torch.softmax(perc["tl_logits"][0].float(), dim=-1).cpu().numpy(), float(perc["tl_dist"][0, 0].item()),
                        torch.softmax(perc["sign_logits"][0].float(), dim=-1).cpu().numpy(), float(perc["sign_dist"][0, 0].item()),
                        voxel_occ_probs=torch.sigmoid(perc["voxel_occ_logits"][0].float()).cpu().numpy(),
                    )
                    ts, stp = safe.target_speed, safe.stop_prob
                    if safe.reason == "CLEAR" and sample.ego_speed_mps < 1.2 and float(adict["waypoints"][-1, 0]) > 2.5:
                        ts, stp = max(ts, 3.2), min(stp, 0.30)
                    cmd = pid.step(adict["waypoints"], ts, sample.ego_speed_mps, stop_prob=stp, dt=0.1)

                nxt, rew, done, info = env_rl.step(cmd.steer, cmd.throttle, cmd.brake)
                last_m = info["metrics"]
                if last_m.collision_type != "none":
                    cur_cols += 1
                if last_m.red_light_violation:
                    cur_reds += 1
                ctx_l.append(pctx[0]); rt_l.append(rt_t[0]); sp_l.append(sp_t[0])
                act_l.append(ract[0]); lp_l.append(lp[0])
                rew_l.append(torch.tensor(rew, dtype=torch.float32, device=device))
                done_l.append(torch.tensor(1.0 if done else 0.0, dtype=torch.float32, device=device))
                val_l.append(val[0])
                if done:
                    ep_scores.append(float(last_m.route_completion_pct) * (0.6 ** cur_cols) * (0.7 ** cur_reds))
                    ep_cols.append(cur_cols)
                    ep_idx += 1
                    sample, _ = env_rl.reset(route_idx=(ep_idx * 4) % 140, town=tw_ppo, num_vehicles=24, num_pedestrians=14, weather_idx=ep_idx % 4, max_steps=340)
                    pid.reset()
                    win = [sample] * win_t
                    cur_cols, cur_reds = 0, 0
                else:
                    win = win[1:] + [nxt]
                    sample = nxt

            if not ep_scores:
                ep_scores.append(float(last_m.route_completion_pct) * (0.6 ** cur_cols) * (0.7 ** cur_reds))
                ep_cols.append(cur_cols)
            adv_t, ret_t = compute_gae(torch.stack(rew_l), torch.stack(val_l), torch.stack(done_l))
            wrapper.system.policy.train()
            wrapper.value_head.train()
            pstat = ppo_update(wrapper, ppo_opt, torch.stack(ctx_l), torch.stack(rt_l), torch.stack(sp_l), torch.stack(act_l), torch.stack(lp_l), adv_t, ret_t, kl_coef=0.02)
            m_sc = float(np.mean(ep_scores))
            prow = {"update": upd + 1, "mean_driving_score": round(m_sc, 2), "collisions": int(sum(ep_cols)), **pstat}
            ppo_hist.append(prow)
            print(f"[V4 PPO {upd + 1}/12] {prow}", flush=True)
            if m_sc >= best_rl_score or not Path(rl_ckpt).is_file():
                best_rl_score = m_sc
                torch.save({"model": wrapper.system.state_dict(), "config": cfg, "ppo": prow}, rl_ckpt)
                if commit_fn is not None:
                    commit_fn()
    finally:
        env_rl.close()

    return {"dagger": dagger_hist, "ppo": ppo_hist}


def main() -> None:
    parser = argparse.ArgumentParser(description="FSD-CARLA V4 RunPod Pipeline")
    parser.add_argument("--stage", choices=("all", "collect", "train_perc", "dagger_ppo", "eval_reel"), default="all")
    parser.add_argument("--dataset-dir", default="/workspace/ue58_v4_dataset")
    parser.add_argument("--out-dir", default="/workspace/v4_outputs")
    parser.add_argument("--config", default="configs/train_policy_v4.yaml")
    parser.add_argument("--episodes", type=int, default=150)
    parser.add_argument("--warm-start", default="")
    parser.add_argument("--mmap-dir", default="/tmp/v4_mmap")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    perc_ckpt = out_dir / "policy_v4_perc.pt"
    dagger_ckpt = out_dir / "policy_v4_dagger.pt"
    rl_ckpt = out_dir / "policy_v4_rl.pt"
    best_ckpt = out_dir / "policy_v4_best.pt"

    if args.stage in ("all", "collect"):
        with CarlaServerProcess(port=2000, quality_level=None, startup_timeout_s=150.0):
            c_info = collect_v4_dataset(args.dataset_dir, total_episodes=args.episodes, config_path=args.config)
        print("V4 COLLECT DONE:", c_info, flush=True)

    if args.stage in ("all", "train_perc"):
        t_info = train_v4_perception(
            args.dataset_dir,
            perc_ckpt,
            out_dir / "v4_perception_metrics.json",
            config_path=args.config,
            mmap_cache_dir=args.mmap_dir or None,
            warm_start_ckpt=args.warm_start or None,
        )
        print("V4 PERCEPTION DONE:", {k: v for k, v in t_info.items() if k != "history"}, flush=True)

    if args.stage in ("all", "dagger_ppo"):
        with CarlaServerProcess(port=2000, quality_level=None, startup_timeout_s=150.0):
            dp_info = run_v4_balanced_dagger_and_ppo(perc_ckpt, dagger_ckpt, rl_ckpt, config_path=args.config)
        print("V4 DAGGER+PPO DONE:", dp_info, flush=True)

    if args.stage in ("all", "eval_reel"):
        from eval.carla_v4_action_reel import evaluate_v4_30routes_and_action_reel

        with CarlaServerProcess(port=2000, quality_level=None, startup_timeout_s=150.0):
            cands = [p for p in (rl_ckpt, dagger_ckpt, perc_ckpt) if p.is_file()]
            chosen = cands[0]
            if len(cands) > 1:
                best_s = -1.0
                for c in cands:
                    sub = evaluate_v4_30routes_and_action_reel(c, num_routes=6, max_steps_per_route=450, output_dir=out_dir / f"pick_{c.stem}", build_reel=False)
                    print(f"[V4 Candidate {c.name}] score={sub['mean_driving_score']} comp={sub['mean_route_completion_pct']}%", flush=True)
                    if sub["mean_driving_score"] > best_s:
                        best_s = sub["mean_driving_score"]
                        chosen = c
            import shutil

            shutil.copy2(chosen, best_ckpt)
            res = evaluate_v4_30routes_and_action_reel(best_ckpt, num_routes=30, max_steps_per_route=800, output_dir=out_dir)
        print("V4 EVAL30 + ACTION REEL DONE:", {k: v for k, v in res.items() if k != "routes"}, flush=True)


if __name__ == "__main__":
    main()

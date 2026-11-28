"""UE 5.8 Perception V3 Fine-Tuning: Autonomous CARLA 1.0 Data Collection + Unfrozen 8-Ch BEV/Voxel/TL Training."""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader, Dataset

from data_pipeline.bev_targets import rasterize_bev_targets, rasterize_nav_map
from models.geometry import (
    BEV_GRID_SIZE,
    BEV_OUT_SIZE,
    BEV_SEM_CHANNELS,
    VOXEL_Z_BINS,
    CameraCalibration,
    compute_static_camera_rays,
    load_sensor_rig,
    relative_pose_se3,
)
from models.pid_controller import PurePursuitPID
from models.vector_space import expand_legacy_bev_state_dict
from sim.carla_env import CarlaClosedLoopEnv
from training.train_policy import PolicySystem, _worker_init_fn


def _encode_jpg_list(img_bgr_or_rgb: np.ndarray, quality: int = 88) -> bytes:
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(img_bgr_or_rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise RuntimeError("Failed to JPEG-encode camera frame")
    return buf.tobytes()


def _decode_jpg_rgb(raw_bytes: bytes) -> np.ndarray:
    arr = np.frombuffer(raw_bytes, dtype=np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if bgr is None:
        raise RuntimeError("Failed to JPEG-decode camera frame")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def _spawn_crossing_pedestrians_ahead(env: CarlaClosedLoopEnv, rng: np.random.Generator, dist_ahead_m: float = 26.0) -> list:
    """Spawn pedestrians on sidewalk/curb ahead of ego so UE 5.8 dataset captures real crosswalk events."""
    carla = env.carla
    bp_lib = env.world.get_blueprint_library()
    walker_bps = list(bp_lib.filter("walker.pedestrian.*"))
    if not walker_bps or env._ego is None:
        return []
    wp = env.map.get_waypoint(env._ego.get_transform().location, project_to_road=True)
    if wp is None:
        return []
    nxts = wp.next(float(dist_ahead_m))
    if not nxts:
        return []
    cwp = nxts[0]
    fwd = cwp.transform.get_forward_vector()
    right = cwp.transform.get_right_vector()
    spawned = []
    side_sign = 1.0 if rng.random() < 0.5 else -1.0
    for idx, lat_m in enumerate((4.6, 5.8)):
        loc = cwp.transform.location + fwd * (idx * 1.1) + right * (side_sign * lat_m)
        loc.z += 0.9
        wbp = walker_bps[int(rng.integers(0, len(walker_bps)))]
        if wbp.has_attribute("is_invincible"):
            wbp.set_attribute("is_invincible", "true")
        yaw = cwp.transform.rotation.yaw + (90.0 if side_sign < 0 else -90.0)
        actor = env.world.try_spawn_actor(wbp, carla.Transform(loc, carla.Rotation(yaw=yaw)))
        if actor is not None:
            env._npc_walkers.append(actor)
            spawned.append((actor, right * (-side_sign)))
    return spawned


def _spawn_workzone_props_ahead(env: CarlaClosedLoopEnv, rng: np.random.Generator, dist_ahead_m: float = 28.0) -> None:
    """Spawn construction cones/barriers ahead and register them in env._extra_obstacles."""
    carla = env.carla
    bp_lib = env.world.get_blueprint_library()
    cone_cands = []
    for pat in ("static.prop.constructioncone", "static.prop.trafficcone01", "static.prop.streetbarrier"):
        cone_cands.extend(list(bp_lib.filter(pat)))
    if not cone_cands or env._ego is None:
        return
    wp = env.map.get_waypoint(env._ego.get_transform().location, project_to_road=True)
    if wp is None:
        return
    nxts = wp.next(float(dist_ahead_m))
    if not nxts:
        return
    base_wp = nxts[0]
    fwd = base_wp.transform.get_forward_vector()
    right = base_wp.transform.get_right_vector()
    side = 0.85 if rng.random() < 0.5 else -0.85
    for dx, dy in ((0.0, side), (2.5, side * 0.7), (5.0, side * 0.4), (7.5, side)):
        bp = cone_cands[int(rng.integers(0, len(cone_cands)))]
        loc = base_wp.transform.location + fwd * dx + right * dy
        loc.z += 0.15
        act = env.world.try_spawn_actor(bp, carla.Transform(loc, base_wp.transform.rotation))
        if act is not None:
            env._extra_obstacles.append(act)


def collect_ue58_dataset(
    output_dir: str | Path,
    town: str = "Town10HD",
    num_episodes: int = 28,
    steps_per_ep: int = 240,
    host: str = "127.0.0.1",
    port: int = 2000,
    config_path: str | Path = "configs/train_policy.yaml",
) -> dict:
    """Collect diverse UE 5.8 autonomous expert episodes with 8-ch BEV + 3D Voxel labels."""
    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    with open(config_path, "r", encoding="utf-8") as fp:
        cfg = yaml.safe_load(fp)

    pid = PurePursuitPID(**cfg["pid_controller"])
    env = CarlaClosedLoopEnv(host=host, port=port, town=town)
    carla = env.carla
    weathers = [
        carla.WeatherParameters.ClearNoon,
        carla.WeatherParameters.HardRainSunset,
        carla.WeatherParameters.WetNoon,
        carla.WeatherParameters.CloudySunset,
        carla.WeatherParameters.SoftRainNoon,
        carla.WeatherParameters.ClearSunset,
    ]
    rng = np.random.default_rng(2026)
    total_frames = 0
    total_ped_frames = 0
    shard_paths: list[str] = []

    try:
        for ep in range(num_episodes):
            pid.reset()
            sample, _ = env.reset(
                route_idx=(ep * 3) % 120,
                town=town,
                num_vehicles=28 + (ep % 3) * 5,
                num_pedestrians=24 + (ep % 4) * 4,
                weather_idx=ep % 4,
                max_steps=steps_per_ep + 20,
            )
            env.world.set_weather(weathers[ep % len(weathers)])

            cross_walkers = []
            if ep < 24 and ep % 2 == 0:
                cross_walkers = _spawn_crossing_pedestrians_ahead(env, rng, dist_ahead_m=float(rng.uniform(22.0, 34.0)))
            if ep % 3 == 0:
                _spawn_workzone_props_ahead(env, rng, dist_ahead_m=float(rng.uniform(24.0, 36.0)))

            cam_jpgs: list[np.ndarray] = []
            hr_jpgs: list[bytes] = []
            ego_poses: list[np.ndarray] = []
            ego_speeds: list[float] = []
            routes: list[np.ndarray] = []
            expert_wps: list[np.ndarray] = []
            tgt_speeds: list[float] = []
            stop_flags: list[float] = []
            bev_sems: list[np.ndarray] = []
            bev_vels: list[np.ndarray] = []
            bev_masks: list[np.ndarray] = []
            vox_occs: list[np.ndarray] = []
            tl_states: list[int] = []
            tl_dists: list[float] = []
            sign_states: list[int] = []
            sign_dists: list[float] = []
            haz_flags: list[list[float]] = []

            for step_i in range(steps_per_ep):
                if cross_walkers:
                    for pw, wdir in cross_walkers:
                        try:
                            wc = carla.WalkerControl()
                            if 8 <= step_i <= 115:
                                wc.direction = wdir
                                wc.speed = 1.4
                            else:
                                wc.speed = 0.0
                            pw.apply_control(wc)
                        except Exception:
                            pass

                front_hr = sample.metadata.get("front_rgb_hr") if sample.metadata else sample.rgb_6cam[0]
                map_bev = sample.metadata.get("map_bev") if sample.metadata else None
                bev = rasterize_bev_targets(
                    sample.agents,
                    sample.route_waypoints,
                    sample.expert_waypoints,
                    map_bev=map_bev,
                    sem_channels=BEV_SEM_CHANNELS,
                )

                # Pack 6 camera JPEG streams as object array of bytes
                row_jpgs = np.empty(6, dtype=object)
                for ci in range(6):
                    row_jpgs[ci] = _encode_jpg_list(sample.rgb_6cam[ci], quality=85)
                cam_jpgs.append(row_jpgs)
                hr_jpgs.append(_encode_jpg_list(front_hr, quality=88))
                ego_poses.append(sample.ego_pose_4x4.astype(np.float32))
                ego_speeds.append(float(sample.ego_speed_mps))
                routes.append(sample.route_waypoints.astype(np.float32))
                expert_wps.append(sample.expert_waypoints.astype(np.float32))
                tgt_speeds.append(float(sample.target_speed_mps))
                stop_flags.append(float(sample.stop_flag))
                bev_sems.append((bev["bev_semantic"] > 0.5).astype(np.uint8))
                bev_vels.append(bev["bev_velocity"].astype(np.float16))
                bev_masks.append((bev["bev_vel_mask"] > 0.5).astype(np.uint8))
                vox_occs.append((bev["voxel_occ"] > 0.5).astype(np.uint8))
                tl_states.append(int(sample.traffic_light_state))
                tl_dists.append(float(sample.traffic_light_dist_m))
                sign_states.append(int(sample.sign_state))
                sign_dists.append(float(sample.sign_dist_m))
                haz_flags.append([float(bev["hazard_obstacle"]), float(bev["hazard_pedestrian"])])
                if float(bev["hazard_pedestrian"]) > 0.5 or bev["bev_semantic"][1].sum() > 0:
                    total_ped_frames += 1

                cmd = pid.step(
                    sample.expert_waypoints,
                    sample.target_speed_mps,
                    sample.ego_speed_mps,
                    stop_prob=sample.stop_flag,
                    dt=0.1,
                )
                # Inject mild DAgger recovery perturbations on 15% of driving steps
                if float(rng.random()) < 0.15 and sample.ego_speed_mps > 1.0:
                    cmd.steer = float(np.clip(cmd.steer + rng.normal(0.0, 0.045), -1.0, 1.0))

                sample, _r, done, _info = env.step(cmd.steer, cmd.throttle, cmd.brake)
                if done:
                    break

            if len(cam_jpgs) >= 12:
                shard_file = out_root / f"ep_{ep:03d}.npz"
                np.savez(
                    shard_file,
                    cam_jpgs=np.stack(cam_jpgs, axis=0),
                    hr_jpgs=np.array(hr_jpgs, dtype=object),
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
                )
                shard_paths.append(str(shard_file))
                total_frames += len(cam_jpgs)
            print(
                f"[UE5.8 Collect] ep={ep + 1}/{num_episodes} frames={len(cam_jpgs)} total_frames={total_frames} ped_frames={total_ped_frames}",
                flush=True,
            )
    finally:
        env.close()

    return {
        "num_shards": len(shard_paths),
        "total_frames": total_frames,
        "ped_frames": total_ped_frames,
        "dataset_dir": str(out_root),
    }


class UE58ShardWindowDataset(Dataset):
    """T=4 temporal window dataset backed by JPEG-compressed UE 5.8 episode `.npz` shards."""

    def __init__(
        self,
        shard_paths: list[Path],
        calibs: list[CameraCalibration],
        window_size: int = 4,
        feat_hw: tuple[int, int] = (18, 32),
    ) -> None:
        self.window_size = window_size
        self.static_rays = compute_static_camera_rays(calibs, feat_hw[0], feat_hw[1])
        self.episodes: list[dict[str, np.ndarray]] = []
        self.index: list[tuple[int, int]] = []

        for sp in shard_paths:
            blob = np.load(sp, allow_pickle=True)
            ep_dict = {k: blob[k] for k in blob.files}
            n = int(ep_dict["ego_speeds"].shape[0])
            if n < window_size:
                continue
            ei = len(self.episodes)
            self.episodes.append(ep_dict)
            for fi in range(window_size - 1, n):
                self.index.append((ei, fi))

    def __len__(self) -> int:
        return len(self.index)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        ei, end_fi = self.index[idx]
        ep = self.episodes[ei]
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
            "rel_poses": torch.from_numpy(np.stack(rel_poses, axis=0)),
            "static_rays": self.static_rays,
            "route_waypoints": torch.from_numpy(route).float(),
            "ego_speed": torch.tensor([float(ep["ego_speeds"][end_fi])], dtype=torch.float32),
            "expert_waypoints": torch.from_numpy(ep["expert_wps"][end_fi]).float(),
            "target_speed": torch.tensor([float(ep["tgt_speeds"][end_fi])], dtype=torch.float32),
            "stop_flag": torch.tensor([float(ep["stop_flags"][end_fi])], dtype=torch.float32),
            "bev_semantic": torch.from_numpy(ep["bev_sems"][end_fi]).float(),
            "bev_velocity": torch.from_numpy(ep["bev_vels"][end_fi]).float(),
            "bev_vel_mask": torch.from_numpy(ep["bev_masks"][end_fi]).float(),
            "voxel_occ": torch.from_numpy(ep["vox_occs"][end_fi]).float(),
            "nav_map": torch.from_numpy(rasterize_nav_map(route)).float(),
            "traffic_light_state": torch.tensor(int(ep["tl_states"][end_fi]), dtype=torch.long),
            "traffic_light_dist": torch.tensor([float(ep["tl_dists"][end_fi])], dtype=torch.float32),
            "sign_state": torch.tensor(int(ep["sign_states"][end_fi]), dtype=torch.long),
            "sign_dist": torch.tensor([float(ep["sign_dists"][end_fi])], dtype=torch.float32),
            "hazard_flags": torch.from_numpy(ep["haz_flags"][end_fi]).float(),
        }


@torch.no_grad()
def _evaluate_ue58_v3(model: PolicySystem, loader: DataLoader, device: torch.device) -> dict[str, float]:
    model.eval()
    total = 0
    ade_sum = 0.0
    inter = np.zeros(BEV_SEM_CHANNELS, dtype=np.float64)
    union = np.zeros(BEV_SEM_CHANNELS, dtype=np.float64)
    vox_inter, vox_union = 0.0, 0.0
    tl_correct, red_tp, red_tot = 0, 0, 0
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
        sem_g = (batch["bev_semantic"].numpy() > 0.5)
        n_ch = min(sem_p.shape[1], sem_g.shape[1], BEV_SEM_CHANNELS)
        for ch in range(n_ch):
            inter[ch] += float(np.logical_and(sem_p[:, ch], sem_g[:, ch]).sum())
            union[ch] += float(np.logical_or(sem_p[:, ch], sem_g[:, ch]).sum())

        vp = (torch.sigmoid(perc["voxel_occ_logits"].float()).cpu().numpy() > 0.45)
        vg = (batch["voxel_occ"].numpy() > 0.5)
        vox_inter += float(np.logical_and(vp, vg).sum())
        vox_union += float(np.logical_or(vp, vg).sum())

        tl_p = perc["tl_logits"].argmax(dim=-1).cpu()
        tl_g = batch["traffic_light_state"]
        tl_correct += int((tl_p == tl_g).sum().item())
        rm = tl_g == 3
        red_tot += int(rm.sum().item())
        red_tp += int(((tl_p == 3) & rm).sum().item())

    names = ("veh", "ped", "obs", "drivable", "const", "lane_dashed", "lane_solid", "crosswalk")
    metrics = {f"val_{names[c]}_iou": round(float(inter[c] / max(1.0, union[c])), 4) for c in range(BEV_SEM_CHANNELS)}
    metrics.update(
        {
            "val_vox_iou": round(float(vox_inter / max(1.0, vox_union)), 4),
            "val_tl_acc": round(tl_correct / max(1, total), 4),
            "val_red_light_recall": round(red_tp / max(1, red_tot), 4),
            "val_ade_m": round(ade_sum / max(1, total), 4),
        }
    )
    return metrics


def train_ue58_perception(
    dataset_dir: str | Path,
    base_ckpt: str | Path,
    output_ckpt: str | Path,
    metrics_out: str | Path,
    config_path: str | Path = "configs/train_policy.yaml",
    sensors_yaml: str | Path = "configs/sensors.yaml",
    epochs: int = 8,
    batch_size: int = 16,
    lr: float = 3e-4,
    wandb_project: str | None = "fsd-carla",
) -> dict:
    """Fine-tune unfrozen Backbone last blocks + VectorSpace + Policy on UE 5.8 8-ch BEV & Voxels."""
    with open(config_path, "r", encoding="utf-8") as fp:
        cfg = yaml.safe_load(fp)
    cfg["backbone"]["freeze_backbone"] = False
    cfg["backbone"]["unfreeze_last_n_blocks"] = 2

    shards = sorted(Path(dataset_dir).glob("ep_*.npz"))
    if len(shards) < 4:
        raise RuntimeError(f"Expected >=4 shards in {dataset_dir}, found {len(shards)}")
    n_val = max(3, int(round(len(shards) * 0.12)))
    train_shards, val_shards = shards[:-n_val], shards[-n_val:]

    calibs, _ = load_sensor_rig(sensors_yaml, preset="bench2drive_6cam")
    win_t = int(cfg["vector_space"]["temporal_frames"])
    feat_hw = (18, 32) if cfg["backbone"]["name"] == "convnext_tiny" else (9, 16)
    train_ds = UE58ShardWindowDataset(train_shards, calibs, window_size=win_t, feat_hw=feat_hw)
    val_ds = UE58ShardWindowDataset(val_shards, calibs, window_size=win_t, feat_hw=feat_hw)

    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True, num_workers=4, pin_memory=True, worker_init_fn=_worker_init_fn
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=True, worker_init_fn=_worker_init_fn
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16

    model = PolicySystem(cfg, pretrained_backbone=False).to(device)
    if Path(base_ckpt).is_file():
        blob = torch.load(base_ckpt, map_location=device, weights_only=True)
        state = expand_legacy_bev_state_dict(blob["model"] if "model" in blob else blob, target_sem_channels=BEV_SEM_CHANNELS)
        model.load_state_dict(state, strict=False)

    # Explicitly unfreeze VectorSpace (bev_unet + voxel_occ + tl_hazard_head), last backbone blocks & Policy
    model.vector_space.requires_grad_(True)
    model.policy.requires_grad_(True)
    bb_params = [p for p in model.backbone.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        [
            {"params": model.vector_space.parameters(), "lr": lr},
            {"params": bb_params, "lr": lr * 0.1},
            {"params": model.policy.parameters(), "lr": lr * 0.5},
        ],
        weight_decay=1e-2,
    )
    total_steps = max(1, epochs * len(train_loader))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps, eta_min=1e-6)

    if wandb_project:
        import wandb

        wandb.init(project=wandb_project, config={"stage": "ue58_perception_v3", **cfg}, name="ue58-perception-v3")

    out_ckpt = Path(output_ckpt)
    out_ckpt.parent.mkdir(parents=True, exist_ok=True)
    Path(metrics_out).parent.mkdir(parents=True, exist_ok=True)

    best_score = -1e9
    best_metrics: dict[str, float] = {}
    history = []

    for epoch in range(1, epochs + 1):
        t0 = time.perf_counter()
        model.train()
        loss_sum = 0.0
        n_steps = 0
        for batch in train_loader:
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
                pred, vs_tokens, perc_out = model.forward_window(
                    imgs, rel_poses, rays, route, speed, nav_map=nav_map, front_rgb_hr=front_hr
                )
                perc_loss, _ = model.vector_space.compute_perception_loss(perc_out, batch)
                pol_ctx = torch.cat([vs_tokens, perc_out["semantic_tokens"]], dim=1)
                pol_loss, _ = model.policy.compute_loss(pol_ctx, route, speed, gt_wp, gt_spd, gt_stop)
                loss = perc_loss + 0.4 * pol_loss

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            loss_sum += float(loss.item())
            n_steps += 1

        val_m = _evaluate_ue58_v3(model, val_loader, device)
        row = {"epoch": epoch, "train_loss": round(loss_sum / max(1, n_steps), 4), "sec": round(time.perf_counter() - t0, 1), **val_m}
        history.append(row)
        print(f"[UE5.8 Perc V3 Ep {epoch}/{epochs}] {row}", flush=True)
        if wandb_project:
            import wandb

            wandb.log(row)

        val_score = (
            2.0 * val_m["val_ped_iou"]
            + val_m["val_veh_iou"]
            + 0.5 * (val_m["val_obs_iou"] + val_m["val_lane_dashed_iou"] + val_m["val_lane_solid_iou"] + val_m["val_crosswalk_iou"] + val_m["val_vox_iou"])
            - 0.1 * val_m["val_ade_m"]
        )
        if val_score >= best_score:
            best_score = val_score
            best_metrics = row
            torch.save({"model": model.state_dict(), "config": cfg, "ue58_v3_metrics": row}, out_ckpt)

    summary = {
        "stage": "ue58_perception_v3",
        "train_windows": len(train_ds),
        "val_windows": len(val_ds),
        "output_ckpt": str(out_ckpt),
        "best_metrics": best_metrics,
        "history": history,
    }
    with open(metrics_out, "w", encoding="utf-8") as fp:
        json.dump(summary, fp, indent=2)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="UE 5.8 8-Ch Perception V3 Fine-Tuning")
    parser.add_argument("--dataset-dir", required=True)
    parser.add_argument("--base-ckpt", required=True)
    parser.add_argument("--output-ckpt", default="/checkpoints/policy/policy_ue58_perc_v3.pt")
    parser.add_argument("--metrics-out", default="/checkpoints/ue58_finetune/metrics.json")
    args = parser.parse_args()
    res = train_ue58_perception(args.dataset_dir, args.base_ckpt, args.output_ckpt, args.metrics_out)
    print(res)


if __name__ == "__main__":
    main()

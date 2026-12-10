"""RunPod BF16 Trainer for GeoFlowRealityView (Geometry-Guided 3D-Bridge Generative Flow, <1GB VRAM, 35-50 FPS)."""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from models.common.geometry import CameraCalibration, load_sensor_rig
from models.reality_view.geo_flow_refiner import (
    GeoFlowRealityView,
    VGGPerceptualLoss,
    build_drone_calibration_from_pose,
    build_orbital_pose,
    project_ego_footprint_mask,
    project_multiframe_to_view,
)
from training.finetune_ue58_perception import _decode_jpg_rgb


class UE58GeoFlowDataset(Dataset):
    """Daytime/sunset 6-cam + HD depth + temporal ground memory -> 3D projected view + GT drone view dataset."""

    def __init__(
        self,
        shard_paths: list[Path],
        calibs: list[CameraCalibration],
        frame_stride: int = 3,
        out_hw: tuple[int, int] = (288, 512),
        skip_dark_night: bool = True,
    ) -> None:
        self.shards: list[dict] = []
        self.index: list[tuple[int, int]] = []
        self.calibs = calibs
        self.out_hw = (int(out_hw[0]), int(out_hw[1]))
        stride = max(1, int(frame_stride))

        skipped_depth = 0
        for sp in shard_paths:
            blob = np.load(sp, allow_pickle=True)
            if "drone_jpgs" not in blob or "depths_low" not in blob or "ego_poses" not in blob:
                continue
            weather = str(blob["weather_name"]) if "weather_name" in blob else ""
            if skip_dark_night and "Night" in weather:
                continue
            n = min(int(blob["ego_speeds"].shape[0]), len(blob["drone_jpgs"]), len(blob["depths_low"]), len(blob["ego_poses"]))
            if n < 6:
                continue
            # Skip shards with dummy constant depth (e.g. 200.0m) or pitch-black frames
            dep_mid = np.asarray(blob["depths_low"][n // 2], dtype=np.float32)
            if float(((dep_mid > 0.5) & (dep_mid < 85.0)).mean()) < 0.15:
                skipped_depth += 1
                continue
            dr_mid = _decode_jpg_rgb(bytes(blob["drone_jpgs"][n // 2]))
            if skip_dark_night and float(dr_mid.mean()) < 48.0:
                continue

            dp = (
                np.asarray(blob["drone_cam_pose"], dtype=np.float32).reshape(-1)
                if "drone_cam_pose" in blob
                else np.array([-14.5, 0.0, 9.0, -17.0, 84.0, 0.0], dtype=np.float32)
            )
            dx, dy = float(dp[0]), float(dp[1])
            pitch_d = float(dp[3]) if len(dp) > 3 else -17.0
            yaw_d = float(dp[5]) if len(dp) >= 6 else 0.0
            rad_m = math.hypot(dx, dy)
            cam_pose_4d = np.array(
                [math.sin(math.radians(yaw_d)), math.cos(math.radians(yaw_d)), pitch_d / 45.0, rad_m / 15.0],
                dtype=np.float32,
            )
            target_calib = build_drone_calibration_from_pose(dp, width=self.out_hw[1], height=self.out_hw[0])
            ego_mask = project_ego_footprint_mask(target_calib)
            town = str(blob["town"]) if "town" in blob else "Town"
            self.shards.append(
                {
                    "cam_jpgs": blob["cam_jpgs"],
                    "drone_jpgs": blob["drone_jpgs"],
                    "depths_low": blob["depths_low"],
                    "ego_poses": np.asarray(blob["ego_poses"], dtype=np.float32),
                    "cam_pose": cam_pose_4d,
                    "target_calib": target_calib,
                    "ego_mask": ego_mask,
                    "yaw_deg": yaw_d,
                    "town": town,
                    "weather": weather,
                    "name": sp.stem,
                    "n_frames": n,
                }
            )
            si = len(self.shards) - 1
            for fi in range(0, n, stride):
                self.index.append((si, fi))
        if skipped_depth:
            print(f"[GeoFlow V5.1] Skipped {skipped_depth} shards with invalid/empty depth", flush=True)

    def _load_history(self, s: dict, fi: int) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
        """Load 2 neighbor frames (t-6, t-12, or t+6 fallback) for temporal ground accumulation under ego car."""
        n = s["n_frames"]
        offsets = (-6, -12) if fi >= 12 else ((-6, 6) if fi >= 6 else (6, 12))
        hist = []
        for off in offsets:
            hj = fi + off
            if 0 <= hj < n and hj != fi:
                hc = np.stack([_decode_jpg_rgb(bytes(s["cam_jpgs"][hj, ci])) for ci in range(6)], axis=0)
                hd = np.asarray(s["depths_low"][hj], dtype=np.float32)
                hp = s["ego_poses"][hj]
                hist.append((hc, hd, hp))
        return hist

    def __len__(self) -> int:
        return len(self.index)

    def __getitem__(self, idx: int) -> dict:
        si, fi = self.index[idx]
        s = self.shards[si]
        oh, ow = self.out_hw
        cams = np.stack([_decode_jpg_rgb(bytes(s["cam_jpgs"][fi, ci])) for ci in range(6)], axis=0)
        depths = np.asarray(s["depths_low"][fi], dtype=np.float32)
        pose_cur = s["ego_poses"][fi]
        hist = self._load_history(s, fi)

        proj_rgb, proj_mask = project_multiframe_to_view(
            cams,
            depths,
            pose_cur,
            hist,
            self.calibs,
            s["target_calib"],
            max_depth_m=85.0,
            splat_radius=1,
            depth_upscale=2,
        )
        dr = _decode_jpg_rgb(bytes(s["drone_jpgs"][fi]))
        if dr.shape[:2] != (oh, ow):
            dr = cv2.resize(dr, (ow, oh), interpolation=cv2.INTER_AREA)

        return {
            "gt_rgb": torch.from_numpy(dr).permute(2, 0, 1).float() / 255.0,
            "proj_rgb": torch.from_numpy(proj_rgb).permute(2, 0, 1).float() / 255.0,
            "proj_mask": torch.from_numpy(proj_mask).unsqueeze(0).float(),
            "ego_mask": torch.from_numpy(s["ego_mask"]).unsqueeze(0).float(),
            "cam_pose": torch.from_numpy(s["cam_pose"]),
            "rgb_6cam_raw": cams,
            "depths_raw": depths,
            "ego_pose_raw": pose_cur,
            "history_raw": hist,
            "town": s["town"],
            "weather": s["weather"],
            "yaw_deg": float(s["yaw_deg"]),
        }


def _collate_train(batch: list[dict]) -> dict[str, torch.Tensor]:
    return {
        "gt_rgb": torch.stack([b["gt_rgb"] for b in batch], dim=0),
        "proj_rgb": torch.stack([b["proj_rgb"] for b in batch], dim=0),
        "proj_mask": torch.stack([b["proj_mask"] for b in batch], dim=0),
        "ego_mask": torch.stack([b["ego_mask"] for b in batch], dim=0),
        "cam_pose": torch.stack([b["cam_pose"] for b in batch], dim=0),
    }


def _sync_dir_to_modal(local_dir: Path, volume_name: str, remote_dir: str) -> None:
    if not volume_name:
        return
    clean_remote = "/" + remote_dir.strip("/")
    res = subprocess.run(
        ["modal", "volume", "put", volume_name, str(local_dir), clean_remote, "--force"],
        check=False,
        capture_output=True,
        text=True,
    )
    if res.returncode == 0:
        print(f"[GeoFlow Modal] Synced {local_dir} -> modal://{volume_name}{clean_remote}", flush=True)
    else:
        print(f"[GeoFlow Modal][WARN] Sync failed (rc={res.returncode}): {(res.stderr or res.stdout).strip()}", flush=True)


@torch.inference_mode()
def render_5scenes_3rotations(
    model: GeoFlowRealityView,
    val_ds: UE58GeoFlowDataset,
    device: torch.device,
    out_dir: Path,
    tag: str = "ep1",
    num_steps: int = 4,
) -> dict:
    """Render 5 diverse daytime unseen scenes x 3 orbital rotations (plus GT & 3D projection comparison)."""
    if len(val_ds) == 0:
        return {}
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    oh, ow = val_ds.out_hw
    n_val = len(val_ds)
    pick_indices = sorted({min(n_val - 1, int(i * n_val / 5)) for i in range(5)})
    rotations = [
        ("Rear 0deg", 0.0, -17.5, 12.5, 5.0),
        ("Orbit +45deg", 45.0, -18.0, 12.5, 5.0),
        ("Orbit -45deg", -45.0, -18.0, 12.5, 5.0),
    ]

    rows = []
    psnrs = []
    for si, idx in enumerate(pick_indices):
        sample = val_ds[idx]
        gt_t = sample["gt_rgb"].unsqueeze(0).to(device)
        pr_t = sample["proj_rgb"].unsqueeze(0).to(device)
        mk_t = sample["proj_mask"].unsqueeze(0).to(device)
        cp_t = sample["cam_pose"].unsqueeze(0).to(device)

        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=device.type == "cuda"):
            gen_gt = model.sample(pr_t, mk_t, cp_t, num_steps=num_steps)[0]
        mse = float(F.mse_loss(gen_gt.float(), gt_t[0].float()).item())
        psnr = 10.0 * math.log10(1.0 / max(mse, 1e-8))
        psnrs.append(psnr)

        gt_np = (gt_t[0].permute(1, 2, 0).float().clamp(0, 1) * 255).byte().cpu().numpy()
        proj_np = (pr_t[0].permute(1, 2, 0).float().clamp(0, 1) * 255).byte().cpu().numpy()
        gen_np = (gen_gt.permute(1, 2, 0).float().clamp(0, 1) * 255).byte().cpu().numpy()

        # Render 3 orbital rotations for this scene via multi-frame 3D projection + Generative Flow Bridge
        rot_imgs = []
        for lbl, yaw_d, pitch_d, rad_m, h_m in rotations:
            pose6 = build_orbital_pose(yaw_deg=yaw_d, radius_m=rad_m, height_m=h_m, pitch_deg=pitch_d)
            t_cal = build_drone_calibration_from_pose(pose6, width=ow, height=oh)
            p_rgb, p_msk = project_multiframe_to_view(
                sample["rgb_6cam_raw"],
                sample["depths_raw"],
                sample["ego_pose_raw"],
                sample["history_raw"],
                val_ds.calibs,
                t_cal,
                max_depth_m=85.0,
                splat_radius=1,
                depth_upscale=2,
            )
            p_t = torch.from_numpy(p_rgb).permute(2, 0, 1).unsqueeze(0).float().to(device) / 255.0
            m_t = torch.from_numpy(p_msk).unsqueeze(0).unsqueeze(0).float().to(device)
            c_t = torch.tensor(
                [[math.sin(math.radians(yaw_d)), math.cos(math.radians(yaw_d)), pitch_d / 45.0, rad_m / 15.0]],
                device=device,
                dtype=torch.float32,
            )
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=device.type == "cuda"):
                g_rot = model.sample(p_t, m_t, c_t, num_steps=num_steps, deterministic=True)[0]
            r_np = (g_rot.permute(1, 2, 0).float().clamp(0, 1) * 255).byte().cpu().numpy()
            cv2.putText(r_np, f"S{si+1} {sample['town']} | {lbl}", (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (90, 235, 255), 2)
            rot_imgs.append(r_np)

        gt_l = gt_np.copy()
        cv2.putText(gt_l, f"GT S{si+1} {sample['town']} | PSNR={psnr:.1f}dB", (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (80, 255, 130), 2)
        strip = np.hstack([gt_l] + rot_imgs)
        rows.append(strip)
        cv2.imwrite(str(out_dir / f"geoflow_scene{si+1}_{tag}.png"), cv2.cvtColor(strip, cv2.COLOR_RGB2BGR))

        if si == 0:
            # 3-panel comparison: [Raw Multi-Frame 3D Proj | Generative Flow Output | Ground Truth]
            p_l = proj_np.copy()
            g_l = gen_np.copy()
            cv2.putText(p_l, "RAW 3D PROJECTION (2x HD + Temporal Under-Car)", (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 210, 80), 2)
            cv2.putText(g_l, f"GEOFLOW V5.1 SHARP (4-step, {psnr:.1f}dB)", (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (90, 235, 255), 2)
            trio = np.vstack([p_l, g_l, gt_l])
            cv2.imwrite(str(out_dir / f"val_preview_geoflow_{tag}.png"), cv2.cvtColor(trio, cv2.COLOR_RGB2BGR))

    grid = np.vstack(rows)
    grid_path = out_dir / f"showcase_5scenes_3rotations_{tag}.png"
    cv2.imwrite(str(grid_path), cv2.cvtColor(grid, cv2.COLOR_RGB2BGR))
    return {"mean_val_psnr_db": round(float(np.mean(psnrs)), 2), "per_scene_psnr": [round(p, 2) for p in psnrs], "grid": str(grid_path)}


def train_geo_flow(
    dataset_dir: str = "/workspace/datasets/ue58_v5_dataset",
    out_dir: str = "/workspace/checkpoints/reality_view_geoflow_v51",
    sensors_yaml: str = "configs/sensors.yaml",
    epochs: int = 10,
    batch_size: int = 12,
    frame_stride: int = 3,
    lr: float = 2.5e-4,
    base_ch: int = 96,
    modal_ckpt_vol: str = "fsd-carla-checkpoints",
    require_cuda: bool = False,
) -> dict:
    out_root = Path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if require_cuda and device.type != "cuda":
        raise RuntimeError("CUDA required (--require-cuda)")
    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16

    calibs, _ = load_sensor_rig(sensors_yaml, preset="bench2drive_6cam")
    shards = sorted(Path(dataset_dir).glob("ep_*.npz"))
    if len(shards) < 4:
        raise RuntimeError(f"Expected >=4 shards in {dataset_dir}, got {len(shards)}")
    train_shards = [s for i, s in enumerate(shards) if i % 8 != 7]
    val_shards = [s for i, s in enumerate(shards) if i % 8 == 7] or shards[-4:]

    train_ds = UE58GeoFlowDataset(train_shards, calibs=calibs, frame_stride=frame_stride, out_hw=(288, 512), skip_dark_night=True)
    val_ds = UE58GeoFlowDataset(val_shards, calibs=calibs, frame_stride=max(6, frame_stride * 2), out_hw=(288, 512), skip_dark_night=True)
    print(f"[GeoFlow V5.1] Clean valid-depth daytime shards: train={len(train_ds.shards)} val={len(val_ds.shards)} | frames: train={len(train_ds)} val={len(val_ds)}", flush=True)

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=8 if use_amp else 0,
        pin_memory=use_amp,
        drop_last=True,
        collate_fn=_collate_train,
    )

    model = GeoFlowRealityView(base_ch=base_ch, cond_dim=256).to(device)
    perc_loss = VGGPerceptualLoss().to(device).eval()
    n_trn = sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6
    print(f"[GeoFlow V5.1] Trainable params: {n_trn:.1f}M (base_ch={base_ch}, ~1.2GB VRAM FP16, 25-35 FPS + VGG Perceptual Loss)", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs * len(train_loader)), eta_min=1e-6)

    wb_active = False
    try:
        import wandb
        wandb.init(
            project="fsd-carla",
            name="reality-v51-geoflow-sharp",
            config={"epochs": epochs, "batch_size": batch_size, "lr": lr, "base_ch": base_ch, "params_m": round(n_trn, 2)},
        )
        wb_active = True
    except Exception as exc:
        print(f"[GeoFlow V5.1][WARN] W&B skipped: {exc}", flush=True)

    best_psnr = -1.0
    history = []
    n_batches = max(1, len(train_loader))
    for ep in range(1, epochs + 1):
        t0 = time.perf_counter()
        model.train()
        tr_l = win_l = win_psnr = win_perc = 0.0
        win_n = 0
        step_t0 = time.perf_counter()
        for step_i, batch in enumerate(train_loader, start=1):
            gt = batch["gt_rgb"].to(device, non_blocking=True)
            pr = batch["proj_rgb"].to(device, non_blocking=True)
            mk = batch["proj_mask"].to(device, non_blocking=True)
            em = batch["ego_mask"].to(device, non_blocking=True)
            cp = batch["cam_pose"].to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                loss, stats = model.compute_loss(gt, pr, mk, cp, ego_mask=em, perc_loss=perc_loss)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss in GeoFlow V5.1 ep={ep} step={step_i}: {stats}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            tr_l += stats["total"]
            win_l += stats["total"]
            win_psnr += stats["train_psnr_db"]
            win_perc += stats.get("perc_l", 0.0)
            win_n += 1
            if step_i in (1, 25, 50) or step_i % 100 == 0:
                vram_gb = float(torch.cuda.max_memory_allocated(device) / (1024.0 ** 3)) if use_amp else 0.0
                dt_s = time.perf_counter() - step_t0
                print(
                    f"[GeoFlow V5.1 Ep {ep}/{epochs} Step {step_i}/{n_batches}] "
                    f"loss={win_l/win_n:.4f} perc={win_perc/win_n:.3f} train_psnr={win_psnr/win_n:.2f}dB step_s={dt_s:.2f} vram={vram_gb:.1f}GB",
                    flush=True,
                )
                win_l = win_psnr = win_perc = 0.0
                win_n = 0
                step_t0 = time.perf_counter()

        model.eval()
        vis = render_5scenes_3rotations(model, val_ds, device, out_root, tag=f"ep{ep}", num_steps=4)
        row = {
            "epoch": ep,
            "train_loss": round(tr_l / n_batches, 4),
            "val_psnr_db": vis.get("mean_val_psnr_db", 0.0),
            "per_scene_psnr": vis.get("per_scene_psnr", []),
            "sec": round(time.perf_counter() - t0, 1),
        }
        history.append(row)
        print(f"[GeoFlow V5.1 Ep {ep}/{epochs}] {row}", flush=True)
        if wb_active:
            import wandb
            wandb.log({f"geoflow_v51/{k}": v for k, v in row.items() if isinstance(v, (int, float))})

        if row["val_psnr_db"] >= best_psnr:
            best_psnr = row["val_psnr_db"]
            torch.save(
                {"model": model.state_dict(), "base_ch": base_ch, "cond_dim": 256, "v51_sharp": True, "metrics": row},
                out_root / "reality_geoflow_best.pt",
            )
        (out_root / "geoflow_metrics.json").write_text(json.dumps({"best_val_psnr_db": best_psnr, "history": history}, indent=2), encoding="utf-8")
        if modal_ckpt_vol and (ep == 1 or ep % 2 == 0 or ep == epochs):
            _sync_dir_to_modal(out_root, modal_ckpt_vol, "/reality_view_geoflow_v51")

    return {"best_val_psnr_db": best_psnr, "history": history}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--dataset-dir", default="/workspace/datasets/ue58_v5_dataset")
    p.add_argument("--out-dir", default="/workspace/checkpoints/reality_view_geoflow_v51")
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=12)
    p.add_argument("--frame-stride", type=int, default=3)
    p.add_argument("--lr", type=float, default=2.5e-4)
    p.add_argument("--base-ch", type=int, default=96)
    p.add_argument("--modal-ckpt-vol", default="fsd-carla-checkpoints")
    p.add_argument("--require-cuda", action="store_true")
    args = p.parse_args()
    res = train_geo_flow(
        dataset_dir=args.dataset_dir,
        out_dir=args.out_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        frame_stride=args.frame_stride,
        lr=args.lr,
        base_ch=args.base_ch,
        modal_ckpt_vol=args.modal_ckpt_vol,
        require_cuda=args.require_cuda,
    )
    print("GEOFLOW V5.1 TRAIN DONE:", res["best_val_psnr_db"], flush=True)


if __name__ == "__main__":
    main()

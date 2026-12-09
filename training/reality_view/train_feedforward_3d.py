"""RunPod BF16 Trainer for Feed-Forward 3D View Synthesizer (60+ FPS, full-color, 360-degree orbital)."""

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

from models.common.geometry import compute_static_camera_rays, load_sensor_rig
from models.common.uve_backbone import UniversalVisionEncoder
from models.reality_view.feedforward_3d import FeedForward3DViewSynthesizer
from training.finetune_ue58_perception import _decode_jpg_rgb


class UE58OrbitalFrameDataset(Dataset):
    """Frame-level 6-cam + orbital drone-cam dataset over ue58_v5_dataset .npz shards."""

    def __init__(
        self,
        shard_paths: list[Path],
        frame_stride: int = 3,
        drone_hw: tuple[int, int] = (448, 768),
    ) -> None:
        self.shards: list[dict] = []
        self.index: list[tuple[int, int]] = []
        self.drone_hw = (int(drone_hw[0]), int(drone_hw[1]))
        stride = max(1, int(frame_stride))

        for sp in shard_paths:
            blob = np.load(sp, allow_pickle=True)
            if "drone_jpgs" not in blob:
                continue
            n = min(int(blob["ego_speeds"].shape[0]), len(blob["drone_jpgs"]))
            if n < 2:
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
            town = str(blob["town"]) if "town" in blob else "Town"
            self.shards.append(
                {
                    "cam_jpgs": blob["cam_jpgs"],
                    "drone_jpgs": blob["drone_jpgs"],
                    "cam_pose": cam_pose_4d,
                    "yaw_deg": yaw_d,
                    "town": town,
                    "name": sp.stem,
                }
            )
            si = len(self.shards) - 1
            for fi in range(0, n, stride):
                self.index.append((si, fi))

    def __len__(self) -> int:
        return len(self.index)

    def __getitem__(self, idx: int) -> dict:
        si, fi = self.index[idx]
        s = self.shards[si]
        dh, dw = self.drone_hw
        cams = np.stack([_decode_jpg_rgb(bytes(s["cam_jpgs"][fi, ci])) for ci in range(6)], axis=0)
        rgb_6cam = torch.from_numpy(cams).permute(0, 3, 1, 2).float() / 255.0
        dr = _decode_jpg_rgb(bytes(s["drone_jpgs"][fi]))
        if dr.shape[:2] != (dh, dw):
            dr = cv2.resize(dr, (dw, dh), interpolation=cv2.INTER_AREA)
        drone_rgb = torch.from_numpy(dr).permute(2, 0, 1).float() / 255.0
        return {
            "rgb_6cam": rgb_6cam,
            "drone_rgb": drone_rgb,
            "cam_pose": torch.from_numpy(s["cam_pose"]),
            "town": s["town"],
            "yaw_deg": float(s["yaw_deg"]),
            "shard_name": s["name"],
        }


@torch.no_grad()
def _extract_hd_uve_tokens(
    uve: UniversalVisionEncoder,
    rgb_6cam: torch.Tensor,
    ray_proj: torch.nn.Linear | None,
    cam_emb: torch.Tensor | None,
    cam_rays: torch.Tensor,
    pool_hw: tuple[int, int] = (9, 16),
) -> torch.Tensor:
    feats = uve(rgb_6cam)  # [B, 6, D, Hf, Wf]
    b, n_cam, d, hf, wf = feats.shape
    ph, pw = int(pool_hw[0]), int(pool_hw[1])
    pooled = F.adaptive_avg_pool2d(feats.reshape(b * n_cam, d, hf, wf), (ph, pw))
    tok = pooled.flatten(2).transpose(1, 2).reshape(b, n_cam, ph * pw, d)
    if ray_proj is not None:
        r = cam_rays.permute(0, 3, 1, 2) if cam_rays.dim() == 4 else cam_rays
        r_p = F.adaptive_avg_pool2d(r, (ph, pw)).flatten(2).transpose(1, 2)
        tok = tok + ray_proj(r_p).unsqueeze(0).to(tok.dtype)
    if cam_emb is not None:
        tok = tok + cam_emb[:, :n_cam].to(tok.dtype)
    return tok.reshape(b, n_cam * ph * pw, d)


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
        print(f"[FF3D Modal] Synced {local_dir} -> modal://{volume_name}{clean_remote}", flush=True)
    else:
        print(f"[FF3D Modal][WARN] Sync failed (rc={res.returncode}): {(res.stderr or res.stdout).strip()}", flush=True)


@torch.inference_mode()
def render_multiscene_rotations(
    model: FeedForward3DViewSynthesizer,
    uve: UniversalVisionEncoder,
    val_ds: UE58OrbitalFrameDataset,
    device: torch.device,
    ray_proj: torch.nn.Linear | None,
    cam_emb: torch.Tensor | None,
    cam_rays: torch.Tensor,
    out_dir: Path,
    tag: str = "final",
    pool_hw: tuple[int, int] = (9, 16),
) -> dict:
    """Render 5 diverse unseen validation scenes x 3 orbital rotations each (plus GT vs Pred grid)."""
    if len(val_ds) == 0:
        return {}
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16

    # Pick 5 spread-out unseen scenes (covering different towns & orbital shards)
    n_val = len(val_ds)
    pick_indices = sorted({min(n_val - 1, int(i * n_val / 5)) for i in range(5)})
    rotations = [
        ("Rear 0deg", 0.0, -17.5, 12.5),
        ("Orbit +45deg", 45.0, -18.0, 12.5),
        ("Orbit -45deg", -45.0, -18.0, 12.5),
    ]

    gt_vs_pred_rows = []
    psnrs = []
    for scene_i, idx in enumerate(pick_indices):
        sample = val_ds[idx]
        rgb6 = sample["rgb_6cam"].unsqueeze(0).to(device)
        gt_rgb = sample["drone_rgb"].to(device)
        cp_gt = sample["cam_pose"].unsqueeze(0).to(device)
        u_tok = _extract_hd_uve_tokens(uve, rgb6, ray_proj, cam_emb, cam_rays, pool_hw=pool_hw)

        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=device.type == "cuda"):
            pred_gt_pose = model.render_rgb(u_tok, cp_gt)[0]
        mse = float(F.mse_loss(pred_gt_pose.float(), gt_rgb.float()).item())
        psnr = 10.0 * math.log10(1.0 / max(mse, 1e-8))
        psnrs.append(psnr)

        gt_np = (gt_rgb.permute(1, 2, 0).float().clamp(0, 1) * 255).byte().cpu().numpy()
        pr_np = (pred_gt_pose.permute(1, 2, 0).float().clamp(0, 1) * 255).byte().cpu().numpy()

        # Render 3 requested orbital rotations for this scene
        rot_tiles = []
        for lbl, yaw_d, pitch_d, rad_m in rotations:
            cp_rot = torch.tensor(
                [[math.sin(math.radians(yaw_d)), math.cos(math.radians(yaw_d)), pitch_d / 45.0, rad_m / 15.0]],
                device=device,
                dtype=torch.float32,
            )
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=device.type == "cuda"):
                r_img = model.render_rgb(u_tok, cp_rot)[0]
            r_np = (r_img.permute(1, 2, 0).float().clamp(0, 1) * 255).byte().cpu().numpy()
            cv2.putText(r_np, f"Scene {scene_i+1} ({sample['town']}) | {lbl}", (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (90, 235, 255), 2)
            rot_tiles.append(r_np)

        # Save per-scene 1x4 strip: [GT | Rear 0deg | Orbit +45deg | Orbit -45deg]
        gt_lbl = gt_np.copy()
        cv2.putText(gt_lbl, f"GT ({sample['town']}, yaw={sample['yaw_deg']:.0f}deg) | PSNR={psnr:.1f}dB", (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.68, (80, 255, 130), 2)
        scene_strip = np.hstack([gt_lbl] + rot_tiles)
        # Resize strip nicely to width=1920 for crisp viewing
        sh, sw = scene_strip.shape[:2]
        scene_strip_s = cv2.resize(scene_strip, (1920, max(1, int(sh * 1920 / sw))), interpolation=cv2.INTER_AREA)
        cv2.imwrite(str(out_dir / f"scene_{scene_i+1}_{tag}.png"), cv2.cvtColor(scene_strip_s, cv2.COLOR_RGB2BGR))
        gt_vs_pred_rows.append(scene_strip_s)

        if scene_i == 0:
            # Also save compact GT vs Pred preview
            p_lbl = pr_np.copy()
            cv2.putText(p_lbl, f"FF3D PRED (PSNR {psnr:.1f} dB)", (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (90, 220, 255), 2)
            cv2.imwrite(str(out_dir / f"val_preview_ff3d_{tag}.png"), cv2.cvtColor(np.vstack([gt_lbl, p_lbl]), cv2.COLOR_RGB2BGR))

    full_grid = np.vstack(gt_vs_pred_rows)
    grid_path = out_dir / f"showcase_5scenes_3rotations_{tag}.png"
    cv2.imwrite(str(grid_path), cv2.cvtColor(full_grid, cv2.COLOR_RGB2BGR))
    mean_psnr = round(float(np.mean(psnrs)), 2)
    return {"mean_val_psnr_db": mean_psnr, "grid": str(grid_path), "per_scene_psnr": [round(p, 2) for p in psnrs]}


def train_feedforward_3d(
    dataset_dir: str = "/workspace/datasets/ue58_v5_dataset",
    out_dir: str = "/workspace/checkpoints/reality_view_ff3d",
    uve_ckpt: str = "/workspace/checkpoints/driving_policy_v5_hd/shared_uve_best.pt",
    sensors_yaml: str = "configs/sensors.yaml",
    epochs: int = 8,
    batch_size: int = 16,
    frame_stride: int = 3,
    lr: float = 2.5e-4,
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

    shards = sorted(Path(dataset_dir).glob("ep_*.npz"))
    if len(shards) < 4:
        raise RuntimeError(f"Expected >=4 shards in {dataset_dir}, got {len(shards)}")
    # Ensure val split includes both classic (ep_000..199) and orbital 360 (ep_200+) shards
    train_shards = [s for i, s in enumerate(shards) if i % 8 != 7]
    val_shards = [s for i, s in enumerate(shards) if i % 8 == 7] or shards[-4:]

    train_ds = UE58OrbitalFrameDataset(train_shards, frame_stride=frame_stride)
    val_ds = UE58OrbitalFrameDataset(val_shards, frame_stride=max(6, frame_stride * 2))
    print(f"[FF3D] Shards: train={len(train_shards)} val={len(val_shards)} | frames: train={len(train_ds)} val={len(val_ds)}", flush=True)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=6 if use_amp else 0, pin_memory=use_amp, drop_last=True)

    # Load frozen Shared UVE from V5-HD
    ub = torch.load(uve_ckpt, map_location=device, weights_only=False)
    uve = UniversalVisionEncoder(name="convnext_tiny", out_dim=256, pretrained=False, freeze_backbone=True, fpn_stride=16).to(device).eval()
    uve.load_state_dict(ub["uve"] if "uve" in ub else ub, strict=False)
    for p in uve.parameters():
        p.requires_grad = False
    ray_proj = None
    if "ray_proj" in ub:
        ray_proj = torch.nn.Linear(6, 256).to(device).eval()
        ray_proj.load_state_dict(ub["ray_proj"])
        for p in ray_proj.parameters():
            p.requires_grad = False
    cam_emb = ub["cam_emb"].to(device) if "cam_emb" in ub else None
    calibs, _ = load_sensor_rig(sensors_yaml, preset="bench2drive_6cam")
    cam_rays = compute_static_camera_rays(calibs, 18, 32).to(device)
    print(f"[FF3D] Loaded frozen V5-HD Shared UVE from {uve_ckpt} (ray_proj={ray_proj is not None})", flush=True)

    model = FeedForward3DViewSynthesizer(uve_dim=256, d_model=512, depth=6, n_heads=8).to(device)
    n_trn = sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6
    print(f"[FF3D] Trainable params: {n_trn:.1f}M | pool_hw=(9, 16) HD tokens", flush=True)

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs * len(train_loader)), eta_min=1e-6)

    wb_active = False
    try:
        import wandb
        wandb.init(project="fsd-carla", name="reality-v5-ff3d-orbital", config={"epochs": epochs, "batch_size": batch_size, "lr": lr, "shards": len(shards)})
        wb_active = True
    except Exception as exc:
        print(f"[FF3D][WARN] W&B skipped: {exc}", flush=True)

    best_psnr = -1.0
    history = []
    n_batches = max(1, len(train_loader))
    for ep in range(1, epochs + 1):
        t0 = time.perf_counter()
        model.train()
        tr_l = 0.0
        win_l = win_psnr = 0.0
        win_n = 0
        step_t0 = time.perf_counter()
        for step_i, batch in enumerate(train_loader, start=1):
            rgb6 = batch["rgb_6cam"].to(device, non_blocking=True)
            dr_gt = batch["drone_rgb"].to(device, non_blocking=True)
            cp = batch["cam_pose"].to(device, non_blocking=True)
            with torch.no_grad():
                u_tok = _extract_hd_uve_tokens(uve, rgb6, ray_proj, cam_emb, cam_rays, pool_hw=(9, 16))
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                loss, stats = model.compute_loss(dr_gt, u_tok, cp, rgb_loss_batch=4)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss in FF3D ep={ep} step={step_i}: {stats}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            tr_l += stats["total"]
            win_l += stats["total"]
            win_psnr += stats["train_psnr_db"]
            win_n += 1
            if step_i in (1, 25, 50) or step_i % 100 == 0:
                vram_gb = float(torch.cuda.max_memory_allocated(device) / (1024.0 ** 3)) if use_amp else 0.0
                dt_s = time.perf_counter() - step_t0
                print(
                    f"[FF3D Ep {ep}/{epochs} Step {step_i}/{n_batches}] "
                    f"loss={win_l/win_n:.4f} train_psnr={win_psnr/win_n:.2f}dB step_s={dt_s:.2f} vram={vram_gb:.1f}GB",
                    flush=True,
                )
                win_l = win_psnr = 0.0
                win_n = 0
                step_t0 = time.perf_counter()

        model.eval()
        vis = render_multiscene_rotations(
            model, uve, val_ds, device, ray_proj, cam_emb, cam_rays, out_root, tag=f"ep{ep}", pool_hw=(9, 16)
        )
        row = {
            "epoch": ep,
            "train_loss": round(tr_l / n_batches, 4),
            "val_psnr_db": vis.get("mean_val_psnr_db", 0.0),
            "per_scene_psnr": vis.get("per_scene_psnr", []),
            "sec": round(time.perf_counter() - t0, 1),
        }
        history.append(row)
        print(f"[FF3D Ep {ep}/{epochs}] {row}", flush=True)
        if wb_active:
            import wandb
            wandb.log({f"ff3d/{k}": v for k, v in row.items() if isinstance(v, (int, float))})

        if row["val_psnr_db"] >= best_psnr:
            best_psnr = row["val_psnr_db"]
            torch.save({"model": model.state_dict(), "metrics": row, "pool_hw": [9, 16]}, out_root / "reality_ff3d_best.pt")
        (out_root / "ff3d_metrics.json").write_text(json.dumps({"best_val_psnr_db": best_psnr, "history": history}, indent=2), encoding="utf-8")
        if modal_ckpt_vol and (ep == 1 or ep % 2 == 0 or ep == epochs):
            _sync_dir_to_modal(out_root, modal_ckpt_vol, "/reality_view_ff3d")

    return {"best_val_psnr_db": best_psnr, "history": history}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--dataset-dir", default="/workspace/datasets/ue58_v5_dataset")
    p.add_argument("--out-dir", default="/workspace/checkpoints/reality_view_ff3d")
    p.add_argument("--uve-ckpt", default="/workspace/checkpoints/driving_policy_v5_hd/shared_uve_best.pt")
    p.add_argument("--epochs", type=int, default=8)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--frame-stride", type=int, default=3)
    p.add_argument("--lr", type=float, default=2.5e-4)
    p.add_argument("--modal-ckpt-vol", default="fsd-carla-checkpoints")
    p.add_argument("--require-cuda", action="store_true")
    args = p.parse_args()
    res = train_feedforward_3d(
        dataset_dir=args.dataset_dir,
        out_dir=args.out_dir,
        uve_ckpt=args.uve_ckpt,
        epochs=args.epochs,
        batch_size=args.batch_size,
        frame_stride=args.frame_stride,
        lr=args.lr,
        modal_ckpt_vol=args.modal_ckpt_vol,
        require_cuda=args.require_cuda,
    )
    print("FF3D TRAIN DONE:", res["best_val_psnr_db"], flush=True)


if __name__ == "__main__":
    main()

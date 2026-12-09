"""RunPod 2-Stage Trainer for Reality View V2 (SANA-Sprint 0.6B + DC-AE 32x Warm-Start Self-Forcing)."""

from __future__ import annotations

import argparse
import json
import math
import signal
import subprocess
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader, Dataset

from models.common.geometry import compute_static_camera_rays, load_sensor_rig, relative_pose_se3
from models.common.uve_backbone import UniversalVisionEncoder
from models.reality_view.sana_self_forcing import SanaSelfForcingRealityView
from training.finetune_ue58_perception import _decode_jpg_rgb


class UE58DroneSeqDataset(Dataset):
    """Temporal sequence dataset returning 6 ego cams + target distant drone video frames + kinematics."""

    def __init__(
        self,
        shard_paths: list[Path],
        seq_len: int = 8,
        frame_stride: int = 2,
        drone_hw: tuple[int, int] = (448, 768),
    ) -> None:
        self.shards: list[dict] = []
        self.windows: list[tuple[int, int]] = []
        self.seq_len = int(seq_len)
        self.drone_hw = (int(drone_hw[0]), int(drone_hw[1]))
        stride = max(1, int(frame_stride))

        for sp in shard_paths:
            blob = np.load(sp, allow_pickle=True)
            if "drone_jpgs" not in blob:
                continue
            n = int(blob["ego_speeds"].shape[0])
            if n < self.seq_len:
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
            self.shards.append(
                {
                    "cam_jpgs": blob["cam_jpgs"],
                    "drone_jpgs": blob["drone_jpgs"],
                    "ego_poses": blob["ego_poses"].astype(np.float32),
                    "ego_speeds": blob["ego_speeds"].astype(np.float32),
                    "expert_controls": (
                        blob["expert_controls"].astype(np.float32)
                        if "expert_controls" in blob
                        else np.zeros((n, 3), dtype=np.float32)
                    ),
                    "cam_pose": cam_pose_4d,
                }
            )
            si = len(self.shards) - 1
            for start in range(0, n - self.seq_len + 1, stride):
                self.windows.append((si, start))

    def __len__(self) -> int:
        return len(self.windows)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        si, start = self.windows[idx]
        s = self.shards[si]
        end = start + self.seq_len
        dh, dw = self.drone_hw

        cams_seq = []
        drone_seq = []
        kins = []
        for t_idx in range(start, end):
            cams = np.stack([_decode_jpg_rgb(bytes(s["cam_jpgs"][t_idx, ci])) for ci in range(6)], axis=0)
            cams_seq.append(torch.from_numpy(cams).permute(0, 3, 1, 2).float() / 255.0)
            dr = _decode_jpg_rgb(bytes(s["drone_jpgs"][t_idx]))
            if dr.shape[:2] != (dh, dw):
                dr = cv2.resize(dr, (dw, dh), interpolation=cv2.INTER_AREA)
            drone_seq.append(torch.from_numpy(dr).permute(2, 0, 1).float() / 255.0)

            rel = relative_pose_se3(s["ego_poses"][max(start, t_idx - 1)], s["ego_poses"][t_idx])
            yaw_d = math.atan2(float(rel[1, 0]), float(rel[0, 0]))
            kins.append(
                [
                    float(s["ego_speeds"][t_idx]) / 30.0,
                    float(s["expert_controls"][t_idx, 0]),
                    float(rel[0, 3]),
                    float(rel[1, 3]),
                    float(rel[2, 3]),
                    yaw_d,
                ]
            )

        return {
            "rgb_seq": torch.stack(cams_seq, dim=0),            # [F, 6, 3, H, W]
            "drone_frames": torch.stack(drone_seq, dim=1),      # [3, F, Hd, Wd]
            "kinematics": torch.tensor(kins, dtype=torch.float32),  # [F, 6]
            "cam_pose": torch.from_numpy(s["cam_pose"]),        # [4]
        }


def _encode_uve_tokens(
    uve: UniversalVisionEncoder,
    rgb_seq: torch.Tensor,
    chunk_frames: int,
    num_chunks: int,
    ray_proj: torch.nn.Linear | None = None,
    cam_emb: torch.Tensor | None = None,
    cam_rays: torch.Tensor | None = None,
    pool_hw: tuple[int, int] = (4, 6),
) -> torch.Tensor:
    """Fork pooled multi-cam + 3D-ray UVE tokens matching DualSystemVLAPolicy.extract_uve_tokens."""
    b, f_tot, n_cam, c, h, w = rgb_seq.shape
    ph, pw = int(pool_hw[0]), int(pool_hw[1])
    chunks = []
    with torch.no_grad():
        r_emb = None
        if cam_rays is not None and ray_proj is not None:
            r = cam_rays.permute(0, 3, 1, 2) if cam_rays.dim() == 4 else cam_rays
            r_p = F.adaptive_avg_pool2d(r, (ph, pw)).flatten(2).transpose(1, 2)
            r_emb = ray_proj(r_p).unsqueeze(0)
        for ck in range(num_chunks):
            fi = min(f_tot - 1, ck * chunk_frames + chunk_frames // 2)
            feats = uve(rgb_seq[:, fi])  # [B, 6, D, Hf, Wf]
            pooled = F.adaptive_avg_pool2d(
                feats.reshape(b * n_cam, feats.shape[2], feats.shape[3], feats.shape[4]),
                (ph, pw),
            )
            tok = pooled.flatten(2).transpose(1, 2).reshape(b, n_cam, ph * pw, feats.shape[2])
            if r_emb is not None:
                tok = tok + r_emb.to(tok.dtype)
            if cam_emb is not None:
                tok = tok + cam_emb[:, :n_cam].to(tok.dtype)
            chunks.append(tok.reshape(b, n_cam * ph * pw, feats.shape[2]))
    return torch.stack(chunks, dim=1)


@torch.inference_mode()
def _render_val_preview_and_psnr(
    model: SanaSelfForcingRealityView,
    uve: UniversalVisionEncoder,
    val_ds: UE58DroneSeqDataset,
    device: torch.device,
    out_path: Path,
    drone_hw: tuple[int, int],
    ray_proj: torch.nn.Linear | None = None,
    cam_emb: torch.Tensor | None = None,
    cam_rays: torch.Tensor | None = None,
    pool_hw: tuple[int, int] = (4, 6),
    num_steps: int = 12,
) -> float:
    """Save GT-vs-Predicted verification PNG (top=GT, bottom=SANA-SF Pred) and return PSNR (dB)."""
    if len(val_ds) == 0:
        return 0.0
    sample = val_ds[0]
    rgb_s = sample["rgb_seq"].unsqueeze(0).to(device)
    gt_f = sample["drone_frames"][:, : model.chunk_frames].to(device)  # [3, F, Hd, Wd]
    kin_s = sample["kinematics"][: model.chunk_frames].unsqueeze(0).to(device)
    cp_s = sample["cam_pose"].unsqueeze(0).to(device)
    u_tok = _encode_uve_tokens(
        uve, rgb_s, model.chunk_frames, 1, ray_proj=ray_proj, cam_emb=cam_emb, cam_rays=cam_rays, pool_hw=pool_hw
    )[:, 0]
    lat_hw = (drone_hw[0] // 32, drone_hw[1] // 32)
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=device.type == "cuda"):
        out = model.sample_chunk(u_tok, kin_s, cam_pose=cp_s, num_steps=int(num_steps), latent_hw=lat_hw)
    pred_f = out["frames"][0]  # [3, F, Hd, Wd]
    mse = float(F.mse_loss(pred_f.float(), gt_f.float()).item())
    psnr = 10.0 * math.log10(1.0 / max(mse, 1e-8))

    fi = min(2, pred_f.shape[1] - 1)
    gt_img = (gt_f[:, fi].permute(1, 2, 0).float().clamp(0.0, 1.0) * 255.0).byte().cpu().numpy()
    pr_img = (pred_f[:, fi].permute(1, 2, 0).float().clamp(0.0, 1.0) * 255.0).byte().cpu().numpy()
    stacked = np.vstack([gt_img, pr_img])
    cv2.putText(stacked, "GT DRONE CAM", (14, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (80, 255, 130), 2)
    cv2.putText(stacked, f"REALITY VIEW V5 (PSNR {psnr:.1f} dB)", (14, gt_img.shape[0] + 28), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (90, 220, 255), 2)
    cv2.imwrite(str(out_path), cv2.cvtColor(stacked, cv2.COLOR_RGB2BGR))
    return round(psnr, 2)


@torch.inference_mode()
def benchmark_and_render_sana(
    model: SanaSelfForcingRealityView,
    uve: UniversalVisionEncoder,
    val_ds: UE58DroneSeqDataset,
    device: torch.device,
    out_dir: Path,
    drone_hw: tuple[int, int],
) -> dict:
    """Measure warmed-up chunked FPS + Peak VRAM and render a verification MP4 clip."""
    model.eval()
    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
    sample = val_ds[0]
    rgb_s = sample["rgb_seq"].unsqueeze(0).to(device)
    kin_s = sample["kinematics"][: model.chunk_frames].unsqueeze(0).to(device)
    u_tok = _encode_uve_tokens(uve, rgb_s, model.chunk_frames, 1)[:, 0]
    lat_hw = (drone_hw[0] // 32, drone_hw[1] // 32)

    for _ in range(3):
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
            _ = model.sample_chunk(u_tok, kin_s, num_steps=2, latent_hw=lat_hw)

    if use_amp:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats(device)

    chunk_ms = []
    kv_cache = None
    prev_lat = None
    for _ in range(10):
        if use_amp:
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
            out = model.sample_chunk(u_tok, kin_s, prev_latent=prev_lat, kv_cache=kv_cache, num_steps=2, latent_hw=lat_hw)
        if use_amp:
            torch.cuda.synchronize()
        chunk_ms.append((time.perf_counter() - t0) * 1000.0)
        prev_lat = out["last_latent"]
        kv_cache = out["kv_cache"]

    mean_chunk_ms = float(np.mean(chunk_ms))
    eff_fps = (1000.0 * model.chunk_frames) / max(mean_chunk_ms, 0.1)
    peak_vram_mb = float(torch.cuda.max_memory_allocated(device) / (1024.0 ** 2)) if use_amp else 0.0

    # Export preview MP4 over validation windows
    raw_mp4 = out_dir / "_raw_sana_sf.mp4"
    out_mp4 = out_dir / "fsd_carla_sana_self_forcing.mp4"
    writer = cv2.VideoWriter(str(raw_mp4), cv2.VideoWriter_fourcc(*"mp4v"), 15.0, (drone_hw[1], drone_hw[0]))
    kv_cache = None
    prev_lat = None
    for wi in range(min(len(val_ds), 12)):
        item = val_ds[wi]
        u_w = _encode_uve_tokens(uve, item["rgb_seq"].unsqueeze(0).to(device), model.chunk_frames, 1)[:, 0]
        k_w = item["kinematics"][: model.chunk_frames].unsqueeze(0).to(device)
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
            pred = model.sample_chunk(u_w, k_w, prev_latent=prev_lat, kv_cache=kv_cache, num_steps=2, latent_hw=lat_hw)
        prev_lat = pred["last_latent"]
        kv_cache = pred["kv_cache"]
        frames_np = (pred["frames"][0].permute(1, 2, 3, 0).float().clamp(0.0, 1.0) * 255.0).byte().cpu().numpy()
        for fr in frames_np:
            writer.write(cv2.cvtColor(fr, cv2.COLOR_RGB2BGR))
    writer.release()
    subprocess.run(
        ["ffmpeg", "-y", "-i", str(raw_mp4), "-an", "-c:v", "libx264", "-pix_fmt", "yuv420p", str(out_mp4)],
        check=False,
    )
    if raw_mp4.is_file():
        raw_mp4.unlink()

    return {
        "chunk_frames": model.chunk_frames,
        "chunk_ms": round(mean_chunk_ms, 2),
        "effective_fps": round(eff_fps, 1),
        "peak_vram_mb": round(peak_vram_mb, 1),
        "preview_mp4": str(out_mp4),
    }


def _sync_dir_to_modal(local_dir: Path, volume_name: str, remote_dir: str) -> None:
    """Sync checkpoints/metrics to persistent Modal Volume (best-effort, non-fatal)."""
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
        print(f"[SANA-SF Modal] Synced {local_dir} -> modal://{volume_name}{clean_remote}", flush=True)
    else:
        print(f"[SANA-SF Modal][WARN] Sync failed (rc={res.returncode}): {(res.stderr or res.stdout).strip()}", flush=True)


def train_sana_self_forcing(
    config_path: str | Path = "configs/train_reality_v5_sana.yaml",
    dataset_dir: str | Path | None = None,
    out_dir: str | Path | None = None,
    uve_ckpt: str | Path | None = None,
    sensors_yaml: str | Path = "configs/sensors.yaml",
    stub: bool = False,
    allow_untrained_uve: bool = False,
    modal_ckpt_vol: str = "",
    modal_sync_every_epochs: int = 1,
    resume: bool = False,
    require_cuda: bool = False,
) -> dict:
    """Train Reality View V5: Stage 1 (MeanFlow Alignment) -> Stage 2 (Chunked Self-Forcing on Frozen Shared UVE)."""
    with open(config_path, "r", encoding="utf-8") as fp:
        cfg = yaml.safe_load(fp)

    torch.manual_seed(int(cfg.get("seed", 42)))
    ds_dir = Path(dataset_dir or cfg["dataset_dir"])
    out_root = Path(out_dir or cfg["out_dir"])
    out_root.mkdir(parents=True, exist_ok=True)
    m_cfg = cfg["model"]
    t_cfg = cfg["training"]

    chunk_f = int(m_cfg.get("chunk_frames", 6))
    seq_len = chunk_f * 2
    drone_hw = tuple(int(v) for v in m_cfg.get("drone_hw", [448, 768]))

    shards = sorted(ds_dir.glob("ep_*.npz"))
    train_shards = [s for i, s in enumerate(shards) if i % 8 != 7]
    val_shards = [s for i, s in enumerate(shards) if i % 8 == 7] or shards[-1:]
    train_ds = UE58DroneSeqDataset(train_shards, seq_len=seq_len, frame_stride=int(t_cfg.get("frame_stride", 2)), drone_hw=drone_hw)  # type: ignore[arg-type]
    val_ds = UE58DroneSeqDataset(val_shards, seq_len=seq_len, frame_stride=int(t_cfg.get("frame_stride", 2)), drone_hw=drone_hw)  # type: ignore[arg-type]
    if len(train_ds) == 0:
        raise RuntimeError(f"No episodes with `drone_jpgs` found in {ds_dir}. Run data_collection.collect_v5_dataset first.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if require_cuda and device.type != "cuda":
        raise RuntimeError(f"CUDA required (--require-cuda), but torch {torch.__version__} reported no CUDA device.")
    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16

    nw = int(t_cfg.get("num_workers", 4)) if use_amp else 0
    train_loader = DataLoader(train_ds, batch_size=int(t_cfg.get("batch_size", 4)), shuffle=True, num_workers=nw, pin_memory=use_amp, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=int(t_cfg.get("batch_size", 4)), shuffle=False, num_workers=min(2, nw), pin_memory=use_amp)

    if not stub and not allow_untrained_uve and not (uve_ckpt and Path(uve_ckpt).is_file()):
        raise RuntimeError(
            "Reality View V5 requires frozen Shared UVE weights (--uve-ckpt shared_uve_best.pt). "
            "Train Driving Policy V5 first or pass --allow-untrained-uve for dry runs."
        )

    uve_dim = int(m_cfg.get("uve_dim", 256))
    uve = UniversalVisionEncoder(
        name=str(m_cfg.get("uve_backbone_name", "convnext_tiny")),
        out_dim=uve_dim,
        pretrained=use_amp and not stub,
        freeze_backbone=True,
    ).to(device).eval()
    ray_proj: torch.nn.Linear | None = None
    cam_emb: torch.Tensor | None = None
    pool_hw = (4, 6)
    cam_rays: torch.Tensor | None = None
    shared_uve_state: dict | None = None

    if uve_ckpt and Path(uve_ckpt).is_file():
        ub = torch.load(uve_ckpt, map_location=device, weights_only=False)
        uve.load_state_dict(ub.get("uve", ub), strict=False)
        if "ray_proj" in ub:
            ray_proj = torch.nn.Linear(6, uve_dim).to(device).eval()
            ray_proj.load_state_dict(ub["ray_proj"])
        if "cam_emb" in ub:
            cam_emb = ub["cam_emb"].to(device)
        pool_hw = tuple(int(x) for x in ub.get("pool_hw", [4, 6]))  # type: ignore[assignment]
        calibs, _ = load_sensor_rig(sensors_yaml, preset="bench2drive_6cam")
        cam_rays = compute_static_camera_rays(calibs, 18, 32).to(device)
        shared_uve_state = {
            "uve": uve.state_dict(),
            "ray_proj": ray_proj.state_dict() if ray_proj is not None else None,
            "cam_emb": cam_emb.detach().cpu() if cam_emb is not None else None,
            "pool_hw": list(pool_hw),
        }
        print(f"[SANA-SF V5] Loaded frozen Shared UVE from {uve_ckpt} (ray_proj={ray_proj is not None})", flush=True)

    model = SanaSelfForcingRealityView(
        sana_model_id=str(m_cfg.get("sana_model_id", "Efficient-Large-Model/Sana_Sprint_0.6B_1024px_diffusers")),
        latent_channels=int(m_cfg.get("latent_channels", 32)),
        uve_dim=int(m_cfg.get("uve_dim", 256)),
        d_model=int(m_cfg.get("d_model", 512)),
        depth=int(m_cfg.get("depth", 8)),
        n_heads=int(m_cfg.get("n_heads", 8)),
        chunk_frames=chunk_f,
        max_cache_frames=int(m_cfg.get("max_cache_frames", 12)),
        stub=stub,
    ).to(device)

    ckpt_path = out_root / "reality_view_sana_sf_best.pt"
    last_path = out_root / "reality_view_sana_sf_last.pt"
    history: list[dict] = []
    best_loss = float("inf")
    resumed_stage_idx = 0
    resumed_ep = 0
    resumed_step = 0
    resumed_opt_state = None
    stop_state = {"requested": False}

    def _on_stop_sig(signum, _frame):
        print(f"[SANA-SF] Signal {signum} received — saving checkpoint & syncing to Modal after current step...", flush=True)
        stop_state["requested"] = True

    signal.signal(signal.SIGTERM, _on_stop_sig)
    signal.signal(signal.SIGINT, _on_stop_sig)

    if resume and last_path.is_file():
        ckpt = torch.load(last_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model"], strict=False)
        best_loss = float(ckpt.get("best_loss", float("inf")))
        resumed_stage_idx = int(ckpt.get("stage_idx", 0))
        resumed_ep = int(ckpt.get("epoch", 0))
        resumed_step = int(ckpt.get("step", 0))
        resumed_opt_state = ckpt.get("opt")
        history = list(ckpt.get("history", []))
        print(
            f"[SANA-SF] Resumed from {last_path}: stage_idx={resumed_stage_idx} ep={resumed_ep} step={resumed_step} best_loss={best_loss:.4f}",
            flush=True,
        )

    wb_proj = t_cfg.get("wandb_project")
    if wb_proj and not stub:
        try:
            import wandb

            wandb.init(project=str(wb_proj), name="reality-v2-sana-sf", config=cfg)
        except Exception:
            wb_proj = None

    n_batches = max(1, len(train_loader))
    for stage_idx, (stage_name, epochs, lr_val, use_sf) in enumerate((
        ("stage1_meanflow", int(t_cfg.get("stage1_epochs", 6)), float(t_cfg.get("lr_stage1", 1.5e-4)), False),
        ("stage2_self_forcing", int(t_cfg.get("stage2_epochs", 4)), float(t_cfg.get("lr_stage2", 6.0e-5)), True),
    )):
        if resume and stage_idx < resumed_stage_idx:
            print(f"[SANA-SF] Skipping completed {stage_name}", flush=True)
            continue
        if stage_idx > 0 and use_amp:
            import gc

            gc.collect()
            torch.cuda.empty_cache()
        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr_val, weight_decay=float(t_cfg.get("weight_decay", 1e-2)))
        if resume and stage_idx == resumed_stage_idx and resumed_step > 0 and resumed_opt_state is not None:
            try:
                opt.load_state_dict(resumed_opt_state)
            except Exception:
                pass
            resumed_opt_state = None
            start_ep = max(1, resumed_ep)
        else:
            start_ep = (resumed_ep + 1) if (resume and stage_idx == resumed_stage_idx) else 1
        for ep in range(start_ep, epochs + 1):
            t0 = time.perf_counter()
            model.train()
            tot_l = 0.0
            win_l = 0.0
            win_n = 0
            steps = 0
            skip_steps = resumed_step if (resume and stage_idx == resumed_stage_idx and ep == start_ep and resumed_step > 0) else 0
            if skip_steps > 0:
                resumed_step = 0
                print(f"[SANA-SF {stage_name} Ep {ep}/{epochs}] Fast-forwarding {skip_steps} completed steps...", flush=True)
            step_t0 = time.perf_counter()
            for batch_i, batch in enumerate(train_loader):
                if batch_i < skip_steps:
                    steps += 1
                    continue
                rgb_seq = batch["rgb_seq"].to(device, non_blocking=True)
                drone_f = batch["drone_frames"].to(device, non_blocking=True)
                kins = batch["kinematics"].to(device, non_blocking=True)
                cpose = batch["cam_pose"].to(device, non_blocking=True)
                u_toks = _encode_uve_tokens(
                    uve, rgb_seq, chunk_f, 2 if use_sf else 1,
                    ray_proj=ray_proj, cam_emb=cam_emb, cam_rays=cam_rays, pool_hw=pool_hw,
                )

                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                    if use_sf:
                        loss, stats = model.compute_self_forcing_loss(
                            drone_f, u_toks, kins, chunk_frames=chunk_f, num_chunks=2,
                            num_steps=min(4, int(m_cfg.get("num_sample_steps", 4))),
                            warm_start_sigma=float(m_cfg.get("warm_start_sigma", 0.35)),
                            cam_pose=cpose,
                        )
                    else:
                        loss, stats = model.compute_meanflow_loss(
                            drone_f[:, :, :chunk_f], u_toks[:, 0], kins[:, :chunk_f], cam_pose=cpose
                        )
                if not torch.isfinite(loss):
                    raise RuntimeError(f"Non-finite loss in {stage_name} ep={ep} step={steps + 1}: {stats}")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), float(t_cfg.get("grad_clip_norm", 1.0)))
                opt.step()
                lv = float(loss.item())
                tot_l += lv
                win_l += lv
                win_n += 1
                steps += 1

                if steps in (1, 25, 50) or steps % 100 == 0:
                    vram_gb = float(torch.cuda.max_memory_allocated(device) / (1024.0 ** 3)) if use_amp else 0.0
                    dt_s = time.perf_counter() - step_t0
                    print(
                        f"[SANA-SF {stage_name} Ep {ep}/{epochs} Step {steps}/{n_batches}] "
                        f"loss={win_l / max(1, win_n):.4f} step_s={dt_s:.2f} vram={vram_gb:.1f}GB",
                        flush=True,
                    )
                    win_l = 0.0
                    win_n = 0
                    step_t0 = time.perf_counter()

                if (steps % 200 == 0) or stop_state["requested"] or Path("/workspace/STOP_AND_SYNC").exists():
                    torch.save(
                        {
                            "model": model.state_dict(),
                            "opt": opt.state_dict(),
                            "config": {**m_cfg, "stub": stub},
                            "best_loss": best_loss,
                            "stage_idx": stage_idx,
                            "epoch": ep,
                            "step": steps,
                            "history": history,
                        },
                        last_path,
                    )
                    (out_root / "sana_sf_metrics.json").write_text(json.dumps({"best_loss": best_loss, "history": history}, indent=2), encoding="utf-8")
                    if modal_ckpt_vol:
                        _sync_dir_to_modal(out_root, modal_ckpt_vol, "/reality_view_v5")
                    if stop_state["requested"] or Path("/workspace/STOP_AND_SYNC").exists():
                        print(f"[SANA-SF] Graceful stop complete at {stage_name} ep={ep} step={steps}.", flush=True)
                        return {"best_loss": best_loss, "ckpt": str(ckpt_path), "history": history}

            model.eval()
            val_l = 0.0
            val_steps = 0
            with torch.no_grad():
                for vi, vbatch in enumerate(val_loader):
                    if vi >= 40:
                        break
                    rgb_v = vbatch["rgb_seq"].to(device, non_blocking=True)
                    drone_v = vbatch["drone_frames"].to(device, non_blocking=True)
                    kins_v = vbatch["kinematics"].to(device, non_blocking=True)
                    cpose_v = vbatch["cam_pose"].to(device, non_blocking=True)
                    u_v = _encode_uve_tokens(
                        uve, rgb_v, chunk_f, 2 if use_sf else 1,
                        ray_proj=ray_proj, cam_emb=cam_emb, cam_rays=cam_rays, pool_hw=pool_hw,
                    )
                    with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                        if use_sf:
                            vl, _ = model.compute_self_forcing_loss(
                                drone_v, u_v, kins_v, chunk_frames=chunk_f, num_chunks=2,
                                num_steps=min(4, int(m_cfg.get("num_sample_steps", 4))),
                                warm_start_sigma=float(m_cfg.get("warm_start_sigma", 0.35)),
                                cam_pose=cpose_v,
                            )
                        else:
                            vl, _ = model.compute_meanflow_loss(
                                drone_v[:, :, :chunk_f], u_v[:, 0], kins_v[:, :chunk_f], cam_pose=cpose_v
                            )
                    val_l += float(vl.item())
                    val_steps += 1

            psnr_db = _render_val_preview_and_psnr(
                model, uve, val_ds, device,
                out_root / f"val_preview_{stage_name}_ep{ep}.png",
                drone_hw, ray_proj=ray_proj, cam_emb=cam_emb, cam_rays=cam_rays, pool_hw=pool_hw,
            )
            mean_l = tot_l / max(1, steps)
            mean_val = val_l / max(1, val_steps) if val_steps > 0 else mean_l
            row = {
                "stage": stage_name,
                "epoch": ep,
                "train_loss": round(mean_l, 4),
                "val_loss": round(mean_val, 4),
                "val_psnr_db": psnr_db,
                "sec": round(time.perf_counter() - t0, 1),
            }
            history.append(row)
            print(f"[SANA-SF V5 {stage_name} Ep {ep}/{epochs}] {row}", flush=True)
            if wb_proj:
                import wandb

                wandb.log({"sana_sf/train_loss": mean_l, "sana_sf/val_loss": mean_val, "sana_sf/val_psnr_db": psnr_db, "sana_sf/epoch": ep})

            if math.isfinite(mean_val) and mean_val <= best_loss:
                best_loss = mean_val
                torch.save(
                    {"model": model.state_dict(), "shared_uve_state": shared_uve_state, "config": {**m_cfg, "stub": stub}, "metrics": row},
                    ckpt_path,
                )
            torch.save(
                {
                    "model": model.state_dict(),
                    "shared_uve_state": shared_uve_state,
                    "config": {**m_cfg, "stub": stub},
                    "best_loss": best_loss,
                    "stage_idx": stage_idx,
                    "epoch": ep,
                    "history": history,
                },
                last_path,
            )
            (out_root / "sana_sf_metrics.json").write_text(json.dumps({"best_loss": best_loss, "history": history}, indent=2), encoding="utf-8")

            if modal_ckpt_vol and modal_sync_every_epochs > 0 and (ep % modal_sync_every_epochs == 0 or ep == epochs):
                _sync_dir_to_modal(out_root, modal_ckpt_vol, "/reality_view_v5")

    bench = benchmark_and_render_sana(model, uve, val_ds, device, out_root, drone_hw)  # type: ignore[arg-type]
    summary = {"best_loss": best_loss, "ckpt": str(ckpt_path), "benchmark": bench, "history": history}
    (out_root / "sana_sf_metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    if modal_ckpt_vol:
        _sync_dir_to_modal(out_root, modal_ckpt_vol, "/reality_view_v5")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Reality View V5 (SANA-Sprint Self-Forcing on Shared UVE)")
    parser.add_argument("--config", default="configs/train_reality_v5_sana.yaml")
    parser.add_argument("--dataset-dir", default="")
    parser.add_argument("--out-dir", default="")
    parser.add_argument("--uve-ckpt", default="")
    parser.add_argument("--modal-ckpt-vol", default="")
    parser.add_argument("--modal-sync-every-epochs", type=int, default=1)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--require-cuda", action="store_true")
    parser.add_argument("--allow-untrained-uve", action="store_true")
    parser.add_argument("--stub", action="store_true")
    args = parser.parse_args()
    res = train_sana_self_forcing(
        config_path=args.config,
        dataset_dir=args.dataset_dir or None,
        out_dir=args.out_dir or None,
        uve_ckpt=args.uve_ckpt or None,
        stub=args.stub,
        allow_untrained_uve=args.allow_untrained_uve,
        modal_ckpt_vol=args.modal_ckpt_vol,
        modal_sync_every_epochs=args.modal_sync_every_epochs,
        resume=args.resume,
        require_cuda=args.require_cuda,
    )
    print("SANA-SF TRAIN DONE:", {k: v for k, v in res.items() if k != "history"}, flush=True)


if __name__ == "__main__":
    main()

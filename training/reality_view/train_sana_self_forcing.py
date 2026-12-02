"""RunPod 2-Stage Trainer for Reality View V2 (SANA-Sprint 0.6B + DC-AE 32x Warm-Start Self-Forcing)."""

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
import yaml
from torch.utils.data import DataLoader, Dataset

from models.common.geometry import relative_pose_se3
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
        }


def _encode_uve_tokens(
    uve: UniversalVisionEncoder,
    rgb_seq: torch.Tensor,
    chunk_frames: int,
    num_chunks: int,
) -> torch.Tensor:
    """Fork pooled multi-cam UVE tokens once per chunk [B, num_chunks, 6*24, D]."""
    b, f_tot, n_cam, c, h, w = rgb_seq.shape
    chunks = []
    with torch.no_grad():
        for ck in range(num_chunks):
            fi = min(f_tot - 1, ck * chunk_frames + chunk_frames // 2)
            feats = uve(rgb_seq[:, fi])  # [B, 6, D, Hf, Wf]
            pooled = F.adaptive_avg_pool2d(feats.reshape(b * n_cam, feats.shape[2], feats.shape[3], feats.shape[4]), (4, 6))
            chunks.append(pooled.flatten(2).transpose(1, 2).reshape(b, n_cam * 24, feats.shape[2]))
    return torch.stack(chunks, dim=1)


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


def train_sana_self_forcing(
    config_path: str | Path = "configs/train_reality_sana.yaml",
    dataset_dir: str | Path | None = None,
    out_dir: str | Path | None = None,
    uve_ckpt: str | Path | None = None,
    stub: bool = False,
) -> dict:
    """Train Reality View V2: Stage 1 (MeanFlow Alignment) -> Stage 2 (Chunked Self-Forcing)."""
    with open(config_path, "r", encoding="utf-8") as fp:
        cfg = yaml.safe_load(fp)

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
    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16

    train_loader = DataLoader(train_ds, batch_size=int(t_cfg.get("batch_size", 4)), shuffle=True, num_workers=int(t_cfg.get("num_workers", 4)) if use_amp else 0, drop_last=True)

    uve = UniversalVisionEncoder(
        name=str(m_cfg.get("uve_backbone_name", "convnext_tiny")),
        out_dim=int(m_cfg.get("uve_dim", 256)),
        pretrained=use_amp and not stub,
        freeze_backbone=True,
    ).to(device).eval()
    if uve_ckpt and Path(uve_ckpt).is_file():
        ub = torch.load(uve_ckpt, map_location=device, weights_only=True)
        uve.load_state_dict(ub.get("uve", ub), strict=False)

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
    history: list[dict] = []
    best_loss = float("inf")

    for stage_name, epochs, lr_val, use_sf in (
        ("stage1_meanflow", int(t_cfg.get("stage1_epochs", 6)), float(t_cfg.get("lr_stage1", 1.5e-4)), False),
        ("stage2_self_forcing", int(t_cfg.get("stage2_epochs", 4)), float(t_cfg.get("lr_stage2", 6.0e-5)), True),
    ):
        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr_val, weight_decay=float(t_cfg.get("weight_decay", 1e-2)))
        for ep in range(1, epochs + 1):
            t0 = time.perf_counter()
            model.train()
            tot_l = 0.0
            steps = 0
            for batch in train_loader:
                rgb_seq = batch["rgb_seq"].to(device)
                drone_f = batch["drone_frames"].to(device)
                kins = batch["kinematics"].to(device)
                u_toks = _encode_uve_tokens(uve, rgb_seq, chunk_f, 2 if use_sf else 1)

                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                    if use_sf:
                        loss, stats = model.compute_self_forcing_loss(
                            drone_f, u_toks, kins, chunk_frames=chunk_f, num_chunks=2,
                            num_steps=int(m_cfg.get("num_sample_steps", 2)),
                            warm_start_sigma=float(m_cfg.get("warm_start_sigma", 0.35)),
                        )
                    else:
                        loss, stats = model.compute_meanflow_loss(
                            drone_f[:, :, :chunk_f], u_toks[:, 0], kins[:, :chunk_f]
                        )
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), float(t_cfg.get("grad_clip_norm", 1.0)))
                opt.step()
                tot_l += float(loss.item())
                steps += 1

            mean_l = tot_l / max(1, steps)
            row = {"stage": stage_name, "epoch": ep, "loss": round(mean_l, 4), "sec": round(time.perf_counter() - t0, 1)}
            history.append(row)
            print(f"[SANA-SF {stage_name} Ep {ep}/{epochs}] {row}", flush=True)
            if math.isfinite(mean_l) and mean_l <= best_loss:
                best_loss = mean_l
                torch.save({"model": model.state_dict(), "config": {**m_cfg, "stub": stub}, "metrics": row}, ckpt_path)

    bench = benchmark_and_render_sana(model, uve, val_ds, device, out_root, drone_hw)  # type: ignore[arg-type]
    summary = {"best_loss": best_loss, "ckpt": str(ckpt_path), "benchmark": bench, "history": history}
    (out_root / "sana_sf_metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Reality View V2 (SANA-Sprint Self-Forcing)")
    parser.add_argument("--config", default="configs/train_reality_sana.yaml")
    parser.add_argument("--dataset-dir", default="")
    parser.add_argument("--out-dir", default="")
    parser.add_argument("--uve-ckpt", default="")
    parser.add_argument("--stub", action="store_true")
    args = parser.parse_args()
    res = train_sana_self_forcing(
        config_path=args.config,
        dataset_dir=args.dataset_dir or None,
        out_dir=args.out_dir or None,
        uve_ckpt=args.uve_ckpt or None,
        stub=args.stub,
    )
    print("SANA-SF TRAIN DONE:", {k: v for k, v in res.items() if k != "history"}, flush=True)


if __name__ == "__main__":
    main()

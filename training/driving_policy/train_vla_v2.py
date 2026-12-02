"""RunPod BF16 Trainer for Driving Policy V2 (Shared UVE + System 2 VLM LoRA + System 1 Flow Expert)."""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader, Dataset

from models.common.geometry import compute_static_camera_rays, load_sensor_rig
from models.driving_policy.v2_vla import DualSystemVLAPolicy
from training.finetune_ue58_perception import _decode_jpg_rgb


class UE58VLADataset(Dataset):
    """Frame-level loader over ue58_v5_dataset .npz shards for Dual-System VLA training."""

    def __init__(self, shard_paths: list[Path], frame_stride: int = 2) -> None:
        self.shards: list[dict] = []
        self.index: list[tuple[int, int]] = []
        stride = max(1, int(frame_stride))
        for sp in shard_paths:
            blob = np.load(sp, allow_pickle=True)
            n = int(blob["ego_speeds"].shape[0])
            self.shards.append(
                {
                    "cam_jpgs": blob["cam_jpgs"],
                    "ego_speeds": blob["ego_speeds"].astype(np.float32),
                    "routes": blob["routes"].astype(np.float32),
                    "expert_wps_16": (
                        blob["expert_wps_16"].astype(np.float32)
                        if "expert_wps_16" in blob
                        else np.repeat(blob["expert_wps"].astype(np.float32), 2, axis=1)
                    ),
                    "expert_controls": (
                        blob["expert_controls"].astype(np.float32)
                        if "expert_controls" in blob
                        else np.zeros((n, 3), dtype=np.float32)
                    ),
                    "tgt_speeds": blob["tgt_speeds"].astype(np.float32),
                    "stop_flags": blob["stop_flags"].astype(np.float32),
                    "nav_ids": blob["nav_ids"].astype(np.int64) if "nav_ids" in blob else np.zeros(n, dtype=np.int64),
                    "haz_flags": blob["haz_flags"].astype(np.float32) if "haz_flags" in blob else np.zeros((n, 2), dtype=np.float32),
                    "tl_states": blob["tl_states"].astype(np.int64) if "tl_states" in blob else np.zeros(n, dtype=np.int64),
                }
            )
            si = len(self.shards) - 1
            for fi in range(0, n, stride):
                self.index.append((si, fi))

    def __len__(self) -> int:
        return len(self.index)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        si, fi = self.index[idx]
        s = self.shards[si]
        cams = np.stack([_decode_jpg_rgb(bytes(s["cam_jpgs"][fi, ci])) for ci in range(6)], axis=0)
        rgb = torch.from_numpy(cams).permute(0, 3, 1, 2).float() / 255.0
        red_tl = 1.0 if int(s["tl_states"][fi]) == 3 else 0.0
        risk = np.array(
            [s["haz_flags"][fi, 0], s["haz_flags"][fi, 1], red_tl, s["stop_flags"][fi]],
            dtype=np.float32,
        )
        return {
            "rgb_6cam": rgb,
            "route": torch.from_numpy(s["routes"][fi]),
            "ego_speed": torch.tensor(s["ego_speeds"][fi], dtype=torch.float32),
            "gt_wps": torch.from_numpy(s["expert_wps_16"][fi]),
            "gt_controls": torch.from_numpy(s["expert_controls"][fi]),
            "gt_speed": torch.tensor(s["tgt_speeds"][fi], dtype=torch.float32),
            "gt_stop": torch.tensor(s["stop_flags"][fi], dtype=torch.float32),
            "nav_id": torch.tensor(s["nav_ids"][fi], dtype=torch.long),
            "gt_risk": torch.from_numpy(risk),
        }


def train_vla_v2(
    config_path: str | Path = "configs/train_policy_v2_vla.yaml",
    dataset_dir: str | Path | None = None,
    out_dir: str | Path | None = None,
    sensors_yaml: str | Path = "configs/sensors.yaml",
    stub_vlm: bool = False,
) -> dict:
    """Train DualSystemVLAPolicy on RunPod (or locally in stub mode) and export Shared UVE + VLA weights."""
    with open(config_path, "r", encoding="utf-8") as fp:
        cfg = yaml.safe_load(fp)

    ds_dir = Path(dataset_dir or cfg["dataset_dir"])
    out_root = Path(out_dir or cfg["out_dir"])
    out_root.mkdir(parents=True, exist_ok=True)

    shards = sorted(ds_dir.glob("ep_*.npz"))
    if len(shards) < 2:
        raise RuntimeError(f"Expected >=2 shards in {ds_dir}, got {len(shards)}")
    train_shards = [s for i, s in enumerate(shards) if i % 8 != 7]
    val_shards = [s for i, s in enumerate(shards) if i % 8 == 7] or shards[-1:]

    t_cfg = cfg["training"]
    m_cfg = cfg["model"]
    train_ds = UE58VLADataset(train_shards, frame_stride=int(t_cfg.get("frame_stride", 2)))
    val_ds = UE58VLADataset(val_shards, frame_stride=int(t_cfg.get("frame_stride", 2)))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16

    train_loader = DataLoader(
        train_ds,
        batch_size=int(t_cfg.get("batch_size", 8)),
        shuffle=True,
        num_workers=int(t_cfg.get("num_workers", 4)) if use_amp else 0,
        pin_memory=use_amp,
        drop_last=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=int(t_cfg.get("batch_size", 8)),
        shuffle=False,
        num_workers=min(2, int(t_cfg.get("num_workers", 2))) if use_amp else 0,
        pin_memory=use_amp,
    )

    calibs, _ = load_sensor_rig(sensors_yaml, preset="bench2drive_6cam")
    rays = compute_static_camera_rays(calibs, 18, 32).to(device)

    model = DualSystemVLAPolicy(
        backbone_name=str(m_cfg.get("backbone_name", "convnext_tiny")),
        uve_dim=int(m_cfg.get("uve_dim", 256)),
        vlm_model_id=str(m_cfg.get("vlm_model_id", "HuggingFaceTB/SmolVLM2-2.2B-Instruct")),
        expert_preset=str(m_cfg.get("expert_preset", "prod_40m")),
        num_intent_tokens=int(m_cfg.get("num_intent_tokens", 16)),
        num_waypoints=int(m_cfg.get("num_waypoints", 16)),
        pretrained_backbone=bool(m_cfg.get("pretrained_backbone", True)) and use_amp,
        stub_vlm=stub_vlm,
        pool_hw=tuple(m_cfg.get("pool_hw", [4, 6])),  # type: ignore[arg-type]
    ).to(device)

    base_lr = float(t_cfg.get("lr", 2.0e-4))
    bb_params = list(model.uve.parameters())
    bb_ids = {id(p) for p in bb_params}
    head_params = [p for p in model.parameters() if p.requires_grad and id(p) not in bb_ids]
    opt = torch.optim.AdamW(
        [
            {"params": [p for p in bb_params if p.requires_grad], "lr": base_lr * float(t_cfg.get("backbone_lr_scale", 0.2))},
            {"params": head_params, "lr": base_lr},
        ],
        weight_decay=float(t_cfg.get("weight_decay", 1e-2)),
    )
    epochs = int(t_cfg.get("epochs", 8))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs * max(1, len(train_loader))), eta_min=1e-6)

    wb_proj = t_cfg.get("wandb_project")
    if wb_proj:
        try:
            import wandb

            wandb.init(project=str(wb_proj), name="vla-v2-runpod", config=cfg)
        except Exception:
            wb_proj = None

    best_val = float("inf")
    history: list[dict] = []
    ckpt_path = out_root / "policy_vla_v2_best.pt"
    uve_path = out_root / "shared_uve_best.pt"

    for ep in range(1, epochs + 1):
        t0 = time.perf_counter()
        model.train()
        tr_loss = 0.0
        steps = 0
        for batch in train_loader:
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                loss, stats = model.compute_loss(
                    rgb_6cam=batch["rgb_6cam"].to(device),
                    gt_waypoints=batch["gt_wps"].to(device),
                    gt_controls=batch["gt_controls"].to(device),
                    gt_speed=batch["gt_speed"].to(device),
                    gt_stop=batch["gt_stop"].to(device),
                    route_waypoints=batch["route"].to(device),
                    ego_speed=batch["ego_speed"].to(device),
                    cam_rays=rays,
                    nav_command_ids=batch["nav_id"].to(device),
                    gt_risk=batch["gt_risk"].to(device),
                )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(t_cfg.get("grad_clip_norm", 1.0)))
            opt.step()
            sched.step()
            tr_loss += stats["total"]
            steps += 1

        model.eval()
        v_loss = 0.0
        v_steps = 0
        with torch.no_grad():
            for batch in val_loader:
                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                    _, v_stats = model.compute_loss(
                        rgb_6cam=batch["rgb_6cam"].to(device),
                        gt_waypoints=batch["gt_wps"].to(device),
                        gt_controls=batch["gt_controls"].to(device),
                        gt_speed=batch["gt_speed"].to(device),
                        gt_stop=batch["gt_stop"].to(device),
                        route_waypoints=batch["route"].to(device),
                        ego_speed=batch["ego_speed"].to(device),
                        cam_rays=rays,
                        nav_command_ids=batch["nav_id"].to(device),
                        gt_risk=batch["gt_risk"].to(device),
                    )
                v_loss += v_stats["total"]
                v_steps += 1

        row = {
            "epoch": ep,
            "train_loss": round(tr_loss / max(1, steps), 4),
            "val_loss": round(v_loss / max(1, v_steps), 4),
            "sec": round(time.perf_counter() - t0, 1),
        }
        history.append(row)
        print(f"[VLA V2 Ep {ep}/{epochs}] {row}", flush=True)
        if wb_proj:
            import wandb

            wandb.log({f"vla_v2/{k}": v for k, v in row.items()})

        if math.isfinite(row["val_loss"]) and row["val_loss"] <= best_val:
            best_val = row["val_loss"]
            torch.save({"model": model.state_dict(), "config": cfg, "metrics": row}, ckpt_path)
            torch.save({"uve": model.uve.state_dict(), "config": m_cfg}, uve_path)

    summary = {"best_val_loss": best_val, "ckpt": str(ckpt_path), "uve_ckpt": str(uve_path), "history": history}
    (out_root / "vla_v2_metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Driving Policy V2 (FSD-v15 Dual-System VLA)")
    parser.add_argument("--config", default="configs/train_policy_v2_vla.yaml")
    parser.add_argument("--dataset-dir", default="")
    parser.add_argument("--out-dir", default="")
    parser.add_argument("--stub-vlm", action="store_true")
    args = parser.parse_args()
    res = train_vla_v2(
        config_path=args.config,
        dataset_dir=args.dataset_dir or None,
        out_dir=args.out_dir or None,
        stub_vlm=args.stub_vlm,
    )
    print("VLA V2 TRAIN DONE:", {k: v for k, v in res.items() if k != "history"}, flush=True)


if __name__ == "__main__":
    main()

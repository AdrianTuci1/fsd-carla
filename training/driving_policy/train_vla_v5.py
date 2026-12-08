"""RunPod BF16 Trainer for Driving Policy V5 (Shared UVE + Scene Grounding + System 2 CoT + System 1 Flow)."""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader, Dataset

from models.common.geometry import compute_static_camera_rays, load_sensor_rig
from models.driving_policy.v5_vla import DualSystemVLAPolicy
from training.finetune_ue58_perception import _decode_jpg_rgb


class UE58VLADataset(Dataset):
    """Frame-level loader over ue58_v5_dataset .npz shards with full BEV/TL/Sign/Ped/Caption supervision."""

    def __init__(self, shard_paths: list[Path], frame_stride: int = 2, augment: bool = False) -> None:
        self.shards: list[dict] = []
        self.index: list[tuple[int, int]] = []
        self.augment = bool(augment)
        stride = max(1, int(frame_stride))
        for sp in shard_paths:
            blob = np.load(sp, allow_pickle=True)
            n = int(blob["ego_speeds"].shape[0])
            caps = (
                [str(c) for c in blob["scene_captions"]]
                if "scene_captions" in blob
                else [""] * n
            )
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
                    "tl_dists": blob["tl_dists"].astype(np.float32) if "tl_dists" in blob else np.full(n, -1.0, dtype=np.float32),
                    "sign_states": blob["sign_states"].astype(np.int64) if "sign_states" in blob else np.zeros(n, dtype=np.int64),
                    "sign_dists": blob["sign_dists"].astype(np.float32) if "sign_dists" in blob else np.full(n, -1.0, dtype=np.float32),
                    "bev_sems": blob["bev_sems"] if "bev_sems" in blob else None,
                    "tl_hms": blob["tl_hms"] if "tl_hms" in blob else None,
                    "ped_hms": blob["ped_hms"] if "ped_hms" in blob else None,
                    "scene_captions": caps,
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
        cams = np.stack([_decode_jpg_rgb(bytes(s["cam_jpgs"][fi, ci])) for ci in range(6)], axis=0)
        rgb = torch.from_numpy(cams).permute(0, 3, 1, 2).float() / 255.0
        if self.augment:
            # Mild photometric jitter (brightness/contrast +-15%) to prevent TL/sign overfitting
            gain = float(torch.empty(1).uniform_(0.85, 1.15).item())
            bias = float(torch.empty(1).uniform_(-0.06, 0.06).item())
            rgb = (rgb * gain + bias).clamp_(0.0, 1.0)
        red_tl = 1.0 if int(s["tl_states"][fi]) == 3 else 0.0
        risk = np.array(
            [s["haz_flags"][fi, 0], s["haz_flags"][fi, 1], red_tl, s["stop_flags"][fi]],
            dtype=np.float32,
        )
        bev_raw = s["bev_sems"][fi] if s["bev_sems"] is not None else np.zeros((8, 128, 128), dtype=np.float32)
        bev_t = torch.from_numpy(np.asarray(bev_raw, dtype=np.float32))
        if float(bev_t.max()) > 1.5:
            bev_t = bev_t / 255.0
        tl_hm_raw = s["tl_hms"][fi] if s["tl_hms"] is not None else np.zeros((36, 64), dtype=np.uint8)
        ped_hm_raw = s["ped_hms"][fi] if s["ped_hms"] is not None else np.zeros((36, 64), dtype=np.uint8)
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
            "gt_bev_sem": bev_t,
            "gt_tl_state": torch.tensor(s["tl_states"][fi], dtype=torch.long),
            "gt_tl_dist": torch.tensor(s["tl_dists"][fi], dtype=torch.float32),
            "gt_sign_state": torch.tensor(s["sign_states"][fi], dtype=torch.long),
            "gt_sign_dist": torch.tensor(s["sign_dists"][fi], dtype=torch.float32),
            "gt_tl_hm": torch.from_numpy(np.asarray(tl_hm_raw, dtype=np.float32)) / 255.0,
            "gt_ped_hm": torch.from_numpy(np.asarray(ped_hm_raw, dtype=np.float32)) / 255.0,
            "scene_caption": str(s["scene_captions"][fi]),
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
        print(f"[VLA V5 Modal] Synced {local_dir} -> modal://{volume_name}{clean_remote}", flush=True)
    else:
        print(f"[VLA V5 Modal][WARN] Sync failed (rc={res.returncode}): {(res.stderr or res.stdout).strip()}", flush=True)


def train_vla_v5(
    config_path: str | Path = "configs/train_policy_v5_vla.yaml",
    dataset_dir: str | Path | None = None,
    out_dir: str | Path | None = None,
    sensors_yaml: str | Path = "configs/sensors.yaml",
    stub_vlm: bool = False,
    modal_ckpt_vol: str = "",
    modal_sync_every_epochs: int = 2,
    resume: bool = False,
    require_cuda: bool = False,
) -> dict:
    """Train Driving Policy V5 (Shared UVE + Scene Grounding + System 2 CoT + System 1 Flow)."""
    with open(config_path, "r", encoding="utf-8") as fp:
        cfg = yaml.safe_load(fp)

    torch.manual_seed(int(cfg.get("seed", 42)))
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
    train_ds = UE58VLADataset(
        train_shards,
        frame_stride=int(t_cfg.get("frame_stride", 2)),
        augment=bool(t_cfg.get("augment", False)),
    )
    val_ds = UE58VLADataset(val_shards, frame_stride=int(t_cfg.get("frame_stride", 2)), augment=False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if require_cuda and device.type != "cuda":
        raise RuntimeError(f"CUDA required (--require-cuda), but torch {torch.__version__} reported no CUDA device.")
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
        vlm_model_id=str(m_cfg.get("vlm_model_id", "Qwen/Qwen2.5-3B-Instruct")),
        expert_preset=str(m_cfg.get("expert_preset", "prod_40m")),
        num_intent_tokens=int(m_cfg.get("num_intent_tokens", 16)),
        num_waypoints=int(m_cfg.get("num_waypoints", 16)),
        pretrained_backbone=bool(m_cfg.get("pretrained_backbone", True)) and use_amp,
        stub_vlm=stub_vlm,
        pool_hw=tuple(m_cfg.get("pool_hw", [4, 6])),  # type: ignore[arg-type]
        enable_scene_grounding=bool(m_cfg.get("enable_scene_grounding", True)),
        system2_mode=str(m_cfg.get("system2_mode", "vlm")),
        compact_dim=int(m_cfg.get("compact_dim", 384)),
        compact_layers=int(m_cfg.get("compact_layers", 8)),
        compact_heads=int(m_cfg.get("compact_heads", 8)),
        grounding_bev_grid=int(m_cfg.get("grounding_bev_grid", 16)),
        grounding_pool_hw=(
            tuple(m_cfg["grounding_pool_hw"])  # type: ignore[arg-type]
            if m_cfg.get("grounding_pool_hw")
            else None
        ),
    ).to(device)
    modal_remote_dir = str(cfg.get("modal_remote_dir", "/driving_policy_v5"))
    n_tot = sum(p.numel() for p in model.parameters()) / 1e6
    n_trn = sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6
    print(f"[VLA V5] system2_mode={model.system2_mode} params_total={n_tot:.1f}M params_trainable={n_trn:.1f}M remote={modal_remote_dir}", flush=True)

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
    grad_accum = max(1, int(t_cfg.get("grad_accum_steps", 1)))
    opt_steps_per_ep = max(1, math.ceil(len(train_loader) / grad_accum))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs * opt_steps_per_ep), eta_min=1e-6)

    wb_proj = t_cfg.get("wandb_project")
    if wb_proj and not stub_vlm:
        try:
            import wandb

            wandb.init(project=str(wb_proj), name=str(cfg.get("run_name", "vla-v5-runpod")), config=cfg)
        except Exception as exc:
            print(f"[VLA V5][WARN] W&B init skipped: {exc}", flush=True)
            wb_proj = None

    best_val = float("inf")
    start_ep = 1
    history: list[dict] = []
    ckpt_path = out_root / "policy_vla_v5_best.pt"
    last_path = out_root / "policy_vla_v5_last.pt"
    uve_path = out_root / "shared_uve_best.pt"

    if resume and last_path.is_file():
        ckpt = torch.load(last_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model"], strict=False)
        if "opt" in ckpt:
            opt.load_state_dict(ckpt["opt"])
        if "sched" in ckpt:
            sched.load_state_dict(ckpt["sched"])
        best_val = float(ckpt.get("best_val_loss", float("inf")))
        start_ep = int(ckpt.get("epoch", 0)) + 1
        history = list(ckpt.get("history", []))
        print(f"[VLA V5] Resumed from {last_path}: start_ep={start_ep} best_val={best_val:.4f}", flush=True)

    n_batches = max(1, len(train_loader))
    for ep in range(start_ep, epochs + 1):
        t0 = time.perf_counter()
        model.train()
        tr_loss = 0.0
        win_l = win_wp = win_ctrl = win_gnd = win_cap = 0.0
        win_n = 0
        steps = 0
        step_t0 = time.perf_counter()
        opt.zero_grad(set_to_none=True)
        for batch in train_loader:
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                loss, stats = model.compute_loss(
                    rgb_6cam=batch["rgb_6cam"].to(device, non_blocking=True),
                    gt_waypoints=batch["gt_wps"].to(device, non_blocking=True),
                    gt_controls=batch["gt_controls"].to(device, non_blocking=True),
                    gt_speed=batch["gt_speed"].to(device, non_blocking=True),
                    gt_stop=batch["gt_stop"].to(device, non_blocking=True),
                    route_waypoints=batch["route"].to(device, non_blocking=True),
                    ego_speed=batch["ego_speed"].to(device, non_blocking=True),
                    cam_rays=rays,
                    nav_command_ids=batch["nav_id"].to(device, non_blocking=True),
                    gt_risk=batch["gt_risk"].to(device, non_blocking=True),
                    caption_texts=list(batch["scene_caption"]),
                    gt_bev_sem=batch["gt_bev_sem"].to(device, non_blocking=True),
                    gt_tl_state=batch["gt_tl_state"].to(device, non_blocking=True),
                    gt_tl_dist=batch["gt_tl_dist"].to(device, non_blocking=True),
                    gt_sign_state=batch["gt_sign_state"].to(device, non_blocking=True),
                    gt_sign_dist=batch["gt_sign_dist"].to(device, non_blocking=True),
                    gt_tl_hm=batch["gt_tl_hm"].to(device, non_blocking=True),
                    gt_ped_hm=batch["gt_ped_hm"].to(device, non_blocking=True),
                )
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss in VLA V5 ep={ep} step={steps + 1}: {stats}")
            (loss / float(grad_accum)).backward()
            steps += 1
            if steps % grad_accum == 0 or steps == n_batches:
                torch.nn.utils.clip_grad_norm_(model.parameters(), float(t_cfg.get("grad_clip_norm", 1.0)))
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
            tr_loss += stats["total"]
            win_l += stats["total"]
            win_wp += stats.get("flow_wp", 0.0)
            win_ctrl += stats.get("flow_ctrl", 0.0)
            win_gnd += stats.get("ground_total", 0.0)
            win_cap += stats.get("caption", 0.0)
            win_n += 1

            if steps in (1, 25, 50) or steps % 100 == 0:
                vram_gb = float(torch.cuda.max_memory_allocated(device) / (1024.0 ** 3)) if use_amp else 0.0
                dt_s = time.perf_counter() - step_t0
                d_n = max(1, win_n)
                print(
                    f"[VLA V5 Ep {ep}/{epochs} Step {steps}/{n_batches}] "
                    f"loss={win_l / d_n:.4f} wp={win_wp / d_n:.4f} ctrl={win_ctrl / d_n:.4f} "
                    f"gnd={win_gnd / d_n:.4f} cap={win_cap / d_n:.4f} step_s={dt_s:.2f} vram={vram_gb:.1f}GB",
                    flush=True,
                )
                win_l = win_wp = win_ctrl = win_gnd = win_cap = 0.0
                win_n = 0
                step_t0 = time.perf_counter()

        model.eval()
        v_loss = 0.0
        v_steps = 0
        tl_ok = tl_tot = red_tp = red_fp = red_fn = sign_ok = sign_tot = stop_tp = stop_tot = 0
        solid_inter = solid_union = veh_inter = veh_union = ped_inter = ped_union = cw_inter = cw_union = 0.0
        with torch.no_grad():
            for batch in val_loader:
                rgb_v = batch["rgb_6cam"].to(device, non_blocking=True)
                bev_v = batch["gt_bev_sem"].to(device, non_blocking=True)
                tl_v = batch["gt_tl_state"].to(device, non_blocking=True)
                sg_v = batch["gt_sign_state"].to(device, non_blocking=True)
                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                    _, v_stats = model.compute_loss(
                        rgb_6cam=rgb_v,
                        gt_waypoints=batch["gt_wps"].to(device, non_blocking=True),
                        gt_controls=batch["gt_controls"].to(device, non_blocking=True),
                        gt_speed=batch["gt_speed"].to(device, non_blocking=True),
                        gt_stop=batch["gt_stop"].to(device, non_blocking=True),
                        route_waypoints=batch["route"].to(device, non_blocking=True),
                        ego_speed=batch["ego_speed"].to(device, non_blocking=True),
                        cam_rays=rays,
                        nav_command_ids=batch["nav_id"].to(device, non_blocking=True),
                        gt_risk=batch["gt_risk"].to(device, non_blocking=True),
                        gt_bev_sem=bev_v,
                        gt_tl_state=tl_v,
                        gt_tl_dist=batch["gt_tl_dist"].to(device, non_blocking=True),
                        gt_sign_state=sg_v,
                        gt_sign_dist=batch["gt_sign_dist"].to(device, non_blocking=True),
                        gt_tl_hm=batch["gt_tl_hm"].to(device, non_blocking=True),
                        gt_ped_hm=batch["gt_ped_hm"].to(device, non_blocking=True),
                    )
                    if model.grounding is not None:
                        u_tok, u_feats = model.extract_uve_tokens(rgb_v, cam_rays=rays, return_feats=True)
                        g_tok = model.extract_grounding_tokens(u_tok, u_feats, cam_rays=rays)
                        gp = model.grounding(g_tok, u_feats[:, 0])
                        tl_pred = gp["tl_logits"].argmax(dim=-1)
                        tl_ok += int((tl_pred == tl_v).sum().item())
                        tl_tot += int(tl_v.numel())
                        red_gt = tl_v == 3
                        red_pr = tl_pred == 3
                        red_tp += int((red_pr & red_gt).sum().item())
                        red_fp += int((red_pr & (~red_gt)).sum().item())
                        red_fn += int(((~red_pr) & red_gt).sum().item())
                        sg_pred = gp["sign_logits"].argmax(dim=-1)
                        sign_ok += int((sg_pred == sg_v).sum().item())
                        sign_tot += int(sg_v.numel())
                        stop_m = sg_v == 1
                        stop_tp += int(((sg_pred == 1) & stop_m).sum().item())
                        stop_tot += int(stop_m.sum().item())
                        bev_p = torch.sigmoid(gp["bev_sem_logits"].float()) > 0.5
                        bev_gt = bev_v.float()
                        if bev_gt.shape[-2:] != bev_p.shape[-2:]:
                            bev_gt = torch.nn.functional.interpolate(bev_gt, size=bev_p.shape[-2:], mode="bilinear", align_corners=False)
                        bev_gt_b = bev_gt > 0.5
                        veh_inter += float((bev_p[:, 0] & bev_gt_b[:, 0]).sum().item())
                        veh_union += float((bev_p[:, 0] | bev_gt_b[:, 0]).sum().item())
                        ped_inter += float((bev_p[:, 1] & bev_gt_b[:, 1]).sum().item())
                        ped_union += float((bev_p[:, 1] | bev_gt_b[:, 1]).sum().item())
                        solid_inter += float((bev_p[:, 6] & bev_gt_b[:, 6]).sum().item())
                        solid_union += float((bev_p[:, 6] | bev_gt_b[:, 6]).sum().item())
                        cw_inter += float((bev_p[:, 7] & bev_gt_b[:, 7]).sum().item())
                        cw_union += float((bev_p[:, 7] | bev_gt_b[:, 7]).sum().item())
                v_loss += v_stats["total"]
                v_steps += 1

        row = {
            "epoch": ep,
            "train_loss": round(tr_loss / max(1, steps), 4),
            "val_loss": round(v_loss / max(1, v_steps), 4),
            "val_tl_acc": round(tl_ok / max(1, tl_tot), 4),
            "val_red_rec": round(red_tp / max(1, red_tp + red_fn), 4) if (red_tp + red_fn) > 0 else -1.0,
            "val_red_prec": round(red_tp / max(1, red_tp + red_fp), 4) if (red_tp + red_fp) > 0 else -1.0,
            "val_red_fp": red_fp,
            "val_red_fn": red_fn,
            "val_sign_acc": round(sign_ok / max(1, sign_tot), 4),
            "val_stop_rec": round(stop_tp / max(1, stop_tot), 4) if stop_tot > 0 else -1.0,
            "val_veh_iou": round(veh_inter / max(1.0, veh_union), 4),
            "val_ped_iou": round(ped_inter / max(1.0, ped_union), 4),
            "val_solid_iou": round(solid_inter / max(1.0, solid_union), 4),
            "val_cw_iou": round(cw_inter / max(1.0, cw_union), 4),
            "sec": round(time.perf_counter() - t0, 1),
        }
        history.append(row)
        print(f"[VLA V5 Ep {ep}/{epochs}] {row}", flush=True)
        if wb_proj:
            import wandb

            wandb.log({f"vla_v5/{k}": v for k, v in row.items()})

        if math.isfinite(row["val_loss"]) and row["val_loss"] <= best_val:
            best_val = row["val_loss"]
            torch.save({"model": model.state_dict(), "config": cfg, "metrics": row}, ckpt_path)
            torch.save({**model.export_shared_uve_state(), "config": m_cfg}, uve_path)
        torch.save(
            {
                "model": model.state_dict(),
                "opt": opt.state_dict(),
                "sched": sched.state_dict(),
                "best_val_loss": best_val,
                "epoch": ep,
                "history": history,
            },
            last_path,
        )
        (out_root / "vla_v5_metrics.json").write_text(
            json.dumps({"best_val_loss": best_val, "ckpt": str(ckpt_path), "uve_ckpt": str(uve_path), "history": history}, indent=2),
            encoding="utf-8",
        )
        if modal_ckpt_vol and modal_sync_every_epochs > 0 and (ep % modal_sync_every_epochs == 0 or ep == epochs):
            _sync_dir_to_modal(out_root, modal_ckpt_vol, modal_remote_dir)

    summary = {"best_val_loss": best_val, "ckpt": str(ckpt_path), "uve_ckpt": str(uve_path), "history": history}
    (out_root / "vla_v5_metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    if modal_ckpt_vol:
        _sync_dir_to_modal(out_root, modal_ckpt_vol, modal_remote_dir)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Driving Policy V5 (FSD-v15 Dual-System VLA + Scene Grounding)")
    parser.add_argument("--config", default="configs/train_policy_v5_vla.yaml")
    parser.add_argument("--dataset-dir", default="")
    parser.add_argument("--out-dir", default="")
    parser.add_argument("--modal-ckpt-vol", default="")
    parser.add_argument("--modal-sync-every-epochs", type=int, default=2)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--require-cuda", action="store_true")
    parser.add_argument("--stub-vlm", action="store_true")
    args = parser.parse_args()
    res = train_vla_v5(
        config_path=args.config,
        dataset_dir=args.dataset_dir or None,
        out_dir=args.out_dir or None,
        stub_vlm=args.stub_vlm,
        modal_ckpt_vol=args.modal_ckpt_vol,
        modal_sync_every_epochs=args.modal_sync_every_epochs,
        resume=args.resume,
        require_cuda=args.require_cuda,
    )
    print("VLA V5 TRAIN DONE:", {k: v for k, v in res.items() if k != "history"}, flush=True)


if __name__ == "__main__":
    main()

"""Joint Cloud Training for Module 1 (Vector Space BEV/TL/Pedestrians/Obstacles) + Module 2 (Policy)."""

from __future__ import annotations

import argparse
import math
import os
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import yaml
from torch.utils.data import DataLoader

from data_pipeline.bev_targets import ego_xy_to_bev_px
from data_pipeline.dataset import PolicyWindowDataset, build_clips_from_source
from models.backbone import MultiCamBackbone
from models.decision_policy import DecisionPolicy
from models.vector_space import VectorSpaceEncoder

_TL_NAMES = ("NONE", "GREEN", "YELLOW", "RED")
_TL_COLORS = ((160, 170, 185), (45, 220, 95), (245, 200, 45), (245, 55, 70))


class PolicySystem(nn.Module):
    """Combined Module 1 (Backbone + Vector Space + BEV/TL/Hazard Heads) + Module 2 (Decision Policy)."""

    def __init__(self, cfg: dict, pretrained_backbone: bool | None = None) -> None:
        super().__init__()
        bb = cfg["backbone"]
        vs = cfg["vector_space"]
        dp = cfg["decision_policy"]

        use_pretrained = bb["pretrained"] if pretrained_backbone is None else pretrained_backbone
        self.backbone = MultiCamBackbone(
            name=bb["name"],
            out_dim=bb["out_dim"],
            pretrained=use_pretrained,
            freeze_backbone=bb["freeze_backbone"],
            unfreeze_last_n_blocks=bb["unfreeze_last_n_blocks"],
        )
        self.vector_space = VectorSpaceEncoder(
            num_queries=vs["num_queries"],
            d_model=vs["d_model"],
            n_layers=vs["n_layers"],
            n_heads=vs["n_heads"],
            temporal_frames=vs["temporal_frames"],
            bev_bounds=vs.get("bev_bounds"),
            bev_grid_size=vs.get("bev_grid_size", 64),
        )
        self.policy = DecisionPolicy(
            d_model=dp["d_model"],
            n_layers=dp["n_layers"],
            n_heads=dp["n_heads"],
            dropout=dp["dropout"],
            num_route_points=dp["num_route_points"],
            num_waypoints=dp["num_waypoints"],
            mode=dp["mode"],
            flow_steps=dp.get("flow_steps", 4),
        )

    def forward_window(
        self,
        images: torch.Tensor,
        rel_poses: torch.Tensor,
        static_rays: torch.Tensor,
        route_waypoints: torch.Tensor,
        ego_speed: torch.Tensor,
        nav_map: torch.Tensor | None = None,
        return_attn: bool = False,
    ) -> tuple[dict[str, torch.Tensor], torch.Tensor, dict[str, torch.Tensor]]:
        """Run [B, T, 6, 3, H, W] window -> (policy_pred, vs_tokens, perception_out)."""
        b, t_len, n_cam, c, h, w = images.shape
        feats = self.backbone(images.reshape(b * t_len, n_cam, c, h, w))
        _, _, d, hf, wf = feats.shape
        feats_seq = feats.reshape(b, t_len, n_cam, d, hf, wf)

        if return_attn:
            vs_tokens, cam_attn = self.vector_space(
                feats_seq, static_rays, rel_poses_step=rel_poses, return_attn=True, nav_map=nav_map
            )
        else:
            vs_tokens = self.vector_space(
                feats_seq, static_rays, rel_poses_step=rel_poses, nav_map=nav_map
            )
            cam_attn = None

        front_feats = feats_seq[:, -1, 0]
        front_rgb = images[:, -1, 0]
        perc_out = self.vector_space.predict_perception(
            vs_tokens, front_cam_feats=front_feats, front_rgb=front_rgb
        )
        if cam_attn is not None:
            perc_out["cam_attn_maps"] = cam_attn

        policy_context = torch.cat([vs_tokens, perc_out["semantic_tokens"]], dim=1)
        pred = self.policy(
            policy_context,
            route_waypoints,
            ego_speed,
            num_vs_tokens=vs_tokens.shape[1],
            return_attn=return_attn,
        )
        return pred, vs_tokens, perc_out


def _render_rich_bev_xai_panel(
    rgb_6cam: np.ndarray,
    cam_attn: np.ndarray | None,
    pred_sem_probs: np.ndarray,
    gt_sem: np.ndarray,
    pred_wps: np.ndarray,
    gt_wps: np.ndarray,
    tl_pred_idx: int,
    tl_gt_idx: int,
    haz_pred: np.ndarray,
) -> np.ndarray:
    """Render 800x280 W&B Visual Dashboard: 6-cam XAI heatmaps + GT BEV + Predicted Vector Space BEV."""
    cam_thumbs = []
    for i in range(6):
        thumb = cv2.resize(rgb_6cam[i], (140, 84), interpolation=cv2.INTER_AREA)
        if cam_attn is not None and i < cam_attn.shape[0]:
            heat = cv2.resize(cam_attn[i], (140, 84), interpolation=cv2.INTER_CUBIC)
            heat_col = cv2.cvtColor(
                cv2.applyColorMap(np.clip(heat * 255.0, 0, 255).astype(np.uint8), cv2.COLORMAP_JET),
                cv2.COLOR_BGR2RGB,
            )
            thumb = cv2.addWeighted(thumb, 0.60, heat_col, 0.40, 0.0)
        cam_thumbs.append(thumb)

    # 3 rows x 2 cols of 140x84 -> 252x280
    cam_grid = np.vstack([np.hstack(cam_thumbs[0:2]), np.hstack(cam_thumbs[2:4]), np.hstack(cam_thumbs[4:6])])

    def _draw_bev_card(sem: np.ndarray, wps: np.ndarray, wp_col: tuple[int, int, int], title: str, footer: str, footer_col: tuple[int, int, int]) -> np.ndarray:
        _, g, _ = sem.shape
        raw = np.full((g, g, 3), 14, dtype=np.uint8)
        raw[sem[3] > 0.35] = (34, 72, 132)     # Drivable lane
        raw[sem[2] > 0.45] = (245, 165, 35)    # Obstacle
        raw[sem[0] > 0.45] = (235, 60, 65)     # Vehicle
        raw[sem[1] > 0.45] = (235, 65, 225)    # Pedestrian
        card = cv2.resize(raw, (252, 252), interpolation=cv2.INTER_NEAREST)

        # Metric distance rings (10m, 20m, 30m, 40m) centered on ego
        ex_px, ey_px = ego_xy_to_bev_px(0.0, 0.0, grid_size=252)
        for rad_m in (10, 20, 30, 40):
            rad_px = int(rad_m / 64.0 * 252.0)
            cv2.circle(card, (int(ex_px), int(ey_px)), rad_px, (38, 48, 64), 1, cv2.LINE_AA)

        # Trajectory polyline
        pts = np.vstack([np.array([[0.0, 0.0]], dtype=np.float32), wps])
        px_pts = np.array(
            [ego_xy_to_bev_px(float(p[0]), float(p[1]), grid_size=252) for p in pts], dtype=np.int32
        )
        cv2.polylines(card, [px_pts], False, wp_col, 2, cv2.LINE_AA)
        for px, py in px_pts[1:]:
            cv2.circle(card, (int(px), int(py)), 3, wp_col, -1)

        # Ego car white rectangle
        cv2.rectangle(
            card,
            (int(ex_px) - 4, int(ey_px) - 8),
            (int(ex_px) + 4, int(ey_px) + 8),
            (245, 248, 255),
            -1,
        )
        cv2.putText(card, title, (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (240, 245, 255), 1, cv2.LINE_AA)
        cv2.putText(card, footer, (8, 242), cv2.FONT_HERSHEY_SIMPLEX, 0.46, footer_col, 1, cv2.LINE_AA)
        return card

    gt_footer = f"GT TL: {_TL_NAMES[tl_gt_idx]}"
    haz_txt = "PED!" if haz_pred[1] > 0.5 else ("OBS!" if haz_pred[0] > 0.5 else "CLR")
    pr_footer = f"Pred TL: {_TL_NAMES[tl_pred_idx]} | {haz_txt}"

    gt_card = _draw_bev_card(gt_sem, gt_wps, (70, 235, 130), "GT BEV", gt_footer, _TL_COLORS[tl_gt_idx])
    pr_card = _draw_bev_card(pred_sem_probs, pred_wps, (56, 215, 255), "PRED VECTOR SPACE BEV", pr_footer, _TL_COLORS[tl_pred_idx])

    sep = np.full((252, 6, 3), 30, dtype=np.uint8)
    return np.hstack([cam_grid, sep, gt_card, sep, pr_card])


@torch.no_grad()
def evaluate_policy(
    model: PolicySystem,
    loader: DataLoader,
    device: torch.device,
) -> tuple[dict[str, float], np.ndarray | None]:
    model.eval()
    ade_sum = 0.0
    fde_sum = 0.0
    speed_mae_sum = 0.0
    stop_correct = 0
    total = 0

    inter = np.zeros(4, dtype=np.float64)
    union = np.zeros(4, dtype=np.float64)
    tl_correct = 0
    red_tp = 0
    red_total = 0
    haz_correct = 0
    haz_total = 0
    sample_bev_panel: np.ndarray | None = None

    for batch_idx, batch in enumerate(loader):
        imgs = batch["images"].to(device)
        rel_poses = batch["rel_poses"].to(device)
        rays = batch["static_rays"][0].to(device)
        route = batch["route_waypoints"].to(device)
        speed = batch["ego_speed"].to(device)
        gt_wp = batch["expert_waypoints"].to(device)
        gt_spd = batch["target_speed"].to(device)
        gt_stop = batch["stop_flag"].to(device)

        want_vis = batch_idx == 0
        nav_map = batch["nav_map"].to(device) if "nav_map" in batch else None
        pred, _, perc_out = model.forward_window(
            imgs, rel_poses, rays, route, speed, nav_map=nav_map, return_attn=want_vis
        )

        dists = torch.linalg.norm(pred["waypoints"] - gt_wp, dim=-1)
        ade_sum += float(dists.mean(dim=-1).sum().item())
        fde_sum += float(dists[:, -1].sum().item())
        speed_mae_sum += float((pred["target_speed"] - gt_spd).abs().sum().item())
        stop_pred = (torch.sigmoid(pred["stop_logit"]) > 0.5).float()
        stop_correct += int((stop_pred == gt_stop).sum().item())
        total += imgs.shape[0]

        sem_probs = torch.sigmoid(perc_out["bev_semantic_logits"]).cpu().numpy()
        gt_sem = batch["bev_semantic"].numpy()
        pred_bin = sem_probs > 0.45
        gt_bin = gt_sem > 0.5
        for ch in range(4):
            inter[ch] += float(np.logical_and(pred_bin[:, ch], gt_bin[:, ch]).sum())
            union[ch] += float(np.logical_or(pred_bin[:, ch], gt_bin[:, ch]).sum())

        tl_pred = perc_out["tl_logits"].argmax(dim=-1).cpu()
        tl_gt = batch["traffic_light_state"]
        tl_correct += int((tl_pred == tl_gt).sum().item())
        red_mask = tl_gt == 3
        red_total += int(red_mask.sum().item())
        red_tp += int(((tl_pred == 3) & red_mask).sum().item())

        haz_probs = torch.sigmoid(perc_out["hazard_logits"]).cpu()
        haz_pred = haz_probs > 0.5
        haz_gt = batch["hazard_flags"] > 0.5
        haz_correct += int((haz_pred == haz_gt).sum().item())
        haz_total += int(haz_gt.numel())

        if sample_bev_panel is None:
            rgb_last = (imgs[0, -1].permute(0, 2, 3, 1).cpu().numpy() * 255.0).astype(np.uint8)
            cam_attn = perc_out["cam_attn_maps"][0].cpu().numpy() if "cam_attn_maps" in perc_out else None
            sample_bev_panel = _render_rich_bev_xai_panel(
                rgb_6cam=rgb_last,
                cam_attn=cam_attn,
                pred_sem_probs=sem_probs[0],
                gt_sem=gt_sem[0],
                pred_wps=pred["waypoints"][0].cpu().numpy(),
                gt_wps=gt_wp[0].cpu().numpy(),
                tl_pred_idx=int(tl_pred[0].item()),
                tl_gt_idx=int(tl_gt[0].item()),
                haz_pred=haz_probs[0].numpy(),
            )

    denom = max(1, total)
    metrics = {
        "val_ade_m": ade_sum / denom,
        "val_fde_m": fde_sum / denom,
        "val_speed_mae": speed_mae_sum / denom,
        "val_stop_acc": stop_correct / denom,
        "val_veh_iou": float(inter[0] / max(1.0, union[0])),
        "val_ped_iou": float(inter[1] / max(1.0, union[1])),
        "val_obs_iou": float(inter[2] / max(1.0, union[2])),
        "val_drivable_iou": float(inter[3] / max(1.0, union[3])),
        "val_tl_acc": tl_correct / denom,
        "val_red_light_recall": red_tp / max(1, red_total),
        "val_hazard_acc": haz_correct / max(1, haz_total),
    }
    return metrics, sample_bev_panel


def train(args: argparse.Namespace) -> Path:
    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    torch.manual_seed(cfg.get("seed", 42))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
    tr_cfg = cfg["training"]
    perc_weights = cfg.get("perception_heads", {}).get("loss_weights")

    if args.wandb_project:
        import wandb

        run = wandb.init(project=args.wandb_project, config=cfg, name=f"vectorspace-policy-{args.dataset}")
        if run is not None:
            print(f"WANDB_RUN_URL={run.url}", flush=True)

    print(f"[Stage] Indexing dataset '{args.dataset}' (lazy=True)...", flush=True)
    train_clips = build_clips_from_source(
        dataset_kind=args.dataset, data_dir=args.data_dir, split="train", max_clips=args.max_clips, lazy=True
    )
    val_clips = build_clips_from_source(
        dataset_kind=args.dataset, data_dir=args.data_dir, split="val", max_clips=args.max_clips, lazy=True
    )
    if not val_clips and len(train_clips) > 2:
        n_val = max(1, len(train_clips) // 6)
        val_clips = train_clips[-n_val:]
        train_clips = train_clips[:-n_val]
    elif not val_clips:
        val_clips = train_clips[-1:]

    win_t = cfg["vector_space"]["temporal_frames"]
    feat_hw = (20, 36) if cfg["backbone"]["name"] == "dinov2_vits14" else (9, 16)
    train_ds = PolicyWindowDataset(train_clips, window_size=win_t, feat_hw=feat_hw)
    val_ds = PolicyWindowDataset(val_clips, window_size=win_t, feat_hw=feat_hw)
    print(
        f"Dataset split: train_windows={len(train_ds)} ({len(train_clips)} clips), "
        f"val_windows={len(val_ds)} ({len(val_clips)} clips)",
        flush=True,
    )

    batch_size = args.batch_size or tr_cfg["batch_size"]
    grad_accum_steps = max(1, int(tr_cfg.get("grad_accum_steps", 2)))
    epochs = args.epochs or tr_cfg["epochs"]

    cfg_workers = int(tr_cfg.get("num_workers", 8))
    prefetch_factor = int(tr_cfg.get("prefetch_factor", 4))
    n_workers = min(cfg_workers, os.cpu_count() or cfg_workers) if (device.type == "cuda" and len(train_ds) >= 16) else 0
    loader_kwargs = (
        {
            "num_workers": n_workers,
            "persistent_workers": True,
            "prefetch_factor": prefetch_factor,
            "pin_memory": True,
        }
        if n_workers > 0
        else {"num_workers": 0}
    )
    val_loader_kwargs = (
        {
            "num_workers": max(2, n_workers // 2),
            "persistent_workers": True,
            "prefetch_factor": prefetch_factor,
            "pin_memory": True,
        }
        if n_workers > 0
        else {"num_workers": 0, "pin_memory": device.type == "cuda"}
    )
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, **loader_kwargs)
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        **val_loader_kwargs,
    )

    print("[Stage] Initializing backbone + Vector Space + Policy...", flush=True)
    model = PolicySystem(cfg, pretrained_backbone=not args.no_pretrained).to(device)
    param_groups = [
        {
            "params": [p for p in model.backbone.parameters() if p.requires_grad],
            "lr": tr_cfg["lr"] * tr_cfg["backbone_lr_scale"],
        },
        {
            "params": list(model.vector_space.parameters()) + list(model.policy.parameters()),
            "lr": tr_cfg["lr"],
        },
    ]
    optimizer = torch.optim.AdamW(param_groups, weight_decay=tr_cfg["weight_decay"])
    steps_per_epoch = max(1, math.ceil(len(train_loader) / grad_accum_steps))
    total_steps = max(1, epochs * steps_per_epoch)

    def lr_lambda(step: int) -> float:
        warmup = min(tr_cfg["warmup_steps"], max(1, total_steps // 4))
        if step < warmup:
            return float(step + 1) / float(max(1, warmup))
        progress = float(step - warmup) / float(max(1, total_steps - warmup))
        return max(0.05, 0.5 * (1.0 + math.cos(math.pi * progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    use_amp = device.type == "cuda"
    amp_dtype = (
        torch.bfloat16
        if tr_cfg.get("precision") == "bf16" and torch.cuda.is_bf16_supported()
        else torch.float16
    )
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and amp_dtype == torch.float16))

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    best_ade = float("inf")
    best_ckpt = out_dir / "policy_best.pt"

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        running_perc = 0.0
        optimizer.zero_grad(set_to_none=True)
        for step_idx, batch in enumerate(train_loader):
            imgs = batch["images"].to(device)
            rel_poses = batch["rel_poses"].to(device)
            rays = batch["static_rays"][0].to(device)
            route = batch["route_waypoints"].to(device)
            speed = batch["ego_speed"].to(device)
            gt_wp = batch["expert_waypoints"].to(device)
            gt_spd = batch["target_speed"].to(device)
            gt_stop = batch["stop_flag"].to(device)

            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                b, t_len, n_cam, c, h, w = imgs.shape
                feats = model.backbone(imgs.reshape(b * t_len, n_cam, c, h, w))
                _, _, d, hf, wf = feats.shape
                feats_seq = feats.reshape(b, t_len, n_cam, d, hf, wf)
                nav_map = batch["nav_map"].to(device) if "nav_map" in batch else None
                vs_tokens = model.vector_space(feats_seq, rays, rel_poses_step=rel_poses, nav_map=nav_map)
                perc_out = model.vector_space.predict_perception(
                    vs_tokens, front_cam_feats=feats_seq[:, -1, 0], front_rgb=imgs[:, -1, 0]
                )
                perc_loss, _ = model.vector_space.compute_perception_loss(
                    perc_out, batch, loss_weights=perc_weights
                )
                policy_ctx = torch.cat([vs_tokens, perc_out["semantic_tokens"]], dim=1)
                pol_loss, _ = model.policy.compute_loss(
                    policy_ctx, route, speed, gt_wp, gt_spd, gt_stop, weights=tr_cfg.get("loss_weights")
                )
                loss = pol_loss + perc_loss

            scaler.scale(loss / grad_accum_steps).backward()
            if ((step_idx + 1) % grad_accum_steps == 0) or (step_idx + 1 == len(train_loader)):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), tr_cfg["grad_clip_norm"])
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()
            running_loss += float(loss.item())
            running_perc += float(perc_loss.item())
            if (step_idx + 1) % 50 == 0 or (step_idx + 1) == len(train_loader):
                print(
                    f"[Epoch {epoch}/{epochs} | Step {step_idx + 1}/{len(train_loader)}] "
                    f"loss={loss.item():.4f} perc={perc_loss.item():.4f}",
                    flush=True,
                )

        val_metrics, bev_panel = evaluate_policy(model, val_loader, device)
        avg_loss = running_loss / max(1, len(train_loader))
        avg_perc = running_perc / max(1, len(train_loader))
        print(
            f"[Epoch {epoch}/{epochs}] loss={avg_loss:.4f} (perc={avg_perc:.4f}) "
            f"ade={val_metrics['val_ade_m']:.3f}m veh_iou={val_metrics['val_veh_iou']:.3f} "
            f"ped_iou={val_metrics['val_ped_iou']:.3f} tl_acc={val_metrics['val_tl_acc']:.3f} "
            f"red_rec={val_metrics['val_red_light_recall']:.3f}",
            flush=True,
        )

        if args.wandb_project:
            import wandb

            log_dict = {"epoch": epoch, "train_loss": avg_loss, "train_perc_loss": avg_perc, **val_metrics}
            if bev_panel is not None:
                log_dict["val_bev_dashboard"] = wandb.Image(
                    bev_panel,
                    caption=f"Epoch {epoch} | 6-Cam XAI + GT BEV vs Predicted Vector Space BEV",
                )
            wandb.log(log_dict)

        if val_metrics["val_ade_m"] <= best_ade:
            best_ade = val_metrics["val_ade_m"]
            torch.save({"model": model.state_dict(), "config": cfg, "metrics": val_metrics}, best_ckpt)

        if epoch % tr_cfg.get("save_every_epochs", 2) == 0:
            torch.save(
                {"model": model.state_dict(), "config": cfg, "epoch": epoch},
                out_dir / f"policy_epoch_{epoch:03d}.pt",
            )

    return best_ckpt


def main() -> None:
    parser = argparse.ArgumentParser(description="Joint Cloud Training for Vector Space & Decision Policy.")
    parser.add_argument("--config", default="configs/train_policy.yaml")
    parser.add_argument("--dataset", default="bench2drive_v004")
    parser.add_argument("--data-dir", default=None)
    parser.add_argument("--output-dir", default="./checkpoints/policy")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--max-clips", type=int, default=None)
    parser.add_argument("--no-pretrained", action="store_true")
    parser.add_argument("--wandb-project", default=None)
    args = parser.parse_args()
    ckpt = train(args)
    print(f"Saved best policy + Vector Space checkpoint to {ckpt}")


if __name__ == "__main__":
    main()

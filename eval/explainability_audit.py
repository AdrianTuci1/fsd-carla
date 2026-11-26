"""Explainability (XAI) & Camera-Ablation Audit for Module 1 (Vector Space) + Module 2 (Policy).

Evaluates:
1. Semantic BEV IoU (Vehicles, Pedestrians, Obstacles, Drivable Corridor)
2. Traffic Light classification & Red-Light Recall
3. Camera Ablation Counterfactuals (drop_front, drop_sides, drop_all) to verify visual grounding
4. Exports composite XAI PNG cards (6-cam attention overlays + BEV GT vs Pred + Policy attention).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

from data_pipeline.dataset import PolicyWindowDataset, build_clips_from_source
from training.train_policy import PolicySystem, evaluate_policy

_TL_LABELS = ("NONE", "GREEN", "YELLOW", "RED")


def _render_xai_composite(
    rgb_6cam: np.ndarray,
    cam_attn: np.ndarray,
    pred_sem: np.ndarray,
    gt_sem: np.ndarray,
    tl_logits: np.ndarray,
    gt_tl: int,
    policy_attn: np.ndarray,
    anchors_xy: np.ndarray,
) -> np.ndarray:
    """Create a 1150x420 diagnostic XAI image showing 6-cam heatmaps + BEV GT/Pred + TL status."""
    cam_panels = []
    for i in range(6):
        thumb = cv2.resize(rgb_6cam[i], (220, 124), interpolation=cv2.INTER_AREA)
        heat = cv2.resize(cam_attn[i], (220, 124), interpolation=cv2.INTER_CUBIC)
        heat_u8 = np.clip(heat * 255.0, 0, 255).astype(np.uint8)
        heat_col = cv2.applyColorMap(heat_u8, cv2.COLORMAP_JET)
        heat_rgb = cv2.cvtColor(heat_col, cv2.COLOR_BGR2RGB)
        blended = cv2.addWeighted(thumb, 0.58, heat_rgb, 0.42, 0.0)
        cam_panels.append(blended)

    grid_cams = np.vstack([np.hstack(cam_panels[:3]), np.hstack(cam_panels[3:6])])  # 248x660

    def _color_bev(sem: np.ndarray, title: str) -> np.ndarray:
        _, gh, gw = sem.shape
        canvas = np.full((gh, gw, 3), 18, dtype=np.uint8)
        canvas[sem[3] > 0.35] = (45, 95, 165)
        if sem.shape[0] >= 5:
            canvas[sem[4] > 0.45] = (255, 115, 25)
        canvas[sem[2] > 0.45] = (245, 165, 35)
        canvas[sem[0] > 0.45] = (240, 60, 60)
        canvas[sem[1] > 0.45] = (235, 65, 225)
        big = cv2.resize(canvas, (220, 220), interpolation=cv2.INTER_NEAREST)
        cv2.putText(big, title, (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (240, 240, 240), 1)
        return big

    gt_bev = _color_bev(gt_sem, "GT BEV")
    pr_bev = _color_bev(pred_sem, "PRED BEV + XAI")

    # Overlay top-8 policy attention anchors onto predicted BEV
    top_idx = np.argsort(-policy_attn)[:8]
    for idx in top_idx:
        ax, ay = float(anchors_xy[idx, 0]), float(anchors_xy[idx, 1])
        row = int(np.clip((48.0 - ax) / 64.0 * 219, 0, 219))
        col = int(np.clip((24.0 - ay) / 48.0 * 219, 0, 219))
        cv2.circle(pr_bev, (col, row), 5, (255, 255, 255), 1)

    right_bevs = np.hstack([gt_bev, np.full((220, 8, 3), 30, dtype=np.uint8), pr_bev])
    pred_tl = int(np.argmax(tl_logits))
    tl_bar = np.full((28, right_bevs.shape[1], 3), 24, dtype=np.uint8)
    cv2.putText(
        tl_bar,
        f"TL Pred: {_TL_LABELS[pred_tl]} | GT: {_TL_LABELS[gt_tl]}",
        (10, 20),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (56, 215, 255),
        1,
    )
    right_stack = np.vstack([right_bevs, tl_bar])
    pad_h = grid_cams.shape[0]
    right_padded = np.zeros((pad_h, right_stack.shape[1], 3), dtype=np.uint8)
    right_padded[: right_stack.shape[0]] = right_stack
    return np.hstack([grid_cams, np.full((pad_h, 10, 3), 30, dtype=np.uint8), right_padded])


@torch.no_grad()
def _run_ablation(
    model: PolicySystem,
    loader: DataLoader,
    device: torch.device,
    cam_mask: list[float],
) -> dict[str, float]:
    mask_t = torch.tensor(cam_mask, device=device, dtype=torch.float32).view(1, 1, 6, 1, 1, 1)
    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
    ade_sum, tl_ok, total = 0.0, 0, 0
    for batch in loader:
        imgs = batch["images"].to(device, non_blocking=True) * mask_t
        rel_poses = batch["rel_poses"].to(device, non_blocking=True)
        rays = batch["static_rays"][0].to(device, non_blocking=True)
        route = batch["route_waypoints"].to(device, non_blocking=True)
        speed = batch["ego_speed"].to(device, non_blocking=True)
        gt_wp = batch["expert_waypoints"].to(device, non_blocking=True)

        nav_map = batch["nav_map"].to(device, non_blocking=True) if "nav_map" in batch else None
        front_hr = (
            batch["front_rgb_hr"].to(device, non_blocking=True) * float(cam_mask[0])
            if "front_rgb_hr" in batch
            else None
        )
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
            pred, _, perc_out = model.forward_window(
                imgs, rel_poses, rays, route, speed, nav_map=nav_map, front_rgb_hr=front_hr
            )
        ade_sum += float(torch.linalg.norm(pred["waypoints"].float() - gt_wp.float(), dim=-1).mean(dim=-1).sum().item())
        tl_ok += int((perc_out["tl_logits"].argmax(dim=-1).cpu() == batch["traffic_light_state"]).sum().item())
        total += imgs.shape[0]
    return {"ade_m": ade_sum / max(1, total), "tl_acc": tl_ok / max(1, total)}


@torch.no_grad()
def _benchmark_streaming_fps(
    model: PolicySystem,
    device: torch.device,
    feat_hw: tuple[int, int],
    bev_grid_size: int,
    iters: int = 100,
) -> dict[str, float]:
    """Measure realistic single-frame FP16 streaming perception+policy latency & FPS."""
    if device.type != "cuda":
        return {"latency_ms": 0.0, "fps": 0.0, "note": "cpu_skipped"}

    dtype = torch.float16
    bb = model.backbone.to(dtype=dtype)
    vs = model.vector_space.to(dtype=dtype)
    pol = model.policy.to(dtype=dtype)
    vs.temporal_queue.reset()

    imgs = torch.rand(1, 6, 3, 288, 512, device=device, dtype=dtype)
    front_hr = torch.rand(1, 3, 576, 1024, device=device, dtype=dtype)
    rays = torch.zeros(6, feat_hw[0], feat_hw[1], 6, device=device, dtype=dtype)
    rel = torch.eye(4, device=device, dtype=torch.float32).unsqueeze(0)
    nav = torch.zeros(1, 1, bev_grid_size, bev_grid_size, device=device, dtype=dtype)
    route = torch.zeros(1, 10, 2, device=device, dtype=dtype)
    spd = torch.tensor([[8.0]], device=device, dtype=dtype)

    for _ in range(15):
        f = bb(imgs)
        tok = vs.encode_single_frame(f, rays, nav_map=nav, T_curr_from_prev=rel, use_streaming_temporal=True)
        p = vs.predict_perception(tok, front_cam_feats=f[:, 0], front_rgb=front_hr)
        ctx = torch.cat([tok, p["semantic_tokens"]], dim=1)
        _ = pol(ctx, route, spd, num_vs_tokens=tok.shape[1])
    torch.cuda.synchronize()

    t0 = time.perf_counter()
    for _ in range(iters):
        f = bb(imgs)
        tok = vs.encode_single_frame(f, rays, nav_map=nav, T_curr_from_prev=rel, use_streaming_temporal=True)
        p = vs.predict_perception(tok, front_cam_feats=f[:, 0], front_rgb=front_hr)
        ctx = torch.cat([tok, p["semantic_tokens"]], dim=1)
        _ = pol(ctx, route, spd, num_vs_tokens=tok.shape[1])
    torch.cuda.synchronize()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0 / float(iters)
    return {
        "latency_ms": round(elapsed_ms, 2),
        "fps": round(1000.0 / max(elapsed_ms, 0.1), 1),
        "precision": "fp16",
    }


def run_vector_space_audit(
    policy_ckpt: str | None = None,
    config_path: str = "configs/train_policy.yaml",
    dataset: str = "synthetic",
    data_dir: str | None = None,
    max_clips: int = 4,
    output_dir: str = "./outputs/audit",
) -> dict:
    """Run full perception + XAI + camera-ablation audit on trained or stub PolicySystem."""
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    if policy_ckpt is None:
        cfg["backbone"]["name"] = "tiny_stub"
        cfg["backbone"]["out_dim"] = 64
        cfg["vector_space"]["num_queries"] = 32
        cfg["vector_space"]["d_model"] = 64
        cfg["vector_space"]["n_layers"] = 2
        cfg["vector_space"]["n_heads"] = 4
        cfg["decision_policy"]["d_model"] = 64
        cfg["decision_policy"]["n_layers"] = 2
        cfg["decision_policy"]["n_heads"] = 4

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = PolicySystem(cfg, pretrained_backbone=False).to(device).eval()

    if policy_ckpt and Path(policy_ckpt).is_file():
        blob = torch.load(policy_ckpt, map_location=device, weights_only=True)
        model.load_state_dict(blob["model"] if "model" in blob else blob, strict=False)

    val_clips = build_clips_from_source(
        dataset_kind=dataset, data_dir=data_dir, split="val", max_clips=max_clips, lazy=True
    )
    if not val_clips:
        val_clips = build_clips_from_source(
            dataset_kind=dataset, data_dir=data_dir, split="train", max_clips=max_clips, lazy=True
        )
    feat_hw = (20, 36) if cfg["backbone"]["name"] == "dinov2_vits14" else ((18, 32) if cfg["backbone"]["name"] == "convnext_tiny" else (9, 16))
    ds = PolicyWindowDataset(val_clips, window_size=cfg["vector_space"]["temporal_frames"], feat_hw=feat_hw)
    loader_kw = (
        {"batch_size": 16, "shuffle": False, "num_workers": 6, "persistent_workers": True, "prefetch_factor": 3, "pin_memory": True}
        if device.type == "cuda"
        else {"batch_size": 4, "shuffle": False, "num_workers": 0}
    )
    loader = DataLoader(ds, **loader_kw)

    base_metrics, _ = evaluate_policy(model, loader, device)
    ablations = {
        "full_6cam": _run_ablation(model, loader, device, [1, 1, 1, 1, 1, 1]),
        "drop_front": _run_ablation(model, loader, device, [0, 1, 1, 1, 1, 1]),
        "drop_sides": _run_ablation(model, loader, device, [1, 0, 0, 1, 0, 0]),
        "drop_all_cams": _run_ablation(model, loader, device, [0, 0, 0, 0, 0, 0]),
    }

    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    # Export XAI visual diagnostic card for sample 0
    if len(ds) > 0:
        sample = ds[0]
        with torch.no_grad():
            imgs = sample["images"].unsqueeze(0).to(device)
            rel = sample["rel_poses"].unsqueeze(0).to(device)
            rays = sample["static_rays"].to(device)
            route = sample["route_waypoints"].unsqueeze(0).to(device)
            spd = sample["ego_speed"].unsqueeze(0).to(device)
            nav_map = sample["nav_map"].unsqueeze(0).to(device) if "nav_map" in sample else None
            front_hr = sample["front_rgb_hr"].unsqueeze(0).to(device) if "front_rgb_hr" in sample else None
            pred, _, perc = model.forward_window(
                imgs, rel, rays, route, spd, nav_map=nav_map, front_rgb_hr=front_hr, return_attn=True
            )

        rgb_last = (sample["images"][-1].permute(0, 2, 3, 1).numpy() * 255.0).astype(np.uint8)
        cam_attn = perc["cam_attn_maps"][0].cpu().numpy()
        pred_sem = torch.sigmoid(perc["bev_semantic_logits"][0]).cpu().numpy()
        gt_sem = sample["bev_semantic"].numpy()
        tl_logits = perc["tl_logits"][0].cpu().numpy()
        pol_attn = pred["policy_query_attn"][0].cpu().numpy()
        anchors_xy = model.vector_space.ref_points_3d[:, :2].cpu().numpy()

        xai_img = _render_xai_composite(
            rgb_last, cam_attn, pred_sem, gt_sem, tl_logits, int(sample["traffic_light_state"]), pol_attn, anchors_xy
        )
        cv2.imwrite(str(out_root / "xai_sample_00.png"), cv2.cvtColor(xai_img, cv2.COLOR_RGB2BGR))

    win_t = cfg["vector_space"]["temporal_frames"]
    val_frames = [f for clip in val_clips for f in clip[win_t - 1 :]]
    gt_counts = {
        "red_light_frames": sum(1 for f in val_frames if f.traffic_light_state == 3),
        "stop_sign_frames": sum(1 for f in val_frames if getattr(f, "sign_state", 0) == 1),
        "construction_sign_frames": sum(1 for f in val_frames if getattr(f, "sign_state", 0) == 2),
        "pedestrian_frames": sum(1 for f in val_frames if any(a.category == "pedestrian" for a in f.agents)),
        "vehicle_frames": sum(1 for f in val_frames if any(a.category == "vehicle" for a in f.agents)),
        "obstacle_frames": sum(1 for f in val_frames if any(a.category == "obstacle" for a in f.agents)),
        "construction_frames": sum(1 for f in val_frames if any(a.category == "construction" for a in f.agents)),
    }
    fps_bench = _benchmark_streaming_fps(
        model, device, feat_hw=feat_hw, bev_grid_size=cfg["vector_space"].get("bev_grid_size", 128)
    )

    report = {
        "dataset": dataset,
        "num_samples": len(ds),
        "gt_positive_counts": gt_counts,
        "metrics": base_metrics,
        "camera_ablations": ablations,
        "vision_grounding_ade_delta": round(
            ablations["drop_all_cams"]["ade_m"] - ablations["full_6cam"]["ade_m"], 4
        ),
        "streaming_benchmark": fps_bench,
    }
    with open(out_root / "audit_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit Vector Space perception & XAI camera reliance.")
    parser.add_argument("--policy-ckpt", default=None)
    parser.add_argument("--config", default="configs/train_policy.yaml")
    parser.add_argument("--dataset", default="synthetic")
    parser.add_argument("--data-dir", default=None)
    parser.add_argument("--max-clips", type=int, default=4)
    parser.add_argument("--output-dir", default="./outputs/audit")
    args = parser.parse_args()
    rep = run_vector_space_audit(
        policy_ckpt=args.policy_ckpt,
        config_path=args.config,
        dataset=args.dataset,
        data_dir=args.data_dir,
        max_clips=args.max_clips,
        output_dir=args.output_dir,
    )
    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()

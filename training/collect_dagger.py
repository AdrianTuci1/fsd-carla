"""Interactive Closed-Loop DAgger Trainer on live CARLA 0.9.16 (eliminating covariate shift)."""

from __future__ import annotations

import argparse
import copy
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import yaml
from torch.utils.data import DataLoader, TensorDataset

from data_pipeline.bev_targets import rasterize_nav_map
from models.geometry import compute_static_camera_rays, relative_pose_se3
from models.pid_controller import PurePursuitPID
from models.safety_shield import SafetyShield
from sim.carla_env import CarlaClosedLoopEnv, StepMetrics
from training.train_policy import PolicySystem


@torch.no_grad()
def _extract_frozen_context(
    model: PolicySystem,
    frame_window: list,
    rays: torch.Tensor,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict]:
    """Encode a rolling T-frame window via frozen Backbone + VectorSpace into compact policy context."""
    imgs = torch.stack(
        [torch.from_numpy(f.rgb_6cam).permute(0, 3, 1, 2).float() / 255.0 for f in frame_window],
        dim=0,
    ).unsqueeze(0).to(device)  # [1, T, 6, 3, H, W]

    rel_list = [np.eye(4, dtype=np.float32)]
    for k in range(1, len(frame_window)):
        rel_list.append(relative_pose_se3(frame_window[k - 1].ego_pose_4x4, frame_window[k].ego_pose_4x4))
    rel_poses = torch.from_numpy(np.stack(rel_list, axis=0)).unsqueeze(0).to(device)

    last = frame_window[-1]
    nav_t = torch.from_numpy(rasterize_nav_map(last.route_waypoints)).unsqueeze(0).to(device)
    front_hr_np = last.metadata.get("front_rgb_hr") if last.metadata else None
    front_hr = (
        torch.from_numpy(front_hr_np).permute(2, 0, 1).unsqueeze(0).float().to(device) / 255.0
        if front_hr_np is not None
        else imgs[:, -1, 0]
    )

    with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
        b, t_len, n_cam, c, h, w = imgs.shape
        feats = model.backbone(imgs.reshape(b * t_len, n_cam, c, h, w)).reshape(b, t_len, n_cam, -1, rays.shape[1], rays.shape[2])
        vs_tokens = model.vector_space(feats, rays, rel_poses_step=rel_poses, nav_map=nav_t)
        perc_out = model.vector_space.predict_perception(vs_tokens, front_cam_feats=feats[:, -1, 0], front_rgb=front_hr)
        policy_ctx = torch.cat([vs_tokens, perc_out["semantic_tokens"]], dim=1)

    route_t = torch.from_numpy(last.route_waypoints).unsqueeze(0).float().to(device)
    spd_t = torch.tensor([[last.ego_speed_mps]], dtype=torch.float32, device=device)
    pred = model.policy(policy_ctx.float(), route_t, spd_t, num_vs_tokens=vs_tokens.shape[1])

    diag = {
        "pred_waypoints": pred["waypoints"][0].float().cpu().numpy(),
        "pred_target_speed": float(pred["target_speed"][0, 0].float().cpu().item()),
        "pred_stop_prob": float(torch.sigmoid(pred["stop_logit"][0, 0]).float().cpu().item()),
        "bev_sem_probs": torch.sigmoid(perc_out["bev_semantic_logits"][0].float()).cpu().numpy(),
        "vox_probs": torch.sigmoid(perc_out["voxel_occ_logits"][0].float()).cpu().numpy(),
        "tl_probs": torch.softmax(perc_out["tl_logits"][0].float(), dim=-1).cpu().numpy(),
        "tl_dist_m": float(perc_out["tl_dist"][0, 0].float().cpu().item()),
        "sign_probs": torch.softmax(perc_out["sign_logits"][0].float(), dim=-1).cpu().numpy(),
        "sign_dist_m": float(perc_out["sign_dist"][0, 0].float().cpu().item()),
    }
    return policy_ctx[0].float().cpu(), route_t[0].float().cpu(), spd_t[0].float().cpu(), diag


def run_dagger_training(
    base_ckpt: str | Path,
    output_ckpt: str | Path,
    config_path: str | Path = "configs/train_policy.yaml",
    carla_host: str = "127.0.0.1",
    carla_port: int = 2000,
    towns: tuple[str, ...] = ("Town10HD",),
    iterations: int = 4,
    episodes_per_iter: int = 6,
    max_steps: int = 320,
    beta_schedule: tuple[float, ...] = (0.45, 0.25, 0.10, 0.0),
    ft_epochs_per_iter: int = 6,
    lr: float = 1.2e-4,
    wandb_project: str | None = "fsd-carla",
    on_iter_end=None,
) -> dict:
    """Collect interactive closed-loop corrective labels in CARLA & fine-tune DecisionPolicy."""
    with open(config_path, "r", encoding="utf-8") as fp:
        cfg = yaml.safe_load(fp)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    blob = torch.load(base_ckpt, map_location=device, weights_only=True)
    model = PolicySystem(cfg, pretrained_backbone=False).to(device)
    model.load_state_dict(blob["model"] if "model" in blob else blob, strict=False)

    # Freeze visual perception so 42.5 FPS grounding & BEV/TL heads stay untouched
    model.backbone.eval().requires_grad_(False)
    model.vector_space.eval().requires_grad_(False)
    init_policy_state = copy.deepcopy(model.policy.state_dict())

    if wandb_project:
        import wandb

        wandb.init(project=wandb_project, config={"stage": "dagger", **cfg}, name="dagger-carla-live")

    win_t = int(cfg["vector_space"]["temporal_frames"])
    feat_hw = (18, 32) if cfg["backbone"]["name"] == "convnext_tiny" else (9, 16)
    pid = PurePursuitPID(**cfg["pid_controller"])
    shield = SafetyShield()
    rng = np.random.default_rng(42)

    buf_ctx: list[torch.Tensor] = []
    buf_route: list[torch.Tensor] = []
    buf_spd: list[torch.Tensor] = []
    buf_gt_wp: list[torch.Tensor] = []
    buf_gt_spd: list[torch.Tensor] = []
    buf_gt_stop: list[torch.Tensor] = []
    buf_weight: list[torch.Tensor] = []

    env = CarlaClosedLoopEnv(host=carla_host, port=carla_port, town=towns[0])
    rays = compute_static_camera_rays(env.calibs, feat_hw[0], feat_hw[1]).to(device)
    iter_summaries = []
    out_path = Path(output_ckpt)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    try:
        optimizer = torch.optim.AdamW(model.policy.parameters(), lr=lr, weight_decay=1e-2)
        for it in range(iterations):
            beta = float(beta_schedule[min(it, len(beta_schedule) - 1)])
            ep_completions = []
            ep_cols = []
            ep_scores = []

            model.policy.eval()
            for ep in range(episodes_per_iter):
                town = towns[(it * episodes_per_iter + ep) % len(towns)]
                sample, _ = env.reset(
                    route_idx=it * 10 + ep,
                    town=town,
                    num_vehicles=20,
                    num_pedestrians=10,
                    weather_idx=ep % 4,
                    max_steps=max_steps,
                )
                pid.reset()
                window = [sample] * win_t
                cols = 0
                reds = 0
                final_m = StepMetrics()

                for step_i in range(max_steps):
                    ctx, rt, spd, diag = _extract_frozen_context(model, window, rays, device)
                    wp_err = float(np.linalg.norm(diag["pred_waypoints"] - sample.expert_waypoints, axis=-1).mean())

                    # Store expert corrective label aligned to current closed-loop observation
                    high_prio = (
                        wp_err > 0.55
                        or final_m.lateral_error_m > 0.40
                        or sample.stop_flag > 0.5
                        or sample.traffic_light_state == 3
                        or final_m.lane_invasion_type != "none"
                    )
                    buf_ctx.append(ctx)
                    buf_route.append(rt)
                    buf_spd.append(spd)
                    buf_gt_wp.append(torch.from_numpy(sample.expert_waypoints).float())
                    buf_gt_spd.append(torch.tensor([sample.target_speed_mps], dtype=torch.float32))
                    buf_gt_stop.append(torch.tensor([sample.stop_flag], dtype=torch.float32))
                    buf_weight.append(torch.tensor([2.5 if high_prio else 1.0], dtype=torch.float32))

                    # Beta-mixed rollout action (Privileged expert vs. policy+shield with light exploration noise)
                    if float(rng.random()) < beta:
                        cmd = pid.step(sample.expert_waypoints, sample.target_speed_mps, sample.ego_speed_mps, stop_prob=sample.stop_flag, dt=0.1)
                    else:
                        safe = shield.filter_controls(
                            diag["pred_waypoints"], diag["pred_target_speed"], diag["pred_stop_prob"],
                            diag["bev_sem_probs"], diag["tl_probs"], diag["tl_dist_m"], diag["sign_probs"], diag["sign_dist_m"],
                            voxel_occ_probs=diag["vox_probs"],
                        )
                        stp_p = safe.stop_prob
                        if safe.reason == "CLEAR" and sample.ego_speed_mps < 1.2 and safe.target_speed >= 1.5:
                            stp_p = min(stp_p, 0.35)
                        cmd = pid.step(diag["pred_waypoints"], safe.target_speed, sample.ego_speed_mps, stop_prob=stp_p, dt=0.1)
                        if float(rng.random()) < 0.20:
                            cmd.steer = float(np.clip(cmd.steer + rng.normal(0.0, 0.04), -1.0, 1.0))

                    next_s, _rew, done, info = env.step(cmd.steer, cmd.throttle, cmd.brake)
                    final_m = info["metrics"]
                    if final_m.collision_type != "none":
                        cols += 1
                    if final_m.red_light_violation:
                        reds += 1
                    window = window[1:] + [next_s]
                    sample = next_s
                    if done:
                        break

                pen = (0.6 ** cols) * (0.7 ** reds)
                ep_completions.append(float(final_m.route_completion_pct))
                ep_cols.append(cols)
                ep_scores.append(float(final_m.route_completion_pct) * pen)

            # Fast supervised update on accumulated DAgger replay buffer (frozen perception)
            ds = TensorDataset(
                torch.stack(buf_ctx),
                torch.stack(buf_route),
                torch.stack(buf_spd),
                torch.stack(buf_gt_wp),
                torch.stack(buf_gt_spd),
                torch.stack(buf_gt_stop),
                torch.stack(buf_weight),
            )
            dl = DataLoader(ds, batch_size=64, shuffle=True)
            model.policy.train()
            ref_params = {k: v.to(device) for k, v in init_policy_state.items()}
            avg_loss = 0.0
            n_batches = 0
            for _ep in range(ft_epochs_per_iter):
                for b_ctx, b_rt, b_sp, b_wp, b_gtsp, b_st, b_w in dl:
                    b_ctx, b_rt, b_sp = b_ctx.to(device), b_rt.to(device), b_sp.to(device)
                    b_wp, b_gtsp, b_st, b_w = b_wp.to(device), b_gtsp.to(device), b_st.to(device), b_w.to(device)
                    pred = model.policy(b_ctx, b_rt, b_sp, num_vs_tokens=cfg["vector_space"]["num_queries"])
                    wp_x_l = torch.nn.functional.smooth_l1_loss(pred["waypoints"][..., 0], b_wp[..., 0], reduction="none").mean(dim=1)
                    wp_y_l = torch.nn.functional.smooth_l1_loss(pred["waypoints"][..., 1], b_wp[..., 1], reduction="none").mean(dim=1)
                    wp_l = wp_x_l + 3.0 * wp_y_l
                    sp_l = torch.nn.functional.smooth_l1_loss(pred["target_speed"], b_gtsp, reduction="none").squeeze(-1)
                    st_l = torch.nn.functional.binary_cross_entropy_with_logits(pred["stop_logit"], b_st, reduction="none").squeeze(-1)
                    sup_loss = ((wp_l + 0.5 * sp_l + 0.5 * st_l) * b_w.squeeze(-1)).mean()
                    anchor = sum((p - ref_params[n]).pow(2).mean() for n, p in model.policy.named_parameters()) * 1e-3
                    loss = sup_loss + anchor
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.policy.parameters(), 1.0)
                    optimizer.step()
                    avg_loss += float(loss.item())
                    n_batches += 1

            stat = {
                "iter": it + 1,
                "beta": beta,
                "buffer_size": len(buf_ctx),
                "mean_route_completion_pct": round(float(np.mean(ep_completions)), 2),
                "mean_driving_score": round(float(np.mean(ep_scores)), 2),
                "total_collisions": int(sum(ep_cols)),
                "dagger_loss": round(avg_loss / max(1, n_batches), 4),
            }
            iter_summaries.append(stat)
            print(f"[DAgger Iter {it + 1}/{iterations}] {stat}", flush=True)
            if wandb_project:
                import wandb

                wandb.log({f"dagger/{k}": v for k, v in stat.items() if isinstance(v, (int, float))})

            torch.save({"model": model.state_dict(), "config": cfg, "dagger_stats": stat}, out_path)
            if on_iter_end is not None:
                on_iter_end(it + 1, stat)
    finally:
        env.close()

    return {"output_ckpt": str(out_path), "iterations": iter_summaries}


def main() -> None:
    parser = argparse.ArgumentParser(description="Interactive CARLA DAgger trainer.")
    parser.add_argument("--base-ckpt", required=True)
    parser.add_argument("--output-ckpt", default="/checkpoints/policy/policy_dagger.pt")
    parser.add_argument("--carla-host", default="127.0.0.1")
    parser.add_argument("--carla-port", type=int, default=2000)
    args = parser.parse_args()
    res = run_dagger_training(args.base_ckpt, args.output_ckpt, carla_host=args.carla_host, carla_port=args.carla_port)
    print(res)


if __name__ == "__main__":
    main()

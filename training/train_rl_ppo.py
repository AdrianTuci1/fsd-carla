"""KL-Anchored PPO Reinforcement Learning over CARLA Live Closed-Loop Sensor Rewards."""

from __future__ import annotations

import argparse
import copy
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml

from data_pipeline.bev_targets import rasterize_nav_map
from models.geometry import compute_static_camera_rays, relative_pose_se3
from models.pid_controller import PurePursuitPID
from models.safety_shield import SafetyShield
from sim.carla_env import CarlaClosedLoopEnv, StepMetrics
from training.train_policy import PolicySystem


class RLPolicyWrapper(nn.Module):
    """Wraps frozen Perception V2 + trainable DecisionPolicy + diagonal Gaussian head + Value critic."""

    ACTION_DIM = 18  # 8 waypoints * 2 + 1 target_speed + 1 stop_logit

    def __init__(self, policy_system: PolicySystem, num_vs_tokens: int = 64, init_std: float = 0.12) -> None:
        super().__init__()
        self.system = policy_system
        self.num_vs_tokens = num_vs_tokens

        # Keep Perception V2 strictly frozen so 42.5 FPS BEV/TL grounding does not drift
        self.system.backbone.eval().requires_grad_(False)
        self.system.vector_space.eval().requires_grad_(False)
        self.ref_policy = copy.deepcopy(self.system.policy).eval()
        self.ref_policy.requires_grad_(False)

        d_model = int(self.system.policy.d_model)
        init_log_stds = [math.log(init_std)] * 16 + [math.log(0.45), math.log(0.50)]
        self.log_std = nn.Parameter(torch.tensor(init_log_stds, dtype=torch.float32))
        self.value_head = nn.Sequential(
            nn.Linear(d_model + 21, 256),
            nn.GELU(),
            nn.Linear(256, 128),
            nn.GELU(),
            nn.Linear(128, 1),
        )

    def _mean_and_value(
        self,
        policy_ctx: torch.Tensor,
        route: torch.Tensor,
        speed: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        pred = self.system.policy(policy_ctx, route, speed, num_vs_tokens=self.num_vs_tokens)
        wp_flat = pred["waypoints"].reshape(-1, 16)
        mean = torch.cat([wp_flat, pred["target_speed"], pred["stop_logit"]], dim=-1)  # [B, 18]

        ctx_pool = policy_ctx.mean(dim=1)
        route_flat = route.reshape(-1, route.shape[1] * 2) / 50.0
        spd_norm = speed.view(-1, 1) / 30.0
        v_in = torch.cat([ctx_pool, route_flat, spd_norm], dim=-1)
        value = self.value_head(v_in).squeeze(-1)

        with torch.no_grad():
            ref_pred = self.ref_policy(policy_ctx, route, speed, num_vs_tokens=self.num_vs_tokens)
            ref_mean = torch.cat(
                [ref_pred["waypoints"].reshape(-1, 16), ref_pred["target_speed"], ref_pred["stop_logit"]],
                dim=-1,
            )
        return mean, value, ref_mean

    def act(
        self,
        policy_ctx: torch.Tensor,
        route: torch.Tensor,
        speed: torch.Tensor,
        deterministic: bool = False,
    ) -> tuple[dict[str, np.ndarray | float], torch.Tensor, torch.Tensor, torch.Tensor]:
        mean, value, _ = self._mean_and_value(policy_ctx, route, speed)
        std = torch.exp(self.log_std.clamp(-3.0, -0.4)).unsqueeze(0).expand_as(mean)
        dist = torch.distributions.Normal(mean, std)
        raw_action = mean if deterministic else dist.rsample()
        log_prob = dist.log_prob(raw_action).sum(dim=-1)

        a0 = raw_action[0].detach().float().cpu()
        wps = a0[:16].reshape(8, 2).numpy()
        tgt_speed = float(max(0.0, a0[16].item()))
        stop_prob = float(torch.sigmoid(a0[17]).item())
        return (
            {"waypoints": wps, "target_speed": tgt_speed, "stop_prob": stop_prob},
            raw_action.detach(),
            log_prob.detach(),
            value.detach(),
        )

    def evaluate_actions(
        self,
        policy_ctx: torch.Tensor,
        route: torch.Tensor,
        speed: torch.Tensor,
        raw_actions: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        mean, value, ref_mean = self._mean_and_value(policy_ctx, route, speed)
        std = torch.exp(self.log_std.clamp(-3.0, -0.4)).unsqueeze(0).expand_as(mean)
        dist = torch.distributions.Normal(mean, std)
        log_prob = dist.log_prob(raw_actions).sum(dim=-1)
        entropy = dist.entropy().sum(dim=-1)
        # Analytical KL between trainable Gaussian policy & frozen DAgger reference mean
        kl_to_ref = 0.5 * ((mean - ref_mean) / std).pow(2).sum(dim=-1)
        return log_prob, entropy, value, kl_to_ref


def compute_gae(
    rewards: torch.Tensor,
    values: torch.Tensor,
    dones: torch.Tensor,
    last_value: float = 0.0,
    gamma: float = 0.99,
    gae_lambda: float = 0.95,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Generalized Advantage Estimation for finite rollout chunks."""
    n = len(rewards)
    adv = torch.zeros(n, dtype=torch.float32, device=rewards.device)
    last_gae = 0.0
    for t in reversed(range(n)):
        next_val = last_value if t == n - 1 else float(values[t + 1].item())
        non_term = 0.0 if dones[t] > 0.5 else 1.0
        delta = float(rewards[t].item()) + gamma * next_val * non_term - float(values[t].item())
        last_gae = delta + gamma * gae_lambda * non_term * last_gae
        adv[t] = last_gae
    returns = adv + values
    return adv, returns


def ppo_update(
    wrapper: RLPolicyWrapper,
    optimizer: torch.optim.Optimizer,
    ctx_buf: torch.Tensor,
    route_buf: torch.Tensor,
    speed_buf: torch.Tensor,
    action_buf: torch.Tensor,
    old_logprob_buf: torch.Tensor,
    adv_buf: torch.Tensor,
    ret_buf: torch.Tensor,
    ppo_epochs: int = 4,
    batch_size: int = 64,
    clip_eps: float = 0.2,
    vf_coef: float = 0.5,
    kl_coef: float = 0.05,
    ent_coef: float = 0.005,
    max_grad_norm: float = 0.5,
) -> dict[str, float]:
    """Run clipped PPO mini-batch updates with analytical KL anchor to frozen reference policy."""
    adv_norm = (adv_buf - adv_buf.mean()) / (adv_buf.std(unbiased=False) + 1e-6)
    n = ctx_buf.shape[0]
    stats = {"policy_loss": 0.0, "value_loss": 0.0, "kl_div": 0.0, "entropy": 0.0}
    steps = 0

    for _ in range(ppo_epochs):
        perm = torch.randperm(n, device=ctx_buf.device)
        for i in range(0, n, batch_size):
            idx = perm[i : i + batch_size]
            new_lp, ent, val, kl = wrapper.evaluate_actions(
                ctx_buf[idx], route_buf[idx], speed_buf[idx], action_buf[idx]
            )
            ratio = torch.exp((new_lp - old_logprob_buf[idx]).clamp(-10.0, 10.0))
            surr1 = ratio * adv_norm[idx]
            surr2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv_norm[idx]
            pol_loss = -torch.min(surr1, surr2).mean()
            val_loss = F.smooth_l1_loss(val, ret_buf[idx])
            kl_mean = kl.mean()
            ent_mean = ent.mean()

            loss = pol_loss + vf_coef * val_loss + kl_coef * kl_mean - ent_coef * ent_mean
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                list(wrapper.system.policy.parameters()) + list(wrapper.value_head.parameters()) + [wrapper.log_std],
                max_grad_norm,
            )
            optimizer.step()

            stats["policy_loss"] += float(pol_loss.item())
            stats["value_loss"] += float(val_loss.item())
            stats["kl_div"] += float(kl_mean.item())
            stats["entropy"] += float(ent_mean.item())
            steps += 1

    for k in stats:
        stats[k] = round(stats[k] / max(1, steps), 4)
    return stats


def run_ppo_training(
    base_ckpt: str | Path,
    output_ckpt: str | Path,
    config_path: str | Path = "configs/train_policy.yaml",
    carla_host: str = "127.0.0.1",
    carla_port: int = 2000,
    towns: tuple[str, ...] = ("Town10HD",),
    num_updates: int = 12,
    rollout_steps: int = 512,
    max_ep_steps: int = 320,
    lr: float = 8e-5,
    kl_coef: float = 0.02,
    wandb_project: str | None = "fsd-carla",
    on_update_end=None,
) -> dict:
    """Train DecisionPolicy + Critic with PPO using automated CARLA infraction & progress rewards."""
    with open(config_path, "r", encoding="utf-8") as fp:
        cfg = yaml.safe_load(fp)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    blob = torch.load(base_ckpt, map_location=device, weights_only=True)
    system = PolicySystem(cfg, pretrained_backbone=False).to(device)
    system.load_state_dict(blob["model"] if "model" in blob else blob, strict=False)

    wrapper = RLPolicyWrapper(system, num_vs_tokens=int(cfg["vector_space"]["num_queries"])).to(device)
    trainable_params = (
        list(wrapper.system.policy.parameters())
        + list(wrapper.value_head.parameters())
        + [wrapper.log_std]
    )
    optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=1e-3)

    if wandb_project:
        import wandb

        wandb.init(project=wandb_project, config={"stage": "ppo_rl", "kl_coef": kl_coef, **cfg}, name="ppo-carla-live")

    win_t = int(cfg["vector_space"]["temporal_frames"])
    feat_hw = (18, 32) if cfg["backbone"]["name"] == "convnext_tiny" else (9, 16)
    pid = PurePursuitPID(**cfg["pid_controller"])
    shield = SafetyShield()

    env = CarlaClosedLoopEnv(host=carla_host, port=carla_port, town=towns[0])
    rays = compute_static_camera_rays(env.calibs, feat_hw[0], feat_hw[1]).to(device)

    out_path = Path(output_ckpt)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    best_score = -1.0
    history = []

    try:
        ep_idx = 0
        for upd in range(num_updates):
            ctx_list, rt_list, sp_list, act_list, lp_list, rew_list, done_list, val_list = (
                [], [], [], [], [], [], [], []
            )
            ep_rewards, ep_completions, ep_scores = [], [], []
            total_cols = 0
            total_reds = 0

            sample, _ = env.reset(
                route_idx=ep_idx,
                town=towns[ep_idx % len(towns)],
                num_vehicles=22,
                num_pedestrians=12,
                weather_idx=ep_idx % 4,
                max_steps=max_ep_steps,
            )
            pid.reset()
            window = [sample] * win_t
            cur_ep_rew = 0.0
            cur_cols = 0
            cur_reds = 0
            last_m = StepMetrics()

            wrapper.eval()
            for _step in range(rollout_steps):
                with torch.no_grad():
                    imgs = torch.stack(
                        [torch.from_numpy(f.rgb_6cam).permute(0, 3, 1, 2).float() / 255.0 for f in window], dim=0
                    ).unsqueeze(0).to(device)
                    rel_list = [np.eye(4, dtype=np.float32)]
                    for k in range(1, len(window)):
                        rel_list.append(relative_pose_se3(window[k - 1].ego_pose_4x4, window[k].ego_pose_4x4))
                    rel_poses = torch.from_numpy(np.stack(rel_list, axis=0)).unsqueeze(0).to(device)
                    nav_t = torch.from_numpy(rasterize_nav_map(sample.route_waypoints)).unsqueeze(0).to(device)
                    fhr_np = sample.metadata.get("front_rgb_hr") if sample.metadata else None
                    fhr = (
                        torch.from_numpy(fhr_np).permute(2, 0, 1).unsqueeze(0).float().to(device) / 255.0
                        if fhr_np is not None
                        else imgs[:, -1, 0]
                    )

                    with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
                        b, t_len, n_cam, c, h, w = imgs.shape
                        feats = wrapper.system.backbone(imgs.reshape(b * t_len, n_cam, c, h, w)).reshape(
                            b, t_len, n_cam, -1, feat_hw[0], feat_hw[1]
                        )
                        vs_tok = wrapper.system.vector_space(feats, rays, rel_poses_step=rel_poses, nav_map=nav_t)
                        perc = wrapper.system.vector_space.predict_perception(
                            vs_tok, front_cam_feats=feats[:, -1, 0], front_rgb=fhr
                        )
                        policy_ctx = torch.cat([vs_tok, perc["semantic_tokens"]], dim=1).float()

                    rt_t = torch.from_numpy(sample.route_waypoints).unsqueeze(0).float().to(device)
                    sp_t = torch.tensor([[sample.ego_speed_mps]], dtype=torch.float32, device=device)
                    act_dict, raw_act, log_prob, value = wrapper.act(policy_ctx, rt_t, sp_t, deterministic=False)

                    safe = shield.filter_controls(
                        act_dict["waypoints"],
                        act_dict["target_speed"],
                        act_dict["stop_prob"],
                        torch.sigmoid(perc["bev_semantic_logits"][0].float()).cpu().numpy(),
                        torch.softmax(perc["tl_logits"][0].float(), dim=-1).cpu().numpy(),
                        float(perc["tl_dist"][0, 0].float().cpu().item()),
                        torch.softmax(perc["sign_logits"][0].float(), dim=-1).cpu().numpy(),
                        float(perc["sign_dist"][0, 0].float().cpu().item()),
                        voxel_occ_probs=torch.sigmoid(perc["voxel_occ_logits"][0].float()).cpu().numpy(),
                    )
                    rl_tgt_spd = safe.target_speed
                    rl_stop_p = safe.stop_prob
                    if safe.reason == "CLEAR" and sample.ego_speed_mps < 1.2 and float(act_dict["waypoints"][-1, 0]) > 2.5:
                        rl_tgt_spd = max(rl_tgt_spd, 3.2)
                        rl_stop_p = min(rl_stop_p, 0.30)
                    cmd = pid.step(act_dict["waypoints"], rl_tgt_spd, sample.ego_speed_mps, stop_prob=rl_stop_p, dt=0.1)

                next_s, reward, done, info = env.step(cmd.steer, cmd.throttle, cmd.brake)
                last_m = info["metrics"]
                cur_ep_rew += reward
                if last_m.collision_type != "none":
                    cur_cols += 1
                    total_cols += 1
                if last_m.red_light_violation:
                    cur_reds += 1
                    total_reds += 1

                ctx_list.append(policy_ctx[0].detach())
                rt_list.append(rt_t[0].detach())
                sp_list.append(sp_t[0].detach())
                act_list.append(raw_act[0].detach())
                lp_list.append(log_prob[0].detach())
                rew_list.append(torch.tensor(reward, dtype=torch.float32, device=device))
                done_list.append(torch.tensor(1.0 if done else 0.0, dtype=torch.float32, device=device))
                val_list.append(value[0].detach())

                if done:
                    pen = (0.6 ** cur_cols) * (0.7 ** cur_reds)
                    ep_rewards.append(cur_ep_rew)
                    ep_completions.append(float(last_m.route_completion_pct))
                    ep_scores.append(float(last_m.route_completion_pct) * pen)
                    ep_idx += 1
                    sample, _ = env.reset(
                        route_idx=ep_idx,
                        town=towns[ep_idx % len(towns)],
                        num_vehicles=22,
                        num_pedestrians=12,
                        weather_idx=ep_idx % 4,
                        max_steps=max_ep_steps,
                    )
                    pid.reset()
                    window = [sample] * win_t
                    cur_ep_rew, cur_cols, cur_reds = 0.0, 0, 0
                else:
                    window = window[1:] + [next_s]
                    sample = next_s

            if not ep_scores:
                ep_rewards.append(cur_ep_rew)
                ep_completions.append(float(last_m.route_completion_pct))
                ep_scores.append(float(last_m.route_completion_pct) * (0.6 ** cur_cols) * (0.7 ** cur_reds))

            rew_t = torch.stack(rew_list)
            val_t = torch.stack(val_list)
            done_t = torch.stack(done_list)
            adv_t, ret_t = compute_gae(rew_t, val_t, done_t, last_value=0.0)

            wrapper.system.policy.train()
            wrapper.value_head.train()
            ppo_stats = ppo_update(
                wrapper,
                optimizer,
                torch.stack(ctx_list),
                torch.stack(rt_list),
                torch.stack(sp_list),
                torch.stack(act_list),
                torch.stack(lp_list),
                adv_t,
                ret_t,
                kl_coef=kl_coef,
            )

            mean_score = float(np.mean(ep_scores))
            row = {
                "update": upd + 1,
                "mean_ep_reward": round(float(np.mean(ep_rewards)), 2),
                "mean_route_completion_pct": round(float(np.mean(ep_completions)), 2),
                "mean_driving_score": round(mean_score, 2),
                "rollout_collisions": int(total_cols),
                "rollout_red_lights": int(total_reds),
                **ppo_stats,
            }
            history.append(row)
            print(f"[PPO Update {upd + 1}/{num_updates}] {row}", flush=True)
            if wandb_project:
                import wandb

                wandb.log({f"ppo/{k}": v for k, v in row.items()})

            if mean_score >= best_score:
                best_score = mean_score
                torch.save({"model": wrapper.system.state_dict(), "config": cfg, "ppo_metrics": row}, out_path)
            torch.save(
                {"model": wrapper.system.state_dict(), "config": cfg, "ppo_metrics": row},
                out_path.with_name("policy_rl_last.pt"),
            )
            if on_update_end is not None:
                on_update_end(upd + 1, row)
    finally:
        env.close()

    return {"output_ckpt": str(out_path), "best_driving_score": best_score, "updates": history}


def main() -> None:
    parser = argparse.ArgumentParser(description="KL-Anchored PPO RL trainer on live CARLA.")
    parser.add_argument("--base-ckpt", required=True)
    parser.add_argument("--output-ckpt", default="/checkpoints/policy/policy_rl_ppo.pt")
    parser.add_argument("--carla-host", default="127.0.0.1")
    parser.add_argument("--carla-port", type=int, default=2000)
    args = parser.parse_args()
    res = run_ppo_training(args.base_ckpt, args.output_ckpt, carla_host=args.carla_host, carla_port=args.carla_port)
    print(res)


if __name__ == "__main__":
    main()

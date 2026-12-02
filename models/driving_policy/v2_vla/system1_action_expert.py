"""System 1 Flow-Matching Action Expert (20-30 Hz, continuous 16-waypoint + direct control prediction)."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

EXPERT_PRESETS = {
    "prod_40m": {"d_model": 512, "n_layers": 8, "n_heads": 8},
    "med_12m": {"d_model": 256, "n_layers": 4, "n_heads": 8},
    "tiny": {"d_model": 128, "n_layers": 2, "n_heads": 4},
}


def _time_embed(t: torch.Tensor, dim: int) -> torch.Tensor:
    half = dim // 2
    freqs = torch.exp(
        -math.log(10000.0) * torch.arange(half, device=t.device, dtype=torch.float32) / max(1, half)
    )
    args = t.float().unsqueeze(-1) * freqs.unsqueeze(0)
    emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
    if dim % 2 == 1:
        emb = F.pad(emb, (0, 1))
    return emb.to(t.dtype)


class _ActionExpertBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.05) -> None:
        super().__init__()
        self.norm_sa = nn.LayerNorm(d_model)
        self.sa = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.norm_ca = nn.LayerNorm(d_model)
        self.ca = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.norm_mlp = nn.LayerNorm(d_model)
        self.adaln = nn.Sequential(nn.SiLU(), nn.Linear(d_model, d_model * 4))
        self.mlp = nn.Sequential(
            nn.Linear(d_model, d_model * 4),
            nn.GELU(),
            nn.Linear(d_model * 4, d_model),
        )

    def forward(self, x: torch.Tensor, cond_ctx: torch.Tensor, cond_vec: torch.Tensor) -> torch.Tensor:
        sh1, sc1, sh2, sc2 = [m.unsqueeze(1) for m in self.adaln(cond_vec).chunk(4, dim=-1)]
        nx = self.norm_sa(x) * (1.0 + sc1) + sh1
        sa_out, _ = self.sa(nx, nx, nx, need_weights=False)
        x = x + sa_out
        ca_out, _ = self.ca(self.norm_ca(x), cond_ctx, cond_ctx, need_weights=False)
        x = x + ca_out
        hm = self.norm_mlp(x) * (1.0 + sc2) + sh2
        x = x + self.mlp(hm)
        return x


class System1FlowActionExpert(nn.Module):
    """Fast Rectified-Flow Action Expert predicting 16 future waypoints + speed/stop/controls in 2-4 steps."""

    def __init__(
        self,
        preset: str = "prod_40m",
        uve_dim: int = 256,
        intent_dim: int = 256,
        num_route_points: int = 10,
        num_waypoints: int = 16,
        default_flow_steps: int = 4,
    ) -> None:
        super().__init__()
        if preset not in EXPERT_PRESETS:
            raise ValueError(f"Unknown expert preset '{preset}'")
        cfg = EXPERT_PRESETS[preset]
        d_model = cfg["d_model"]
        self.d_model = d_model
        self.num_waypoints = int(num_waypoints)
        self.default_flow_steps = int(default_flow_steps)

        self.uve_proj = nn.Linear(uve_dim, d_model)
        self.intent_proj = nn.Linear(intent_dim, d_model)
        self.route_proj = nn.Linear(2, d_model)
        self.route_pos = nn.Parameter(torch.randn(1, num_route_points, d_model) * 0.02)
        self.speed_proj = nn.Linear(1, d_model)
        self.t_mlp = nn.Sequential(nn.Linear(d_model, d_model), nn.SiLU(), nn.Linear(d_model, d_model))

        self.wp_in_proj = nn.Linear(2, d_model)
        self.wp_pos = nn.Parameter(torch.randn(1, num_waypoints, d_model) * 0.02)
        self.ctrl_in_proj = nn.Linear(3, d_model)  # noisy [steer, throttle, brake]
        self.aux_queries = nn.Parameter(torch.randn(1, 2, d_model) * 0.02)  # [speed, stop]

        self.blocks = nn.ModuleList(
            [_ActionExpertBlock(d_model, cfg["n_heads"]) for _ in range(cfg["n_layers"])]
        )
        self.norm_out = nn.LayerNorm(d_model)
        self.wp_vel_head = nn.Linear(d_model, 2)
        self.ctrl_vel_head = nn.Linear(d_model, 3)
        self.speed_head = nn.Linear(d_model, 1)
        self.stop_head = nn.Linear(d_model, 1)

    def _build_ctx(
        self,
        uve_tokens: torch.Tensor,
        intent_latents: torch.Tensor,
        route_waypoints: torch.Tensor,
        ego_speed: torch.Tensor,
        t: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        r_tok = self.route_proj(route_waypoints / 50.0) + self.route_pos[:, : route_waypoints.shape[1]]
        s_tok = self.speed_proj(ego_speed.view(-1, 1) / 30.0)
        cond_ctx = torch.cat(
            [self.intent_proj(intent_latents), self.uve_proj(uve_tokens), r_tok, s_tok.unsqueeze(1)],
            dim=1,
        )
        cond_vec = self.t_mlp(_time_embed(t, self.d_model)) + s_tok + r_tok.mean(dim=1)
        return cond_ctx, cond_vec

    def predict_velocity(
        self,
        z_wp: torch.Tensor,
        z_ctrl: torch.Tensor,
        t: torch.Tensor,
        uve_tokens: torch.Tensor,
        intent_latents: torch.Tensor,
        route_waypoints: torch.Tensor,
        ego_speed: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        b = z_wp.shape[0]
        cond_ctx, cond_vec = self._build_ctx(uve_tokens, intent_latents, route_waypoints, ego_speed, t)
        wp_tok = self.wp_in_proj(z_wp) + self.wp_pos
        ctrl_tok = self.ctrl_in_proj(z_ctrl).unsqueeze(1)
        aux_tok = self.aux_queries.expand(b, -1, -1)
        x = torch.cat([wp_tok, ctrl_tok, aux_tok], dim=1)
        for blk in self.blocks:
            x = blk(x, cond_ctx, cond_vec)
        x = self.norm_out(x)
        v_wp = self.wp_vel_head(x[:, : self.num_waypoints])
        v_ctrl = self.ctrl_vel_head(x[:, self.num_waypoints])
        tgt_speed = F.softplus(self.speed_head(x[:, -2]))
        stop_logit = self.stop_head(x[:, -1])
        return v_wp, v_ctrl, tgt_speed, stop_logit

    def compute_loss(
        self,
        gt_waypoints: torch.Tensor,
        gt_controls: torch.Tensor,
        gt_speed: torch.Tensor,
        gt_stop: torch.Tensor,
        uve_tokens: torch.Tensor,
        intent_latents: torch.Tensor,
        route_waypoints: torch.Tensor,
        ego_speed: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        b = gt_waypoints.shape[0]
        device = gt_waypoints.device
        wp_scale = 25.0
        x1_wp = gt_waypoints / wp_scale
        x1_ctrl = gt_controls
        x0_wp = torch.randn_like(x1_wp)
        x0_ctrl = torch.randn_like(x1_ctrl)

        t = torch.rand(b, device=device, dtype=gt_waypoints.dtype)
        t_w = t.view(b, 1, 1)
        t_c = t.view(b, 1)
        z_wp = (1.0 - t_w) * x0_wp + t_w * x1_wp
        z_ctrl = (1.0 - t_c) * x0_ctrl + t_c * x1_ctrl

        v_wp, v_ctrl, pred_spd, pred_stop = self.predict_velocity(
            z_wp, z_ctrl, t, uve_tokens, intent_latents, route_waypoints, ego_speed
        )
        flow_wp_l = F.mse_loss(v_wp, x1_wp - x0_wp)
        flow_ctrl_l = F.mse_loss(v_ctrl, x1_ctrl - x0_ctrl)
        spd_l = F.smooth_l1_loss(pred_spd.view(-1), gt_speed.view(-1))
        stop_l = F.binary_cross_entropy_with_logits(pred_stop.view(-1), gt_stop.view(-1))
        loss = flow_wp_l + 0.5 * flow_ctrl_l + 0.35 * spd_l + 0.4 * stop_l
        return loss, {
            "flow_wp": float(flow_wp_l.item()),
            "flow_ctrl": float(flow_ctrl_l.item()),
            "spd_l1": float(spd_l.item()),
            "stop_bce": float(stop_l.item()),
        }

    @torch.no_grad()
    def sample_actions(
        self,
        uve_tokens: torch.Tensor,
        intent_latents: torch.Tensor,
        route_waypoints: torch.Tensor,
        ego_speed: torch.Tensor,
        num_steps: int | None = None,
    ) -> dict[str, torch.Tensor]:
        steps = max(1, int(num_steps or self.default_flow_steps))
        b = uve_tokens.shape[0]
        device = uve_tokens.device
        dtype = uve_tokens.dtype
        z_wp = torch.randn(b, self.num_waypoints, 2, device=device, dtype=dtype) * 0.25
        z_ctrl = torch.randn(b, 3, device=device, dtype=dtype) * 0.25
        dt = 1.0 / steps

        tgt_speed = torch.zeros(b, 1, device=device, dtype=dtype)
        stop_logit = torch.zeros(b, 1, device=device, dtype=dtype)
        for s in range(steps):
            t = torch.full((b,), s * dt, device=device, dtype=dtype)
            v_wp, v_ctrl, tgt_speed, stop_logit = self.predict_velocity(
                z_wp, z_ctrl, t, uve_tokens, intent_latents, route_waypoints, ego_speed
            )
            z_wp = z_wp + dt * v_wp
            z_ctrl = z_ctrl + dt * v_ctrl

        wps = z_wp * 25.0
        steer = z_ctrl[:, 0].clamp(-1.0, 1.0)
        throttle = z_ctrl[:, 1].clamp(0.0, 1.0)
        brake = z_ctrl[:, 2].clamp(0.0, 1.0)
        return {
            "waypoints": wps,
            "target_speed": tgt_speed,
            "stop_logit": stop_logit,
            "steer": steer,
            "throttle": throttle,
            "brake": brake,
        }

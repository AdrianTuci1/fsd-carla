"""System 1 Flow-Matching Action Expert (20-30 Hz, 16-waypoint + control prediction + UVE Saliency XAI)."""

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

    def forward(
        self,
        x: torch.Tensor,
        cond_ctx: torch.Tensor,
        cond_vec: torch.Tensor,
        return_attn: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        sh1, sc1, sh2, sc2 = [m.unsqueeze(1) for m in self.adaln(cond_vec).chunk(4, dim=-1)]
        nx = self.norm_sa(x) * (1.0 + sc1) + sh1
        sa_out, _ = self.sa(nx, nx, nx, need_weights=False)
        x = x + sa_out
        ca_out, ca_w = self.ca(
            self.norm_ca(x), cond_ctx, cond_ctx, need_weights=return_attn, average_attn_weights=True
        )
        x = x + ca_out
        hm = self.norm_mlp(x) * (1.0 + sc2) + sh2
        x = x + self.mlp(hm)
        return x, ca_w


class System1FlowActionExpert(nn.Module):
    """Fast Rectified-Flow Action Expert predicting 16 future waypoints + speed/stop/controls + UVE saliency."""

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
        self.bev_proj = nn.Linear(uve_dim, d_model)
        self.bev_pos = nn.Parameter(torch.randn(1, 64, d_model) * 0.02)
        self.bev_gate = nn.Parameter(torch.zeros(1))
        self.intent_proj = nn.Linear(intent_dim, d_model)
        self.route_proj = nn.Linear(2, d_model)
        self.route_pos = nn.Parameter(torch.randn(1, num_route_points, d_model) * 0.02)
        self.speed_proj = nn.Linear(1, d_model)
        self.t_mlp = nn.Sequential(nn.Linear(d_model, d_model), nn.SiLU(), nn.Linear(d_model, d_model))

        self.wp_in_proj = nn.Linear(2, d_model)
        self.wp_pos = nn.Parameter(torch.randn(1, num_waypoints, d_model) * 0.02)
        self.ctrl_in_proj = nn.Linear(3, d_model)
        self.aux_queries = nn.Parameter(torch.randn(1, 2, d_model) * 0.02)

        self.blocks = nn.ModuleList(
            [_ActionExpertBlock(d_model, cfg["n_heads"]) for _ in range(cfg["n_layers"])]
        )
        self.norm_out = nn.LayerNorm(d_model)
        self.wp_vel_head = nn.Linear(d_model, 2)
        self.ctrl_vel_head = nn.Linear(d_model, 3)
        self.speed_head = nn.Linear(d_model, 1)
        self.stop_head = nn.Linear(d_model, 1)

        # Anisotropic lane-centering weights: emphasize near/mid waypoints (0-15m) and lateral (y) accuracy
        wp_w = torch.ones(1, num_waypoints, 2, dtype=torch.float32)
        wp_w[:, : max(1, num_waypoints // 2), :] = 1.5
        wp_w[:, :, 1] *= 2.5
        self.register_buffer("_wp_dir_weight", wp_w, persistent=False)

    def _build_ctx(
        self,
        uve_tokens: torch.Tensor,
        intent_latents: torch.Tensor,
        route_waypoints: torch.Tensor,
        ego_speed: torch.Tensor,
        t: torch.Tensor,
        bev_tokens: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, int, int]:
        r_tok = self.route_proj(route_waypoints / 50.0) + self.route_pos[:, : route_waypoints.shape[1]]
        s_tok = self.speed_proj(ego_speed.view(-1, 1) / 30.0)
        intent_len = intent_latents.shape[1]
        uve_len = uve_tokens.shape[1]
        ctx_parts = [self.intent_proj(intent_latents), self.uve_proj(uve_tokens)]
        if bev_tokens is not None:
            nb = min(bev_tokens.shape[1], self.bev_pos.shape[1])
            b_tok = (self.bev_proj(bev_tokens[:, :nb]) + self.bev_pos[:, :nb]) * torch.tanh(self.bev_gate)
            ctx_parts.append(b_tok)
        ctx_parts.extend([r_tok, s_tok.unsqueeze(1)])
        cond_ctx = torch.cat(ctx_parts, dim=1)
        cond_vec = self.t_mlp(_time_embed(t, self.d_model)) + s_tok + r_tok.mean(dim=1)
        return cond_ctx, cond_vec, intent_len, uve_len

    def predict_velocity(
        self,
        z_wp: torch.Tensor,
        z_ctrl: torch.Tensor,
        t: torch.Tensor,
        uve_tokens: torch.Tensor,
        intent_latents: torch.Tensor,
        route_waypoints: torch.Tensor,
        ego_speed: torch.Tensor,
        return_attn: bool = False,
        bev_tokens: torch.Tensor | None = None,
    ):
        b = z_wp.shape[0]
        cond_ctx, cond_vec, intent_len, uve_len = self._build_ctx(
            uve_tokens, intent_latents, route_waypoints, ego_speed, t, bev_tokens=bev_tokens
        )
        wp_tok = self.wp_in_proj(z_wp) + self.wp_pos
        ctrl_tok = self.ctrl_in_proj(z_ctrl).unsqueeze(1)
        aux_tok = self.aux_queries.expand(b, -1, -1)
        x = torch.cat([wp_tok, ctrl_tok, aux_tok], dim=1)
        last_attn = None
        for bi, blk in enumerate(self.blocks):
            want = return_attn and (bi == len(self.blocks) - 1)
            x, ca_w = blk(x, cond_ctx, cond_vec, return_attn=want)
            if ca_w is not None:
                last_attn = ca_w
        x = self.norm_out(x)
        v_wp = self.wp_vel_head(x[:, : self.num_waypoints])
        v_ctrl = self.ctrl_vel_head(x[:, self.num_waypoints])
        tgt_speed = F.softplus(self.speed_head(x[:, -2]))
        stop_logit = self.stop_head(x[:, -1])
        if return_attn:
            cam_sal = (
                last_attn[:, :, intent_len : intent_len + uve_len].mean(dim=1)
                if last_attn is not None
                else torch.zeros((b, uve_len), device=z_wp.device, dtype=z_wp.dtype)
            )
            return v_wp, v_ctrl, tgt_speed, stop_logit, cam_sal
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
        bev_tokens: torch.Tensor | None = None,
        gt_bev_sem: torch.Tensor | None = None,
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
            z_wp,
            z_ctrl,
            t,
            uve_tokens,
            intent_latents,
            route_waypoints,
            ego_speed,
            bev_tokens=bev_tokens,
        )
        flow_wp_l = F.mse_loss(v_wp, x1_wp - x0_wp)
        flow_ctrl_l = F.mse_loss(v_ctrl, x1_ctrl - x0_ctrl)
        spd_l = F.smooth_l1_loss(pred_spd.view(-1), gt_speed.view(-1))
        stop_l = F.binary_cross_entropy_with_logits(pred_stop.view(-1), gt_stop.view(-1))

        # Clean-endpoint directional & lane-centering losses (weighted by t so low-noise steps dominate)
        pred_wp = (z_wp + (1.0 - t_w) * v_wp) * wp_scale
        pred_ctrl = z_ctrl + (1.0 - t_c) * v_ctrl
        dir_w = self._wp_dir_weight.to(device=device, dtype=gt_waypoints.dtype)
        lat_wp_l = (F.smooth_l1_loss(pred_wp / wp_scale, x1_wp, reduction="none") * dir_w * t_w).mean()

        d_pred = pred_wp[:, 1:] - pred_wp[:, :-1]
        d_gt = gt_waypoints[:, 1:] - gt_waypoints[:, :-1]
        gt_seg_len = d_gt.norm(dim=-1)
        moving_mask = (gt_seg_len > 0.15).to(gt_waypoints.dtype)
        cos_sim = F.cosine_similarity(d_pred, d_gt, dim=-1).clamp(-1.0, 1.0)
        head_l = (((1.0 - cos_sim) * moving_mask) * t_c).sum() / moving_mask.sum().clamp_min(1.0)

        steer_l = (F.smooth_l1_loss(pred_ctrl[:, 0], gt_controls[:, 0], reduction="none") * t).mean()

        bev_guard_l = torch.zeros((), device=device, dtype=gt_waypoints.dtype)
        if gt_bev_sem is not None and gt_bev_sem.shape[1] >= 7:
            # Sample GT solid_lane (ch 6) and off-road (1 - drivable ch 3) along predicted waypoints
            gx = 2.0 * (24.0 - pred_wp[..., 1].clamp(-23.5, 23.5)) / 48.0 - 1.0
            gy = 2.0 * (48.0 - pred_wp[..., 0].clamp(-15.5, 47.5)) / 64.0 - 1.0
            grid = torch.stack([gx, gy], dim=-1).unsqueeze(2).float()
            bev_f = gt_bev_sem[:, [3, 6]].float()
            sampled = F.grid_sample(bev_f, grid, mode="bilinear", padding_mode="border", align_corners=False).squeeze(-1)
            off_road = (1.0 - sampled[:, 0]).clamp(0.0, 1.0)
            on_solid = sampled[:, 1].clamp(0.0, 1.0)
            valid_t = (t > 0.25).float().unsqueeze(1)
            bev_guard_l = ((0.65 * on_solid + 0.35 * off_road) * valid_t).mean().to(gt_waypoints.dtype)

        loss = (
            flow_wp_l
            + 0.5 * flow_ctrl_l
            + 0.35 * spd_l
            + 0.4 * stop_l
            + 0.75 * lat_wp_l
            + 0.35 * head_l
            + 0.45 * steer_l
            + 0.25 * bev_guard_l
        )
        return loss, {
            "flow_wp": float(flow_wp_l.item()),
            "flow_ctrl": float(flow_ctrl_l.item()),
            "spd_l1": float(spd_l.item()),
            "stop_bce": float(stop_l.item()),
            "lat_wp": float(lat_wp_l.item()),
            "head_cos": float(head_l.item()),
            "steer_l1": float(steer_l.item()),
            "bev_guard": float(bev_guard_l.item()),
        }

    @torch.no_grad()
    def sample_actions(
        self,
        uve_tokens: torch.Tensor,
        intent_latents: torch.Tensor,
        route_waypoints: torch.Tensor,
        ego_speed: torch.Tensor,
        num_steps: int | None = None,
        deterministic: bool = True,
        return_attn: bool = False,
        bev_tokens: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        steps = max(1, int(num_steps or self.default_flow_steps))
        b = uve_tokens.shape[0]
        device = uve_tokens.device
        dtype = uve_tokens.dtype
        if deterministic:
            z_wp = torch.zeros(b, self.num_waypoints, 2, device=device, dtype=dtype)
            z_ctrl = torch.zeros(b, 3, device=device, dtype=dtype)
        else:
            z_wp = torch.randn(b, self.num_waypoints, 2, device=device, dtype=dtype) * 0.25
            z_ctrl = torch.randn(b, 3, device=device, dtype=dtype) * 0.25
        dt = 1.0 / steps

        tgt_speed = torch.zeros(b, 1, device=device, dtype=dtype)
        stop_logit = torch.zeros(b, 1, device=device, dtype=dtype)
        cam_sal: torch.Tensor | None = None
        for s in range(steps):
            t = torch.full((b,), s * dt, device=device, dtype=dtype)
            want_attn = return_attn and (s == steps - 1)
            res = self.predict_velocity(
                z_wp,
                z_ctrl,
                t,
                uve_tokens,
                intent_latents,
                route_waypoints,
                ego_speed,
                return_attn=want_attn,
                bev_tokens=bev_tokens,
            )
            if want_attn:
                v_wp, v_ctrl, tgt_speed, stop_logit, cam_sal = res
            else:
                v_wp, v_ctrl, tgt_speed, stop_logit = res
            z_wp = z_wp + dt * v_wp
            z_ctrl = z_ctrl + dt * v_ctrl

        wps = z_wp * 25.0
        steer = z_ctrl[:, 0].clamp(-1.0, 1.0)
        throttle = z_ctrl[:, 1].clamp(0.0, 1.0)
        brake = z_ctrl[:, 2].clamp(0.0, 1.0)
        out = {
            "waypoints": wps,
            "target_speed": tgt_speed,
            "stop_logit": stop_logit,
            "steer": steer,
            "throttle": throttle,
            "brake": brake,
        }
        if cam_sal is not None:
            out["cam_saliency"] = cam_sal
        return out

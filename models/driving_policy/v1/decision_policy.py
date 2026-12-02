"""Module 2: Decision Policy (~3-5M params) predicting ego waypoints, target_speed, stop & BEV XAI weights."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class _PolicyCrossBlock(nn.Module):
    """Cross-attention + FiLM-conditioned FFN block for trajectory planning."""

    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.norm_sa = nn.LayerNorm(d_model)
        self.self_attn = nn.MultiheadAttention(
            d_model, n_heads, dropout=dropout, batch_first=True
        )
        self.norm_ca = nn.LayerNorm(d_model)
        self.cross_attn = nn.MultiheadAttention(
            d_model, n_heads, dropout=dropout, batch_first=True
        )
        self.norm_ffn = nn.LayerNorm(d_model)
        self.film = nn.Linear(d_model, d_model * 2)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 4, d_model),
            nn.Dropout(dropout),
        )

    def forward(
        self,
        x: torch.Tensor,
        context: torch.Tensor,
        cond_vec: torch.Tensor,
        return_attn: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        nx = self.norm_sa(x)
        sa, _ = self.self_attn(nx, nx, nx, need_weights=False)
        x = x + sa

        ca, ca_w = self.cross_attn(
            self.norm_ca(x), context, context, need_weights=return_attn, average_attn_weights=True
        )
        x = x + ca

        gamma, beta = self.film(cond_vec).chunk(2, dim=-1)
        h = self.norm_ffn(x) * (1.0 + gamma.unsqueeze(1)) + beta.unsqueeze(1)
        out = x + self.ffn(h)
        if return_attn:
            return out, ca_w
        return out


def _timestep_sinusoid(t: torch.Tensor, dim: int) -> torch.Tensor:
    half = dim // 2
    freqs = torch.exp(
        -math.log(10000.0) * torch.arange(half, device=t.device, dtype=torch.float32) / max(1, half)
    )
    args = t.float().unsqueeze(-1) * freqs.unsqueeze(0)
    emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
    if dim % 2 == 1:
        emb = F.pad(emb, (0, 1))
    return emb.to(t.dtype)


class DecisionPolicy(nn.Module):
    """Spatio-Temporal Transformer or Conditional Flow Matching Trajectory Planner (~4.5M params)."""

    def __init__(
        self,
        d_model: int = 256,
        n_layers: int = 4,
        n_heads: int = 8,
        dropout: float = 0.1,
        num_route_points: int = 10,
        num_waypoints: int = 8,
        mode: str = "transformer",
        flow_steps: int = 4,
    ) -> None:
        super().__init__()
        if mode not in ("transformer", "flow"):
            raise ValueError(f"Unsupported policy mode: {mode}")
        self.d_model = d_model
        self.num_route_points = num_route_points
        self.num_waypoints = num_waypoints
        self.mode = mode
        self.flow_steps = flow_steps

        self.route_encoder = nn.Sequential(
            nn.Linear(2, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, d_model),
        )
        self.route_pos = nn.Parameter(torch.randn(1, num_route_points, d_model) * 0.02)
        self.speed_encoder = nn.Sequential(
            nn.Linear(1, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, d_model),
        )
        self.cond_proj = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )

        self.wp_queries = nn.Parameter(torch.randn(1, num_waypoints, d_model) * 0.02)
        self.speed_query = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)

        if mode == "flow":
            self.noisy_wp_proj = nn.Linear(2, d_model)
            self.time_mlp = nn.Sequential(
                nn.Linear(d_model, d_model),
                nn.GELU(),
                nn.Linear(d_model, d_model),
            )

        self.blocks = nn.ModuleList(
            [_PolicyCrossBlock(d_model=d_model, n_heads=n_heads, dropout=dropout) for _ in range(n_layers)]
        )
        self.norm_out = nn.LayerNorm(d_model)
        self.wp_head = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, 2),
        )
        self.speed_head = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, 1),
        )
        self.stop_head = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, 1),
        )

    def _build_conditioning(
        self,
        vector_tokens: torch.Tensor,
        route_waypoints: torch.Tensor,
        ego_speed: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        route_tok = self.route_encoder(route_waypoints / 50.0) + self.route_pos[:, : route_waypoints.shape[1]]
        speed_in = ego_speed.view(-1, 1) / 30.0
        speed_tok = self.speed_encoder(speed_in)
        cond_vec = self.cond_proj(torch.cat([route_tok.mean(dim=1), speed_tok], dim=-1))
        context = torch.cat([vector_tokens, route_tok, speed_tok.unsqueeze(1)], dim=1)
        return context, cond_vec

    def _run_decoder(
        self,
        wp_tokens: torch.Tensor,
        context: torch.Tensor,
        cond_vec: torch.Tensor,
        return_attn: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        b = context.shape[0]
        tokens = torch.cat([wp_tokens, self.speed_query.expand(b, -1, -1)], dim=1)
        last_attn = None
        for idx, blk in enumerate(self.blocks):
            want_attn = return_attn and (idx == len(self.blocks) - 1)
            out = blk(tokens, context, cond_vec, return_attn=want_attn)
            if want_attn:
                tokens, last_attn = out
            else:
                tokens = out
        tokens = self.norm_out(tokens)
        wp_out = self.wp_head(tokens[:, : self.num_waypoints])
        spd_tok = tokens[:, self.num_waypoints]
        target_speed = F.softplus(self.speed_head(spd_tok))
        stop_logit = self.stop_head(spd_tok)
        if return_attn:
            return wp_out, target_speed, stop_logit, last_attn
        return wp_out, target_speed, stop_logit

    def forward(
        self,
        vector_tokens: torch.Tensor,
        route_waypoints: torch.Tensor,
        ego_speed: torch.Tensor,
        num_vs_tokens: int | None = None,
        return_attn: bool = False,
    ) -> dict[str, torch.Tensor]:
        """Predict future waypoints [B, 8, 2], target_speed [B, 1], stop_logit [B, 1], and optional BEV XAI weights."""
        b = vector_tokens.shape[0]
        q_slice = num_vs_tokens or vector_tokens.shape[1]
        context, cond_vec = self._build_conditioning(vector_tokens, route_waypoints, ego_speed)

        if self.mode == "transformer":
            wp_q = self.wp_queries.expand(b, -1, -1)
            dec = self._run_decoder(wp_q, context, cond_vec, return_attn=return_attn)
            if return_attn:
                waypoints, target_speed, stop_logit, ca_w = dec
                # Average query importance over Vector Space tokens: [B, Q]
                vs_attn = ca_w[:, :, :q_slice].mean(dim=1)
                return {
                    "waypoints": waypoints,
                    "target_speed": target_speed,
                    "stop_logit": stop_logit,
                    "policy_query_attn": vs_attn,
                }
            waypoints, target_speed, stop_logit = dec
            return {
                "waypoints": waypoints,
                "target_speed": target_speed,
                "stop_logit": stop_logit,
            }

        w = torch.zeros(b, self.num_waypoints, 2, device=vector_tokens.device, dtype=vector_tokens.dtype)
        dt = 1.0 / self.flow_steps
        target_speed = torch.zeros(b, 1, device=vector_tokens.device, dtype=vector_tokens.dtype)
        stop_logit = torch.zeros(b, 1, device=vector_tokens.device, dtype=vector_tokens.dtype)
        vs_attn = None

        for step in range(self.flow_steps):
            t_val = torch.full((b,), step * dt, device=vector_tokens.device, dtype=vector_tokens.dtype)
            t_emb = self.time_mlp(_timestep_sinusoid(t_val, self.d_model))
            wp_q = self.wp_queries.expand(b, -1, -1) + self.noisy_wp_proj(w / 25.0)
            want_attn = return_attn and (step == self.flow_steps - 1)
            dec = self._run_decoder(wp_q, context, cond_vec + t_emb, return_attn=want_attn)
            if want_attn:
                vel, target_speed, stop_logit, ca_w = dec
                vs_attn = ca_w[:, :, :q_slice].mean(dim=1)
            else:
                vel, target_speed, stop_logit = dec
            w = w + dt * vel

        out = {
            "waypoints": w,
            "target_speed": target_speed,
            "stop_logit": stop_logit,
        }
        if return_attn and vs_attn is not None:
            out["policy_query_attn"] = vs_attn
        return out

    def compute_loss(
        self,
        vector_tokens: torch.Tensor,
        route_waypoints: torch.Tensor,
        ego_speed: torch.Tensor,
        gt_waypoints: torch.Tensor,
        gt_target_speed: torch.Tensor,
        gt_stop: torch.Tensor,
        weights: dict[str, float] | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        w_cfg = weights or {
            "waypoint_smooth_l1": 1.0,
            "speed_smooth_l1": 0.5,
            "stop_bce": 0.5,
            "kinematic_smoothness": 0.1,
        }
        b = vector_tokens.shape[0]
        context, cond_vec = self._build_conditioning(vector_tokens, route_waypoints, ego_speed)

        if self.mode == "transformer":
            wp_q = self.wp_queries.expand(b, -1, -1)
            pred_wp, pred_speed, pred_stop = self._run_decoder(wp_q, context, cond_vec)
            wp_loss = (
                F.smooth_l1_loss(pred_wp[..., 0], gt_waypoints[..., 0], beta=0.5)
                + 2.5 * F.smooth_l1_loss(pred_wp[..., 1], gt_waypoints[..., 1], beta=0.5)
            )
            accel = pred_wp[:, 2:, :] - 2.0 * pred_wp[:, 1:-1, :] + pred_wp[:, :-2, :]
            smooth_loss = (accel ** 2).mean()
        else:
            t = torch.rand((b,), device=vector_tokens.device, dtype=vector_tokens.dtype)
            x0 = torch.randn_like(gt_waypoints) * 0.5
            x_t = (1.0 - t.view(b, 1, 1)) * x0 + t.view(b, 1, 1) * gt_waypoints
            target_vel = gt_waypoints - x0
            t_emb = self.time_mlp(_timestep_sinusoid(t, self.d_model))
            wp_q = self.wp_queries.expand(b, -1, -1) + self.noisy_wp_proj(x_t / 25.0)
            pred_vel, pred_speed, pred_stop = self._run_decoder(wp_q, context, cond_vec + t_emb)
            wp_loss = F.smooth_l1_loss(pred_vel, target_vel, beta=0.5)
            smooth_loss = torch.zeros((), device=vector_tokens.device, dtype=vector_tokens.dtype)

        speed_loss = F.smooth_l1_loss(pred_speed, gt_target_speed.view(b, 1), beta=0.5)
        stop_loss = F.binary_cross_entropy_with_logits(pred_stop, gt_stop.view(b, 1).to(pred_stop.dtype))

        total = (
            w_cfg.get("waypoint_smooth_l1", 1.0) * wp_loss
            + w_cfg.get("speed_smooth_l1", 0.5) * speed_loss
            + w_cfg.get("stop_bce", 0.5) * stop_loss
            + w_cfg.get("kinematic_smoothness", 0.1) * smooth_loss
        )
        metrics = {
            "loss_total": total.detach(),
            "loss_wp": wp_loss.detach(),
            "loss_speed": speed_loss.detach(),
            "loss_stop": stop_loss.detach(),
        }
        return total, metrics

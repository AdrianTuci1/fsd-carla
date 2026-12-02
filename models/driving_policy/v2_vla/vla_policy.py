"""Driving Policy V2: Dual-System VLA with Shared Universal Vision Encoder (FSD v15 Architecture)."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.common.uve_backbone import UniversalVisionEncoder
from models.driving_policy.v2_vla.system1_action_expert import System1FlowActionExpert
from models.driving_policy.v2_vla.system2_vlm import System2ReasoningVLM


class DualSystemVLAPolicy(nn.Module):
    """Unified FSD-v15 Driving Policy: Shared UVE -> System 2 VLM (5-10 Hz) -> System 1 Flow Expert (20-30 Hz)."""

    def __init__(
        self,
        backbone_name: str = "convnext_tiny",
        uve_dim: int = 256,
        vlm_model_id: str = "HuggingFaceTB/SmolVLM2-2.2B-Instruct",
        expert_preset: str = "prod_40m",
        num_cams: int = 6,
        num_intent_tokens: int = 16,
        num_waypoints: int = 16,
        pretrained_backbone: bool = True,
        stub_vlm: bool = False,
        pool_hw: tuple[int, int] = (4, 6),
    ) -> None:
        super().__init__()
        self.uve_dim = int(uve_dim)
        self.num_cams = int(num_cams)
        self.pool_hw = (int(pool_hw[0]), int(pool_hw[1]))

        self.uve = UniversalVisionEncoder(
            name=backbone_name,
            out_dim=uve_dim,
            pretrained=pretrained_backbone,
            freeze_backbone=False,
            unfreeze_last_n_blocks=2,
            fpn_stride=16,
        )
        self.ray_proj = nn.Linear(6, uve_dim)
        self.cam_emb = nn.Parameter(torch.randn(1, num_cams, 1, uve_dim) * 0.02)

        self.system2 = System2ReasoningVLM(
            model_id=vlm_model_id,
            uve_dim=uve_dim,
            d_out=uve_dim,
            num_intent_tokens=num_intent_tokens,
            stub=stub_vlm,
        )
        self.system1 = System1FlowActionExpert(
            preset=expert_preset,
            uve_dim=uve_dim,
            intent_dim=uve_dim,
            num_waypoints=num_waypoints,
        )
        self._cached_intent: torch.Tensor | None = None

    def reset_temporal(self) -> None:
        self._cached_intent = None

    def extract_uve_tokens(
        self,
        rgb_6cam: torch.Tensor,
        cam_rays: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Run Shared UVE once and return compact multi-cam + 3D-ray tokens [B, N_vis, uve_dim].

        Downstream Reality View V2 forks this tensor directly without re-running the vision backbone.
        """
        feats = self.uve(rgb_6cam)  # [B, N_cam, D, Hf, Wf]
        b, n_cam, d, _, _ = feats.shape
        ph, pw = self.pool_hw
        pooled = F.adaptive_avg_pool2d(feats.reshape(b * n_cam, d, feats.shape[-2], feats.shape[-1]), (ph, pw))
        tok = pooled.flatten(2).transpose(1, 2).reshape(b, n_cam, ph * pw, d)
        if cam_rays is not None:
            r = cam_rays.permute(0, 3, 1, 2) if cam_rays.dim() == 4 else cam_rays
            r_p = F.adaptive_avg_pool2d(r, (ph, pw)).flatten(2).transpose(1, 2)  # [N_cam, ph*pw, 6]
            tok = tok + self.ray_proj(r_p).unsqueeze(0)
        tok = tok + self.cam_emb[:, :n_cam]
        return tok.reshape(b, n_cam * ph * pw, d)

    def compute_loss(
        self,
        rgb_6cam: torch.Tensor,
        gt_waypoints: torch.Tensor,
        gt_controls: torch.Tensor,
        gt_speed: torch.Tensor,
        gt_stop: torch.Tensor,
        route_waypoints: torch.Tensor,
        ego_speed: torch.Tensor,
        cam_rays: torch.Tensor | None = None,
        nav_command_ids: torch.Tensor | None = None,
        gt_risk: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        uve_tok = self.extract_uve_tokens(rgb_6cam, cam_rays=cam_rays)
        s2_out = self.system2(uve_tok, nav_command_ids=nav_command_ids)
        s1_loss, s1_stats = self.system1.compute_loss(
            gt_waypoints=gt_waypoints,
            gt_controls=gt_controls,
            gt_speed=gt_speed,
            gt_stop=gt_stop,
            uve_tokens=uve_tok,
            intent_latents=s2_out["intent_latents"],
            route_waypoints=route_waypoints,
            ego_speed=ego_speed,
        )
        risk_loss = torch.zeros((), device=rgb_6cam.device, dtype=s1_loss.dtype)
        if gt_risk is not None:
            risk_loss = F.binary_cross_entropy_with_logits(
                s2_out["scene_risk_logits"], gt_risk.to(s2_out["scene_risk_logits"].dtype)
            )
        total = s1_loss + 0.25 * risk_loss
        return total, {"total": float(total.item()), "risk": float(risk_loss.item()), **s1_stats}

    @torch.no_grad()
    def step(
        self,
        rgb_6cam: torch.Tensor,
        route_waypoints: torch.Tensor,
        ego_speed: torch.Tensor,
        cam_rays: torch.Tensor | None = None,
        nav_command_ids: torch.Tensor | None = None,
        step_idx: int = 0,
        s2_period: int = 3,
        num_flow_steps: int = 2,
    ) -> dict[str, torch.Tensor]:
        """Decoupled Dual-System real-time tick: refreshes System 2 every `s2_period` ticks; emits `uve_tokens`."""
        uve_tok = self.extract_uve_tokens(rgb_6cam, cam_rays=cam_rays)
        if self._cached_intent is None or (step_idx % max(1, s2_period) == 0):
            s2_out = self.system2(uve_tok, nav_command_ids=nav_command_ids)
            self._cached_intent = s2_out["intent_latents"].detach()
        actions = self.system1.sample_actions(
            uve_tokens=uve_tok,
            intent_latents=self._cached_intent,
            route_waypoints=route_waypoints,
            ego_speed=ego_speed,
            num_steps=num_flow_steps,
        )
        actions["uve_tokens"] = uve_tok
        actions["intent_latents"] = self._cached_intent
        return actions

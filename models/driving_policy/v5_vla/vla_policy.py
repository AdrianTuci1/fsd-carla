"""Driving Policy V5: Dual-System VLA + Native Scene Grounding on Shared UVE (FSD v15 Architecture)."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.common.uve_backbone import UniversalVisionEncoder
from models.driving_policy.v5_vla.scene_grounding import V5SceneGroundingHead
from models.driving_policy.v5_vla.system1_action_expert import System1FlowActionExpert
from models.driving_policy.v5_vla.system2_vlm import System2ReasoningVLM


class DualSystemVLAPolicy(nn.Module):
    """Unified FSD-v15 Driving Policy V5: Shared UVE -> Scene Grounding + System 2 VLM + System 1 Flow Expert."""

    def __init__(
        self,
        backbone_name: str = "convnext_tiny",
        uve_dim: int = 256,
        vlm_model_id: str = "Qwen/Qwen2.5-3B-Instruct",
        expert_preset: str = "prod_40m",
        num_cams: int = 6,
        num_intent_tokens: int = 16,
        num_waypoints: int = 16,
        pretrained_backbone: bool = True,
        stub_vlm: bool = False,
        pool_hw: tuple[int, int] = (4, 6),
        enable_scene_grounding: bool = True,
        system2_mode: str = "vlm",
        compact_dim: int = 384,
        compact_layers: int = 8,
        compact_heads: int = 8,
        grounding_bev_grid: int = 16,
        grounding_pool_hw: tuple[int, int] | None = None,
        fpn_stride: int = 16,
        enable_lss: bool = False,
    ) -> None:
        super().__init__()
        self.uve_dim = int(uve_dim)
        self.num_cams = int(num_cams)
        self.pool_hw = (int(pool_hw[0]), int(pool_hw[1]))
        self.grounding_pool_hw = (
            (int(grounding_pool_hw[0]), int(grounding_pool_hw[1]))
            if grounding_pool_hw is not None
            else None
        )
        self.enable_scene_grounding = bool(enable_scene_grounding)
        self.system2_mode = "stub" if stub_vlm else str(system2_mode).lower()

        self.uve = UniversalVisionEncoder(
            name=backbone_name,
            out_dim=uve_dim,
            pretrained=pretrained_backbone,
            freeze_backbone=False,
            unfreeze_last_n_blocks=2,
            fpn_stride=int(fpn_stride),
        )
        self.ray_proj = nn.Linear(6, uve_dim)
        self.cam_emb = nn.Parameter(torch.randn(1, num_cams, 1, uve_dim) * 0.02)

        self.grounding = (
            V5SceneGroundingHead(
                uve_dim=uve_dim,
                d_model=uve_dim,
                bev_grid_h=int(grounding_bev_grid),
                bev_grid_w=int(grounding_bev_grid),
                enable_lss=bool(enable_lss),
            )
            if self.enable_scene_grounding
            else None
        )
        self.system2 = System2ReasoningVLM(
            model_id=vlm_model_id,
            uve_dim=uve_dim,
            d_out=uve_dim,
            num_intent_tokens=num_intent_tokens,
            stub=stub_vlm,
            system2_mode=self.system2_mode,
            compact_dim=compact_dim,
            compact_layers=compact_layers,
            compact_heads=compact_heads,
        )
        self.system1 = System1FlowActionExpert(
            preset=expert_preset,
            uve_dim=uve_dim,
            intent_dim=uve_dim,
            num_waypoints=num_waypoints,
        )
        self._cached_intent: torch.Tensor | None = None
        self._cached_risk_logits: torch.Tensor | None = None

    def reset_temporal(self) -> None:
        self._cached_intent = None
        self._cached_risk_logits = None
        if self.grounding is not None:
            self.grounding.reset_temporal()

    def export_shared_uve_state(self) -> dict:
        """Export exact Shared UVE + 3D ray/camera embedding state for frozen Reality View V5 parity."""
        return {
            "uve": self.uve.state_dict(),
            "ray_proj": self.ray_proj.state_dict(),
            "cam_emb": self.cam_emb.detach().cpu(),
            "pool_hw": list(self.pool_hw),
            "uve_dim": self.uve_dim,
            "num_cams": self.num_cams,
        }

    def _pool_feats_to_tokens(
        self,
        feats: torch.Tensor,
        pool_hw: tuple[int, int],
        cam_rays: torch.Tensor | None = None,
    ) -> torch.Tensor:
        b, n_cam, d, _, _ = feats.shape
        ph, pw = pool_hw
        pooled = F.adaptive_avg_pool2d(feats.reshape(b * n_cam, d, feats.shape[-2], feats.shape[-1]), (ph, pw))
        tok = pooled.flatten(2).transpose(1, 2).reshape(b, n_cam, ph * pw, d)
        if cam_rays is not None:
            r = cam_rays.permute(0, 3, 1, 2) if cam_rays.dim() == 4 else cam_rays
            r_p = F.adaptive_avg_pool2d(r, (ph, pw)).flatten(2).transpose(1, 2)
            tok = tok + self.ray_proj(r_p).unsqueeze(0)
        tok = tok + self.cam_emb[:, :n_cam]
        return tok.reshape(b, n_cam * ph * pw, d)

    def extract_uve_tokens(
        self,
        rgb_6cam: torch.Tensor,
        cam_rays: torch.Tensor | None = None,
        return_feats: bool = False,
    ):
        """Run Shared UVE once and return compact multi-cam + 3D-ray tokens [B, N_vis, uve_dim]."""
        feats = self.uve(rgb_6cam)  # [B, N_cam, D, Hf, Wf]
        flat_tok = self._pool_feats_to_tokens(feats, self.pool_hw, cam_rays=cam_rays)
        if return_feats:
            return flat_tok, feats
        return flat_tok

    def extract_grounding_tokens(
        self,
        uve_tok: torch.Tensor,
        uve_feats: torch.Tensor,
        cam_rays: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return high-resolution multi-cam tokens for V5SceneGroundingHead when grounding_pool_hw is set."""
        if self.grounding_pool_hw is None or self.grounding_pool_hw == self.pool_hw:
            return uve_tok
        return self._pool_feats_to_tokens(uve_feats, self.grounding_pool_hw, cam_rays=cam_rays)

    def _pool_bev_tokens(self, bev_feat_grid: torch.Tensor) -> torch.Tensor:
        pooled = F.adaptive_avg_pool2d(bev_feat_grid, (8, 8))
        return pooled.flatten(2).transpose(1, 2)  # [B, 64, uve_dim]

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
        caption_texts: list[str] | None = None,
        gt_bev_sem: torch.Tensor | None = None,
        gt_tl_state: torch.Tensor | None = None,
        gt_tl_dist: torch.Tensor | None = None,
        gt_sign_state: torch.Tensor | None = None,
        gt_sign_dist: torch.Tensor | None = None,
        gt_tl_hm: torch.Tensor | None = None,
        gt_ped_hm: torch.Tensor | None = None,
        rgb_history: torch.Tensor | None = None,
        rel_poses_to_next: torch.Tensor | None = None,
        gt_depths: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        uve_tok, uve_feats = self.extract_uve_tokens(rgb_6cam, cam_rays=cam_rays, return_feats=True)
        s2_out = self.system2(uve_tok, nav_command_ids=nav_command_ids, caption_texts=caption_texts)

        g_loss = torch.zeros((), device=rgb_6cam.device, dtype=uve_tok.dtype)
        g_stats: dict[str, float] = {}
        bev_tokens: torch.Tensor | None = None
        if self.grounding is not None:
            prev_bev_grid: torch.Tensor | None = None
            T_last: torch.Tensor | None = None
            if rgb_history is not None and rel_poses_to_next is not None and rgb_history.shape[1] > 0:
                with torch.no_grad():
                    t_hist = rgb_history.shape[1]
                    for ti in range(t_hist):
                        h_tok, h_feats = self.extract_uve_tokens(rgb_history[:, ti], cam_rays=cam_rays, return_feats=True)
                        hg_tok = self.extract_grounding_tokens(h_tok, h_feats, cam_rays=cam_rays)
                        curr_h = self.grounding.encode_bev_grid(hg_tok, cam_feats=h_feats, cam_rays=cam_rays)
                        if prev_bev_grid is None:
                            prev_bev_grid = curr_h
                        else:
                            fused_h = self.grounding.temporal_bev.fuse_pair(
                                prev_bev_grid, curr_h, rel_poses_to_next[:, ti - 1]
                            )
                            prev_bev_grid = curr_h + torch.tanh(self.grounding.temporal_gate) * (fused_h - curr_h)
                    T_last = rel_poses_to_next[:, -1]

            g_tok = self.extract_grounding_tokens(uve_tok, uve_feats, cam_rays=cam_rays)
            g_pred = self.grounding(
                g_tok,
                uve_feats[:, 0],
                prev_bev_grid=prev_bev_grid,
                T_curr_from_prev=T_last,
                cam_feats=uve_feats,
                cam_rays=cam_rays,
            )
            bev_tokens = self._pool_bev_tokens(g_pred["bev_feat_grid"])
            if any(x is not None for x in (gt_bev_sem, gt_tl_state, gt_sign_state, gt_tl_hm, gt_ped_hm, gt_depths)):
                g_loss, g_stats = self.grounding.compute_loss(
                    g_pred,
                    gt_bev_sem=gt_bev_sem,
                    gt_tl_state=gt_tl_state,
                    gt_tl_dist=gt_tl_dist,
                    gt_sign_state=gt_sign_state,
                    gt_sign_dist=gt_sign_dist,
                    gt_tl_hm=gt_tl_hm,
                    gt_ped_hm=gt_ped_hm,
                    gt_depths=gt_depths,
                )

        s1_loss, s1_stats = self.system1.compute_loss(
            gt_waypoints=gt_waypoints,
            gt_controls=gt_controls,
            gt_speed=gt_speed,
            gt_stop=gt_stop,
            uve_tokens=uve_tok,
            intent_latents=s2_out["intent_latents"],
            route_waypoints=route_waypoints,
            ego_speed=ego_speed,
            bev_tokens=bev_tokens,
            gt_bev_sem=gt_bev_sem,
        )
        risk_loss = torch.zeros((), device=rgb_6cam.device, dtype=s1_loss.dtype)
        if gt_risk is not None:
            risk_loss = F.binary_cross_entropy_with_logits(
                s2_out["scene_risk_logits"], gt_risk.to(s2_out["scene_risk_logits"].dtype)
            )
        cap_loss = s2_out.get("caption_loss", torch.zeros((), device=rgb_6cam.device, dtype=s1_loss.dtype))

        total = s1_loss + 0.25 * risk_loss + 0.15 * cap_loss + 0.75 * g_loss
        return total, {
            "total": float(total.item()),
            "risk": float(risk_loss.item()),
            "caption": float(cap_loss.item()),
            **s1_stats,
            **g_stats,
        }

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
        return_attn: bool = True,
        T_curr_from_prev: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Decoupled Dual-System real-time tick: Shared UVE -> LSS + Temporal Grounding + System 2 + System 1."""
        uve_tok, uve_feats = self.extract_uve_tokens(rgb_6cam, cam_rays=cam_rays, return_feats=True)
        if self._cached_intent is None or (step_idx % max(1, s2_period) == 0):
            s2_out = self.system2(uve_tok, nav_command_ids=nav_command_ids)
            self._cached_intent = s2_out["intent_latents"].detach()
            self._cached_risk_logits = s2_out["scene_risk_logits"].detach()

        g_pred = None
        bev_tokens = None
        if self.grounding is not None:
            g_tok = self.extract_grounding_tokens(uve_tok, uve_feats, cam_rays=cam_rays)
            g_pred = self.grounding(
                g_tok,
                uve_feats[:, 0],
                T_curr_from_prev=T_curr_from_prev,
                use_streaming_temporal=True,
                cam_feats=uve_feats,
                cam_rays=cam_rays,
            )
            bev_tokens = self._pool_bev_tokens(g_pred["bev_feat_grid"])

        actions = self.system1.sample_actions(
            uve_tokens=uve_tok,
            intent_latents=self._cached_intent,
            route_waypoints=route_waypoints,
            ego_speed=ego_speed,
            num_steps=num_flow_steps,
            deterministic=True,
            return_attn=return_attn,
            bev_tokens=bev_tokens,
        )
        actions["uve_tokens"] = uve_tok
        actions["uve_feats"] = uve_feats
        actions["intent_latents"] = self._cached_intent
        actions["scene_risk_logits"] = self._cached_risk_logits
        if g_pred is not None:
            actions["grounding"] = g_pred
        return actions

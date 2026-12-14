"""V5 Native Scene Grounding & Explainable Perception Head directly on Shared UVE tokens."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.driving_policy.v1.vector_space import BEVTemporalFusion

TL_LABELS = ("NONE", "GREEN", "YELLOW", "RED")
# Must match models.common.geometry.SIGN_LABELS & data_collection.collect_v5_dataset
SIGN_LABELS = ("NONE", "STOP", "CONSTRUCTION", "SPEED_LIMIT", "YIELD")
# Must match data_pipeline.bev_targets.rasterize_bev_targets (8 channels)
BEV_CHANNEL_NAMES = (
    "vehicle",
    "pedestrian",
    "obstacle",
    "drivable",
    "construction",
    "lane_dashed",
    "lane_solid",
    "crosswalk",
)

# Class weights to counter heavy NONE dominance in urban driving datasets
_TL_CLASS_WEIGHTS = (0.35, 1.50, 2.50, 3.50)          # NONE, GREEN, YELLOW, RED
_SIGN_CLASS_WEIGHTS = (0.35, 3.50, 2.50, 1.80, 2.50)  # NONE, STOP, CONSTRUCTION, SPEED_LIMIT, YIELD
# Per-channel BEV weights prioritizing thin lane markings (solid=oncoming separator) & vulnerable road users
_BEV_CHANNEL_WEIGHTS = (2.00, 2.50, 2.00, 0.80, 2.00, 2.20, 3.00, 2.20)
# Per-channel BCE positive-pixel weights to prevent sparse objects (parked/oncoming cars, peds, obstacles, crosswalks) from collapsing to 0
_BEV_POS_WEIGHTS = (4.50, 6.00, 4.50, 1.00, 5.00, 3.00, 4.50, 4.00)


class V5SceneGroundingHead(nn.Module):
    """Native V5 explainable perception directly on Shared UVE (no separate V4 backbone).

    Supervises V5's Shared UVE to explicitly encode:
      - 8-channel 128x128 semantic BEV (vehicle, pedestrian, obstacle, drivable, construction, lane_dashed, lane_solid, crosswalk)
      - Traffic light state (4-class) + distance (m) + front-camera 2D TL heatmap (36x64)
      - Traffic sign state (5-class) + distance (m)
      - Front-camera 2D pedestrian localization heatmap (36x64)
    """

    def __init__(
        self,
        uve_dim: int = 256,
        d_model: int = 256,
        n_heads: int = 4,
        bev_channels: int = 8,
        bev_grid_h: int = 16,
        bev_grid_w: int = 16,
    ) -> None:
        super().__init__()
        self.uve_dim = int(uve_dim)
        self.bev_channels = int(bev_channels)
        self.bev_grid_h = int(bev_grid_h)
        self.bev_grid_w = int(bev_grid_w)

        # Cross-attention spatial BEV queries attending directly to V5 Shared UVE tokens
        self.bev_queries = nn.Parameter(torch.randn(1, bev_grid_h * bev_grid_w, d_model) * 0.02)
        self.uve_kv_proj = nn.Linear(uve_dim, d_model)
        self.norm_q1 = nn.LayerNorm(d_model)
        self.ca1 = nn.MultiheadAttention(d_model, n_heads, batch_first=True)
        self.norm_mlp1 = nn.LayerNorm(d_model)
        self.mlp1 = nn.Sequential(nn.Linear(d_model, d_model * 2), nn.GELU(), nn.Linear(d_model * 2, d_model))
        self.norm_q2 = nn.LayerNorm(d_model)
        self.ca2 = nn.MultiheadAttention(d_model, n_heads, batch_first=True)
        self.norm_out = nn.LayerNorm(d_model)
        self.temporal_bev = BEVTemporalFusion(bev_channels=d_model, grid_size=bev_grid_h)
        self.temporal_gate = nn.Parameter(torch.zeros(1))

        # Lightweight semantic BEV decoder -> 128x128 (supports 16x16 standard or 32x32 HD grid)
        if self.bev_grid_h >= 32:
            self.bev_decoder = nn.Sequential(
                nn.ConvTranspose2d(d_model, 128, kernel_size=4, stride=2, padding=1),  # 64x64
                nn.GroupNorm(8, 128),
                nn.GELU(),
                nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1),       # 128x128
                nn.GroupNorm(8, 64),
                nn.GELU(),
                nn.Conv2d(64, 32, kernel_size=3, padding=1),
                nn.GroupNorm(8, 32),
                nn.GELU(),
                nn.Conv2d(32, bev_channels, kernel_size=3, padding=1),
            )
        else:
            self.bev_decoder = nn.Sequential(
                nn.ConvTranspose2d(d_model, 128, kernel_size=4, stride=2, padding=1),  # 32x32
                nn.GroupNorm(8, 128),
                nn.GELU(),
                nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1),       # 64x64
                nn.GroupNorm(8, 64),
                nn.GELU(),
                nn.ConvTranspose2d(64, 32, kernel_size=4, stride=2, padding=1),        # 128x128
                nn.GroupNorm(8, 32),
                nn.GELU(),
                nn.Conv2d(32, bev_channels, kernel_size=3, padding=1),
            )

        # Front-camera Traffic Light, Traffic Sign & 2D Heatmap heads directly on UVE front feature map
        self.front_refine = nn.Sequential(
            nn.Conv2d(uve_dim, 128, kernel_size=3, padding=1),
            nn.GroupNorm(8, 128),
            nn.GELU(),
            nn.Conv2d(128, 128, kernel_size=3, padding=1),
            nn.GroupNorm(8, 128),
            nn.GELU(),
        )
        self.tl_head = nn.Sequential(nn.Dropout(0.25), nn.Linear(128, 128), nn.GELU(), nn.Dropout(0.15), nn.Linear(128, len(TL_LABELS)))
        self.tl_dist_head = nn.Sequential(nn.Linear(128, 64), nn.GELU(), nn.Linear(64, 1))
        self.sign_head = nn.Sequential(nn.Dropout(0.25), nn.Linear(128, 128), nn.GELU(), nn.Dropout(0.15), nn.Linear(128, len(SIGN_LABELS)))
        self.sign_dist_head = nn.Sequential(nn.Linear(128, 64), nn.GELU(), nn.Linear(64, 1))

        # 2D Front-Cam Heatmaps (TL + Pedestrian) -> upsampled to 36x64
        self.hm_head = nn.Sequential(
            nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1),
            nn.GroupNorm(8, 64),
            nn.GELU(),
            nn.Conv2d(64, 2, kernel_size=1),
        )

        self.register_buffer("tl_class_weights", torch.tensor(_TL_CLASS_WEIGHTS, dtype=torch.float32), persistent=False)
        self.register_buffer("sign_class_weights", torch.tensor(_SIGN_CLASS_WEIGHTS, dtype=torch.float32), persistent=False)
        self.register_buffer("bev_ch_weights", torch.tensor(_BEV_CHANNEL_WEIGHTS[:bev_channels], dtype=torch.float32), persistent=False)
        self.register_buffer("bev_pos_weights", torch.tensor(_BEV_POS_WEIGHTS[:bev_channels], dtype=torch.float32).view(1, bev_channels, 1, 1), persistent=False)

    def reset_temporal(self) -> None:
        self.temporal_bev.reset()

    def encode_bev_grid(self, uve_tokens: torch.Tensor) -> torch.Tensor:
        """Decode single-frame spatial BEV feature grid [B, d_model, Hg, Wg] from UVE tokens."""
        b = uve_tokens.shape[0]
        kv = self.uve_kv_proj(uve_tokens)
        q = self.bev_queries.expand(b, -1, -1)
        ca1_out, _ = self.ca1(self.norm_q1(q), kv, kv, need_weights=False)
        q = q + ca1_out
        q = q + self.mlp1(self.norm_mlp1(q))
        ca2_out, _ = self.ca2(self.norm_q2(q), kv, kv, need_weights=False)
        q = self.norm_out(q + ca2_out)
        return q.transpose(1, 2).reshape(b, -1, self.bev_grid_h, self.bev_grid_w)

    def forward(
        self,
        uve_tokens: torch.Tensor,
        front_feat: torch.Tensor,
        prev_bev_grid: torch.Tensor | None = None,
        T_curr_from_prev: torch.Tensor | None = None,
        use_streaming_temporal: bool = False,
    ) -> dict[str, torch.Tensor]:
        """Decode semantic BEV (with optional SE(3) temporal fusion) + TL/Sign states + 2D front heatmaps."""
        curr_bev = self.encode_bev_grid(uve_tokens)
        if use_streaming_temporal:
            fused = self.temporal_bev.step_streaming(curr_bev, T_curr_from_prev=T_curr_from_prev)
            bev_grid = curr_bev + torch.tanh(self.temporal_gate) * (fused - curr_bev)
        elif prev_bev_grid is not None and T_curr_from_prev is not None:
            fused = self.temporal_bev.fuse_pair(prev_bev_grid.to(curr_bev.dtype), curr_bev, T_curr_from_prev)
            bev_grid = curr_bev + torch.tanh(self.temporal_gate) * (fused - curr_bev)
        else:
            bev_grid = curr_bev
        bev_sem_logits = self.bev_decoder(bev_grid)  # [B, 8, 128, 128]

        f_map = self.front_refine(front_feat)
        hf = f_map.shape[-2]
        upper_h = max(1, (hf * 2) // 3)
        f_upper = f_map[:, :, :upper_h, :].mean(dim=(-2, -1))
        f_global = f_map.mean(dim=(-2, -1))
        tl_feat = 0.7 * f_upper + 0.3 * f_global

        tl_logits = self.tl_head(tl_feat)
        tl_dist = F.softplus(self.tl_dist_head(tl_feat))
        sign_logits = self.sign_head(tl_feat)
        sign_dist = F.softplus(self.sign_dist_head(tl_feat))

        hms = self.hm_head(f_map)
        hms = F.interpolate(hms, size=(36, 64), mode="bilinear", align_corners=False)
        return {
            "bev_sem_logits": bev_sem_logits,
            "bev_feat_grid": bev_grid,
            "tl_logits": tl_logits,
            "tl_dist": tl_dist,
            "sign_logits": sign_logits,
            "sign_dist": sign_dist,
            "tl_hm_logits": hms[:, 0:1],
            "ped_hm_logits": hms[:, 1:2],
        }

    def compute_loss(
        self,
        preds: dict[str, torch.Tensor],
        gt_bev_sem: torch.Tensor | None = None,
        gt_tl_state: torch.Tensor | None = None,
        gt_tl_dist: torch.Tensor | None = None,
        gt_sign_state: torch.Tensor | None = None,
        gt_sign_dist: torch.Tensor | None = None,
        gt_tl_hm: torch.Tensor | None = None,
        gt_ped_hm: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Joint class-balanced semantic BEV (BCE + Dice) + TL/Sign + 2D heatmap grounding loss."""
        device = preds["bev_sem_logits"].device
        dtype = preds["bev_sem_logits"].dtype
        total = torch.zeros((), device=device, dtype=dtype)
        stats: dict[str, float] = {}

        if gt_bev_sem is not None:
            tgt = gt_bev_sem.to(device=device, dtype=dtype)
            if tgt.shape[-2:] != preds["bev_sem_logits"].shape[-2:]:
                tgt = F.interpolate(tgt, size=preds["bev_sem_logits"].shape[-2:], mode="bilinear", align_corners=False)
            ch_w = self.bev_ch_weights.to(device=device, dtype=torch.float32)
            ch_w_norm = ch_w / ch_w.mean().clamp_min(1e-6)
            pos_w = self.bev_pos_weights.to(device=device, dtype=torch.float32)
            bce_per_ch = F.binary_cross_entropy_with_logits(
                preds["bev_sem_logits"].float(), tgt.float(), pos_weight=pos_w, reduction="none"
            ).mean(dim=(0, 2, 3))
            bce = (bce_per_ch * ch_w_norm).mean()
            probs = torch.sigmoid(preds["bev_sem_logits"].float())
            inter = (probs * tgt.float()).sum(dim=(0, 2, 3))
            denom = probs.sum(dim=(0, 2, 3)) + tgt.float().sum(dim=(0, 2, 3)) + 1.0
            dice = 1.0 - (2.0 * inter + 1.0) / denom
            bev_l = (bce + 0.75 * (dice * ch_w_norm).mean()).to(dtype)
            total = total + 1.3 * bev_l
            stats["ground_bev"] = float(bev_l.item())

        if gt_tl_state is not None:
            tl_w = self.tl_class_weights.to(device=device, dtype=torch.float32)
            tl_ce = F.cross_entropy(
                preds["tl_logits"].float(),
                gt_tl_state.long().clamp(0, len(TL_LABELS) - 1),
                weight=tl_w,
            )
            total = total + 0.70 * tl_ce.to(dtype)
            stats["ground_tl"] = float(tl_ce.item())
            if gt_tl_dist is not None:
                mask = (gt_tl_state > 0) & (gt_tl_dist > 0.0) & (gt_tl_dist < 80.0)
                if mask.any():
                    dl = F.smooth_l1_loss(preds["tl_dist"].view(-1)[mask], gt_tl_dist.to(dtype).view(-1)[mask])
                    total = total + 0.12 * dl
                    stats["ground_tl_dist"] = float(dl.item())

        if gt_sign_state is not None:
            sg_w = self.sign_class_weights.to(device=device, dtype=torch.float32)
            sg_ce = F.cross_entropy(
                preds["sign_logits"].float(),
                gt_sign_state.long().clamp(0, len(SIGN_LABELS) - 1),
                weight=sg_w,
            )
            total = total + 0.55 * sg_ce.to(dtype)
            stats["ground_sign"] = float(sg_ce.item())
            if gt_sign_dist is not None:
                mask = (gt_sign_state > 0) & (gt_sign_dist > 0.0) & (gt_sign_dist < 80.0)
                if mask.any():
                    dl = F.smooth_l1_loss(preds["sign_dist"].view(-1)[mask], gt_sign_dist.to(dtype).view(-1)[mask])
                    total = total + 0.10 * dl

        hm_pos_w = torch.tensor(8.0, device=device, dtype=torch.float32)
        for hm_key, gt_hm, stat_key in (
            ("tl_hm_logits", gt_tl_hm, "ground_tl_hm"),
            ("ped_hm_logits", gt_ped_hm, "ground_ped_hm"),
        ):
            if gt_hm is not None:
                t_hm = gt_hm.to(device=device, dtype=torch.float32)
                if t_hm.dim() == 3:
                    t_hm = t_hm.unsqueeze(1)
                if t_hm.shape[1] != preds[hm_key].shape[1] and preds[hm_key].shape[1] == 1:
                    t_hm = t_hm.amax(dim=1, keepdim=True)
                if t_hm.shape[-2:] != preds[hm_key].shape[-2:]:
                    t_hm = F.interpolate(t_hm, size=preds[hm_key].shape[-2:], mode="bilinear", align_corners=False)
                hm_l = F.binary_cross_entropy_with_logits(
                    preds[hm_key].float(), t_hm, pos_weight=hm_pos_w
                ).to(dtype)
                total = total + 0.25 * hm_l
                stats[stat_key] = float(hm_l.item())

        stats["ground_total"] = float(total.item())
        return total, stats

    @staticmethod
    def build_grounded_explanation(
        tl_state: str,
        tl_dist_m: float,
        sign_state: str,
        sign_dist_m: float,
        bev_probs,
        risk_probs,
        nav_label: str,
        stop_prob: float,
        target_speed_mps: float,
    ) -> str:
        """Synthesize a crisp, faithful natural-language explanation strictly from V5's own predictions."""
        clauses: list[str] = []
        if tl_state in ("RED", "YELLOW"):
            d_str = f" at {tl_dist_m:.0f}m" if 0.5 < tl_dist_m < 80.0 else ""
            clauses.append(f"{tl_state} traffic light{d_str}")
        elif tl_state == "GREEN":
            clauses.append("GREEN light clear")
        if sign_state != "NONE":
            d_str = f" at {sign_dist_m:.0f}m" if 0.5 < sign_dist_m < 80.0 else ""
            clauses.append(f"{sign_state} sign{d_str}")
        if bev_probs is not None and len(bev_probs) >= 7:
            # Exact BEV channel layout: 0=vehicle, 1=pedestrian, 2=obstacle, 3=drivable, 4=construction, 5=lane_dashed, 6=lane_solid, 7=crosswalk
            veh_max = float(bev_probs[0].max())
            ped_max = float(bev_probs[1].max())
            wz_max = float(bev_probs[4].max())
            solid_max = float(bev_probs[6].max())
            if ped_max >= 0.45 or float(risk_probs[1]) >= 0.45:
                clauses.append("pedestrian detected near corridor")
            if wz_max >= 0.45:
                clauses.append("work zone obstacle ahead")
            if veh_max >= 0.50 or float(risk_probs[0]) >= 0.45:
                clauses.append("lead vehicle tracked in lane")
            if solid_max >= 0.50:
                clauses.append("solid oncoming lane boundary tracked")
        action = (
            "braking to stop"
            if stop_prob >= 0.55 or target_speed_mps < 0.8
            else f"{nav_label.lower().replace('_', ' ')} at {target_speed_mps * 3.6:.0f} km/h"
        )
        if clauses:
            return f"{'; '.join(clauses)} -> {action}."
        return f"Lane clear -> {action}."

"""Feed-Forward 3D View Synthesizer (60+ FPS single-pass over frozen V5-HD Shared UVE + DC-AE 32x).

Reconstructs full-color 448x768 rotatable 3D drone/orbital views directly from 6 ego cameras
without diffusion noise, using 9x16 HD UVE tokens + 4D orbital cam_pose AdaLN conditioning.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.reality_view.sana_self_forcing import DCAE32xWrapper, _pos_emb_2d


class _AdaLNCrossBlock(nn.Module):
    """Spatial self-attention + cross-attention to 6-cam HD UVE tokens modulated by 4D orbital cam_pose."""

    def __init__(self, d_model: int = 512, n_heads: int = 8, dropout: float = 0.05) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.sa = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(d_model)
        self.ca = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.norm3 = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, d_model * 4),
            nn.GELU(),
            nn.Linear(d_model * 4, d_model),
        )
        self.adaln = nn.Sequential(nn.SiLU(), nn.Linear(d_model, d_model * 6))

    def forward(self, x: torch.Tensor, vis_kv: torch.Tensor, cam_vec: torch.Tensor) -> torch.Tensor:
        sh1, sc1, sh2, sc2, sh3, sc3 = [m.unsqueeze(1) for m in self.adaln(cam_vec).chunk(6, dim=-1)]
        nx = self.norm1(x) * (1.0 + sc1) + sh1
        sa_out, _ = self.sa(nx, nx, nx, need_weights=False)
        x = x + sa_out
        qx = self.norm2(x) * (1.0 + sc2) + sh2
        ca_out, _ = self.ca(qx, vis_kv, vis_kv, need_weights=False)
        x = x + ca_out
        mx = self.norm3(x) * (1.0 + sc3) + sh3
        x = x + self.mlp(mx)
        return x


class FeedForward3DViewSynthesizer(nn.Module):
    """Single-pass 60+ FPS 3D orbital view synthesizer over frozen DC-AE 32x latent space."""

    def __init__(
        self,
        vae_model_id: str = "Efficient-Large-Model/Sana_600M_512px_diffusers",
        uve_dim: int = 256,
        d_model: int = 512,
        depth: int = 6,
        n_heads: int = 8,
        latent_channels: int = 32,
        latent_hw: tuple[int, int] = (14, 24),
        stub: bool = False,
    ) -> None:
        super().__init__()
        self.uve_dim = int(uve_dim)
        self.d_model = int(d_model)
        self.latent_channels = int(latent_channels)
        self.latent_hw = (int(latent_hw[0]), int(latent_hw[1]))
        self.stub = bool(stub)

        self.dcae = DCAE32xWrapper(model_id=vae_model_id, latent_channels=latent_channels, stub=stub)

        self.vis_proj = nn.Sequential(
            nn.LayerNorm(uve_dim),
            nn.Linear(uve_dim, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        self.cam_mlp = nn.Sequential(
            nn.Linear(4, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )
        hl, wl = self.latent_hw
        self.latent_queries = nn.Parameter(torch.randn(1, hl * wl, d_model) * 0.02)
        self.blocks = nn.ModuleList([_AdaLNCrossBlock(d_model=d_model, n_heads=n_heads) for _ in range(depth)])
        self.norm_out = nn.LayerNorm(d_model)
        self.lat_head = nn.Sequential(
            nn.Conv2d(d_model, 256, kernel_size=3, padding=1),
            nn.GroupNorm(8, 256),
            nn.GELU(),
            nn.Conv2d(256, 128, kernel_size=3, padding=1),
            nn.GroupNorm(8, 128),
            nn.GELU(),
            nn.Conv2d(128, latent_channels, kernel_size=1),
        )

    def predict_latent(self, uve_tokens: torch.Tensor, cam_pose: torch.Tensor) -> torch.Tensor:
        """Predict DC-AE latent [B, C_lat, Hl, Wl] directly in 1 forward pass."""
        b = uve_tokens.shape[0]
        hl, wl = self.latent_hw
        vis_kv = self.vis_proj(uve_tokens)
        cam_vec = self.cam_mlp(cam_pose.to(uve_tokens.dtype))
        pos = _pos_emb_2d(hl, wl, self.d_model, uve_tokens.device, uve_tokens.dtype).reshape(1, hl * wl, self.d_model)
        q = self.latent_queries.expand(b, -1, -1) + pos
        for blk in self.blocks:
            q = blk(q, vis_kv, cam_vec)
        h = self.norm_out(q).reshape(b, hl, wl, self.d_model).permute(0, 3, 1, 2)
        return self.lat_head(h)

    @torch.no_grad()
    def render_rgb(self, uve_tokens: torch.Tensor, cam_pose: torch.Tensor) -> torch.Tensor:
        """Single-pass real-time RGB synthesis [B, 3, H, W] in [0, 1]."""
        z_pred = self.predict_latent(uve_tokens, cam_pose)
        rgb = self.dcae.decode(z_pred.unsqueeze(2), micro_batch=4)[:, :, 0]
        return rgb

    def compute_loss(
        self,
        gt_rgb_01: torch.Tensor,
        uve_tokens: torch.Tensor,
        cam_pose: torch.Tensor,
        rgb_loss_batch: int = 4,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Joint DC-AE latent SmoothL1/MSE + decoded full-color RGB L1/MSE loss."""
        z_gt = self.dcae.encode(gt_rgb_01.unsqueeze(2), micro_batch=4)[:, :, 0].to(uve_tokens.dtype)
        z_pred = self.predict_latent(uve_tokens, cam_pose)
        lat_l1 = F.smooth_l1_loss(z_pred.float(), z_gt.float())
        lat_mse = F.mse_loss(z_pred.float(), z_gt.float())
        lat_loss = lat_l1 + 0.5 * lat_mse

        # Decode a slice through frozen DC-AE (with grad checkpointing) for crisp full-color RGB supervision
        k = min(int(rgb_loss_batch), z_pred.shape[0])
        rgb_pred = self.dcae.decode(z_pred[:k].unsqueeze(2), micro_batch=2)[:, :, 0]
        rgb_gt = gt_rgb_01[:k].to(rgb_pred.dtype)
        rgb_l1 = F.l1_loss(rgb_pred.float(), rgb_gt.float())
        rgb_mse = F.mse_loss(rgb_pred.float(), rgb_gt.float())
        rgb_loss = rgb_l1 + 0.25 * rgb_mse

        total = (lat_loss + 1.5 * rgb_loss).to(uve_tokens.dtype)
        psnr = 10.0 * math.log10(1.0 / max(float(rgb_mse.item()), 1e-8))
        return total, {
            "total": float(total.item()),
            "lat_l1": float(lat_l1.item()),
            "rgb_l1": float(rgb_l1.item()),
            "train_psnr_db": round(psnr, 2),
        }

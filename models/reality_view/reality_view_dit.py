"""Module 3: Reality View Generator (Spatio-Temporal DiT + Rectified Flow over 3D Causal VAE)."""

from __future__ import annotations

import math
from typing import Callable

import torch
import torch.nn as nn
import torch.nn.functional as F


class _StubCausalVAE(nn.Module):
    """Lightweight Conv2d+Temporal VAE stub matching spatial stride 8 for CPU tests & smoke demos."""

    def __init__(self, latent_channels: int = 16) -> None:
        super().__init__()
        self.latent_channels = latent_channels
        self.enc = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=4, stride=2, padding=1),
            nn.SiLU(),
            nn.Conv2d(32, 64, kernel_size=4, stride=2, padding=1),
            nn.SiLU(),
            nn.Conv2d(64, latent_channels, kernel_size=4, stride=2, padding=1),
        )
        self.dec = nn.Sequential(
            nn.ConvTranspose2d(latent_channels, 64, kernel_size=4, stride=2, padding=1),
            nn.SiLU(),
            nn.ConvTranspose2d(64, 32, kernel_size=4, stride=2, padding=1),
            nn.SiLU(),
            nn.ConvTranspose2d(32, 3, kernel_size=4, stride=2, padding=1),
        )

    def encode(self, frames: torch.Tensor) -> torch.Tensor:
        # frames: [B, 3, F, H, W] in [-1, 1] -> latents [B, C_lat, F, H/8, W/8]
        b, c, f, h, w = frames.shape
        x = frames.permute(0, 2, 1, 3, 4).reshape(b * f, c, h, w)
        z = self.enc(x)
        _, cz, hz, wz = z.shape
        return z.reshape(b, f, cz, hz, wz).permute(0, 2, 1, 3, 4)

    def decode(self, latents: torch.Tensor) -> torch.Tensor:
        # latents: [B, C_lat, F, H/8, W/8] -> frames [B, 3, F, H, W] in [-1, 1]
        b, cz, f, hz, wz = latents.shape
        x = latents.permute(0, 2, 1, 3, 4).reshape(b * f, cz, hz, wz)
        out = torch.tanh(self.dec(x))
        _, c, h, w = out.shape
        return out.reshape(b, f, c, h, w).permute(0, 2, 1, 3, 4)


class FrozenCausalVAE(nn.Module):
    """Unified wrapper around frozen Wan2.1 / CogVideoX 3D Causal VAE or lightweight stub."""

    def __init__(
        self,
        backend: str = "wan21",
        model_id: str = "Wan-AI/Wan2.1-T2V-1.3B-Diffusers",
        subfolder: str = "vae",
        latent_channels: int = 16,
    ) -> None:
        super().__init__()
        self.backend = backend
        self.latent_channels = latent_channels

        if backend == "stub":
            self.vae = _StubCausalVAE(latent_channels=latent_channels)
        elif backend == "wan21":
            from diffusers import AutoencoderKLWan

            self.vae = AutoencoderKLWan.from_pretrained(model_id, subfolder=subfolder)
        elif backend == "cogvideox":
            from diffusers import AutoencoderKLCogVideoX

            self.vae = AutoencoderKLCogVideoX.from_pretrained(model_id, subfolder=subfolder)
        else:
            raise ValueError(f"Unsupported VAE backend: {backend}")

        for p in self.vae.parameters():
            p.requires_grad = False
        self.vae.eval()

    @torch.no_grad()
    def encode(self, frames_01: torch.Tensor) -> torch.Tensor:
        """Encode [B, 3, F, H, W] in [0, 1] -> latent tensor [B, C_lat, F_lat, H/8, W/8]."""
        x = frames_01 * 2.0 - 1.0
        if self.backend == "stub":
            return self.vae.encode(x)
        dist = self.vae.encode(x).latent_dist
        lat = dist.mode()
        scale = getattr(self.vae.config, "scaling_factor", 1.0)
        return lat * scale

    @torch.no_grad()
    def decode(self, latents: torch.Tensor) -> torch.Tensor:
        """Decode [B, C_lat, F_lat, H/8, W/8] -> frames [B, 3, F, H, W] in [0, 1]."""
        if self.backend == "stub":
            rec = self.vae.decode(latents)
        else:
            scale = getattr(self.vae.config, "scaling_factor", 1.0)
            rec = self.vae.decode(latents / scale).sample
        return ((rec + 1.0) * 0.5).clamp(0.0, 1.0)


def _modulate(x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return x * (1.0 + scale) + shift


def _sinusoid_emb(t: torch.Tensor, dim: int) -> torch.Tensor:
    half = dim // 2
    freqs = torch.exp(
        -math.log(10000.0) * torch.arange(half, device=t.device, dtype=torch.float32) / max(1, half)
    )
    args = t.float().unsqueeze(-1) * freqs.unsqueeze(0)
    emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
    if dim % 2 == 1:
        emb = F.pad(emb, (0, 1))
    return emb.to(t.dtype)


class _SpatioTemporalDiTBlock(nn.Module):
    """DiT block: AdaLN Spatial Self-Attn -> Cross-Attn (6 cams + Vector Space) -> 1D Temporal Attn -> MLP."""

    def __init__(self, hidden_size: int, num_heads: int, mlp_ratio: float = 4.0) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.spatial_attn = nn.MultiheadAttention(hidden_size, num_heads, batch_first=True)

        self.norm_ca = nn.LayerNorm(hidden_size, eps=1e-6)
        self.cross_attn = nn.MultiheadAttention(hidden_size, num_heads, batch_first=True)

        self.norm_temp = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.temporal_attn = nn.MultiheadAttention(hidden_size, num_heads, batch_first=True)

        self.norm2 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        mlp_hidden = int(hidden_size * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(hidden_size, mlp_hidden),
            nn.GELU(approximate="tanh"),
            nn.Linear(mlp_hidden, hidden_size),
        )
        # 9 modulation vectors: (shift, scale, gate) x 3 (spatial, temporal, mlp)
        self.adaLN = nn.Sequential(nn.SiLU(), nn.Linear(hidden_size, hidden_size * 9))
        nn.init.zeros_(self.adaLN[-1].weight)
        nn.init.zeros_(self.adaLN[-1].bias)

    def forward(
        self,
        x: torch.Tensor,
        cond_seq: torch.Tensor,
        ada_vec: torch.Tensor,
        f_lat: int,
        hw_lat: int,
    ) -> torch.Tensor:
        """
        Args:
            x: [B, F_lat, HW, D]
            cond_seq: [B, L_cond, D]
            ada_vec: [B, F_lat, D]
        """
        b = x.shape[0]
        mods = self.adaLN(ada_vec).chunk(9, dim=-1)
        sh_s, sc_s, g_s, sh_t, sc_t, g_t, sh_m, sc_m, g_m = [
            m.unsqueeze(2) for m in mods  # [B, F_lat, 1, D]
        ]

        # 1. Spatial Self-Attention per frame
        h_s = _modulate(self.norm1(x), sh_s, sc_s).reshape(b * f_lat, hw_lat, -1)
        s_out, _ = self.spatial_attn(h_s, h_s, h_s, need_weights=False)
        x = x + g_s * s_out.reshape(b, f_lat, hw_lat, -1)

        # 2. Cross-Attention to 6-cam latents + Vector Space tokens
        x_flat = x.reshape(b, f_lat * hw_lat, -1)
        ca_in = self.norm_ca(x_flat)
        ca_out, _ = self.cross_attn(ca_in, cond_seq, cond_seq, need_weights=False)
        x = x + ca_out.reshape(b, f_lat, hw_lat, -1)

        # 3. 1D Temporal Self-Attention across frames at each spatial patch
        h_t = _modulate(self.norm_temp(x), sh_t, sc_t)
        h_t = h_t.permute(0, 2, 1, 3).reshape(b * hw_lat, f_lat, -1)
        t_out, _ = self.temporal_attn(h_t, h_t, h_t, need_weights=False)
        t_out = t_out.reshape(b, hw_lat, f_lat, -1).permute(0, 2, 1, 3)
        x = x + g_t * t_out

        # 4. AdaLN MLP
        h_m = _modulate(self.norm2(x), sh_m, sc_m)
        x = x + g_m * self.mlp(h_m)
        return x


DIT_PRESETS = {
    # ~550M parameters (Sana-Sprint / Wan-style Spatio-Temporal DiT)
    "prod_550m": {"hidden_size": 1152, "depth": 24, "num_heads": 16},
    "med_150m": {"hidden_size": 768, "depth": 12, "num_heads": 12},
    "tiny": {"hidden_size": 128, "depth": 2, "num_heads": 4},
}


class RealityViewDiT(nn.Module):
    """Spatio-Temporal Flow Matching DiT generating 8-frame orbital Reality View chunks."""

    def __init__(
        self,
        preset: str = "prod_550m",
        in_channels: int = 16,
        vector_space_dim: int = 256,
        num_cameras: int = 6,
        patch_size: tuple[int, int, int] = (1, 2, 2),
        latent_h: int = 36,
        latent_w: int = 64,
        chunk_frames: int = 8,
        drop_cond_prob: float = 0.1,
    ) -> None:
        super().__init__()
        if preset not in DIT_PRESETS:
            raise ValueError(f"Unknown DiT preset '{preset}'. Choose from {list(DIT_PRESETS)}")
        cfg = DIT_PRESETS[preset]
        self.hidden_size = cfg["hidden_size"]
        self.depth = cfg["depth"]
        self.num_heads = cfg["num_heads"]
        self.in_channels = in_channels
        self.patch_size = patch_size
        self.drop_cond_prob = drop_cond_prob
        self.gradient_checkpointing = False

        pt, ph, pw = patch_size
        # Input channels = noisy latent (C) + repeated last_latent (C)
        self.patch_embed = nn.Conv3d(
            in_channels * 2,
            self.hidden_size,
            kernel_size=(pt, ph, pw),
            stride=(pt, ph, pw),
        )
        # Spatial conditioning embed for 6 camera latents (downsample 2x2 to match patch grid)
        self.cam_patch_embed = nn.Conv2d(
            in_channels,
            self.hidden_size,
            kernel_size=(ph * 2, pw * 2),
            stride=(ph * 2, pw * 2),
        )
        self.cam_id_emb = nn.Parameter(torch.randn(1, num_cameras, 1, self.hidden_size) * 0.02)
        self.vs_proj = nn.Linear(vector_space_dim, self.hidden_size)

        grid_h = latent_h // ph
        grid_w = latent_w // pw
        self.spatial_pos = nn.Parameter(torch.randn(1, 1, grid_h * grid_w, self.hidden_size) * 0.02)
        self.temporal_pos = nn.Parameter(torch.randn(1, chunk_frames, 1, self.hidden_size) * 0.02)

        # AdaLN conditioning: timestep t + shortcut step size dt + [sin(theta), cos(theta)]
        self.time_mlp = nn.Sequential(
            nn.Linear(self.hidden_size, self.hidden_size),
            nn.SiLU(),
            nn.Linear(self.hidden_size, self.hidden_size),
        )
        self.dt_mlp = nn.Sequential(
            nn.Linear(self.hidden_size, self.hidden_size),
            nn.SiLU(),
            nn.Linear(self.hidden_size, self.hidden_size),
        )
        self.theta_mlp = nn.Sequential(
            nn.Linear(2, self.hidden_size),
            nn.SiLU(),
            nn.Linear(self.hidden_size, self.hidden_size),
        )
        self.null_cond = nn.Parameter(torch.zeros(1, 1, self.hidden_size))

        self.blocks = nn.ModuleList(
            [_SpatioTemporalDiTBlock(self.hidden_size, self.num_heads) for _ in range(self.depth)]
        )
        self.final_norm = nn.LayerNorm(self.hidden_size, elementwise_affine=False, eps=1e-6)
        self.final_ada = nn.Sequential(nn.SiLU(), nn.Linear(self.hidden_size, self.hidden_size * 2))
        self.unpatchify = nn.Linear(self.hidden_size, pt * ph * pw * in_channels)
        nn.init.zeros_(self.unpatchify.weight)
        nn.init.zeros_(self.unpatchify.bias)

    def _build_cond_tokens(
        self,
        cam_latents: torch.Tensor,
        vector_tokens: torch.Tensor,
        drop_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Encode 6 camera latents + Vector Space tokens into [B, L_cond, D]."""
        # cam_latents: [B, 6, C, H_lat, W_lat] (or [B, 6, C, F, H_lat, W_lat] -> take frame 0/mean)
        if cam_latents.dim() == 6:
            cam_latents = cam_latents[:, :, :, 0]
        b, n_cam, c, hl, wl = cam_latents.shape
        cam_tok = self.cam_patch_embed(cam_latents.reshape(b * n_cam, c, hl, wl))
        _, d, hc, wc = cam_tok.shape
        cam_tok = cam_tok.reshape(b, n_cam, d, hc * wc).permute(0, 1, 3, 2)
        cam_tok = (cam_tok + self.cam_id_emb[:, :n_cam]).reshape(b, n_cam * hc * wc, d)

        vs_tok = self.vs_proj(vector_tokens)
        cond = torch.cat([cam_tok, vs_tok], dim=1)

        if drop_mask is not None:
            cond = torch.where(
                drop_mask.view(b, 1, 1),
                self.null_cond.expand_as(cond),
                cond,
            )
        return cond

    def forward(
        self,
        noisy_latents: torch.Tensor,
        timestep: torch.Tensor,
        cam_latents: torch.Tensor,
        vector_tokens: torch.Tensor,
        theta_sincos: torch.Tensor,
        last_latent: torch.Tensor | None = None,
        step_size: torch.Tensor | None = None,
        drop_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Predict Flow Matching velocity field v_theta.

        Args:
            noisy_latents: [B, C_lat, F_lat, H_lat, W_lat]
            timestep: [B] in [0, 1]
            cam_latents: [B, 6, C_lat, H_lat, W_lat]
            vector_tokens: [B, Q, D_vs]
            theta_sincos: [B, F_lat, 2] or [B, 2]
            last_latent: [B, C_lat, 1, H_lat, W_lat] or None
            step_size: [B] dt for Shortcut Flow Distillation (defaults to 0)
        """
        b, c, f_lat, h_lat, w_lat = noisy_latents.shape
        if last_latent is None:
            last_rep = torch.zeros_like(noisy_latents)
        else:
            last_rep = last_latent.expand(-1, -1, f_lat, -1, -1)

        x_in = torch.cat([noisy_latents, last_rep], dim=1)
        x = self.patch_embed(x_in)  # [B, D, Fp, Hp, Wp]
        _, d, fp, hp, wp = x.shape
        x = x.permute(0, 2, 3, 4, 1).reshape(b, fp, hp * wp, d)

        pos_s = self.spatial_pos[:, :, : hp * wp, :]
        pos_t = self.temporal_pos[:, :fp, :, :]
        x = x + pos_s + pos_t

        if theta_sincos.dim() == 2:
            theta_f = theta_sincos.unsqueeze(1).expand(b, fp, 2)
        else:
            theta_f = theta_sincos[:, :fp, :]

        t_emb = self.time_mlp(_sinusoid_emb(timestep, d))
        if step_size is None:
            step_size = torch.zeros_like(timestep)
        dt_emb = self.dt_mlp(_sinusoid_emb(step_size, d))
        th_emb = self.theta_mlp(theta_f)
        ada_vec = (t_emb + dt_emb).unsqueeze(1) + th_emb  # [B, Fp, D]

        cond_seq = self._build_cond_tokens(cam_latents, vector_tokens, drop_mask=drop_mask)

        for blk in self.blocks:
            if self.gradient_checkpointing and self.training:
                x = torch.utils.checkpoint.checkpoint(
                    blk, x, cond_seq, ada_vec, fp, hp * wp, use_reentrant=False
                )
            else:
                x = blk(x, cond_seq, ada_vec, fp, hp * wp)

        sh, sc = self.final_ada(ada_vec).chunk(2, dim=-1)
        x = _modulate(self.final_norm(x), sh.unsqueeze(2), sc.unsqueeze(2))

        pt, ph, pw = self.patch_size
        out = self.unpatchify(x)  # [B, Fp, Hp*Wp, pt*ph*pw*C]
        out = out.reshape(b, fp, hp, wp, pt, ph, pw, c)
        out = out.permute(0, 7, 1, 4, 2, 5, 3, 6).reshape(b, c, fp * pt, hp * ph, wp * pw)
        return out

    def rectified_flow_loss(
        self,
        x1: torch.Tensor,
        cam_latents: torch.Tensor,
        vector_tokens: torch.Tensor,
        theta_sincos: torch.Tensor,
        last_latent: torch.Tensor | None = None,
        valid_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute masked Rectified Flow Matching loss (supports partial pseudo-orbital masks)."""
        b = x1.shape[0]
        device, dtype = x1.device, x1.dtype

        # Logit-normal timestep sampling (SD3 / Wan style)
        u = torch.randn((b,), device=device, dtype=torch.float32)
        t = torch.sigmoid(u).to(dtype)

        x0 = torch.randn_like(x1)
        t_view = t.view(b, 1, 1, 1, 1)
        xt = (1.0 - t_view) * x0 + t_view * x1
        target_v = x1 - x0

        drop_mask = None
        if self.training and self.drop_cond_prob > 0.0:
            drop_mask = torch.rand((b,), device=device) < self.drop_cond_prob

        pred_v = self.forward(
            xt,
            t,
            cam_latents,
            vector_tokens,
            theta_sincos,
            last_latent=last_latent,
            drop_mask=drop_mask,
        )

        sq_err = (pred_v - target_v) ** 2
        if valid_mask is not None:
            # Downsample pixel mask [B, 1, F, H, W] to latent resolution if needed
            if valid_mask.shape[-2:] != x1.shape[-2:]:
                m = F.interpolate(
                    valid_mask.reshape(-1, 1, valid_mask.shape[-2], valid_mask.shape[-1]).float(),
                    size=x1.shape[-2:],
                    mode="area",
                ).reshape(b, 1, x1.shape[2], x1.shape[3], x1.shape[4])
            else:
                m = valid_mask.float()
            m = m.to(dtype=dtype, device=device)
            return (sq_err * m).sum() / (m.sum() * x1.shape[1] + 1e-6)
        return sq_err.mean()

    def shortcut_distill_loss(
        self,
        teacher_fn: Callable[..., torch.Tensor],
        x1: torch.Tensor,
        cam_latents: torch.Tensor,
        vector_tokens: torch.Tensor,
        theta_sincos: torch.Tensor,
        last_latent: torch.Tensor | None = None,
        target_steps: int = 4,
    ) -> torch.Tensor:
        """2-4 step Shortcut Flow Distillation aligning multi-step teacher velocity with 1-step jump."""
        b = x1.shape[0]
        device, dtype = x1.device, x1.dtype
        dt_val = 1.0 / float(target_steps)
        half_dt = dt_val * 0.5

        step_idx = torch.randint(0, target_steps, (b,), device=device)
        t = (step_idx.float() * dt_val).to(dtype)
        dt = torch.full((b,), dt_val, device=device, dtype=dtype)

        x0 = torch.randn_like(x1)
        xt = (1.0 - t.view(b, 1, 1, 1, 1)) * x0 + t.view(b, 1, 1, 1, 1) * x1

        with torch.no_grad():
            v1 = teacher_fn(
                xt, t, cam_latents, vector_tokens, theta_sincos, last_latent=last_latent
            )
            x_mid = xt + half_dt * v1
            v2 = teacher_fn(
                x_mid,
                (t + half_dt).clamp(max=1.0),
                cam_latents,
                vector_tokens,
                theta_sincos,
                last_latent=last_latent,
            )
            v_target = 0.5 * (v1 + v2)

        v_student = self.forward(
            xt,
            t,
            cam_latents,
            vector_tokens,
            theta_sincos,
            last_latent=last_latent,
            step_size=dt,
        )
        return F.mse_loss(v_student, v_target)

    @torch.no_grad()
    def sample(
        self,
        cam_latents: torch.Tensor,
        vector_tokens: torch.Tensor,
        theta_sincos: torch.Tensor,
        latent_shape: tuple[int, int, int, int, int],
        last_latent: torch.Tensor | None = None,
        num_steps: int = 4,
        guidance_scale: float = 1.0,
    ) -> torch.Tensor:
        """Fast 2-4 step Rectified Flow Euler sampler for real-time Reality View chunk generation."""
        b = latent_shape[0]
        device = cam_latents.device
        dtype = cam_latents.dtype

        x = torch.randn(latent_shape, device=device, dtype=dtype)
        dt = 1.0 / max(1, num_steps)
        step_tensor = torch.full((b,), dt, device=device, dtype=dtype)

        for i in range(num_steps):
            t = torch.full((b,), i * dt, device=device, dtype=dtype)
            v_cond = self.forward(
                x,
                t,
                cam_latents,
                vector_tokens,
                theta_sincos,
                last_latent=last_latent,
                step_size=step_tensor,
            )
            if guidance_scale > 1.0:
                drop = torch.ones((b,), device=device, dtype=torch.bool)
                v_uncond = self.forward(
                    x,
                    t,
                    cam_latents,
                    vector_tokens,
                    theta_sincos,
                    last_latent=last_latent,
                    step_size=step_tensor,
                    drop_mask=drop,
                )
                v = v_uncond + guidance_scale * (v_cond - v_uncond)
            else:
                v = v_cond
            x = x + dt * v
        return x

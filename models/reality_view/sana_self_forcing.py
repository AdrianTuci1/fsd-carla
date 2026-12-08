"""Reality View V2: SANA-Sprint (0.6B Linear DiT + DC-AE 32x) with Causal Temporal KV-Cache & Self-Forcing."""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


class _StubDCAE32x(nn.Module):
    """Lightweight stride-32 convolutional autoencoder for fast offline CPU tests."""

    def __init__(self, latent_channels: int = 32) -> None:
        super().__init__()
        self.latent_channels = int(latent_channels)
        self.enc = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=4, stride=4, padding=0),
            nn.SiLU(),
            nn.Conv2d(32, 64, kernel_size=4, stride=4, padding=0),
            nn.SiLU(),
            nn.Conv2d(64, latent_channels, kernel_size=2, stride=2, padding=0),
        )
        self.dec = nn.Sequential(
            nn.ConvTranspose2d(latent_channels, 64, kernel_size=2, stride=2, padding=0),
            nn.SiLU(),
            nn.ConvTranspose2d(64, 32, kernel_size=4, stride=4, padding=0),
            nn.SiLU(),
            nn.ConvTranspose2d(32, 3, kernel_size=4, stride=4, padding=0),
        )

    def encode(self, x_neg1_1: torch.Tensor) -> torch.Tensor:
        return self.enc(x_neg1_1)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self.dec(z))


class DCAE32xWrapper(nn.Module):
    """Wrapper around SANA-Sprint 32x Deep Compression Autoencoder (or offline stub)."""

    def __init__(
        self,
        model_id: str = "Efficient-Large-Model/Sana_Sprint_0.6B_1024px_diffusers",
        subfolder: str = "vae",
        latent_channels: int = 32,
        stub: bool = False,
    ) -> None:
        super().__init__()
        self.stub = bool(stub)
        self.latent_channels = int(latent_channels)
        self.scaling_factor = 0.41407

        if self.stub:
            self.vae = _StubDCAE32x(latent_channels=latent_channels)
        else:
            from diffusers import AutoencoderDC

            self.vae = AutoencoderDC.from_pretrained(model_id, subfolder=subfolder)
            self.scaling_factor = float(getattr(self.vae.config, "scaling_factor", 0.41407))

        for p in self.vae.parameters():
            p.requires_grad = False
        self.vae.eval()

    @torch.no_grad()
    def encode(self, frames_01: torch.Tensor, micro_batch: int = 2) -> torch.Tensor:
        """Encode [B, 3, F, H, W] in [0, 1] -> [B, C_lat, F, H//32, W//32] in micro-batches."""
        b, c, f, h, w = frames_01.shape
        x = (frames_01 * 2.0 - 1.0).permute(0, 2, 1, 3, 4).reshape(b * f, c, h, w)
        if self.stub:
            z = self.vae.encode(x)
        else:
            mb = max(1, int(micro_batch))
            zs = [self.vae.encode(x[i : i + mb]).latent * self.scaling_factor for i in range(0, x.shape[0], mb)]
            z = torch.cat(zs, dim=0)
        _, cz, hz, wz = z.shape
        return z.reshape(b, f, cz, hz, wz).permute(0, 2, 1, 3, 4)

    def decode(self, latents: torch.Tensor, micro_batch: int = 2) -> torch.Tensor:
        """Decode [B, C_lat, F, Hl, Wl] -> [B, 3, F, Hl*32, Wl*32] in [0, 1]."""
        b, cz, f, hz, wz = latents.shape
        x = latents.permute(0, 2, 1, 3, 4).reshape(b * f, cz, hz, wz)
        if self.stub:
            rec = self.vae.decode(x)
        else:
            mb = max(1, int(micro_batch))

            def _dec(chunk: torch.Tensor) -> torch.Tensor:
                return self.vae.decode(chunk / self.scaling_factor).sample

            recs = []
            for i in range(0, x.shape[0], mb):
                chunk = x[i : i + mb]
                if torch.is_grad_enabled() and chunk.requires_grad:
                    recs.append(torch.utils.checkpoint.checkpoint(_dec, chunk, use_reentrant=False))
                else:
                    recs.append(_dec(chunk))
            rec = torch.cat(recs, dim=0)
        _, c, h, w = rec.shape
        return ((rec.reshape(b, f, c, h, w).permute(0, 2, 1, 3, 4) + 1.0) * 0.5).clamp(0.0, 1.0)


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


class ZeroInitCausalTemporalBlock(nn.Module):
    """1D Causal Temporal Self-Attention with Rolling KV-Cache and zero-init residual gate."""

    def __init__(self, d_model: int, n_heads: int = 8, max_cache_frames: int = 16) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.head_dim = d_model // n_heads
        self.max_cache_frames = int(max_cache_frames)

        self.norm = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, d_model * 3, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        self.gate = nn.Parameter(torch.zeros(1))

    def forward(
        self,
        x: torch.Tensor,
        kv_cache: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        """Apply causal temporal self-attention across [B, F, HW, D]."""
        b, f, hw, d = x.shape
        h_seq = self.norm(x).permute(0, 2, 1, 3).reshape(b * hw, f, d)  # [B*HW, F, D]
        q, k, v = self.qkv(h_seq).chunk(3, dim=-1)
        q = q.view(b * hw, f, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(b * hw, f, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(b * hw, f, self.n_heads, self.head_dim).transpose(1, 2)

        if kv_cache is not None:
            k_cat = torch.cat([kv_cache[0], k], dim=2)
            v_cat = torch.cat([kv_cache[1], v], dim=2)
        else:
            k_cat, v_cat = k, v

        k_len = k_cat.shape[2]
        past_len = k_len - f
        # Causal mask: query i (at global position past_len + i) attends to <= past_len + i
        q_idx = torch.arange(f, device=x.device).unsqueeze(1) + past_len
        k_idx = torch.arange(k_len, device=x.device).unsqueeze(0)
        causal_mask = k_idx <= q_idx  # [F, K_len]

        attn_out = F.scaled_dot_product_attention(q, k_cat, v_cat, attn_mask=causal_mask)
        attn_out = attn_out.transpose(1, 2).reshape(b * hw, f, d)
        out = self.out_proj(attn_out).reshape(b, hw, f, d).permute(0, 2, 1, 3)

        next_k = k_cat[:, :, -self.max_cache_frames :, :].detach()
        next_v = v_cat[:, :, -self.max_cache_frames :, :].detach()
        return x + torch.tanh(self.gate) * out, (next_k, next_v)


class UVEMultiCamConditioner(nn.Module):
    """Project forked Shared UVE tokens + vehicle kinematics + orbital cam pose into DiT conditioning."""

    def __init__(self, uve_dim: int = 256, d_model: int = 512, kin_dim: int = 6, cam_dim: int = 4) -> None:
        super().__init__()
        self.vis_proj = nn.Sequential(
            nn.LayerNorm(uve_dim),
            nn.Linear(uve_dim, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )
        self.kin_mlp = nn.Sequential(
            nn.Linear(kin_dim, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )
        self.cam_mlp = nn.Sequential(
            nn.Linear(cam_dim, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )

    def forward(
        self,
        uve_tokens: torch.Tensor,
        kinematics: torch.Tensor,
        cam_pose: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (cross_attn_cond [B, L, D], frame_mod_vec [B, F, D])."""
        b, f, _ = kinematics.shape
        vis_tok = self.vis_proj(uve_tokens)
        kin_vec = self.kin_mlp(kinematics)  # [B, F, D]
        if cam_pose is not None:
            cam_vec = self.cam_mlp(cam_pose).unsqueeze(1)  # [B, 1, D]
            kin_vec = kin_vec + cam_vec
            cond_seq = torch.cat([vis_tok, cam_vec], dim=1)
        else:
            cond_seq = vis_tok
        return cond_seq, kin_vec


def _pos_emb_2d(h: int, w: int, dim: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """2D sinusoidal spatial positional embedding [1, 1, H*W, dim]."""
    half = dim // 2
    ys = torch.arange(h, device=device, dtype=torch.float32)
    xs = torch.arange(w, device=device, dtype=torch.float32)
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")
    ey = _sinusoid_emb(gy.reshape(-1), half)
    ex = _sinusoid_emb(gx.reshape(-1), dim - half)
    return torch.cat([ey, ex], dim=-1).to(dtype).unsqueeze(0).unsqueeze(0)


class _LinearSpatialDiTBlock(nn.Module):
    """SANA-style spatial Linear Attention + Multi-Cam Cross-Attention + 3x3 MixFFN."""

    def __init__(self, d_model: int, n_heads: int = 8) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, d_model * 3, bias=False)
        self.proj = nn.Linear(d_model, d_model)
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads

        self.norm_ca = nn.LayerNorm(d_model)
        self.ca = nn.MultiheadAttention(d_model, n_heads, batch_first=True)
        self.norm_mlp = nn.LayerNorm(d_model)
        self.adaln = nn.Sequential(nn.SiLU(), nn.Linear(d_model, d_model * 4))
        self.fc1 = nn.Linear(d_model, d_model * 4)
        self.dwconv = nn.Conv2d(d_model * 4, d_model * 4, kernel_size=3, padding=1, groups=d_model * 4)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(d_model * 4, d_model)

    def _linear_attn(self, x_bf_hw_d: torch.Tensor) -> torch.Tensor:
        b, f, hw, d = x_bf_hw_d.shape
        x_flat = x_bf_hw_d.reshape(b * f, hw, d)
        q, k, v = self.qkv(x_flat).chunk(3, dim=-1)
        q = F.relu(q.view(b * f, hw, self.n_heads, self.head_dim).transpose(1, 2)) + 1e-6
        k = F.relu(k.view(b * f, hw, self.n_heads, self.head_dim).transpose(1, 2)) + 1e-6
        v = v.view(b * f, hw, self.n_heads, self.head_dim).transpose(1, 2)
        # O(N) associative ReLU linear attention: Q * (K^T * V) / (Q * sum(K))
        kv = torch.matmul(k.transpose(-2, -1), v)
        z = torch.matmul(q, kv)
        denom = torch.matmul(q, k.sum(dim=-2, keepdim=True).transpose(-2, -1)).clamp(min=1e-6)
        out = (z / denom).transpose(1, 2).reshape(b * f, hw, d)
        return self.proj(out).reshape(b, f, hw, d)

    def forward(
        self,
        x: torch.Tensor,
        cond_seq: torch.Tensor,
        mod_vec: torch.Tensor,
        hw_shape: tuple[int, int] | None = None,
    ) -> torch.Tensor:
        b, f, hw, d = x.shape
        sh1, sc1, sh2, sc2 = [m.unsqueeze(2) for m in self.adaln(mod_vec).chunk(4, dim=-1)]
        x = x + self._linear_attn(self.norm1(x) * (1.0 + sc1) + sh1)
        ca_in = self.norm_ca(x).reshape(b, f * hw, d)
        ca_out, _ = self.ca(ca_in, cond_seq, cond_seq, need_weights=False)
        x = x + ca_out.reshape(b, f, hw, d)
        h = self.fc1(self.norm_mlp(x) * (1.0 + sc2) + sh2)
        if hw_shape is not None and hw_shape[0] * hw_shape[1] == hw:
            hl, wl = hw_shape
            h2d = h.reshape(b * f, hl, wl, -1).permute(0, 3, 1, 2)
            h = self.dwconv(h2d).permute(0, 2, 3, 1).reshape(b, f, hw, -1)
        x = x + self.fc2(self.act(h))
        return x


class SanaSelfForcingRealityView(nn.Module):
    """Chunked 1-3 Step SANA-Sprint Reality View Generator with Warm-Start & Causal KV-Cache."""

    def __init__(
        self,
        sana_model_id: str = "Efficient-Large-Model/Sana_Sprint_0.6B_1024px_diffusers",
        latent_channels: int = 32,
        uve_dim: int = 256,
        d_model: int = 512,
        depth: int = 8,
        n_heads: int = 8,
        chunk_frames: int = 6,
        max_cache_frames: int = 12,
        stub: bool = False,
    ) -> None:
        super().__init__()
        self.sana_model_id = sana_model_id
        self.latent_channels = int(latent_channels)
        self.d_model = int(d_model)
        self.chunk_frames = int(chunk_frames)
        self.stub = bool(stub)

        self.dcae = DCAE32xWrapper(model_id=sana_model_id, latent_channels=latent_channels, stub=stub)
        self.pretrained_sana = None
        self.sana_cond_proj = None
        self.sana_has_guidance = False
        if not self.stub:
            try:
                from diffusers import SanaTransformer2DModel
                from peft import LoraConfig, get_peft_model

                base_sana = SanaTransformer2DModel.from_pretrained(
                    sana_model_id,
                    subfolder="transformer",
                    torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
                )
                cap_dim = int(getattr(base_sana.config, "caption_channels", 2304))
                self.sana_has_guidance = bool(getattr(base_sana.config, "guidance_embeds", False))
                if hasattr(base_sana, "enable_gradient_checkpointing"):
                    base_sana.enable_gradient_checkpointing()
                lora_cfg = LoraConfig(
                    r=16,
                    lora_alpha=32,
                    lora_dropout=0.05,
                    target_modules=["to_q", "to_k", "to_v", "to_out.0"],
                )
                self.pretrained_sana = get_peft_model(base_sana, lora_cfg)
                self.sana_cond_proj = nn.Sequential(
                    nn.LayerNorm(d_model),
                    nn.Linear(d_model, cap_dim),
                )
            except Exception as exc:
                print(f"[RealityViewV2] SanaTransformer2DModel unavailable ({exc}); using standalone Linear-DiT.", flush=True)

        # Input concatenates current noisy latent + repeated warm-start anchor latent (2 * C)
        self.in_proj = nn.Conv2d(latent_channels * 2, d_model, kernel_size=1)
        self.conditioner = UVEMultiCamConditioner(uve_dim=uve_dim, d_model=d_model)
        self.time_mlp = nn.Sequential(nn.Linear(d_model, d_model), nn.SiLU(), nn.Linear(d_model, d_model))
        self.spatial_blocks = nn.ModuleList([_LinearSpatialDiTBlock(d_model, n_heads=n_heads) for _ in range(depth)])
        self.temporal_blocks = nn.ModuleList(
            [ZeroInitCausalTemporalBlock(d_model, n_heads=n_heads, max_cache_frames=max_cache_frames) for _ in range(depth)]
        )
        self.norm_out = nn.LayerNorm(d_model)
        self.out_proj = nn.Conv2d(d_model, latent_channels, kernel_size=1)
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

    def predict_chunk_velocity(
        self,
        z_noisy: torch.Tensor,
        t: torch.Tensor,
        uve_tokens: torch.Tensor,
        kinematics: torch.Tensor,
        prev_latent: torch.Tensor | None = None,
        cam_pose: torch.Tensor | None = None,
        kv_cache: list[tuple[torch.Tensor, torch.Tensor]] | None = None,
    ) -> tuple[torch.Tensor, list[tuple[torch.Tensor, torch.Tensor]]]:
        """Predict flow velocity [B, C, F, Hl, Wl] over a chunk while updating Rolling KV-Cache."""
        b, c, f, hl, wl = z_noisy.shape
        if prev_latent is None:
            anchor = torch.zeros_like(z_noisy)
        else:
            anchor = prev_latent[:, :, -1:, :, :].expand(-1, -1, f, -1, -1)

        cond_seq, kin_vec = self.conditioner(uve_tokens, kinematics, cam_pose=cam_pose)

        # 1. Pretrained SANA-Sprint 0.6B spatial prior (LoRA-adapted) when loaded
        v_base = None
        if self.pretrained_sana is not None and self.sana_cond_proj is not None:
            sana_dtype = next(self.pretrained_sana.parameters()).dtype
            z_bf = z_noisy.permute(0, 2, 1, 3, 4).reshape(b * f, c, hl, wl).to(sana_dtype)
            sana_cond = self.sana_cond_proj(cond_seq).unsqueeze(1).expand(-1, f, -1, -1).reshape(b * f, cond_seq.shape[1], -1).to(sana_dtype)
            t_bf = ((1.0 - t.float().clamp(0.0, 1.0)) * 1000.0).unsqueeze(1).expand(b, f).reshape(b * f).to(sana_dtype)
            sana_kwargs: dict[str, Any] = {
                "hidden_states": z_bf,
                "encoder_hidden_states": sana_cond,
                "timestep": t_bf,
                "return_dict": False,
            }
            if self.sana_has_guidance:
                sana_kwargs["guidance"] = torch.full((b * f,), 4.5, device=z_noisy.device, dtype=sana_dtype)
            v_sana = self.pretrained_sana(**sana_kwargs)[0].to(z_noisy.dtype)
            # Diffusers flow matching uses (z0 - z1); negate to align with Rectified Flow (z1 - z0)
            v_base = -v_sana.reshape(b, f, c, hl, wl).permute(0, 2, 1, 3, 4)

        # 2. Spatio-temporal warm-start + KV-Cache DiT refinement with 2D spatial + 1D temporal pos embeddings
        z_cat = torch.cat([z_noisy, anchor], dim=1).permute(0, 2, 1, 3, 4).reshape(b * f, c * 2, hl, wl)
        h = self.in_proj(z_cat).flatten(2).transpose(1, 2).reshape(b, f, hl * wl, self.d_model)
        h = h + _pos_emb_2d(hl, wl, self.d_model, h.device, h.dtype)
        t_pos = _sinusoid_emb(torch.arange(f, device=h.device, dtype=torch.float32), self.d_model).to(h.dtype)
        h = h + t_pos.unsqueeze(0).unsqueeze(2)

        t_vec = self.time_mlp(_sinusoid_emb(t, self.d_model)).unsqueeze(1)
        mod_vec = kin_vec + t_vec

        new_cache: list[tuple[torch.Tensor, torch.Tensor]] = []
        for idx, (s_blk, t_blk) in enumerate(zip(self.spatial_blocks, self.temporal_blocks)):
            h = s_blk(h, cond_seq, mod_vec, hw_shape=(hl, wl))
            blk_cache = kv_cache[idx] if kv_cache is not None and idx < len(kv_cache) else None
            h, next_kv = t_blk(h, kv_cache=blk_cache)
            new_cache.append(next_kv)

        h = self.norm_out(h).reshape(b * f, hl, wl, self.d_model).permute(0, 3, 1, 2)
        v_delta = self.out_proj(h).reshape(b, f, c, hl, wl).permute(0, 2, 1, 3, 4)
        v_pred = v_base + v_delta if v_base is not None else v_delta
        return v_pred, new_cache

    @torch.no_grad()
    def sample_chunk(
        self,
        uve_tokens: torch.Tensor,
        kinematics: torch.Tensor,
        prev_latent: torch.Tensor | None = None,
        cam_pose: torch.Tensor | None = None,
        kv_cache: list[tuple[torch.Tensor, torch.Tensor]] | None = None,
        num_steps: int = 2,
        warm_start_sigma: float = 0.35,
        latent_hw: tuple[int, int] = (14, 24),
    ) -> dict[str, Any]:
        """Generate a chunk of F frames via Warm-Start 1-3 step flow integration."""
        b, f, _ = kinematics.shape
        hl, wl = int(latent_hw[0]), int(latent_hw[1])
        device = uve_tokens.device
        dtype = uve_tokens.dtype
        noise = torch.randn(b, self.latent_channels, f, hl, wl, device=device, dtype=dtype)

        if prev_latent is not None:
            base = prev_latent[:, :, -1:, :, :].expand(-1, -1, f, -1, -1).to(dtype)
            t_start = 1.0 - float(warm_start_sigma)
            z = t_start * base + float(warm_start_sigma) * noise
        else:
            t_start = 0.0
            z = noise

        steps = max(1, int(num_steps))
        dt = (1.0 - t_start) / steps
        next_cache = kv_cache
        for s in range(steps):
            t_val = torch.full((b,), t_start + s * dt, device=device, dtype=dtype)
            v_pred, step_cache = self.predict_chunk_velocity(
                z, t_val, uve_tokens, kinematics, prev_latent=prev_latent, cam_pose=cam_pose, kv_cache=kv_cache
            )
            z = z + dt * v_pred
            if s == steps - 1:
                next_cache = step_cache

        frames = self.dcae.decode(z)
        return {
            "frames": frames,
            "latents": z,
            "last_latent": z[:, :, -1:, :, :].detach(),
            "kv_cache": next_cache,
        }

    def compute_meanflow_loss(
        self,
        gt_frames_01: torch.Tensor,
        uve_tokens: torch.Tensor,
        kinematics: torch.Tensor,
        prev_latent: torch.Tensor | None = None,
        cam_pose: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Stage 1 flow-matching + warm-start alignment loss over [B, 3, F, H, W] drone targets."""
        z1 = self.dcae.encode(gt_frames_01).to(uve_tokens.dtype)
        z0 = torch.randn_like(z1)
        b = z1.shape[0]
        t = torch.rand(b, device=z1.device, dtype=z1.dtype)
        tb = t.view(b, 1, 1, 1, 1)
        zt = (1.0 - tb) * z0 + tb * z1
        v_pred, _ = self.predict_chunk_velocity(zt, t, uve_tokens, kinematics, prev_latent=prev_latent, cam_pose=cam_pose)
        flow_loss = F.mse_loss(v_pred, z1 - z0)
        z_rec = zt + (1.0 - tb) * v_pred
        lat_l1 = F.l1_loss(z_rec, z1)
        loss = flow_loss + 0.25 * lat_l1
        return loss, {"flow_mse": float(flow_loss.item()), "lat_l1": float(lat_l1.item())}

    def compute_self_forcing_loss(
        self,
        gt_seq_frames_01: torch.Tensor,
        seq_uve_tokens: torch.Tensor,
        seq_kinematics: torch.Tensor,
        chunk_frames: int = 4,
        num_chunks: int = 2,
        num_steps: int = 2,
        warm_start_sigma: float = 0.35,
        cam_pose: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Stage 2 Self-Forcing rollout training: chunks condition on own predicted latents & KV-cache."""
        total_f = gt_seq_frames_01.shape[2]
        eff_chunks = min(num_chunks, max(1, total_f // chunk_frames))
        high_vram = (
            gt_seq_frames_01.is_cuda
            and (torch.cuda.get_device_properties(gt_seq_frames_01.device).total_memory / (1024.0 ** 3)) >= 70.0
        )
        dcae_mb = 6 if high_vram else 2
        use_ckpt = self.training and torch.is_grad_enabled() and not high_vram
        z_gt_all = self.dcae.encode(gt_seq_frames_01[:, :, : eff_chunks * chunk_frames], micro_batch=dcae_mb).to(seq_uve_tokens.dtype)

        prev_lat: torch.Tensor | None = None
        kv_cache: list[tuple[torch.Tensor, torch.Tensor]] | None = None
        lat_losses: list[torch.Tensor] = []
        pixel_losses: list[torch.Tensor] = []

        for ck in range(eff_chunks):
            s0 = ck * chunk_frames
            s1 = s0 + chunk_frames
            z_tgt = z_gt_all[:, :, s0:s1]
            u_ck = seq_uve_tokens[:, ck] if seq_uve_tokens.dim() == 4 else seq_uve_tokens
            k_ck = seq_kinematics[:, s0:s1]
            b, c, f, hl, wl = z_tgt.shape
            noise = torch.randn_like(z_tgt)

            if prev_lat is not None:
                t_start = 1.0 - float(warm_start_sigma)
                z = t_start * prev_lat.expand(-1, -1, f, -1, -1) + float(warm_start_sigma) * noise
            else:
                t_start = 0.0
                z = noise

            dt = (1.0 - t_start) / max(1, num_steps)
            for st in range(max(1, num_steps)):
                t_val = torch.full((b,), t_start + st * dt, device=z.device, dtype=z.dtype)
                if use_ckpt:
                    step_cache_box: list = []

                    def _step_fn(
                        z_in: torch.Tensor,
                        t_in: torch.Tensor,
                        u_in: torch.Tensor,
                        k_in: torch.Tensor,
                        ck_kv=kv_cache,
                        ck_prev=prev_lat,
                    ) -> torch.Tensor:
                        vp, sc = self.predict_chunk_velocity(
                            z_in, t_in, u_in, k_in, prev_latent=ck_prev, cam_pose=cam_pose, kv_cache=ck_kv
                        )
                        step_cache_box.clear()
                        step_cache_box.append(sc)
                        return vp

                    v_pred = torch.utils.checkpoint.checkpoint(_step_fn, z, t_val, u_ck, k_ck, use_reentrant=False)
                    step_cache = step_cache_box[0] if step_cache_box else kv_cache
                else:
                    v_pred, step_cache = self.predict_chunk_velocity(
                        z, t_val, u_ck, k_ck, prev_latent=prev_lat, cam_pose=cam_pose, kv_cache=kv_cache
                    )
                z = z + dt * v_pred
                if st == max(1, num_steps) - 1:
                    kv_cache = step_cache

            lat_losses.append(F.smooth_l1_loss(z, z_tgt))
            if ck == eff_chunks - 1:
                pred_rgb = self.dcae.decode(z, micro_batch=dcae_mb)
                pixel_losses.append(F.l1_loss(pred_rgb, gt_seq_frames_01[:, :, s0:s1].to(pred_rgb.dtype)))
            prev_lat = z[:, :, -1:, :, :].detach()

        lat_l = torch.stack(lat_losses).mean()
        pix_l = torch.stack(pixel_losses).mean() if pixel_losses else torch.zeros((), device=lat_l.device)
        total = lat_l + 0.5 * pix_l
        return total, {"sf_lat_l1": float(lat_l.item()), "sf_pix_l1": float(pix_l.item())}

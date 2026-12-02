"""Module 1b: SimpleBEV Projective Lifting + SE(3) Temporal BEV + Raw Front-Cam TL CNN + Dice+Focal Loss."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.common.geometry import (
    BEV_GRID_SIZE,
    BEV_OUT_SIZE,
    BEV_SEM_CHANNELS,
    BEV_X_RANGE,
    BEV_Y_RANGE,
    BEV_Z_RANGE,
    VOXEL_Z_BINS,
    CameraCalibration,
    load_sensor_rig,
)


class SimpleBEVProjector(nn.Module):
    """Exact geometric 3D voxel -> 2D multi-camera bilinear projection with optional BEVDepth lifting."""

    DEPTH_MIN_M = 1.0
    DEPTH_MAX_M = 52.0

    def __init__(
        self,
        in_channels: int = 256,
        bev_channels: int = 96,
        grid_size: int = BEV_GRID_SIZE,
        z_levels: tuple[float, ...] = (0.25, 0.75, 1.25, 1.75, 2.25, 2.75, 3.25, 3.75),
        x_range: tuple[float, float] = BEV_X_RANGE,
        y_range: tuple[float, float] = BEV_Y_RANGE,
        calibs: list[CameraCalibration] | None = None,
        lift_channels: int = 64,
        depth_bins: int = 32,
        use_depth_lifting: bool = False,
    ) -> None:
        super().__init__()
        self.grid_size = grid_size
        self.nz = len(z_levels)
        self.depth_bins = depth_bins
        self.use_depth_lifting = use_depth_lifting
        self._last_depth_logits: torch.Tensor | None = None
        if calibs is None:
            calibs, _ = load_sensor_rig("configs/sensors.yaml", preset="bench2drive_6cam")

        # Build [Z, G, G, 3] metric ego voxel centers matching bev_targets.py row/col convention
        xs = torch.linspace(x_range[1], x_range[0], grid_size)  # row 0 = +x_max ahead
        ys = torch.linspace(y_range[1], y_range[0], grid_size)  # col 0 = +y_max left
        zs = torch.tensor(z_levels, dtype=torch.float32)
        gz, gx, gy = torch.meshgrid(zs, xs, ys, indexing="ij")
        voxels = torch.stack([gx, gy, gz, torch.ones_like(gx)], dim=-1)  # [Z, G, G, 4]

        grids = []
        valids = []
        dbins = []
        log_min = float(torch.log(torch.tensor(self.DEPTH_MIN_M)))
        log_max = float(torch.log(torch.tensor(self.DEPTH_MAX_M)))
        for calib in calibs:
            T = torch.from_numpy(calib.T_cam_from_ego).float()  # [4, 4]
            K = torch.from_numpy(calib.K).float()               # [3, 3]
            p_cam = torch.einsum("ij,zhwj->zhwi", T, voxels)[..., :3]
            depth = p_cam[..., 2]
            safe_z = torch.clamp(depth, min=0.2)
            proj = torch.einsum("ij,zhwj->zhwi", K, p_cam / safe_z.unsqueeze(-1))
            u, v = proj[..., 0], proj[..., 1]

            w_px = float(calib.width - 1)
            h_px = float(calib.height - 1)
            valid = (depth > 0.5) & (u >= 0.0) & (u <= w_px) & (v >= 0.0) & (v <= h_px)
            gx_norm = 2.0 * u / w_px - 1.0
            gy_norm = 2.0 * v / h_px - 1.0
            grid_uv = torch.stack([gx_norm.clamp(-2.0, 2.0), gy_norm.clamp(-2.0, 2.0)], dim=-1)
            d_clamped = depth.clamp(self.DEPTH_MIN_M, self.DEPTH_MAX_M - 1e-4)
            d_bin = ((torch.log(d_clamped) - log_min) / max(1e-6, log_max - log_min) * depth_bins).long().clamp(0, depth_bins - 1)
            grids.append(grid_uv)
            valids.append(valid.float())
            dbins.append(d_bin)

        self.register_buffer("proj_grid", torch.stack(grids, dim=0), persistent=False)        # [N_cam, Z, G, G, 2]
        self.register_buffer("proj_valid", torch.stack(valids, dim=0), persistent=False)      # [N_cam, Z, G, G]
        self.register_buffer("proj_depth_bin", torch.stack(dbins, dim=0), persistent=False)   # [N_cam, Z, G, G]

        # Compress camera channels before 3D grid_sample -> low VRAM even at 72x128 stride-4
        self.lift_channels = min(lift_channels, in_channels)
        self.pre_proj = (
            nn.Conv2d(in_channels, self.lift_channels, kernel_size=1, bias=False)
            if in_channels != self.lift_channels
            else nn.Identity()
        )
        if use_depth_lifting:
            self.depth_head = nn.Sequential(
                nn.Conv2d(self.lift_channels, self.lift_channels, kernel_size=3, padding=1, bias=False),
                nn.GroupNorm(8, self.lift_channels),
                nn.GELU(),
                nn.Conv2d(self.lift_channels, depth_bins, kernel_size=1),
            )
        else:
            self.depth_head = None

        self.collapse_z = nn.Sequential(
            nn.Conv2d(self.lift_channels * self.nz, bev_channels, kernel_size=1, bias=False),
            nn.GroupNorm(8, bev_channels),
            nn.GELU(),
        )

    def forward(self, cam_feats: torch.Tensor) -> torch.Tensor:
        """Lift [B, N_cam, C, Hf, Wf] into exact metric BEV feature map [B, bev_channels, G, G]."""
        b, n_cam, c, hf, wf = cam_feats.shape
        g = self.grid_size
        feats_low = self.pre_proj(cam_feats.reshape(b * n_cam, c, hf, wf)).reshape(b, n_cam, self.lift_channels, hf, wf)

        depth_probs = None
        if self.depth_head is not None:
            d_logits = self.depth_head(feats_low.reshape(b * n_cam, self.lift_channels, hf, wf))
            self._last_depth_logits = d_logits.reshape(b, n_cam, self.depth_bins, hf, wf)
            depth_probs = torch.softmax(self._last_depth_logits.float(), dim=2).to(dtype=cam_feats.dtype)
        else:
            self._last_depth_logits = None

        # Chunk batch slices so grid_sample stays well below cuDNN INT32 element limit
        chunk_b = 16
        weighted_chunks = []
        v_base = self.proj_valid[:n_cam].view(1, n_cam, 1, self.nz, g, g).to(dtype=cam_feats.dtype)
        for bs in range(0, b, chunk_b):
            be = min(b, bs + chunk_b)
            cb = be - bs
            cbn = cb * n_cam
            f_chunk = feats_low[bs:be].reshape(cbn, self.lift_channels, hf, wf).contiguous()
            g_chunk = (
                self.proj_grid[:n_cam]
                .unsqueeze(0)
                .expand(cb, -1, -1, -1, -1, -1)
                .reshape(cbn, self.nz * g, g, 2)
                .to(dtype=cam_feats.dtype)
                .contiguous()
            )
            s_c = F.grid_sample(
                f_chunk, g_chunk, mode="bilinear", padding_mode="zeros", align_corners=True
            ).reshape(cb, n_cam, self.lift_channels, self.nz, g, g)
            v_c = v_base
            if depth_probs is not None:
                d_s = F.grid_sample(
                    depth_probs[bs:be].reshape(cbn, self.depth_bins, hf, wf).contiguous(),
                    g_chunk,
                    mode="bilinear",
                    padding_mode="zeros",
                    align_corners=True,
                ).reshape(cb, n_cam, self.depth_bins, self.nz, g, g)
                idx = self.proj_depth_bin[:n_cam].view(1, n_cam, 1, self.nz, g, g).expand(cb, n_cam, 1, self.nz, g, g)
                w_d = torch.gather(d_s, 2, idx).clamp(0.0, 1.0)
                v_c = v_c * (0.25 + 1.5 * w_d)
            weighted_chunks.append((s_c * v_c).sum(dim=1))
        weighted = torch.cat(weighted_chunks, dim=0)

        denom = self.proj_valid[:n_cam].sum(dim=0).clamp(min=1.0).view(1, 1, self.nz, g, g).to(dtype=cam_feats.dtype)
        bev_3d = weighted / denom

        return self.collapse_z(bev_3d.reshape(b, self.lift_channels * self.nz, g, g))


class _ResBlock2d(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(8, channels),
            nn.GELU(),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(8, channels),
        )
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(x + self.block(x))


class BEVResUNet(nn.Module):
    """Multi-scale 128x128 BEV UNet with 256x256 Coarse-to-Fine semantics & FlashOcc Z=8 voxels."""

    def __init__(
        self,
        in_channels: int = 97,
        hidden: int = 96,
        sem_channels: int = BEV_SEM_CHANNELS,
        voxel_z_bins: int = VOXEL_Z_BINS,
        out_size: int = BEV_OUT_SIZE,
    ) -> None:
        super().__init__()
        self.out_size = out_size
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, hidden, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(8, hidden),
            nn.GELU(),
            _ResBlock2d(hidden),
        )
        self.down1 = nn.Sequential(nn.Conv2d(hidden, hidden, 3, stride=2, padding=1), nn.GELU(), _ResBlock2d(hidden))
        self.down2 = nn.Sequential(nn.Conv2d(hidden, hidden, 3, stride=2, padding=1), nn.GELU(), _ResBlock2d(hidden))
        self.up2 = nn.ConvTranspose2d(hidden, hidden, kernel_size=4, stride=2, padding=1)
        self.merge1 = _ResBlock2d(hidden)
        self.up1 = nn.ConvTranspose2d(hidden, hidden, kernel_size=4, stride=2, padding=1)
        self.merge0 = _ResBlock2d(hidden)

        # Lightweight Coarse-to-Fine 2x upsampler (128x128 -> 256x256, ~1.5 ms FP16)
        self.sem_up = nn.Sequential(
            nn.ConvTranspose2d(hidden, 32, kernel_size=4, stride=2, padding=1, bias=False),
            nn.GroupNorm(8, 32),
            nn.GELU(),
            nn.Conv2d(32, sem_channels, kernel_size=3, padding=1),
        )
        self.vel_head = nn.Conv2d(hidden, 2, kernel_size=3, padding=1)
        self.voxel_head = nn.Conv2d(hidden, voxel_z_bins, kernel_size=1)
        nn.init.constant_(self.sem_up[-1].bias, -2.5)
        nn.init.constant_(self.voxel_head.bias, -2.5)

    def forward(
        self, bev_and_nav: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        x0 = self.stem(bev_and_nav)      # [B, H, 128, 128]
        x1 = self.down1(x0)              # [B, H, 64, 64]
        x2 = self.down2(x1)              # [B, H, 32, 32]
        u1 = self.merge1(x1 + self.up2(x2))
        u0 = self.merge0(x0 + self.up1(u1))
        sem_logits = self.sem_up(u0)     # [B, 5, 256, 256]
        if sem_logits.shape[-1] != self.out_size:
            sem_logits = F.interpolate(sem_logits, size=(self.out_size, self.out_size), mode="bilinear", align_corners=False)
        return u0, sem_logits, self.vel_head(u0), self.voxel_head(u0)


class TrafficLightHazardHead(nn.Module):
    """Fuses High-Res (1024x576) Front-Cam 2D Heatmaps + Vector Space for Traffic Lights, Signs & Hazards."""

    def __init__(self, d_model: int = 256, n_heads: int = 8, in_feat_dim: int | None = None) -> None:
        super().__init__()
        self.d_model = d_model
        feat_in = in_feat_dim or d_model
        self.front_feat_proj = (
            nn.Conv2d(feat_in, d_model, kernel_size=1, bias=False) if feat_in != d_model else nn.Identity()
        )
        # High-resolution CNN operating directly on upper 62% of 1024x576 front camera RGB
        self.front_tl_cnn = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=5, stride=2, padding=2, bias=False),
            nn.GroupNorm(8, 32),
            nn.GELU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GroupNorm(8, 64),
            nn.GELU(),
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GroupNorm(8, 128),
            nn.GELU(),
            nn.Conv2d(128, d_model, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GroupNorm(8, d_model),
            nn.GELU(),
        )
        # Explicit 2D spatial heatmaps on high-res front camera for [GREEN, YELLOW, RED] bulbs & pedestrians
        self.tl_2d_head = nn.Conv2d(d_model, 3, kernel_size=1)
        self.ped_2d_head = nn.Conv2d(d_model, 1, kernel_size=1)
        nn.init.constant_(self.tl_2d_head.bias, -3.0)
        nn.init.constant_(self.ped_2d_head.bias, -3.0)
        self.tl_hm_fuse = nn.Linear(3, 4)
        nn.init.zeros_(self.tl_hm_fuse.weight)
        nn.init.zeros_(self.tl_hm_fuse.bias)

        # 3 learned perception tokens: [0]=TL, [1]=Traffic Sign, [2]=Hazard
        self.sem_queries = nn.Parameter(torch.randn(1, 3, d_model) * 0.02)
        self.norm_q = nn.LayerNorm(d_model)
        self.cross_attn = nn.MultiheadAttention(d_model, n_heads, batch_first=True)
        self.norm_out = nn.LayerNorm(d_model)

        self.tl_head = nn.Sequential(
            nn.Linear(d_model * 2, d_model // 2),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(d_model // 2, 4),  # 0=none, 1=green, 2=yellow, 3=red
        )
        self.tl_dist_head = nn.Sequential(
            nn.Linear(d_model * 2, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, 1),
        )
        self.sign_head = nn.Sequential(
            nn.Linear(d_model * 2, d_model // 2),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(d_model // 2, 5),  # 0=none, 1=stop, 2=construction, 3=speed_limit, 4=yield
        )
        self.sign_dist_head = nn.Sequential(
            nn.Linear(d_model * 2, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, 1),
        )
        self.hazard_head = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(d_model // 2, 2),  # [obstacle_in_path, pedestrian_near]
        )

    def forward(
        self,
        vs_tokens: torch.Tensor,
        front_cam_feats: torch.Tensor | None = None,
        front_rgb: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        b = vs_tokens.shape[0]
        kv_list = [vs_tokens]
        if front_cam_feats is not None:
            f_front = self.front_feat_proj(front_cam_feats)
            if f_front.shape[-2] > 18 or f_front.shape[-1] > 32:
                f_front = F.adaptive_avg_pool2d(f_front, (12, 20))
            kv_list.append(f_front.flatten(2).transpose(1, 2))

        if front_rgb is not None:
            # Upper 62% of front camera where traffic lights & roadside signs live
            h_crop = max(32, int(front_rgb.shape[-2] * 0.62))
            tl_map = self.front_tl_cnn(front_rgb[:, :, :h_crop, :])
            tl_2d_logits = self.tl_2d_head(tl_map)
            ped_2d_logits = self.ped_2d_head(tl_map)
            tl_pooled = tl_map.amax(dim=(-2, -1)) * 0.65 + tl_map.mean(dim=(-2, -1)) * 0.35
            tl_grid = F.adaptive_max_pool2d(tl_map, (6, 16)) * 0.6 + F.adaptive_avg_pool2d(tl_map, (6, 16)) * 0.4
            kv_list.append(tl_grid.flatten(2).transpose(1, 2))
            tl_hm_peak = torch.sigmoid(tl_2d_logits).amax(dim=(-2, -1))
        else:
            tl_pooled = torch.zeros(b, vs_tokens.shape[-1], device=vs_tokens.device, dtype=vs_tokens.dtype)
            tl_2d_logits = torch.zeros(b, 3, 8, 16, device=vs_tokens.device, dtype=vs_tokens.dtype)
            ped_2d_logits = torch.zeros(b, 1, 8, 16, device=vs_tokens.device, dtype=vs_tokens.dtype)
            tl_hm_peak = torch.zeros(b, 3, device=vs_tokens.device, dtype=vs_tokens.dtype)

        kv = torch.cat(kv_list, dim=1)
        q = self.norm_q(self.sem_queries.expand(b, -1, -1))
        out, _ = self.cross_attn(q, kv, kv, need_weights=False)
        sem_tokens = self.norm_out(self.sem_queries.expand(b, -1, -1) + out)

        tl_feat = torch.cat([sem_tokens[:, 0], tl_pooled], dim=-1)
        sign_feat = torch.cat([sem_tokens[:, 1], tl_pooled], dim=-1)
        haz_tok = sem_tokens[:, 2]
        return {
            "tl_logits": self.tl_head(tl_feat) + self.tl_hm_fuse(tl_hm_peak),
            "tl_dist": F.softplus(self.tl_dist_head(tl_feat)),
            "sign_logits": self.sign_head(sign_feat),
            "sign_dist": F.softplus(self.sign_dist_head(sign_feat)),
            "hazard_logits": self.hazard_head(haz_tok),
            "semantic_tokens": sem_tokens,
            "tl_2d_logits": tl_2d_logits,
            "ped_2d_logits": ped_2d_logits,
        }


class BEVTemporalFusion(nn.Module):
    """Warps prior BEV feature maps into the current ego frame via SE(3) odometry + gated fusion."""

    def __init__(
        self,
        bev_channels: int = 128,
        grid_size: int = BEV_GRID_SIZE,
        max_frames: int = 4,
        x_range: tuple[float, float] = BEV_X_RANGE,
        y_range: tuple[float, float] = BEV_Y_RANGE,
    ) -> None:
        super().__init__()
        self.grid_size = grid_size
        self.max_frames = max_frames
        self.x_range = x_range
        self.y_range = y_range

        xs = torch.linspace(x_range[1], x_range[0], grid_size)
        ys = torch.linspace(y_range[1], y_range[0], grid_size)
        gx, gy = torch.meshgrid(xs, ys, indexing="ij")
        # [G, G, 4] homogeneous ground points in current ego frame
        pts = torch.stack([gx, gy, torch.zeros_like(gx), torch.ones_like(gx)], dim=-1)
        self.register_buffer("bev_pts_homo", pts, persistent=False)

        self.gate_conv = nn.Sequential(
            nn.Conv2d(bev_channels * 2, bev_channels, kernel_size=3, padding=1),
            nn.Sigmoid(),
        )
        self.fuse_conv = nn.Sequential(
            nn.Conv2d(bev_channels * 2, bev_channels, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(8, bev_channels),
            nn.GELU(),
        )
        self._prev_bev: torch.Tensor | None = None

    def reset(self) -> None:
        self._prev_bev = None

    def warp_bev(self, prev_bev: torch.Tensor, T_curr_from_prev: torch.Tensor) -> torch.Tensor:
        """Warp prev_bev [B, C, G, G] into current ego frame given T_curr_from_prev [B, 4, 4]."""
        b = prev_bev.shape[0]
        T_prev_from_curr = torch.linalg.inv(T_curr_from_prev.float())  # [B, 4, 4]
        pts = self.bev_pts_homo.to(device=prev_bev.device, dtype=torch.float32)
        p_prev = torch.einsum("bij,hwj->bhwi", T_prev_from_curr, pts)

        x_min, x_max = self.x_range
        y_min, y_max = self.y_range
        # Map x_prev -> grid_y (row 0=+x_max -> -1, row G-1=+x_min -> +1)
        # Map y_prev -> grid_x (col 0=+y_max -> -1, col G-1=+y_min -> +1)
        grid_y = 2.0 * (x_max - p_prev[..., 0]) / (x_max - x_min) - 1.0
        grid_x = 2.0 * (y_max - p_prev[..., 1]) / (y_max - y_min) - 1.0
        grid = torch.stack([grid_x, grid_y], dim=-1).to(dtype=prev_bev.dtype)
        return F.grid_sample(prev_bev, grid, mode="bilinear", padding_mode="zeros", align_corners=True)

    def fuse_pair(self, prev_bev: torch.Tensor, curr_bev: torch.Tensor, T_curr_from_prev: torch.Tensor) -> torch.Tensor:
        warped = self.warp_bev(prev_bev, T_curr_from_prev)
        cat = torch.cat([curr_bev, warped], dim=1)
        g = self.gate_conv(cat)
        return curr_bev + g * self.fuse_conv(cat)

    def fuse_sequence(self, bev_seq: torch.Tensor, rel_poses_step: torch.Tensor) -> torch.Tensor:
        """Sequentially warp & fuse [B, T, C, G, G] over T frames."""
        state = bev_seq[:, 0]
        for t in range(1, bev_seq.shape[1]):
            state = self.fuse_pair(state, bev_seq[:, t], rel_poses_step[:, t])
        return state

    def step_streaming(self, curr_bev: torch.Tensor, T_curr_from_prev: torch.Tensor | None = None) -> torch.Tensor:
        if self._prev_bev is None or T_curr_from_prev is None:
            self._prev_bev = curr_bev.detach()
            return curr_bev
        fused = self.fuse_pair(self._prev_bev.to(curr_bev.dtype), curr_bev, T_curr_from_prev)
        self._prev_bev = curr_bev.detach()
        return fused


class TemporalMemoryQueue(nn.Module):
    """Backward-compatible wrapper preserving .reset() and .step_streaming() signatures."""

    def __init__(self, bev_fusion: BEVTemporalFusion) -> None:
        super().__init__()
        self.bev_fusion = bev_fusion

    def reset(self) -> None:
        self.bev_fusion.reset()

    def step_streaming(
        self,
        curr_tokens: torch.Tensor,
        ref_points: torch.Tensor | None = None,
        T_curr_from_prev: torch.Tensor | None = None,
    ) -> torch.Tensor:
        # Tokens are already temporally fused via BEVTemporalFusion inside VectorSpaceEncoder
        return curr_tokens


def expand_legacy_bev_state_dict(
    state: dict[str, torch.Tensor],
    target_sem_channels: int = BEV_SEM_CHANNELS,
) -> dict[str, torch.Tensor]:
    """Expand 5-channel BEV semantic output layer weights/bias to target_sem_channels (preserving 0..4)."""
    out = dict(state)
    for k, v in list(out.items()):
        if k.endswith("bev_unet.sem_up.3.weight") and v.dim() == 4 and v.shape[0] < target_sem_channels:
            c_old = v.shape[0]
            new_w = torch.randn((target_sem_channels, *v.shape[1:]), dtype=v.dtype, device=v.device) * 0.02
            new_w[:c_old].copy_(v)
            out[k] = new_w
        elif k.endswith("bev_unet.sem_up.3.bias") and v.dim() == 1 and v.shape[0] < target_sem_channels:
            c_old = v.shape[0]
            new_b = torch.full((target_sem_channels,), -2.5, dtype=v.dtype, device=v.device)
            new_b[:c_old].copy_(v)
            out[k] = new_b
    return out


def _bev_focal_plus_dice_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    pos_weights: torch.Tensor,
    gamma: float = 2.0,
    dice_weights: torch.Tensor | None = None,
) -> torch.Tensor:
    """Scale-invariant per-channel balanced pos-BCE + neg-Focal + 2.0 * Soft-Dice loss."""
    del pos_weights  # signature preserved; pos normalization is scale-invariant per channel
    bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    probs = torch.sigmoid(logits)
    pos_mask = (targets > 0.5).to(logits.dtype)
    neg_mask = 1.0 - pos_mask
    pos_cnt = pos_mask.sum(dim=(0, 2, 3))
    neg_cnt = neg_mask.sum(dim=(0, 2, 3))
    present = (pos_cnt >= 1.0).to(logits.dtype)

    pos_bce = (bce * pos_mask).sum(dim=(0, 2, 3)) / pos_cnt.clamp(min=1.0)
    neg_focal = ((probs ** gamma) * bce * neg_mask).sum(dim=(0, 2, 3)) / neg_cnt.clamp(min=1.0)
    focal_per_ch = 0.25 * pos_bce * present + 3.5 * neg_focal

    p_flat = probs.flatten(2)
    t_flat = targets.flatten(2)
    inter = (p_flat * t_flat).sum(dim=(0, 2))
    p_sum = p_flat.sum(dim=(0, 2))
    t_sum = t_flat.sum(dim=(0, 2))
    dice_per_ch = 1.0 - (2.0 * inter + 1.0) / (p_sum + t_sum + 1.0)

    if dice_weights is not None:
        w_d = dice_weights.to(device=dice_per_ch.device, dtype=dice_per_ch.dtype)
        focal_loss = (focal_per_ch * w_d).sum() / w_d.sum().clamp(min=1.0)
        dice_loss = (dice_per_ch * w_d * present).sum() / (w_d * present).sum().clamp(min=1.0)
    else:
        focal_loss = focal_per_ch.mean()
        dice_loss = (dice_per_ch * present).sum() / present.sum().clamp(min=1.0)
    return focal_loss + 2.0 * dice_loss


class VectorSpaceEncoder(nn.Module):
    """SimpleBEV Projective Lifting + SE(3) Temporal BEV + NavMap + High-Res Front-Cam TL/Sign Head."""

    def __init__(
        self,
        num_queries: int = 64,
        d_model: int = 256,
        n_layers: int = 3,
        n_heads: int = 8,
        num_cameras: int = 6,
        temporal_frames: int = 4,
        bev_bounds: dict | None = None,
        bev_grid_size: int = BEV_GRID_SIZE,
        bev_out_size: int = BEV_OUT_SIZE,
        voxel_z_bins: int = VOXEL_Z_BINS,
        in_feat_dim: int | None = None,
        lift_channels: int = 64,
        use_depth_lifting: bool = False,
    ) -> None:
        super().__init__()
        self.num_queries = num_queries
        self.d_model = d_model
        self.grid_size = bev_grid_size
        self.out_size = bev_out_size
        self.voxel_z_bins = voxel_z_bins
        self.bev_channels = 96
        feat_dim = in_feat_dim or d_model

        bounds = bev_bounds or {
            "x_min": BEV_X_RANGE[0],
            "x_max": BEV_X_RANGE[1],
            "y_min": BEV_Y_RANGE[0],
            "y_max": BEV_Y_RANGE[1],
        }
        x_range = (float(bounds["x_min"]), float(bounds["x_max"]))
        y_range = (float(bounds["y_min"]), float(bounds["y_max"]))

        # 8x8 BEV anchor grid centers matching pooled token coordinates [64, 3]
        side = max(4, int(round(num_queries ** 0.5)))
        xs = torch.linspace(x_range[1] - 4.0, x_range[0] + 4.0, side)
        ys = torch.linspace(y_range[1] - 3.0, y_range[0] + 3.0, side)
        gx, gy = torch.meshgrid(xs, ys, indexing="ij")
        anchors = torch.stack([gx, gy, torch.ones_like(gx)], dim=-1).reshape(-1, 3)
        if anchors.shape[0] < num_queries:
            anchors = torch.cat([anchors, anchors[: num_queries - anchors.shape[0]]], dim=0)
        self.register_buffer("ref_points_3d", anchors[:num_queries])
        self._token_side = side

        z_levels = tuple(float(0.25 + 0.5 * i) for i in range(voxel_z_bins))
        self.projector = SimpleBEVProjector(
            in_channels=feat_dim,
            bev_channels=self.bev_channels,
            grid_size=bev_grid_size,
            z_levels=z_levels,
            x_range=x_range,
            y_range=y_range,
            lift_channels=lift_channels,
            use_depth_lifting=use_depth_lifting,
        )
        self.bev_fusion = BEVTemporalFusion(
            bev_channels=self.bev_channels,
            grid_size=bev_grid_size,
            max_frames=temporal_frames,
            x_range=x_range,
            y_range=y_range,
        )
        self.temporal_queue = TemporalMemoryQueue(self.bev_fusion)
        self.bev_unet = BEVResUNet(
            in_channels=self.bev_channels + 1,
            hidden=self.bev_channels,
            sem_channels=BEV_SEM_CHANNELS,
            voxel_z_bins=voxel_z_bins,
            out_size=bev_out_size,
        )
        self.token_proj = nn.Linear(self.bev_channels, d_model)
        self.token_pos = nn.Parameter(torch.randn(1, num_queries, d_model) * 0.02)
        self.tl_hazard_head = TrafficLightHazardHead(d_model=d_model, n_heads=n_heads, in_feat_dim=feat_dim)

        self._last_bev_sem: torch.Tensor | None = None
        self._last_bev_vel: torch.Tensor | None = None
        self._last_voxel_occ: torch.Tensor | None = None

    @staticmethod
    def _compute_cam_xai_maps(cam_feats: torch.Tensor) -> torch.Tensor:
        """Compute [B, N_cam, Hf, Wf] normalized activation saliency maps for 6-cam XAI overlay."""
        b, n_cam, _, hf, wf = cam_feats.shape
        sal = cam_feats.pow(2).mean(dim=2).sqrt()  # [B, N_cam, Hf, Wf]
        flat = sal.reshape(b, -1)
        s_min = flat.min(dim=-1, keepdim=True)[0].view(b, 1, 1, 1)
        s_max = flat.max(dim=-1, keepdim=True)[0].view(b, 1, 1, 1)
        return (sal - s_min) / (s_max - s_min + 1e-6)

    def _bev_to_tokens(self, bev_feat: torch.Tensor) -> torch.Tensor:
        pooled = F.adaptive_avg_pool2d(bev_feat, (self._token_side, self._token_side))
        tok = self.token_proj(pooled.flatten(2).transpose(1, 2))  # [B, side*side, D]
        if tok.shape[1] < self.num_queries:
            tok = torch.cat([tok, tok[:, : self.num_queries - tok.shape[1]]], dim=1)
        tok = tok[:, : self.num_queries]
        return tok + self.token_pos

    def encode_single_frame(
        self,
        cam_feats: torch.Tensor,
        static_rays: torch.Tensor | None = None,
        return_attn: bool = False,
        nav_map: torch.Tensor | None = None,
        T_curr_from_prev: torch.Tensor | None = None,
        use_streaming_temporal: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        b = cam_feats.shape[0]
        bev_raw = self.projector(cam_feats)
        if use_streaming_temporal:
            bev_fused = self.bev_fusion.step_streaming(bev_raw, T_curr_from_prev=T_curr_from_prev)
        else:
            bev_fused = bev_raw

        if nav_map is None:
            nav = torch.zeros(b, 1, self.grid_size, self.grid_size, device=cam_feats.device, dtype=cam_feats.dtype)
        else:
            nav = nav_map.to(device=cam_feats.device, dtype=cam_feats.dtype)
            if nav.shape[-1] != self.grid_size:
                nav = F.interpolate(nav, size=(self.grid_size, self.grid_size), mode="nearest")

        bev_feat, bev_sem, bev_vel, vox_occ = self.bev_unet(torch.cat([bev_fused, nav], dim=1))
        self._last_bev_sem = bev_sem
        self._last_bev_vel = bev_vel
        self._last_voxel_occ = vox_occ
        tokens = self._bev_to_tokens(bev_feat)

        if not return_attn:
            return tokens
        return tokens, self._compute_cam_xai_maps(cam_feats)

    def forward(
        self,
        cam_feats: torch.Tensor,
        static_rays: torch.Tensor | None = None,
        rel_poses_step: torch.Tensor | None = None,
        return_attn: bool = False,
        nav_map: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        if cam_feats.dim() == 5:
            return self.encode_single_frame(
                cam_feats, static_rays, return_attn=return_attn, nav_map=nav_map
            )

        b, t_len, n_cam, c, hf, wf = cam_feats.shape
        if t_len > 1 and self.training:
            with torch.no_grad():
                bev_hist = self.projector(cam_feats[:, :-1].reshape(b * (t_len - 1), n_cam, c, hf, wf))
            bev_hist = bev_hist.reshape(b, t_len - 1, self.bev_channels, self.grid_size, self.grid_size)
            bev_curr = self.projector(cam_feats[:, -1]).unsqueeze(1)
            bev_seq = torch.cat([bev_hist, bev_curr], dim=1)
        else:
            bev_raw = self.projector(cam_feats.reshape(b * t_len, n_cam, c, hf, wf))
            bev_seq = bev_raw.reshape(b, t_len, self.bev_channels, self.grid_size, self.grid_size)
            if self.projector._last_depth_logits is not None:
                dl = self.projector._last_depth_logits
                self.projector._last_depth_logits = dl.reshape(b, t_len, *dl.shape[1:])[:, -1]

        if rel_poses_step is None:
            rel_poses_step = (
                torch.eye(4, device=cam_feats.device, dtype=torch.float32)
                .view(1, 1, 4, 4)
                .expand(b, t_len, 4, 4)
            )
        bev_fused = self.bev_fusion.fuse_sequence(bev_seq, rel_poses_step)

        if nav_map is None:
            nav = torch.zeros(b, 1, self.grid_size, self.grid_size, device=cam_feats.device, dtype=cam_feats.dtype)
        else:
            nav = nav_map.to(device=cam_feats.device, dtype=cam_feats.dtype)
            if nav.shape[-1] != self.grid_size:
                nav = F.interpolate(nav, size=(self.grid_size, self.grid_size), mode="nearest")

        bev_feat, bev_sem, bev_vel, vox_occ = self.bev_unet(torch.cat([bev_fused, nav], dim=1))
        self._last_bev_sem = bev_sem
        self._last_bev_vel = bev_vel
        self._last_voxel_occ = vox_occ
        tokens = self._bev_to_tokens(bev_feat)

        if return_attn:
            return tokens, self._compute_cam_xai_maps(cam_feats[:, -1])
        return tokens

    def predict_perception(
        self,
        vs_tokens: torch.Tensor,
        front_cam_feats: torch.Tensor | None = None,
        front_rgb: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Return 256x256 BEV semantics, 128x128 velocities, Z=8 3D Voxels, TL & Traffic Signs."""
        if self._last_bev_sem is not None and self._last_bev_sem.shape[0] == vs_tokens.shape[0]:
            bev_sem = self._last_bev_sem
            bev_vel = self._last_bev_vel
            vox_occ = self._last_voxel_occ
        else:
            b = vs_tokens.shape[0]
            bev_sem = torch.zeros(b, BEV_SEM_CHANNELS, self.out_size, self.out_size, device=vs_tokens.device, dtype=vs_tokens.dtype)
            bev_vel = torch.zeros(b, 2, self.grid_size, self.grid_size, device=vs_tokens.device, dtype=vs_tokens.dtype)
            vox_occ = torch.zeros(b, self.voxel_z_bins, self.grid_size, self.grid_size, device=vs_tokens.device, dtype=vs_tokens.dtype)

        tl_haz = self.tl_hazard_head(vs_tokens, front_cam_feats=front_cam_feats, front_rgb=front_rgb)
        out = {
            "bev_semantic_logits": bev_sem,
            "bev_velocity": bev_vel,
            "voxel_occ_logits": vox_occ,
            **tl_haz,
        }
        if self.projector._last_depth_logits is not None:
            out["depth_logits"] = self.projector._last_depth_logits
        return out

    def compute_perception_loss(
        self,
        perc_out: dict[str, torch.Tensor],
        batch: dict[str, torch.Tensor],
        loss_weights: dict[str, float] | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        w = loss_weights or {
            "bev_occ": 2.0,
            "bev_vel": 0.5,
            "voxel_occ": 1.0,
            "tl_ce": 1.8,
            "tl_dist": 0.25,
            "sign_ce": 1.2,
            "sign_dist": 0.20,
            "hazard_bce": 1.0,
            "depth_ce": 0.6,
            "tl_2d_hm": 1.5,
            "ped_2d_hm": 1.0,
        }
        sem_logits = perc_out["bev_semantic_logits"]
        device = sem_logits.device
        gt_sem = batch["bev_semantic"].to(device=device, dtype=sem_logits.dtype)
        if gt_sem.shape[1] < sem_logits.shape[1]:
            pad = torch.zeros(
                gt_sem.shape[0], sem_logits.shape[1] - gt_sem.shape[1], *gt_sem.shape[2:],
                device=device, dtype=gt_sem.dtype,
            )
            gt_sem = torch.cat([gt_sem, pad], dim=1)
        if gt_sem.shape[-2:] != sem_logits.shape[-2:]:
            gt_sem = F.interpolate(gt_sem, size=sem_logits.shape[-2:], mode="nearest")

        custom_pos_w = w.get("sem_pos_weights") if isinstance(w, dict) else None
        pos_vals = custom_pos_w if custom_pos_w is not None else [14.0, 28.0, 20.0, 1.5, 22.0, 14.0, 10.0, 16.0]
        pos_w = torch.tensor(pos_vals, device=device, dtype=gt_sem.dtype)[: sem_logits.shape[1]]
        dice_w = torch.tensor(
            [2.0, 2.5, 1.2, 1.0, 1.2, 1.5, 1.5, 1.5],
            device=device,
            dtype=gt_sem.dtype,
        )[: sem_logits.shape[1]]
        occ_loss = _bev_focal_plus_dice_loss(sem_logits, gt_sem, pos_w, dice_weights=dice_w)

        vel_pred = perc_out["bev_velocity"]
        gt_vel = batch["bev_velocity"].to(device=device, dtype=vel_pred.dtype)
        vel_mask = batch["bev_vel_mask"].to(device=device, dtype=vel_pred.dtype)
        if gt_vel.shape[-2:] != vel_pred.shape[-2:]:
            gt_vel = F.interpolate(gt_vel, size=vel_pred.shape[-2:], mode="nearest")
            vel_mask = F.interpolate(vel_mask, size=vel_pred.shape[-2:], mode="nearest")
        vel_err = F.smooth_l1_loss(vel_pred, gt_vel, reduction="none")
        vel_loss = (vel_err * vel_mask).sum() / (vel_mask.sum() * 2.0 + 1e-5)

        vox_logits = perc_out["voxel_occ_logits"]
        if "voxel_occ" in batch:
            gt_vox = batch["voxel_occ"].to(device=device, dtype=vox_logits.dtype)
            vox_w = torch.full((vox_logits.shape[1],), 3.0, device=device, dtype=vox_logits.dtype)
            vox_loss = _bev_focal_plus_dice_loss(vox_logits, gt_vox, vox_w)
        else:
            vox_loss = torch.zeros((), device=device, dtype=vox_logits.dtype)

        gt_tl = batch["traffic_light_state"].to(device=device, dtype=torch.long)
        tl_weights = torch.tensor([1.0, 1.8, 2.5, 2.5], device=device, dtype=perc_out["tl_logits"].dtype)
        tl_loss = F.cross_entropy(perc_out["tl_logits"], gt_tl, weight=tl_weights, label_smoothing=0.03)

        gt_tl_dist = batch["traffic_light_dist"].to(device=device, dtype=perc_out["tl_dist"].dtype)
        tl_valid = ((gt_tl > 0) & (gt_tl_dist.squeeze(-1) >= 0.0)).to(gt_tl_dist.dtype)
        dist_err = F.smooth_l1_loss(
            perc_out["tl_dist"].squeeze(-1), gt_tl_dist.squeeze(-1).clamp(min=0.0), reduction="none"
        )
        tl_dist_loss = (dist_err * tl_valid).sum() / (tl_valid.sum() + 1e-5)

        if "sign_state" in batch:
            gt_sign = batch["sign_state"].to(device=device, dtype=torch.long)
            sign_weights = torch.tensor([1.0, 6.0, 4.5, 4.5, 4.5], device=device, dtype=perc_out["sign_logits"].dtype)
            sign_loss = F.cross_entropy(perc_out["sign_logits"], gt_sign, weight=sign_weights, label_smoothing=0.0)
            gt_sign_dist = batch["sign_dist"].to(device=device, dtype=perc_out["sign_dist"].dtype)
            sign_valid = ((gt_sign > 0) & (gt_sign_dist.squeeze(-1) >= 0.0)).to(gt_sign_dist.dtype)
            s_err = F.smooth_l1_loss(
                perc_out["sign_dist"].squeeze(-1), gt_sign_dist.squeeze(-1).clamp(min=0.0), reduction="none"
            )
            sign_dist_loss = (s_err * sign_valid).sum() / (sign_valid.sum() + 1e-5)
        else:
            sign_loss = torch.zeros((), device=device, dtype=perc_out["sign_logits"].dtype)
            sign_dist_loss = torch.zeros((), device=device, dtype=perc_out["sign_dist"].dtype)

        gt_haz = batch["hazard_flags"].to(device=device, dtype=perc_out["hazard_logits"].dtype)
        haz_pos_w = torch.tensor([3.0, 5.0], device=device, dtype=perc_out["hazard_logits"].dtype)
        haz_loss = F.binary_cross_entropy_with_logits(perc_out["hazard_logits"], gt_haz, pos_weight=haz_pos_w)

        depth_loss = torch.zeros((), device=device, dtype=sem_logits.dtype)
        if "depth_logits" in perc_out and "depth_6cam_low" in batch:
            d_log = perc_out["depth_logits"]  # [B, N_cam, D_bins, Hf, Wf]
            gt_d = batch["depth_6cam_low"].to(device=device, dtype=torch.float32)  # [B, N_cam, Hd, Wd]
            bd, nd, dbins, h_d, w_d = d_log.shape
            if gt_d.shape[-2:] != (h_d, w_d):
                gt_d = F.interpolate(gt_d.reshape(bd * nd, 1, *gt_d.shape[-2:]), size=(h_d, w_d), mode="nearest").reshape(bd, nd, h_d, w_d)
            d_min = self.projector.DEPTH_MIN_M
            d_max = self.projector.DEPTH_MAX_M
            valid_d = (gt_d > 0.5) & (gt_d < 55.0)
            l_min = float(torch.log(torch.tensor(d_min)))
            l_max = float(torch.log(torch.tensor(d_max)))
            d_bins_gt = ((torch.log(gt_d.clamp(d_min, d_max - 1e-4)) - l_min) / max(1e-6, l_max - l_min) * dbins).long().clamp(0, dbins - 1)
            ce_raw = F.cross_entropy(d_log.permute(0, 1, 3, 4, 2).reshape(-1, dbins), d_bins_gt.reshape(-1), reduction="none")
            depth_loss = (ce_raw * valid_d.reshape(-1).float()).sum() / (valid_d.sum().float() + 1e-5)

        tl_2d_loss = torch.zeros((), device=device, dtype=sem_logits.dtype)
        if "tl_2d_logits" in perc_out and "tl_2d_hm" in batch:
            tl_2d_l = perc_out["tl_2d_logits"]
            gt_tl_2d = batch["tl_2d_hm"].to(device=device, dtype=tl_2d_l.dtype)
            if gt_tl_2d.shape[-2:] != tl_2d_l.shape[-2:]:
                gt_tl_2d = F.interpolate(gt_tl_2d, size=tl_2d_l.shape[-2:], mode="bilinear", align_corners=False)
            pos_w_2d = torch.full((tl_2d_l.shape[1],), 18.0, device=device, dtype=tl_2d_l.dtype)
            tl_2d_loss = _bev_focal_plus_dice_loss(tl_2d_l, gt_tl_2d, pos_w_2d)

        ped_2d_loss = torch.zeros((), device=device, dtype=sem_logits.dtype)
        if "ped_2d_logits" in perc_out and "ped_2d_hm" in batch:
            ped_2d_l = perc_out["ped_2d_logits"]
            gt_ped_2d = batch["ped_2d_hm"].to(device=device, dtype=ped_2d_l.dtype)
            if gt_ped_2d.shape[-2:] != ped_2d_l.shape[-2:]:
                gt_ped_2d = F.interpolate(gt_ped_2d, size=ped_2d_l.shape[-2:], mode="bilinear", align_corners=False)
            pos_w_p2d = torch.full((1,), 14.0, device=device, dtype=ped_2d_l.dtype)
            ped_2d_loss = _bev_focal_plus_dice_loss(ped_2d_l, gt_ped_2d, pos_w_p2d)

        total = (
            w.get("bev_occ", 2.0) * occ_loss
            + w.get("bev_vel", 0.5) * vel_loss
            + w.get("voxel_occ", 1.0) * vox_loss
            + w.get("tl_ce", 1.8) * tl_loss
            + w.get("tl_dist", 0.25) * tl_dist_loss
            + w.get("sign_ce", 1.2) * sign_loss
            + w.get("sign_dist", 0.20) * sign_dist_loss
            + w.get("hazard_bce", 1.0) * haz_loss
            + w.get("depth_ce", 0.6) * depth_loss
            + w.get("tl_2d_hm", 1.5) * tl_2d_loss
            + w.get("ped_2d_hm", 1.0) * ped_2d_loss
        )
        metrics = {
            "loss_perc": total.detach(),
            "loss_bev_occ": occ_loss.detach(),
            "loss_bev_vel": vel_loss.detach(),
            "loss_voxel_occ": vox_loss.detach(),
            "loss_tl": tl_loss.detach(),
            "loss_sign": sign_loss.detach(),
            "loss_haz": haz_loss.detach(),
            "loss_depth": depth_loss.detach(),
            "loss_tl_2d": tl_2d_loss.detach(),
            "loss_ped_2d": ped_2d_loss.detach(),
        }
        return total, metrics

"""Module 1b: SimpleBEV Projective Lifting + SE(3) Temporal BEV + Raw Front-Cam TL CNN + Dice+Focal Loss."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.geometry import (
    BEV_GRID_SIZE,
    BEV_X_RANGE,
    BEV_Y_RANGE,
    CameraCalibration,
    load_sensor_rig,
)


class SimpleBEVProjector(nn.Module):
    """Exact geometric 3D voxel -> 2D multi-camera bilinear projection (SimpleBEV lifting)."""

    def __init__(
        self,
        in_channels: int = 256,
        bev_channels: int = 128,
        grid_size: int = BEV_GRID_SIZE,
        z_levels: tuple[float, ...] = (0.3, 1.1, 1.9, 2.7),
        x_range: tuple[float, float] = BEV_X_RANGE,
        y_range: tuple[float, float] = BEV_Y_RANGE,
        calibs: list[CameraCalibration] | None = None,
    ) -> None:
        super().__init__()
        self.grid_size = grid_size
        self.nz = len(z_levels)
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
            # Clamp out-of-bounds grid coords cleanly (masked out by `valid`)
            grid_uv = torch.stack([gx_norm.clamp(-2.0, 2.0), gy_norm.clamp(-2.0, 2.0)], dim=-1)
            grids.append(grid_uv)
            valids.append(valid.float())

        self.register_buffer("proj_grid", torch.stack(grids, dim=0), persistent=False)    # [N_cam, Z, G, G, 2]
        self.register_buffer("proj_valid", torch.stack(valids, dim=0), persistent=False)  # [N_cam, Z, G, G]

        self.collapse_z = nn.Sequential(
            nn.Conv2d(in_channels * self.nz, bev_channels, kernel_size=1, bias=False),
            nn.GroupNorm(8, bev_channels),
            nn.GELU(),
        )

    def forward(self, cam_feats: torch.Tensor) -> torch.Tensor:
        """Lift [B, N_cam, C, Hf, Wf] into exact metric BEV feature map [B, bev_channels, G, G]."""
        b, n_cam, c, hf, wf = cam_feats.shape
        g = self.grid_size

        # Flatten [B * N_cam, C, Hf, Wf] and expand precomputed grids for F.grid_sample
        feats_flat = cam_feats.reshape(b * n_cam, c, hf, wf)
        grid = (
            self.proj_grid[:n_cam]
            .unsqueeze(0)
            .expand(b, -1, -1, -1, -1, -1)
            .reshape(b * n_cam, self.nz * g, g, 2)
            .to(dtype=cam_feats.dtype)
        )
        sampled = F.grid_sample(
            feats_flat, grid, mode="bilinear", padding_mode="zeros", align_corners=True
        )
        sampled = sampled.reshape(b, n_cam, c, self.nz, g, g)

        valid = self.proj_valid[:n_cam].unsqueeze(0).unsqueeze(2).to(dtype=cam_feats.dtype)  # [1, N, 1, Z, G, G]
        weighted = (sampled * valid).sum(dim=1)
        denom = valid.sum(dim=1).clamp(min=1.0)
        bev_3d = weighted / denom  # [B, C, Z, G, G]

        return self.collapse_z(bev_3d.reshape(b, c * self.nz, g, g))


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
    """Multi-scale 64x64 BEV encoder-decoder taking lifted features + navigation map channel."""

    def __init__(self, in_channels: int = 129, hidden: int = 128) -> None:
        super().__init__()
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

        self.sem_head = nn.Conv2d(hidden, 4, kernel_size=3, padding=1)  # veh, ped, obs, drivable
        self.vel_head = nn.Conv2d(hidden, 2, kernel_size=3, padding=1)  # vx, vy

    def forward(self, bev_and_nav: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x0 = self.stem(bev_and_nav)      # [B, H, 64, 64]
        x1 = self.down1(x0)              # [B, H, 32, 32]
        x2 = self.down2(x1)              # [B, H, 16, 16]
        u1 = self.merge1(x1 + self.up2(x2))
        u0 = self.merge0(x0 + self.up1(u1))
        return u0, self.sem_head(u0), self.vel_head(u0)


class TrafficLightHazardHead(nn.Module):
    """Fuses dedicated high-res upper Front-Cam RGB CNN with Vector Space for crisp TL color & hazards."""

    def __init__(self, d_model: int = 256, n_heads: int = 8) -> None:
        super().__init__()
        # High-resolution CNN operating directly on upper front-camera RGB [B, 3, 160, 512]
        self.front_tl_cnn = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=5, stride=2, padding=2, bias=False),
            nn.BatchNorm2d(32),
            nn.GELU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.GELU(),
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.GELU(),
            nn.Conv2d(128, d_model, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GELU(),
        )
        self.sem_queries = nn.Parameter(torch.randn(1, 2, d_model) * 0.02)
        self.norm_q = nn.LayerNorm(d_model)
        self.cross_attn = nn.MultiheadAttention(d_model, n_heads, batch_first=True)
        self.norm_out = nn.LayerNorm(d_model)

        self.tl_head = nn.Sequential(
            nn.Linear(d_model * 2, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, 4),  # 0=none, 1=green, 2=yellow, 3=red
        )
        self.tl_dist_head = nn.Sequential(
            nn.Linear(d_model * 2, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, 1),
        )
        self.hazard_head = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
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
            kv_list.append(front_cam_feats.flatten(2).transpose(1, 2))

        if front_rgb is not None:
            # Upper 60% of front camera where overhead/roadside traffic lights live
            h_crop = max(32, int(front_rgb.shape[-2] * 0.6))
            tl_map = self.front_tl_cnn(front_rgb[:, :, :h_crop, :])
            tl_pooled = tl_map.amax(dim=(-2, -1)) * 0.5 + tl_map.mean(dim=(-2, -1)) * 0.5
            kv_list.append(tl_map.flatten(2).transpose(1, 2))
        else:
            tl_pooled = torch.zeros(b, vs_tokens.shape[-1], device=vs_tokens.device, dtype=vs_tokens.dtype)

        kv = torch.cat(kv_list, dim=1)
        q = self.norm_q(self.sem_queries.expand(b, -1, -1))
        out, _ = self.cross_attn(q, kv, kv, need_weights=False)
        sem_tokens = self.norm_out(self.sem_queries.expand(b, -1, -1) + out)

        tl_feat = torch.cat([sem_tokens[:, 0], tl_pooled], dim=-1)
        haz_tok = sem_tokens[:, 1]
        return {
            "tl_logits": self.tl_head(tl_feat),
            "tl_dist": F.softplus(self.tl_dist_head(tl_feat)),
            "hazard_logits": self.hazard_head(haz_tok),
            "semantic_tokens": sem_tokens,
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
        self._prev_bev = fused.detach()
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


def _bev_focal_plus_dice_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    pos_weights: torch.Tensor,
    gamma: float = 2.0,
) -> torch.Tensor:
    """Combined weighted Binary Focal + Soft-Dice Loss (fixes small-object BEV IoU)."""
    bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    probs = torch.sigmoid(logits)
    pt = torch.where(targets > 0.5, probs, 1.0 - probs)
    focal = ((1.0 - pt) ** gamma) * bce
    w = torch.where(targets > 0.5, pos_weights.view(1, -1, 1, 1), torch.ones_like(targets))
    focal_loss = (focal * w).mean()

    # Soft Dice per channel across spatial dims [B, C, H*W]
    p_flat = probs.flatten(2)
    t_flat = targets.flatten(2)
    inter = (p_flat * t_flat).sum(dim=-1)
    denom = p_flat.sum(dim=-1) + t_flat.sum(dim=-1) + 1e-4
    dice_per_ch = 1.0 - (2.0 * inter + 1e-4) / denom
    # Only average channels that exist in batch or apply gentle prior
    dice_loss = dice_per_ch.mean()
    return focal_loss + 1.0 * dice_loss


class VectorSpaceEncoder(nn.Module):
    """SimpleBEV Projective Lifting + SE(3) Temporal BEV + NavMap + Front-Cam TL CNN."""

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
        in_feat_dim: int | None = None,
    ) -> None:
        super().__init__()
        self.num_queries = num_queries
        self.d_model = d_model
        self.grid_size = bev_grid_size
        self.bev_channels = 128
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

        self.projector = SimpleBEVProjector(
            in_channels=feat_dim,
            bev_channels=self.bev_channels,
            grid_size=bev_grid_size,
            x_range=x_range,
            y_range=y_range,
        )
        self.bev_fusion = BEVTemporalFusion(
            bev_channels=self.bev_channels,
            grid_size=bev_grid_size,
            max_frames=temporal_frames,
            x_range=x_range,
            y_range=y_range,
        )
        self.temporal_queue = TemporalMemoryQueue(self.bev_fusion)
        self.bev_unet = BEVResUNet(in_channels=self.bev_channels + 1, hidden=self.bev_channels)
        self.token_proj = nn.Linear(self.bev_channels, d_model)
        self.token_pos = nn.Parameter(torch.randn(1, num_queries, d_model) * 0.02)
        self.tl_hazard_head = TrafficLightHazardHead(d_model=d_model, n_heads=n_heads)

        self._last_bev_sem: torch.Tensor | None = None
        self._last_bev_vel: torch.Tensor | None = None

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

        bev_feat, bev_sem, bev_vel = self.bev_unet(torch.cat([bev_fused, nav], dim=1))
        self._last_bev_sem = bev_sem
        self._last_bev_vel = bev_vel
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
        bev_raw = self.projector(cam_feats.reshape(b * t_len, n_cam, c, hf, wf))
        bev_seq = bev_raw.reshape(b, t_len, self.bev_channels, self.grid_size, self.grid_size)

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

        bev_feat, bev_sem, bev_vel = self.bev_unet(torch.cat([bev_fused, nav], dim=1))
        self._last_bev_sem = bev_sem
        self._last_bev_vel = bev_vel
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
        """Return BEV occupancy/velocities from SimpleBEV U-Net + Traffic Light & Hazard predictions."""
        if self._last_bev_sem is not None and self._last_bev_sem.shape[0] == vs_tokens.shape[0]:
            bev_sem = self._last_bev_sem
            bev_vel = self._last_bev_vel
        else:
            b = vs_tokens.shape[0]
            bev_sem = torch.zeros(b, 4, self.grid_size, self.grid_size, device=vs_tokens.device, dtype=vs_tokens.dtype)
            bev_vel = torch.zeros(b, 2, self.grid_size, self.grid_size, device=vs_tokens.device, dtype=vs_tokens.dtype)

        tl_haz = self.tl_hazard_head(vs_tokens, front_cam_feats=front_cam_feats, front_rgb=front_rgb)
        return {
            "bev_semantic_logits": bev_sem,
            "bev_velocity": bev_vel,
            **tl_haz,
        }

    def compute_perception_loss(
        self,
        perc_out: dict[str, torch.Tensor],
        batch: dict[str, torch.Tensor],
        loss_weights: dict[str, float] | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        w = loss_weights or {
            "bev_occ": 2.0,
            "bev_vel": 0.5,
            "tl_ce": 1.5,
            "tl_dist": 0.25,
            "hazard_bce": 1.0,
        }
        device = perc_out["bev_semantic_logits"].device
        gt_sem = batch["bev_semantic"].to(device=device, dtype=perc_out["bev_semantic_logits"].dtype)
        pos_w = torch.tensor([4.0, 8.0, 5.0, 1.5], device=device, dtype=gt_sem.dtype)
        occ_loss = _bev_focal_plus_dice_loss(perc_out["bev_semantic_logits"], gt_sem, pos_w)

        gt_vel = batch["bev_velocity"].to(device=device, dtype=perc_out["bev_velocity"].dtype)
        vel_mask = batch["bev_vel_mask"].to(device=device, dtype=perc_out["bev_velocity"].dtype)
        vel_err = F.smooth_l1_loss(perc_out["bev_velocity"], gt_vel, reduction="none")
        vel_loss = (vel_err * vel_mask).sum() / (vel_mask.sum() * 2.0 + 1e-5)

        gt_tl = batch["traffic_light_state"].to(device=device, dtype=torch.long)
        tl_weights = torch.tensor([1.0, 2.5, 3.0, 4.0], device=device, dtype=perc_out["tl_logits"].dtype)
        tl_loss = F.cross_entropy(perc_out["tl_logits"], gt_tl, weight=tl_weights)

        gt_tl_dist = batch["traffic_light_dist"].to(device=device, dtype=perc_out["tl_dist"].dtype)
        tl_valid = ((gt_tl > 0) & (gt_tl_dist.squeeze(-1) >= 0.0)).to(gt_tl_dist.dtype)
        dist_err = F.smooth_l1_loss(
            perc_out["tl_dist"].squeeze(-1), gt_tl_dist.squeeze(-1).clamp(min=0.0), reduction="none"
        )
        tl_dist_loss = (dist_err * tl_valid).sum() / (tl_valid.sum() + 1e-5)

        gt_haz = batch["hazard_flags"].to(device=device, dtype=perc_out["hazard_logits"].dtype)
        haz_loss = F.binary_cross_entropy_with_logits(perc_out["hazard_logits"], gt_haz)

        total = (
            w.get("bev_occ", 2.0) * occ_loss
            + w.get("bev_vel", 0.5) * vel_loss
            + w.get("tl_ce", 1.5) * tl_loss
            + w.get("tl_dist", 0.25) * tl_dist_loss
            + w.get("hazard_bce", 1.0) * haz_loss
        )
        metrics = {
            "loss_perc": total.detach(),
            "loss_bev_occ": occ_loss.detach(),
            "loss_bev_vel": vel_loss.detach(),
            "loss_tl": tl_loss.detach(),
            "loss_haz": haz_loss.detach(),
        }
        return total, metrics

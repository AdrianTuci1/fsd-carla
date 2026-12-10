"""Geometry-Guided Generative 3D Reality View (3D-Bridge Rectified Flow, <1GB VRAM FP16, 35-50 FPS).

Projects 6 ego RGB+Depth cameras into any 360-degree orbital camera viewpoint (proj_rgb + proj_mask),
then runs a 4-step Generative Rectified Flow Bridge that starts from visible 3D pixels + Gaussian noise
in occluded holes and flows smoothly to a complete, sharp, full-color 3D scene.
"""

from __future__ import annotations

import math

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from models.common.geometry import CameraCalibration, extrinsics_from_ego_pose, intrinsics_from_fov


def build_drone_calibration_from_pose(
    drone_cam_pose: np.ndarray | tuple[float, ...],
    width: int = 512,
    height: int = 288,
) -> CameraCalibration:
    """Build exact CameraCalibration matching CARLA drone_cam spawn (dx, dy_iso, dz, dpitch, dfov[, dyaw])."""
    dp = np.asarray(drone_cam_pose, dtype=np.float32).reshape(-1)
    dx = float(dp[0])
    dy_iso = float(dp[1])
    dz = float(dp[2])
    dpitch_carla = float(dp[3]) if len(dp) > 3 else -17.0
    dfov = float(dp[4]) if len(dp) > 4 else 84.0
    dyaw_carla = float(dp[5]) if len(dp) >= 6 else 0.0

    # CARLA pitch=-17 (nose down) -> ISO pitch=+17; CARLA yaw=+90 (right) -> ISO yaw=-90
    T = extrinsics_from_ego_pose(
        x=dx,
        y=dy_iso,
        z=dz,
        roll_deg=0.0,
        pitch_deg=-dpitch_carla,
        yaw_deg=-dyaw_carla,
    )
    K = intrinsics_from_fov(width, height, dfov)
    return CameraCalibration(name="drone_orbital", K=K, T_cam_from_ego=T, width=width, height=height)


def build_orbital_pose(
    yaw_deg: float,
    radius_m: float = 12.5,
    height_m: float = 5.0,
    pitch_deg: float = -17.5,
    fov_deg: float = 84.0,
) -> tuple[float, float, float, float, float, float]:
    """Build 6-tuple orbital drone_cam_pose looking straight at ego car from any yaw_deg in [0, 360)."""
    rad = math.radians(float(yaw_deg))
    dx = -float(radius_m) * math.cos(rad)
    dy_iso = float(radius_m) * math.sin(rad)
    return (dx, dy_iso, float(height_m), float(pitch_deg), float(fov_deg), float(yaw_deg))


def _unproject_6cam_points(
    rgb_6cam: np.ndarray,
    depth_6cam: np.ndarray,
    calibs: list[CameraCalibration],
    max_depth_m: float = 85.0,
    depth_upscale: int = 2,
    max_z_ego: float | None = None,
    edge_grad_thresh: float = 2.5,
) -> tuple[np.ndarray, np.ndarray]:
    """Unproject 6 RGB+Depth cameras into ego ISO 3D points with 2x depth upsampling & flying-edge rejection."""
    pts_list = []
    cols_list = []
    up = max(1, int(depth_upscale))

    for i in range(min(len(calibs), rgb_6cam.shape[0])):
        calib = calibs[i]
        rgb = rgb_6cam[i]
        dep = depth_6cam[i].astype(np.float32)
        dh, dw = dep.shape[:2]

        # Upsample low-res depth toward full RGB resolution so crisp lane markings & edges are preserved
        th_d = min(rgb.shape[0], dh * up)
        tw_d = min(rgb.shape[1], dw * up)
        if (th_d, tw_d) != (dh, dw):
            dep = cv2.resize(dep, (tw_d, th_d), interpolation=cv2.INTER_LINEAR)
            dh, dw = th_d, tw_d

        if rgb.shape[:2] != (dh, dw):
            rgb_s = cv2.resize(rgb, (dw, dh), interpolation=cv2.INTER_AREA)
        else:
            rgb_s = rgb

        # Reject interpolated flying-pixel depth discontinuities at foreground/background boundaries
        gx = np.abs(np.diff(dep, axis=1, prepend=dep[:, :1]))
        gy = np.abs(np.diff(dep, axis=0, prepend=dep[:1, :]))
        smooth_d = (gx < edge_grad_thresh) & (gy < edge_grad_thresh)

        sx = float(dw) / float(calib.width)
        sy = float(dh) / float(calib.height)
        K_s = calib.K.astype(np.float64).copy()
        K_s[0, 0] *= sx
        K_s[0, 2] *= sx
        K_s[1, 1] *= sy
        K_s[1, 2] *= sy
        K_inv = np.linalg.inv(K_s).astype(np.float32)

        ys, xs = np.meshgrid(np.arange(dh, dtype=np.float32), np.arange(dw, dtype=np.float32), indexing="ij")
        d_flat = dep.reshape(-1)
        valid = (d_flat > 0.5) & (d_flat < max_depth_m) & np.isfinite(d_flat) & smooth_d.reshape(-1)
        if not np.any(valid):
            continue
        u = xs.reshape(-1)[valid]
        v = ys.reshape(-1)[valid]
        d = d_flat[valid]
        cols = rgb_s.reshape(-1, 3)[valid]

        pix = np.stack([u, v, np.ones_like(u)], axis=-1)
        pts_cam = (pix @ K_inv.T) * d[:, None]
        T_ec = calib.T_ego_from_cam
        pts_ego = pts_cam @ T_ec[:3, :3].T + T_ec[:3, 3][None, :]
        if max_z_ego is not None:
            keep_z = pts_ego[:, 2] <= float(max_z_ego)
            if not np.any(keep_z):
                continue
            pts_ego = pts_ego[keep_z]
            cols = cols[keep_z]
        pts_list.append(pts_ego)
        cols_list.append(cols)

    if not pts_list:
        return np.zeros((0, 3), dtype=np.float32), np.zeros((0, 3), dtype=np.uint8)
    return np.concatenate(pts_list, axis=0), np.concatenate(cols_list, axis=0)


def _splat_points_to_view(
    pts_ego: np.ndarray,
    cols: np.ndarray,
    target_calib: CameraCalibration,
    splat_radius: int = 1,
    priority_bias: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Project ego-frame 3D points into target_calib with far-to-near painter's sort."""
    th, tw = target_calib.height, target_calib.width
    out_rgb = np.zeros((th, tw, 3), dtype=np.uint8)
    out_mask = np.zeros((th, tw), dtype=np.float32)
    if len(pts_ego) == 0:
        return out_rgb, out_mask

    T_te = target_calib.T_cam_from_ego
    pts_t = pts_ego @ T_te[:3, :3].T + T_te[:3, 3][None, :]
    z = pts_t[:, 2]
    in_front = z > 0.4
    if not np.any(in_front):
        return out_rgb, out_mask
    pts_t = pts_t[in_front]
    cols = cols[in_front]
    z = z[in_front]
    pb = priority_bias[in_front] if priority_bias is not None else None

    K_t = target_calib.K
    u_t = (K_t[0, 0] * (pts_t[:, 0] / z) + K_t[0, 2]).round().astype(np.int32)
    v_t = (K_t[1, 1] * (pts_t[:, 1] / z) + K_t[1, 2]).round().astype(np.int32)
    in_img = (u_t >= 0) & (u_t < tw) & (v_t >= 0) & (v_t < th)
    if not np.any(in_img):
        return out_rgb, out_mask

    u_t, v_t, z, cols = u_t[in_img], v_t[in_img], z[in_img], cols[in_img]
    # Painter's sort: higher priority_bias (past ground frames) drawn first so current-frame objects always win
    sort_key = z + (pb[in_img] if pb is not None else 0.0)
    order = np.argsort(-sort_key)
    u_t, v_t, cols = u_t[order], v_t[order], cols[order]

    r = max(0, int(splat_radius))
    for dv in range(-r, r + 1):
        for du in range(-r, r + 1):
            if r >= 2 and (du * du + dv * dv) > (r * r + 1):
                continue
            uu = np.clip(u_t + du, 0, tw - 1)
            vv = np.clip(v_t + dv, 0, th - 1)
            out_rgb[vv, uu] = cols
            out_mask[vv, uu] = 1.0
    return out_rgb, out_mask


def project_6cam_to_view(
    rgb_6cam: np.ndarray,
    depth_6cam: np.ndarray,
    calibs: list[CameraCalibration],
    target_calib: CameraCalibration,
    max_depth_m: float = 85.0,
    splat_radius: int = 1,
    depth_upscale: int = 2,
) -> tuple[np.ndarray, np.ndarray]:
    """Fast vectorized 3D unprojection of 6 RGB+Depth cameras into target_calib -> (rgb uint8, mask float32)."""
    pts_all, cols_all = _unproject_6cam_points(
        rgb_6cam, depth_6cam, calibs, max_depth_m=max_depth_m, depth_upscale=depth_upscale
    )
    return _splat_points_to_view(pts_all, cols_all, target_calib, splat_radius=splat_radius)


def project_multiframe_to_view(
    rgb_cur: np.ndarray,
    depth_cur: np.ndarray,
    ego_pose_cur: np.ndarray,
    history_frames: list[tuple[np.ndarray, np.ndarray, np.ndarray]],
    calibs: list[CameraCalibration],
    target_calib: CameraCalibration,
    max_depth_m: float = 85.0,
    splat_radius: int = 1,
    depth_upscale: int = 2,
) -> tuple[np.ndarray, np.ndarray]:
    """Project current frame + static ground (z <= 0.45m) from past/neighbor frames to fill the under-car blind spot."""
    pts_cur, cols_cur = _unproject_6cam_points(
        rgb_cur, depth_cur, calibs, max_depth_m=max_depth_m, depth_upscale=depth_upscale
    )
    pts_parts = [pts_cur]
    col_parts = [cols_cur]
    prio_parts = [np.zeros(len(pts_cur), dtype=np.float32)]

    if history_frames:
        T_inv_cur = np.linalg.inv(ego_pose_cur.astype(np.float64))
        for rgb_h, dep_h, pose_h in history_frames:
            # Ground-only accumulation (z <= 0.45m) fills road & lane markings under the ego car with zero car ghosting
            pts_h, cols_h = _unproject_6cam_points(
                rgb_h, dep_h, calibs, max_depth_m=45.0, depth_upscale=depth_upscale, max_z_ego=0.45
            )
            if len(pts_h) == 0:
                continue
            T_rel = (T_inv_cur @ pose_h.astype(np.float64)).astype(np.float32)
            pts_h_cur = pts_h @ T_rel[:3, :3].T + T_rel[:3, 3][None, :]
            pts_parts.append(pts_h_cur)
            col_parts.append(cols_h)
            # Draw historical ground behind current-frame points (+200m bias) so moving vehicles always overwrite road
            prio_parts.append(np.full(len(pts_h_cur), 200.0, dtype=np.float32))

    pts_all = np.concatenate(pts_parts, axis=0)
    cols_all = np.concatenate(col_parts, axis=0)
    prio_all = np.concatenate(prio_parts, axis=0)
    return _splat_points_to_view(pts_all, cols_all, target_calib, splat_radius=splat_radius, priority_bias=prio_all)


def project_ego_footprint_mask(target_calib: CameraCalibration) -> np.ndarray:
    """Project the 3D ego-car bounding box into target_calib -> float32 mask [H, W] (1 inside car, 0 outside).

    Used during training to downweight supervision inside CARLA's ego car so the generator keeps clean
    accumulated road/lane markings underneath for a separate Three.js / 3D ego-car overlay.
    """
    th, tw = target_calib.height, target_calib.width
    mask = np.zeros((th, tw), dtype=np.float32)
    corners = np.array(
        [
            [x, y, z]
            for x in (-2.4, 2.4)
            for y in (-1.05, 1.05)
            for z in (0.0, 1.65)
        ],
        dtype=np.float32,
    )
    T_te = target_calib.T_cam_from_ego
    pts_t = corners @ T_te[:3, :3].T + T_te[:3, 3][None, :]
    z = pts_t[:, 2]
    if np.any(z <= 0.4):
        return mask
    K_t = target_calib.K
    u = (K_t[0, 0] * (pts_t[:, 0] / z) + K_t[0, 2]).round().astype(np.int32)
    v = (K_t[1, 1] * (pts_t[:, 1] / z) + K_t[1, 2]).round().astype(np.int32)
    hull = cv2.convexHull(np.stack([u, v], axis=-1).reshape(-1, 1, 2))
    cv2.fillConvexPoly(mask, hull, 1.0)
    return mask


def _time_emb(t: torch.Tensor, dim: int) -> torch.Tensor:
    half = dim // 2
    freqs = torch.exp(-math.log(10000.0) * torch.arange(half, device=t.device, dtype=torch.float32) / max(1, half))
    args = t.float().unsqueeze(-1) * freqs.unsqueeze(0)
    emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
    if dim % 2 == 1:
        emb = F.pad(emb, (0, 1))
    return emb.to(t.dtype)


class _AdaResBlock(nn.Module):
    def __init__(self, in_c: int, out_c: int, cond_dim: int) -> None:
        super().__init__()
        self.norm1 = nn.GroupNorm(8, in_c)
        self.conv1 = nn.Conv2d(in_c, out_c, kernel_size=3, padding=1)
        self.norm2 = nn.GroupNorm(8, out_c)
        self.conv2 = nn.Conv2d(out_c, out_c, kernel_size=3, padding=1)
        self.cond_proj = nn.Sequential(nn.SiLU(), nn.Linear(cond_dim, out_c * 2))
        self.skip = nn.Conv2d(in_c, out_c, kernel_size=1) if in_c != out_c else nn.Identity()

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        h = self.conv1(F.silu(self.norm1(x)))
        sc, sh = self.cond_proj(cond).chunk(2, dim=-1)
        h = self.norm2(h) * (1.0 + sc[:, :, None, None]) + sh[:, :, None, None]
        h = self.conv2(F.silu(h))
        return h + self.skip(x)


class _BottleneckAttn(nn.Module):
    def __init__(self, dim: int, n_heads: int = 8) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, n_heads, batch_first=True)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(nn.Linear(dim, dim * 2), nn.GELU(), nn.Linear(dim * 2, dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        tok = x.flatten(2).transpose(1, 2)
        nt = self.norm(tok)
        a, _ = self.attn(nt, nt, nt, need_weights=False)
        tok = tok + a
        tok = tok + self.mlp(self.norm2(tok))
        return tok.transpose(1, 2).reshape(b, c, h, w)


class VGGPerceptualLoss(nn.Module):
    """Frozen multi-scale VGG16 perceptual loss to eliminate L1 blur and sharpen lane markings/buildings."""

    def __init__(self) -> None:
        super().__init__()
        from torchvision.models import VGG16_Weights, vgg16

        feats = vgg16(weights=VGG16_Weights.DEFAULT).features
        self.slices = nn.ModuleList(
            [
                feats[:4].eval(),   # relu1_2 (fine edges, lane markings)
                feats[4:9].eval(),  # relu2_2 (textures, curbs, car shapes)
                feats[9:16].eval(), # relu3_3 (structures, buildings, trees)
            ]
        )
        for p in self.parameters():
            p.requires_grad = False
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, pred_01: torch.Tensor, tgt_01: torch.Tensor, mask_w: torch.Tensor | None = None) -> torch.Tensor:
        if mask_w is not None:
            pred_01 = pred_01 * mask_w + tgt_01 * (1.0 - mask_w)
        x = (pred_01.float() - self.mean) / self.std
        y = (tgt_01.float() - self.mean) / self.std
        loss = torch.zeros((), device=pred_01.device, dtype=torch.float32)
        weights = (0.45, 0.35, 0.20)
        for sl, w in zip(self.slices, weights):
            x = sl(x)
            with torch.no_grad():
                y = sl(y)
            loss = loss + w * F.l1_loss(x, y)
        return loss


class GeoFlowRealityView(nn.Module):
    """3D-Bridge Rectified Flow Generative Reality View (15M-34M params, <1.5GB VRAM FP16, 25-45 FPS).

    Input channels (7): [x_t (3), proj_rgb (3), proj_mask (1)] -> predicts flow velocity v = x_1 - x_0.
    At t=0, x_0 = proj_rgb * mask + noise * (1 - mask), preserving exact 3D projected scene while
    generatively inpainting occluded holes, roofs, buildings, and sky in 4 Euler steps.
    """

    def __init__(self, base_ch: int = 96, cond_dim: int = 256) -> None:
        super().__init__()
        self.base_ch = int(base_ch)
        self.cond_dim = int(cond_dim)
        c1, c2, c3, c4 = base_ch, base_ch * 2, base_ch * 4, base_ch * 6

        self.time_mlp = nn.Sequential(nn.Linear(cond_dim, cond_dim), nn.SiLU(), nn.Linear(cond_dim, cond_dim))
        self.cam_mlp = nn.Sequential(nn.Linear(4, cond_dim), nn.SiLU(), nn.Linear(cond_dim, cond_dim))

        self.stem = nn.Conv2d(7, c1, kernel_size=3, padding=1)
        self.enc1 = _AdaResBlock(c1, c1, cond_dim)
        self.down1 = nn.Conv2d(c1, c2, kernel_size=3, stride=2, padding=1)
        self.enc2 = _AdaResBlock(c2, c2, cond_dim)
        self.down2 = nn.Conv2d(c2, c3, kernel_size=3, stride=2, padding=1)
        self.enc3 = _AdaResBlock(c3, c3, cond_dim)
        self.down3 = nn.Conv2d(c3, c4, kernel_size=3, stride=2, padding=1)

        self.mid1 = _AdaResBlock(c4, c4, cond_dim)
        self.mid_attn = _BottleneckAttn(c4, n_heads=8)
        self.mid2 = _AdaResBlock(c4, c4, cond_dim)

        self.up3 = nn.ConvTranspose2d(c4, c3, kernel_size=4, stride=2, padding=1)
        self.dec3 = _AdaResBlock(c3 * 2, c3, cond_dim)
        self.up2 = nn.ConvTranspose2d(c3, c2, kernel_size=4, stride=2, padding=1)
        self.dec2 = _AdaResBlock(c2 * 2, c2, cond_dim)
        self.up1 = nn.ConvTranspose2d(c2, c1, kernel_size=4, stride=2, padding=1)
        self.dec1 = _AdaResBlock(c1 * 2, c1, cond_dim)

        self.out_norm = nn.GroupNorm(8, c1)
        self.out_conv = nn.Conv2d(c1, 3, kernel_size=3, padding=1)

    def predict_velocity(
        self,
        x_t: torch.Tensor,
        t: torch.Tensor,
        proj_rgb: torch.Tensor,
        proj_mask: torch.Tensor,
        cam_pose: torch.Tensor,
    ) -> torch.Tensor:
        cond = self.time_mlp(_time_emb(t, self.cond_dim)) + self.cam_mlp(cam_pose.to(x_t.dtype))
        inp = torch.cat([x_t, proj_rgb, proj_mask], dim=1)
        h1 = self.enc1(self.stem(inp), cond)
        h2 = self.enc2(self.down1(h1), cond)
        h3 = self.enc3(self.down2(h2), cond)
        m = self.mid2(self.mid_attn(self.mid1(self.down3(h3), cond)), cond)

        u3 = self.up3(m)
        if u3.shape[-2:] != h3.shape[-2:]:
            u3 = F.interpolate(u3, size=h3.shape[-2:], mode="bilinear", align_corners=False)
        d3 = self.dec3(torch.cat([u3, h3], dim=1), cond)

        u2 = self.up2(d3)
        if u2.shape[-2:] != h2.shape[-2:]:
            u2 = F.interpolate(u2, size=h2.shape[-2:], mode="bilinear", align_corners=False)
        d2 = self.dec2(torch.cat([u2, h2], dim=1), cond)

        u1 = self.up1(d2)
        if u1.shape[-2:] != h1.shape[-2:]:
            u1 = F.interpolate(u1, size=h1.shape[-2:], mode="bilinear", align_corners=False)
        d1 = self.dec1(torch.cat([u1, h1], dim=1), cond)
        return self.out_conv(F.silu(self.out_norm(d1)))

    @staticmethod
    def _grad_loss(pred: torch.Tensor, tgt: torch.Tensor, mask_w: torch.Tensor | None = None) -> torch.Tensor:
        dx_p = pred[:, :, :, 1:] - pred[:, :, :, :-1]
        dx_t = tgt[:, :, :, 1:] - tgt[:, :, :, :-1]
        dy_p = pred[:, :, 1:, :] - pred[:, :, :-1, :]
        dy_t = tgt[:, :, 1:, :] - tgt[:, :, :-1, :]
        if mask_w is not None:
            wx = mask_w[:, :, :, 1:]
            wy = mask_w[:, :, 1:, :]
            return (wx * (dx_p - dx_t).abs()).mean() + (wy * (dy_p - dy_t).abs()).mean()
        return F.l1_loss(dx_p, dx_t) + F.l1_loss(dy_p, dy_t)

    def compute_loss(
        self,
        gt_rgb_01: torch.Tensor,
        proj_rgb_01: torch.Tensor,
        proj_mask: torch.Tensor,
        cam_pose: torch.Tensor,
        ego_mask: torch.Tensor | None = None,
        perc_loss: nn.Module | None = None,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """3D-Bridge Rectified Flow + clean image L1 + edge-sharpness + VGG perceptual loss.

        When ego_mask (1 inside CARLA's ego car, 0 outside) is supplied, supervision inside the ego car
        is replaced with proj_rgb_01 where temporal ground points exist so the generator preserves clean
        road & lane markings underneath for an external Three.js 3D ego-car overlay.
        """
        if ego_mask is not None:
            # Inside CARLA's ego-car box, supervise toward the real temporal ground projection if available!
            clean_ground = ego_mask * proj_mask
            eff_gt = clean_ground * proj_rgb_01 + (1.0 - clean_ground) * gt_rgb_01
            valid_w = (1.0 - ego_mask * (1.0 - proj_mask)).clamp(0.05, 1.0)
        else:
            eff_gt = gt_rgb_01
            valid_w = torch.ones_like(proj_mask)

        x1 = eff_gt * 2.0 - 1.0
        p_norm = proj_rgb_01 * 2.0 - 1.0
        noise = torch.randn_like(x1)
        x0 = proj_mask * (p_norm + 0.05 * noise) + (1.0 - proj_mask) * noise

        b = x1.shape[0]
        t = torch.rand(b, device=x1.device, dtype=x1.dtype)
        tb = t.view(b, 1, 1, 1)
        xt = (1.0 - tb) * x0 + tb * x1
        v_tgt = x1 - x0
        v_pred = self.predict_velocity(xt, t, p_norm, proj_mask, cam_pose)

        vw = valid_w.float()
        flow_mse = (vw * (v_pred.float() - v_tgt.float()) ** 2).mean()
        x1_hat = (xt + (1.0 - tb) * v_pred).clamp(-1.0, 1.0)
        hole_w = vw * (1.0 + 0.4 * (1.0 - proj_mask.float()))
        clean_l1 = (hole_w * (x1_hat.float() - x1.float()).abs()).mean()
        edge_l = self._grad_loss(x1_hat.float(), x1.float(), mask_w=vw)

        pred_01 = (x1_hat.float() + 1.0) * 0.5
        perc_val = 0.0
        if perc_loss is not None:
            p_l = perc_loss(pred_01, eff_gt.float(), mask_w=vw)
            perc_val = float(p_l.item())
        else:
            p_l = torch.zeros((), device=x1.device, dtype=torch.float32)

        total = (flow_mse + 0.7 * clean_l1 + 0.45 * edge_l + 0.25 * p_l).to(x1.dtype)
        mse_01 = (vw * (pred_01 - eff_gt.float()) ** 2).mean()
        psnr = 10.0 * math.log10(1.0 / max(float(mse_01.item()), 1e-8))
        return total, {
            "total": float(total.item()),
            "flow_mse": float(flow_mse.item()),
            "clean_l1": float(clean_l1.item()),
            "perc_l": round(perc_val, 4),
            "train_psnr_db": round(psnr, 2),
        }

    @torch.no_grad()
    def sample(
        self,
        proj_rgb_01: torch.Tensor,
        proj_mask: torch.Tensor,
        cam_pose: torch.Tensor,
        num_steps: int = 4,
        deterministic: bool = True,
    ) -> torch.Tensor:
        """Generate complete sharp RGB [B, 3, H, W] in [0, 1] in 4 real-time Euler flow steps."""
        p_norm = proj_rgb_01 * 2.0 - 1.0
        if deterministic:
            gen = torch.Generator(device=p_norm.device)
            gen.manual_seed(42)
            noise = torch.randn(p_norm.shape, generator=gen, device=p_norm.device, dtype=p_norm.dtype)
        else:
            noise = torch.randn_like(p_norm)
        x = proj_mask * p_norm + (1.0 - proj_mask) * noise
        b = x.shape[0]
        steps = max(1, int(num_steps))
        dt = 1.0 / steps
        for s in range(steps):
            t_val = torch.full((b,), s * dt, device=x.device, dtype=x.dtype)
            v = self.predict_velocity(x, t_val, p_norm, proj_mask, cam_pose)
            x = x + dt * v
        return ((x + 1.0) * 0.5).clamp(0.0, 1.0)

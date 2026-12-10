"""Etapa 0 (RTX 3090, ~2h): Precompute DC-AE 32x latents + 2x HD Temporal 3D Projections + Depth-Anything-V2 backfill.

1. Automatically fills empty/dummy depth shards (`ep_200..259` orbital 360 shards) using `Depth-Anything-V2-Small`
   so ALL ~251 shards (including all 52 orbital 360° episodes!) have valid depth.
2. Computes `2x HD + Temporal Under-Car` 3D projection (`project_multiframe_to_view`) + `ego_mask`.
3. Encodes `gt_rgb` -> `z_gt` and `proj_rgb` -> `z_proj` via frozen `DC-AE 32x`, and extracts frozen `Shared UVE`
   6-cam tokens, saving compact `.pt` episode caches (~300 MB total) so Stage 1 & 2 run 6-8x faster on RTX 3090!
"""

from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from models.common.geometry import load_sensor_rig
from models.common.uve_backbone import UniversalVisionEncoder
from models.reality_view.geo_flow_refiner import (
    build_drone_calibration_from_pose,
    project_ego_footprint_mask,
    project_multiframe_to_view,
)
from training.finetune_ue58_perception import _decode_jpg_rgb


class _DepthAnythingBackfill:
    """Lazy Depth-Anything-V2-Small estimator used ONLY when a shard has dummy/empty depth (e.g. ep_200..259)."""

    def __init__(self, device: torch.device) -> None:
        self.device = device
        self.pipe = None

    def _ensure_loaded(self) -> None:
        if self.pipe is not None:
            return
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation

        model_id = "depth-anything/Depth-Anything-V2-Metric-Outdoor-Small-hf"
        try:
            self.proc = AutoImageProcessor.from_pretrained(model_id)
            self.model = AutoModelForDepthEstimation.from_pretrained(model_id).to(self.device).eval()
            self.is_metric = True
        except Exception:
            fallback = "depth-anything/Depth-Anything-V2-Small-hf"
            self.proc = AutoImageProcessor.from_pretrained(fallback)
            self.model = AutoModelForDepthEstimation.from_pretrained(fallback).to(self.device).eval()
            self.is_metric = False
        self.pipe = True
        print(f"[Precompute] Loaded Depth-Anything-V2 backfill (metric={self.is_metric})", flush=True)

    @torch.inference_mode()
    def estimate_6cam(self, rgb_6cam: np.ndarray, out_hw: tuple[int, int] = (72, 128)) -> np.ndarray:
        self._ensure_loaded()
        imgs = [rgb_6cam[i] for i in range(6)]
        inputs = self.proc(images=imgs, return_tensors="pt").to(self.device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=self.device.type == "cuda"):
            pred = self.model(**inputs).predicted_depth  # [6, H, W]
        pred = F.interpolate(pred.unsqueeze(1).float(), size=out_hw, mode="bilinear", align_corners=False).squeeze(1)
        if not self.is_metric:
            # Convert relative inverse depth to approximate metric meters [1.5m .. 80m]
            p_max = pred.amax(dim=(1, 2), keepdim=True).clamp(min=1e-3)
            pred = (12.0 / (pred / p_max).clamp(min=0.15)).clamp(1.0, 85.0)
        return pred.clamp(0.5, 120.0).cpu().numpy().astype(np.float32)


@torch.inference_mode()
def precompute_all(
    dataset_dir: str = "/workspace/datasets/ue58_v5_dataset",
    cache_dir: str = "/workspace/sana3d_latent_cache",
    uve_ckpt: str = "/workspace/checkpoints/driving_policy_v5_hd/shared_uve_best.pt",
    pretrained_id: str = "Efficient-Large-Model/Sana_1600M_512px_diffusers",
    sensors_yaml: str = "configs/sensors.yaml",
    out_hw: tuple[int, int] = (288, 512),
    frame_stride: int = 2,
    skip_dark_night: bool = True,
) -> None:
    from diffusers import AutoencoderDC

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_root = Path(cache_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    calibs, _ = load_sensor_rig(sensors_yaml, preset="bench2drive_6cam")
    vae = AutoencoderDC.from_pretrained(pretrained_id, subfolder="vae", torch_dtype=torch.bfloat16).to(device).eval()
    scaling = float(getattr(vae.config, "scaling_factor", 0.41407))

    uve = UniversalVisionEncoder(backbone="convnext_tiny", out_dim=256, pretrained=False).to(device).eval()
    if Path(uve_ckpt).is_file():
        ck = torch.load(uve_ckpt, map_location="cpu")
        sd = ck.get("uve_state_dict", ck.get("model_state_dict", ck))
        uve.load_state_dict(sd, strict=False)
        print(f"[Precompute] Loaded frozen Shared UVE from {uve_ckpt}", flush=True)

    depth_est = _DepthAnythingBackfill(device)
    shards = sorted(Path(dataset_dir).glob("ep_*.npz"))
    oh, ow = out_hw
    t0 = time.perf_counter()
    saved = 0

    for si, sp in enumerate(shards):
        out_pt = out_root / f"{sp.stem}.pt"
        if out_pt.is_file():
            saved += 1
            continue
        blob = np.load(sp, allow_pickle=True)
        if "drone_jpgs" not in blob or "depths_low" not in blob or "ego_poses" not in blob:
            continue
        weather = str(blob["weather_name"]) if "weather_name" in blob else ""
        if skip_dark_night and "Night" in weather:
            continue
        n = min(int(blob["ego_speeds"].shape[0]), len(blob["drone_jpgs"]), len(blob["depths_low"]), len(blob["ego_poses"]))
        if n < 12:
            continue
        dr_mid = _decode_jpg_rgb(bytes(blob["drone_jpgs"][n // 2]))
        if skip_dark_night and float(dr_mid.mean()) < 45.0:
            continue

        dep_mid = np.asarray(blob["depths_low"][n // 2], dtype=np.float32)
        needs_depth_backfill = float(((dep_mid > 0.5) & (dep_mid < 85.0)).mean()) < 0.15

        dp = (
            np.asarray(blob["drone_cam_pose"], dtype=np.float32).reshape(-1)
            if "drone_cam_pose" in blob
            else np.array([-14.5, 0.0, 9.0, -17.0, 84.0, 0.0], dtype=np.float32)
        )
        dx, dy = float(dp[0]), float(dp[1])
        pitch_d = float(dp[3]) if len(dp) > 3 else -17.0
        yaw_d = float(dp[5]) if len(dp) >= 6 else 0.0
        rad_m = math.hypot(dx, dy)
        cam_pose_4d = torch.tensor(
            [math.sin(math.radians(yaw_d)), math.cos(math.radians(yaw_d)), pitch_d / 45.0, rad_m / 15.0],
            dtype=torch.float32,
        )
        target_calib = build_drone_calibration_from_pose(dp, width=ow, height=oh)
        ego_mask = torch.from_numpy(project_ego_footprint_mask(target_calib)).unsqueeze(0).to(torch.float16)
        poses = np.asarray(blob["ego_poses"], dtype=np.float32)

        # Decode frames + optional Depth-Anything-V2 backfill for orbital shards (ep_200..259)
        frame_ids = list(range(0, n, max(1, frame_stride)))
        need_ids = set(frame_ids)
        for fi in frame_ids:
            for off in (-6, -12, 6, 12):
                if 0 <= fi + off < n:
                    need_ids.add(fi + off)

        rgb_cache: dict[int, np.ndarray] = {}
        dep_cache: dict[int, np.ndarray] = {}
        for fi in sorted(need_ids):
            cams = np.stack([_decode_jpg_rgb(bytes(blob["cam_jpgs"][fi, ci])) for ci in range(6)], axis=0)
            rgb_cache[fi] = cams
            if needs_depth_backfill:
                dep_cache[fi] = depth_est.estimate_6cam(cams, out_hw=(72, 128))
            else:
                dep_cache[fi] = np.asarray(blob["depths_low"][fi], dtype=np.float32)

        z_gt_list, z_proj_list, mask_list, uve_list = [], [], [], []
        for fi in frame_ids:
            offsets = (-6, -12) if fi >= 12 else ((-6, 6) if fi >= 6 else (6, 12))
            hist = [(rgb_cache[fi + o], dep_cache[fi + o], poses[fi + o]) for o in offsets if (fi + o) in rgb_cache]
            proj_rgb, proj_mask = project_multiframe_to_view(
                rgb_cache[fi], dep_cache[fi], poses[fi], hist, calibs, target_calib,
                max_depth_m=85.0, splat_radius=1, depth_upscale=2,
            )
            dr = _decode_jpg_rgb(bytes(blob["drone_jpgs"][fi]))
            if dr.shape[:2] != (oh, ow):
                dr = cv2.resize(dr, (ow, oh), interpolation=cv2.INTER_AREA)

            gt_t = torch.from_numpy(dr).permute(2, 0, 1).unsqueeze(0).to(device, dtype=torch.bfloat16) / 127.5 - 1.0
            pr_t = torch.from_numpy(proj_rgb).permute(2, 0, 1).unsqueeze(0).to(device, dtype=torch.bfloat16) / 127.5 - 1.0
            cams_t = torch.from_numpy(rgb_cache[fi]).permute(0, 3, 1, 2).unsqueeze(0).to(device, dtype=torch.bfloat16) / 255.0

            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                zg = vae.encode(gt_t).latent * scaling
                zp = vae.encode(pr_t).latent * scaling
                feat = uve(cams_t)
                uv = F.adaptive_avg_pool2d(feat.flatten(0, 1), (4, 6)).view(1, 6, 256, 24).permute(0, 1, 3, 2).reshape(1, 144, 256)

            z_gt_list.append(zg[0].to(torch.float16).cpu())
            z_proj_list.append(zp[0].to(torch.float16).cpu())
            mask_list.append(torch.from_numpy(proj_mask).unsqueeze(0).to(torch.float16))
            uve_list.append(uv[0].to(torch.float16).cpu())

        torch.save(
            {
                "z_gt": torch.stack(z_gt_list, dim=0),
                "z_proj": torch.stack(z_proj_list, dim=0),
                "proj_mask": torch.stack(mask_list, dim=0),
                "ego_mask": ego_mask,
                "uve_tokens": torch.stack(uve_list, dim=0),
                "cam_pose": cam_pose_4d,
                "yaw_deg": yaw_d,
                "town": str(blob["town"]) if "town" in blob else "Town",
                "depth_backfilled": needs_depth_backfill,
            },
            out_pt,
        )
        saved += 1
        if saved % 10 == 0 or si == len(shards) - 1:
            print(
                f"[Precompute] {saved} episodes cached ({si+1}/{len(shards)} scanned) | "
                f"last={sp.stem} (backfill={needs_depth_backfill}, frames={len(frame_ids)}) | {time.perf_counter()-t0:.1f}s",
                flush=True,
            )


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--dataset-dir", default="/workspace/datasets/ue58_v5_dataset")
    p.add_argument("--cache-dir", default="/workspace/sana3d_latent_cache")
    p.add_argument("--uve-ckpt", default="/workspace/checkpoints/driving_policy_v5_hd/shared_uve_best.pt")
    p.add_argument("--pretrained-id", default="Efficient-Large-Model/Sana_1600M_512px_diffusers")
    p.add_argument("--frame-stride", type=int, default=2)
    args = p.parse_args()
    precompute_all(
        dataset_dir=args.dataset_dir,
        cache_dir=args.cache_dir,
        uve_ckpt=args.uve_ckpt,
        pretrained_id=args.pretrained_id,
        frame_stride=args.frame_stride,
    )


if __name__ == "__main__":
    main()

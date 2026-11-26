"""Offline cloud preprocessing: encode 6-camera & pseudo-orbital chunks into VAE latents + Vector Space."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
import yaml
from torch.utils.data import DataLoader

from data_pipeline.dataset import RealityViewChunkDataset, build_clips_from_source
from models.backbone import MultiCamBackbone
from models.geometry import compute_static_camera_rays
from models.reality_view_dit import FrozenCausalVAE
from models.vector_space import VectorSpaceEncoder


@torch.no_grad()
def precompute_shards(
    dataset_kind: str,
    data_dir: str | None,
    output_dir: str,
    diffusion_cfg_path: str = "configs/train_diffusion.yaml",
    policy_cfg_path: str = "configs/train_policy.yaml",
    vae_backend: str | None = None,
    backbone_name: str | None = None,
    max_clips: int | None = None,
    batch_size: int = 2,
) -> list[Path]:
    with open(diffusion_cfg_path, "r", encoding="utf-8") as f:
        diff_cfg = yaml.safe_load(f)
    with open(policy_cfg_path, "r", encoding="utf-8") as f:
        pol_cfg = yaml.safe_load(f)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    clips = build_clips_from_source(dataset_kind=dataset_kind, data_dir=data_dir, split="train", max_clips=max_clips)
    ds = RealityViewChunkDataset(clips=clips, chunk_frames=diff_cfg["dit"]["chunk_frames"])
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False)

    vae_cfg = diff_cfg["vae"]
    vae = FrozenCausalVAE(
        backend=vae_backend or vae_cfg["backend"],
        model_id=vae_cfg["model_id"],
        subfolder=vae_cfg["subfolder"],
        latent_channels=vae_cfg["latent_channels"],
    ).to(device).eval()

    bb_cfg = pol_cfg["backbone"]
    backbone = MultiCamBackbone(
        name=backbone_name or bb_cfg["name"],
        out_dim=bb_cfg["out_dim"],
        pretrained=False,
        freeze_backbone=True,
    ).to(device).eval()
    vs_cfg = pol_cfg["vector_space"]
    vs_enc = VectorSpaceEncoder(
        num_queries=vs_cfg["num_queries"],
        d_model=vs_cfg["d_model"],
        n_layers=vs_cfg["n_layers"],
        n_heads=vs_cfg["n_heads"],
    ).to(device).eval()

    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []

    for step, batch in enumerate(loader):
        cam_imgs = batch["cam_images"].to(device)      # [B, F, 6, 3, H, W]
        tgt_chunk = batch["target_chunk"].to(device)   # [B, 3, F, H, W]
        last_frame = batch["last_frame"].to(device)    # [B, 3, 1, H, W]

        # Encode anchor camera frame (frame 0) across 6 views
        b, f_len, n_cam, c, h, w = cam_imgs.shape
        cams_f0 = cam_imgs[:, 0].permute(0, 1, 2, 3, 4).reshape(b * n_cam, c, 1, h, w)
        cam_lat = vae.encode(cams_f0).squeeze(2).reshape(b, n_cam, vae.latent_channels, h // 8, w // 8)
        tgt_lat = vae.encode(tgt_chunk)
        last_lat = vae.encode(last_frame)

        feats = backbone(cam_imgs[:, 0])
        rays = compute_static_camera_rays(clips[0][0].calibs, feats.shape[-2], feats.shape[-1]).to(device)
        vs_tokens = vs_enc(feats, rays)

        shard_path = out_root / f"shard_{step:05d}.pt"
        torch.save(
            {
                "cam_latents": cam_lat.half().cpu(),
                "target_latents": tgt_lat.half().cpu(),
                "last_latent": last_lat.half().cpu(),
                "vector_tokens": vs_tokens.half().cpu(),
                "theta_sincos": batch["theta_sincos"].cpu(),
                "valid_mask": batch["valid_mask"].half().cpu(),
            },
            shard_path,
        )
        saved.append(shard_path)

    return saved


def main() -> None:
    parser = argparse.ArgumentParser(description="Precompute VAE latents and Vector Space tokens in cloud.")
    parser.add_argument("--dataset", default="bench2drive_mini")
    parser.add_argument("--data-dir", default=None)
    parser.add_argument("--output-dir", default="./data/precomputed_latents")
    parser.add_argument("--vae-backend", default=None)
    parser.add_argument("--backbone", default=None)
    parser.add_argument("--max-clips", type=int, default=None)
    args = parser.parse_args()
    shards = precompute_shards(
        dataset_kind=args.dataset,
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        vae_backend=args.vae_backend,
        backbone_name=args.backbone,
        max_clips=args.max_clips,
    )
    print(f"Precomputed {len(shards)} latent shards in {args.output_dir}")


if __name__ == "__main__":
    main()

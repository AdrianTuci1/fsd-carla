"""3-Stage RTX 3090 (24 GB VRAM) Trainer for Sana3DSelfForcingRealityView (Sana_1600M_512px + 3D ControlNet + Self-Forcing).

Stages:
  --stage 1 : Spatial 3D-Guided Flow Matching + Pretrained Inpainting (~12-16h on RTX 3090, 25-30 ep)
  --stage 2 : Self-Forcing + Self-Conditioning Temporal Rollout (6-frame clips, ~12-16h on RTX 3090)
  --stage 3 : 1-2 Step MeanFlow/Consistency Distillation for 30-40 FPS @ < 4 GB VRAM (~6-10h on RTX 3090)
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import subprocess
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from models.reality_view.sana_3d_self_forcing import Sana3DSelfForcingRealityView


class PrecomputedSana3DFrameDataset(Dataset):
    """Fast SSD-cached frame dataset for Stage 1 (Spatial) and Stage 3 (Distillation)."""

    def __init__(self, pt_files: list[Path]) -> None:
        self.eps = [torch.load(p, map_location="cpu", weights_only=False) for p in pt_files]
        self.index: list[tuple[int, int]] = []
        for ei, ep in enumerate(self.eps):
            n = int(ep["z_gt"].shape[0])
            for fi in range(n):
                self.index.append((ei, fi))

    def __len__(self) -> int:
        return len(self.index)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        ei, fi = self.index[idx]
        ep = self.eps[ei]
        return {
            "z_gt": ep["z_gt"][fi].float(),
            "z_proj": ep["z_proj"][fi].float(),
            "proj_mask": ep["proj_mask"][fi].float(),
            "ego_mask": ep["ego_mask"].float(),
            "uve_tokens": ep["uve_tokens"][fi].float(),
            "cam_pose": ep["cam_pose"].float(),
        }


class PrecomputedSana3DClipDataset(Dataset):
    """Consecutive clip dataset [T, ...] for Stage 2 Self-Forcing + Self-Conditioning."""

    def __init__(self, pt_files: list[Path], clip_len: int = 6, stride: int = 2) -> None:
        self.eps = [torch.load(p, map_location="cpu", weights_only=False) for p in pt_files]
        self.clip_len = int(clip_len)
        self.index: list[tuple[int, int]] = []
        for ei, ep in enumerate(self.eps):
            n = int(ep["z_gt"].shape[0])
            for start in range(0, max(0, n - self.clip_len + 1), max(1, stride)):
                self.index.append((ei, start))

    def __len__(self) -> int:
        return len(self.index)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        ei, st = self.index[idx]
        ep = self.eps[ei]
        en = st + self.clip_len
        t = self.clip_len
        return {
            "z_gt": ep["z_gt"][st:en].float(),
            "z_proj": ep["z_proj"][st:en].float(),
            "proj_mask": ep["proj_mask"][st:en].float(),
            "ego_mask": ep["ego_mask"].unsqueeze(0).expand(t, -1, -1, -1).float(),
            "uve_tokens": ep["uve_tokens"][st:en].float(),
            "cam_pose": ep["cam_pose"].unsqueeze(0).expand(t, -1).float(),
        }


@torch.inference_mode()
def render_sana3d_val_preview(
    model: Sana3DSelfForcingRealityView,
    vae,
    val_ds: PrecomputedSana3DFrameDataset,
    device: torch.device,
    out_path: Path,
    num_steps: int = 4,
) -> float:
    """Decode 5 diverse unseen validation scenes: [3D Proj | Sana3D Inpainted | GT] and return mean PSNR."""
    if len(val_ds) == 0:
        return 0.0
    scaling = float(getattr(vae.config, "scaling_factor", 0.41407))
    picks = sorted({min(len(val_ds) - 1, int(i * len(val_ds) / 5)) for i in range(5)})
    rows, psnrs = [], []
    for si, idx in enumerate(picks):
        s = val_ds[idx]
        zg = s["z_gt"].unsqueeze(0).to(device, dtype=torch.bfloat16)
        zp = s["z_proj"].unsqueeze(0).to(device, dtype=torch.bfloat16)
        pm = s["proj_mask"].unsqueeze(0).to(device, dtype=torch.bfloat16)
        uv = s["uve_tokens"].unsqueeze(0).to(device, dtype=torch.bfloat16)
        cp = s["cam_pose"].unsqueeze(0).to(device, dtype=torch.bfloat16)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            z_hat = model.sample_latents(zp, pm, uv, cp, num_steps=num_steps, deterministic=True)
            img_p = ((vae.decode(zp / scaling).sample[0].float().clamp(-1, 1) + 1.0) * 127.5).permute(1, 2, 0).byte().cpu().numpy()
            img_g = ((vae.decode(z_hat / scaling).sample[0].float().clamp(-1, 1) + 1.0) * 127.5).permute(1, 2, 0).byte().cpu().numpy()
            img_t = ((vae.decode(zg / scaling).sample[0].float().clamp(-1, 1) + 1.0) * 127.5).permute(1, 2, 0).byte().cpu().numpy()

        mse = float(np.mean(((img_g.astype(np.float32) - img_t.astype(np.float32)) / 255.0) ** 2))
        psnr = 10.0 * math.log10(1.0 / max(mse, 1e-8))
        psnrs.append(psnr)
        cv2.putText(img_p, f"S{si+1} 3D Proj (DC-AE)", (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 220, 80), 2)
        cv2.putText(img_g, f"Sana3D {num_steps}-step ({psnr:.1f}dB)", (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (90, 235, 255), 2)
        cv2.putText(img_t, f"GT S{si+1}", (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (80, 255, 130), 2)
        rows.append(np.hstack([img_p, img_g, img_t]))
    cv2.imwrite(str(out_path), cv2.cvtColor(np.vstack(rows), cv2.COLOR_RGB2BGR))
    return round(float(np.mean(psnrs)), 2)


def _sync_modal(local_dir: Path, vol: str, remote_dir: str) -> None:
    if not vol:
        return
    subprocess.run(["modal", "volume", "put", vol, str(local_dir), "/" + remote_dir.strip("/"), "--force"], check=False)


def run_training(args: argparse.Namespace) -> None:
    from diffusers import AutoencoderDC

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_root = Path(args.out_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    pt_files = sorted(Path(args.cache_dir).glob("ep_*.pt"))
    if len(pt_files) < 4:
        raise RuntimeError(f"Expected >=4 precomputed .pt files in {args.cache_dir}; run precompute_sana3d_latents.py first.")
    train_pts = [p for i, p in enumerate(pt_files) if i % 8 != 7]
    val_pts = [p for i, p in enumerate(pt_files) if i % 8 == 7] or pt_files[-4:]

    val_ds = PrecomputedSana3DFrameDataset(val_pts)
    if args.stage == 2:
        train_ds = PrecomputedSana3DClipDataset(train_pts, clip_len=args.clip_len, stride=2)
    else:
        train_ds = PrecomputedSana3DFrameDataset(train_pts)

    loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=4, pin_memory=True, drop_last=True)

    model = Sana3DSelfForcingRealityView(
        pretrained_id=args.pretrained_id,
        lora_r=args.lora_r,
        gradient_checkpointing=True,
        load_vae=False,
    ).to(device)
    if args.resume and Path(args.resume).is_file():
        ck = torch.load(args.resume, map_location="cpu", weights_only=False)
        model.load_trainable_state_dict(ck.get("adapters", ck))
        print(f"[Sana3D Stage {args.stage}] Loaded adapters from {args.resume}", flush=True)

    vae = AutoencoderDC.from_pretrained(args.pretrained_id, subfolder="vae", torch_dtype=torch.bfloat16).to(device).eval()

    # For Stage 3 Distillation, freeze a copy of the Stage 2 Teacher to supervise 1-2 step student trajectories
    teacher = None
    if args.stage == 3:
        teacher = copy.deepcopy(model).eval()
        for p in teacher.parameters():
            p.requires_grad = False
        print("[Sana3D Stage 3] Frozen Teacher ready for 1-2 step Consistency/MeanFlow Distillation", flush=True)

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    n_trn = sum(p.numel() for p in trainable_params) / 1e6
    print(f"[Sana3D Stage {args.stage}] Trainable adapter params: {n_trn:.1f}M | train={len(train_ds)} val={len(val_ds)}", flush=True)

    opt = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, args.epochs * len(loader)), eta_min=1e-6)

    wb = None
    try:
        import wandb
        wandb.init(project="fsd-carla", name=f"sana3d-stage{args.stage}-{Path(args.pretrained_id).name}", config=vars(args))
        wb = wandb
    except Exception:
        pass

    best_psnr = -1.0
    history = []
    for ep in range(1, args.epochs + 1):
        t0 = time.perf_counter()
        model.train()
        ep_loss = 0.0
        for step_i, batch in enumerate(loader, start=1):
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                if args.stage == 1:
                    loss, stats = model.compute_spatial_loss(
                        batch["z_gt"].to(device, dtype=torch.bfloat16),
                        batch["z_proj"].to(device, dtype=torch.bfloat16),
                        batch["proj_mask"].to(device, dtype=torch.bfloat16),
                        batch["ego_mask"].to(device, dtype=torch.bfloat16),
                        batch["uve_tokens"].to(device, dtype=torch.bfloat16),
                        batch["cam_pose"].to(device, dtype=torch.bfloat16),
                    )
                elif args.stage == 2:
                    loss, stats = model.compute_self_forcing_loss(
                        batch["z_gt"].to(device, dtype=torch.bfloat16),
                        batch["z_proj"].to(device, dtype=torch.bfloat16),
                        batch["proj_mask"].to(device, dtype=torch.bfloat16),
                        batch["ego_mask"].to(device, dtype=torch.bfloat16),
                        batch["uve_tokens"].to(device, dtype=torch.bfloat16),
                        batch["cam_pose"].to(device, dtype=torch.bfloat16),
                        rollout_steps=2,
                    )
                else:
                    # Stage 3: Distill multi-step Teacher (8 steps) into 1-2 step Student!
                    zp = batch["z_proj"].to(device, dtype=torch.bfloat16)
                    pm = batch["proj_mask"].to(device, dtype=torch.bfloat16)
                    uv = batch["uve_tokens"].to(device, dtype=torch.bfloat16)
                    cp = batch["cam_pose"].to(device, dtype=torch.bfloat16)
                    with torch.no_grad():
                        z_teacher = teacher.sample_latents(zp, pm, uv, cp, num_steps=8, deterministic=True)
                    b, _, h, w = zp.shape
                    m = F.interpolate(pm.float(), size=(h, w), mode="area").to(zp.dtype)
                    gen = torch.Generator(device=device)
                    gen.manual_seed(42)
                    noise = torch.randn(zp.shape, generator=gen, device=device, dtype=zp.dtype)
                    z0 = m * zp + (1.0 - m) * noise
                    t0_val = torch.zeros(b, device=device, dtype=zp.dtype)
                    v_1step, _ = model.predict_velocity(z0, t0_val, zp, pm, uv, cp, use_temporal=False)
                    z_student = z0 + v_1step
                    loss = F.mse_loss(z_student.float(), z_teacher.float()) + 0.25 * F.l1_loss(z_student.float(), z_teacher.float())
                    stats = {"distill_loss": float(loss.item())}

            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
            opt.step()
            sched.step()
            ep_loss += float(loss.item())
            if step_i in (1, 50) or step_i % 200 == 0:
                vram = torch.cuda.max_memory_allocated(device) / (1024.0 ** 3) if device.type == "cuda" else 0.0
                print(f"[Sana3D S{args.stage} Ep {ep}/{args.epochs} Step {step_i}/{len(loader)}] loss={loss.item():.4f} vram={vram:.1f}GB", flush=True)

        model.eval()
        vis_steps = 1 if args.stage == 3 else (4 if args.stage == 2 else 8)
        val_psnr = render_sana3d_val_preview(
            model, vae, val_ds, device, out_root / f"val_stage{args.stage}_ep{ep}.png", num_steps=vis_steps
        )
        row = {
            "stage": args.stage,
            "epoch": ep,
            "train_loss": round(ep_loss / max(1, len(loader)), 4),
            "val_psnr_db": val_psnr,
            "sec": round(time.perf_counter() - t0, 1),
        }
        history.append(row)
        print(f"[Sana3D S{args.stage} Ep {ep}/{args.epochs}] {row}", flush=True)
        if wb is not None:
            wb.log({f"sana3d_s{args.stage}/{k}": v for k, v in row.items() if isinstance(v, (int, float))})

        ckpt_payload = {"adapters": model.trainable_state_dict(), "pretrained_id": args.pretrained_id, "lora_r": args.lora_r, "metrics": row}
        torch.save(ckpt_payload, out_root / f"sana3d_stage{args.stage}_last.pt")
        if val_psnr >= best_psnr:
            best_psnr = val_psnr
            torch.save(ckpt_payload, out_root / f"sana3d_stage{args.stage}_best.pt")
        (out_root / f"sana3d_stage{args.stage}_metrics.json").write_text(json.dumps({"best_val_psnr_db": best_psnr, "history": history}, indent=2))
        if args.modal_ckpt_vol and (ep == 1 or ep % 5 == 0 or ep == args.epochs):
            _sync_modal(out_root, args.modal_ckpt_vol, f"/reality_view_sana3d_s{args.stage}")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--stage", type=int, required=True, choices=[1, 2, 3])
    p.add_argument("--cache-dir", default="/workspace/sana3d_latent_cache")
    p.add_argument("--out-dir", default="/workspace/checkpoints/reality_view_sana3d")
    p.add_argument("--pretrained-id", default="Efficient-Large-Model/Sana_1600M_512px_diffusers")
    p.add_argument("--lora-r", type=int, default=64)
    p.add_argument("--epochs", type=int, default=25)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--clip-len", type=int, default=6)
    p.add_argument("--lr", type=float, default=1.5e-4)
    p.add_argument("--resume", default="")
    p.add_argument("--modal-ckpt-vol", default="fsd-carla-checkpoints")
    run_training(p.parse_args())


if __name__ == "__main__":
    main()

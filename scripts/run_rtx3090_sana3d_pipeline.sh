#!/usr/bin/env bash
# Complete 32-44h RTX 3090 (24 GB VRAM) Pipeline for FSD v15 Reality View:
#   Sana_1600M_512px + DC-AE 32x + 3D-Latent ControlNet + Causal Self-Forcing & Self-Conditioning -> 1-2 Step Distillation
#
# Usage on RTX 3090 machine:
#   export WANDB_API_KEY=...
#   export MODAL_TOKEN_ID=... MODAL_TOKEN_SECRET=...
#   bash scripts/run_rtx3090_sana3d_pipeline.sh

set -euo pipefail

DATASET_DIR="${DATASET_DIR:-/workspace/datasets/ue58_v5_dataset}"
CACHE_DIR="${CACHE_DIR:-/workspace/sana3d_latent_cache}"
OUT_DIR="${OUT_DIR:-/workspace/checkpoints/reality_view_sana3d}"
UVE_CKPT="${UVE_CKPT:-/workspace/checkpoints/driving_policy_v5_hd/shared_uve_best.pt}"
PRETRAINED_ID="${PRETRAINED_ID:-Efficient-Large-Model/Sana_1600M_512px_diffusers}"
MODAL_VOL="${MODAL_VOL:-fsd-carla-checkpoints}"

echo "=== [Stage 0 / ~2h] Precomputing DC-AE 32x latents + Depth-Anything-V2 backfill on orbital shards ==="
python3 -u -m training.reality_view.precompute_sana3d_latents \
  --dataset-dir "$DATASET_DIR" \
  --cache-dir "$CACHE_DIR" \
  --uve-ckpt "$UVE_CKPT" \
  --pretrained-id "$PRETRAINED_ID" \
  --frame-stride 2

echo "=== [Stage 1 / ~14h] Spatial 3D-Guided Flow Matching + Pretrained Inpainting (25 epochs) ==="
python3 -u -m training.reality_view.train_sana3d_self_forcing \
  --stage 1 \
  --cache-dir "$CACHE_DIR" \
  --out-dir "$OUT_DIR" \
  --pretrained-id "$PRETRAINED_ID" \
  --lora-r 64 \
  --epochs 25 \
  --batch-size 4 \
  --lr 1.5e-4 \
  --modal-ckpt-vol "$MODAL_VOL"

echo "=== [Stage 2 / ~14h] Causal Self-Forcing + Self-Conditioning Temporal Rollout (10 epochs, 6-frame clips) ==="
python3 -u -m training.reality_view.train_sana3d_self_forcing \
  --stage 2 \
  --cache-dir "$CACHE_DIR" \
  --out-dir "$OUT_DIR" \
  --pretrained-id "$PRETRAINED_ID" \
  --lora-r 64 \
  --epochs 10 \
  --batch-size 2 \
  --clip-len 6 \
  --lr 8.0e-5 \
  --resume "$OUT_DIR/sana3d_stage1_best.pt" \
  --modal-ckpt-vol "$MODAL_VOL"

echo "=== [Stage 3 / ~8h] 1-2 Step Real-Time Distillation (30-40 FPS @ < 4 GB VRAM INT8/FP8) ==="
python3 -u -m training.reality_view.train_sana3d_self_forcing \
  --stage 3 \
  --cache-dir "$CACHE_DIR" \
  --out-dir "$OUT_DIR" \
  --pretrained-id "$PRETRAINED_ID" \
  --lora-r 64 \
  --epochs 10 \
  --batch-size 4 \
  --lr 1.0e-4 \
  --resume "$OUT_DIR/sana3d_stage2_best.pt" \
  --modal-ckpt-vol "$MODAL_VOL"

echo "=== ALL 4 STAGES COMPLETE! Final 1-2 step checkpoint: $OUT_DIR/sana3d_stage3_best.pt ==="

# FSD-CARLA V5 (`FSD v15` Architecture) — Technical Blueprint & Compute Estimate

This document specifies the unified **V5** architecture (superseding the intermediate V2 naming) across **Driving Policy V5** (`DualSystemVLAPolicy` + `V5SceneGroundingHead`) and **Reality View V5** (`SanaSelfForcingRealityView` conditioned on the frozen `Shared UVE` of Policy V5), trained on the collected **CARLA 1.0 (UE 5.8)** multi-town dataset (`fsd-carla-data:/ue58_v5_dataset`, 200 shards).

---

## 1. Modular Repository Architecture (`V5`)

```text
fsd-carla/
├── configs/
│   ├── collect_v5_ue58.yaml            # Unified UE 5.8 collector (+ distant drone chase-cam)
│   ├── train_policy_v5_vla.yaml        # Driving Policy V5 (Dual-System VLA + Scene Grounding)
│   └── train_reality_v5_sana.yaml      # Reality View V5 (SANA-Sprint Self-Forcing on Shared UVE)
├── docs/
│   └── FSD_V15_V5_BLUEPRINT.md         # Canonical V5 architecture & compute specification
├── models/
│   ├── common/
│   │   ├── geometry.py                 # ISO/CARLA transforms, 6-cam calibration & 3D rays
│   │   ├── uve_backbone.py             # Shared Universal Vision Encoder (ConvNeXt-Tiny FPN)
│   │   └── overlay_renderer.py         # 3D trajectory ribbon + directional chevrons + ego mesh
│   ├── driving_policy/
│   │   ├── v1/                         # Preserved V1-V4 stack (VectorSpace, BEVDepth, SafetyShield, PID)
│   │   ├── v5_vla/                     # Canonical Driving Policy V5 (FSD v15 Dual-System VLA)
│   │   │   ├── scene_grounding.py      # Native V5 BEV/Lanes/Veh/Ped/TL/Sign XAI + explanations
│   │   │   ├── system2_vlm.py          # System 2 Qwen2.5-3B LoRA (intent, 4x risk, CoT captions)
│   │   │   ├── system1_action_expert.py # System 1 prod_40m Flow Expert (16 wps + UVE saliency)
│   │   │   └── vla_policy.py           # DualSystemVLAPolicy + Shared UVE state exporter
│   │   └── v2_vla/                     # Backward-compatible re-export shims -> v5_vla
│   └── reality_view/
│       └── sana_self_forcing.py        # Reality View V5: SANA-Sprint 0.6B + DC-AE 32x + Causal KV-Cache
├── data_collection/
│   └── collect_v5_dataset.py           # Unified 200-ep UE 5.8 dataset + Modal sync
├── training/
│   ├── driving_policy/train_vla_v5.py  # Joint VLA + Native Scene Grounding + System 2 CoT trainer
│   └── reality_view/train_sana_self_forcing.py  # 2-stage SANA-SF trainer locked to shared_uve_best.pt
├── eval/
│   └── carla_v5_reel.py                # Multi-town V5 Showcase & 2m30s Navigation Reel renderer
└── infra/runpod/
    └── launch_v5_runpod.py             # RunPod launcher syncing fsd-carla-checkpoints (/driving_policy_v5, /reality_view_v5)
```

---

## 2. Driving Policy V5 (`DualSystemVLAPolicy` + Authentic Explainable AI)

Driving Policy V5 keeps end-to-end continuous action generation while making the **Shared UVE** and **System 2** explicitly interpretable without running any external V4 model:

1. **Shared Universal Vision Encoder ([`uve_backbone.py`](../models/common/uve_backbone.py))**:
   - Extracts `[B, 6, 256, Hf, Wf]` multi-camera feature maps once per tick and fuses them with 3D camera ray encodings (`ray_proj`) + learnable per-camera embeddings (`cam_emb`).
   - Exports exact weights (`shared_uve_best.pt`: `uve`, `ray_proj`, `cam_emb`, `pool_hw`) for frozen downstream use in **Reality View V5**.
2. **Native V5 Scene Grounding Head ([`scene_grounding.py`](../models/driving_policy/v5_vla/scene_grounding.py))**:
   - Attends directly to V5's `uve_tokens` and `front_feat` (zero separate backbone!):
     - **Semantic Scene Grid (`8 × 128 × 128`)**: drivable road, solid lanes, dashed lanes, crosswalks, vehicles, pedestrians, work zones, ego route.
     - **Traffic Lights & Signs**: 4-class TL state + distance (m), 5-class Sign state + distance (m), and 2D front-camera TL / Pedestrian localization heatmaps (`36 × 64`).
   - All predictions feed V5's `SafetyShield` and deterministic grounded explanation builder (`build_grounded_explanation`).
3. **System 2 — Reasoning VLM ([`system2_vlm.py`](../models/driving_policy/v5_vla/system2_vlm.py), 5–10 Hz)**:
   - **`Qwen/Qwen2.5-3B-Instruct`** with LoRA (`r=32, alpha=64`) trained jointly on `scene_captions` (causal LM caption loss) and 4-class hazard risk (`vehicle`, `pedestrian`, `red_light`, `stop_sign`) + `16` continuous `intent_latents`.
4. **System 1 — Flow Action Expert ([`system1_action_expert.py`](../models/driving_policy/v5_vla/system1_action_expert.py), `prod_40m`, 20–30 Hz)**:
   - Runs 2 deterministic Euler steps (`z_0 = 0`) predicting `16` waypoints, target speed, `stop_logit`, `[steer, throttle, brake]`, and **Cross-Attention Camera Saliency** (`cam_saliency`) highlighting which spatial tokens drove each maneuver.

---

## 3. Reality View V5 (`SanaSelfForcingRealityView` on Frozen Shared UVE)

Gaussian Splatting (`3DGS`) is removed. Reality View V5 synthesizes the distant virtual drone perspective (`448 × 768`, `DC-AE 32× -> 14 × 24` latents) in **6-frame chunks** (`chunk_frames = 6`) via `SANA-Sprint 0.6B` LoRA + `ZeroInitCausalTemporalBlock` Rolling KV-Cache:

- **Strict UVE Parity**: Training requires `--uve-ckpt shared_uve_best.pt` from Driving Policy V5 (and embeds `shared_uve_state` directly into `reality_view_sana_sf_*.pt`).
- **Rectified Flow Velocity Alignment**: Negates Diffusers' `(z0 - z1)` convention to match `(z1 - z0)` from Step 0.
- **No Untrained Camera Pose Bias**: Uses `cam_pose=None` consistently across training and chunked inference (`F = 6` frame buffer).
- **Per-Epoch Visual Gate**: After every epoch, generates `val_preview_{stage}_ep{ep}.png` (GT vs Predicted) + `val_psnr_db` synced to Modal (`fsd-carla-checkpoints:/reality_view_v5/`) before advancing to Stage 2 Self-Forcing.

---

## 4. Sequential Execution & Compute Cost Estimate (Recommended)

Because Reality View V5 **must** condition on the trained `Shared UVE` of Driving Policy V5, stages run sequentially:

| Stage | Status | Recommended GPU | Est. Time | RunPod Cost | Modal Artifact Target |
|---|---|---|---:|---:|---|
| **0. Unified UE 5.8 Collection** (`200` shards) | **DONE** | 4× Modal `A10G`/`L40S` | — | Paid | `fsd-carla-data:/ue58_v5_dataset/` |
| **1. Driving Policy V5** (`DualSystemVLAPolicy` + Scene Grounding + CoT, `8` epochs) | Ready | `1× RTX 6000 Ada` or `L40S 48GB` (`$0.74–$0.79/hr`) | `~2.5 – 3.5 hrs` | **`~$2.00 – $2.80`** | `fsd-carla-checkpoints:/driving_policy_v5/` |
| **2. Reality View V5 — Stage 1** (`MeanFlow` on frozen `shared_uve_best.pt`, `4` epochs + Ep 1 PNG gate) | Ready (after Stage 1) | `1× L40S 48GB` (`$0.79/hr`) | `~6.0 – 6.5 hrs` | **`~$4.80 – $5.20`** | `fsd-carla-checkpoints:/reality_view_v5/` |
| **3. Reality View V5 — Stage 2** (`Self-Forcing`, `2` epochs, `frame_stride=6` or `3`) | Ready (after Stage 2) | `1× A100 SXM 80GB` (`$1.39/hr`, or `L40S` w/ checkpointing) | `~4.5 – 6.5 hrs` | **`~$5.20 – $6.80`** | `fsd-carla-checkpoints:/reality_view_v5/` |
| **4. CARLA 1.0 Closed-Loop Eval + 2m30s Reel** | Modal | `1× L40S` on Modal (~20 min) | `~20 min` | **`~$1.00–$1.50` Modal** | `fsd-carla-checkpoints:/v5_eval_reel/` |
| **TOTAL TO COMPLETE V5** | — | Community RunPod + Modal Eval | **`~13 – 16.5 hrs`** | **`~$13 – $16.5` RunPod + `~$1.5` Modal** | Complete V5 Stack |

# FSD-CARLA V5 (`FSD v15` Architecture) — Technical Blueprint & RunPod Cost Estimate

This document specifies the modular architecture of **Driving Policy V2** (Dual-System Vision-Language-Action) and **Reality View V2** (chunked **SANA-Sprint 0.6B + DC-AE 32× Warm-Start Self-Forcing** video generation, replacing Gaussian Splatting), together with the unified CARLA 1.0 (UE 5.8) data collection and RunPod training pipeline synced directly to persistent **Modal Volumes**.

---

## 1. Modular Repository Architecture

Both major models are cleanly decoupled into dedicated sub-packages communicating through the shared `UniversalVisionEncoder` (UVE) interface in [`models/common/`](../models/common/__init__.py), while the entire **V1** driving stack remains intact and backward-compatible:

```text
fsd-carla/
├── configs/
│   ├── collect_v5_ue58.yaml          # Unified UE 5.8 collector config (+ distant drone cam)
│   ├── train_policy_v2_vla.yaml      # Driving Policy V2 (Dual-System VLA) config
│   └── train_reality_sana.yaml       # Reality View V2 (SANA-Sprint Self-Forcing) config
├── docs/
│   └── FSD_V15_V2_BLUEPRINT.md       # This architecture & cost specification
├── models/
│   ├── common/
│   │   ├── geometry.py               # ISO/CARLA transforms, projections, 6-cam calibration
│   │   ├── uve_backbone.py           # Universal Vision Encoder (MultiCamBackbone / ConvNeXt / SigLIP)
│   │   └── overlay_renderer.py       # Tesla HUD + 3D trajectory ribbon + ego vehicle mesh
│   ├── driving_policy/
│   │   ├── v1/                       # Preserved V1 stack (VectorSpace, DecisionPolicy, SafetyShield, PID)
│   │   └── v2_vla/                   # Driving Policy V2 (FSD v15 Dual-System VLA)
│   │       ├── system2_vlm.py        # System 2 Reasoning VLM (SmolVLM2-2.2B / Qwen2.5-VL-3B + LoRA, 5-10 Hz)
│   │       ├── system1_action_expert.py  # System 1 Flow-Matching Action Expert (prod_40m, 20-30 Hz, 16 wps)
│   │       └── vla_policy.py         # DualSystemVLAPolicy + UVE fork hook for Reality View
│   └── reality_view/
│       ├── sana_self_forcing.py      # Reality View V2: SANA-Sprint 0.6B + DC-AE 32x + Causal Temporal + Rolling KV-Cache
│       └── reality_view_dit.py       # Reference DiT + CausalVAE baseline
├── data_collection/
│   └── collect_v5_dataset.py         # Unified UE 5.8 collector (6 cams + drone cam + VLA nav/captions + Modal sync)
├── training/
│   ├── driving_policy/train_vla_v2.py
│   └── reality_view/train_sana_self_forcing.py
└── infra/runpod/
    └── launch_v5_runpod.py           # RunPod V5 launcher (--mode collect | train_reality | train_policy + Modal sync)
```

---

## 2. Driving Policy V2 (`DualSystemVLAPolicy` — FSD v15 Paradigm)

Rather than scaling V1 (`ConvNeXt-Tiny + Transformer ~4.5M`), V2 implements a **Dual-System Vision-Language-Action (VLA)** stack sharing a single vision encoder with Reality View:

1. **Shared Universal Vision Encoder ([`uve_backbone.py`](../models/common/uve_backbone.py))**:
   - Extracts multi-camera spatial feature maps `[B, 6, C, Hf, Wf]` once per tick and aggregates them with 3D camera ray encodings into compact shared vision tokens.
   - These tokens are **forked directly** to both downstream models (VLA Policy and Reality View), eliminating redundant vision backbone passes at inference.
2. **System 2 — Reasoning VLM ([`system2_vlm.py`](../models/driving_policy/v2_vla/system2_vlm.py), 5–10 Hz)**:
   - Recommended backbone for a **4–8 GB total VRAM** runtime budget: **`SmolVLM2-2.2B-Instruct`** or **`Qwen2.5-VL-3B-Instruct`** with **LoRA adapters (`r=32, alpha=64`)** (`~1.8–2.5 GB` VRAM quantized / BF16).
   - Consumes shared UVE tokens plus deterministic/routed navigation instructions (`"Keep straight along lane"`, `"Prepare to turn left at intersection"`, `"Yield for crossing pedestrian"`, etc.).
   - Emits `16` continuous decision/scene latents (`intent_latents`) that are **cached across multiple fast control ticks**.
3. **System 1 — Flow-Matching Action Expert ([`system1_action_expert.py`](../models/driving_policy/v2_vla/system1_action_expert.py), `prod_40m`, 20–30 Hz)**:
   - Compact AdaLN + Cross-Attention DiT conditioned on cached `intent_latents` (System 2), fresh live `uve_tokens`, `route_waypoints [10, 2]`, and ego speed.
   - Runs **2–4 Euler steps of Rectified Flow** (`< 8 ms`), predicting `16` future waypoints (`~3.2 s` horizon), target speed, `stop_logit`, and `[steer, throttle, brake]`, guarded deterministically by [`safety_shield.py`](../models/driving_policy/v1/safety_shield.py).

---

## 3. Reality View V2 (`SanaSelfForcingRealityView` — Real-Time Video Painter)

Gaussian Splatting (`3DGS`) and explicit mesh reconstruction are completely removed. Reality View V2 paints the distant virtual drone perspective directly as temporally coherent video chunks:

- **Extreme Compression (`DC-AE 32×`)**: Compresses each `448×768` frame into just `14×24 = 336` latent tokens (`32` channels) — **16× fewer tokens** than an `8×` VAE. A `6–8` frame chunk is only `2,016–2,688` latent tokens.
- **Pretrained Linear-Attention DiT (`SANA-Sprint 0.6B`, 1–3 steps)**:
  - Starts from photorealistic diffusion weights (buildings, signage, asphalt texture, lighting reflections, vehicles, trees).
  - Augments spatial blocks with zero-gated 1D Causal Temporal Self-Attention (`ZeroInitCausalTemporalBlock`) and a **Rolling KV-Cache** (`max_cache_frames = 12`) across sequential chunks.
- **Multi-Cam Conditioning + Warm-Start Self-Forcing**:
  - `UVEMultiCamConditioner` fuses forked 6-cam UVE tokens, ego kinematics (`speed, steer, Δpose`), and virtual drone pose.
  - **Warm-Start**: injects the previous chunk's terminal generated latent (`prev_latent`) with calibrated noise (`warm_start_sigma = 0.35`) to prevent temporal flicker and keep road markings visible underneath and around vehicles.
  - **Two-Stage Training ([`train_sana_self_forcing.py`](../training/reality_view/train_sana_self_forcing.py))**:
    - *Stage 1*: Spatial Multi-Cam Alignment + 1–3 step Flow Matching.
    - *Stage 2*: **Autoregressive Self-Forcing Chunk Rollout** (chunk `k` trains on `prev_latent` generated by chunk `k-1` to eliminate rollout drift).
- **Inference Budget**: `~3.5–5.0 GB` VRAM, **`24–40 FPS` effective** (`6–8` frames/chunk @ `448×768`).

---

## 4. Unified UE 5.8 Dataset (`ue58_v5_dataset`)

Collected in a **single pass** in CARLA 1.0 (Unreal Engine 5.8) via [`collect_v5_dataset.py`](../data_collection/collect_v5_dataset.py) and [`collect_v5_ue58.yaml`](../configs/collect_v5_ue58.yaml):

- **Scale**: **200 episodes × 240 steps (10 Hz) = 48,000 synchronized frames** (`~10.5 GB` compressed `.npz` shards).
- **Maps & Weather**: `Town10HD`, `Town15`, `Town12` across day, sunset, wet road, night, and heavy rain (`ClearNoon`, `WetNoon`, `ClearSunset`, `HardRainSunset`, `ClearNight`, `WetCloudyNight`, `HardRainNight`).
- **Per-Frame Modalities**:
  - `cam_jpgs` (6 ego cameras @ `288×512`) + `hr_jpgs` (`576×1024` front camera)
  - **`drone_jpgs`** (distant virtual drone chase-cam `x=-11.0m, z=6.8m, pitch=-17°, fov=84°` @ `448×768`, **strictly Reality View ground-truth target**)
  - `ego_poses [4,4]`, `ego_speeds`, `expert_controls [steer, throttle, brake]`, `routes [10,2]`, `expert_wps_16 [16,2]`, `bev_sems [8,256,256]`, `vox_occs`
  - **`nav_commands`** & **`scene_captions`** synthesized deterministically from CARLA privileged state for **System 2 VLA**.

---

## 5. Persistent Modal Volume Sync Workflow

All RunPod pods use ephemeral instance storage and sync seamlessly to your existing persistent Modal Volumes (`fsd-carla-data` and `fsd-carla-checkpoints`), orchestrated by [`launch_v5_runpod.py`](../infra/runpod/launch_v5_runpod.py):

- **No datacenter lock-in & `$0` RunPod Network Volume fees**: Launch RTX 4090 or A100/L40S Community pods in whichever region offers the lowest spot/on-demand rate.
- **Collection (`--mode collect`)**:
  - Resumes cleanly by pulling existing shards from `modal volume get fsd-carla-data /ue58_v5_dataset` on startup.
  - Incrementally uploads every `10` completed episode shards (`--modal-sync-every 10`) plus a `finally:` flush via `sync_files_to_modal_volume(...)` and a final `modal volume put` safety net so progress survives spot interruptions.
- **Training (`--mode train_reality` / `--mode train_policy`)**:
  - Pulls `/ue58_v5_dataset` from `fsd-carla-data` on boot.
  - Pushes finished checkpoints and metrics to `fsd-carla-checkpoints` (`/reality_view_v2/` and `/driving_policy_v2/`).
- **Auto-Termination**: Every pod arms `trap _self_terminate EXIT`, automatically calling `podTerminate` on completion or error to avoid idle GPU charges.

---

## 6. RunPod Time & Cost Estimate

Reference RunPod GPU pricing (per-second billing, **$0 RunPod Network Volume storage** thanks to Modal Volume sync):
- **RTX 4090 (24 GB)**: `~$0.34/hr` Community · `~$0.89/hr` Secure
- **L40S (48 GB)**: `~$1.09/hr` Secure
- **A100 80GB PCIe/SXM**: `~$1.19–$1.39/hr` Community · `~$1.79–$2.15/hr` Secure

| Pipeline Stage | Recommended GPU | Estimated Time | Cost (Community) | Cost (Secure) | Persistent Modal Target |
|---|---|---:|---:|---:|---|
| **1. UE 5.8 Unified Collection** (`200 ep` = `48k` frames, `~10.5 GB`) | `1× RTX 4090` *(or `2×` parallel)* | `3.5 – 4.0 hrs` *(`~1.8h` on 2 pods)* | **`$1.30 – $1.80`** | **`$3.20 – $4.50`** | `fsd-carla-data:/ue58_v5_dataset/` |
| **2. Reality View V2** (`SANA-Sprint 0.6B` Stage 1 + Stage 2 Self-Forcing + Latent cache) | `1× A100 80GB` *(or `L40S 48GB`)* | `7.5 – 11.0 hrs` | **`$9.00 – $15.00`** | **`$14.50 – $22.00`** | `fsd-carla-checkpoints:/reality_view_v2/` |
| **3. Driving Policy V2** (`System 2 QLoRA` + `System 1 Flow` offline) | `1× A100 80GB` *(or `L40S 48GB`)* | `5.0 – 8.0 hrs` | **`$6.50 – $11.50`** | **`$10.50 – $17.50`** | `fsd-carla-checkpoints:/driving_policy_v2/` |
| **4. Optional: Closed-Loop DAgger V2** (reactive CARLA fine-tuning) | `1× RTX 4090` | `2.0 – 3.0 hrs` | **`$0.75 – $1.20`** | **`$1.80 – $2.70`** | `fsd-carla-checkpoints:/driving_policy_v2/` |
| **Modal Volume Storage** (`fsd-carla-data` + `fsd-carla-checkpoints`) | Modal Cloud | Included | **Managed in Modal** | **Managed in Modal** | Datasets + Checkpoints |
| **FULL STACK TOTAL** (Collection + Both Models + Optional DAgger) | — | **`~18 – 26 hrs` GPU** | **`~$17 – $29`** | **`~$29 – $46`** | Full FSD-v15 V5 Stack |

*(Without optional DAgger, stages 1–3 total **`~$16 – $28` Community** / **`~$28 – $44` Secure** over `~16 – 23 hrs` GPU).*

---

## 7. RunPod Launch Commands (Modal Sync Enabled by Default)

```bash
# 1. Collect UE 5.8 unified dataset (incrementally synced every 10 episodes to fsd-carla-data)
python3 infra/runpod/launch_v5_runpod.py --mode collect --cloud COMMUNITY

# Optional: Split collection cleanly across 2 parallel RTX 4090 pods (~1.8 hours wall-clock)
python3 infra/runpod/launch_v5_runpod.py --mode collect --cloud COMMUNITY --ep-start 0 --ep-end 100
python3 infra/runpod/launch_v5_runpod.py --mode collect --cloud COMMUNITY --ep-start 100 --ep-end 200

# 2. Train Reality View V2 (pulls dataset from fsd-carla-data, pushes weights to fsd-carla-checkpoints)
python3 infra/runpod/launch_v5_runpod.py --mode train_reality --cloud COMMUNITY

# 3. Train Driving Policy V2 (pulls dataset from fsd-carla-data, pushes weights to fsd-carla-checkpoints)
python3 infra/runpod/launch_v5_runpod.py --mode train_policy --cloud COMMUNITY
```

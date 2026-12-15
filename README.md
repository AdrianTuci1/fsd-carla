# FSD-CARLA: Vision-Only Autonomous Driving & Interactive 360° Reality View

https://github.com/user-attachments/assets/cc2d9243-514e-4da4-99e7-50b45b207e9f

> **Live CARLA 1.0 (Unreal Engine 5.8) V5-HD + GeoFlow 3D Reality View Showcase (720p H.264 — 2.96 MB)** ([V5-HD + GeoFlow MP4](assets/fsd_carla_v5_hd_geoflow_showcase.mp4) · [poster](assets/fsd_carla_v5_hd_geoflow_poster.png) · [V4 2m30s backup](assets/fsd_carla_ue58_showcase.mp4)): Vision-only closed-loop rollout across **8 `Town10HD` & `Town15` routes (`0` collisions, `39–45 Hz` live)** combining **Driving Policy V5-HD** (`88.5M`, `95.95%` TL acc / `95.35%` RED recall, `97.04%` Sign acc, `32×32` HD BEV + native Explainable AI) and **GeoFlow V5.1 Sharp** (`33.0M`, `~1.2 GB VRAM` FP16, gentle `±14°` orbital 3D view + sculpted 3D ego car & trajectory ribbon).

End-to-end modular vision-only autonomous driving system combining **closed-loop control (30+ FPS)** from 6 synchronized RGB cameras, an interactive **360° Reality View** generated in 8-frame chunks (`~150–200 ms` distilled), and a **sub-millisecond deterministic geometric overlay** (predicted trajectory ribbon, directional chevrons, and 3D ego car with steered front wheels & brake lights).

- **Zero local training**: all training runs in the cloud on **Modal.com**, **Verda Cloud** (Terraform), **RunPod**, or **GCP**.
- **Zero manual dataset work**: supports **CARLA 1.0 (UE 5.8)** multi-town collection + online balanced DAgger/PPO on **Modal** as well as open-source 6-camera datasets (`rethinklab/Bench2Drive-V0.0.4` + lossless `.npz` depth, `rethinklab/Bench2Drive` Mini/Base, and `nuScenes`), with **Pseudo-Orbital 3D Splatting + Held-Out Camera NVS** for Reality View supervision.
- **Cloud Run GPU (`nvidia-l4`) simulation prototyping**: Terraform + Docker setup supporting both scale-to-zero **Replay + Kinematic Bicycle** mode and **Headless CARLA 0.9.15 Vulkan** mode, plus a **GCE `g2-standard-8` (L4)** Terraform module for multi-hour `Town05` benchmarks and optional DAgger.

---

## V4 Benchmark Results (CARLA 1.0 / Unreal Engine 5.8)

**V4 Architecture Upgrades**: Stride-4 `72×128` 4-scale ConvNeXt-Tiny FPN (16× spatial area vs Stride-16), BEVDepth 32-bin depth-distribution lifting, 8-channel `256×256` BEV + `Z=8` 3D Voxels, high-res `1024×576` front-camera 2D TL/Ped heatmap head (`sigmoid`-bounded), BF16 streaming inference (`30.9 FPS`), balanced multi-town DAgger + KL-PPO (`policy_v4_best.pt`), and road-masked anti-noise vectorized BEV rendering.

| Metric | V3 Baseline (`Town10HD`, 12 routes) | V4 Stride-4 Final (`Town10HD` + `Town15`, 30 routes) |
| :--- | :--- | :--- |
| **Mean Driving Score** | `30.33` | **`32.78`** *(top 3 routes: `95.6`, `95.4`, `95.4`)* |
| **Mean Route Completion** | `32.76%` | **`44.92%`** |
| **Route Terminations (30 routes)** | — | **`7/30` completed** (`95.1%–95.6%`) · `1` `max_steps` · **`15/30` `stuck`** · `3` vehicle col · `4` static col |
| **Collisions / km & Total Collisions** | `3.15` | **`1.32` / km** (`-58%`, **`7` total**: `3` vehicle, `4` static) |
| **Pedestrian Collisions / Crosswalk Yields** | — | **`0` collisions** · **`7/8` (`87.5%`)** clean crosswalk yields |
| **Red Light / Solid Lane Infractions** | — | **`15` red-light** · **`87` solid-lane** (across 30 routes) |
| **Control Throughput** | `42.0 FPS` (`FP16`) | **`30.9 FPS`** (`BF16` Stride-4 + BEVDepth) |

### Offline Perception Metrics (2,936 Validation Windows from 24,837 UE 5.8 Multi-Town Frames)

- **Traffic Lights (`policy_v4_perc_v2.pt` -> `policy_v4_best.pt`)**: Accuracy **`93.36%`** · RED Precision **`94.22%`** · RED Recall **`85.52%`** · RED F1 **`89.66%`**
- **BEV & 3D Voxels (`policy_v4_perc_v2.pt`, with Stage 2 Ep 1–12 peaks)**: Drivable Road IoU **`63.34%`** *(`69.41%` peak)* · 3D Voxel IoU **`59.74%`** *(`66.31%` peak)* · Vehicle IoU **`32.90%`** *(`37.68%` peak)* · Construction **`25.82%`** · Crosswalk **`24.66%`** · Solid Lane **`21.24%`** *(`25.96%` peak)* · Dashed Lane **`17.48%`** *(`23.46%` peak)*
- **Pedestrians & Trajectory**: Pixel-level Pedestrian Recall **`39.71%`** / Precision **`0.70%`** @ 0.45 *(Stage 2 Ep 8 peak: `22.91%` precision / `10.26%` IoU)* · Offline Trajectory ADE **`0.92 m`** *(`0.38–0.58 m` closed-loop with DAgger on straight/curved roads)*

### Known Limitations (V4)

- **Static parked roadside vehicles**: In CARLA 1.0 (UE 5.8), parked roadside cars/vans are static map environment objects rather than actors in `self._npc_vehicles`, so dynamic BEV vehicle labels treat them as background rather than vehicles. *(Next fix: include `world.get_environment_objects` vehicle bounding boxes in static BEV targets.)*
- **Remaining red-light infractions (`15 / 30 routes`)**: Caused by the remaining `~14.5%` missed RED frames (`85.52%` recall under heavy rain/sunset/oblique intersections) combined with the strict `SafetyShield` threshold (`red_light_prob_thresh=0.65`, `24 m` horizon, `2.6 m/s²` braking cap) tuned to eliminate false stops on open roads.

---

## V5 Architecture — Tesla FSD v15 Paradigm (In Progress)

Next-generation **V5** stack upgrading both closed-loop control and generative Reality View around a single shared encoder (see [`docs/FSD_V15_V5_BLUEPRINT.md`](docs/FSD_V15_V5_BLUEPRINT.md)):

- **Driving Policy V5 ([`models/driving_policy/v5_vla/`](models/driving_policy/v5_vla/__init__.py))**:
  - **Shared Universal Vision Encoder (`ConvNeXt-Tiny`)** with 3D camera ray & camera embeddings, exported via `shared_uve_best.pt` so Policy V5 and Reality View V5 share the exact same latent space.
  - **Native V5 Scene Grounding & Explainable AI ([`scene_grounding.py`](models/driving_policy/v5_vla/scene_grounding.py))**: Decodes `8 × 128 × 128` semantic BEV (drivable road, solid/dashed lanes, crosswalks, vehicles, pedestrians, work zones, ego route), traffic light state + distance, traffic sign state + distance, and front-camera 2D TL/pedestrian heatmaps **directly from V5's Shared UVE** (zero V4 fallback).
  - **System 2 VLM (`Qwen/Qwen2.5-3B-Instruct` LoRA, 5–10 Hz)**: Jointly trained on `scene_captions` for natural-language CoT scene explanations + 4-class hazard risk attribution (`vehicle`, `pedestrian`, `red_light`, `stop_sign`) + `16` continuous decision latents.
  - **System 1 Flow-Matching Action Expert (`prod_40m`, 20–30 Hz)**: Deterministic 2-step Rectified Flow predicting `16` waypoints, target speed, stop probability, `[steer, throttle, brake]`, and per-camera Cross-Attention Saliency.
- **Reality View V5 ([`sana_self_forcing.py`](models/reality_view/sana_self_forcing.py))**:
  - **`SANA-Sprint 0.6B` LoRA + `DC-AE 32×`** + `ZeroInitCausalTemporalBlock` (Rolling KV-Cache, Warm-Start Self-Forcing) conditioned strictly on the frozen `Shared UVE` of Policy V5, with automatic per-epoch GT-vs-Pred visual PSNR verification.

| V5 Milestone | Status | Details |
|---|---|---|
| **UE 5.8 Unified Dataset (`ue58_v5_dataset`)** | **Completed** | `200` compressed multi-town `.npz` shards (`Town10HD`, `Town15`, `Town03`, `Town04`, `Town05`) stored in Modal (`fsd-carla-data`) |
| **V5 Modular Architecture + Native XAI & UVE Parity Fixes** | **Completed (Code Ready)** | `v5_vla` scene grounding + CoT + System 1 saliency + SANA-SF velocity & UVE alignment ready for sequential V5 training |
| **Driving Policy V5 Training & Closed-Loop Eval** | Pending Compute | Train `train_vla_v5.py` -> export `shared_uve_best.pt` |
| **Reality View V5 Training (`Stage 1 -> Stage 2`)** | Pending Policy V5 | Conditioned on frozen `shared_uve_best.pt` + per-epoch PNG preview gate |

---

## Architecture & Latency Budget

```text
[6 Synchronized RGB Cameras (512x288)]
       │
       ├──► [Module 1: Perception & Vector Space] (~15-18 ms, FP16)
       │         DINOv2-Small / ConvNeXt-Tiny + Static 3D Rays + 384 Sparse 3D Queries + T=4 Odometry Queue
       │         ▼
       │    [Module 2: Decision Policy + Pure Pursuit PID] (~3-5 ms, ~4.5M params)
       │         Route GPS [10,2] + Speed -> Waypoints [8,2] + target_speed + stop_logit -> (steer, throttle, brake)
       │
       └──► [Module 3: Reality View Generator] (~150-200 ms / 8-frame chunk, 2-4 steps)
                 Spatio-Temporal DiT + Rectified Flow over Frozen 3D Causal VAE
                 Cond: 6-cam latents + Vector Space + [sin(θ), cos(θ)] + last_latent
                 ▼
            [Module 4: Deterministic Overlay (< 1 ms)]
                 Projected trajectory ribbon + directional chevrons + 3D car (steer & brake lights)
                 ▼
            Split-Screen WebSocket UI (6-cam grid + BEV Vector Space + 360° mouse/touch Reality View)
```

---

## Existing Datasets Matrix (Zero Data Collection Needed)

| Dataset Key | Source / Repo | Modalities | Role |
| :--- | :--- | :--- | :--- |
| `bench2drive_v004` | `rethinklab/Bench2Drive-V0.0.4` + `rethinklab/Bench2Drive-V0.0.4-depth` | 1,100 uniform CARLA clips (44 scenarios), 6 RGB cams + `.npz` float depth @ 10 Hz | Primary training + Pseudo-Orbital 3D reprojection |
| `bench2drive_mini` | `rethinklab/Bench2Drive` (first 10 clips) | 6 RGB cams + annotations | Fast cloud pipeline validation |
| `bench2drive_base` | `rethinklab/Bench2Drive` (1,000 clips) | 6 RGB cams + annotations | Large-scale BC Policy + Held-Out NVS |
| `nuscenes_v1` | `nuScenes` (6 surround cams) | Real-world 6 RGB cams + poses | Real-world domain transfer |
| `synthetic` | Procedural `SyntheticDrivingAdapter` | 6 RGB cams + exact analytical depth | CI tests & zero-download Cloud Run demo |

`Town05` is strictly held out as the **Out-of-Distribution (OOD)** validation & closed-loop benchmark split.

---

## Cloud Training (Modal.com, Verda Cloud, RunPod)

### Option A: Modal.com (Recommended Fastest Start)
```bash
# 1. Download existing Bench2Drive clips into Modal Volume (no local disk used)
modal run infra/modal/train_modal.py::download_bench2drive --subset bench2drive_mini --max-clips 10

# 2. Precompute frozen Causal VAE latents + pseudo-orbital views on A10G
modal run infra/modal/train_modal.py::precompute_latents --dataset bench2drive_mini

# 3. Train Modules 1 + 2 (Perception + Vector Space + Decision Policy) on A100-80GB
modal run infra/modal/train_modal.py::train_policy --dataset bench2drive_v004 --epochs 20

# 4. Train Module 3 (Reality View DiT Flow Matching) + 4-step Distillation on H100
modal run infra/modal/train_modal.py::train_reality_view --stage flow --epochs 30
modal run infra/modal/train_modal.py::train_reality_view --stage distill --epochs 10 --teacher-ckpt /checkpoints/reality_view/reality_view_flow_latest.pt
```

### Option B: Verda Cloud (Terraform H100/B200)
```bash
export VERDA_CLIENT_ID=... VERDA_CLIENT_SECRET=...
cd infra/terraform/verda
terraform init && terraform apply
```

### Option C: RunPod (Terraform or GraphQL Launcher)
```bash
export RUNPOD_API_KEY=...
python3 infra/terraform/runpod/launch_runpod.py up --image ghcr.io/your-org/fsd-carla-train:latest --gpu-type "NVIDIA A100 80GB PCIe"
```

---

## Prototyping Simulation on Google Cloud Run GPU (`nvidia-l4`)

Cloud Run supports **NVIDIA L4 (24 GB VRAM)** with scale-to-zero, GCS FUSE mounts, and native WebSockets (up to 60 minutes per connection). Two modes are provided in [`infra/terraform/gcp_cloudrun/`](infra/terraform/gcp_cloudrun/main.tf):

1. **`sim_mode = "replay"` (Recommended Default)**:
   - Uses `docker/Dockerfile.cloudrun-sim` (`~4 GB` image, fast cold start).
   - Streams existing Bench2Drive clips from GCS FUSE (`/mnt/gcs/datasets`) + runs a live **Kinematic Bicycle Model** + full FP16 Inference Engine + Split-Screen 360° WebSocket UI.
2. **`sim_mode = "carla_headless"`**:
   - Uses `docker/Dockerfile.carla-cloudrun` (CARLA 0.9.15 `-vulkan -RenderOffScreen -nosound` with LunarG Vulkan loader compatibility for Cloud Run's NVIDIA 570+/580+ host drivers).
   - Keep in mind Cloud Run enforces a 60-minute max WebSocket request timeout and slower cold pulls for large Unreal containers; for multi-hour `Town05` closed-loop evaluation or DAgger, deploy [`infra/terraform/gcp_gce_carla/`](infra/terraform/gcp_gce_carla/main.tf) (`g2-standard-8` Spot L4 VM).

```bash
cd infra/terraform/gcp_cloudrun
cp terraform.tfvars.example terraform.tfvars
terraform init && terraform apply
```

---

## Local Verification (CPU-Only, No Local Training)

```bash
make test
```

---

## V5 Driving Policy & Reality View — Architecture, Experiment Log & Findings

> **For humans & AI agents cloning this repo**: This section records the complete V5 architecture, verified RunPod training runs on the 200-shard UE 5.8 dataset (`modal://fsd-carla-data/ue58_v5_dataset`, 175 train / 25 unseen val episodes, `frame_stride=2`), and the exact architectural lessons learned. See [`docs/FSD_V5_PRODUCTION_GUIDE.md`](docs/FSD_V5_PRODUCTION_GUIDE.md) for adaptation knobs.

### V5-HD Autonomous Driving Policy (End-to-End Dual-System + HD BEV Grounding)

```text
6 Cameras RGB (288x512) + 3D Plücker Rays
        │
        ▼
┌──────────────────────────────────────────────────────────┐
│ Shared UVE (ConvNeXt-Tiny FPN, 256-dim)                  │  models/common/uve_backbone.py
└──────┬────────────────────────────────────┬──────────────┘
       │ 9x16 HD tokens (6x finer)          │ 4x6 fast tokens (144 tokens)
       ▼                                    ▼
┌────────────────────────────────┐  ┌────────────────────────────────────────────┐
│ V5SceneGroundingHead (HD BEV)  │  │ System 2: Compact Transformer (~14.4M)     │  5–10 Hz
│  • 32x32 -> 128x128 BEV (8-ch) │  │  • 8 layers, d=384, 8 heads (from scratch) │  (Qwen2.5-3B
│  • Solid/Dashed Lanes, Cars,   │  │  • Fuses 6-cam + nav_cmd -> 16 intents     │   optional)
│    Peds, Obstacles, Crosswalk  │  └─────────────────────┬──────────────────────┘
│  • TL (4-cl + dist + 2D HM)    │                        ▼
│  • Signs (5-cl + dist)         │  ┌────────────────────────────────────────────┐
│  • 2D Ped HM + Camera Saliency │  │ System 1: Flow-Matching Expert (~40M)      │  35–45 FPS
└──────┬─────────────────────────┘  │  • 16 waypoints (3.2s) + steer/thr/brake   │
       │                            └─────────────────────┬──────────────────────┘
       ▼                                                  ▼
┌────────────────────────────────────────────────────────────────────────────────┐
│ Deterministic Safety Shield (models/driving_policy/v1/safety_shield.py)        │
│  • Temporal red-light debounce (2-frame confirm, 0.5s hold) + smooth ramp      │
│  • STOP / YIELD / WORK_ZONE / Crosswalk pedestrian caution                     │
│  • Anti-Oncoming Lane Guard (steering nudge away from solid_lane ch 6)         │
└────────────────────────────────────────────────────────────────────────────────┘
```

### Reality View V5 — GeoFlowRealityView (Geometry-Guided 3D Generative 360° View)

```text
6 Cameras RGB + Depth (depths_low / Depth-Anything-V2-Small) + Target Orbital Camera Pose (yaw, pitch, radius, height)
        │
        ▼
┌─────────────────────────────────────────────────────────────────────────┐
│ Vectorized 3D Pinhole Projection (models/reality_view/geo_flow_refiner) │  Exact CARLA -> ISO extrinsics
│  • Projects 6 ego cameras directly onto the target 360° orbital view    │  -> proj_rgb + proj_mask (holes)
└──────────────────────────────────┬──────────────────────────────────────┘
                                   ▼
┌─────────────────────────────────────────────────────────────────────────┐
│ GeoFlowRealityView — 3D-Bridge Rectified Flow (15.1M params, 4 steps)  │  < 1 GB VRAM (FP16), 35–50 FPS
│  • Starts from visible 3D pixels + Gaussian noise ONLY in occluded holes│
│  • Hallucinates ego car + fills missing asphalt/curbs/buildings/sky     │
└──────────────────────────────────┬──────────────────────────────────────┘
                                   ▼
         Full-Color 360° Rotatable Reality View (256x448 / real-time)
```

### Driving Policy Run Comparison (25 Unseen Validation Episodes)

| Experiment | System 2 Architecture | Grounding Resolution | GPU & Cost | Best `val_loss` | `val_tl_acc` | `val_red_rec` | `val_sign_acc` | `val_solid_iou` (oncoming) | `val_veh_iou` | Modal Checkpoint |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **V5 Qwen2.5-3B LoRA** *(stopped at Ep 3/8)* | Qwen2.5-3B + LoRA (`92.6M` trainable / `3.18B` total) | `4×6` tokens, `16×16` BEV | L40S 48GB (`$0.79/h`, 14.5m/ep) | `1.1877` *(Ep 3)* | `94.4%` | `95.6%` | `95.5%` | `0.2756` | `0.0236` | `driving_policy_v5` |
| **V5 Compact Scratch** *(12/12 ep completed)* | 8-layer Transformer from scratch (`14.4M` S2 / `88.4M` total) | `4×6` tokens, `16×16` BEV | RTX A6000 48GB (`$0.69/h`, 5.9m/ep, `~$0.82`) | `1.1010` *(Ep 5)* | `95.0%` *(Ep 6)* | `89.8%` *(Ep 6)* → `68.6%` *(Ep 12)* | `97.4%` *(Ep 6)* | `0.3380` *(Ep 11)* | `0.1151` *(Ep 9)* | `driving_policy_v5_compact` |
| **V5-HD Compact** *(12/12 ep completed)* | 8-layer Transformer from scratch (`88.5M` total, 35–45 FPS) | **`9×16` HD tokens (6× finer), `32×32` BEV (4× finer) + `pos_weight`** | RTX A6000 48GB (`$0.69/h`, 5.8m/ep, `~$0.86`) | `1.2306` *(Ep 7)* | **`95.95%`** *(Ep 10–11)* | **`95.35%`** *(88.7% prec, 42 FP / 16 FN)* | **`97.04%`** *(Ep 5)* | `0.3021` *(+`0.551` crosswalk)* | **`0.1667`** *(+45% vs Compact)* | `driving_policy_v5_hd` |
| **V5.2 Temporal+Direction** *(6/6 ep warm-start on Kaggle)* | **V5-HD + 3-frame `SE(3)` Temporal BEV + HD BEV→System1 + `2.5×` Lateral/Heading/Guard Loss** | **`9×16` HD + 3-frame BEV (`0.329 m` lat err, `-38%`)** | **Kaggle Free T4 (`$0.00`, ~1.9h/ep)** | `1.1658` *(Ep 1)* / `1.1771` *(Ep 6)* | **`96.14%`** *(Ep 6)* | **`95.64%`** *(88.7% prec, 42 FP / 15 FN)* | `96.47%` | **`0.3145`** *(+`0.586` crosswalk)* | **`0.1851`** *(+11% vs V5-HD)* | `driving_policy_v52` |

### Reality View 360° Run Comparison (Unseen Daytime Validation Scenes)

| Experiment | Architecture | Params / Inference VRAM | GPU & Cost | Daytime Val PSNR | Visual Result | Modal Checkpoint |
| :--- | :--- | :---: | :---: | :---: | :--- | :--- |
| **SANA-Sprint 0.6B** *(stopped Ep 1)* | `Sana_Sprint_0.6B` + frozen UVE | `600M` (~4+ GB) | RTX A6000 | `10.75 dB` | Noisy/broken (`SCMScheduler` TrigFlow mismatch) | — |
| **SANA-600M 512px** *(stopped Ep 1)* | `Sana_600M_512px` Flow + 360° orbital | `600M` (~4+ GB) | RTX A6000 | `6.94 dB` | Dark speckles (`4×6` UVE tokens lack spatial texture) | — |
| **FF3D View Synth** *(stopped Ep 1)* | Pure-neural 3D Cross-Attn Transformer | `24.1M` (< 1 GB) | RTX A6000 | `11.30 dB` *(daytime)* | Flat grey blur (nighttime val frames inflated mean to 21.3 dB) | — |
| **GeoFlowRealityView V5.0** *(8/8 ep completed)* | 3D Projection (`72×128`) + 4-step 3D-Bridge Flow | `15.1M` (< 1 GB FP16, 35–50 FPS) | RTX A6000 (`$0.69/h`, `~63m`, `$0.75`) | `17.59 dB` *(up to `22.0 dB`)* | Full-color 3D rotatable, soft L1 texture, orbital center blob | `reality_view_geoflow` |
| **GeoFlow V5.1 Sharp** *(best Ep 4 saved)* | **2× HD 3D Proj + Temporal Under-Car Ground + `ego_mask` + VGG Perceptual Loss** | **`33.0M` (~1.2 GB FP16, 25–35 FPS)** | RTX A6000 (`$0.69/h`, `~3.2h`, `~$2.30`) | **`16.43 dB`** *(10-scene mean w/ ego car removed, up to `19.3 dB`)* | **Crisp lane markings/arrows/crosswalks, continuous road under car (Three.js-ready), zero flicker** | `reality_view_geoflow_v51` |

### Key Root Causes & Fixes Discovered During V5 Iteration
1. **Scratch Compact System 2 (`14.4M`) outperformed Qwen2.5-3B LoRA (`3.18B`)** on 200 CARLA episodes: lower `val_loss` (`1.101` vs `1.188`), **2.4× faster per epoch**, **~3× faster inference (35–45 FPS)**, and ~0.35 GB VRAM (FP16).
2. **Label/Channel Alignment (`models/driving_policy/v5_vla/scene_grounding.py`)**: Fixed swapped `SIGN_LABELS` (`CONSTRUCTION`/`YIELD`) and `BEV_CHANNEL_NAMES` so grounding outputs and explanations match `data_pipeline/bev_targets.py` (`0=vehicle, 1=pedestrian, 2=obstacle, 3=drivable, 4=construction, 5=lane_dashed, 6=lane_solid, 7=crosswalk`) 100%.
3. **BEV Vehicle Ceiling (`0.115` IoU in Compact V5)**: Pooling 6 cameras to `4×6` tokens erased distant/parked/oncoming vehicles. **V5-HD** decouples grounding resolution (`grounding_pool_hw=[9, 16]`, `grounding_bev_grid=32`, per-channel `pos_weight`) while keeping fast `4×6` tokens for System 2/1.
4. **Late-Epoch Red-Light Overfitting**: `val_red_rec` peaked at `89.8%` (Ep 6) and dropped to `68.6%` (Ep 12). **V5-HD** adds `Dropout(0.25)` to `tl_head`/`sign_head` and photometric brightness/contrast jitter (`±15%`) during training.
5. **Production `SafetyShield` (`models/driving_policy/v1/safety_shield.py`)**: Added temporal red-light debounce (`2`-frame confirm, `0.5s` hold), smooth progressive braking envelope, crosswalk (`ch 7`) pedestrian caution, and solid-lane (`ch 6`) anti-oncoming steering nudge.
6. **Geometry-Guided 3D-Bridge Flow (`models/reality_view/geo_flow_refiner.py`)**: Pure-neural diffusion/transformers cannot learn 3D camera geometry from scratch in 1 hour on 250 shards. Explicitly projecting the 6 RGB+depth cameras onto the target orbital view first and running a 4-step 3D-Bridge Rectified Flow to inpaint occluded holes + ego car works from Epoch 1 (`15.67 -> 17.59 dB` on daytime scenes, `15.1M` params, < 1 GB VRAM FP16).
7. **Why True Photorealistic Reality View Requires a 1B+ Generative Diffusion Model (`Sana_1600M_512px` + Self-Forcing & Self-Conditioning)**: While `GeoFlow V5.1 Sharp` (`33M` from scratch) produces crisp road markings and continuous under-car asphalt in `< 1.2 GB` VRAM, a small scratch UNet lacks world priors and **cannot photorealistically inpaint unseen regions** (tall buildings, sky, roofs, occluded street corners). The only professional, production-grade path is a **1B+ pretrained Linear-Attention diffusion model (`Sana_1600M_512px`, `1.6B`)** conditioned on aligned `DC-AE 32×` 3D projections (`ZeroInit3DControlAdapter`), trained for **24–44 GPU hours on larger multi-angle datasets** using **Self-Forcing + Self-Conditioning + Rolling KV-Cache**, and distilled to **1–2 steps (INT8/FP8)** to sustain **30–40 FPS in `< 4 GB VRAM`**. The complete 4-stage pipeline is ready in [`models/reality_view/sana_3d_self_forcing.py`](models/reality_view/sana_3d_self_forcing.py), [`training/reality_view/precompute_sana3d_latents.py`](training/reality_view/precompute_sana3d_latents.py), [`training/reality_view/train_sana3d_self_forcing.py`](training/reality_view/train_sana3d_self_forcing.py), and [`scripts/run_rtx3090_sana3d_pipeline.sh`](scripts/run_rtx3090_sana3d_pipeline.sh).

---

### Future Improvement Roadmap (When Compute Budget Is Available)

> **Note for future iterations (humans & AI agents):** V5-HD currently drives 100% autonomously (zero CARLA autopilot/oracle in the loop, using only 6 RGB cameras + `ego_speed` + coarse GPS route), but is visibly **undertrained** due to the small ~200-episode (~1 hr) pure Behavior Cloning dataset. Prioritize these upgrades in exact impact order:

1. **DAgger + Lateral Perturbation Recovery Data (`500 – 1,500+` episodes, highest ROI for lane centering):**
   - Pure expert demonstrations stay perfectly centered, causing **covariate shift** in closed-loop: once the policy drifts 40–50 cm toward the curb or oncoming line, it enters out-of-distribution states and hugs the road edge.
   - Fix: collect recovery episodes with synthetic lateral/yaw perturbations during expert driving + run on-policy **DAgger** rounds (`infra/modal/carla_modal.py::run_dagger`) so the policy explicitly learns strong lane-centering recovery.
2. **Temporal BEV Fusion (`4 – 6` odometry-warped history frames):**
   - `V5SceneGroundingHead` currently decodes BEV from single-frame pooled tokens (`6 × 9×16`), causing occasional flickering or missed vehicles/pedestrians during turns and occlusions.
   - Fix: add a lightweight temporal BEV queue warped by `relative_pose_se3` (as in V4 / BEVFormer) so vehicles, lanes, and crosswalks remain temporally persistent.
3. **Dedicated High-Res Front Camera Branch (`front_rgb_hr`) for Distant Traffic Lights & Lane Markings:**
   - Feed native high-resolution crops of the front camera directly into the traffic-light/sign and lane heads so distant lights (`35 – 50 m`) and faded road markings are no longer bottlenecked by downscaled `288×512` inputs.
4. **Photorealistic 360° Reality View V6 (`Sana_1600M_512px` + Self-Forcing & Self-Conditioning):**
   - Run the prepared 4-stage pipeline ([`scripts/run_rtx3090_sana3d_pipeline.sh`](scripts/run_rtx3090_sana3d_pipeline.sh)) for **24–44 GPU hours** on a larger multi-angle orbital dataset (`500+` shards) and distill to **1–2 steps (INT8/FP8)** for **30–40 FPS @ < 4 GB VRAM**.



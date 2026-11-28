# FSD-CARLA: Vision-Only Autonomous Driving & Interactive 360° Reality View

https://github.com/user-attachments/assets/e41d6f17-a1cb-4d0e-b34f-4ba4a029e5bf

> **Live CARLA 1.0 (Unreal Engine 5.8) Perception V3 Vision-Only Highlight Reel (2m 30s / 150.0s, 720p H.264 — 7.17 MB)** ([backup MP4](assets/fsd_carla_ue58_showcase.mp4) · [poster](assets/fsd_carla_ue58_showcase_poster.png)): Strict vision-only closed-loop rollout in `Town10HD` (`42.0 FPS`, `30.33` driving score across 12 diverse routes, up to `90.4%` route completion / `404.7 m` in HardRainSunset) powered by **unfrozen UE 5.8 8-channel BEV + 3D Voxel fine-tuning**, **voxel-confirmed SafetyShield** (`Z > 0.5 m` cluster filter + `±2.0 m` crosswalk corridor), **crisp ridge-NMS dashed/solid lanes + zebra crosswalks**, and **illuminated BEV traffic-light stop bars** across Heavy Rain, Dense Traffic, Pedestrian Crosswalks, Work-Zones & Intersections.

End-to-end modular vision-only autonomous driving system combining **closed-loop control (24+ FPS)** from 6 synchronized RGB cameras, an interactive **360° Reality View** generated in 8-frame chunks (`~150–200 ms` distilled), and a **sub-millisecond deterministic geometric overlay** (predicted trajectory ribbon, directional chevrons, and 3D ego car with steered front wheels & brake lights).

- **Zero local training**: all training runs in the cloud on **Modal.com**, **Verda Cloud** (Terraform), **RunPod**, or **GCP**.
- **Zero new data collection**: professional ETL adapters built on **existing open-source 6-camera datasets** (`rethinklab/Bench2Drive-V0.0.4` + lossless `.npz` depth, `rethinklab/Bench2Drive` Mini/Base, and `nuScenes`), with **Pseudo-Orbital 3D Splatting + Held-Out Camera NVS** for Reality View supervision.
- **Cloud Run GPU (`nvidia-l4`) simulation prototyping**: Terraform + Docker setup supporting both scale-to-zero **Replay + Kinematic Bicycle** mode and **Headless CARLA 0.9.15 Vulkan** mode, plus a **GCE `g2-standard-8` (L4)** Terraform module for multi-hour `Town05` benchmarks and optional DAgger.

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

# FSD-CARLA: Vision-Only Autonomous Driving & Interactive 360° Reality View

https://github.com/user-attachments/assets/b9819178-dde0-42e4-bd84-377f69e647a7

> **Live CARLA 1.0 (Unreal Engine 5.8) Perception V4 Vision-Only Highlight Reel (2m 30s / 150.0s, 720p H.264 — 7.56 MB)** ([backup MP4](assets/fsd_carla_ue58_showcase.mp4) · [poster](assets/fsd_carla_ue58_showcase_poster.png)): Strict vision-only multi-town closed-loop rollout across `Town10HD` and `Town15` (`30.9 FPS` BF16, **`32.78`** mean driving score across 30 routes vs `30.33` V3 on 12 routes, **`44.92%`** mean route completion with **7 full route completions up to `95.6%`** and **`0` pedestrian collisions**) powered by **Stride-4 (`72×128`) 4-scale ConvNeXt-Tiny FPN**, **32-bin BEVDepth distribution lifting**, **high-res `1024×576` 2D TL/Ped heatmaps (`93.36%` TL accuracy / `94.22%` RED precision)**, and **road-masked anti-noise vectorized BEV rendering**.

End-to-end modular vision-only autonomous driving system combining **closed-loop control (30+ FPS)** from 6 synchronized RGB cameras, an interactive **360° Reality View** generated in 8-frame chunks (`~150–200 ms` distilled), and a **sub-millisecond deterministic geometric overlay** (predicted trajectory ribbon, directional chevrons, and 3D ego car with steered front wheels & brake lights).

- **Zero local training**: all training runs in the cloud on **Modal.com**, **Verda Cloud** (Terraform), **RunPod**, or **GCP**.
- **Zero manual dataset work**: supports **CARLA 1.0 (UE 5.8)** multi-town collection + online balanced DAgger/PPO on **Modal** as well as open-source 6-camera datasets (`rethinklab/Bench2Drive-V0.0.4` + lossless `.npz` depth, `rethinklab/Bench2Drive` Mini/Base, and `nuScenes`), with **Pseudo-Orbital 3D Splatting + Held-Out Camera NVS** for Reality View supervision.
- **Cloud Run GPU (`nvidia-l4`) simulation prototyping**: Terraform + Docker setup supporting both scale-to-zero **Replay + Kinematic Bicycle** mode and **Headless CARLA 0.9.15 Vulkan** mode, plus a **GCE `g2-standard-8` (L4)** Terraform module for multi-hour `Town05` benchmarks and optional DAgger.

---

## V4 Benchmark Results (CARLA 1.0 / Unreal Engine 5.8)

**V4 Architecture Upgrades**: Stride-4 `72×128` 4-scale ConvNeXt-Tiny FPN (16× spatial area vs Stride-16), BEVDepth 32-bin depth-distribution lifting, 8-channel `256×256` BEV + `Z=8` 3D Voxels, high-res `1024×576` front-camera 2D TL/Ped heatmap head (`sigmoid`-bounded), BF16 streaming inference (`30.9 FPS`), balanced multi-town DAgger + KL-PPO (`policy_v4_best.pt`), and road-masked anti-noise vectorized BEV rendering.

| Metric | V3 Baseline (`Town10HD`, 12 routes) | V4 Stride-4 Final (`Town10HD` + `Town15`, 30 routes) |
| :--- | :--- | :--- |
| **Mean Driving Score** | `30.33` | **`32.78`** (top routes: `95.6`, `95.4`, `95.4`) |
| **Mean Route Completion** | `32.76%` | **`44.92%`** (**7 routes completed** at `95.1%–95.6%`) |
| **Collisions / km** | `3.15` | **`1.32`** (`-58%`, 7 total across 30 routes) |
| **Pedestrian Collisions / Crosswalk Yields** | — | **`0` collisions** · **`7/8` (`87.5%`)** clean yields |
| **Control Throughput** | `42.0 FPS` (`FP16`) | **`30.9 FPS`** (`BF16` Stride-4 + BEVDepth) |
| **Offline Perception (24,837 UE 5.8 frames across `Town10HD`, `Town15`, `Town12`)** | `82.6%` TL acc | **`93.36%` TL Acc** · **`94.22%` RED Prec** (`85.52%` Rec, `89.66%` F1)<br>`63.34%` Road IoU (`69.41%` peak) · `59.74%` 3D Voxel IoU (`66.31%` peak) · `32.90%` Veh IoU (`37.68%` peak) · `21.24% / 17.48% / 24.66%` Solid/Dashed/Crosswalk IoU |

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

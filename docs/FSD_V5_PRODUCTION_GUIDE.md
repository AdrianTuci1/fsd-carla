# FSD-CARLA V5 Autonomous Driving Policy — Production Guide

Ghid practic pentru arhitectura, antrenarea, evaluarea și adaptarea sistemului **Driving Policy V5** (fără model generativ Reality View).

---

## 1. Arhitectura Sistemului (End-to-End + Explainable Grounding + Safety Shield)

```
6 Camere RGB (288x512) + 3D Plücker Rays
        │
        ▼
┌─────────────────────────────────────────┐
│ Shared UVE (ConvNeXt-Tiny FPN, 256-dim) │  models/common/uve_backbone.py
└──────┬──────────────────────┬───────────┘
       │                      │
       ▼                      ▼
┌─────────────────────┐ ┌──────────────────────────────────────┐
│ V5SceneGroundingHead│ │ System 2: Qwen2.5-3B-Instruct (LoRA) │  5–10 Hz
│  • BEV 8-ch 128x128 │ │  • Răspunde la nav_cmd + 6-cam tokens│
│  • TL 4-cl + dist   │ │  • Emite 16 intent_latents + 4 risks │
│  • Sign 5-cl + dist │ └──────────────────┬───────────────────┘
│  • 2D TL/Ped HM     │                    │
└──────┬──────────────┘                    ▼
       │                ┌──────────────────────────────────────┐
       │                │ System 1: Flow Action Expert (40M)   │  20–30 Hz
       │                │  • 16 waypoints (3.2s) + steer/thr/br│
       │                └──────────────────┬───────────────────┘
       ▼                                   ▼
┌──────────────────────────────────────────────────────────────┐
│ Deterministic Safety Shield (models/driving_policy/v1/)      │
│  • Oprire fermă la RED / YELLOW / STOP / Pietoni / Obstacole │
│  • Limitare viteză la WORK_ZONE / YIELD                      │
│  • Anti-Contrasens: corecție direcție față de lane_solid(c6) │
└──────────────────────────────────────────────────────────────┘
```

### Cum sunt recunoscute regulile de circulație și benzile de sens opus
1. **Semafoare (`TL_LABELS`)**: `NONE (0), GREEN (1), YELLOW (2), RED (3)` + distanță (`m`) + heatmap 2D frontal.
   - Antrenat cu **class weights `(0.35, 1.5, 2.5, 3.5)`** ca să nu ignore cadrele rare cu semafor roșu/galben.
2. **Semne de circulație (`SIGN_LABELS`)**: `NONE (0), STOP (1), CONSTRUCTION (2), SPEED_LIMIT (3), YIELD (4)` + distanță (`m`).
   - Antrenat cu **class weights `(0.35, 3.5, 2.5, 1.8, 2.5)`**.
3. **Benzi de sens opus & Obstacole (`BEV_CHANNEL_NAMES`, 8 canale `128×128`)**:
   - `0: vehicle`, `1: pedestrian`, `2: obstacle`, `3: drivable`, `4: construction`, `5: lane_dashed`, `6: lane_solid` *(linia continuă care separă sensul opus!)*, `7: crosswalk`.
   - `lane_solid` are cea mai mare pondere (`3.0`) în loss-ul BEV BCE+Dice, iar la inferență `SafetyShield.compute_lane_steer_correction()` împinge ușor direcția înapoi în banda proprie dacă mașina se apropie de linia continuă din stânga (contrasens).

---

## 2. Cum adaptezi ușor sistemul

| Ce vrei să schimbi | Fișier & Parametru |
| :--- | :--- |
| Hiperparametri antrenare (LR, epoci, batch, stride, backbone) | `configs/train_policy_v5_vla.yaml` |
| Pondere clase semafoare / semne / canale BEV | `_TL_CLASS_WEIGHTS`, `_SIGN_CLASS_WEIGHTS`, `_BEV_CHANNEL_WEIGHTS` în `models/driving_policy/v5_vla/scene_grounding.py` |
| Praguri de frânare (roșu, STOP, pietoni, distanțe, anti-contrasens) | `SafetyShield.__init__` și `compute_lane_steer_correction` în `models/driving_policy/v1/safety_shield.py` |
| GPU RunPod / volum Modal / auto-terminate | `infra/runpod/launch_v5_runpod.py` (`--gpu`, `--cloud`, `--modal-ckpt-vol`) |

---

## 3. Comenzi rapide (Antrenare & Evaluare)

### Antrenare pe RunPod (cel mai bun raport calitate-preț: NVIDIA A40 48GB @ ~\$0.35/h)
```bash
export RUNPOD_API_KEY="..."
export MODAL_TOKEN_ID="..."
export MODAL_TOKEN_SECRET="..."

python3 -m infra.runpod.launch_v5_runpod \
  --mode train_policy \
  --gpu "NVIDIA A40" \
  --cloud COMMUNITY
```
- Podul descarcă automat cele 200 de shard-uri din `modal://fsd-carla-data/ue58_v5_dataset`.
- Sincronizează automat checkpoint-urile după fiecare epocă în `modal://fsd-carla-checkpoints/driving_policy_v5` (`policy_vla_v5_best.pt`, `policy_vla_v5_last.pt`, `shared_uve_best.pt`, `vla_v5_metrics.json`).
- **Auto-terminate garantat** (`trap _self_terminate EXIT`) la finalul antrenării — zero poduri lăsate idle.

### Evaluare Closed-Loop CARLA 1.0 (Driving Score + Infracțiuni)
```bash
modal run --detach infra/modal/carla_modal.py::run_v5_eval_and_reel
```
Metrici raportate per rută: `route_completion_pct`, `driving_score`, `red_light_infractions`, `stop_sign_infractions`, `solid_lane_invasions`, `collisions_per_km`, `mean_control_fps`.

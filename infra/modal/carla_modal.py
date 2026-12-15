"""Modal.com Serverless CARLA 1.0 (Unreal Engine 5.8) Headless Vulkan Runner: Eval, DAgger & PPO RL."""

from __future__ import annotations

import os
from pathlib import Path

import modal

app = modal.App("fsd-carla-ue58-closed-loop")

ckpt_vol = modal.Volume.from_name("fsd-carla-checkpoints", create_if_missing=True)
data_vol = modal.Volume.from_name("fsd-carla-data", create_if_missing=True)
wandb_secret = modal.Secret.from_name("wandb-secret")

carla_image = (
    modal.Image.from_registry("carlasim/carla:1.0", add_python="3.10")
    .apt_install(
        "libvulkan1",
        "mesa-vulkan-drivers",
        "vulkan-tools",
        "libomp5",
        "libgl1",
        "libglib2.0-0",
        "ffmpeg",
    )
    .pip_install(
        "torch==2.5.1",
        "torchvision==0.20.1",
        extra_index_url="https://download.pytorch.org/whl/cu124",
    )
    .pip_install(
        "numpy>=1.26,<2.0",
        "pyyaml",
        "pillow",
        "opencv-python-headless",
        "einops",
        "timm",
        "wandb",
        "scipy",
    )
    .run_commands(
        "ls -la /workspace /workspace/PythonAPI/carla/dist || true",
        "pip install --no-cache-dir /workspace/PythonAPI/carla/dist/*cp310*.whl || pip install --no-cache-dir /workspace/PythonAPI/carla/dist/*.whl",
    )
    .env(
        {
            "NVIDIA_VISIBLE_DEVICES": "all",
            "NVIDIA_DRIVER_CAPABILITIES": "all",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        }
    )
    .add_local_dir(
        ".",
        remote_path="/root/project",
        ignore=["outputs/**", "checkpoints/**", ".git/**", ".venv/**", "__pycache__/**", "*.tar*", "*.pt", "wandb/**"],
    )
)


@app.function(
    image=carla_image,
    gpu=["L40S", "A100", "A10G"],
    cpu=8,
    memory=32768,
    volumes={"/checkpoints": ckpt_vol},
    timeout=60 * 20,
    retries=0,
)
def smoke_test_carla(town: str = "Town10HD", steps: int = 10) -> dict:
    """Boot CARLA 1.0 (UE 5.8) headless Vulkan, tick 10 sync frames across 6 bench2drive cams & save grid PNG."""
    import subprocess
    import sys
    import time

    import cv2
    import numpy as np

    gpu_name = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], text=True
    ).strip()
    diag_cmd = (
        "echo '--- CarlaUnreal.sh ---'; cat /workspace/CarlaUnreal.sh 2>&1 || true; "
        "echo '--- vulkaninfo --summary ---'; runuser -u carla -- bash -c 'vulkaninfo --summary 2>&1 | head -n 30'"
    )
    diag = subprocess.run(["bash", "-c", diag_cmd], capture_output=True, text=True, check=False)
    print(f"[Smoke UE5.8 Diag] cwd={os.getcwd()} gpu={gpu_name}\n{diag.stdout}\n{diag.stderr}", flush=True)

    sys.path.insert(0, "/root/project")
    os.chdir("/root/project")
    from sim.carla_env import CarlaClosedLoopEnv, CarlaServerProcess

    out_dir = Path("/checkpoints/carla_eval")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_png = out_dir / "smoke_test.png"

    with CarlaServerProcess(port=2000, quality_level=None, startup_timeout_s=150.0):
        env = CarlaClosedLoopEnv(host="127.0.0.1", port=2000, town=town, client_timeout_s=90.0)
        try:
            avail = env.client.get_available_maps()
            print(f"[CARLA 1.0 UE5.8] Available maps: {avail} | active_town={env.town}", flush=True)
            sample, info = env.reset(route_idx=0, town=env.town, num_vehicles=10, num_pedestrians=6, max_steps=steps + 5)
            t0 = time.perf_counter()
            for _ in range(steps):
                sample, _rew, _done, info = env.step(0.0, 0.35, 0.0)
            elapsed = time.perf_counter() - t0
            cam_means = [round(float(sample.rgb_6cam[i].mean()), 2) for i in range(6)]
            assert all(m > 5.0 for m in cam_means), f"Detected dark/empty camera frames: {cam_means}"

            top = np.hstack([sample.rgb_6cam[0], sample.rgb_6cam[1], sample.rgb_6cam[2]])
            bot = np.hstack([sample.rgb_6cam[4], sample.rgb_6cam[3], sample.rgb_6cam[5]])
            grid = np.vstack([top, bot])
            cv2.imwrite(str(out_png), cv2.cvtColor(grid, cv2.COLOR_RGB2BGR))
            ckpt_vol.commit()
            res = {
                "engine": "CARLA 1.0 (UE 5.8)",
                "town": env.town,
                "steps": steps,
                "sim_fps": round(steps / max(elapsed, 1e-3), 2),
                "cam_means": cam_means,
                "route_length_m": round(float(info["route_length_m"]), 1),
                "smoke_png": str(out_png),
            }
            print("SMOKE TEST OK:", res, flush=True)
            return res
        finally:
            env.close()


@app.function(
    image=carla_image,
    gpu=["L40S", "A100", "A10G"],
    cpu=8,
    memory=32768,
    secrets=[wandb_secret],
    volumes={"/checkpoints": ckpt_vol},
    timeout=60 * 60,
)
def eval_closed_loop(
    ckpt_name: str = "policy_best.pt",
    tag: str = "baseline",
    town: str = "Town10HD",
    num_routes: int = 6,
    max_steps: int = 400,
    record_video: bool = True,
) -> dict:
    """Run live closed-loop evaluation + optional 60s cockpit video inside CARLA 1.0 (UE 5.8)."""
    import sys

    sys.path.insert(0, "/root/project")
    os.chdir("/root/project")
    from eval.carla_closed_loop_eval import evaluate_closed_loop_carla
    from sim.carla_env import CarlaServerProcess

    ckpt_path = f"/checkpoints/policy/{ckpt_name}"
    out_dir = f"/checkpoints/carla_eval/{tag}"

    with CarlaServerProcess(port=2000, quality_level=None, startup_timeout_s=150.0):
        summary = evaluate_closed_loop_carla(
            policy_ckpt=ckpt_path,
            town=town,
            num_routes=num_routes,
            max_steps_per_route=max_steps,
            host="127.0.0.1",
            port=2000,
            output_dir=out_dir,
            record_video=record_video,
            video_frames=600,
            tag=tag,
        )
    ckpt_vol.commit()
    print(f"EVAL SUMMARY [{tag}]:", {k: v for k, v in summary.items() if k != "routes"}, flush=True)
    return summary


@app.function(
    image=carla_image,
    gpu=["L40S", "A100", "A10G"],
    cpu=12,
    memory=49152,
    secrets=[wandb_secret],
    volumes={"/checkpoints": ckpt_vol},
    timeout=60 * 120,
)
def run_dagger(
    base_ckpt_name: str = "policy_best.pt",
    output_ckpt_name: str = "policy_dagger.pt",
    town: str = "Town10HD",
    iterations: int = 4,
    episodes_per_iter: int = 6,
    max_steps: int = 320,
    wandb_project: str = "fsd-carla",
) -> dict:
    """Run interactive CARLA 1.0 (UE 5.8) closed-loop DAgger on L40S and commit policy_dagger.pt."""
    import sys

    sys.path.insert(0, "/root/project")
    os.chdir("/root/project")
    from sim.carla_env import CarlaServerProcess
    from training.collect_dagger import run_dagger_training

    with CarlaServerProcess(port=2000, quality_level=None, startup_timeout_s=150.0):
        res = run_dagger_training(
            base_ckpt=f"/checkpoints/policy/{base_ckpt_name}",
            output_ckpt=f"/checkpoints/policy/{output_ckpt_name}",
            carla_host="127.0.0.1",
            carla_port=2000,
            towns=(town,),
            iterations=iterations,
            episodes_per_iter=episodes_per_iter,
            max_steps=max_steps,
            wandb_project=wandb_project,
            on_iter_end=lambda _it, _s: ckpt_vol.commit(),
        )
    ckpt_vol.commit()
    print("DAGGER COMPLETE:", res, flush=True)
    return res


@app.function(
    image=carla_image,
    gpu=["L40S", "A100", "A10G"],
    cpu=12,
    memory=49152,
    secrets=[wandb_secret],
    volumes={"/checkpoints": ckpt_vol},
    timeout=60 * 180,
)
def run_ppo_rl(
    base_ckpt_name: str = "policy_dagger.pt",
    output_ckpt_name: str = "policy_rl_ppo.pt",
    town: str = "Town10HD",
    num_updates: int = 10,
    rollout_steps: int = 384,
    max_ep_steps: int = 300,
    wandb_project: str = "fsd-carla",
) -> dict:
    """Run KL-anchored PPO Reinforcement Learning in live CARLA 1.0 (UE 5.8) on L40S."""
    import sys

    sys.path.insert(0, "/root/project")
    os.chdir("/root/project")
    from sim.carla_env import CarlaServerProcess
    from training.train_rl_ppo import run_ppo_training

    base_path = Path(f"/checkpoints/policy/{base_ckpt_name}")
    if not base_path.is_file():
        base_path = Path("/checkpoints/policy/policy_best.pt")

    with CarlaServerProcess(port=2000, quality_level=None, startup_timeout_s=150.0):
        res = run_ppo_training(
            base_ckpt=base_path,
            output_ckpt=f"/checkpoints/policy/{output_ckpt_name}",
            carla_host="127.0.0.1",
            carla_port=2000,
            towns=(town,),
            num_updates=num_updates,
            rollout_steps=rollout_steps,
            max_ep_steps=max_ep_steps,
            wandb_project=wandb_project,
            on_update_end=lambda _u, _r: ckpt_vol.commit(),
        )
    ckpt_vol.commit()
    print("PPO RL COMPLETE:", res, flush=True)
    return res


@app.function(
    image=carla_image,
    gpu=["L40S", "A100", "A10G"],
    cpu=10,
    memory=32768,
    volumes={"/checkpoints": ckpt_vol},
    timeout=60 * 45,
)
def render_showcase_2m30s(ckpt_name: str = "policy_rl_ppo.pt", town: str = "Town10HD") -> dict:
    """Render 2m30s (1,500-frame) 6-scenario CARLA 1.0 UE 5.8 cockpit showcase under <9.4MB for README."""
    import sys

    sys.path.insert(0, "/root/project")
    os.chdir("/root/project")
    from eval.carla_showcase_2m30s import render_ue58_showcase_2m30s
    from sim.carla_env import CarlaServerProcess

    ckpt_path = Path(f"/checkpoints/policy/{ckpt_name}")
    if not ckpt_path.is_file():
        ckpt_path = Path("/checkpoints/policy/policy_dagger.pt")
    if not ckpt_path.is_file():
        ckpt_path = Path("/checkpoints/policy/policy_best.pt")

    with CarlaServerProcess(port=2000, quality_level=None, startup_timeout_s=150.0):
        res = render_ue58_showcase_2m30s(
            policy_ckpt=ckpt_path,
            town=town,
            host="127.0.0.1",
            port=2000,
            output_dir="/checkpoints/carla_showcase",
        )
    ckpt_vol.commit()
    return res


@app.function(
    image=carla_image,
    gpu=["L40S", "A100"],
    cpu=12,
    memory=49152,
    secrets=[wandb_secret],
    volumes={"/checkpoints": ckpt_vol},
    timeout=60 * 120,
)
def finetune_ue58_perception(
    base_ckpt_name: str = "policy_best.pt",
    output_ckpt_name: str = "policy_ue58_perc_v3.pt",
    town: str = "Town10HD",
    num_episodes: int = 28,
    steps_per_ep: int = 240,
    epochs: int = 8,
    wandb_project: str = "fsd-carla",
) -> dict:
    """Stage A: collect UE 5.8 8-ch episodes; Stage B: close CARLA & train unfrozen Perception V3 BF16."""
    import sys

    sys.path.insert(0, "/root/project")
    os.chdir("/root/project")
    from sim.carla_env import CarlaServerProcess
    from training.finetune_ue58_perception import collect_ue58_dataset, train_ue58_perception

    ds_dir = "/tmp/ue58_dataset"
    with CarlaServerProcess(port=2000, quality_level=None, startup_timeout_s=150.0):
        collect_info = collect_ue58_dataset(
            output_dir=ds_dir,
            town=town,
            num_episodes=num_episodes,
            steps_per_ep=steps_per_ep,
            host="127.0.0.1",
            port=2000,
        )
    print("UE5.8 COLLECTION DONE:", collect_info, flush=True)

    res = train_ue58_perception(
        dataset_dir=ds_dir,
        base_ckpt=f"/checkpoints/policy/{base_ckpt_name}",
        output_ckpt=f"/checkpoints/policy/{output_ckpt_name}",
        metrics_out="/checkpoints/ue58_finetune/metrics.json",
        epochs=epochs,
        wandb_project=wandb_project,
    )
    ckpt_vol.commit()
    print("UE5.8 PERCEPTION V3 COMPLETE:", res, flush=True)
    return {"collection": collect_info, "training": res}


@app.function(
    image=carla_image,
    gpu=["L40S", "A100", "A10G"],
    cpu=10,
    memory=32768,
    volumes={"/checkpoints": ckpt_vol},
    timeout=60 * 60,
)
def eval30_and_highlight_reel(
    ckpt_name: str = "policy_ue58_perc_v3.pt",
    town: str = "Town10HD",
    num_routes: int = 30,
    max_steps: int = 300,
    graft_tl_from: str = "policy_best.pt",
    output_tag: str = "carla_eval30_v3",
) -> dict:
    """Run vision-only multi-route UE 5.8 evaluation and build 2m30s highlight reel (<9.4MB)."""
    import sys

    import torch

    sys.path.insert(0, "/root/project")
    os.chdir("/root/project")
    from eval.carla_eval30_highlight import evaluate_30routes_and_highlight_reel
    from sim.carla_env import CarlaServerProcess

    ckpt_path = Path(f"/checkpoints/policy/{ckpt_name}")
    if not ckpt_path.is_file():
        ckpt_path = Path("/checkpoints/policy/policy_best.pt")

    # Optionally graft proven traffic-light & sign head from policy_best.pt while keeping UE 5.8 BEV/Voxel/Lanes
    graft_path = Path(f"/checkpoints/policy/{graft_tl_from}") if graft_tl_from else None
    if graft_path is not None and graft_path.is_file() and graft_path.name != ckpt_path.name:
        base_blob = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        tl_blob = torch.load(graft_path, map_location="cpu", weights_only=True)
        base_sd = base_blob["model"] if "model" in base_blob else base_blob
        tl_sd = tl_blob["model"] if "model" in tl_blob else tl_blob
        grafted = 0
        for k, v in tl_sd.items():
            if k.startswith("vector_space.tl_hazard_head."):
                base_sd[k] = v
                grafted += 1
        merged_path = Path("/checkpoints/policy/policy_ue58_perc_v3_tl.pt")
        if isinstance(base_blob, dict) and "model" in base_blob:
            base_blob["model"] = base_sd
            torch.save(base_blob, merged_path)
        else:
            torch.save(base_sd, merged_path)
        print(f"[Merge V3+TL] Grafted {grafted} TL/Sign tensors from {graft_path} -> {merged_path}", flush=True)
        ckpt_path = merged_path

    with CarlaServerProcess(port=2000, quality_level=None, startup_timeout_s=150.0):
        res = evaluate_30routes_and_highlight_reel(
            policy_ckpt=ckpt_path,
            town=town,
            num_routes=num_routes,
            max_steps_per_route=max_steps,
            host="127.0.0.1",
            port=2000,
            output_dir=f"/checkpoints/{output_tag}",
        )
    ckpt_vol.commit()
    return res


@app.function(
    image=carla_image,
    gpu=["A10G", "L40S"],
    cpu=8,
    memory=32768,
    volumes={"/data": data_vol, "/checkpoints": ckpt_vol},
    timeout=60 * 90,
)
def collect_v4_chunk(
    ep_start: int,
    ep_end: int,
    total_episodes: int = 120,
    steps_per_ep: int = 240,
) -> dict:
    """Collect a parallel multi-town UE 5.8 V4 dataset chunk (RGB + 72x128 Depth + 2D TL/Ped maps)."""
    import sys

    sys.path.insert(0, "/root/project")
    os.chdir("/root/project")
    from sim.carla_env import CarlaServerProcess
    from training.train_v4_pipeline import collect_v4_dataset

    with CarlaServerProcess(port=2000, quality_level=None, startup_timeout_s=150.0):
        info = collect_v4_dataset(
            "/data/ue58_v4_dataset",
            total_episodes=total_episodes,
            steps_per_ep=steps_per_ep,
            host="127.0.0.1",
            port=2000,
            ep_start=ep_start,
            ep_end=ep_end,
            commit_fn=data_vol.commit,
        )
    data_vol.commit()
    return info


@app.function(
    image=carla_image,
    cpu=1,
    memory=1024,
    timeout=60 * 120,
)
def collect_v4_parallel(total_episodes: int = 120, num_workers: int = 3) -> list[dict]:
    """Fan out UE 5.8 V4 dataset collection across parallel Modal workers."""
    step = (total_episodes + num_workers - 1) // num_workers
    ranges = [
        (i * step, min(total_episodes, (i + 1) * step), total_episodes, 240)
        for i in range(num_workers)
        if i * step < total_episodes
    ]
    return list(collect_v4_chunk.starmap(ranges))


@app.function(
    image=carla_image,
    gpu=["A100-80GB", "L40S", "A100"],
    cpu=12,
    memory=49152,
    volumes={"/data": data_vol, "/checkpoints": ckpt_vol},
    secrets=[wandb_secret],
    timeout=60 * 90,
)
def polish_v4_perception(
    warm_start_name: str = "policy_v4_perc.pt",
    output_ckpt_name: str = "policy_v4_perc_v2.pt",
    epochs: int = 4,
    batch_size: int = 48,
    lr: float = 1.5e-4,
) -> dict:
    """Fast 4-epoch BF16 polish fixing TL RED false positives, bounding 2D peaks & sharpening lateral policy."""
    import sys

    sys.path.insert(0, "/root/project")
    os.chdir("/root/project")
    from training.train_v4_pipeline import train_v4_perception

    summary = train_v4_perception(
        "/data/ue58_v4_dataset",
        f"/checkpoints/policy/{output_ckpt_name}",
        "/checkpoints/v4_training/v4_perception_metrics_v2.json",
        config_path="configs/train_policy_v4.yaml",
        mmap_cache_dir="/tmp/v4_mmap",
        warm_start_ckpt=f"/checkpoints/policy/{warm_start_name}",
        epochs_override=epochs,
        lr_override=lr,
        batch_size_override=batch_size,
    )
    ckpt_vol.commit()
    print("V4 PERCEPTION POLISH DONE:", {k: v for k, v in summary.items() if k != "history"}, flush=True)
    return summary


@app.function(
    image=carla_image,
    gpu=["L40S", "A100", "A10G"],
    cpu=10,
    memory=32768,
    volumes={"/checkpoints": ckpt_vol},
    secrets=[wandb_secret],
    timeout=60 * 120,
)
def run_v4_dagger_ppo(perc_ckpt_name: str = "policy_v4_perc_v2.pt") -> dict:
    """Run V4 Stage 3 balanced DAgger + KL-regularized PPO inside live CARLA 1.0 (UE 5.8)."""
    import sys

    sys.path.insert(0, "/root/project")
    os.chdir("/root/project")
    from sim.carla_env import CarlaServerProcess
    from training.train_v4_pipeline import run_v4_balanced_dagger_and_ppo

    with CarlaServerProcess(port=2000, quality_level=None, startup_timeout_s=150.0):
        res = run_v4_balanced_dagger_and_ppo(
            f"/checkpoints/policy/{perc_ckpt_name}",
            "/checkpoints/policy/policy_v4_dagger.pt",
            "/checkpoints/policy/policy_v4_rl.pt",
            config_path="configs/train_policy_v4.yaml",
            skip_dagger_if_exists=False,
            commit_fn=ckpt_vol.commit,
        )
    ckpt_vol.commit()
    return res


@app.function(
    image=carla_image,
    gpu=["L40S", "A100", "A10G"],
    cpu=10,
    memory=32768,
    volumes={"/checkpoints": ckpt_vol},
    timeout=60 * 90,
)
def run_v4_eval_and_reel() -> dict:
    """Select best V4 policy on 6 validation routes, run 30-route eval, and build 2m30s action reel."""
    import shutil
    import sys

    sys.path.insert(0, "/root/project")
    os.chdir("/root/project")
    from eval.carla_v4_action_reel import evaluate_v4_30routes_and_action_reel
    from sim.carla_env import CarlaServerProcess

    cands = [
        p
        for p in (
            Path("/checkpoints/policy/policy_v4_rl.pt"),
            Path("/checkpoints/policy/policy_v4_dagger.pt"),
            Path("/checkpoints/policy/policy_v4_perc_v2.pt"),
        )
        if p.is_file()
    ]
    if not cands:
        raise FileNotFoundError("No V4 checkpoints found in /checkpoints/policy/")

    out_dir = Path("/checkpoints/v4_eval_reel")
    out_dir.mkdir(parents=True, exist_ok=True)
    best_ckpt = Path("/checkpoints/policy/policy_v4_best.pt")

    with CarlaServerProcess(port=2000, quality_level=None, startup_timeout_s=150.0):
        chosen = cands[0]
        if len(cands) > 1:
            best_s = -1.0
            for c in cands:
                sub = evaluate_v4_30routes_and_action_reel(
                    c,
                    num_routes=6,
                    max_steps_per_route=450,
                    output_dir=out_dir / f"pick_{c.stem}",
                    build_reel=False,
                )
                print(
                    f"[V4 Candidate {c.name}] score={sub['mean_driving_score']} comp={sub['mean_route_completion_pct']}%",
                    flush=True,
                )
                if sub["mean_driving_score"] > best_s:
                    best_s = sub["mean_driving_score"]
                    chosen = c
        shutil.copy2(chosen, best_ckpt)
        res = evaluate_v4_30routes_and_action_reel(
            best_ckpt,
            num_routes=30,
            max_steps_per_route=800,
            output_dir=out_dir,
        )
    ckpt_vol.commit()
    return res


@app.function(
    image=carla_image,
    gpu=["A10G", "L40S"],
    cpu=8,
    memory=32768,
    volumes={"/data": data_vol, "/checkpoints": ckpt_vol},
    timeout=60 * 120,
    retries=1,
)
def collect_v5_chunk(
    ep_start: int,
    ep_end: int,
    total_episodes: int = 200,
    steps_per_ep: int = 240,
    orbital_360: bool = False,
) -> dict:
    """Collect a parallel multi-town UE 5.8 V5 unified dataset chunk (6 cams + distant/orbital drone cam + VLA)."""
    import sys

    sys.path.insert(0, "/root/project")
    os.chdir("/root/project")
    from data_collection.collect_v5_dataset import collect_v5_unified_dataset

    info = collect_v5_unified_dataset(
        output_dir="/data/ue58_v5_dataset",
        total_episodes=total_episodes,
        steps_per_ep=steps_per_ep,
        host="127.0.0.1",
        port=2000,
        config_path="configs/collect_v5_ue58.yaml",
        ep_start=ep_start,
        ep_end=ep_end,
        spawn_server=True,
        commit_fn=data_vol.commit,
        orbital_360=orbital_360,
    )
    data_vol.commit()
    return info


@app.function(
    image=carla_image,
    cpu=1,
    memory=1024,
    timeout=60 * 150,
    retries=0,
)
def collect_v5_parallel(
    total_episodes: int = 200,
    num_workers: int = 4,
    steps_per_ep: int = 240,
) -> list[dict]:
    """Fan out UE 5.8 V5 dataset collection across parallel Modal workers into fsd-carla-data:/ue58_v5_dataset."""
    step = (total_episodes + num_workers - 1) // num_workers
    ranges = [
        (i * step, min(total_episodes, (i + 1) * step), total_episodes, steps_per_ep, False)
        for i in range(num_workers)
        if i * step < total_episodes
    ]
    results = list(collect_v5_chunk.starmap(ranges, return_exceptions=True))
    return [r if isinstance(r, dict) else {"error": repr(r)} for r in results]


@app.function(
    image=carla_image,
    cpu=1,
    memory=1024,
    timeout=60 * 120,
    retries=0,
)
def collect_v5_orbital_parallel(
    ep_start: int = 200,
    num_episodes: int = 60,
    num_workers: int = 4,
    steps_per_ep: int = 240,
) -> list[dict]:
    """Fan out 60 orbital 360-degree drone-cam episodes (ep_200..ep_259) across 4 Modal CARLA workers."""
    ep_end_all = ep_start + num_episodes
    step = (num_episodes + num_workers - 1) // num_workers
    ranges = [
        (ep_start + i * step, min(ep_end_all, ep_start + (i + 1) * step), ep_end_all, steps_per_ep, True)
        for i in range(num_workers)
        if ep_start + i * step < ep_end_all
    ]
    results = list(collect_v5_chunk.starmap(ranges, return_exceptions=True))
    return [r if isinstance(r, dict) else {"error": repr(r)} for r in results]


v5_eval_image = (
    modal.Image.from_registry("carlasim/carla:1.0", add_python="3.10")
    .apt_install("libvulkan1", "mesa-vulkan-drivers", "vulkan-tools", "libomp5", "libgl1", "libglib2.0-0", "ffmpeg")
    .pip_install(
        "torch==2.6.0+cu124",
        "torchvision==0.21.0+cu124",
        extra_index_url="https://download.pytorch.org/whl/cu124",
    )
    .pip_install(
        "filelock>=3.16.0",
        "numpy>=1.26,<2.0",
        "pyyaml",
        "pillow",
        "opencv-python-headless",
        "einops",
        "timm",
        "diffusers",
        "transformers",
        "accelerate",
        "peft",
        "safetensors",
        "scipy",
    )
    .run_commands(
        "pip install --no-cache-dir /workspace/PythonAPI/carla/dist/*cp310*.whl || pip install --no-cache-dir /workspace/PythonAPI/carla/dist/*.whl",
    )
    .env(
        {
            "NVIDIA_VISIBLE_DEVICES": "all",
            "NVIDIA_DRIVER_CAPABILITIES": "all",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        }
    )
    .add_local_dir(
        ".",
        remote_path="/root/project",
        ignore=["outputs/**", "checkpoints/**", ".git/**", ".venv/**", "__pycache__/**", "*.tar*", "*.pt", "wandb/**"],
    )
)


@app.function(
    image=v5_eval_image,
    gpu=["L40S", "A100", "A10G"],
    cpu=10,
    memory=32768,
    volumes={"/checkpoints": ckpt_vol},
    timeout=60 * 90,
)
def run_v5_eval_and_reel() -> dict:
    """Run V2 VLA + SANA-SF closed-loop CARLA 1.0 driving & render Showcase + 2m30s Navigation Reel."""
    import sys

    sys.path.insert(0, "/root/project")
    os.chdir("/root/project")
    from eval.carla_v5_reel import generate_v5_videos
    from sim.carla_env import CarlaServerProcess

    pol_ckpt = Path("/checkpoints/driving_policy_v52/policy_vla_v5_last.pt")
    if not pol_ckpt.is_file():
        pol_ckpt = Path("/checkpoints/driving_policy_v52/policy_vla_v5_best.pt")
    if not pol_ckpt.is_file():
        pol_ckpt = Path("/checkpoints/driving_policy_v5_hd/policy_vla_v5_best.pt")
    if not pol_ckpt.is_file():
        pol_ckpt = Path("/checkpoints/driving_policy_v5_compact/policy_vla_v5_best.pt")
    if not pol_ckpt.is_file():
        raise FileNotFoundError(f"Missing V5.2/V5-HD policy checkpoint: {pol_ckpt}")

    # Use GeoFlow V5.1 Sharp (~1.2 GB VRAM) + 3D Tesla Overlay alongside V5.2 Temporal BEV XAI
    rv_ckpt: Path | None = None
    geoflow_ckpt: Path | None = Path("/checkpoints/reality_view_geoflow_v51/reality_geoflow_best.pt")
    if not geoflow_ckpt.is_file():
        geoflow_ckpt = None

    print(f"[V5.2 Eval & Reel] Policy={pol_ckpt} | GeoFlow={geoflow_ckpt}", flush=True)
    with CarlaServerProcess(port=2000, quality_level=None, startup_timeout_s=150.0):
        res = generate_v5_videos(pol_ckpt, rv_ckpt, geoflow_ckpt=geoflow_ckpt, output_dir="/checkpoints/v52_geoflow_reel")
    ckpt_vol.commit()
    return res


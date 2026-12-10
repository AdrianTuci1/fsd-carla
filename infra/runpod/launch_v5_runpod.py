"""Unified RunPod Launcher for FSD-v15 V5: Data Collection (UE 5.8) & Modular Training (Reality View V5 / Policy V5)."""

from __future__ import annotations

import argparse
import json
import shlex
import subprocess
import sys
import time
from pathlib import Path

_REPO_ROOT = str(Path(__file__).resolve().parents[2])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from infra.runpod.launch_v4_pod import (
    _gql,
    _load_env_key,
    _load_modal_tokens,
    _read_local_ssh_pubkey,
    _find_wandb_key,
    _run_ssh,
    _ssh_info,
    get_pod,
)

MODE_DEFAULTS = {
    "collect": {
        "gpu": "NVIDIA GeForce RTX 4090",
        "image": "runpod/pytorch:2.4.0-py3.11-cuda12.4.1-devel-ubuntu22.04",
        "pod_name": "fsd-carla-v5-collect",
        "min_vcpu": 8,
        "min_mem": 32,
        "container_disk_gb": 80,
    },
    "train_reality": {
        "gpu": "NVIDIA A100-SXM4-80GB",
        "image": "runpod/pytorch:2.4.0-py3.11-cuda12.4.1-devel-ubuntu22.04",
        "pod_name": "fsd-carla-v5-reality",
        "min_vcpu": 8,
        "min_mem": 48,
        "container_disk_gb": 40,
    },
    "train_policy": {
        "gpu": "NVIDIA A40",
        "image": "runpod/pytorch:2.4.0-py3.11-cuda12.4.1-devel-ubuntu22.04",
        "pod_name": "fsd-carla-v5-policy",
        "min_vcpu": 8,
        "min_mem": 48,
        "container_disk_gb": 40,
    },
    "train_policy_compact": {
        "gpu": "NVIDIA GeForce RTX 4090",
        "image": "runpod/pytorch:2.4.0-py3.11-cuda12.4.1-devel-ubuntu22.04",
        "pod_name": "fsd-carla-v5-compact",
        "min_vcpu": 6,
        "min_mem": 24,
        "container_disk_gb": 40,
    },
    "train_policy_hd": {
        "gpu": "NVIDIA RTX A6000",
        "image": "runpod/pytorch:2.4.0-py3.11-cuda12.4.1-devel-ubuntu22.04",
        "pod_name": "fsd-carla-v5-hd",
        "min_vcpu": 8,
        "min_mem": 32,
        "container_disk_gb": 40,
    },
    "train_reality_ff3d": {
        "gpu": "NVIDIA RTX A6000",
        "image": "runpod/pytorch:2.4.0-py3.11-cuda12.4.1-devel-ubuntu22.04",
        "pod_name": "fsd-carla-v5-ff3d",
        "min_vcpu": 8,
        "min_mem": 32,
        "container_disk_gb": 40,
    },
    "train_reality_geoflow": {
        "gpu": "NVIDIA RTX A6000",
        "image": "runpod/pytorch:2.4.0-py3.11-cuda12.4.1-devel-ubuntu22.04",
        "pod_name": "fsd-carla-v5-geoflow",
        "min_vcpu": 8,
        "min_mem": 32,
        "container_disk_gb": 40,
    },
}

def _build_self_terminate_trap(
    mode: str,
    log_file: str,
    modal_sync: bool = True,
    modal_ckpt_vol: str = "fsd-carla-checkpoints",
    keep_on_error: bool = False,
) -> str:
    err_upload = (
        f"if [ $rc -ne 0 ] && command -v modal >/dev/null 2>&1; then "
        f"modal volume put {modal_ckpt_vol} {log_file} /runpod_logs/{mode}_err_${{RUNPOD_POD_ID:-local}}.log --force >/dev/null 2>&1 || true; "
        f"fi; "
        if modal_sync
        else ""
    )
    keep_guard = (
        "if [ $rc -ne 0 ]; then "
        "echo \"KEEP_ON_ERROR: exit code $rc - pod left running for SSH inspection\"; "
        "return 0; "
        "fi; "
        if keep_on_error
        else ""
    )
    return (
        "_self_terminate() { "
        "rc=$?; "
        "echo \"[V5 EXIT] rc=$rc\"; "
        f"{err_upload}"
        f"{keep_guard}"
        "if [ -n \"${RUNPOD_API_KEY:-}\" ] && [ -n \"${RUNPOD_POD_ID:-}\" ]; then "
        "python3 -c 'import json,os,urllib.request; "
        "req=urllib.request.Request(\"https://api.runpod.io/graphql\", "
        "data=json.dumps({\"query\":\"mutation($id:String!){podTerminate(input:{podId:$id})}\",\"variables\":{\"id\":os.environ[\"RUNPOD_POD_ID\"]}}).encode(), "
        "headers={\"Content-Type\":\"application/json\",\"Authorization\":\"Bearer \"+os.environ[\"RUNPOD_API_KEY\"],\"User-Agent\":\"fsd-carla/1.0\"}); "
        "print(\"SELF_TERMINATE:\", urllib.request.urlopen(req,timeout=15).read().decode())' || true; "
        "fi; }; "
        "trap _self_terminate EXIT; "
    )


def build_pod_input(
    mode: str,
    gpu_id: str | None = None,
    cloud_type: str = "COMMUNITY",
    volume_gb: int = 100,
    network_volume_id: str | None = None,
    dry_run: bool = False,
    modal_sync: bool = True,
) -> dict:
    if mode not in MODE_DEFAULTS:
        raise ValueError(f"Unsupported mode '{mode}'. Choose from {list(MODE_DEFAULTS)}")
    spec = MODE_DEFAULTS[mode]
    pub_key = "ssh-ed25519 DRY_RUN_PLACEHOLDER" if dry_run else _read_local_ssh_pubkey()
    wb_key = "" if dry_run else _find_wandb_key()
    env_vars = [
        {"key": "PUBLIC_KEY", "value": pub_key},
        {"key": "NVIDIA_VISIBLE_DEVICES", "value": "all"},
        {"key": "NVIDIA_DRIVER_CAPABILITIES", "value": "all"},
        {"key": "PYTORCH_CUDA_ALLOC_CONF", "value": "expandable_segments:True"},
    ]
    if not dry_run:
        runpod_key = _load_env_key("RUNPOD_API_KEY")
        env_vars.append({"key": "RUNPOD_API_KEY", "value": runpod_key})
        modal_tid, modal_tsec = _load_modal_tokens()
        if modal_sync and not (modal_tid and modal_tsec):
            raise RuntimeError(
                "Modal sync is enabled, but MODAL_TOKEN_ID / MODAL_TOKEN_SECRET were not found in env or ~/.modal.toml. "
                "Configure Modal credentials or pass --no-modal-sync."
            )
        if modal_tid and modal_tsec:
            env_vars.append({"key": "MODAL_TOKEN_ID", "value": modal_tid})
            env_vars.append({"key": "MODAL_TOKEN_SECRET", "value": modal_tsec})
    if wb_key:
        env_vars.append({"key": "WANDB_API_KEY", "value": wb_key})
    else:
        env_vars.append({"key": "WANDB_MODE", "value": "disabled"})

    pod_input: dict = {
        "cloudType": cloud_type,
        "gpuCount": 1,
        "volumeInGb": int(volume_gb),
        "containerDiskInGb": int(spec["container_disk_gb"]),
        "minVcpuCount": int(spec["min_vcpu"]),
        "minMemoryInGb": int(spec["min_mem"]),
        "gpuTypeId": gpu_id or spec["gpu"],
        "name": spec["pod_name"],
        "imageName": spec["image"],
        "ports": "22/tcp",
        "volumeMountPath": "/workspace",
        "startSsh": True,
        "env": env_vars,
    }
    if network_volume_id:
        pod_input["networkVolumeId"] = network_volume_id
    return pod_input


def build_remote_command(
    mode: str,
    episodes: int = 200,
    steps_per_ep: int = 240,
    ep_start: int = 0,
    ep_end: int = -1,
    modal_sync: bool = True,
    modal_data_vol: str = "fsd-carla-data",
    modal_ckpt_vol: str = "fsd-carla-checkpoints",
    modal_dataset_path: str = "/ue58_v5_dataset",
    modal_sync_every: int = 10,
    keep_on_error: bool = False,
) -> str:
    """Build idempotent RunPod remote execution command with optional Modal Volume sync and auto-termination."""
    repo_sync = (
        "mkdir -p /workspace/datasets/ue58_v5_dataset /workspace/checkpoints && "
        "if [ ! -d /root/fsd-carla/.git ]; then git clone https://github.com/AdrianTuci1/fsd-carla.git /root/fsd-carla; "
        "else git -C /root/fsd-carla pull --ff-only; fi && cd /root/fsd-carla && "
        "if [ -s /tmp/v5_local.patch ]; then "
        "(git apply --reverse --check /tmp/v5_local.patch >/dev/null 2>&1 || (git apply /tmp/v5_local.patch && echo '[V5] Applied local production patch')); "
        "fi"
    )
    clean_ds_path = "/" + modal_dataset_path.strip("/")
    modal_pkg = " modal" if modal_sync else ""

    if mode == "collect":
        install = (
            "echo \"[V5 1/5] Installing OS runtime & Vulkan packages...\" && "
            "apt-get update -qq && "
            "DEBIAN_FRONTEND=noninteractive apt-get install -y -qq libvulkan1 libomp5 libsdl2-2.0-0 xdg-user-dirs libgl1 libglib2.0-0 curl aria2 pigz && "
            "(id -u carla >/dev/null 2>&1 || useradd -m carla) && "
            "echo \"[V5 2/5] Downloading & extracting CARLA 1.0 to /opt/carla_ue58...\" && "
            "if [ ! -f /opt/carla_ue58/CarlaUnreal.sh ]; then "
            "mkdir -p /opt/carla_ue58 && "
            "aria2c -x 16 -s 16 -k 16M --console-log-level=warn --summary-interval=10 -d /workspace -o CARLA_1.0.tar.gz https://downloads.carlasim.com/Linux/CARLA_1.0.tar.gz && "
            "tar -I pigz --no-same-owner --strip-components=1 -xf /workspace/CARLA_1.0.tar.gz -C /opt/carla_ue58 && "
            "rm -f /workspace/CARLA_1.0.tar.gz && "
            "chown -R carla:carla /opt/carla_ue58; "
            "fi && "
            "echo \"[V5 3/5] Inspecting wheels & installing Python/CARLA deps...\" && "
            "ls -la /opt/carla_ue58 /opt/carla_ue58/PythonAPI/carla/dist || true && "
            "PYBIN=python3 && "
            "if ls /opt/carla_ue58/PythonAPI/carla/dist/*cp311*.whl >/dev/null 2>&1; then "
            f"pip install --no-cache-dir -q \"numpy>=1.26,<2.0\" pyyaml pillow opencv-python-headless einops timm scipy{modal_pkg} /opt/carla_ue58/PythonAPI/carla/dist/*cp311*.whl; "
            "elif ls /opt/carla_ue58/PythonAPI/carla/dist/*cp312*.whl >/dev/null 2>&1; then "
            f"pip install --no-cache-dir -q uv{modal_pkg} && "
            "uv venv --python 3.12 /root/carla_venv && "
            "uv pip install --python /root/carla_venv/bin/python torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu124 && "
            f"uv pip install --python /root/carla_venv/bin/python \"numpy>=1.26,<2.0\" pyyaml pillow opencv-python-headless einops timm scipy{modal_pkg} && "
            "uv pip install --python /root/carla_venv/bin/python /opt/carla_ue58/PythonAPI/carla/dist/*cp312*.whl && "
            "PYBIN=/root/carla_venv/bin/python; "
            "elif ls /opt/carla_ue58/PythonAPI/carla/dist/*cp310*.whl >/dev/null 2>&1; then "
            f"pip install --no-cache-dir -q uv{modal_pkg} && "
            "uv venv --python 3.10 /root/carla_venv && "
            "uv pip install --python /root/carla_venv/bin/python torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu124 && "
            f"uv pip install --python /root/carla_venv/bin/python \"numpy>=1.26,<2.0\" pyyaml pillow opencv-python-headless einops timm scipy{modal_pkg} && "
            "uv pip install --python /root/carla_venv/bin/python /opt/carla_ue58/PythonAPI/carla/dist/*cp310*.whl && "
            "PYBIN=/root/carla_venv/bin/python; "
            "else "
            f"pip install --no-cache-dir -q \"numpy>=1.26,<2.0\" pyyaml pillow opencv-python-headless einops timm scipy{modal_pkg}; "
            "fi"
        )
        pre_sync = (
            f"echo \"[V5 4/5] Pre-syncing Modal dataset...\" && "
            f"(modal volume get {modal_data_vol} {clean_ds_path} /workspace/datasets/ --force || true) && "
            if modal_sync
            else ""
        )
        modal_args = (
            f" --modal-volume {modal_data_vol} --modal-remote-dir {clean_ds_path} --modal-sync-every {int(modal_sync_every)}"
            if modal_sync
            else ""
        )
        post_sync = (
            f" && modal volume put {modal_data_vol} /workspace/datasets/ue58_v5_dataset {clean_ds_path} --force"
            if modal_sync
            else ""
        )
        run_step = (
            f"{pre_sync}echo \"[V5 5/5] Launching collect_v5_dataset...\" && "
            f"\"$PYBIN\" -u -m data_collection.collect_v5_dataset --spawn-server "
            f"--episodes {int(episodes)} --steps-per-ep {int(steps_per_ep)} "
            f"--ep-start {int(ep_start)} --ep-end {int(ep_end)} --output-dir /workspace/datasets/ue58_v5_dataset"
            f"{modal_args}{post_sync}"
        )
        log_file = "/workspace/collect_v5.log"
    elif mode == "train_reality":
        install = (
            "apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq ffmpeg && "
            "pip uninstall -y -q nvidia-cudnn-cu13 nvidia-cublas nvidia-cuda-runtime nvidia-cuda-nvrtc nvidia-cufft nvidia-curand nvidia-cusolver nvidia-cusparse nvidia-nvjitlink nvidia-nccl-cu13 nvidia-cusparselt-cu13 >/dev/null 2>&1 || true && "
            "pip install --no-cache-dir -q --extra-index-url https://download.pytorch.org/whl/cu124 "
            "\"torch==2.6.0+cu124\" \"torchvision==0.21.0+cu124\" \"filelock>=3.16.0\" 'numpy>=1.26,<2.0' pyyaml pillow opencv-python-headless "
            f"einops timm diffusers transformers accelerate peft safetensors wandb scipy{modal_pkg} && "
            "pip install --no-cache-dir -q --force-reinstall --extra-index-url https://download.pytorch.org/whl/cu124 \"nvidia-cudnn-cu12==9.1.0.70\" \"nvidia-cublas-cu12==12.4.5.8\" && "
            "python3 -c \"import torch, diffusers, transformers; assert torch.cuda.is_available(); _=torch.nn.Conv2d(3,8,3).cuda()(torch.randn(1,3,16,16,device='cuda'))\""
        )
        pre_sync = (
            f"if [ \"$(ls /workspace/datasets/ue58_v5_dataset/*.npz 2>/dev/null | wc -l)\" -lt 255 ]; then modal volume get {modal_data_vol} {clean_ds_path} /workspace/datasets/ --force; fi && "
            f"mkdir -p /workspace/checkpoints/driving_policy_v5_hd && "
            f"modal volume get {modal_ckpt_vol} /driving_policy_v5_hd/shared_uve_best.pt /workspace/checkpoints/driving_policy_v5_hd/ --force && "
            f"(modal volume get {modal_ckpt_vol} /reality_view_v5_flow /workspace/checkpoints/ --force || true) && "
            if modal_sync
            else ""
        )
        uve_arg = (
            " --uve-ckpt /workspace/checkpoints/driving_policy_v5_hd/shared_uve_best.pt"
            if modal_sync
            else " --allow-untrained-uve"
        )
        modal_args = (
            f" --out-dir /workspace/checkpoints/reality_view_v5_flow --modal-ckpt-vol {modal_ckpt_vol} --modal-sync-every-epochs 1 --resume"
            if modal_sync
            else ""
        )
        post_sync = (
            f" && modal volume put {modal_ckpt_vol} /workspace/checkpoints/reality_view_v5_flow /reality_view_v5_flow --force"
            if modal_sync
            else ""
        )
        run_step = (
            f"{pre_sync}python3 -u -m training.reality_view.train_sana_self_forcing --config configs/train_reality_v5_sana.yaml --require-cuda"
            f"{uve_arg}{modal_args}{post_sync}"
        )
        log_file = "/workspace/train_reality_v5.log"
    elif mode == "train_policy":
        install = (
            "pip uninstall -y -q nvidia-cudnn-cu13 nvidia-cublas nvidia-cuda-runtime nvidia-cuda-nvrtc nvidia-cufft nvidia-curand nvidia-cusolver nvidia-cusparse nvidia-nvjitlink nvidia-nccl-cu13 nvidia-cusparselt-cu13 >/dev/null 2>&1 || true && "
            "pip install --no-cache-dir -q --extra-index-url https://download.pytorch.org/whl/cu124 "
            "\"torch==2.6.0+cu124\" \"torchvision==0.21.0+cu124\" \"filelock>=3.16.0\" 'numpy>=1.26,<2.0' pyyaml pillow opencv-python-headless "
            f"einops timm transformers accelerate peft bitsandbytes safetensors wandb scipy{modal_pkg} && "
            "pip install --no-cache-dir -q --force-reinstall --extra-index-url https://download.pytorch.org/whl/cu124 \"nvidia-cudnn-cu12==9.1.0.70\" \"nvidia-cublas-cu12==12.4.5.8\" && "
            "python3 -c \"import torch, transformers; assert torch.cuda.is_available(); _=torch.nn.Conv2d(3,8,3).cuda()(torch.randn(1,3,16,16,device='cuda'))\""
        )
        pre_sync = (
            f"if [ \"$(ls /workspace/datasets/ue58_v5_dataset/*.npz 2>/dev/null | wc -l)\" -lt 190 ]; then modal volume get {modal_data_vol} {clean_ds_path} /workspace/datasets/ --force; fi && "
            f"(modal volume get {modal_ckpt_vol} /driving_policy_v5 /workspace/checkpoints/ --force || true) && "
            if modal_sync
            else ""
        )
        modal_args = (
            f" --modal-ckpt-vol {modal_ckpt_vol} --modal-sync-every-epochs 1 --resume"
            if modal_sync
            else ""
        )
        post_sync = (
            f" && modal volume put {modal_ckpt_vol} /workspace/checkpoints/driving_policy_v5 /driving_policy_v5 --force"
            if modal_sync
            else ""
        )
        run_step = (
            f"{pre_sync}python3 -u -m training.driving_policy.train_vla_v5 --config configs/train_policy_v5_vla.yaml --require-cuda"
            f"{modal_args}{post_sync}"
        )
        log_file = "/workspace/train_policy_v5.log"
    elif mode == "train_policy_compact":
        install = (
            "pip uninstall -y -q nvidia-cudnn-cu13 nvidia-cublas nvidia-cuda-runtime nvidia-cuda-nvrtc nvidia-cufft nvidia-curand nvidia-cusolver nvidia-cusparse nvidia-nvjitlink nvidia-nccl-cu13 nvidia-cusparselt-cu13 >/dev/null 2>&1 || true && "
            "pip install --no-cache-dir -q --extra-index-url https://download.pytorch.org/whl/cu124 "
            "\"torch==2.6.0+cu124\" \"torchvision==0.21.0+cu124\" \"filelock>=3.16.0\" 'numpy>=1.26,<2.0' pyyaml pillow opencv-python-headless "
            f"einops timm safetensors wandb scipy{modal_pkg} && "
            "pip install --no-cache-dir -q --force-reinstall --extra-index-url https://download.pytorch.org/whl/cu124 \"nvidia-cudnn-cu12==9.1.0.70\" \"nvidia-cublas-cu12==12.4.5.8\" && "
            "python3 -c \"import torch, timm; assert torch.cuda.is_available(); _=torch.nn.Conv2d(3,8,3).cuda()(torch.randn(1,3,16,16,device='cuda'))\""
        )
        pre_sync = (
            f"if [ \"$(ls /workspace/datasets/ue58_v5_dataset/*.npz 2>/dev/null | wc -l)\" -lt 190 ]; then modal volume get {modal_data_vol} {clean_ds_path} /workspace/datasets/ --force; fi && "
            f"(modal volume get {modal_ckpt_vol} /driving_policy_v5_compact /workspace/checkpoints/ --force || true) && "
            if modal_sync
            else ""
        )
        modal_args = (
            f" --modal-ckpt-vol {modal_ckpt_vol} --modal-sync-every-epochs 2 --resume"
            if modal_sync
            else ""
        )
        post_sync = (
            f" && modal volume put {modal_ckpt_vol} /workspace/checkpoints/driving_policy_v5_compact /driving_policy_v5_compact --force"
            if modal_sync
            else ""
        )
        run_step = (
            f"{pre_sync}python3 -u -m training.driving_policy.train_vla_v5 --config configs/train_policy_v5_compact.yaml --require-cuda"
            f"{modal_args}{post_sync}"
        )
        log_file = "/workspace/train_policy_v5_compact.log"
    elif mode == "train_policy_hd":
        install = (
            "pip uninstall -y -q nvidia-cudnn-cu13 nvidia-cublas nvidia-cuda-runtime nvidia-cuda-nvrtc nvidia-cufft nvidia-curand nvidia-cusolver nvidia-cusparse nvidia-nvjitlink nvidia-nccl-cu13 nvidia-cusparselt-cu13 >/dev/null 2>&1 || true && "
            "pip install --no-cache-dir -q --extra-index-url https://download.pytorch.org/whl/cu124 "
            "\"torch==2.6.0+cu124\" \"torchvision==0.21.0+cu124\" \"filelock>=3.16.0\" 'numpy>=1.26,<2.0' pyyaml pillow opencv-python-headless "
            f"einops timm safetensors wandb scipy{modal_pkg} && "
            "pip install --no-cache-dir -q --force-reinstall --extra-index-url https://download.pytorch.org/whl/cu124 \"nvidia-cudnn-cu12==9.1.0.70\" \"nvidia-cublas-cu12==12.4.5.8\" && "
            "python3 -c \"import torch, timm; assert torch.cuda.is_available(); _=torch.nn.Conv2d(3,8,3).cuda()(torch.randn(1,3,16,16,device='cuda'))\""
        )
        pre_sync = (
            f"if [ \"$(ls /workspace/datasets/ue58_v5_dataset/*.npz 2>/dev/null | wc -l)\" -lt 190 ]; then modal volume get {modal_data_vol} {clean_ds_path} /workspace/datasets/ --force; fi && "
            f"(modal volume get {modal_ckpt_vol} /driving_policy_v5_hd /workspace/checkpoints/ --force || true) && "
            if modal_sync
            else ""
        )
        modal_args = (
            f" --modal-ckpt-vol {modal_ckpt_vol} --modal-sync-every-epochs 2 --resume"
            if modal_sync
            else ""
        )
        post_sync = (
            f" && modal volume put {modal_ckpt_vol} /workspace/checkpoints/driving_policy_v5_hd /driving_policy_v5_hd --force"
            if modal_sync
            else ""
        )
        run_step = (
            f"{pre_sync}python3 -u -m training.driving_policy.train_vla_v5 --config configs/train_policy_v5_hd.yaml --require-cuda"
            f"{modal_args}{post_sync}"
        )
        log_file = "/workspace/train_policy_v5_hd.log"
    elif mode == "train_reality_ff3d":
        install = (
            "pip uninstall -y -q nvidia-cudnn-cu13 nvidia-cublas nvidia-cuda-runtime nvidia-cuda-nvrtc nvidia-cufft nvidia-curand nvidia-cusolver nvidia-cusparse nvidia-nvjitlink nvidia-nccl-cu13 nvidia-cusparselt-cu13 >/dev/null 2>&1 || true && "
            "pip install --no-cache-dir -q --extra-index-url https://download.pytorch.org/whl/cu124 "
            "\"torch==2.6.0+cu124\" \"torchvision==0.21.0+cu124\" \"filelock>=3.16.0\" 'numpy>=1.26,<2.0' pyyaml pillow opencv-python-headless "
            f"einops timm diffusers transformers accelerate safetensors wandb scipy{modal_pkg} && "
            "pip install --no-cache-dir -q --force-reinstall --extra-index-url https://download.pytorch.org/whl/cu124 \"nvidia-cudnn-cu12==9.1.0.70\" \"nvidia-cublas-cu12==12.4.5.8\" && "
            "python3 -c \"import torch, diffusers; assert torch.cuda.is_available(); _=torch.nn.Conv2d(3,8,3).cuda()(torch.randn(1,3,16,16,device='cuda'))\""
        )
        pre_sync = (
            f"if [ \"$(ls /workspace/datasets/ue58_v5_dataset/*.npz 2>/dev/null | wc -l)\" -lt 240 ]; then modal volume get {modal_data_vol} {clean_ds_path} /workspace/datasets/ --force; fi && "
            f"mkdir -p /workspace/checkpoints/driving_policy_v5_hd && "
            f"modal volume get {modal_ckpt_vol} /driving_policy_v5_hd/shared_uve_best.pt /workspace/checkpoints/driving_policy_v5_hd/ --force && "
            if modal_sync
            else ""
        )
        post_sync = (
            f" && modal volume put {modal_ckpt_vol} /workspace/checkpoints/reality_view_ff3d /reality_view_ff3d --force"
            if modal_sync
            else ""
        )
        run_step = (
            f"{pre_sync}python3 -u -m training.reality_view.train_feedforward_3d "
            f"--dataset-dir /workspace/datasets/ue58_v5_dataset --out-dir /workspace/checkpoints/reality_view_ff3d "
            f"--uve-ckpt /workspace/checkpoints/driving_policy_v5_hd/shared_uve_best.pt --epochs 8 --batch-size 16 --frame-stride 3 "
            f"--modal-ckpt-vol {modal_ckpt_vol} --require-cuda{post_sync}"
        )
        log_file = "/workspace/train_reality_ff3d.log"
    elif mode == "train_reality_geoflow":
        install = (
            "pip uninstall -y -q nvidia-cudnn-cu13 nvidia-cublas nvidia-cuda-runtime nvidia-cuda-nvrtc nvidia-cufft nvidia-curand nvidia-cusolver nvidia-cusparse nvidia-nvjitlink nvidia-nccl-cu13 nvidia-cusparselt-cu13 >/dev/null 2>&1 || true && "
            "pip install --no-cache-dir -q --extra-index-url https://download.pytorch.org/whl/cu124 "
            "\"torch==2.6.0+cu124\" \"torchvision==0.21.0+cu124\" \"filelock>=3.16.0\" 'numpy>=1.26,<2.0' pyyaml pillow opencv-python-headless "
            f"einops timm wandb scipy{modal_pkg} && "
            "pip install --no-cache-dir -q --force-reinstall --extra-index-url https://download.pytorch.org/whl/cu124 \"nvidia-cudnn-cu12==9.1.0.70\" \"nvidia-cublas-cu12==12.4.5.8\" && "
            "python3 -c \"import torch; assert torch.cuda.is_available(); _=torch.nn.Conv2d(3,8,3).cuda()(torch.randn(1,3,16,16,device='cuda'))\""
        )
        pre_sync = (
            f"if [ \"$(ls /workspace/datasets/ue58_v5_dataset/*.npz 2>/dev/null | wc -l)\" -lt 240 ]; then modal volume get {modal_data_vol} {clean_ds_path} /workspace/datasets/ --force; fi && "
            if modal_sync
            else ""
        )
        post_sync = (
            f" && modal volume put {modal_ckpt_vol} /workspace/checkpoints/reality_view_geoflow_v51 /reality_view_geoflow_v51 --force"
            if modal_sync
            else ""
        )
        run_step = (
            f"{pre_sync}python3 -u -m training.reality_view.train_geo_flow "
            f"--dataset-dir /workspace/datasets/ue58_v5_dataset --out-dir /workspace/checkpoints/reality_view_geoflow_v51 "
            f"--epochs 10 --batch-size 12 --base-ch 96 --frame-stride 3 --modal-ckpt-vol {modal_ckpt_vol} --require-cuda{post_sync}"
        )
        log_file = "/workspace/train_reality_geoflow.log"
    else:
        raise ValueError(f"Unsupported mode: {mode}")

    trap_cmd = _build_self_terminate_trap(
        mode=mode,
        log_file=log_file,
        modal_sync=modal_sync,
        modal_ckpt_vol=modal_ckpt_vol,
        keep_on_error=keep_on_error,
    )
    inner = f"set -euo pipefail; set -a; [ -f /etc/rp_environment ] && . /etc/rp_environment; [ -f /tmp/v5_wandb.env ] && . /tmp/v5_wandb.env; set +a; {trap_cmd} {repo_sync} && {install} && {run_step}"
    return f"bash -lc {shlex.quote('nohup bash -c ' + shlex.quote(inner) + f' > {log_file} 2>&1 < /dev/null &')}"


def main() -> None:
    parser = argparse.ArgumentParser(description="RunPod V5 (FSD-v15) Unified Collector & Trainer Launcher")
    parser.add_argument("--mode", required=True, choices=["collect", "train_reality", "train_policy", "train_policy_compact", "train_policy_hd", "train_reality_ff3d", "train_reality_geoflow"])
    parser.add_argument("--gpu", default="")
    parser.add_argument("--cloud", default="COMMUNITY", choices=["COMMUNITY", "SECURE"])
    parser.add_argument("--episodes", type=int, default=200)
    parser.add_argument("--steps-per-ep", type=int, default=240)
    parser.add_argument("--ep-start", type=int, default=0)
    parser.add_argument("--ep-end", type=int, default=-1)
    parser.add_argument("--volume-gb", type=int, default=100)
    parser.add_argument("--network-volume-id", default="")
    parser.add_argument("--modal-data-vol", default="fsd-carla-data")
    parser.add_argument("--modal-ckpt-vol", default="fsd-carla-checkpoints")
    parser.add_argument("--modal-dataset-path", default="/ue58_v5_dataset")
    parser.add_argument("--modal-sync-every", type=int, default=10)
    parser.add_argument("--no-modal-sync", action="store_true")
    parser.add_argument("--keep-on-error", action="store_true")
    parser.add_argument("--no-start", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    modal_sync = not args.no_modal_sync
    pod_input = build_pod_input(
        mode=args.mode,
        gpu_id=args.gpu or None,
        cloud_type=args.cloud,
        volume_gb=args.volume_gb,
        network_volume_id=args.network_volume_id or None,
        dry_run=args.dry_run,
        modal_sync=modal_sync,
    )
    remote_cmd = build_remote_command(
        mode=args.mode,
        episodes=args.episodes,
        steps_per_ep=args.steps_per_ep,
        ep_start=args.ep_start,
        ep_end=args.ep_end,
        modal_sync=modal_sync,
        modal_data_vol=args.modal_data_vol,
        modal_ckpt_vol=args.modal_ckpt_vol,
        modal_dataset_path=args.modal_dataset_path,
        modal_sync_every=args.modal_sync_every,
        keep_on_error=args.keep_on_error,
    )

    if args.dry_run:
        redacted = {**pod_input, "env": [{**e, "value": "***" if "KEY" in e["key"] or "SECRET" in e["key"] else e["value"]} for e in pod_input["env"]]}
        print(json.dumps({"pod_input": redacted, "remote_command": remote_cmd}, indent=2))
        return

    key = _load_env_key("RUNPOD_API_KEY")
    mut = """mutation($input: PodFindAndDeployOnDemandInput!) {
      podFindAndDeployOnDemand(input: $input) {
        id name desiredStatus imageName machine { podHostId }
      }
    }"""
    pod = _gql(key, mut, {"input": pod_input})["podFindAndDeployOnDemand"]
    print("DEPLOYED POD:", json.dumps(pod, indent=2), flush=True)
    if args.no_start:
        print("Once SSH is ready, execute:")
        print(f"ssh root@<POD_IP> -p <SSH_PORT> {shlex.quote(remote_cmd)}")
        return

    pod_id = pod["id"]
    ip, port = "", 22
    deadline = time.monotonic() + 300.0
    print(f"Waiting for SSH on pod {pod_id}...", flush=True)
    while time.monotonic() < deadline:
        info = get_pod(key, pod_id)
        try:
            ip, port = _ssh_info(info)
            break
        except RuntimeError:
            time.sleep(5)
    if not ip:
        raise RuntimeError(f"Timed out waiting for SSH on pod {pod_id}")

    print(f"SSH READY: root@{ip} -p {port}", flush=True)
    modal_cfg = Path.home() / ".modal.toml"
    temp_modal_cfg: Path | None = None
    if modal_sync and not modal_cfg.is_file():
        tid, tsec = _load_modal_tokens()
        if tid and tsec:
            temp_modal_cfg = Path("/tmp/v5_modal_upload.toml")
            temp_modal_cfg.write_text(
                f'[default]\ntoken_id = "{tid}"\ntoken_secret = "{tsec}"\nactive = true\n',
                encoding="utf-8",
            )
            temp_modal_cfg.chmod(0o600)
            modal_cfg = temp_modal_cfg
    local_patch = Path("/tmp/v5_local_upload.patch")
    patch_proc = subprocess.run(
        ["git", "-C", _REPO_ROOT, "diff", "origin/main"],
        check=False,
        capture_output=True,
        text=True,
    )
    has_patch = patch_proc.returncode == 0 and bool(patch_proc.stdout.strip())
    if has_patch:
        local_patch.write_text(patch_proc.stdout, encoding="utf-8")

    last_err: Exception | None = None
    for attempt in range(1, 7):
        try:
            if modal_sync and modal_cfg.is_file():
                subprocess.run(
                    [
                        "scp",
                        "-o",
                        "StrictHostKeyChecking=no",
                        "-o",
                        "ConnectTimeout=15",
                        "-P",
                        str(port),
                        str(modal_cfg),
                        f"root@{ip}:/root/.modal.toml",
                    ],
                    check=True,
                )
                _run_ssh(ip, port, "chmod 600 /root/.modal.toml", check=True)
            if has_patch:
                subprocess.run(
                    [
                        "scp",
                        "-o",
                        "StrictHostKeyChecking=no",
                        "-o",
                        "ConnectTimeout=15",
                        "-P",
                        str(port),
                        str(local_patch),
                        f"root@{ip}:/tmp/v5_local.patch",
                    ],
                    check=True,
                )
            wb_key_live = _find_wandb_key()
            if wb_key_live:
                wb_env_local = Path("/tmp/v5_wandb_upload.env")
                wb_env_local.write_text(f"WANDB_API_KEY={wb_key_live}\n", encoding="utf-8")
                subprocess.run(
                    [
                        "scp",
                        "-o",
                        "StrictHostKeyChecking=no",
                        "-o",
                        "ConnectTimeout=15",
                        "-P",
                        str(port),
                        str(wb_env_local),
                        f"root@{ip}:/tmp/v5_wandb.env",
                    ],
                    check=True,
                )
                _run_ssh(ip, port, "chmod 600 /tmp/v5_wandb.env", check=True)
            _run_ssh(ip, port, remote_cmd, check=True)
            last_err = None
            break
        except Exception as exc:
            last_err = exc
            print(f"[Attempt {attempt}/6] SSH daemon warming up ({exc}); retrying in 5s...", flush=True)
            time.sleep(5)
    if last_err is not None:
        raise last_err

    log_map = {
        "collect": "/workspace/collect_v5.log",
        "train_reality": "/workspace/train_reality_v5.log",
        "train_policy": "/workspace/train_policy_v5.log",
        "train_policy_compact": "/workspace/train_policy_v5_compact.log",
        "train_policy_hd": "/workspace/train_policy_v5_hd.log",
        "train_reality_ff3d": "/workspace/train_reality_ff3d.log",
        "train_reality_geoflow": "/workspace/train_reality_geoflow.log",
    }
    print(f"JOB STARTED ON {pod_id} ({pod['name']}).")
    print(f"Monitor live logs:\n  ssh -o StrictHostKeyChecking=no root@{ip} -p {port} 'tail -n 60 -f {log_map[args.mode]}'")


if __name__ == "__main__":
    main()

"""RunPod NVIDIA A40 Launcher & Monitor for FSD-CARLA V4 (CARLA 1.0 UE 5.8)."""

from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import sys
import urllib.request
from pathlib import Path

RUNPOD_GQL = "https://api.runpod.io/graphql"
CARLA_LAYER_DIGEST = "sha256:fe7029fbc9e0563489cc94d7db43ac6eb90e53bb86c324eadcd27f51bb483b37"


def _load_env_key(name: str, env_file: Path = Path(".env")) -> str:
    val = os.getenv(name, "").strip()
    if val:
        return val
    if env_file.is_file():
        for line in env_file.read_text(encoding="utf-8").splitlines():
            if line.startswith(f"{name}="):
                return line.split("=", 1)[1].strip()
    raise RuntimeError(f"Missing {name} in environment or {env_file}")


def _gql(key: str, query: str, variables: dict | None = None) -> dict:
    payload = {"query": query}
    if variables:
        payload["variables"] = variables
    req = urllib.request.Request(
        RUNPOD_GQL,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {key}",
            "User-Agent": "fsd-carla-runpod/1.0",
        },
    )
    with urllib.request.urlopen(req, timeout=25) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    if "errors" in data:
        raise RuntimeError(f"RunPod GraphQL error: {data['errors']}")
    return data["data"]


def _read_local_ssh_pubkey() -> str:
    for name in ("id_ed25519.pub", "id_rsa.pub"):
        p = Path.home() / ".ssh" / name
        if p.is_file():
            return p.read_text(encoding="utf-8").strip()
    raise RuntimeError("No SSH public key found in ~/.ssh/(id_ed25519|id_rsa).pub")


def _find_wandb_key() -> str:
    if os.getenv("WANDB_API_KEY"):
        return os.environ["WANDB_API_KEY"].strip()
    netrc = Path.home() / ".netrc"
    if netrc.is_file():
        lines = netrc.read_text(encoding="utf-8").splitlines()
        in_wb = False
        for ln in lines:
            if "machine api.forge.coreweave.com" in ln or "machine api.wandb.ai" in ln:
                in_wb = True
            elif in_wb and "password" in ln:
                return ln.split()[-1].strip()
    return ""


def check_gpu_stock(key: str) -> dict:
    q = """query {
      myself { id clientBalance currentSpendPerHr }
      gpuTypes(input: {id: "NVIDIA A40"}) {
        id displayName memoryInGb communityPrice securePrice
        lowestPrice(input: {gpuCount: 1}) { stockStatus uninterruptablePrice }
      }
    }"""
    return _gql(key, q)


def launch_pod(key: str, cloud_type: str = "COMMUNITY") -> dict:
    pub_key = _read_local_ssh_pubkey()
    wb_key = _find_wandb_key()
    env_vars = [
        {"key": "PUBLIC_KEY", "value": pub_key},
        {"key": "NVIDIA_VISIBLE_DEVICES", "value": "all"},
        {"key": "NVIDIA_DRIVER_CAPABILITIES", "value": "all"},
        {"key": "PYTORCH_CUDA_ALLOC_CONF", "value": "expandable_segments:True"},
    ]
    if wb_key:
        env_vars.append({"key": "WANDB_API_KEY", "value": wb_key})
        env_vars.append({"key": "WANDB_BASE_URL", "value": "https://api.forge.coreweave.com"})

    mut = """mutation($input: PodFindAndDeployOnDemandInput!) {
      podFindAndDeployOnDemand(input: $input) {
        id name desiredStatus imageName machine { podHostId }
      }
    }"""
    inp = {
        "cloudType": cloud_type,
        "gpuCount": 1,
        "volumeInGb": 120,
        "containerDiskInGb": 40,
        "minVcpuCount": 8,
        "minMemoryInGb": 32,
        "gpuTypeId": "NVIDIA A40",
        "name": "fsd-carla-v4-a40",
        "imageName": "runpod/pytorch:2.2.1-py3.10-cuda12.1.1-devel-ubuntu22.04",
        "ports": "22/tcp",
        "volumeMountPath": "/workspace",
        "startSsh": True,
        "env": env_vars,
    }
    return _gql(key, mut, {"input": inp})["podFindAndDeployOnDemand"]


def get_pod(key: str, pod_id: str) -> dict:
    q = """query($id: String!) {
      pod(input: {podId: $id}) {
        id name desiredStatus uptimeSeconds costPerHr
        runtime { uptimeInSeconds ports { ip isIpPublic privatePort publicPort type } gpus { id gpuUtilPercent memoryUtilPercent } }
      }
    }"""
    return _gql(key, q, {"id": pod_id})["pod"]


def terminate_pod(key: str, pod_id: str) -> dict:
    mut = """mutation($id: String!) { podTerminate(input: {podId: $id}) }"""
    return _gql(key, mut, {"id": pod_id})


def _ssh_info(pod: dict) -> tuple[str, int]:
    rt = pod.get("runtime") or {}
    for p in rt.get("ports") or []:
        if p.get("privatePort") == 22 and p.get("isIpPublic") and p.get("ip") and p.get("publicPort"):
            return str(p["ip"]), int(p["publicPort"])
    raise RuntimeError(f"SSH not ready yet: {pod.get('desiredStatus')}")


def _run_ssh(ip: str, port: int, remote_cmd: str, check: bool = True) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["ssh", "-o", "StrictHostKeyChecking=no", "-o", "ConnectTimeout=15", "-p", str(port), f"root@{ip}", remote_cmd],
        check=check,
    )


def _bootstrap_script() -> str:
    return f"""#!/usr/bin/env bash
set -euo pipefail
set -a
[ -f /etc/rp_environment ] && source /etc/rp_environment
set +a

echo "[Bootstrap] Installing system Vulkan/GL/ffmpeg deps..."
apt-get update -qq
DEBIAN_FRONTEND=noninteractive apt-get install -y -qq \\
  libvulkan1 mesa-vulkan-drivers vulkan-tools libomp5 libsdl2-2.0-0 libgl1 libglib2.0-0 ffmpeg xdg-user-dirs curl git

id carla >/dev/null 2>&1 || useradd -m carla

if [ ! -f /workspace/CarlaUnreal.sh ]; then
  echo "[Bootstrap] Streaming CARLA 1.0 (UE 5.8) layer into /workspace..."
  TOK=$(python3 -c 'import json, urllib.request; print(json.loads(urllib.request.urlopen("https://auth.docker.io/token?service=registry.docker.io&scope=repository:carlasim/carla:pull").read())["token"])')
  curl -fSL -H "Authorization: Bearer $TOK" \\
    "https://registry-1.docker.io/v2/carlasim/carla/blobs/{CARLA_LAYER_DIGEST}" \\
    | tar -xz -C /
fi

test -f /workspace/CarlaUnreal.sh
chown -R carla:carla /workspace/CarlaUnreal* /workspace/Engine /workspace/PythonAPI
chmod +x /workspace/CarlaUnreal.sh

echo "[Bootstrap] Installing Python deps & CARLA wheel..."
pip install --no-cache-dir -q torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu124
pip install --no-cache-dir -q 'numpy>=1.26,<2.0' pyyaml pillow opencv-python-headless einops timm wandb scipy
pip install --no-cache-dir -q /workspace/PythonAPI/carla/dist/*cp310*.whl

if [ ! -d /root/fsd-carla/.git ]; then
  git clone https://github.com/AdrianTuci1/fsd-carla.git /root/fsd-carla
else
  git -C /root/fsd-carla pull --ff-only
fi

nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
ls -la /usr/share/vulkan/icd.d /etc/vulkan/icd.d || true
runuser -u carla -- vulkaninfo --summary 2>&1 | head -n 30 || true
echo "BOOTSTRAP_DONE"
"""


def bootstrap_pod(ip: str, port: int, background: bool = False) -> None:
    script = _bootstrap_script()
    cmd = f"cat > /root/bootstrap_v4.sh << 'EOF_BOOTSTRAP'\n{script}\nEOF_BOOTSTRAP\nchmod +x /root/bootstrap_v4.sh && "
    if background:
        cmd += "nohup bash /root/bootstrap_v4.sh > /workspace/bootstrap.log 2>&1 < /dev/null &"
    else:
        cmd += "bash /root/bootstrap_v4.sh | tee /workspace/bootstrap.log"
    _run_ssh(ip, port, cmd, check=True)


def start_pipeline(ip: str, port: int, stage: str = "all", episodes: int = 150) -> None:
    remote_cmd = (
        "bash -lc "
        + shlex.quote(
            "set -a; [ -f /etc/rp_environment ] && . /etc/rp_environment; set +a; "
            f"cd /root/fsd-carla && nohup python3 -u -m training.train_v4_pipeline "
            f"--stage {shlex.quote(stage)} --episodes {int(episodes)} "
            "--dataset-dir /workspace/ue58_v4_dataset --out-dir /workspace/v4_outputs "
            "> /workspace/v4_pipeline.log 2>&1 < /dev/null &"
        )
    )
    _run_ssh(ip, port, remote_cmd, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="RunPod NVIDIA A40 Manager for FSD-CARLA V4")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("stock")

    lp = sub.add_parser("launch")
    lp.add_argument("--cloud", choices=("COMMUNITY", "SECURE", "ALL"), default="COMMUNITY")

    sp = sub.add_parser("status")
    sp.add_argument("--pod-id", required=True)

    bp = sub.add_parser("bootstrap")
    bp.add_argument("--pod-id", required=True)
    bp.add_argument("--bg", action="store_true")

    pp = sub.add_parser("start-pipeline")
    pp.add_argument("--pod-id", required=True)
    pp.add_argument("--stage", default="all")
    pp.add_argument("--episodes", type=int, default=150)

    sshp = sub.add_parser("ssh")
    sshp.add_argument("--pod-id", required=True)
    sshp.add_argument("remote_cmd")

    logp = sub.add_parser("logs")
    logp.add_argument("--pod-id", required=True)
    logp.add_argument("--lines", type=int, default=40)
    logp.add_argument("--log-file", default="/workspace/v4_pipeline.log")

    dlp = sub.add_parser("download")
    dlp.add_argument("--pod-id", required=True)
    dlp.add_argument("--local-dir", default="outputs/v4_runpod")

    tp = sub.add_parser("terminate")
    tp.add_argument("--pod-id", required=True)

    args = parser.parse_args()
    key = _load_env_key("RUNPOD_API_KEY")

    if args.cmd == "stock":
        print(json.dumps(check_gpu_stock(key), indent=2))
    elif args.cmd == "launch":
        print(json.dumps(launch_pod(key, cloud_type=args.cloud), indent=2))
    elif args.cmd == "status":
        print(json.dumps(get_pod(key, args.pod_id), indent=2))
    elif args.cmd == "bootstrap":
        ip, port = _ssh_info(get_pod(key, args.pod_id))
        bootstrap_pod(ip, port, background=args.bg)
    elif args.cmd == "start-pipeline":
        ip, port = _ssh_info(get_pod(key, args.pod_id))
        start_pipeline(ip, port, stage=args.stage, episodes=args.episodes)
    elif args.cmd == "ssh":
        ip, port = _ssh_info(get_pod(key, args.pod_id))
        _run_ssh(ip, port, args.remote_cmd, check=False)
    elif args.cmd == "logs":
        ip, port = _ssh_info(get_pod(key, args.pod_id))
        _run_ssh(ip, port, f"tail -n {int(args.lines)} {shlex.quote(args.log_file)}", check=False)
    elif args.cmd == "download":
        ip, port = _ssh_info(get_pod(key, args.pod_id))
        Path(args.local_dir).mkdir(parents=True, exist_ok=True)
        subprocess.run(
            ["scp", "-o", "StrictHostKeyChecking=no", "-P", str(port), "-r", f"root@{ip}:/workspace/v4_outputs/.", args.local_dir],
            check=True,
        )
    elif args.cmd == "terminate":
        print(json.dumps(terminate_pod(key, args.pod_id), indent=2))


if __name__ == "__main__":
    main()

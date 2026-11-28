"""RunPod NVIDIA A40 Launcher & Monitor for FSD-CARLA V4 (CARLA 1.0 UE 5.8)."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import urllib.request
from pathlib import Path

RUNPOD_GQL = "https://api.runpod.io/graphql"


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


def launch_pod(key: str, stage: str = "all", episodes: int = 150, cloud_type: str = "COMMUNITY") -> dict:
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

    setup_cmd = (
        "mkdir -p /var/run/sshd ~/.ssh /workspace/data_vol && "
        "echo \"$PUBLIC_KEY\" >> ~/.ssh/authorized_keys && chmod 700 ~/.ssh && chmod 600 ~/.ssh/authorized_keys && "
        "apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq "
        "openssh-server git tmux python3-pip libvulkan1 mesa-vulkan-drivers vulkan-tools libomp5 libgl1 libglib2.0-0 ffmpeg && "
        "/usr/sbin/sshd && "
        "pip3 install --no-cache-dir -q torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu124 && "
        "pip3 install --no-cache-dir -q 'numpy>=1.26,<2.0' pyyaml pillow opencv-python-headless einops timm wandb scipy && "
        "(pip3 install --no-cache-dir -q /workspace/PythonAPI/carla/dist/*cp310*.whl || pip3 install --no-cache-dir -q /workspace/PythonAPI/carla/dist/*.whl || true) && "
        "git clone https://github.com/AdrianTuci1/fsd-carla.git /workspace/fsd-carla && "
        f"cd /workspace/fsd-carla && nohup python3 -m training.train_v4_pipeline --stage {stage} --episodes {episodes} "
        "--dataset-dir /workspace/data_vol/ue58_v4_dataset --out-dir /workspace/data_vol/v4_outputs "
        "> /workspace/data_vol/v4_pipeline.log 2>&1 & "
        "tail -f /dev/null"
    )

    mut = """mutation($input: PodFindAndDeployOnDemandInput!) {
      podFindAndDeployOnDemand(input: $input) {
        id name desiredStatus imageName machine { podHostId }
      }
    }"""
    inp = {
        "cloudType": cloud_type,
        "gpuCount": 1,
        "volumeInGb": 85,
        "containerDiskInGb": 55,
        "minVcpuCount": 8,
        "minMemoryInGb": 32,
        "gpuTypeId": "NVIDIA A40",
        "name": "fsd-carla-v4-a40",
        "imageName": "carlasim/carla:1.0",
        "dockerArgs": f"bash -lc {json.dumps(setup_cmd)}",
        "ports": "22/tcp",
        "volumeMountPath": "/workspace/data_vol",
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


def _ssh_info(pod: dict) -> tuple[str, int] | None:
    rt = pod.get("runtime") or {}
    for p in rt.get("ports") or []:
        if p.get("privatePort") == 22 and p.get("isIpPublic") and p.get("ip") and p.get("publicPort"):
            return str(p["ip"]), int(p["publicPort"])
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description="RunPod NVIDIA A40 Manager for FSD-CARLA V4")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("stock")
    lp = sub.add_parser("launch")
    lp.add_argument("--stage", default="all")
    lp.add_argument("--episodes", type=int, default=150)
    lp.add_argument("--cloud", choices=("COMMUNITY", "SECURE", "ALL"), default="COMMUNITY")
    sp = sub.add_parser("status")
    sp.add_argument("--pod-id", required=True)
    logp = sub.add_parser("logs")
    logp.add_argument("--pod-id", required=True)
    logp.add_argument("--lines", type=int, default=40)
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
        pod = launch_pod(key, stage=args.stage, episodes=args.episodes, cloud_type=args.cloud)
        print(json.dumps(pod, indent=2))
    elif args.cmd == "status":
        print(json.dumps(get_pod(key, args.pod_id), indent=2))
    elif args.cmd == "logs":
        pod = get_pod(key, args.pod_id)
        info = _ssh_info(pod)
        if not info:
            print("SSH not ready yet:", pod.get("desiredStatus"))
            sys.exit(1)
        ip, port = info
        subprocess.run(
            ["ssh", "-o", "StrictHostKeyChecking=no", "-p", str(port), f"root@{ip}", f"tail -n {args.lines} /workspace/data_vol/v4_pipeline.log"],
            check=False,
        )
    elif args.cmd == "download":
        pod = get_pod(key, args.pod_id)
        info = _ssh_info(pod)
        if not info:
            raise RuntimeError("SSH endpoint unavailable")
        ip, port = info
        Path(args.local_dir).mkdir(parents=True, exist_ok=True)
        subprocess.run(
            ["scp", "-o", "StrictHostKeyChecking=no", "-P", str(port), "-r", f"root@{ip}:/workspace/data_vol/v4_outputs/.", args.local_dir],
            check=True,
        )
    elif args.cmd == "terminate":
        print(json.dumps(terminate_pod(key, args.pod_id), indent=2))


if __name__ == "__main__":
    main()

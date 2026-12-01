"""RunPod NVIDIA A40 Launcher & Monitor for FSD-CARLA V4 Stage 2 (Pure GPU Stride-4 BF16 Training)."""

from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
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


def _load_modal_tokens() -> tuple[str, str]:
    tid = os.getenv("MODAL_TOKEN_ID", "").strip()
    tsec = os.getenv("MODAL_TOKEN_SECRET", "").strip()
    if tid and tsec:
        return tid, tsec
    cfg = Path.home() / ".modal.toml"
    if cfg.is_file():
        for line in cfg.read_text(encoding="utf-8").splitlines():
            s = line.strip()
            if s.startswith("token_id") and "=" in s:
                tid = s.split("=", 1)[1].strip().strip("\"'")
            elif s.startswith("token_secret") and "=" in s:
                tsec = s.split("=", 1)[1].strip().strip("\"'")
    return tid, tsec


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
    modal_tid, modal_tsec = _load_modal_tokens()
    env_vars = [
        {"key": "PUBLIC_KEY", "value": pub_key},
        {"key": "NVIDIA_VISIBLE_DEVICES", "value": "all"},
        {"key": "NVIDIA_DRIVER_CAPABILITIES", "value": "all"},
        {"key": "PYTORCH_CUDA_ALLOC_CONF", "value": "expandable_segments:True"},
    ]
    if wb_key:
        env_vars.append({"key": "WANDB_API_KEY", "value": wb_key})
        env_vars.append({"key": "WANDB_BASE_URL", "value": "https://api.forge.coreweave.com"})
    else:
        env_vars.append({"key": "WANDB_MODE", "value": "disabled"})
    env_vars.append({"key": "RUNPOD_API_KEY", "value": key})
    if modal_tid and modal_tsec:
        env_vars.append({"key": "MODAL_TOKEN_ID", "value": modal_tid})
        env_vars.append({"key": "MODAL_TOKEN_SECRET", "value": modal_tsec})

    mut = """mutation($input: PodFindAndDeployOnDemandInput!) {
      podFindAndDeployOnDemand(input: $input) {
        id name desiredStatus imageName machine { podHostId }
      }
    }"""
    inp = {
        "cloudType": cloud_type,
        "gpuCount": 1,
        "volumeInGb": 50,
        "containerDiskInGb": 30,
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
    return """#!/usr/bin/env bash
set -euo pipefail
set -a
[ -f /etc/rp_environment ] && source /etc/rp_environment
set +a

echo "[Bootstrap] Installing pure-GPU PyTorch/timm/Modal deps..."
pip install --no-cache-dir -q torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu124
pip install --no-cache-dir -q 'numpy>=1.26,<2.0' pyyaml pillow opencv-python-headless einops timm wandb scipy modal

if [ ! -d /root/fsd-carla/.git ]; then
  git clone https://github.com/AdrianTuci1/fsd-carla.git /root/fsd-carla
else
  git -C /root/fsd-carla pull --ff-only
fi

mkdir -p /workspace/ue58_v4_dataset /workspace/v4_outputs /tmp/v4_mmap
echo "[Bootstrap] Downloading ue58_v4_dataset & V3+TL warm-start checkpoint from Modal..."
modal volume get fsd-carla-data /ue58_v4_dataset /workspace/ --force
modal volume get fsd-carla-checkpoints /policy/policy_ue58_perc_v3_tl.pt /workspace/policy_v3_warmstart.pt --force
ls -1 /workspace/ue58_v4_dataset/ep_*.npz | wc -l
ls -lh /workspace/policy_v3_warmstart.pt

nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
echo "BOOTSTRAP_DONE"
"""


def bootstrap_pod(ip: str, port: int, background: bool = False) -> None:
    modal_cfg = Path.home() / ".modal.toml"
    if modal_cfg.is_file():
        subprocess.run(
            ["scp", "-o", "StrictHostKeyChecking=no", "-P", str(port), str(modal_cfg), f"root@{ip}:/root/.modal.toml"],
            check=True,
        )
        _run_ssh(ip, port, "chmod 600 /root/.modal.toml", check=True)
    script = _bootstrap_script()
    cmd = f"cat > /root/bootstrap_v4.sh << 'EOF_BOOTSTRAP'\n{script}\nEOF_BOOTSTRAP\nchmod +x /root/bootstrap_v4.sh && "
    if background:
        cmd += "nohup bash /root/bootstrap_v4.sh > /workspace/bootstrap.log 2>&1 < /dev/null &"
    else:
        cmd += "bash /root/bootstrap_v4.sh | tee /workspace/bootstrap.log"
    _run_ssh(ip, port, cmd, check=True)


def start_pipeline(ip: str, port: int, stage: str = "train_perc", episodes: int = 120) -> None:
    upload_tail = ""
    if stage in ("train_perc", "all"):
        upload_tail = (
            " && modal volume put fsd-carla-checkpoints /workspace/v4_outputs/policy_v4_perc.pt /policy/policy_v4_perc.pt --force"
            " && modal volume put fsd-carla-checkpoints /workspace/v4_outputs/v4_perception_metrics.json /v4_training/v4_perception_metrics.json --force"
            " && echo STAGE2_UPLOAD_DONE"
        )
    self_terminate = (
        " _self_terminate() { "
        "if [ -n \"${RUNPOD_API_KEY:-}\" ] && [ -n \"${RUNPOD_POD_ID:-}\" ]; then "
        "python3 -c 'import json,os,urllib.request; "
        "req=urllib.request.Request(\"https://api.runpod.io/graphql\", "
        "data=json.dumps({\"query\":\"mutation($id:String!){podTerminate(input:{podId:$id})}\",\"variables\":{\"id\":os.environ[\"RUNPOD_POD_ID\"]}}).encode(), "
        "headers={\"Content-Type\":\"application/json\",\"Authorization\":\"Bearer \"+os.environ[\"RUNPOD_API_KEY\"],\"User-Agent\":\"fsd-carla/1.0\"}); "
        "print(\"SELF_TERMINATE:\", urllib.request.urlopen(req,timeout=15).read().decode())' || true; "
        "fi; }; "
        "trap _self_terminate EXIT; "
    )
    remote_cmd = (
        "bash -lc "
        + shlex.quote(
            "set -a; [ -f /etc/rp_environment ] && . /etc/rp_environment; export WANDB_MODE=${WANDB_MODE:-disabled}; set +a; "
            f"cd /root/fsd-carla && nohup bash -c "
            + shlex.quote(
                self_terminate
                + f"python3 -u -m training.train_v4_pipeline --stage {shlex.quote(stage)} --episodes {int(episodes)} "
                "--dataset-dir /workspace/ue58_v4_dataset --out-dir /workspace/v4_outputs "
                "--warm-start /workspace/policy_v3_warmstart.pt --mmap-dir /tmp/v4_mmap" + upload_tail
            )
            + " > /workspace/v4_pipeline.log 2>&1 < /dev/null &"
        )
    )
    _run_ssh(ip, port, remote_cmd, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="RunPod NVIDIA A40 Manager for FSD-CARLA V4 Stage 2")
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
    pp.add_argument("--stage", default="train_perc")
    pp.add_argument("--episodes", type=int, default=120)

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

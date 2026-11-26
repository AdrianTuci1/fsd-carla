"""Zero-dependency RunPod GraphQL pod launcher for cloud training."""

from __future__ import annotations

import argparse
import json
import os
import urllib.request

RUNPOD_GRAPHQL_URL = "https://api.runpod.io/graphql"


def _graphql(api_key: str, query: str, variables: dict | None = None) -> dict:
    payload = json.dumps({"query": query, "variables": variables or {}}).encode("utf-8")
    req = urllib.request.Request(
        f"{RUNPOD_GRAPHQL_URL}?api_key={api_key}",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.loads(resp.read().decode("utf-8"))


def create_pod(
    api_key: str,
    name: str,
    image: str,
    gpu_type_id: str,
    gpu_count: int = 1,
    volume_gb: int = 400,
) -> dict:
    mutation = """
    mutation($input: PodFindAndDeployOnDemandInput!) {
      podFindAndDeployOnDemand(input: $input) {
        id
        name
        desiredStatus
        machine { gpuDisplayName }
      }
    }
    """
    variables = {
        "input": {
            "name": name,
            "imageName": image,
            "gpuTypeId": gpu_type_id,
            "gpuCount": gpu_count,
            "volumeInGb": volume_gb,
            "containerDiskInGb": 40,
            "volumeMountPath": "/workspace/storage",
            "cloudType": "SECURE",
            "env": [{"key": "HF_HUB_ENABLE_HF_TRANSFER", "value": "1"}],
        }
    }
    return _graphql(api_key, mutation, variables)


def terminate_pod(api_key: str, pod_id: str) -> dict:
    mutation = """
    mutation($input: PodTerminateInput!) {
      podTerminate(input: $input)
    }
    """
    return _graphql(api_key, mutation, {"input": {"podId": pod_id}})


def main() -> None:
    parser = argparse.ArgumentParser(description="Launch or terminate RunPod GPU training pods.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    up = sub.add_parser("up")
    up.add_argument("--name", default="fsd-carla-trainer")
    up.add_argument("--image", required=True)
    up.add_argument("--gpu-type", default="NVIDIA A100 80GB PCIe")
    up.add_argument("--gpu-count", type=int, default=1)
    up.add_argument("--volume-gb", type=int, default=400)

    down = sub.add_parser("down")
    down.add_argument("--pod-id", required=True)

    args = parser.parse_args()
    api_key = os.environ["RUNPOD_API_KEY"]
    if args.cmd == "up":
        res = create_pod(api_key, args.name, args.image, args.gpu_type, args.gpu_count, args.volume_gb)
    else:
        res = terminate_pod(api_key, args.pod_id)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()

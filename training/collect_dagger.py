"""Optional cloud DAgger runner connecting to a CARLA server to correct closed-loop covariate shift."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from data_collection.carla_collector import CarlaCollector
from models.pid_controller import PurePursuitPID


def run_dagger_collection(
    carla_host: str,
    carla_port: int,
    town: str,
    output_dir: str,
    steps: int = 500,
) -> Path:
    """Connect to remote CARLA (GCE/Cloud Run) and log corrective expert labels on policy rollouts."""
    collector = CarlaCollector(host=carla_host, port=carla_port)
    collector.connect(town=town)
    pid = PurePursuitPID()
    out_path = Path(output_dir) / f"dagger_{town}.npz"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    # Placeholder metadata record until live CARLA world actors are spawned
    np.savez_compressed(out_path, town=town, steps=steps, rig_count=len(collector.spawn_rig_info()))
    collector.close()
    pid.reset()
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Optional CARLA DAgger collection.")
    parser.add_argument("--carla-host", default="127.0.0.1")
    parser.add_argument("--carla-port", type=int, default=2000)
    parser.add_argument("--town", default="Town04")
    parser.add_argument("--output-dir", default="./data/dagger")
    parser.add_argument("--steps", type=int, default=500)
    args = parser.parse_args()
    out = run_dagger_collection(args.carla_host, args.carla_port, args.town, args.output_dir, args.steps)
    print(f"Saved DAgger shard to {out}")


if __name__ == "__main__":
    main()

"""Dataset registry & budget-aware Hugging Face shard downloader for existing 6-camera datasets."""

from __future__ import annotations

import argparse
import os
import tarfile
from dataclasses import dataclass
from pathlib import Path

import cv2


@dataclass(frozen=True)
class DatasetSpec:
    key: str
    kind: str
    hf_repo: str | None
    hf_depth_repo: str | None
    description: str
    has_depth: bool
    default_max_clips: int | None = None


DATASET_CATALOG: dict[str, DatasetSpec] = {
    "bench2drive_v004": DatasetSpec(
        key="bench2drive_v004",
        kind="bench2drive",
        hf_repo="rethinklab/Bench2Drive-V0.0.4",
        hf_depth_repo="rethinklab/Bench2Drive-V0.0.4-depth",
        description="1,100 uniform CARLA clips (44 scenarios x 25 routes), 6 RGB cams + lossless .npz depth",
        has_depth=True,
    ),
    "bench2drive_mini": DatasetSpec(
        key="bench2drive_mini",
        kind="bench2drive",
        hf_repo="rethinklab/Bench2Drive",
        hf_depth_repo=None,
        description="10-clip Bench2Drive Mini debug subset",
        has_depth=False,
        default_max_clips=10,
    ),
    "bench2drive_base": DatasetSpec(
        key="bench2drive_base",
        kind="bench2drive",
        hf_repo="rethinklab/Bench2Drive",
        hf_depth_repo=None,
        description="1,000-clip Bench2Drive Base subset (~400 GB)",
        has_depth=False,
        default_max_clips=1000,
    ),
    "nuscenes_v1": DatasetSpec(
        key="nuscenes_v1",
        kind="nuscenes",
        hf_repo=None,
        hf_depth_repo=None,
        description="Real-world 6-camera nuScenes dataset (requires user-downloaded nuScenes root)",
        has_depth=False,
    ),
    "synthetic": DatasetSpec(
        key="synthetic",
        kind="synthetic",
        hf_repo=None,
        hf_depth_repo=None,
        description="Zero-download procedural 6-camera + analytical depth generator",
        has_depth=True,
    ),
}

# Safety-critical Bench2Drive scenarios ordered round-robin across TL, Pedestrians, and Obstacles
SCENARIO_BUCKETS: list[tuple[str, ...]] = [
    # Traffic Lights
    (
        "SignalizedJunctionLeftTurn",
        "SignalizedJunctionRightTurn",
        "OppositeVehicleRunningRedLight",
        "VanillaSignalizedTurnEncounterGreenLight",
        "VanillaSignalizedTurnEncounterRedLight",
    ),
    # Pedestrians & Vulnerable Road Users
    (
        "PedestrianCrossing",
        "VehicleTurningRoutePedestrian",
        "DynamicObjectCrossing",
        "CrossingBicycleFlow",
        "VehicleTurningRoute",
    ),
    # Obstacles & Interactive Traffic
    (
        "ParkedObstacle",
        "ParkedObstacleTwoWays",
        "Accident",
        "AccidentTwoWays",
        "ConstructionObstacle",
        "ConstructionObstacleTwoWays",
        "HazardAtSideLane",
        "HardBreakRoute",
    ),
]


def _select_balanced_files(
    repo_files: list[str],
    limit: int | None,
    existing_clip_names: set[str] | None = None,
) -> list[str]:
    """Round-robin stratified selection across Traffic Light, Pedestrian, and Obstacle scenarios."""
    existing = existing_clip_names or set()
    # Skip clips already extracted on disk so incremental downloads always add fresh scenarios
    candidates = [f for f in repo_files if f.removesuffix(".tar.gz") not in existing]
    if limit is None or len(candidates) <= limit:
        return candidates

    from collections import defaultdict

    by_scen: dict[str, list[str]] = defaultdict(list)
    for f in candidates:
        by_scen[f.split("_")[0]].append(f)

    # Interleave safety-critical scenario groups round-robin first
    priority_groups: list[list[str]] = []
    used_scens: set[str] = set()
    for bucket in SCENARIO_BUCKETS:
        for s_name in bucket:
            if by_scen.get(s_name):
                priority_groups.append(by_scen[s_name])
                used_scens.add(s_name)

    other_groups = [lst for s, lst in sorted(by_scen.items()) if s not in used_scens and lst]
    all_queues = priority_groups + other_groups

    selected: list[str] = []
    idx = 0
    while len(selected) < limit and any(all_queues):
        q = all_queues[idx % len(all_queues)]
        if q:
            selected.append(q.pop(0))
        else:
            all_queues.pop(idx % len(all_queues))
            continue
        idx += 1
    return selected


def get_dataset_spec(key: str) -> DatasetSpec:
    if key not in DATASET_CATALOG:
        raise KeyError(f"Unknown dataset '{key}'. Available: {list(DATASET_CATALOG)}")
    return DATASET_CATALOG[key]


def _extract_tar(tar_path: Path, target_dir: Path) -> list[Path]:
    target_dir.mkdir(parents=True, exist_ok=True)
    extracted_dirs: set[Path] = set()
    with tarfile.open(tar_path, "r:*") as tf:
        for member in tf.getmembers():
            dest = (target_dir / member.name).resolve()
            if not str(dest).startswith(str(target_dir.resolve())):
                raise RuntimeError(f"Unsafe tar member path: {member.name}")
            top = member.name.split("/")[0]
            if top:
                extracted_dirs.add(target_dir / top)
        tf.extractall(target_dir)
    return sorted(p for p in extracted_dirs if p.is_dir())


def _downscale_and_prune_clip(
    clip_dir: Path,
    target_hw: tuple[int, int],
    front_hw: tuple[int, int] = (576, 1024),
) -> None:
    """Keep only 6 RGB cameras (front at 1024x576 for TL/Signs, 5 surround at 512x288) + anno/."""
    import shutil

    for heavy_dir in ("lidar", "lidar_seg", "occ", "radar", "bev", "expert_assessment"):
        p = clip_dir / heavy_dir
        if p.is_dir():
            shutil.rmtree(p, ignore_errors=True)

    cam_root = clip_dir / "camera"
    if cam_root.is_dir():
        for sub in cam_root.iterdir():
            if sub.is_dir() and (
                not sub.name.startswith("rgb_") or sub.name == "rgb_top_down"
            ):
                shutil.rmtree(sub, ignore_errors=True)

    from concurrent.futures import ThreadPoolExecutor

    h_sur, w_sur = target_hw
    h_fr, w_fr = front_hw

    def _resize_one(img_path: Path) -> None:
        is_front = img_path.parent.name in ("rgb_front", "FRONT")
        th, tw = (h_fr, w_fr) if is_front else (h_sur, w_sur)
        img = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        if img is not None and (img.shape[0], img.shape[1]) != (th, tw):
            resized = cv2.resize(img, (tw, th), interpolation=cv2.INTER_AREA)
            cv2.imwrite(str(img_path), resized, [int(cv2.IMWRITE_JPEG_QUALITY), 92])

    img_paths = list(clip_dir.rglob("*.jpg"))
    if img_paths:
        with ThreadPoolExecutor(max_workers=8) as pool:
            list(pool.map(_resize_one, img_paths))


def download_bench2drive_shards(
    dataset_key: str = "bench2drive_v004",
    output_dir: str | Path = "./data/bench2drive",
    max_clips: int | None = None,
    include_depth: bool = False,
    towns: list[str] | None = None,
    exclude_towns: list[str] | None = None,
    extract: bool = True,
    scenario_balanced: bool = True,
    resize_hw: tuple[int, int] | None = (288, 512),
    delete_archives: bool = True,
) -> list[Path]:
    """Download Bench2Drive shards selectively from Hugging Face Hub for low-cost cloud runs."""
    spec = get_dataset_spec(dataset_key)
    if spec.hf_repo is None:
        raise ValueError(f"Dataset '{dataset_key}' does not use Hugging Face Hub downloads.")

    os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")
    from huggingface_hub import HfApi, hf_hub_download

    out_root = Path(output_dir)
    archives_dir = out_root / "archives"
    extracted_dir = out_root / "clips"
    archives_dir.mkdir(parents=True, exist_ok=True)
    extracted_dir.mkdir(parents=True, exist_ok=True)

    api = HfApi()
    tree_items = [
        x for x in api.list_repo_tree(spec.hf_repo, repo_type="dataset")
        if getattr(x, "path", "").endswith(".tar.gz")
    ]
    # Prefer compact clips (<350MB) first within each scenario bucket for fast cloud pulls
    tree_items.sort(key=lambda x: getattr(x, "size", 0))
    repo_files = [x.path for x in tree_items]

    if towns:
        town_tokens = tuple(f"_{t}_" for t in towns)
        repo_files = [f for f in repo_files if any(tok in f for tok in town_tokens)]
    if exclude_towns:
        excl_tokens = tuple(f"_{t}_" for t in exclude_towns)
        repo_files = [f for f in repo_files if not any(tok in f for tok in excl_tokens)]

    existing_names = {p.name for p in extracted_dir.iterdir() if p.is_dir()}
    limit = max_clips if max_clips is not None else spec.default_max_clips
    if scenario_balanced:
        repo_files = _select_balanced_files(repo_files, limit, existing_clip_names=existing_names)
    else:
        repo_files = [f for f in repo_files if f.removesuffix(".tar.gz") not in existing_names]
        if limit is not None:
            repo_files = repo_files[:limit]

    depth_files: set[str] = set()
    if include_depth and spec.hf_depth_repo:
        depth_files = set(api.list_repo_files(spec.hf_depth_repo, repo_type="dataset"))

    import shutil
    import tempfile

    downloaded_paths: list[Path] = []
    for idx, rel_file in enumerate(repo_files):
        local_tar = Path(
            hf_hub_download(
                repo_id=spec.hf_repo,
                filename=rel_file,
                repo_type="dataset",
                local_dir=str(archives_dir),
            )
        )
        downloaded_paths.append(local_tar)
        if extract:
            with tempfile.TemporaryDirectory(prefix="b2d_stage_") as tmp_stage:
                stage_path = Path(tmp_stage)
                dirs = _extract_tar(local_tar, stage_path)
                if resize_hw is not None:
                    for d in dirs:
                        _downscale_and_prune_clip(d, resize_hw)
                for d in dirs:
                    dest = extracted_dir / d.name
                    if dest.exists():
                        shutil.rmtree(dest, ignore_errors=True)
                    shutil.move(str(d), str(dest))
            if delete_archives and local_tar.is_file():
                local_tar.unlink()
        print(f"[{idx + 1}/{len(repo_files)}] Prepared {rel_file}", flush=True)

        if include_depth and spec.hf_depth_repo and rel_file in depth_files:
            depth_tar = Path(
                hf_hub_download(
                    repo_id=spec.hf_depth_repo,
                    filename=rel_file,
                    repo_type="dataset",
                    local_dir=str(archives_dir / "depth"),
                )
            )
            if extract:
                _extract_tar(depth_tar, extracted_dir)
                if delete_archives and depth_tar.is_file():
                    depth_tar.unlink()

    return downloaded_paths


def main() -> None:
    parser = argparse.ArgumentParser(description="Download existing Bench2Drive shards from Hugging Face.")
    parser.add_argument("--dataset", default="bench2drive_v004", choices=list(DATASET_CATALOG))
    parser.add_argument("--output-dir", default="./data/bench2drive")
    parser.add_argument("--max-clips", type=int, default=60)
    parser.add_argument("--include-depth", action="store_true")
    parser.add_argument("--no-resize", action="store_true")
    parser.add_argument("--towns", nargs="*", default=None)
    args = parser.parse_args()
    paths = download_bench2drive_shards(
        dataset_key=args.dataset,
        output_dir=args.output_dir,
        max_clips=args.max_clips,
        include_depth=args.include_depth,
        towns=args.towns,
        resize_hw=None if args.no_resize else (288, 512),
    )
    print(f"Prepared {len(paths)} clips in {args.output_dir}")


if __name__ == "__main__":
    main()

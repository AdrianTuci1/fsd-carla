"""Modal.com serverless cloud pipeline ($20-budget optimized for Vector Space + Reality View)."""

from __future__ import annotations

import os

import modal

app = modal.App("fsd-carla-training")

data_vol = modal.Volume.from_name("fsd-carla-data", create_if_missing=True)
ckpt_vol = modal.Volume.from_name("fsd-carla-checkpoints", create_if_missing=True)
wandb_secret = modal.Secret.from_name("wandb-secret")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git", "libgl1", "libglib2.0-0", "ffmpeg")
    .pip_install(
        "torch==2.4.1",
        "torchvision==0.19.1",
        "numpy>=1.26.0",
        "pyyaml>=6.0.1",
        "pillow>=10.0.0",
        "opencv-python-headless>=4.9.0",
        "einops>=0.7.0",
        "timm>=1.0.7",
        "diffusers>=0.31.0",
        "accelerate>=0.34.0",
        "huggingface_hub>=0.25.0",
        "hf_transfer>=0.1.8",
        "wandb>=0.18.0",
        "tqdm>=4.66.0",
    )
    .env({"HF_HUB_ENABLE_HF_TRANSFER": "1", "PYTHONPATH": "/root/project", "PYTHONUNBUFFERED": "1"})
    .add_local_dir(".", remote_path="/root/project", ignore=[".git", ".venv", "__pycache__", "data", "checkpoints"])
)


@app.function(image=image, timeout=60 * 10, cpu=2, memory=4096)
def inspect_bench2drive_sample(subset: str = "bench2drive_v004") -> dict:
    """List repo files and inspect 1 single extracted Bench2Drive clip's exact directory & JSON schema."""
    import gzip
    import json
    import sys
    import tarfile
    from pathlib import Path
    from huggingface_hub import HfApi, hf_hub_download

    sys.path.insert(0, "/root/project")
    from data_pipeline.registry import get_dataset_spec

    spec = get_dataset_spec(subset)
    api = HfApi()
    tree_items = [x for x in api.list_repo_tree(spec.hf_repo, repo_type="dataset") if getattr(x, "path", "").endswith(".tar.gz")]
    tree_items.sort(key=lambda x: getattr(x, "size", 0))
    all_files = [x.path for x in tree_items]
    sizes_mb = [round(getattr(x, "size", 0) / 1e6, 1) for x in tree_items]
    print(f"[{spec.hf_repo}] total tar.gz files: {len(all_files)}, smallest 10 MB: {sizes_mb[:10]}, median MB: {sizes_mb[len(sizes_mb)//2]}")
    town05 = [f for f in all_files if "_Town05_" in f]
    print(f"Town05 files count: {len(town05)}, sample: {town05[:5]}")

    # Pick smallest clip that has RedLight / Signalized / Pedestrian if available, else smallest clip
    sample_file = next((f for f in all_files if any(k in f for k in ("RedLight", "Signalized", "Pedestrian"))), all_files[0])
    print("Inspecting:", sample_file)
    tmp_dir = Path("/tmp/inspect_b2d")
    tmp_dir.mkdir(parents=True, exist_ok=True)
    tar_path = hf_hub_download(repo_id=spec.hf_repo, filename=sample_file, repo_type="dataset", local_dir=str(tmp_dir))

    ext_dir = tmp_dir / "extracted"
    ext_dir.mkdir(parents=True, exist_ok=True)
    with tarfile.open(tar_path, "r:*") as tf:
        tf.extractall(ext_dir)

    dirs_only = sorted(str(p.relative_to(ext_dir)) for p in ext_dir.rglob("*") if p.is_dir())
    print("Extracted directories:", dirs_only)
    sample_imgs = sorted(str(p.relative_to(ext_dir)) for p in ext_dir.rglob("*.jpg"))[:12]
    print("Sample jpgs:", sample_imgs)

    anno_sample = {}
    json_gz = sorted(ext_dir.rglob("*.json.gz"))
    json_plain = sorted(ext_dir.rglob("*.json"))
    if json_gz:
        with gzip.open(json_gz[0], "rt", encoding="utf-8") as f:
            anno_sample = json.load(f)
    elif json_plain:
        with open(json_plain[0], "r", encoding="utf-8") as f:
            raw = json.load(f)
            anno_sample = raw[0] if isinstance(raw, list) else raw

    print("Anno top-level keys:", list(anno_sample.keys()) if isinstance(anno_sample, dict) else type(anno_sample))
    if isinstance(anno_sample, dict):
        for k in ("x", "y", "theta", "speed", "desired_speed", "should_brake", "x_target", "y_target", "x_command_near", "y_command_near"):
            if k in anno_sample:
                print(f"  {k}: {anno_sample[k]}")
        bboxes = anno_sample.get("bounding_boxes", anno_sample.get("boxes", []))
        classes = sorted({str(b.get("class")) for b in bboxes})
        print(f"  bounding_boxes count: {len(bboxes)}, unique classes: {classes}")
        for cls_name in classes:
            ex = next(b for b in bboxes if str(b.get("class")) == cls_name)
            print(f"  example[{cls_name}]:", {k: ex.get(k) for k in ("class", "base_type", "type_id", "state", "distance", "location", "extent", "speed", "light_state") if k in ex})
    return {"total_files": len(all_files), "sample_file": sample_file, "dirs": dirs_only}


@app.function(
    image=image,
    volumes={"/data": data_vol},
    timeout=60 * 60 * 2,
    cpu=4,
    memory=16384,
)
def download_bench2drive(
    subset: str = "bench2drive_v004",
    max_clips: int = 45,
    include_depth: bool = False,
) -> int:
    """Download scenario-balanced Bench2Drive clips (including Town05 holdout) resized to 512x288."""
    import sys

    sys.path.insert(0, "/root/project")
    from data_pipeline.registry import download_bench2drive_shards

    out_dir = f"/data/{subset}"
    n_val = max(4, max_clips // 6)
    n_train = max(1, max_clips - n_val)

    p_train = download_bench2drive_shards(
        dataset_key=subset,
        output_dir=out_dir,
        max_clips=n_train,
        include_depth=include_depth,
        exclude_towns=["Town05"],
        extract=True,
        scenario_balanced=True,
        resize_hw=(288, 512),
        delete_archives=True,
    )
    p_val = download_bench2drive_shards(
        dataset_key=subset,
        output_dir=out_dir,
        max_clips=n_val,
        include_depth=include_depth,
        towns=["Town05"],
        extract=True,
        scenario_balanced=True,
        resize_hw=(288, 512),
        delete_archives=True,
    )
    data_vol.commit()
    total = len(p_train) + len(p_val)
    print(f"Prepared {total} clips ({len(p_train)} train-pool + {len(p_val)} Town05) in {out_dir}")
    return total


@app.function(
    image=image,
    volumes={"/data": data_vol},
    timeout=60 * 30,
    cpu=4,
    memory=8192,
)
def pack_clips_to_tar(subset: str = "bench2drive_v004") -> int:
    """Pack extracted clips on Modal Volume into 1 uncompressed .tar per clip for ~5s NVMe staging."""
    import tarfile
    import time
    from concurrent.futures import ThreadPoolExecutor
    from pathlib import Path

    clips_dir = Path(f"/data/{subset}/clips")
    packed_dir = Path(f"/data/{subset}/packed")
    packed_dir.mkdir(parents=True, exist_ok=True)
    clip_dirs = sorted(p for p in clips_dir.iterdir() if p.is_dir())

    def _pack_one(cdir: Path) -> str:
        out_tar = packed_dir / f"{cdir.name}.tar"
        if out_tar.is_file() and out_tar.stat().st_size > 1024:
            return f"skip:{cdir.name}"
        tmp_tar = packed_dir / f".{cdir.name}.tar.tmp"
        with tarfile.open(tmp_tar, "w") as tf:
            tf.add(cdir, arcname=cdir.name)
        tmp_tar.rename(out_tar)
        return f"packed:{cdir.name}"

    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=8) as pool:
        res = list(pool.map(_pack_one, clip_dirs))
    data_vol.commit()
    print(f"Packed {len(res)} clips into {packed_dir} in {time.perf_counter() - t0:.1f}s", flush=True)
    return len(res)


@app.function(
    image=image,
    volumes={"/data": data_vol},
    timeout=60 * 45,
    cpu=16,
    memory=32768,
)
def upgrade_front_cam_highres(
    subset: str = "bench2drive_v004",
    front_w: int = 1024,
    front_h: int = 576,
) -> int:
    """Upgrade rgb_front to 1024x576 inside /packed_v2/*.tar without re-downloading full dataset."""
    import shutil
    import sys
    import tarfile
    import time
    from concurrent.futures import ThreadPoolExecutor
    from pathlib import Path
    import cv2
    from huggingface_hub import HfApi, hf_hub_download

    sys.path.insert(0, "/root/project")
    from data_pipeline.registry import get_dataset_spec

    spec = get_dataset_spec(subset)
    packed_v1 = Path(f"/data/{subset}/packed")
    packed_v2 = Path(f"/data/{subset}/packed_v2")
    packed_v2.mkdir(parents=True, exist_ok=True)
    src_tars = sorted(packed_v1.glob("*.tar"))

    api = HfApi()
    remote_map = {
        Path(x.path).name.removesuffix(".tar.gz"): x.path
        for x in api.list_repo_tree(spec.hf_repo, repo_type="dataset")
        if getattr(x, "path", "").endswith(".tar.gz")
    }

    def _upgrade_one(tp: Path) -> str:
        stem = tp.stem
        out_tar = packed_v2 / tp.name
        if out_tar.is_file() and out_tar.stat().st_size > 1024:
            return f"skip:{stem}"
        remote_rel = remote_map.get(stem)
        if not remote_rel:
            shutil.copy2(tp, out_tar)
            return f"copied:{stem}"

        up_dir = Path(f"/tmp/up_{stem}")
        dl_dir = Path(f"/tmp/dl_{stem}")
        shutil.rmtree(up_dir, ignore_errors=True)
        shutil.rmtree(dl_dir, ignore_errors=True)
        try:
            with tarfile.open(tp, "r") as tf:
                tf.extractall(up_dir)
            dl_dir.mkdir(parents=True, exist_ok=True)
            gz_path = hf_hub_download(
                repo_id=spec.hf_repo, repo_type="dataset", filename=remote_rel, local_dir=str(dl_dir)
            )
            hr_dir = up_dir / stem / "camera" / "rgb_front"
            if hr_dir.is_dir():
                shutil.rmtree(hr_dir)
            with tarfile.open(gz_path, "r:gz") as tf:
                front_members = [m for m in tf.getmembers() if "/camera/rgb_front/" in m.name and m.isfile()]
                tf.extractall(up_dir, members=front_members)

            for jp in sorted((up_dir / stem / "camera" / "rgb_front").glob("*.jpg")):
                img = cv2.imread(str(jp), cv2.IMREAD_COLOR)
                if img is not None and (img.shape[0], img.shape[1]) != (front_h, front_w):
                    res = cv2.resize(img, (front_w, front_h), interpolation=cv2.INTER_AREA)
                    cv2.imwrite(str(jp), res, [int(cv2.IMWRITE_JPEG_QUALITY), 92])

            tmp_tar = packed_v2 / f".{tp.name}.tmp"
            with tarfile.open(tmp_tar, "w") as tf:
                tf.add(up_dir / stem, arcname=stem)
            tmp_tar.rename(out_tar)
            return f"upgraded:{stem}"
        finally:
            shutil.rmtree(up_dir, ignore_errors=True)
            shutil.rmtree(dl_dir, ignore_errors=True)

    t0 = time.perf_counter()
    done_results = []
    # Process in chunks of 16 clips and commit volume incrementally
    for idx in range(0, len(src_tars), 16):
        chunk = src_tars[idx : idx + 16]
        with ThreadPoolExecutor(max_workers=6) as pool:
            chunk_res = list(pool.map(_upgrade_one, chunk))
        done_results.extend(chunk_res)
        data_vol.commit()
        print(f"[Upgrade] {len(done_results)}/{len(src_tars)} clips ready ({time.perf_counter() - t0:.1f}s)", flush=True)
    return len(done_results)


@app.function(
    image=image,
    gpu="L40S",
    cpu=12,
    memory=49152,
    secrets=[wandb_secret],
    volumes={"/data": data_vol, "/checkpoints": ckpt_vol},
    timeout=60 * 60 * 4,
)
def train_policy(
    dataset: str = "bench2drive_v004",
    epochs: int = 12,
    batch_size: int = 16,
    max_clips: int | None = None,
    wandb_project: str | None = "fsd-carla",
) -> str:
    """Train Perception V2 (256x256 BEV + Z=8 Voxels + Front 1024x576 TL/Signs + Policy) on L40S."""
    import argparse
    import sys
    import tarfile
    import time
    from concurrent.futures import ThreadPoolExecutor
    from pathlib import Path

    sys.path.insert(0, "/root/project")
    os.chdir("/root/project")
    from training.train_policy import train

    data_dir = None
    if dataset != "synthetic":
        packed_v2 = Path(f"/data/{dataset}/packed_v2")
        packed_v1 = Path(f"/data/{dataset}/packed")
        tars = sorted(packed_v2.glob("*.tar")) if packed_v2.is_dir() else []
        if not tars and packed_v1.is_dir():
            tars = sorted(packed_v1.glob("*.tar"))
        if tars:
            local_clips = Path("/tmp/clips")
            local_clips.mkdir(parents=True, exist_ok=True)
            t0 = time.perf_counter()

            def _extract_one(tp: Path) -> None:
                with tarfile.open(tp, "r") as tf:
                    tf.extractall(local_clips)

            with ThreadPoolExecutor(max_workers=12) as pool:
                list(pool.map(_extract_one, tars))
            print(f"[Stage] Extracted {len(tars)} packed tars ({tars[0].parent.name}) to NVMe /tmp/clips in {time.perf_counter() - t0:.1f}s", flush=True)
            data_dir = str(local_clips)
        else:
            data_dir = f"/data/{dataset}/clips"

    args = argparse.Namespace(
        config="configs/train_policy.yaml",
        dataset=dataset,
        data_dir=data_dir,
        output_dir="/checkpoints/policy",
        epochs=epochs,
        batch_size=batch_size,
        max_clips=max_clips,
        no_pretrained=False,
        wandb_project=wandb_project,
    )
    ckpt = train(args, on_epoch_end=lambda _ep, _m: ckpt_vol.commit())
    ckpt_vol.commit()
    return str(ckpt)


@app.function(
    image=image,
    gpu="L4",
    cpu=8,
    memory=24576,
    secrets=[wandb_secret],
    volumes={"/data": data_vol, "/checkpoints": ckpt_vol},
    timeout=60 * 30,
)
def audit_vector_space(
    dataset: str = "bench2drive_v004",
    policy_ckpt: str = "/checkpoints/policy/policy_best.pt",
    max_clips: int = 20,
) -> dict:
    """Run XAI + Camera Ablation Audit + L4 FP16 FPS Benchmark on held-out Town05 + Safety Val Clips."""
    import sys
    import tarfile
    from concurrent.futures import ThreadPoolExecutor
    from pathlib import Path

    sys.path.insert(0, "/root/project")
    os.chdir("/root/project")
    from data_pipeline.adapters.bench2drive import _EXTRA_VAL_CLIPS
    from eval.explainability_audit import run_vector_space_audit

    data_dir = None
    if dataset != "synthetic":
        packed_v2 = Path(f"/data/{dataset}/packed_v2")
        packed_v1 = Path(f"/data/{dataset}/packed")
        tars = sorted(packed_v2.glob("*.tar")) if packed_v2.is_dir() else []
        if not tars and packed_v1.is_dir():
            tars = sorted(packed_v1.glob("*.tar"))
        if tars:
            local_clips = Path("/tmp/clips")
            local_clips.mkdir(parents=True, exist_ok=True)
            val_tars = [
                t for t in tars
                if "_Town05_" in t.name or any(k in t.name for k in _EXTRA_VAL_CLIPS)
            ] or tars[-max_clips:]
            with ThreadPoolExecutor(max_workers=8) as pool:
                list(pool.map(lambda tp: tarfile.open(tp, "r").extractall(local_clips), val_tars[:max_clips]))
            data_dir = str(local_clips)
        else:
            data_dir = f"/data/{dataset}/clips"

    report = run_vector_space_audit(
        policy_ckpt=policy_ckpt,
        dataset=dataset,
        data_dir=data_dir,
        max_clips=max_clips,
        output_dir="/checkpoints/audit",
    )
    ckpt_vol.commit()
    return report


@app.function(
    image=image,
    gpu="A10G",
    volumes={"/data": data_vol},
    timeout=60 * 60 * 4,
)
def precompute_latents(
    dataset: str = "bench2drive_v004",
    max_clips: int | None = None,
) -> int:
    """Precompute frozen Causal VAE latents + pseudo-orbital views into Modal Volume."""
    import sys

    sys.path.insert(0, "/root/project")
    os.chdir("/root/project")
    from data_pipeline.precompute_latents import precompute_shards

    data_dir = f"/data/{dataset}/clips" if dataset != "synthetic" else None
    out_dir = f"/data/precomputed/{dataset}"
    shards = precompute_shards(
        dataset_kind=dataset,
        data_dir=data_dir,
        output_dir=out_dir,
        max_clips=max_clips,
    )
    data_vol.commit()
    return len(shards)


@app.function(
    image=image,
    gpu="H100",
    secrets=[wandb_secret],
    volumes={"/data": data_vol, "/checkpoints": ckpt_vol},
    timeout=60 * 60 * 12,
)
def train_reality_view(
    stage: str = "flow",
    dataset: str = "bench2drive_v004",
    epochs: int = 30,
    batch_size: int = 4,
    teacher_ckpt: str | None = None,
    latents_dir: str | None = None,
) -> str:
    """Train or distill Module 3 (Reality View Spatio-Temporal DiT) on H100."""
    import argparse
    import sys

    sys.path.insert(0, "/root/project")
    os.chdir("/root/project")
    from training.train_reality_view import train_reality_view as run_rv

    data_dir = f"/data/{dataset}/clips" if dataset != "synthetic" else None
    args = argparse.Namespace(
        config="configs/train_diffusion.yaml",
        policy_config="configs/train_policy.yaml",
        stage=stage,
        teacher_ckpt=teacher_ckpt,
        latents_dir=latents_dir,
        dataset=dataset,
        data_dir=data_dir,
        output_dir="/checkpoints/reality_view",
        preset=None,
        vae_backend=None,
        backbone=None,
        epochs=epochs,
        batch_size=batch_size,
        max_clips=None,
    )
    ckpt = run_rv(args)
    ckpt_vol.commit()
    return str(ckpt)


@app.function(
    image=image,
    gpu="L4",
    cpu=8,
    memory=24576,
    volumes={"/data": data_vol, "/checkpoints": ckpt_vol},
    timeout=60 * 25,
)
def render_demo_and_res_check(
    subset: str = "bench2drive_v004",
    policy_ckpt: str = "/checkpoints/policy/policy_best.pt",
) -> dict:
    """Render 60s 1080p HD BEV+Decision demo video, keyframes, and native front-cam resolution check."""
    import json
    import shutil
    import sys
    import tarfile
    from concurrent.futures import ThreadPoolExecutor
    from pathlib import Path
    from huggingface_hub import HfApi, hf_hub_download

    sys.path.insert(0, "/root/project")
    os.chdir("/root/project")
    from data_pipeline.registry import get_dataset_spec
    from eval.render_decision_video import check_native_front_resolution, generate_demo_video

    packed_v2 = Path(f"/data/{subset}/packed_v2")
    packed_v1 = Path(f"/data/{subset}/packed")
    all_tars = sorted(packed_v2.glob("*.tar")) if packed_v2.is_dir() else []
    if not all_tars and packed_v1.is_dir():
        all_tars = sorted(packed_v1.glob("*.tar"))
    chosen_tars: list[Path] = []
    for kw_pair in (
        ("Town05", "RedLight"),
        ("Town05", "LeftTurn"),
        ("PedestrianCrossing", "Route3830"),
        ("ConstructionObstacle", ""),
        ("Town05", "Stopsign"),
        ("ParkedObstacle", ""),
    ):
        cand = next((t for t in all_tars if kw_pair[0] in t.name and kw_pair[1] in t.name and t not in chosen_tars), None)
        if cand is not None:
            chosen_tars.append(cand)
    if len(chosen_tars) < 5:
        for t in all_tars:
            if t not in chosen_tars:
                chosen_tars.append(t)
            if len(chosen_tars) >= 6:
                break

    demo_clips_dir = Path("/tmp/demo_clips")
    if demo_clips_dir.exists():
        shutil.rmtree(demo_clips_dir)
    demo_clips_dir.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=6) as pool:
        list(pool.map(lambda tp: tarfile.open(tp, "r").extractall(demo_clips_dir), chosen_tars))

    summary = generate_demo_video(
        data_dir=demo_clips_dir,
        policy_ckpt=policy_ckpt,
        config_path="configs/train_policy.yaml",
        output_dir="/checkpoints/demo",
        fps=10,
        target_frames=600,
    )

    # Raw HuggingFace Front-Cam Native Resolution Audit (not stored in volume)
    spec = get_dataset_spec(subset)
    api = HfApi()
    tree_items = [
        x for x in api.list_repo_tree(spec.hf_repo, repo_type="dataset")
        if getattr(x, "path", "").endswith(".tar.gz")
    ]
    tree_items.sort(key=lambda x: getattr(x, "size", 0))
    raw_file = next(
        (x.path for x in tree_items if "RedLight" in x.path and "Town05" in x.path),
        next((x.path for x in tree_items if "RedLight" in x.path), tree_items[0].path),
    )
    raw_tmp = Path("/tmp/raw_hf")
    raw_tmp.mkdir(parents=True, exist_ok=True)
    local_tar_gz = hf_hub_download(repo_id=spec.hf_repo, repo_type="dataset", filename=raw_file, local_dir=str(raw_tmp))
    res_check = check_native_front_resolution(local_tar_gz, "/checkpoints/demo/front_cam_resolution_check.png")
    shutil.rmtree(raw_tmp, ignore_errors=True)

    summary["front_cam_resolution_check"] = res_check
    summary["raw_hf_clip"] = raw_file
    with open("/checkpoints/demo/demo_summary.json", "w", encoding="utf-8") as fp:
        json.dump(summary, fp, indent=2)
    ckpt_vol.commit()
    print("DEMO SUMMARY:", summary, flush=True)
    return summary


@app.function(
    image=image,
    cpu=4,
    memory=4096,
    volumes={"/checkpoints": ckpt_vol},
    timeout=60 * 5,
)
def compress_demo_video(crf: int = 28, width: int = 1280, height: int = 720) -> dict:
    """Compress the 1080p 60s cockpit demo video into a lightweight repo-ready 720p H.264 MP4 + poster."""
    import subprocess
    from pathlib import Path
    import cv2

    in_mp4 = Path("/checkpoints/demo/fsd_decision_demo_60s.mp4")
    out_mp4 = Path("/checkpoints/demo/fsd_decision_demo_720p.mp4")
    poster_out = Path("/checkpoints/demo/fsd_decision_demo_poster.png")

    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-i",
            str(in_mp4),
            "-vf",
            f"scale={width}:{height}",
            "-c:v",
            "libx264",
            "-preset",
            "slow",
            "-crf",
            str(crf),
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(out_mp4),
        ],
        check=True,
    )

    poster_src = Path("/checkpoints/demo/keyframe_02_left_turn.png")
    if not poster_src.is_file():
        poster_src = Path("/checkpoints/demo/keyframe_03_pedestrian.png")
    if poster_src.is_file():
        img = cv2.imread(str(poster_src), cv2.IMREAD_COLOR)
        resized = cv2.resize(img, (width, height), interpolation=cv2.INTER_AREA)
        cv2.imwrite(str(poster_out), resized)

    ckpt_vol.commit()
    size_mb = round(out_mp4.stat().st_size / (1024 * 1024), 2)
    poster_kb = round(poster_out.stat().st_size / 1024, 1) if poster_out.is_file() else 0.0
    res = {"compressed_mp4": str(out_mp4), "size_mb": size_mb, "poster_kb": poster_kb}
    print("COMPRESSED:", res, flush=True)
    return res

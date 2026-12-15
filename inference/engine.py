"""Optimized FP16 / torch.compile Inference Engine combining Modules 1, 2, 3, 4 & live XAI."""

from __future__ import annotations

import os
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
import yaml

from data_pipeline.bev_targets import rasterize_nav_map
from data_pipeline.orbital_synthesizer import PseudoOrbitalSynthesizer
from models.common.geometry import SIGN_LABELS, CameraCalibration, compute_static_camera_rays, load_sensor_rig, relative_pose_se3
from models.common.overlay_renderer import OverlayRenderer
from models.common.uve_backbone import MultiCamBackbone
from models.driving_policy.v1 import DecisionPolicy, PurePursuitPID, SafetyShield, VectorSpaceEncoder, expand_legacy_bev_state_dict
from models.driving_policy.v5_vla import (
    NAV_VOCAB,
    SIGN_LABELS as V5_SIGN_LABELS,
    TL_LABELS as V5_TL_LABELS,
    DualSystemVLAPolicy,
    V5SceneGroundingHead,
)
from models.reality_view import FrozenCausalVAE, RealityViewDiT, SanaSelfForcingRealityView

_TL_STATES = ("NONE", "GREEN", "YELLOW", "RED")


class AutonomousDrivingEngine:
    """End-to-end 24+ FPS closed-loop driver + semantic Vector Space XAI + 8-frame Reality View 360."""

    def __init__(
        self,
        policy_cfg_path: str | Path = "configs/train_policy.yaml",
        diffusion_cfg_path: str | Path = "configs/train_diffusion.yaml",
        policy_ckpt: str | Path | None = None,
        vla_v2_ckpt: str | Path | None = None,
        vla_v5_ckpt: str | Path | None = None,
        sana_ckpt: str | Path | None = None,
        dit_ckpt: str | Path | None = None,
        use_tiny_stub: bool = False,
        device: str | None = None,
    ) -> None:
        with open(policy_cfg_path, "r", encoding="utf-8") as f:
            pol_cfg = yaml.safe_load(f)
        with open(diffusion_cfg_path, "r", encoding="utf-8") as f:
            diff_cfg = yaml.safe_load(f)

        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.use_bf16 = self.device.type == "cuda" and torch.cuda.is_bf16_supported()
        self.use_fp16 = self.device.type == "cuda" and not self.use_bf16
        self.amp_dtype = torch.bfloat16 if self.use_bf16 else (torch.float16 if self.use_fp16 else torch.float32)

        ckpt_state: dict[str, torch.Tensor] | None = None
        if policy_ckpt and Path(policy_ckpt).is_file():
            blob = torch.load(policy_ckpt, map_location=self.device, weights_only=True)
            if isinstance(blob, dict) and isinstance(blob.get("config"), dict):
                pol_cfg = blob["config"]
            ckpt_state = blob["model"] if isinstance(blob, dict) and "model" in blob else blob

        bb_cfg = pol_cfg["backbone"]
        vs_cfg = pol_cfg["vector_space"]
        dp_cfg = pol_cfg["decision_policy"]
        pid_cfg = pol_cfg["pid_controller"]

        bb_name = "tiny_stub" if (use_tiny_stub and policy_ckpt is None) else bb_cfg["name"]
        self.backbone = MultiCamBackbone(
            name=bb_name,
            out_dim=bb_cfg["out_dim"],
            pretrained=False,
            freeze_backbone=True,
            fpn_stride=int(bb_cfg.get("fpn_stride", 16)),
        ).to(self.device).eval()

        self.vector_space = VectorSpaceEncoder(
            num_queries=vs_cfg["num_queries"],
            d_model=vs_cfg["d_model"],
            n_layers=vs_cfg["n_layers"],
            n_heads=vs_cfg["n_heads"],
            temporal_frames=vs_cfg["temporal_frames"],
            bev_bounds=vs_cfg.get("bev_bounds"),
            bev_grid_size=vs_cfg.get("bev_grid_size", 128),
            bev_out_size=vs_cfg.get("bev_out_size", 256),
            voxel_z_bins=vs_cfg.get("voxel_z_bins", 8),
            in_feat_dim=vs_cfg.get("in_feat_dim", bb_cfg["out_dim"]),
            lift_channels=int(vs_cfg.get("lift_channels", 64)),
            use_depth_lifting=bool(vs_cfg.get("use_depth_lifting", False)),
        ).to(self.device).eval()

        self.policy = DecisionPolicy(
            d_model=dp_cfg["d_model"],
            n_layers=dp_cfg["n_layers"],
            n_heads=dp_cfg["n_heads"],
            dropout=0.0,
            num_route_points=dp_cfg["num_route_points"],
            num_waypoints=dp_cfg["num_waypoints"],
            mode=dp_cfg["mode"],
            flow_steps=dp_cfg.get("flow_steps", 4),
        ).to(self.device).eval()

        if ckpt_state is not None:
            self._load_prefixed(ckpt_state)

        self.pid = PurePursuitPID(**pid_cfg)
        self.safety_shield = SafetyShield()
        self.overlay = OverlayRenderer()
        self.pseudo_orbital = PseudoOrbitalSynthesizer(pixel_stride=2, splat_radius=1)

        self.dit: RealityViewDiT | None = None
        self.vae: FrozenCausalVAE | None = None
        self.has_trained_dit = False
        self.sana_rv: SanaSelfForcingRealityView | None = None
        self.has_trained_sana = False
        self._sana_kv_cache = None
        self._sana_last_latent: torch.Tensor | None = None
        self._last_uve_feats: torch.Tensor | None = None

        if sana_ckpt and Path(sana_ckpt).is_file():
            sana_blob = torch.load(sana_ckpt, map_location=self.device, weights_only=True)
            sana_cfg = sana_blob.get("config", {}) if isinstance(sana_blob, dict) else {}
            self.sana_rv = SanaSelfForcingRealityView(
                sana_model_id=str(sana_cfg.get("sana_model_id", "Efficient-Large-Model/Sana_Sprint_0.6B_1024px_diffusers")),
                uve_dim=int(sana_cfg.get("uve_dim", bb_cfg["out_dim"])),
                d_model=int(sana_cfg.get("d_model", 512)),
                depth=int(sana_cfg.get("depth", 8)),
                n_heads=int(sana_cfg.get("n_heads", 8)),
                chunk_frames=int(sana_cfg.get("chunk_frames", 6)),
                stub=bool(sana_cfg.get("stub", False)),
            ).to(self.device).eval()
            sana_sd = sana_blob["model"] if isinstance(sana_blob, dict) and "model" in sana_blob else sana_blob
            self.sana_rv.load_state_dict(sana_sd, strict=False)
            self.has_trained_sana = True
        elif dit_ckpt and Path(dit_ckpt).is_file():
            dit_cfg = diff_cfg["dit"]
            vae_cfg = diff_cfg["vae"]
            self.dit = RealityViewDiT(
                preset=dit_cfg["preset"],
                in_channels=dit_cfg["in_channels"],
                vector_space_dim=dit_cfg["vector_space_dim"],
                num_cameras=dit_cfg["num_cameras"],
                patch_size=tuple(dit_cfg["patch_size"]),
                latent_h=dit_cfg["latent_h"],
                latent_w=dit_cfg["latent_w"],
                chunk_frames=dit_cfg["chunk_frames"],
            ).to(self.device).eval()
            blob = torch.load(dit_ckpt, map_location=self.device, weights_only=True)
            self.dit.load_state_dict(blob["ema_model"] if "ema_model" in blob else blob["model"])
            self.vae = FrozenCausalVAE(
                backend=vae_cfg["backend"],
                model_id=vae_cfg["model_id"],
                subfolder=vae_cfg["subfolder"],
                latent_channels=vae_cfg["latent_channels"],
            ).to(self.device).eval()
            self.has_trained_dit = True

        if self.use_fp16:
            self.backbone.half()
            self.vector_space.half()
            self.policy.half()
            if self.dit is not None:
                self.dit.half()
        elif self.use_bf16 and self.dit is not None:
            self.dit.half()

        if os.getenv("ENABLE_TORCH_COMPILE", "0") == "1" and hasattr(torch, "compile") and self.device.type == "cuda":
            self.backbone = torch.compile(self.backbone, mode="reduce-overhead")
            self.policy = torch.compile(self.policy, mode="reduce-overhead")

        self._prev_pose: np.ndarray | None = None
        self._last_ego_pose: np.ndarray | None = None
        self._cached_rays: torch.Tensor | None = None
        self._last_latent: torch.Tensor | None = None
        self._last_depth_logits: torch.Tensor | None = None
        self._last_bev_sem_logits: torch.Tensor | None = None
        self._sana_frame_buf: list[np.ndarray] = []
        self.vla_v2: DualSystemVLAPolicy | None = None
        self._vla_step_idx: int = 0
        self._vla_rays: torch.Tensor | None = None

        active_vla_ckpt = vla_v5_ckpt or vla_v2_ckpt
        if active_vla_ckpt and Path(active_vla_ckpt).is_file():
            vla_blob = torch.load(active_vla_ckpt, map_location=self.device, weights_only=False)
            vla_sd = vla_blob["model"] if isinstance(vla_blob, dict) and "model" in vla_blob else vla_blob
            vla_cfg = (vla_blob.get("config") or {}).get("model", {}) if isinstance(vla_blob, dict) else {}
            if not vla_cfg:
                best_sib = Path(active_vla_ckpt).with_name("policy_vla_v5_best.pt")
                if best_sib.is_file():
                    sib_blob = torch.load(best_sib, map_location="cpu", weights_only=False)
                    vla_cfg = (sib_blob.get("config") or {}).get("model", {}) if isinstance(sib_blob, dict) else {}
            if not vla_cfg and isinstance(vla_sd, dict):
                inferred_bev = 32 if ("grounding.bev_queries" in vla_sd and vla_sd["grounding.bev_queries"].shape[1] >= 1024) else 16
                inferred_s2 = "compact" if ("system2.intent_queries" in vla_sd and vla_sd["system2.intent_queries"].shape[-1] == 384) else "vlm"
                vla_cfg = {
                    "system2_mode": inferred_s2,
                    "grounding_bev_grid": inferred_bev,
                    "grounding_pool_hw": [9, 16] if inferred_bev >= 32 else None,
                }
            self.vla_v2 = DualSystemVLAPolicy(
                backbone_name=str(vla_cfg.get("backbone_name", "convnext_tiny")),
                uve_dim=int(vla_cfg.get("uve_dim", 256)),
                vlm_model_id=str(vla_cfg.get("vlm_model_id", "Qwen/Qwen2.5-3B-Instruct")),
                expert_preset=str(vla_cfg.get("expert_preset", "prod_40m")),
                num_intent_tokens=int(vla_cfg.get("num_intent_tokens", 16)),
                num_waypoints=int(vla_cfg.get("num_waypoints", 16)),
                pretrained_backbone=False,
                stub_vlm=use_tiny_stub,
                pool_hw=tuple(vla_cfg.get("pool_hw", [4, 6])),  # type: ignore[arg-type]
                enable_scene_grounding=bool(vla_cfg.get("enable_scene_grounding", True)),
                system2_mode=str(vla_cfg.get("system2_mode", "vlm")),
                compact_dim=int(vla_cfg.get("compact_dim", 384)),
                compact_layers=int(vla_cfg.get("compact_layers", 8)),
                compact_heads=int(vla_cfg.get("compact_heads", 8)),
                grounding_bev_grid=int(vla_cfg.get("grounding_bev_grid", 16)),
                grounding_pool_hw=(
                    tuple(vla_cfg["grounding_pool_hw"])  # type: ignore[arg-type]
                    if vla_cfg.get("grounding_pool_hw")
                    else None
                ),
                fpn_stride=int(vla_cfg.get("fpn_stride", 16)),
                enable_lss=bool(vla_cfg.get("enable_lss", False)),
            ).to(self.device).eval()
            self.vla_v2.load_state_dict(vla_sd, strict=False)

    def _load_prefixed(self, state: dict[str, torch.Tensor]) -> None:
        bb_s = {k.removeprefix("backbone."): v for k, v in state.items() if k.startswith("backbone.")}
        vs_s = {k.removeprefix("vector_space."): v for k, v in state.items() if k.startswith("vector_space.")}
        dp_s = {k.removeprefix("policy."): v for k, v in state.items() if k.startswith("policy.")}
        if bb_s:
            self.backbone.load_state_dict(bb_s, strict=False)
        if vs_s:
            vs_s = expand_legacy_bev_state_dict(vs_s)
            self.vector_space.load_state_dict(vs_s, strict=False)
        if dp_s:
            self.policy.load_state_dict(dp_s, strict=False)

    def reset(self) -> None:
        self.vector_space.temporal_queue.reset()
        self.pid.reset()
        self._prev_pose = None
        self._last_ego_pose = None
        self._last_latent = None
        self._last_depth_logits = None
        self._last_bev_sem_logits = None
        self._sana_kv_cache = None
        self._sana_last_latent = None
        self._sana_frame_buf = []
        self._last_uve_feats = None
        self._vla_step_idx = 0
        if self.vla_v2 is not None:
            self.vla_v2.reset_temporal()

    @torch.no_grad()
    def step_control(
        self,
        rgb_6cam: np.ndarray,
        ego_pose_4x4: np.ndarray,
        route_waypoints: np.ndarray,
        ego_speed: float,
        calibs: list[CameraCalibration],
        front_rgb_hr: np.ndarray | None = None,
        return_xai: bool = True,
        dt: float = 0.05,
        nav_command: int = 4,
    ) -> dict:
        """Execute Modules 1 + 2 + PID + XAI (or DualSystemVLAPolicy V2 when vla_v2_ckpt is loaded)."""
        if self.vla_v2 is not None:
            return self._step_control_vla_v2(
                rgb_6cam=rgb_6cam,
                ego_pose_4x4=ego_pose_4x4,
                route_waypoints=route_waypoints,
                ego_speed=ego_speed,
                calibs=calibs,
                nav_command=nav_command,
            )
        t0 = time.perf_counter()
        in_dtype = torch.float16 if self.use_fp16 else torch.float32
        imgs = torch.from_numpy(rgb_6cam).permute(0, 3, 1, 2).unsqueeze(0).to(self.device)
        imgs = (imgs.float() / 255.0).to(in_dtype)
        front_hr_t = (
            (torch.from_numpy(front_rgb_hr).permute(2, 0, 1).unsqueeze(0).to(self.device).float() / 255.0).to(in_dtype)
            if front_rgb_hr is not None
            else imgs[:, 0]
        )

        with torch.amp.autocast("cuda", dtype=self.amp_dtype, enabled=self.use_bf16):
            feats = self.backbone(imgs)  # [1, 6, D, Hf, Wf]
            hf, wf = feats.shape[-2], feats.shape[-1]
            if self._cached_rays is None or self._cached_rays.shape[1:3] != (hf, wf):
                self._cached_rays = compute_static_camera_rays(calibs, hf, wf).to(self.device)
            b_f, n_cam_f, d_f, _, _ = feats.shape
            pooled_u = F.adaptive_avg_pool2d(feats.reshape(b_f * n_cam_f, d_f, hf, wf), (4, 6))
            self._last_uve_feats = pooled_u.flatten(2).transpose(1, 2).reshape(b_f, n_cam_f * 24, d_f).detach()

            T_rel = None
            if self._prev_pose is not None:
                T_np = relative_pose_se3(self._prev_pose, ego_pose_4x4)
                T_rel = torch.from_numpy(T_np).unsqueeze(0).to(self.device)
            self._prev_pose = ego_pose_4x4.copy()

            nav_np = rasterize_nav_map(route_waypoints)
            nav_t = torch.from_numpy(nav_np).unsqueeze(0).to(self.device, dtype=in_dtype)

            if return_xai:
                vs_tokens, cam_attn = self.vector_space.encode_single_frame(
                    feats,
                    self._cached_rays,
                    return_attn=True,
                    nav_map=nav_t,
                    T_curr_from_prev=T_rel,
                    use_streaming_temporal=True,
                )
            else:
                vs_tokens = self.vector_space.encode_single_frame(
                    feats,
                    self._cached_rays,
                    return_attn=False,
                    nav_map=nav_t,
                    T_curr_from_prev=T_rel,
                    use_streaming_temporal=True,
                )
                cam_attn = None

            perc_out = self.vector_space.predict_perception(
                vs_tokens, front_cam_feats=feats[:, 0], front_rgb=front_hr_t
            )
            self._last_ego_pose = ego_pose_4x4.copy()
            self._last_depth_logits = perc_out.get("depth_logits")
            self._last_bev_sem_logits = perc_out.get("bev_semantic_logits")
        t_perc = (time.perf_counter() - t0) * 1000.0

        t1 = time.perf_counter()
        route_t = torch.from_numpy(route_waypoints).unsqueeze(0).to(self.device, dtype=in_dtype)
        speed_t = torch.tensor([[ego_speed]], device=self.device, dtype=in_dtype)
        with torch.amp.autocast("cuda", dtype=self.amp_dtype, enabled=self.use_bf16):
            policy_ctx = torch.cat([vs_tokens, perc_out["semantic_tokens"]], dim=1)
            pred = self.policy(
                policy_ctx,
                route_t,
                speed_t,
                num_vs_tokens=vs_tokens.shape[1],
                return_attn=return_xai,
            )

        wps = pred["waypoints"][0].float().cpu().numpy()
        raw_tgt_speed = float(pred["target_speed"][0, 0].float().cpu().item())
        raw_stop_prob = float(torch.sigmoid(pred["stop_logit"][0, 0]).float().cpu().item())

        tl_probs = torch.softmax(perc_out["tl_logits"][0].float(), dim=-1).cpu().numpy()
        tl_idx = int(np.argmax(tl_probs))
        tl_dist_m = float(perc_out["tl_dist"][0, 0].float().cpu().item())
        sign_probs = torch.softmax(perc_out["sign_logits"][0].float(), dim=-1).cpu().numpy()
        sign_idx = int(np.argmax(sign_probs))
        sign_dist_m = float(perc_out["sign_dist"][0, 0].float().cpu().item())
        haz_probs = torch.sigmoid(perc_out["hazard_logits"][0].float()).cpu().numpy()
        bev_probs = torch.sigmoid(perc_out["bev_semantic_logits"][0].float()).cpu().numpy()
        vox_probs = torch.sigmoid(perc_out["voxel_occ_logits"][0].float()).cpu().numpy()

        safe = self.safety_shield.filter_controls(
            waypoints_ego=wps,
            target_speed=raw_tgt_speed,
            stop_prob=raw_stop_prob,
            bev_semantic_probs=bev_probs,
            tl_probs=tl_probs,
            tl_dist_m=tl_dist_m,
            sign_probs=sign_probs,
            sign_dist_m=sign_dist_m,
            voxel_occ_probs=vox_probs,
        )
        tgt_speed = safe.target_speed
        stop_prob = safe.stop_prob
        # Break causal inertia trap: when SafetyShield is strictly CLEAR (no red light/STOP/pedestrian/vehicle ahead)
        # and forward route exists, do not stay locked at 0 km/h
        if safe.reason == "CLEAR" and ego_speed < 1.2 and float(wps[-1, 0]) > 2.5:
            tgt_speed = max(tgt_speed, 3.2)
            stop_prob = min(stop_prob, 0.30)

        cmd = self.pid.step(wps, tgt_speed, ego_speed, stop_prob=stop_prob, dt=dt)
        t_pol = (time.perf_counter() - t1) * 1000.0

        top_anchors: list[list[float]] = []
        if return_xai and "policy_query_attn" in pred:
            q_attn = pred["policy_query_attn"][0].float().cpu().numpy()
            anchors_xy = self.vector_space.ref_points_3d[:, :2].float().cpu().numpy()
            top_idx = np.argsort(-q_attn)[:10]
            top_anchors = [
                [round(float(anchors_xy[i, 0]), 2), round(float(anchors_xy[i, 1]), 2), round(float(q_attn[i]), 4)]
                for i in top_idx
            ]

        return {
            "waypoints": wps,
            "target_speed": tgt_speed,
            "stop_prob": stop_prob,
            "safety_reason": safe.reason,
            "min_hazard_dist_m": safe.min_hazard_dist_m,
            "steer": cmd.steer,
            "throttle": cmd.throttle,
            "brake": cmd.brake,
            "vector_tokens": vs_tokens,
            "perception_ms": t_perc,
            "policy_pid_ms": t_pol,
            "bev_semantic_probs": bev_probs,
            "voxel_occ_probs": vox_probs,
            "tl_probs": tl_probs,
            "tl_state": _TL_STATES[tl_idx],
            "tl_conf": float(tl_probs[tl_idx]),
            "tl_dist_m": tl_dist_m,
            "sign_probs": sign_probs,
            "sign_state": SIGN_LABELS[sign_idx],
            "sign_conf": float(sign_probs[sign_idx]),
            "sign_dist_m": sign_dist_m,
            "hazard_probs": haz_probs,
            "cam_attn_maps": cam_attn[0].float().cpu().numpy() if cam_attn is not None else None,
            "top_policy_anchors": top_anchors,
        }

    @torch.no_grad()
    def _step_control_vla_v2(
        self,
        rgb_6cam: np.ndarray,
        route_waypoints: np.ndarray,
        ego_speed: float,
        calibs: list[CameraCalibration],
        nav_command: int = 4,
        ego_pose_4x4: np.ndarray | None = None,
    ) -> dict:
        """Execute V2/V5 Dual-System VLA (Shared UVE + Temporal BEV Grounding + System 2 + System 1 Flow Expert)."""
        assert self.vla_v2 is not None
        t0 = time.perf_counter()
        if self._vla_rays is None:
            self._vla_rays = compute_static_camera_rays(calibs, 18, 32).to(self.device)
        imgs = torch.from_numpy(rgb_6cam).permute(0, 3, 1, 2).unsqueeze(0).to(self.device).float() / 255.0
        route_t = torch.from_numpy(np.asarray(route_waypoints, dtype=np.float32)).unsqueeze(0).to(self.device)
        speed_t = torch.tensor([float(ego_speed)], device=self.device, dtype=torch.float32)
        nav_map = {1: 1, 2: 2, 3: 3, 4: 0, 5: 4, 6: 5}
        nav_id = torch.tensor([nav_map.get(int(nav_command), 0)], device=self.device, dtype=torch.long)

        T_rel = None
        if ego_pose_4x4 is not None:
            if self._prev_pose is not None:
                T_np = relative_pose_se3(self._prev_pose, ego_pose_4x4)
                T_rel = torch.from_numpy(T_np).unsqueeze(0).to(self.device)
            self._prev_pose = ego_pose_4x4.copy()

        with torch.amp.autocast("cuda", dtype=self.amp_dtype, enabled=self.use_bf16 or self.use_fp16):
            out = self.vla_v2.step(
                rgb_6cam=imgs,
                route_waypoints=route_t,
                ego_speed=speed_t,
                cam_rays=self._vla_rays,
                nav_command_ids=nav_id,
                step_idx=self._vla_step_idx,
                s2_period=3,
                num_flow_steps=2,
                T_curr_from_prev=T_rel,
            )
        self._vla_step_idx += 1
        self._last_uve_feats = out["uve_tokens"].detach()

        wps = out["waypoints"][0].float().cpu().numpy()
        steer = float(np.clip(out["steer"][0].float().cpu().item(), -1.0, 1.0))
        throttle = float(np.clip(out["throttle"][0].float().cpu().item(), 0.0, 1.0))
        brake = float(np.clip(out["brake"][0].float().cpu().item(), 0.0, 1.0))
        tgt_speed = float(max(0.0, out["target_speed"][0, 0].float().cpu().item()))
        stop_prob = float(torch.sigmoid(out["stop_logit"][0, 0].float()).cpu().item())
        risk_logits = out.get("scene_risk_logits")
        risk_probs = (
            torch.sigmoid(risk_logits[0].float()).cpu().numpy()
            if risk_logits is not None
            else np.zeros(4, dtype=np.float32)
        )
        cam_sal = out.get("cam_saliency")
        cam_sal_np = cam_sal[0].float().cpu().numpy() if cam_sal is not None else None

        g = out.get("grounding")
        if g is not None:
            bev_probs = torch.sigmoid(g["bev_sem_logits"][0].float()).cpu().numpy()
            tl_probs = torch.softmax(g["tl_logits"][0].float(), dim=-1).cpu().numpy()
            tl_idx = int(np.argmax(tl_probs))
            tl_state = V5_TL_LABELS[tl_idx]
            tl_conf = float(tl_probs[tl_idx])
            tl_dist_m = float(g["tl_dist"][0, 0].float().cpu().item())
            sign_probs = torch.softmax(g["sign_logits"][0].float(), dim=-1).cpu().numpy()
            sign_idx = int(np.argmax(sign_probs))
            sign_state = V5_SIGN_LABELS[sign_idx]
            sign_conf = float(sign_probs[sign_idx])
            sign_dist_m = float(g["sign_dist"][0, 0].float().cpu().item())
            tl_hm = torch.sigmoid(g["tl_hm_logits"][0, 0].float()).cpu().numpy()
            ped_hm = torch.sigmoid(g["ped_hm_logits"][0, 0].float()).cpu().numpy()
            safe = self.safety_shield.filter_controls(
                waypoints_ego=wps,
                target_speed=tgt_speed,
                stop_prob=stop_prob,
                bev_semantic_probs=bev_probs,
                tl_probs=tl_probs,
                tl_dist_m=tl_dist_m,
                sign_probs=sign_probs,
                sign_dist_m=sign_dist_m,
            )
            tgt_speed = safe.target_speed
            stop_prob = safe.stop_prob
            reason = safe.reason
            min_haz = safe.min_hazard_dist_m
            if reason != "CLEAR" and (stop_prob >= 0.65 or tgt_speed < 1.0):
                brake = max(brake, 0.75 if stop_prob >= 0.70 else 0.40)
                throttle = 0.0 if brake > 0.2 else throttle
        else:
            bev_probs = None
            tl_probs = np.array([1.0 - risk_probs[2], 0.0, 0.0, risk_probs[2]], dtype=np.float32)
            tl_state = "RED" if risk_probs[2] >= 0.55 else "GREEN"
            tl_conf = float(risk_probs[2] if risk_probs[2] >= 0.55 else 1.0 - risk_probs[2])
            tl_dist_m = -1.0
            sign_probs = np.zeros(len(V5_SIGN_LABELS), dtype=np.float32)
            sign_state = "STOP" if risk_probs[3] >= 0.55 else "NONE"
            sign_conf = float(risk_probs[3])
            sign_dist_m = -1.0
            tl_hm = None
            ped_hm = None
            min_haz = 999.0
            reason = "CLEAR"
            if risk_probs[2] >= 0.55:
                reason = "RED_LIGHT"
            elif risk_probs[1] >= 0.55:
                reason = "PEDESTRIAN_IN_PATH"
            elif risk_probs[0] >= 0.55:
                reason = "OBSTACLE_IN_PATH"
            elif risk_probs[3] >= 0.55 or stop_prob >= 0.65:
                reason = "STOP_SIGN"

        # Anchor steering with PurePursuitPID on predicted waypoints so the car tracks the lane cleanly
        pid_cmd = self.pid.step(wps, tgt_speed, ego_speed, stop_prob=stop_prob, dt=0.1)
        steer = float(np.clip(0.80 * pid_cmd.steer + 0.20 * steer, -1.0, 1.0))

        # Gentle anti-inertia launch only when V5 perception + System 2 are strictly CLEAR
        if reason == "CLEAR" and stop_prob < 0.45 and float(np.max(risk_probs)) < 0.55 and ego_speed < 1.2 and float(wps[-1, 0]) > 2.5:
            throttle = max(throttle, 0.38)
            brake = 0.0
            tgt_speed = max(tgt_speed, 3.5)

        nav_lbl = NAV_VOCAB[int(nav_id.item())]
        explanation = V5SceneGroundingHead.build_grounded_explanation(
            tl_state=tl_state,
            tl_dist_m=tl_dist_m,
            sign_state=sign_state,
            sign_dist_m=sign_dist_m,
            bev_probs=bev_probs,
            risk_probs=risk_probs,
            nav_label=nav_lbl,
            stop_prob=stop_prob,
            target_speed_mps=tgt_speed,
        )

        ms = (time.perf_counter() - t0) * 1000.0
        return {
            "waypoints": wps,
            "target_speed": tgt_speed,
            "stop_prob": stop_prob,
            "safety_reason": reason,
            "min_hazard_dist_m": min_haz,
            "steer": steer,
            "throttle": throttle,
            "brake": brake,
            "vector_tokens": self._last_uve_feats,
            "perception_ms": 0.0,
            "policy_pid_ms": ms,
            "risk_probs": risk_probs,
            "bev_semantic_probs": bev_probs,
            "tl_probs": tl_probs,
            "tl_state": tl_state,
            "tl_conf": tl_conf,
            "tl_dist_m": tl_dist_m,
            "sign_probs": sign_probs,
            "sign_state": sign_state,
            "sign_conf": sign_conf,
            "sign_dist_m": sign_dist_m,
            "tl_hm": tl_hm,
            "ped_hm": ped_hm,
            "cam_saliency": cam_sal_np,
            "explanation": explanation,
            "hazard_probs": risk_probs[:2],
        }

    @torch.no_grad()
    def generate_reality_view(
        self,
        rgb_6cam: np.ndarray,
        calibs: list[CameraCalibration],
        waypoints_ego: np.ndarray,
        theta_rad: float = 0.0,
        pitch_deg: float = -19.0,
        radius: float = 16.5,
        steer: float = 0.0,
        brake: float = 0.0,
        target_speed: float = 8.0,
        ego_pose_4x4: np.ndarray | None = None,
        depth_6cam: np.ndarray | None = None,
        depth_logits: torch.Tensor | None = None,
        bev_semantic_logits: torch.Tensor | None = None,
        target: tuple[float, float, float] = (3.0, 0.0, 1.0),
        render_hw: tuple[int, int] | None = None,
    ) -> dict:
        """Render 1 live 3-DOF orbital frame via SANA-Sprint Self-Forcing V2 (or pseudo-orbital/stub) + AR Overlay."""
        t0 = time.perf_counter()
        h, w = rgb_6cam.shape[1], rgb_6cam.shape[2]

        if self.has_trained_sana and self.sana_rv is not None:
            if self._sana_frame_buf:
                base_orb = self._sana_frame_buf.pop(0)
            else:
                in_dtype = torch.float16 if self.use_fp16 else torch.float32
                if self._last_uve_feats is not None:
                    uve_tok = self._last_uve_feats
                else:
                    imgs = (torch.from_numpy(rgb_6cam).permute(0, 3, 1, 2).unsqueeze(0).to(self.device).float() / 255.0).to(in_dtype)
                    feats = self.backbone(imgs)
                    b_f, n_cam_f, d_f, hf, wf = feats.shape
                    pooled_u = F.adaptive_avg_pool2d(feats.reshape(b_f * n_cam_f, d_f, hf, wf), (4, 6))
                    uve_tok = pooled_u.flatten(2).transpose(1, 2).reshape(b_f, n_cam_f * 24, d_f)
                f_chunk = max(1, int(getattr(self.sana_rv, "chunk_frames", 6)))
                kin = (
                    torch.tensor(
                        [[target_speed / 30.0, steer, 0.0, 0.0, 0.0, 0.0]],
                        device=self.device,
                        dtype=uve_tok.dtype,
                    )
                    .unsqueeze(1)
                    .expand(1, f_chunk, 6)
                )
                with torch.amp.autocast("cuda", dtype=self.amp_dtype, enabled=self.use_bf16):
                    s_out = self.sana_rv.sample_chunk(
                        uve_tokens=uve_tok,
                        kinematics=kin,
                        prev_latent=self._sana_last_latent,
                        cam_pose=None,
                        kv_cache=self._sana_kv_cache,
                        num_steps=2,
                    )
                self._sana_last_latent = s_out["last_latent"]
                self._sana_kv_cache = s_out["kv_cache"]
                chunk_np = (s_out["frames"][0].permute(1, 2, 3, 0).float().clamp(0.0, 1.0) * 255.0).byte().cpu().numpy()
                self._sana_frame_buf = [chunk_np[i] for i in range(chunk_np.shape[0])]
                base_orb = self._sana_frame_buf.pop(0)
            if render_hw is not None and base_orb.shape[:2] != (int(render_hw[0]), int(render_hw[1])):
                base_orb = cv2.resize(base_orb, (int(render_hw[1]), int(render_hw[0])), interpolation=cv2.INTER_CUBIC)
            mode = "sana_sf"
        elif depth_6cam is not None:
            base_orb, mask = self.pseudo_orbital.synthesize(
                rgb_6cam, depth_6cam, calibs, theta_rad, pitch_deg=pitch_deg, radius=radius
            )
            sky = np.full_like(base_orb, (26, 36, 52))
            base_orb = np.where(mask[:, :, None] > 0.5, base_orb, sky)
            if render_hw is not None:
                base_orb = cv2.resize(base_orb, (int(render_hw[1]), int(render_hw[0])), interpolation=cv2.INTER_CUBIC)
            mode = "pseudo_orbital"
        else:
            out_h, out_w = (int(render_hw[0]), int(render_hw[1])) if render_hw is not None else (h, w)
            base_orb = np.full((out_h, out_w, 3), (30, 38, 52), dtype=np.uint8)
            mode = "overlay_stub"

        t_rv = (time.perf_counter() - t0) * 1000.0
        comp, ov_ms = self.overlay.render(
            base_orb,
            waypoints_ego=waypoints_ego,
            theta_rad=theta_rad,
            steer=steer,
            brake=brake,
            target_speed=target_speed,
            pitch_deg=pitch_deg,
            radius=radius,
            target=target,
        )
        t_tot = (time.perf_counter() - t0) * 1000.0
        vram_mb = round(torch.cuda.memory_allocated(self.device) / (1024.0 ** 2), 1) if self.device.type == "cuda" else 0.0
        return {
            "frame": comp,
            "reality_view_ms": t_rv,
            "overlay_ms": ov_ms,
            "total_ms": t_tot,
            "fps": 1000.0 / max(t_tot, 0.1),
            "mode": mode,
            "vram_mb": vram_mb,
        }

    @torch.no_grad()
    def generate_reality_chunk(
        self,
        rgb_6cam: np.ndarray,
        depth_6cam: np.ndarray | None,
        calibs: list[CameraCalibration],
        vector_tokens: torch.Tensor,
        theta_rad: float,
        waypoints_ego: np.ndarray,
        steer: float,
        brake: float,
        target_speed: float,
        num_steps: int = 4,
        chunk_frames: int = 8,
        pitch_deg: float = -28.0,
        radius: float = 11.0,
    ) -> dict:
        if self.has_trained_sana or not (self.has_trained_dit and self.dit is not None and self.vae is not None):
            rv = self.generate_reality_view(
                rgb_6cam=rgb_6cam,
                calibs=calibs,
                waypoints_ego=waypoints_ego,
                theta_rad=theta_rad,
                pitch_deg=pitch_deg,
                radius=radius,
                steer=steer,
                brake=brake,
                target_speed=target_speed,
                depth_6cam=depth_6cam,
            )
            return {
                "frames": [rv["frame"].copy() for _ in range(chunk_frames)],
                "reality_view_ms": rv["reality_view_ms"],
                "overlay_ms": rv["overlay_ms"],
            }

        t0 = time.perf_counter()
        h, w = rgb_6cam.shape[1], rgb_6cam.shape[2]
        cam_t = torch.from_numpy(rgb_6cam).permute(0, 3, 1, 2).unsqueeze(0).to(self.device)
        cam_t = (cam_t.float() / 255.0).to(self.amp_dtype)
        b, n_cam, c, _, _ = cam_t.shape
        cam_lat = self.vae.encode(cam_t.reshape(b * n_cam, c, 1, h, w)).squeeze(2)
        cam_lat = cam_lat.reshape(b, n_cam, self.dit.in_channels, h // 8, w // 8)

        theta_sincos = torch.tensor(
            [[np.sin(theta_rad), np.cos(theta_rad)]], device=self.device, dtype=self.amp_dtype
        ).unsqueeze(1).expand(1, chunk_frames, 2)

        lat_shape = (1, self.dit.in_channels, chunk_frames, h // 8, w // 8)
        gen_lat = self.dit.sample(
            cam_latents=cam_lat,
            vector_tokens=vector_tokens,
            theta_sincos=theta_sincos,
            latent_shape=lat_shape,
            last_latent=self._last_latent,
            num_steps=num_steps,
        )
        self._last_latent = gen_lat[:, :, -1:, :, :].detach()
        dec = self.vae.decode(gen_lat)[0].permute(1, 2, 3, 0).float().cpu().numpy()
        raw_frames = [(np.clip(f, 0.0, 1.0) * 255.0).astype(np.uint8) for f in dec]

        t_rv = (time.perf_counter() - t0) * 1000.0
        composited_frames = []
        ov_times = []
        for frame in raw_frames:
            comp, ov_ms = self.overlay.render(
                frame,
                waypoints_ego=waypoints_ego,
                theta_rad=theta_rad,
                steer=steer,
                brake=brake,
                target_speed=target_speed,
                pitch_deg=pitch_deg,
                radius=radius,
            )
            composited_frames.append(comp)
            ov_times.append(ov_ms)

        return {
            "frames": composited_frames,
            "reality_view_ms": t_rv,
            "overlay_ms": float(np.mean(ov_times)),
        }

"""Module 1a: Multi-Camera Vision Backbone (DINOv2-Small / ConvNeXt-Tiny / TinyStub)."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class _TinyStubBackbone(nn.Module):
    """Lightweight strided ConvNet for fast CPU unit tests and weight-free smoke tests."""

    def __init__(self, out_dim: int = 256) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=7, stride=4, padding=3),
            nn.BatchNorm2d(64),
            nn.GELU(),
            nn.Conv2d(64, 128, kernel_size=3, stride=4, padding=1),
            nn.BatchNorm2d(128),
            nn.GELU(),
            nn.Conv2d(128, out_dim, kernel_size=3, stride=2, padding=1),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)  # [B*N, out_dim, 9, 16] for 288x512


class MultiCamBackbone(nn.Module):
    """Batched 6-camera feature extractor projecting images to unified [B, N, C, Hf, Wf] maps."""

    def __init__(
        self,
        name: str = "dinov2_vits14",
        out_dim: int = 256,
        pretrained: bool = True,
        freeze_backbone: bool = False,
        unfreeze_last_n_blocks: int = 2,
        fpn_stride: int = 16,
    ) -> None:
        super().__init__()
        self.name = name
        self.out_dim = out_dim
        self.fpn_stride = int(fpn_stride)

        # ImageNet normalization buffers
        self.register_buffer(
            "mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1), persistent=False
        )
        self.register_buffer(
            "std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1), persistent=False
        )

        if name == "tiny_stub":
            self.encoder = _TinyStubBackbone(out_dim=out_dim)
            self.feat_channels = out_dim
            self.proj = nn.Identity()
            self.vit_mode = False
            self.target_hw = None
        elif name == "dinov2_vits14":
            import timm

            # 280x504 is divisible by patch size 14 -> 20x36 spatial tokens
            self.target_hw = (280, 504)
            self.encoder = timm.create_model(
                "vit_small_patch14_dinov2.lvd142m",
                pretrained=pretrained,
                num_classes=0,
                dynamic_img_size=True,
            )
            self.feat_channels = 384
            self.proj = nn.Conv2d(self.feat_channels, out_dim, kernel_size=1)
            self.vit_mode = True
            self._configure_freezing(freeze_backbone, unfreeze_last_n_blocks)
        elif name in ("convnext_tiny", "convnext_small"):
            import timm

            self.target_hw = None
            out_idx = (-4, -3, -2, -1) if self.fpn_stride == 4 else ((-3, -2, -1) if self.fpn_stride == 8 else (-2, -1))
            timm_id = (
                "convnext_small.fb_in22k_ft_in1k_384"
                if name == "convnext_small"
                else "convnext_tiny.fb_in22k_ft_in1k_384"
            )
            self.encoder = timm.create_model(
                timm_id,
                pretrained=pretrained,
                features_only=True,
                out_indices=out_idx,
            )
            self.feat_channels = 96 if self.fpn_stride == 4 else (192 if self.fpn_stride == 8 else 384)
            if self.fpn_stride == 4:
                self.lat4 = nn.Conv2d(96, out_dim, kernel_size=1, bias=False)
                self.lat8 = nn.Conv2d(192, out_dim, kernel_size=1, bias=False)
            elif self.fpn_stride == 8:
                self.lat8 = nn.Conv2d(192, out_dim, kernel_size=1, bias=False)
            self.lat16 = nn.Conv2d(384, out_dim, kernel_size=1, bias=False)
            self.lat32 = nn.Conv2d(768, out_dim, kernel_size=1, bias=False)
            self.proj = nn.Sequential(
                nn.Conv2d(out_dim, out_dim, kernel_size=3, padding=1, bias=False),
                nn.GroupNorm(8, out_dim),
                nn.GELU(),
            )
            self.vit_mode = False
            self._configure_freezing(freeze_backbone, unfreeze_last_n_blocks)
        else:
            raise ValueError(f"Unsupported backbone: {name}")

    def _configure_freezing(self, freeze_all: bool, unfreeze_last_n: int) -> None:
        for p in self.encoder.parameters():
            p.requires_grad = False
        if freeze_all or unfreeze_last_n <= 0:
            return
        if hasattr(self.encoder, "blocks"):
            for block in list(self.encoder.blocks)[-unfreeze_last_n:]:
                for p in block.parameters():
                    p.requires_grad = True
            if hasattr(self.encoder, "norm"):
                for p in self.encoder.norm.parameters():
                    p.requires_grad = True
        elif hasattr(self.encoder, "stages"):
            for stage in list(self.encoder.stages)[-1:]:
                for p in stage.parameters():
                    p.requires_grad = True
        elif hasattr(self.encoder, "stages_3"):
            if unfreeze_last_n >= 3 and hasattr(self.encoder, "stages_1"):
                for p in self.encoder.stages_1.parameters():
                    p.requires_grad = True
                if hasattr(self.encoder, "norm_1"):
                    for p in self.encoder.norm_1.parameters():
                        p.requires_grad = True
            if unfreeze_last_n >= 2 and hasattr(self.encoder, "stages_2"):
                for p in self.encoder.stages_2.parameters():
                    p.requires_grad = True
                if hasattr(self.encoder, "norm_2"):
                    for p in self.encoder.norm_2.parameters():
                        p.requires_grad = True
            for p in self.encoder.stages_3.parameters():
                p.requires_grad = True
            if hasattr(self.encoder, "norm_3"):
                for p in self.encoder.norm_3.parameters():
                    p.requires_grad = True

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """Extract multi-camera features.

        Args:
            images: [B, N_cam, 3, H, W] float tensor in [0, 1].

        Returns:
            Feature maps [B, N_cam, out_dim, Hf, Wf].
        """
        b, n_cam, c, h, w = images.shape
        x = images.reshape(b * n_cam, c, h, w)
        x = (x - self.mean.to(x.dtype)) / self.std.to(x.dtype)

        if self.target_hw is not None and (h, w) != self.target_hw:
            x = F.interpolate(x, size=self.target_hw, mode="bilinear", align_corners=False)

        if self.vit_mode:
            tokens = self.encoder.forward_features(x)
            # Strip CLS + optional register tokens
            hf = x.shape[-2] // 14
            wf = x.shape[-1] // 14
            patch_tokens = tokens[:, -hf * wf :, :]
            feat = patch_tokens.transpose(1, 2).reshape(b * n_cam, self.feat_channels, hf, wf)
        elif self.name in ("convnext_tiny", "convnext_small"):
            feats_ms = self.encoder(x)
            if self.fpn_stride == 4:
                f4, f8, f16, f32 = feats_ms
                p16 = self.lat16(f16) + F.interpolate(self.lat32(f32), size=f16.shape[-2:], mode="bilinear", align_corners=False)
                p8 = self.lat8(f8) + F.interpolate(p16, size=f8.shape[-2:], mode="bilinear", align_corners=False)
                feat = self.lat4(f4) + F.interpolate(p8, size=f4.shape[-2:], mode="bilinear", align_corners=False)
            elif self.fpn_stride == 8:
                f8, f16, f32 = feats_ms
                p16 = self.lat16(f16) + F.interpolate(self.lat32(f32), size=f16.shape[-2:], mode="bilinear", align_corners=False)
                feat = self.lat8(f8) + F.interpolate(p16, size=f8.shape[-2:], mode="bilinear", align_corners=False)
            else:
                f16, f32 = feats_ms
                p16 = self.lat16(f16)
                p32 = F.interpolate(self.lat32(f32), size=f16.shape[-2:], mode="bilinear", align_corners=False)
                feat = p16 + p32
        else:
            feat = self.encoder(x)

        feat = self.proj(feat)
        _, c_out, hf, wf = feat.shape
        return feat.reshape(b, n_cam, c_out, hf, wf)


UniversalVisionEncoder = MultiCamBackbone

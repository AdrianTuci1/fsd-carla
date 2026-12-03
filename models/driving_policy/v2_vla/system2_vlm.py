"""System 2 Reasoning VLM (Qwen2.5-VL-3B / SmolVLM2-2.2B LoRA or lightweight offline Transformer stub)."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

NAV_VOCAB = (
    "FOLLOW_LANE",
    "TURN_LEFT",
    "TURN_RIGHT",
    "STRAIGHT_JUNCTION",
    "CHANGE_LANE_LEFT",
    "CHANGE_LANE_RIGHT",
    "YIELD_PEDESTRIAN",
    "STOP_RED_LIGHT",
    "WORK_ZONE_CAUTION",
)


class _StubVLMBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, d_model * 4),
            nn.GELU(),
            nn.Linear(d_model * 4, d_model),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        nx = self.norm1(x)
        sa, _ = self.attn(nx, nx, nx, need_weights=False)
        x = x + sa
        x = x + self.mlp(self.norm2(x))
        return x


class System2ReasoningVLM(nn.Module):
    """Slow-tick (5-10 Hz) Vision-Language scene reasoner emitting intent latents for System 1."""

    def __init__(
        self,
        model_id: str = "Qwen/Qwen2.5-3B-Instruct",
        uve_dim: int = 256,
        d_out: int = 256,
        num_intent_tokens: int = 16,
        lora_r: int = 32,
        lora_alpha: int = 64,
        stub: bool = False,
        stub_dim: int = 192,
        stub_layers: int = 2,
        stub_heads: int = 4,
    ) -> None:
        super().__init__()
        self.model_id = model_id
        self.uve_dim = int(uve_dim)
        self.d_out = int(d_out)
        self.num_intent_tokens = int(num_intent_tokens)
        self.stub = bool(stub)
        self.vlm_backbone = None
        self.tokenizer = None

        if self.stub:
            d_vlm = int(stub_dim)
            self.vis_proj = nn.Sequential(
                nn.LayerNorm(uve_dim),
                nn.Linear(uve_dim, d_vlm),
                nn.GELU(),
                nn.Linear(d_vlm, d_vlm),
            )
            self.nav_emb = nn.Embedding(len(NAV_VOCAB), d_vlm)
            self.intent_queries = nn.Parameter(torch.randn(1, num_intent_tokens, d_vlm) * 0.02)
            self.layers = nn.ModuleList(
                [_StubVLMBlock(d_vlm, stub_heads) for _ in range(stub_layers)]
            )
            self.norm_out = nn.LayerNorm(d_vlm)
            self.intent_out_proj = nn.Linear(d_vlm, d_out)
            self.hazard_reason_head = nn.Linear(d_vlm, 4)
        else:
            from peft import LoraConfig, get_peft_model
            from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedModel

            self.tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
            load_kw = {
                "torch_dtype": torch.bfloat16 if torch.cuda.is_available() else torch.float32,
                "trust_remote_code": True,
            }
            if hasattr(PreTrainedModel, "set_use_kernels"):
                load_kw["use_kernels"] = False
            base = AutoModelForCausalLM.from_pretrained(model_id, **load_kw)
            if hasattr(base, "use_kernels"):
                base.use_kernels = False
            d_vlm = int(getattr(base.config, "hidden_size", getattr(getattr(base.config, "text_config", None), "hidden_size", 2048)))
            if hasattr(base, "gradient_checkpointing_enable"):
                base.gradient_checkpointing_enable()
            if hasattr(base, "enable_input_require_grads"):
                base.enable_input_require_grads()
            lora_cfg = LoraConfig(
                r=lora_r,
                lora_alpha=lora_alpha,
                lora_dropout=0.05,
                bias="none",
                target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
            )
            self.vlm_backbone = get_peft_model(base, lora_cfg)
            self.vis_proj = nn.Sequential(
                nn.LayerNorm(uve_dim),
                nn.Linear(uve_dim, d_vlm),
                nn.GELU(),
                nn.Linear(d_vlm, d_vlm),
            )
            self.nav_emb = nn.Embedding(len(NAV_VOCAB), d_vlm)
            self.intent_queries = nn.Parameter(torch.randn(1, num_intent_tokens, d_vlm) * 0.02)
            self.norm_out = nn.LayerNorm(d_vlm)
            self.intent_out_proj = nn.Linear(d_vlm, d_out)
            self.hazard_reason_head = nn.Linear(d_vlm, 4)

    def forward(
        self,
        uve_tokens: torch.Tensor,
        nav_command_ids: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Encode UVE visual tokens + high-level nav instruction -> intent latents [B, K, d_out]."""
        b = uve_tokens.shape[0]
        device = uve_tokens.device
        vis_tok = self.vis_proj(uve_tokens)
        if nav_command_ids is None:
            nav_ids = torch.zeros(b, dtype=torch.long, device=device)
        else:
            nav_ids = nav_command_ids.long().clamp(0, len(NAV_VOCAB) - 1)
        nav_tok = self.nav_emb(nav_ids).unsqueeze(1)
        queries = self.intent_queries.expand(b, -1, -1)

        seq = torch.cat([nav_tok, vis_tok, queries], dim=1)
        if self.stub or self.vlm_backbone is None:
            h = seq
            for layer in self.layers:
                h = layer(h)
        else:
            vlm_dtype = next(self.vlm_backbone.parameters()).dtype
            out = self.vlm_backbone(
                inputs_embeds=seq.to(vlm_dtype),
                output_hidden_states=True,
                return_dict=True,
            )
            h = out.hidden_states[-1].to(uve_tokens.dtype)

        intent_h = self.norm_out(h[:, -self.num_intent_tokens :, :])
        intent_latents = self.intent_out_proj(intent_h)
        scene_risk_logits = self.hazard_reason_head(intent_h.mean(dim=1))
        return {
            "intent_latents": intent_latents,
            "scene_risk_logits": scene_risk_logits,
        }

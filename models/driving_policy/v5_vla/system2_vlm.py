"""System 2 Reasoning VLM (Qwen2.5-3B-Instruct LoRA with Natural-Language CoT Explanations or Offline Stub)."""

from __future__ import annotations

import torch
import torch.nn as nn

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
    """Slow-tick (5-10 Hz) scene reasoner emitting intent latents, risk logits & optional CoT text.

    Supports three modes via `system2_mode`:
      - "vlm": Qwen2.5-3B-Instruct with LoRA (full VLM CoT generation)
      - "compact": Native ~14M Transformer trained from scratch (30-45+ FPS, ~2-3GB VRAM)
      - "stub": Lightweight 2-layer Transformer for fast CPU unit tests
    """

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
        system2_mode: str = "vlm",
        compact_dim: int = 384,
        compact_layers: int = 8,
        compact_heads: int = 8,
        compact_dropout: float = 0.05,
    ) -> None:
        super().__init__()
        self.model_id = model_id
        self.uve_dim = int(uve_dim)
        self.d_out = int(d_out)
        self.num_intent_tokens = int(num_intent_tokens)
        self.system2_mode = "stub" if stub else str(system2_mode).lower()
        self.stub = self.system2_mode in ("stub", "compact")
        self.vlm_backbone = None
        self.tokenizer = None

        if self.stub:
            if self.system2_mode == "compact":
                d_vlm = int(compact_dim)
                n_layers = int(compact_layers)
                n_heads = int(compact_heads)
                drop = float(compact_dropout)
            else:
                d_vlm = int(stub_dim)
                n_layers = int(stub_layers)
                n_heads = int(stub_heads)
                drop = 0.0
            self.vis_proj = nn.Sequential(
                nn.LayerNorm(uve_dim),
                nn.Linear(uve_dim, d_vlm),
                nn.GELU(),
                nn.Linear(d_vlm, d_vlm),
            )
            self.nav_emb = nn.Embedding(len(NAV_VOCAB), d_vlm)
            self.intent_queries = nn.Parameter(torch.randn(1, num_intent_tokens, d_vlm) * 0.02)
            self.layers = nn.ModuleList([_StubVLMBlock(d_vlm, n_heads, dropout=drop) for _ in range(n_layers)])
            self.norm_out = nn.LayerNorm(d_vlm)
            self.intent_out_proj = nn.Linear(d_vlm, d_out)
            self.hazard_reason_head = nn.Linear(d_vlm, 4)
        else:
            from peft import LoraConfig, get_peft_model
            from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedModel

            self.tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
            if self.tokenizer.pad_token_id is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
            load_kw = {
                "torch_dtype": torch.bfloat16 if torch.cuda.is_available() else torch.float32,
                "trust_remote_code": True,
            }
            if hasattr(PreTrainedModel, "set_use_kernels"):
                load_kw["use_kernels"] = False
            base = AutoModelForCausalLM.from_pretrained(model_id, **load_kw)
            if hasattr(base, "use_kernels"):
                base.use_kernels = False
            d_vlm = int(
                getattr(
                    base.config,
                    "hidden_size",
                    getattr(getattr(base.config, "text_config", None), "hidden_size", 2048),
                )
            )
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
        caption_texts: list[str] | None = None,
    ) -> dict[str, torch.Tensor]:
        """Encode UVE visual tokens + nav -> intent latents, risk logits & optional VLM caption loss."""
        b = uve_tokens.shape[0]
        device = uve_tokens.device
        vis_tok = self.vis_proj(uve_tokens)
        if nav_command_ids is None:
            nav_ids = torch.zeros(b, dtype=torch.long, device=device)
        else:
            nav_ids = nav_command_ids.long().clamp(0, len(NAV_VOCAB) - 1)
        nav_tok = self.nav_emb(nav_ids).unsqueeze(1)
        queries = self.intent_queries.expand(b, -1, -1)
        prefix = torch.cat([nav_tok, vis_tok, queries], dim=1)
        prefix_len = prefix.shape[1]

        caption_loss = torch.zeros((), device=device, dtype=uve_tokens.dtype)
        if self.stub or self.vlm_backbone is None:
            h = prefix
            for layer in self.layers:
                h = layer(h)
            intent_slice = h[:, -self.num_intent_tokens :, :]
        else:
            vlm_dtype = next(self.vlm_backbone.parameters()).dtype
            if caption_texts and self.tokenizer is not None and any(bool(s) for s in caption_texts):
                tok = self.tokenizer(
                    [f"Scene: {str(s)}" for s in caption_texts],
                    padding=True,
                    truncation=True,
                    max_length=48,
                    return_tensors="pt",
                ).to(device)
                emb_layer = self.vlm_backbone.get_input_embeddings()
                txt_emb = emb_layer(tok["input_ids"]).to(vlm_dtype)
                full_emb = torch.cat([prefix.to(vlm_dtype), txt_emb], dim=1)
                labels = torch.full((b, full_emb.shape[1]), -100, dtype=torch.long, device=device)
                txt_lbl = tok["input_ids"].clone()
                txt_lbl[tok["attention_mask"] == 0] = -100
                labels[:, prefix_len:] = txt_lbl
                attn_mask = torch.cat(
                    [torch.ones((b, prefix_len), dtype=torch.long, device=device), tok["attention_mask"]],
                    dim=1,
                )
                out = self.vlm_backbone(
                    inputs_embeds=full_emb,
                    attention_mask=attn_mask,
                    labels=labels,
                    output_hidden_states=True,
                    return_dict=True,
                )
                h = out.hidden_states[-1].to(uve_tokens.dtype)
                intent_slice = h[:, prefix_len - self.num_intent_tokens : prefix_len, :]
                if out.loss is not None and torch.isfinite(out.loss):
                    caption_loss = out.loss.to(uve_tokens.dtype)
            else:
                out = self.vlm_backbone(
                    inputs_embeds=prefix.to(vlm_dtype),
                    output_hidden_states=True,
                    return_dict=True,
                )
                h = out.hidden_states[-1].to(uve_tokens.dtype)
                intent_slice = h[:, -self.num_intent_tokens :, :]

        intent_h = self.norm_out(intent_slice)
        intent_latents = self.intent_out_proj(intent_h)
        scene_risk_logits = self.hazard_reason_head(intent_h.mean(dim=1))
        return {
            "intent_latents": intent_latents,
            "scene_risk_logits": scene_risk_logits,
            "caption_loss": caption_loss,
        }

    @torch.no_grad()
    def generate_explanation(
        self,
        uve_tokens: torch.Tensor,
        nav_command_ids: torch.Tensor | None = None,
        max_new_tokens: int = 32,
    ) -> str:
        """Generate natural-language driving explanation directly from Qwen2.5-3B conditioned on UVE tokens."""
        if self.stub or self.vlm_backbone is None or self.tokenizer is None:
            nav_i = int(nav_command_ids[0].item()) if nav_command_ids is not None else 0
            return f"System 2 ({NAV_VOCAB[min(nav_i, len(NAV_VOCAB) - 1)]}): monitoring scene corridor."

        device = uve_tokens.device
        vis_tok = self.vis_proj(uve_tokens[:1])
        nav_ids = (
            nav_command_ids[:1].long().clamp(0, len(NAV_VOCAB) - 1)
            if nav_command_ids is not None
            else torch.zeros(1, dtype=torch.long, device=device)
        )
        nav_tok = self.nav_emb(nav_ids).unsqueeze(1)
        queries = self.intent_queries.expand(1, -1, -1)
        prompt_ids = self.tokenizer("Scene:", return_tensors="pt").input_ids.to(device)
        vlm_dtype = next(self.vlm_backbone.parameters()).dtype
        prompt_emb = self.vlm_backbone.get_input_embeddings()(prompt_ids).to(vlm_dtype)
        inp = torch.cat([nav_tok.to(vlm_dtype), vis_tok.to(vlm_dtype), queries.to(vlm_dtype), prompt_emb], dim=1)
        gen = self.vlm_backbone.generate(
            inputs_embeds=inp,
            max_new_tokens=int(max_new_tokens),
            do_sample=False,
            pad_token_id=self.tokenizer.pad_token_id,
            eos_token_id=self.tokenizer.eos_token_id,
        )
        text = self.tokenizer.decode(gen[0], skip_special_tokens=True).strip()
        return text or "Monitoring lane corridor."

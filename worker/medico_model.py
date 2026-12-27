"""
MEDICO AI Foundry — Configurable PyTorch Transformer Architecture Engine
------------------------------------------------------------------------
Constructs the EXACT architecture configured in the Model Architecture Lab.
Never silently replaces the requested config with a hardcoded TinyCausalLM.

Note: Config parsing & validation helpers work without PyTorch so unit tests
can verify validation rules in CPU-only / no-torch environments.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, asdict
from typing import Any, Dict, List, Optional, Tuple


@dataclass
class MedicoConfig:
    vocab_size: int = 4096
    hidden_size: int = 256
    num_layers: int = 4
    num_attention_heads: int = 4
    num_key_value_heads: int = 4
    intermediate_size: int = 768
    context_length: int = 256
    normalization: str = "RMSNorm"
    positional_encoding: str = "RoPE"
    activation: str = "SwiGLU"
    attention_mechanism: str = "causal_sdpa"
    tie_embeddings: bool = True
    dropout: float = 0.05
    family: str = "decoder_only"
    norm_eps: float = 1e-6
    name: str = "MEDICO-Transformer"
    version: str = "0.1.0"

    @classmethod
    def from_dict(cls, data: Dict[str, Any], tokenizer_vocab_size: Optional[int] = None) -> "MedicoConfig":
        """Accepts both snake_case (worker serialization) and camelCase (TS model config).
        Never silently resizes vocab_size; callers must check compatibility explicitly.
        """
        def pick(*keys: str, default: Any = None) -> Any:
            for k in keys:
                if k in data and data[k] is not None:
                    return data[k]
            return default

        family = str(pick("family", default="decoder_only"))
        vocab_size = int(pick("vocab_size", "vocabSize", default=4096))
        if tokenizer_vocab_size is not None and tokenizer_vocab_size > vocab_size:
            raise ValueError(
                f"Tokenizer vocab_size ({tokenizer_vocab_size}) exceeds model vocab_size ({vocab_size}). "
                "Refusing to silently resize model embeddings."
            )
        default_attn = "bidirectional_sdpa" if family == "encoder_only" else "causal_sdpa"

        cfg = cls(
            vocab_size=vocab_size,
            hidden_size=int(pick("hidden_size", "hiddenSize", default=256)),
            num_layers=int(pick("num_layers", "numLayers", "numHiddenLayers", "num_hidden_layers", default=4)),
            num_attention_heads=int(pick("num_attention_heads", "numAttentionHeads", default=4)),
            num_key_value_heads=int(pick("num_key_value_heads", "numKeyValueHeads", default=pick("num_attention_heads", "numAttentionHeads", default=4))),
            intermediate_size=int(pick("intermediate_size", "intermediateSize", default=768)),
            context_length=int(pick("context_length", "contextLength", "max_position_embeddings", default=256)),
            normalization=str(pick("normalization", "norm_type", default="RMSNorm")),
            positional_encoding=str(pick("positional_encoding", "positionalEncoding", default="RoPE")),
            activation=str(pick("activation", "hidden_act", default="SwiGLU")),
            attention_mechanism=str(pick("attention_mechanism", "attentionMechanism", default=default_attn)),
            tie_embeddings=bool(pick("tie_embeddings", "tieEmbeddings", "tie_word_embeddings", default=True)),
            dropout=float(pick("dropout", default=0.05)),
            family=family,
            norm_eps=float(pick("norm_eps", default=1e-6)),
            name=str(pick("name", default="MEDICO-Transformer")),
            version=str(pick("version", default="0.1.0")),
        )
        return cfg

    def validate(self) -> List[str]:
        return validate_config_dict(asdict(self))

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def validate_config_dict(cfg: Dict[str, Any]) -> List[str]:
    """Pure-stdlib validation shared between Python unit tests and PyTorch model init."""
    errors: List[str] = []
    family = cfg.get("family", "decoder_only")
    vocab_size = int(cfg.get("vocab_size", 0))
    hidden_size = int(cfg.get("hidden_size", 0))
    num_layers = int(cfg.get("num_layers", 0))
    num_heads = int(cfg.get("num_attention_heads", 0))
    num_kv_heads = int(cfg.get("num_key_value_heads", 0))
    intermediate_size = int(cfg.get("intermediate_size", 0))
    context_length = int(cfg.get("context_length", 0))
    normalization = cfg.get("normalization", "RMSNorm")
    pos_enc = cfg.get("positional_encoding", "RoPE")
    activation = cfg.get("activation", "SwiGLU")
    attn_mech = cfg.get("attention_mechanism", "causal_sdpa")
    dropout = float(cfg.get("dropout", 0.0))

    if family not in ("decoder_only", "encoder_only", "encoder_decoder"):
        errors.append(f"Unsupported architecture family: {family!r}.")
    if family == "encoder_decoder":
        errors.append("encoder_decoder training is not implemented in MedicoTransformer; use decoder_only.")
    if family == "encoder_only" and attn_mech == "causal_sdpa":
        errors.append("encoder_only requires bidirectional attention and is incompatible with causal_sdpa.")
    if family == "decoder_only" and attn_mech == "bidirectional_sdpa":
        errors.append("decoder_only causal language models cannot use bidirectional_sdpa; use causal_sdpa or manual_causal.")
    if family == "encoder_only" and pos_enc == "ALiBi":
        errors.append("ALiBi is currently implemented for causal decoder_only attention only.")

    if vocab_size < 16:
        errors.append(f"vocab_size ({vocab_size}) must be >= 16.")
    if hidden_size < 16:
        errors.append(f"hidden_size ({hidden_size}) must be >= 16.")
    if num_layers < 1:
        errors.append(f"num_layers ({num_layers}) must be >= 1.")
    if intermediate_size < 16:
        errors.append(f"intermediate_size ({intermediate_size}) must be >= 16.")
    if context_length < 16:
        errors.append(f"context_length ({context_length}) must be >= 16.")
    if num_heads < 1:
        errors.append(f"num_attention_heads ({num_heads}) must be >= 1.")
    if num_kv_heads < 1:
        errors.append(f"num_key_value_heads ({num_kv_heads}) must be >= 1.")

    if num_heads > 0 and hidden_size % num_heads != 0:
        errors.append(f"hidden_size ({hidden_size}) must be divisible by num_attention_heads ({num_heads}).")
    if num_heads > 0 and num_kv_heads > 0 and num_heads % num_kv_heads != 0:
        errors.append(f"num_attention_heads ({num_heads}) must be divisible by num_key_value_heads ({num_kv_heads}).")

    if num_heads > 0 and hidden_size % num_heads == 0:
        head_dim = hidden_size // num_heads
        if pos_enc == "RoPE" and head_dim % 2 != 0:
            errors.append(f"RoPE requires an even head_dim, got {head_dim} ({hidden_size} / {num_heads}).")

    if normalization not in ("RMSNorm", "LayerNorm"):
        errors.append(f"Unsupported normalization: {normalization!r}.")
    if pos_enc not in ("RoPE", "Learned", "ALiBi", "Sinusoidal"):
        errors.append(f"Unsupported positional_encoding: {pos_enc!r}.")
    if activation not in ("SwiGLU", "GELU", "SiLU"):
        errors.append(f"Unsupported activation: {activation!r}.")
    if attn_mech not in ("causal_sdpa", "manual_causal", "bidirectional_sdpa"):
        errors.append(f"Unsupported attention_mechanism: {attn_mech!r}.")
    if not (0.0 <= dropout <= 0.5):
        errors.append(f"dropout ({dropout}) must be between 0.0 and 0.5.")

    return errors


# --- PyTorch implementation (loaded only when torch is installed) ---
try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    _TORCH_AVAILABLE = True
except ImportError:
    torch = None  # type: ignore
    nn = None  # type: ignore
    F = None  # type: ignore
    _TORCH_AVAILABLE = False


if _TORCH_AVAILABLE:
    class RMSNorm(nn.Module):
        def __init__(self, dim: int, eps: float = 1e-6):
            super().__init__()
            self.eps = eps
            self.weight = nn.Parameter(torch.ones(dim))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            norm = torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + self.eps)
            return (x.float() * norm).type_as(x) * self.weight

    def build_norm(cfg: MedicoConfig) -> nn.Module:
        if cfg.normalization == "RMSNorm":
            return RMSNorm(cfg.hidden_size, cfg.norm_eps)
        return nn.LayerNorm(cfg.hidden_size, eps=cfg.norm_eps)

    def build_sinusoidal_pos_encoding(max_len: int, dim: int, device: torch.device) -> torch.Tensor:
        pe = torch.zeros(max_len, dim, device=device)
        pos = torch.arange(0, max_len, device=device).float().unsqueeze(1)
        div_term = torch.exp(torch.arange(0, dim, 2, device=device).float() * (-math.log(10000.0) / dim))
        pe[:, 0::2] = torch.sin(pos * div_term)
        if dim % 2 == 1:
            pe[:, 1::2] = torch.cos(pos * div_term[:-1])
        else:
            pe[:, 1::2] = torch.cos(pos * div_term)
        return pe.unsqueeze(0)

    def build_alibi_bias(num_heads: int, seq_len: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        def get_slopes(n: int) -> List[float]:
            def slopes_pow2(k: int) -> List[float]:
                start = 2 ** (-(2 ** -(math.log2(k) - 3)))
                ratio = start
                return [start * (ratio ** i) for i in range(k)]

            if math.log2(n).is_integer():
                return slopes_pow2(n)
            closest = 2 ** math.floor(math.log2(n))
            return slopes_pow2(closest) + get_slopes(2 * closest)[0::2][: n - closest]

        slopes = torch.tensor(get_slopes(num_heads), device=device, dtype=dtype).view(1, num_heads, 1, 1)
        pos = torch.arange(seq_len, device=device)
        dist = pos.view(1, -1) - pos.view(-1, 1)  # (seq_len, seq_len)
        bias = slopes * dist.unsqueeze(0).unsqueeze(0).to(dtype)
        causal_mask = torch.triu(torch.ones(seq_len, seq_len, device=device, dtype=torch.bool), diagonal=1)
        bias = bias.masked_fill(causal_mask.unsqueeze(0).unsqueeze(0), float("-inf"))
        return bias

    def apply_rope(q: torch.Tensor, k: torch.Tensor, seq_len: int) -> Tuple[torch.Tensor, torch.Tensor]:
        dim = q.shape[-1]
        device = q.device
        dtype = q.dtype
        inv_freq = 1.0 / (10000.0 ** (torch.arange(0, dim, 2, device=device).float() / dim))
        t = torch.arange(seq_len, device=device).float()
        freqs = torch.outer(t, inv_freq)
        cos = freqs.cos()[None, None, :, :].to(dtype)
        sin = freqs.sin()[None, None, :, :].to(dtype)

        def rotate(x: torch.Tensor) -> torch.Tensor:
            x1, x2 = x[..., ::2], x[..., 1::2]
            return torch.stack((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1).flatten(-2)

        return rotate(q), rotate(k)

    class ConfigurableAttention(nn.Module):
        def __init__(self, cfg: MedicoConfig):
            super().__init__()
            self.cfg = cfg
            self.num_heads = cfg.num_attention_heads
            self.num_kv_heads = cfg.num_key_value_heads
            self.head_dim = cfg.hidden_size // cfg.num_attention_heads
            self.n_rep = self.num_heads // self.num_kv_heads
            self.q_proj = nn.Linear(cfg.hidden_size, self.num_heads * self.head_dim, bias=False)
            self.k_proj = nn.Linear(cfg.hidden_size, self.num_kv_heads * self.head_dim, bias=False)
            self.v_proj = nn.Linear(cfg.hidden_size, self.num_kv_heads * self.head_dim, bias=False)
            self.o_proj = nn.Linear(self.num_heads * self.head_dim, cfg.hidden_size, bias=False)
            self.dropout = cfg.dropout

        def forward(
            self,
            x: torch.Tensor,
            attention_mask: Optional[torch.Tensor] = None,
        ) -> torch.Tensor:
            bsz, seq_len, _ = x.shape
            q = self.q_proj(x).view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
            k = self.k_proj(x).view(bsz, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
            v = self.v_proj(x).view(bsz, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)

            if self.cfg.positional_encoding == "RoPE":
                q, k = apply_rope(q, k, seq_len)

            if self.n_rep > 1:
                k = k.repeat_interleave(self.n_rep, dim=1)
                v = v.repeat_interleave(self.n_rep, dim=1)

            is_causal = self.cfg.family != "encoder_only"
            has_pad_mask = attention_mask is not None
            use_manual = (
                self.cfg.attention_mechanism == "manual_causal"
                or self.cfg.positional_encoding == "ALiBi"
                or has_pad_mask
            )

            if not use_manual and hasattr(F, "scaled_dot_product_attention"):
                out = F.scaled_dot_product_attention(
                    q, k, v,
                    dropout_p=self.dropout if self.training else 0.0,
                    is_causal=is_causal,
                )
            else:
                scale = 1.0 / math.sqrt(self.head_dim)
                scores = torch.matmul(q, k.transpose(-2, -1)) * scale
                if self.cfg.positional_encoding == "ALiBi":
                    scores = scores + build_alibi_bias(self.num_heads, seq_len, x.device, scores.dtype)
                elif is_causal:
                    causal_mask = torch.triu(
                        torch.ones(seq_len, seq_len, device=x.device, dtype=torch.bool),
                        diagonal=1,
                    )
                    scores = scores.masked_fill(causal_mask.unsqueeze(0).unsqueeze(0), float("-inf"))
                if has_pad_mask:
                    assert attention_mask is not None
                    # Mask padded key positions (attention_mask == 0). Shape: (B, 1, 1, S)
                    key_pad = (attention_mask == 0).unsqueeze(1).unsqueeze(2)
                    scores = scores.masked_fill(key_pad, float("-inf"))
                attn_weights = F.softmax(scores.float(), dim=-1)
                # Guard against all-masked rows (fully padded query rows) producing NaN
                attn_weights = torch.nan_to_num(attn_weights, nan=0.0).to(v.dtype)
                if self.training and self.dropout > 0.0:
                    attn_weights = F.dropout(attn_weights, p=self.dropout)
                out = torch.matmul(attn_weights, v)

            out = out.transpose(1, 2).contiguous().view(bsz, seq_len, self.num_heads * self.head_dim)
            return self.o_proj(out)

    class ConfigurableFFN(nn.Module):
        def __init__(self, cfg: MedicoConfig):
            super().__init__()
            self.activation = cfg.activation
            if cfg.activation == "SwiGLU":
                self.gate_proj = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False)
                self.up_proj = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False)
                self.down_proj = nn.Linear(cfg.intermediate_size, cfg.hidden_size, bias=False)
            else:
                self.up_proj = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False)
                self.down_proj = nn.Linear(cfg.intermediate_size, cfg.hidden_size, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            if self.activation == "SwiGLU":
                return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))
            if self.activation == "GELU":
                return self.down_proj(F.gelu(self.up_proj(x)))
            return self.down_proj(F.silu(self.up_proj(x)))

    class TransformerBlock(nn.Module):
        def __init__(self, cfg: MedicoConfig):
            super().__init__()
            self.norm1 = build_norm(cfg)
            self.attn = ConfigurableAttention(cfg)
            self.norm2 = build_norm(cfg)
            self.ffn = ConfigurableFFN(cfg)
            self.drop = nn.Dropout(cfg.dropout)

        def forward(
            self,
            x: torch.Tensor,
            attention_mask: Optional[torch.Tensor] = None,
        ) -> torch.Tensor:
            x = x + self.drop(self.attn(self.norm1(x), attention_mask=attention_mask))
            x = x + self.drop(self.ffn(self.norm2(x)))
            return x

    class MedicoTransformer(nn.Module):
        def __init__(self, cfg: MedicoConfig):
            super().__init__()
            errors = cfg.validate()
            if errors:
                raise ValueError(f"Invalid MedicoConfig: {'; '.join(errors)}")
            self.cfg = cfg
            self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
            self.pos_embed = (
                nn.Embedding(cfg.context_length, cfg.hidden_size)
                if cfg.positional_encoding == "Learned"
                else None
            )
            self.emb_drop = nn.Dropout(cfg.dropout)
            self.layers = nn.ModuleList([TransformerBlock(cfg) for _ in range(cfg.num_layers)])
            self.final_norm = build_norm(cfg)
            out_dim = 2 if cfg.family == "encoder_only" else cfg.vocab_size
            self.lm_head = nn.Linear(cfg.hidden_size, out_dim, bias=False)
            if cfg.tie_embeddings and cfg.family != "encoder_only":
                self.lm_head.weight = self.embed_tokens.weight

        def forward(
            self,
            input_ids: torch.Tensor,
            labels: Optional[torch.Tensor] = None,
            attention_mask: Optional[torch.Tensor] = None,
        ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
            bsz, seq_len = input_ids.shape
            if seq_len > self.cfg.context_length:
                raise ValueError(
                    f"Sequence length ({seq_len}) exceeds configured context_length ({self.cfg.context_length})."
                )
            x = self.embed_tokens(input_ids)
            if self.pos_embed is not None:
                pos = torch.arange(seq_len, device=input_ids.device).unsqueeze(0)
                x = x + self.pos_embed(pos)
            elif self.cfg.positional_encoding == "Sinusoidal":
                pe = build_sinusoidal_pos_encoding(seq_len, self.cfg.hidden_size, input_ids.device)
                x = x + pe.to(x.dtype)
            x = self.emb_drop(x)
            for layer in self.layers:
                x = layer(x, attention_mask=attention_mask)
            x = self.final_norm(x)

            # Separate encoder_only classification from decoder_only causal LM
            if self.cfg.family == "encoder_only":
                if labels is not None and labels.dim() == 1:
                    # Sequence classification: masked mean pooling -> (B, out_dim)
                    if attention_mask is not None:
                        mask_f = attention_mask.unsqueeze(-1).to(x.dtype)
                        denom = mask_f.sum(dim=1).clamp(min=1.0)
                        pooled = (x * mask_f).sum(dim=1) / denom
                    else:
                        pooled = x.mean(dim=1)
                    logits = self.lm_head(pooled)
                    loss = F.cross_entropy(logits, labels, ignore_index=-100)
                    return logits, loss
                logits = self.lm_head(x)
                loss = None
                if labels is not None:
                    # Token classification (no causal shift!)
                    loss = F.cross_entropy(
                        logits.view(-1, logits.size(-1)),
                        labels.view(-1),
                        ignore_index=-100,
                    )
                return logits, loss

            logits = self.lm_head(x)
            loss = None
            if labels is not None:
                shift_logits = logits[:, :-1, :].contiguous()
                shift_labels = labels[:, 1:].contiguous()
                if attention_mask is not None:
                    shift_mask = attention_mask[:, 1:].contiguous()
                    shift_labels = shift_labels.masked_fill(shift_mask == 0, -100)
                loss = F.cross_entropy(
                    shift_logits.view(-1, shift_logits.size(-1)),
                    shift_labels.view(-1),
                    ignore_index=-100,
                )
            return logits, loss

        @torch.no_grad()
        def generate(
            self,
            input_ids: torch.Tensor,
            max_new_tokens: int = 64,
            temperature: float = 0.8,
            top_k: int = 40,
            top_p: float = 0.9,
            eos_token_id: Optional[int] = None,
        ) -> torch.Tensor:
            if self.cfg.family == "encoder_only":
                raise ValueError("Autoregressive generate() is only supported for decoder_only models.")
            self.eval()
            generated = input_ids.clone()
            for _ in range(max(1, min(max_new_tokens, self.cfg.context_length))):
                idx_cond = generated[:, -self.cfg.context_length :]
                logits, _ = self.forward(idx_cond)
                next_logits = logits[:, -1, :]

                if temperature <= 0.0:
                    next_token = torch.argmax(next_logits, dim=-1, keepdim=True)
                else:
                    scaled = next_logits / max(temperature, 1e-5)
                    if top_k > 0 and top_k < scaled.size(-1):
                        v, _ = torch.topk(scaled, top_k)
                        scaled = scaled.masked_fill(scaled < v[:, [-1]], float("-inf"))
                    if 0.0 < top_p < 1.0:
                        sorted_logits, sorted_idx = torch.sort(scaled, descending=True)
                        probs = F.softmax(sorted_logits, dim=-1)
                        cum_probs = torch.cumsum(probs, dim=-1)
                        remove_mask = cum_probs > top_p
                        remove_mask[..., 1:] = remove_mask[..., :-1].clone()
                        remove_mask[..., 0] = False
                        sorted_logits = sorted_logits.masked_fill(remove_mask, float("-inf"))
                        scaled = torch.full_like(scaled, float("-inf")).scatter(1, sorted_idx, sorted_logits)
                    probs = F.softmax(scaled, dim=-1)
                    next_token = torch.multinomial(probs, num_samples=1)

                generated = torch.cat((generated, next_token), dim=1)
                if eos_token_id is not None and bool((next_token == eos_token_id).all()):
                    break
            return generated

        def count_parameters(self) -> int:
            return sum(p.numel() for p in self.parameters())

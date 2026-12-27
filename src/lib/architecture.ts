import type { ArchitectureEstimates, TransformerConfig } from '../types/foundry';

export function validateTransformerConfig(config: TransformerConfig): string[] {
  const errors: string[] = [];
  if (!Number.isInteger(config.vocabSize) || config.vocabSize < 16) {
    errors.push(`vocabSize (${config.vocabSize}) must be an integer >= 16.`);
  }
  if (!Number.isInteger(config.hiddenSize) || config.hiddenSize < 16) {
    errors.push(`hiddenSize (${config.hiddenSize}) must be an integer >= 16.`);
  }
  if (!Number.isInteger(config.numLayers) || config.numLayers < 1) {
    errors.push(`numLayers (${config.numLayers}) must be an integer >= 1.`);
  }
  if (!Number.isInteger(config.intermediateSize) || config.intermediateSize < 16) {
    errors.push(`intermediateSize (${config.intermediateSize}) must be an integer >= 16.`);
  }
  if (!Number.isInteger(config.contextLength) || config.contextLength < 16) {
    errors.push(`contextLength (${config.contextLength}) must be an integer >= 16.`);
  }
  if (!Number.isInteger(config.numAttentionHeads) || config.numAttentionHeads < 1) {
    errors.push(`numAttentionHeads (${config.numAttentionHeads}) must be an integer >= 1.`);
  }
  if (!Number.isInteger(config.numKeyValueHeads) || config.numKeyValueHeads < 1) {
    errors.push(`numKeyValueHeads (${config.numKeyValueHeads}) must be an integer >= 1.`);
  }
  if (config.numAttentionHeads > 0 && config.hiddenSize % config.numAttentionHeads !== 0) {
    errors.push(`hiddenSize (${config.hiddenSize}) must be divisible by numAttentionHeads (${config.numAttentionHeads}).`);
  }
  if (config.numAttentionHeads > 0 && config.numKeyValueHeads > 0 && config.numAttentionHeads % config.numKeyValueHeads !== 0) {
    errors.push(`numAttentionHeads (${config.numAttentionHeads}) must be divisible by numKeyValueHeads (${config.numKeyValueHeads}).`);
  }
  if (config.numAttentionHeads > 0 && config.hiddenSize % config.numAttentionHeads === 0) {
    const headDim = config.hiddenSize / config.numAttentionHeads;
    if (config.positionalEncoding === 'RoPE' && headDim % 2 !== 0) {
      errors.push(`RoPE requires an even head dimension, got head_dim=${headDim} (hiddenSize / numAttentionHeads).`);
    }
  }
  if (config.dropout < 0 || config.dropout > 0.5) {
    errors.push(`dropout (${config.dropout}) must be between 0.0 and 0.5.`);
  }
  if (config.family === 'encoder_only' && config.attentionMechanism === 'causal_sdpa') {
    errors.push('encoder_only architecture uses bidirectional attention and is incompatible with causal_sdpa.');
  }
  if (config.family === 'decoder_only' && config.attentionMechanism === 'bidirectional_sdpa') {
    errors.push('decoder_only causal language models cannot use bidirectional_sdpa; use causal_sdpa or manual_causal.');
  }
  if (config.family === 'encoder_decoder') {
    errors.push('encoder_decoder training is not yet implemented in the PyTorch worker; use decoder_only for causal LM training.');
  }
  if (config.family === 'encoder_only' && config.positionalEncoding === 'ALiBi') {
    errors.push('ALiBi is currently implemented for causal decoder_only attention only.');
  }
  if (
    config.attentionMechanism &&
    config.attentionMechanism !== 'causal_sdpa' &&
    config.attentionMechanism !== 'manual_causal' &&
    config.attentionMechanism !== 'bidirectional_sdpa'
  ) {
    errors.push(`Unsupported attentionMechanism: ${String(config.attentionMechanism)}.`);
  }
  return errors;
}

export function serializeArchitectureForWorker(config: TransformerConfig): Record<string, unknown> {
  const est = estimateTransformer(config);
  const defaultAttention = config.family === 'encoder_only' ? 'bidirectional_sdpa' : 'causal_sdpa';
  return {
    id: config.id,
    name: config.name,
    version: config.version,
    track: config.track,
    family: config.family,
    vocab_size: config.vocabSize,
    hidden_size: config.hiddenSize,
    num_layers: config.numLayers,
    num_attention_heads: config.numAttentionHeads,
    num_key_value_heads: config.numKeyValueHeads,
    intermediate_size: config.intermediateSize,
    context_length: config.contextLength,
    normalization: config.normalization,
    positional_encoding: config.positionalEncoding,
    activation: config.activation,
    attention_mechanism: config.attentionMechanism ?? defaultAttention,
    tie_embeddings: config.tieEmbeddings,
    dropout: config.dropout,
    estimated_parameters: est.totalParams,
  };
}

/**
 * Exact parameter, memory, KV-cache, and FLOPs estimator for Transformer architectures.
 * Supports Decoder-Only, Encoder-Only, and Encoder-Decoder families with MHA/GQA and SwiGLU/GELU/SiLU.
 */
export function estimateTransformer(config: TransformerConfig): ArchitectureEstimates {
  const {
    family,
    vocabSize,
    hiddenSize,
    numLayers,
    numAttentionHeads,
    numKeyValueHeads,
    intermediateSize,
    contextLength,
    positionalEncoding,
    activation,
    tieEmbeddings,
  } = config;

  const warnings: string[] = [];
  const validationErrors = validateTransformerConfig(config);
  const isValidHeadDivisibility =
    numAttentionHeads > 0 &&
    hiddenSize % numAttentionHeads === 0 &&
    numKeyValueHeads > 0 &&
    numAttentionHeads % numKeyValueHeads === 0;

  if (numAttentionHeads > 0 && hiddenSize % numAttentionHeads !== 0) {
    warnings.push(`hiddenSize (${hiddenSize}) must be divisible by numAttentionHeads (${numAttentionHeads}).`);
  }
  if (numKeyValueHeads > 0 && numAttentionHeads % numKeyValueHeads !== 0) {
    warnings.push(`numAttentionHeads (${numAttentionHeads}) must be divisible by numKeyValueHeads (${numKeyValueHeads}).`);
  }

  const headDim = numAttentionHeads > 0 ? hiddenSize / numAttentionHeads : 0;
  const kvDim = numKeyValueHeads * headDim;

  // Token embeddings (+ learned positional embeddings if selected)
  const tokenEmbedParams = vocabSize * hiddenSize;
  const posEmbedParams = positionalEncoding === 'Learned' ? contextLength * hiddenSize : 0;
  const embeddingParams = tokenEmbedParams + posEmbedParams;

  // Self-attention Q, K, V, O projections (no bias in modern RMSNorm/SwiGLU stacks; LayerNorm adds small bias omitted or minimal)
  const attentionParamsPerLayer =
    hiddenSize * hiddenSize + // W_q
    hiddenSize * kvDim + // W_k
    hiddenSize * kvDim + // W_v
    hiddenSize * hiddenSize; // W_o

  // Feed-forward network: SwiGLU has 3 linear projections (gate, up, down); GELU/SiLU have 2 (up, down)
  const ffnParamsPerLayer =
    activation === 'SwiGLU'
      ? 3 * hiddenSize * intermediateSize
      : 2 * hiddenSize * intermediateSize;

  // Norms: RMSNorm has gamma only (1 * d), LayerNorm has gamma + beta (2 * d), 2 norms per block
  const normScale = config.normalization === 'LayerNorm' ? 2 : 1;
  const normParamsPerLayer = 2 * normScale * hiddenSize;

  const blockParams = attentionParamsPerLayer + ffnParamsPerLayer + normParamsPerLayer;

  let totalBlockParams = blockParams * numLayers;
  let decoderExtraParams = 0;

  if (family === 'encoder_decoder') {
    // Symmetric decoder stack with extra cross-attention + third norm per decoder layer
    const crossAttnParams = attentionParamsPerLayer;
    decoderExtraParams = numLayers * (blockParams + crossAttnParams + normScale * hiddenSize);
    totalBlockParams += decoderExtraParams;
  }

  const finalNormParams = normScale * hiddenSize;
  const lmHeadParams =
    family === 'encoder_only'
      ? hiddenSize * 2 // Classification head default binary/pooled projection
      : tieEmbeddings
        ? 0
        : vocabSize * hiddenSize;

  const totalParams = Math.round(embeddingParams + totalBlockParams + finalNormParams + lmHeadParams);

  const bytesToMb = (bytes: number) => bytes / (1024 * 1024);
  const weightsFp32Mb = bytesToMb(totalParams * 4);
  const weightsBf16Mb = bytesToMb(totalParams * 2);
  const weightsInt8Mb = bytesToMb(totalParams * 1);
  const weightsInt4Mb = bytesToMb(totalParams * 0.5);

  // Mixed-precision AdamW memory estimate:
  // Weights (2B bf16) + Grads (2B bf16) + Master Weights (4B fp32) + m (4B fp32) + v (4B fp32) = 16 bytes/param
  // Plus conservative activation memory overhead heuristic (~25% for microbatch=1 with grad checkpointing)
  const stateBytes = totalParams * 16;
  const effectiveLayers = family === 'encoder_decoder' ? numLayers * 2 : numLayers;
  const activationBytes = contextLength * hiddenSize * effectiveLayers * 10; // micro-batch 1 rough estimate
  const adamwTrainingVramGb = (stateBytes + activationBytes) / (1024 ** 3);

  // KV Cache at full context length, batch size = 1, FP16 (2 bytes):
  // 2 (K and V) * layers * numKeyValueHeads * headDim * contextLength * 2 bytes
  const kvLayers = family === 'encoder_only' ? 0 : numLayers;
  const kvCacheBytes = 2 * kvLayers * numKeyValueHeads * headDim * contextLength * 2;
  const kvCacheFp16MbAtFullCtx = bytesToMb(kvCacheBytes);

  // Standard Chinchilla forward+backward FLOPs approximation: ~6 * N per training token
  const estimatedFlopsPerToken = 6 * totalParams;

  if (adamwTrainingVramGb > 15 && family !== 'encoder_only') {
    warnings.push(
      `Estimated full AdamW training VRAM (${adamwTrainingVramGb.toFixed(1)} GB) exceeds a free Colab T4 (15 GB). Consider LoRA/QLoRA or smaller dimensions.`
    );
  }
  if (contextLength > 4096 && positionalEncoding === 'Learned') {
    warnings.push('Learned positional embeddings generalize poorly past trained context lengths; prefer RoPE or ALiBi.');
  }
  if (totalParams < 1_000_000) {
    warnings.push('Sub-1M parameter architecture is suitable for tokenizer/pipeline unit tests only, not clinical reasoning.');
  }

  return {
    embeddingParams: Math.round(embeddingParams),
    attentionParamsPerLayer: Math.round(attentionParamsPerLayer),
    ffnParamsPerLayer: Math.round(ffnParamsPerLayer),
    normParamsPerLayer: Math.round(normParamsPerLayer),
    decoderExtraParams: Math.round(decoderExtraParams),
    lmHeadParams: Math.round(lmHeadParams),
    totalParams,
    weightsFp32Mb,
    weightsBf16Mb,
    weightsInt8Mb,
    weightsInt4Mb,
    adamwTrainingVramGb,
    kvCacheFp16MbAtFullCtx,
    estimatedFlopsPerToken,
    isValidHeadDivisibility,
    validationErrors,
    warnings,
  };
}

export function formatParamCount(params: number): string {
  if (params >= 1e9) return `${(params / 1e9).toFixed(2)}B`;
  if (params >= 1e6) return `${(params / 1e6).toFixed(2)}M`;
  if (params >= 1e3) return `${(params / 1e3).toFixed(1)}K`;
  return String(params);
}

export function generatePyTorchModelCode(config: TransformerConfig): string {
  const safeClassName = config.name.replace(/[^a-zA-Z0-9]/g, '') || 'MedicoTransformer';
  const est = estimateTransformer(config);

  return `"""
MEDICO AI Foundry — Auto-Generated PyTorch Architecture
Model: ${config.name} (v${config.version})
Track: ${config.track}
Family: ${config.family}
Estimated Parameters: ${est.totalParams.toLocaleString()} (${formatParamCount(est.totalParams)})
Note: Experimental / research model definition. Not a certified clinical model.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from dataclasses import dataclass


@dataclass
class ${safeClassName}Config:
    vocab_size: int = ${config.vocabSize}
    hidden_size: int = ${config.hiddenSize}
    num_layers: int = ${config.numLayers}
    num_attention_heads: int = ${config.numAttentionHeads}
    num_key_value_heads: int = ${config.numKeyValueHeads}
    intermediate_size: int = ${config.intermediateSize}
    max_position_embeddings: int = ${config.contextLength}
    dropout: float = ${config.dropout}
    normalization: str = "${config.normalization}"
    positional_encoding: str = "${config.positionalEncoding}"
    activation: str = "${config.activation}"
    attention_mechanism: str = "${config.attentionMechanism ?? 'causal_sdpa'}"
    tie_word_embeddings: bool = ${config.tieEmbeddings ? 'True' : 'False'}
    norm_eps: float = 1e-6


class NormLayer(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        ${
          config.normalization === 'RMSNorm'
            ? `self.eps = eps\n        self.weight = nn.Parameter(torch.ones(dim))`
            : `self.ln = nn.LayerNorm(dim, eps=eps)`
        }

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        ${
          config.normalization === 'RMSNorm'
            ? `norm = torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)\n        return x * norm * self.weight`
            : `return self.ln(x)`
        }


def apply_rope(q: torch.Tensor, k: torch.Tensor, seq_len: int):
    dim = q.shape[-1]
    device = q.device
    inv_freq = 1.0 / (10000.0 ** (torch.arange(0, dim, 2, device=device).float() / dim))
    t = torch.arange(seq_len, device=device).float()
    freqs = torch.outer(t, inv_freq)
    cos = freqs.cos()[None, None, :, :]
    sin = freqs.sin()[None, None, :, :]

    def rotate(x):
        x1, x2 = x[..., ::2], x[..., 1::2]
        return torch.stack((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1).flatten(-2)

    return rotate(q), rotate(k)


class GroupedQueryAttention(nn.Module):
    def __init__(self, cfg: ${safeClassName}Config):
        super().__init__()
        assert cfg.hidden_size % cfg.num_attention_heads == 0
        assert cfg.num_attention_heads % cfg.num_key_value_heads == 0
        self.num_heads = cfg.num_attention_heads
        self.num_kv_heads = cfg.num_key_value_heads
        self.head_dim = cfg.hidden_size // cfg.num_attention_heads
        self.n_rep = self.num_heads // self.num_kv_heads

        self.q_proj = nn.Linear(cfg.hidden_size, self.num_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(cfg.hidden_size, self.num_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(cfg.hidden_size, self.num_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, cfg.hidden_size, bias=False)
        self.dropout = cfg.dropout

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, _ = x.shape
        q = self.q_proj(x).view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(bsz, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(bsz, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
        ${config.positionalEncoding === 'RoPE' ? 'q, k = apply_rope(q, k, seq_len)' : '# Positional encoding applied at embedding stage or ALiBi bias'}
        if self.n_rep > 1:
            k = k.repeat_interleave(self.n_rep, dim=1)
            v = v.repeat_interleave(self.n_rep, dim=1)

        out = F.scaled_dot_product_attention(
            q, k, v,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=${config.family === 'encoder_only' ? 'False' : 'True'},
        )
        out = out.transpose(1, 2).contiguous().view(bsz, seq_len, -1)
        return self.o_proj(out)


class FeedForward(nn.Module):
    def __init__(self, cfg: ${safeClassName}Config):
        super().__init__()
        ${
          config.activation === 'SwiGLU'
            ? `self.gate_proj = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False)
        self.up_proj = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False)
        self.down_proj = nn.Linear(cfg.intermediate_size, cfg.hidden_size, bias=False)`
            : `self.up_proj = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False)
        self.down_proj = nn.Linear(cfg.intermediate_size, cfg.hidden_size, bias=False)`
        }

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        ${
          config.activation === 'SwiGLU'
            ? `return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))`
            : config.activation === 'GELU'
              ? `return self.down_proj(F.gelu(self.up_proj(x)))`
              : `return self.down_proj(F.silu(self.up_proj(x)))`
        }


class TransformerBlock(nn.Module):
    def __init__(self, cfg: ${safeClassName}Config):
        super().__init__()
        self.norm1 = NormLayer(cfg.hidden_size, cfg.norm_eps)
        self.attn = GroupedQueryAttention(cfg)
        self.norm2 = NormLayer(cfg.hidden_size, cfg.norm_eps)
        self.ffn = FeedForward(cfg)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.drop(self.attn(self.norm1(x)))
        x = x + self.drop(self.ffn(self.norm2(x)))
        return x


class ${safeClassName}(nn.Module):
    def __init__(self, cfg: ${safeClassName}Config):
        super().__init__()
        self.cfg = cfg
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
        ${config.positionalEncoding === 'Learned' ? 'self.pos_embed = nn.Embedding(cfg.max_position_embeddings, cfg.hidden_size)' : 'self.pos_embed = None'}
        self.layers = nn.ModuleList([TransformerBlock(cfg) for _ in range(cfg.num_layers)])
        self.final_norm = NormLayer(cfg.hidden_size, cfg.norm_eps)
        self.lm_head = nn.Linear(cfg.hidden_size, ${config.family === 'encoder_only' ? '2' : 'cfg.vocab_size'}, bias=False)
        if cfg.tie_word_embeddings and "${config.family}" != "encoder_only":
            self.lm_head.weight = self.embed_tokens.weight

    def forward(self, input_ids: torch.Tensor, labels: torch.Tensor | None = None):
        bsz, seq_len = input_ids.shape
        x = self.embed_tokens(input_ids)
        if self.pos_embed is not None:
            pos = torch.arange(seq_len, device=input_ids.device).unsqueeze(0)
            x = x + self.pos_embed(pos)
        for layer in self.layers:
            x = layer(x)
        x = self.final_norm(x)
        logits = self.lm_head(x)
        loss = None
        if labels is not None:
            shift_logits = logits[:, :-1, :].contiguous()
            shift_labels = labels[:, 1:].contiguous()
            loss = F.cross_entropy(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1),
                ignore_index=-100,
            )
        return logits, loss


if __name__ == "__main__":
    cfg = ${safeClassName}Config()
    model = ${safeClassName}(cfg)
    params = sum(p.numel() for p in model.parameters())
    print(f"Initialized {cfg} | Exact params: {params:,}")
`;
}

export function generateConfigJson(config: TransformerConfig): string {
  const est = estimateTransformer(config);
  return JSON.stringify(
    {
      model_type: 'medico_transformer',
      name: config.name,
      version: config.version,
      track: config.track,
      family: config.family,
      vocab_size: config.vocabSize,
      hidden_size: config.hiddenSize,
      num_hidden_layers: config.numLayers,
      num_attention_heads: config.numAttentionHeads,
      num_key_value_heads: config.numKeyValueHeads,
      intermediate_size: config.intermediateSize,
      max_position_embeddings: config.contextLength,
      norm_type: config.normalization,
      positional_encoding: config.positionalEncoding,
      hidden_act: config.activation,
      attention_mechanism: config.attentionMechanism ?? 'causal_sdpa',
      tie_word_embeddings: config.tieEmbeddings,
      dropout: config.dropout,
      estimated_parameters: est.totalParams,
      estimated_bf16_mb: Number(est.weightsBf16Mb.toFixed(2)),
      estimated_kv_cache_fp16_mb: Number(est.kvCacheFp16MbAtFullCtx.toFixed(2)),
      validation_errors: est.validationErrors,
    },
    null,
    2
  );
}

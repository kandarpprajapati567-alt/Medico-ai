import test from 'node:test';
import assert from 'node:assert/strict';
import {
  estimateTransformer,
  formatParamCount,
  generatePyTorchModelCode,
  serializeArchitectureForWorker,
  validateTransformerConfig,
} from './architecture';
import type { TransformerConfig } from '../types/foundry';

const baseConfig: TransformerConfig = {
  id: 'arch-test',
  name: 'MEDICO-Mini-Test',
  version: '0.1.0',
  track: 'MEDICO-LM-Research',
  family: 'decoder_only',
  vocabSize: 32000,
  hiddenSize: 512,
  numLayers: 8,
  numAttentionHeads: 8,
  numKeyValueHeads: 4,
  intermediateSize: 1408,
  contextLength: 2048,
  normalization: 'RMSNorm',
  positionalEncoding: 'RoPE',
  activation: 'SwiGLU',
  attentionMechanism: 'causal_sdpa',
  tieEmbeddings: true,
  dropout: 0.05,
  notes: 'Unit test config',
  createdAt: '2026-12-01T00:00:00Z',
  updatedAt: '2026-12-01T00:00:00Z',
};

test('calculates exact parameter counts for tied vs untied decoder-only model', () => {
  const tied = estimateTransformer(baseConfig);
  const untied = estimateTransformer({ ...baseConfig, tieEmbeddings: false });

  assert.equal(tied.isValidHeadDivisibility, true);
  assert.deepEqual(tied.validationErrors, []);
  assert.equal(tied.lmHeadParams, 0);
  assert.equal(untied.lmHeadParams, 32000 * 512);
  assert.equal(untied.totalParams - tied.totalParams, 32000 * 512);
  assert.ok(tied.kvCacheFp16MbAtFullCtx > 0);
  assert.ok(tied.weightsBf16Mb < tied.weightsFp32Mb);
});

test('flags invalid head divisibility, odd RoPE head dim, dropout, and unsupported families', () => {
  const invalidHead = estimateTransformer({ ...baseConfig, numAttentionHeads: 7 });
  assert.equal(invalidHead.isValidHeadDivisibility, false);
  assert.ok(invalidHead.warnings.length > 0);
  assert.ok(invalidHead.validationErrors.length > 0);

  const oddRope = validateTransformerConfig({
    ...baseConfig,
    hiddenSize: 100,
    numAttentionHeads: 4,
    numKeyValueHeads: 4,
    positionalEncoding: 'RoPE',
  });
  assert.ok(oddRope.some((e) => e.includes('RoPE')));

  const badDropout = validateTransformerConfig({ ...baseConfig, dropout: 0.8 });
  assert.ok(badDropout.some((e) => e.includes('dropout')));

  const encDec = validateTransformerConfig({ ...baseConfig, family: 'encoder_decoder' });
  assert.ok(encDec.some((e) => e.includes('encoder_decoder')));

  const encCausal = validateTransformerConfig({
    ...baseConfig,
    family: 'encoder_only',
    attentionMechanism: 'causal_sdpa',
  });
  assert.ok(encCausal.some((e) => e.includes('bidirectional')));
});

test('serializes architecture for Python worker and generates PyTorch class code', () => {
  assert.equal(formatParamCount(45_200_000), '45.20M');
  assert.equal(formatParamCount(7_000_000_000), '7.00B');

  const serialized = serializeArchitectureForWorker({
    ...baseConfig,
    attentionMechanism: 'manual_causal',
  });
  assert.equal(serialized.hidden_size, 512);
  assert.equal(serialized.num_layers, 8);
  assert.equal(serialized.attention_mechanism, 'manual_causal');
  assert.equal(serialized.positional_encoding, 'RoPE');
  assert.equal(serialized.activation, 'SwiGLU');

  const code = generatePyTorchModelCode(baseConfig);
  assert.ok(code.includes('class MEDICOMiniTest(nn.Module)'));
  assert.ok(code.includes('GroupedQueryAttention'));
  assert.ok(code.includes('apply_rope'));
  assert.ok(code.includes('attention_mechanism: str = "causal_sdpa"'));
});

test('enforces bidirectional_sdpa on encoder_only and rejects it on decoder_only', () => {
  const encValid = validateTransformerConfig({
    ...baseConfig,
    family: 'encoder_only',
    attentionMechanism: 'bidirectional_sdpa',
  });
  assert.deepEqual(encValid, []);

  const decInvalid = validateTransformerConfig({
    ...baseConfig,
    family: 'decoder_only',
    attentionMechanism: 'bidirectional_sdpa',
  });
  assert.ok(decInvalid.some((e) => e.includes('bidirectional_sdpa')));

  const encSerialized = serializeArchitectureForWorker({
    ...baseConfig,
    family: 'encoder_only',
    attentionMechanism: undefined,
  });
  assert.equal(encSerialized.attention_mechanism, 'bidirectional_sdpa');
});


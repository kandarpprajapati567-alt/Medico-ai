import test from 'node:test';
import assert from 'node:assert/strict';
import { estimateTransformer, formatParamCount, generatePyTorchModelCode } from './architecture';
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
  assert.equal(tied.lmHeadParams, 0);
  assert.equal(untied.lmHeadParams, 32000 * 512);
  assert.equal(untied.totalParams - tied.totalParams, 32000 * 512);
  assert.ok(tied.kvCacheFp16MbAtFullCtx > 0);
  assert.ok(tied.weightsBf16Mb < tied.weightsFp32Mb);
});

test('flags invalid head divisibility', () => {
  const invalid = estimateTransformer({ ...baseConfig, numAttentionHeads: 7 });
  assert.equal(invalid.isValidHeadDivisibility, false);
  assert.ok(invalid.warnings.length > 0);
});

test('generates syntactically valid PyTorch class code and formats param count', () => {
  assert.equal(formatParamCount(45_200_000), '45.20M');
  assert.equal(formatParamCount(7_000_000_000), '7.00B');
  const code = generatePyTorchModelCode(baseConfig);
  assert.ok(code.includes('class MEDICOMiniTest(nn.Module)'));
  assert.ok(code.includes('GroupedQueryAttention'));
  assert.ok(code.includes('apply_rope'));
});

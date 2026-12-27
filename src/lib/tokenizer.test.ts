import test from 'node:test';
import assert from 'node:assert/strict';
import { trainBpeTokenizer, encodeWithTokenizer, DEFAULT_MULTILINGUAL_CORPUS } from './tokenizer';

test('trains BPE merges and roundtrips English + Hindi + Gujarati text', () => {
  const tok = trainBpeTokenizer(DEFAULT_MULTILINGUAL_CORPUS, 60);
  assert.ok(tok.merges.length > 0);
  assert.ok(tok.vocab.length > tok.specialTokens.length);

  const sample = 'Patient fever रोगी बुखार';
  const result = encodeWithTokenizer(sample, tok);
  assert.ok(result.tokenCount > 0);
  assert.ok(result.tokenCount <= sample.length);
  assert.equal(result.scriptCounts.latin > 0, true);
  assert.equal(result.scriptCounts.devanagari > 0, true);
  assert.equal(result.decoded.trim(), sample);
});

test('handles unknown characters honestly without silent fabrication', () => {
  const tok = trainBpeTokenizer('hello world', 10);
  const res = encodeWithTokenizer('hello Ω', tok);
  assert.ok(res.unknownCount >= 1);
});

import test from 'node:test';
import assert from 'node:assert/strict';
import {
  DEFAULT_MULTILINGUAL_CORPUS,
  decodeTokenIds,
  deserializeTokenizer,
  encodeWithContextWindow,
  encodeWithTokenizer,
  estimateTokenCount,
  serializeTokenizer,
  trainBpeTokenizer,
} from './tokenizer';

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
  assert.equal(decodeTokenIds(result.tokenIds, tok), sample);
});

test('handles unknown characters honestly without silent fabrication', () => {
  const tok = trainBpeTokenizer('hello world', 10);
  const res = encodeWithTokenizer('hello Ω', tok);
  assert.ok(res.unknownCount >= 1);
});

test('serializes/deserializes tokenizer identically and rejects corrupted mappings', () => {
  const tok = trainBpeTokenizer(DEFAULT_MULTILINGUAL_CORPUS, 40, 'Roundtrip BPE');
  const json = serializeTokenizer(tok);
  const restored = deserializeTokenizer(json);
  assert.equal(restored.name, 'Roundtrip BPE');
  assert.deepEqual(restored.merges, tok.merges);

  const sample = 'Hemoglobin 13.4 g/dL HbA1c 6.8%';
  assert.deepEqual(
    encodeWithTokenizer(sample, restored).tokenIds,
    encodeWithTokenizer(sample, tok).tokenIds
  );

  assert.throws(() => deserializeTokenizer({ vocab: ['a'], specialTokens: ['<pad>'], merges: [], tokenToId: {} }));
  const broken = JSON.parse(json);
  broken.tokenToId[broken.vocab[0]] = 999;
  assert.throws(() => deserializeTokenizer(broken));
});

test('encodes with context window padding, truncation, and attention mask', () => {
  const tok = trainBpeTokenizer(DEFAULT_MULTILINGUAL_CORPUS, 40);
  const shortText = 'fever';
  const padded = encodeWithContextWindow(shortText, tok, { maxLength: 16, pad: true, truncate: true });
  assert.equal(padded.inputIds.length, 16);
  assert.equal(padded.attentionMask.length, 16);
  assert.equal(padded.truncated, false);
  assert.ok(padded.paddedCount > 0);
  assert.equal(padded.inputIds[0], tok.tokenToId['<bos>']);
  assert.equal(padded.attentionMask[15], 0);
  assert.equal(padded.inputIds[15], tok.tokenToId['<pad>']);

  const longText = 'Patient presents with persistent fever and dry cough for 4 days. Blood pressure 122/78 mmHg.';
  const truncated = encodeWithContextWindow(longText, tok, { maxLength: 10, pad: true, truncate: true });
  assert.equal(truncated.inputIds.length, 10);
  assert.equal(truncated.truncated, true);
  assert.equal(truncated.paddedCount, 0);
  assert.equal(truncated.inputIds[9], tok.tokenToId['<eos>']);
  assert.ok(estimateTokenCount(longText, tok) > 8);
});

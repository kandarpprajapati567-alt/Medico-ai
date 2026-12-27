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
  verifyTokenizerModelCompatibility,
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

test('verifies tokenizer/model compatibility and token ID embedding bounds', () => {
  const tok = trainBpeTokenizer(DEFAULT_MULTILINGUAL_CORPUS, 60, 'Compat BPE');
  const exactSize = tok.vocab.length;

  // All encoded IDs across EN/HI/GU + special tokens must lie strictly in [0, exactSize)
  const samples = [
    'Patient fever 102 F, BP 122/78 mmHg.',
    'रोगी को बुखार और सूखी खांसी है।',
    'દર્દીને તાવ અને સૂકી ખાંસી છે.',
    'Unknown symbols Ω § ¶',
  ];
  for (const s of samples) {
    const win = encodeWithContextWindow(s, tok, { maxLength: 64, pad: true, truncate: true });
    for (const id of win.inputIds) {
      assert.ok(Number.isInteger(id) && id >= 0 && id < exactSize, `Token ID ${id} out of bounds [0, ${exactSize})`);
    }
  }

  // Exact match passes even with strictExact
  const exact = verifyTokenizerModelCompatibility(tok, exactSize, { strictExact: true });
  assert.equal(exact.compatible, true);
  assert.equal(exact.exactVocabMatch, true);
  assert.equal(exact.unusedEmbeddingSlots, 0);
  assert.deepEqual(exact.errors, []);

  // Larger model vocab (e.g., 32000 research config) passes with warning, fails under strictExact
  const padded = verifyTokenizerModelCompatibility(tok, 32000, { strictExact: false });
  assert.equal(padded.compatible, true);
  assert.equal(padded.exactVocabMatch, false);
  assert.equal(padded.unusedEmbeddingSlots, 32000 - exactSize);
  assert.ok(padded.warnings.some((w) => w.includes('Padded embeddings')));

  const paddedStrict = verifyTokenizerModelCompatibility(tok, 32000, { strictExact: true });
  assert.equal(paddedStrict.compatible, false);
  assert.ok(paddedStrict.errors.some((e) => e.includes('Strict vocab equality')));

  // Smaller model vocab fails loudly (refuses silent embedding resize)
  const tooSmall = verifyTokenizerModelCompatibility(tok, Math.max(16, exactSize - 10), { strictExact: false });
  assert.equal(tooSmall.compatible, false);
  assert.ok(tooSmall.errors.some((e) => e.includes('Refusing to silently resize')));
});


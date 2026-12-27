import test from 'node:test';
import assert from 'node:assert/strict';
import {
  cleanDedupeAndAnalyze,
  detectLanguageScript,
  parseRawInput,
  scanPhiPatterns,
  splitDatasetDeterministically,
} from './dataPipeline';

test('detects English, Hindi Devanagari, Gujarati, and mixed scripts', () => {
  assert.equal(detectLanguageScript('Blood pressure is normal today'), 'en');
  assert.equal(detectLanguageScript('रोगी को तीन दिन से बुखार है'), 'hi');
  assert.equal(detectLanguageScript('દર્દીને તાવ અને ખાંસી છે'), 'gu');
  assert.equal(detectLanguageScript('Hemoglobin 13.4 रोगी सामान्य है'), 'mixed');
});

test('detects synthetic PHI patterns', () => {
  const hits = scanPhiPatterns('Email test@example.com phone 9876543210 id 1234-5678-9012');
  const types = new Set(hits.map((h) => h.type));
  assert.ok(types.has('Email'));
  assert.ok(types.has('India Phone'));
  assert.ok(types.has('Aadhaar-like 12-digit ID'));
});

test('parses JSONL, deduplicates, and produces leakage-free deterministic split', () => {
  const raw = [
    '{"instruction":"Explain HbA1c","input":"6.8%","output":"Indicates elevated average glucose."}',
    '{"instruction":"Explain HbA1c","input":"6.8%","output":"Indicates elevated average glucose."}',
    '{"instruction":"रक्तचाप समझाइए","input":"120/80","output":"सामान्य रक्तचाप"}',
    '{"instruction":"Explain CBC","input":"Hb 13.5","output":"Within normal reference range"}',
    '{"instruction":"Explain LDL","input":"110","output":"Borderline near optimal"}',
    '{"instruction":"Explain TSH","input":"2.5","output":"Normal thyroid level"}',
  ].join('\n');

  const parsed = parseRawInput(raw, 'jsonl');
  assert.equal(parsed.invalidRows, 0);
  const { cleaned, report } = cleanDedupeAndAnalyze(parsed.rows);
  assert.equal(report.duplicatesRemoved, 1);
  assert.equal(cleaned.length, 5);
  assert.ok(report.languages.en >= 3);
  assert.ok(report.languages.hi >= 1);

  const splitA = splitDatasetDeterministically(cleaned, 0.6, 0.2, 123);
  const splitB = splitDatasetDeterministically(cleaned, 0.6, 0.2, 123);
  assert.deepEqual(splitA, splitB);
  assert.equal(splitA.leakageCount, 0);
  assert.equal(splitA.train.length + splitA.val.length + splitA.test.length, 5);
});

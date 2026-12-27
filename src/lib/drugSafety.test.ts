import test from 'node:test';
import assert from 'node:assert/strict';
import { runDeterministicDrugCheck } from './drugSafety';

test('detects duplicate paracetamol brand therapy, herb-drug, major interaction, and allergy', () => {
  const result = runDeterministicDrugCheck(
    ['Warfarin 5mg', 'Crocin 500', 'Dolo-650', 'Ibuprofen 400', 'Ashwagandha', 'Amoxicillin'],
    ['Penicillin']
  );

  const types = new Set(result.alerts.map((a) => a.type));
  assert.ok(types.has('duplicate_therapy'));
  assert.ok(types.has('interaction'));
  assert.ok(types.has('herb_drug_interaction'));
  assert.ok(types.has('allergy_alert'));
  assert.ok(result.alerts.every((a) => a.sourceRef.length > 0));
});

test('returns zero alerts for clean non-interacting regimen', () => {
  const result = runDeterministicDrugCheck(['Metformin 500mg', 'Omeprazole 20mg'], ['Sulfa']);
  assert.equal(result.alerts.length, 0);
  assert.equal(result.identifiedDrugs.length, 2);
});

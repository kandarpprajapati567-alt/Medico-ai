import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import {
  computeSha256,
  readCheckpointManifest,
  readCheckpointWeightsPath,
  resolveConfinedPath,
  saveCheckpointArtifact,
} from './artifacts';

test('computes real SHA-256 from uploaded bytes and stores verified manifest', () => {
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'medico-art-'));
  try {
    const payload = Buffer.from('REAL_CHECKPOINT_BYTES_FOR_HASH_TEST_0123456789');
    const expected = computeSha256(payload);

    const manifest = saveCheckpointArtifact({
      checkpointId: 'ckpt-unit-1',
      jobId: 'job-unit-1',
      step: 10,
      epoch: 1,
      format: 'pytorch_pt',
      bytes: payload,
      workerReportedSha256: expected,
      architectureConfig: { hidden_size: 128, num_layers: 2 },
      baseDir: tmpDir,
    });

    assert.equal(manifest.serverComputedSha256, expected);
    assert.equal(manifest.checksumVerifiedByServer, true);
    assert.equal(manifest.sizeBytes, payload.length);

    const loaded = readCheckpointManifest('ckpt-unit-1', tmpDir);
    assert.ok(loaded);
    assert.equal(loaded.serverComputedSha256, expected);

    const weightsPath = readCheckpointWeightsPath('ckpt-unit-1', 'pytorch_pt', tmpDir);
    assert.ok(weightsPath);
    assert.deepEqual(fs.readFileSync(weightsPath), payload);
  } finally {
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
});

test('rejects mismatched worker SHA-256 and empty uploads', () => {
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'medico-art-'));
  try {
    assert.throws(
      () =>
        saveCheckpointArtifact({
          checkpointId: 'ckpt-bad-sha',
          jobId: 'job-1',
          step: 1,
          epoch: 1,
          format: 'pytorch_pt',
          bytes: Buffer.from('actual bytes'),
          workerReportedSha256: '0000000000000000000000000000000000000000000000000000000000000000',
          baseDir: tmpDir,
        }),
      /SHA-256 mismatch/
    );

    assert.throws(
      () =>
        saveCheckpointArtifact({
          checkpointId: 'ckpt-empty',
          jobId: 'job-1',
          step: 1,
          epoch: 1,
          format: 'pytorch_pt',
          bytes: Buffer.alloc(0),
          baseDir: tmpDir,
        }),
      /empty/
    );
  } finally {
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
});

test('blocks path traversal attempts in artifact IDs and paths', () => {
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'medico-art-'));
  try {
    assert.throws(() => resolveConfinedPath('../escape.pt', tmpDir), /traversal/);
    assert.throws(() => readCheckpointManifest('../secret', tmpDir), /Invalid artifact identifier/);
    assert.throws(() => readCheckpointWeightsPath('foo/bar', 'pytorch_pt', tmpDir), /Invalid artifact identifier/);
  } finally {
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
});

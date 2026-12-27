import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import {
  computeSha256,
  finalizeChunkedUpload,
  getChunkedUploadStatus,
  initChunkedUpload,
  readCheckpointManifest,
  readCheckpointWeightsPath,
  resolveConfinedPath,
  saveCheckpointArtifact,
  writeUploadChunk,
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

test('supports resumable chunked uploads with SHA-256 checks and cleanup', () => {
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'medico-chunk-'));
  const uploadsRoot = path.join(tmpDir, 'uploads');
  const checkpointsRoot = path.join(tmpDir, 'checkpoints');
  try {
    const chunkSize = 64 * 1024;
    const part0 = Buffer.alloc(chunkSize, 0x41);
    const part1 = Buffer.alloc(chunkSize, 0x42);
    const part2 = Buffer.alloc(12345, 0x43);
    const fullBytes = Buffer.concat([part0, part1, part2]);
    const fullSha = computeSha256(fullBytes);

    const session = initChunkedUpload({
      uploadId: 'upl-unit-test-1',
      jobId: 'job-chunk-1',
      step: 20,
      epoch: 1,
      format: 'pytorch_pt',
      totalBytes: fullBytes.length,
      chunkSizeBytes: chunkSize,
      workerReportedSha256: fullSha,
      uploadsRoot,
    });
    assert.equal(session.totalChunks, 3);
    assert.deepEqual(session.receivedChunks, []);

    // Reject bad chunk SHA-256
    assert.throws(
      () =>
        writeUploadChunk({
          uploadId: session.uploadId,
          chunkIndex: 0,
          bytes: part0,
          chunkSha256: '0000000000000000000000000000000000000000000000000000000000000000',
          uploadsRoot,
        }),
      /SHA-256 mismatch/
    );

    // Upload out of order: chunk 2 then chunk 0
    writeUploadChunk({ uploadId: session.uploadId, chunkIndex: 2, bytes: part2, chunkSha256: computeSha256(part2), uploadsRoot });
    writeUploadChunk({ uploadId: session.uploadId, chunkIndex: 0, bytes: part0, chunkSha256: computeSha256(part0), uploadsRoot });

    const midStatus = getChunkedUploadStatus(session.uploadId, uploadsRoot);
    assert.deepEqual(midStatus.receivedChunks, [0, 2]);

    // Reject finalize with missing chunk 1
    assert.throws(
      () =>
        finalizeChunkedUpload({
          uploadId: session.uploadId,
          checkpointId: 'ckpt-chunk-final',
          uploadsRoot,
          baseDir: checkpointsRoot,
        }),
      /missing chunk indices 1/
    );

    // Upload remaining chunk 1 and finalize
    writeUploadChunk({ uploadId: session.uploadId, chunkIndex: 1, bytes: part1, chunkSha256: computeSha256(part1), uploadsRoot });
    const finalized = finalizeChunkedUpload({
      uploadId: session.uploadId,
      checkpointId: 'ckpt-chunk-final',
      architectureConfig: { vocab_size: 219, num_layers: 2 },
      uploadsRoot,
      baseDir: checkpointsRoot,
    });
    assert.equal(finalized.manifest.serverComputedSha256, fullSha);
    assert.equal(finalized.manifest.checksumVerifiedByServer, true);
    assert.equal(finalized.manifest.sizeBytes, fullBytes.length);

    // Temp upload directory must be cleaned up
    assert.equal(fs.existsSync(path.join(uploadsRoot, session.uploadId)), false);

    // Saved weights match byte-for-byte
    const weightsPath = readCheckpointWeightsPath('ckpt-chunk-final', 'pytorch_pt', checkpointsRoot);
    assert.ok(weightsPath);
    assert.deepEqual(fs.readFileSync(weightsPath), fullBytes);
  } finally {
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
});


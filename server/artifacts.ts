import crypto from 'node:crypto';
import fs from 'node:fs';
import path from 'node:path';

export interface CheckpointManifest {
  checkpointId: string;
  jobId: string;
  step: number;
  epoch: number;
  format: 'pytorch_pt' | 'safetensors' | 'gguf' | 'onnx' | 'hf_dir';
  sizeBytes: number;
  sizeMb: number;
  serverComputedSha256: string;
  workerReportedSha256?: string;
  checksumVerifiedByServer: boolean;
  architectureConfig?: Record<string, unknown>;
  tokenizer?: Record<string, unknown>;
  trainingConfig?: Record<string, unknown>;
  datasetMeta?: Record<string, unknown>;
  metrics?: Record<string, unknown>;
  createdAt: string;
}

const DEFAULT_ARTIFACTS_ROOT = path.resolve(process.cwd(), 'data', 'artifacts', 'checkpoints');

function sanitizeId(raw: string): string {
  const cleaned = raw.replace(/[^a-zA-Z0-9._-]/g, '');
  if (!cleaned || cleaned === '.' || cleaned === '..' || cleaned !== raw) {
    throw new Error(`Invalid artifact identifier: ${JSON.stringify(raw)}`);
  }
  return cleaned;
}

export function resolveConfinedPath(fileName: string, baseDir = DEFAULT_ARTIFACTS_ROOT): string {
  const resolvedBase = path.resolve(baseDir);
  const resolvedTarget = path.resolve(resolvedBase, fileName);
  const prefix = resolvedBase.endsWith(path.sep) ? resolvedBase : resolvedBase + path.sep;
  if (!resolvedTarget.startsWith(prefix)) {
    throw new Error('Artifact path traversal blocked.');
  }
  return resolvedTarget;
}

export function computeSha256(bytes: Buffer): string {
  return crypto.createHash('sha256').update(bytes).digest('hex');
}

export function saveCheckpointArtifact(params: {
  checkpointId: string;
  jobId: string;
  step: number;
  epoch: number;
  format: CheckpointManifest['format'];
  bytes: Buffer;
  workerReportedSha256?: string;
  architectureConfig?: Record<string, unknown>;
  tokenizer?: Record<string, unknown>;
  trainingConfig?: Record<string, unknown>;
  datasetMeta?: Record<string, unknown>;
  metrics?: Record<string, unknown>;
  baseDir?: string;
}): CheckpointManifest {
  if (!Buffer.isBuffer(params.bytes) || params.bytes.length === 0) {
    throw new Error('Checkpoint artifact payload is empty.');
  }

  const safeId = sanitizeId(params.checkpointId);
  const baseDir = params.baseDir ? path.resolve(params.baseDir) : DEFAULT_ARTIFACTS_ROOT;
  fs.mkdirSync(baseDir, { recursive: true });

  const serverComputedSha256 = computeSha256(params.bytes);
  const workerSha = params.workerReportedSha256?.trim().toLowerCase();

  if (workerSha && workerSha !== serverComputedSha256) {
    throw new Error(
      `Checkpoint SHA-256 mismatch: worker reported ${workerSha.slice(0, 12)}..., server computed ${serverComputedSha256.slice(0, 12)}... from uploaded bytes.`
    );
  }

  const ext = params.format === 'safetensors' ? '.safetensors' : params.format === 'gguf' ? '.gguf' : params.format === 'onnx' ? '.onnx' : '.pt';
  const weightsPath = resolveConfinedPath(`${safeId}${ext}`, baseDir);
  const manifestPath = resolveConfinedPath(`${safeId}.manifest.json`, baseDir);

  fs.writeFileSync(weightsPath, params.bytes);

  const manifest: CheckpointManifest = {
    checkpointId: safeId,
    jobId: params.jobId,
    step: params.step,
    epoch: params.epoch,
    format: params.format,
    sizeBytes: params.bytes.length,
    sizeMb: Number((params.bytes.length / (1024 * 1024)).toFixed(4)),
    serverComputedSha256,
    workerReportedSha256: workerSha,
    checksumVerifiedByServer: true,
    architectureConfig: params.architectureConfig,
    tokenizer: params.tokenizer,
    trainingConfig: params.trainingConfig,
    datasetMeta: params.datasetMeta,
    metrics: params.metrics,
    createdAt: new Date().toISOString(),
  };

  fs.writeFileSync(manifestPath, JSON.stringify(manifest, null, 2), 'utf-8');
  return manifest;
}

export function readCheckpointManifest(
  checkpointId: string,
  baseDir = DEFAULT_ARTIFACTS_ROOT
): CheckpointManifest | null {
  const safeId = sanitizeId(checkpointId);
  const manifestPath = resolveConfinedPath(`${safeId}.manifest.json`, baseDir);
  if (!fs.existsSync(manifestPath)) return null;
  return JSON.parse(fs.readFileSync(manifestPath, 'utf-8')) as CheckpointManifest;
}

export function readCheckpointWeightsPath(
  checkpointId: string,
  format: CheckpointManifest['format'] = 'pytorch_pt',
  baseDir = DEFAULT_ARTIFACTS_ROOT
): string | null {
  const safeId = sanitizeId(checkpointId);
  const ext = format === 'safetensors' ? '.safetensors' : format === 'gguf' ? '.gguf' : format === 'onnx' ? '.onnx' : '.pt';
  const target = resolveConfinedPath(`${safeId}${ext}`, baseDir);
  return fs.existsSync(target) ? target : null;
}

// ---------------------------------------------------------------------------
// Resumable Chunked Checkpoint Uploads (for Cloud Run / reverse-proxy limits)
// ---------------------------------------------------------------------------
export const MAX_SINGLE_UPLOAD_BYTES = 32 * 1024 * 1024; // Cloud Run HTTP/1 ingress ceiling guidance (32 MB)
export const MAX_CHUNK_BYTES = 16 * 1024 * 1024; // Hard per-chunk cap
export const RECOMMENDED_CHUNK_BYTES = 4 * 1024 * 1024; // Safe default chunk size (4 MB)
export const MAX_TOTAL_UPLOAD_BYTES = 600 * 1024 * 1024; // 600 MB cap

const DEFAULT_UPLOADS_ROOT = path.resolve(process.cwd(), 'data', 'artifacts', 'uploads');

export interface ChunkedUploadSession {
  uploadId: string;
  jobId: string;
  step: number;
  epoch: number;
  format: CheckpointManifest['format'];
  totalBytes: number;
  chunkSizeBytes: number;
  totalChunks: number;
  workerReportedSha256?: string;
  trainLoss?: number;
  valLoss?: number | null;
  perplexity?: number | null;
  createdAt: string;
}

function getUploadDir(uploadId: string, uploadsRoot = DEFAULT_UPLOADS_ROOT): string {
  const safeId = sanitizeId(uploadId);
  return resolveConfinedPath(safeId, uploadsRoot);
}

export function initChunkedUpload(params: {
  uploadId?: string;
  jobId: string;
  step: number;
  epoch: number;
  format: CheckpointManifest['format'];
  totalBytes: number;
  chunkSizeBytes?: number;
  workerReportedSha256?: string;
  trainLoss?: number;
  valLoss?: number | null;
  perplexity?: number | null;
  uploadsRoot?: string;
}): ChunkedUploadSession & { receivedChunks: number[] } {
  if (!Number.isInteger(params.totalBytes) || params.totalBytes <= 0) {
    throw new Error('totalBytes must be a positive integer.');
  }
  if (params.totalBytes > MAX_TOTAL_UPLOAD_BYTES) {
    throw new Error(`Checkpoint size (${params.totalBytes} bytes) exceeds ${MAX_TOTAL_UPLOAD_BYTES} byte limit.`);
  }
  const chunkSizeBytes = Math.min(
    MAX_CHUNK_BYTES,
    Math.max(64 * 1024, Math.floor(params.chunkSizeBytes ?? RECOMMENDED_CHUNK_BYTES))
  );
  const uploadId = params.uploadId ? sanitizeId(params.uploadId) : `upl-${params.jobId}-s${params.step}-${Date.now()}`;
  const uploadsRoot = params.uploadsRoot ? path.resolve(params.uploadsRoot) : DEFAULT_UPLOADS_ROOT;
  const sessionDir = getUploadDir(uploadId, uploadsRoot);
  fs.mkdirSync(sessionDir, { recursive: true });

  const metaPath = resolveConfinedPath('meta.json', sessionDir);
  if (fs.existsSync(metaPath)) {
    const existing = JSON.parse(fs.readFileSync(metaPath, 'utf-8')) as ChunkedUploadSession;
    const status = getChunkedUploadStatus(uploadId, uploadsRoot);
    return { ...existing, receivedChunks: status.receivedChunks };
  }

  const session: ChunkedUploadSession = {
    uploadId,
    jobId: params.jobId,
    step: params.step,
    epoch: params.epoch,
    format: params.format,
    totalBytes: params.totalBytes,
    chunkSizeBytes,
    totalChunks: Math.ceil(params.totalBytes / chunkSizeBytes),
    workerReportedSha256: params.workerReportedSha256?.trim().toLowerCase(),
    trainLoss: params.trainLoss,
    valLoss: params.valLoss ?? null,
    perplexity: params.perplexity ?? null,
    createdAt: new Date().toISOString(),
  };
  fs.writeFileSync(metaPath, JSON.stringify(session, null, 2), 'utf-8');
  return { ...session, receivedChunks: [] };
}

export function getChunkedUploadStatus(
  uploadId: string,
  uploadsRoot = DEFAULT_UPLOADS_ROOT
): { session: ChunkedUploadSession; receivedChunks: number[] } {
  const sessionDir = getUploadDir(uploadId, uploadsRoot);
  const metaPath = resolveConfinedPath('meta.json', sessionDir);
  if (!fs.existsSync(metaPath)) {
    throw new Error('Upload session not found.');
  }
  const session = JSON.parse(fs.readFileSync(metaPath, 'utf-8')) as ChunkedUploadSession;
  const receivedChunks: number[] = [];
  for (let i = 0; i < session.totalChunks; i++) {
    const partPath = resolveConfinedPath(`chunk-${i}.part`, sessionDir);
    if (fs.existsSync(partPath)) receivedChunks.push(i);
  }
  return { session, receivedChunks };
}

export function writeUploadChunk(params: {
  uploadId: string;
  chunkIndex: number;
  bytes: Buffer;
  chunkSha256?: string;
  uploadsRoot?: string;
}): { chunkIndex: number; sizeBytes: number; sha256: string; receivedChunks: number[]; totalChunks: number } {
  if (!Buffer.isBuffer(params.bytes) || params.bytes.length === 0) {
    throw new Error('Chunk payload is empty.');
  }
  if (params.bytes.length > MAX_CHUNK_BYTES) {
    throw new Error(`Chunk size (${params.bytes.length} bytes) exceeds ${MAX_CHUNK_BYTES} byte limit.`);
  }
  const uploadsRoot = params.uploadsRoot ? path.resolve(params.uploadsRoot) : DEFAULT_UPLOADS_ROOT;
  const { session } = getChunkedUploadStatus(params.uploadId, uploadsRoot);
  if (!Number.isInteger(params.chunkIndex) || params.chunkIndex < 0 || params.chunkIndex >= session.totalChunks) {
    throw new Error(`Invalid chunk index ${params.chunkIndex}; expected 0..${session.totalChunks - 1}.`);
  }
  const computed = computeSha256(params.bytes);
  const expected = params.chunkSha256?.trim().toLowerCase();
  if (expected && expected !== computed) {
    throw new Error(`Chunk ${params.chunkIndex} SHA-256 mismatch: expected ${expected.slice(0, 12)}..., got ${computed.slice(0, 12)}...`);
  }
  const sessionDir = getUploadDir(params.uploadId, uploadsRoot);
  const partPath = resolveConfinedPath(`chunk-${params.chunkIndex}.part`, sessionDir);
  fs.writeFileSync(partPath, params.bytes);
  const updated = getChunkedUploadStatus(params.uploadId, uploadsRoot);
  return {
    chunkIndex: params.chunkIndex,
    sizeBytes: params.bytes.length,
    sha256: computed,
    receivedChunks: updated.receivedChunks,
    totalChunks: session.totalChunks,
  };
}

export function finalizeChunkedUpload(params: {
  uploadId: string;
  checkpointId: string;
  architectureConfig?: Record<string, unknown>;
  tokenizer?: Record<string, unknown>;
  trainingConfig?: Record<string, unknown>;
  datasetMeta?: Record<string, unknown>;
  metrics?: Record<string, unknown>;
  uploadsRoot?: string;
  baseDir?: string;
}): { session: ChunkedUploadSession; manifest: CheckpointManifest } {
  const uploadsRoot = params.uploadsRoot ? path.resolve(params.uploadsRoot) : DEFAULT_UPLOADS_ROOT;
  const { session, receivedChunks } = getChunkedUploadStatus(params.uploadId, uploadsRoot);
  if (receivedChunks.length !== session.totalChunks) {
    const missing = [];
    for (let i = 0; i < session.totalChunks; i++) {
      if (!receivedChunks.includes(i)) missing.push(i);
    }
    throw new Error(`Upload incomplete: missing chunk indices ${missing.join(', ')}.`);
  }

  const sessionDir = getUploadDir(params.uploadId, uploadsRoot);
  const buffers: Buffer[] = [];
  let assembledBytes = 0;
  for (let i = 0; i < session.totalChunks; i++) {
    const partPath = resolveConfinedPath(`chunk-${i}.part`, sessionDir);
    const buf = fs.readFileSync(partPath);
    assembledBytes += buf.length;
    buffers.push(buf);
  }
  if (assembledBytes !== session.totalBytes) {
    throw new Error(`Assembled size (${assembledBytes} bytes) does not match declared totalBytes (${session.totalBytes} bytes).`);
  }

  const fullBytes = Buffer.concat(buffers, assembledBytes);
  const manifest = saveCheckpointArtifact({
    checkpointId: params.checkpointId,
    jobId: session.jobId,
    step: session.step,
    epoch: session.epoch,
    format: session.format,
    bytes: fullBytes,
    workerReportedSha256: session.workerReportedSha256,
    architectureConfig: params.architectureConfig,
    tokenizer: params.tokenizer,
    trainingConfig: params.trainingConfig,
    datasetMeta: params.datasetMeta,
    metrics: params.metrics,
    baseDir: params.baseDir,
  });

  // Clean up temporary chunk directory after successful server SHA-256 verification
  fs.rmSync(sessionDir, { recursive: true, force: true });
  return { session, manifest };
}

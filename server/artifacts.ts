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

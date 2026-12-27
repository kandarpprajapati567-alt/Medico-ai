import crypto from 'node:crypto';
import { Router, type Request, type Response } from 'express';
import { z } from 'zod';
import {
  claimFirstRunAdmin,
  extractBearerToken,
  getEnvAdminPasscode,
  hashApiKey,
  isAdminClaimed,
  isWorkerAuthConfigured,
  loginOperator,
  requireOperator,
  requireWorkerAuth,
  resolveSession,
  revokeSession,
} from '../auth';
import { GeminiConfigError, isGeminiConfigured, runGeminiJson, runGeminiText } from '../gemini';
import { executeOrchestrationCommand, runSingleAgentTest } from '../orchestrator';
import {
  appendAuditLog,
  appendErrorLog,
  getStore,
  mutateStore,
  subscribeStoreEvents,
} from '../store';
import {
  cleanDedupeAndAnalyze,
  computeSimpleChecksum,
  parseRawInput,
  splitDatasetDeterministically,
  validateDatasetForTraining,
} from '../../src/lib/dataPipeline';
import {
  estimateTransformer,
  generateConfigJson,
  generatePyTorchModelCode,
  serializeArchitectureForWorker,
  validateTransformerConfig,
} from '../../src/lib/architecture';
import {
  encodeWithTokenizer,
  serializeTokenizer,
  trainBpeTokenizer,
  verifyTokenizerModelCompatibility,
  type TrainedTokenizer,
} from '../../src/lib/tokenizer';
import {
  MAX_CHUNK_BYTES,
  MAX_SINGLE_UPLOAD_BYTES,
  MAX_TOTAL_UPLOAD_BYTES,
  RECOMMENDED_CHUNK_BYTES,
  finalizeChunkedUpload,
  getChunkedUploadStatus,
  initChunkedUpload,
  readCheckpointManifest,
  readCheckpointWeightsPath,
  saveCheckpointArtifact,
  writeUploadChunk,
} from '../artifacts';
import { runDeterministicDrugCheck } from '../../src/lib/drugSafety';
import { searchKnowledgeChunks } from '../../src/lib/ragEngine';
import { evaluateModelResponse } from '../../src/lib/evalValidators';
import type {
  DashboardSnapshot,
  SavedTokenizer,
  TokenizerSummary,
  TransformerConfig,
} from '../../src/types/foundry';

function summarizeTokenizer(t: SavedTokenizer): TokenizerSummary {
  return {
    id: t.id,
    name: t.name,
    version: t.version,
    vocabSize: t.vocab.length,
    mergeCount: t.merges.length,
    specialTokens: t.specialTokens,
    trainedOnChars: t.trainedOnChars,
    languages: t.languages,
    corpusChecksum: t.corpusChecksum,
    createdAt: t.createdAt,
  };
}

function toTrainedTokenizer(t: SavedTokenizer): TrainedTokenizer {
  return {
    id: t.id,
    name: t.name,
    specialTokens: t.specialTokens,
    vocab: t.vocab,
    tokenToId: t.tokenToId,
    merges: t.merges,
    trainedOnChars: t.trainedOnChars,
    createdAt: t.createdAt,
  };
}

const router = Router();

// Simple in-memory sliding-window rate limiter keyed by API key prefix or IP
const rateBuckets = new Map<string, number[]>();
function checkRateLimit(bucketKey: string, limitPerMin: number): boolean {
  const now = Date.now();
  const windowStart = now - 60_000;
  const arr = (rateBuckets.get(bucketKey) ?? []).filter((t) => t > windowStart);
  if (arr.length >= limitPerMin) return false;
  arr.push(now);
  rateBuckets.set(bucketKey, arr);
  return true;
}

function buildSnapshot(): DashboardSnapshot {
  const s = getStore();
  // Automatically mark stale workers offline (>60s without heartbeat)
  const nowMs = Date.now();
  const workers = s.workers.map((w) => {
    const stale = nowMs - new Date(w.lastHeartbeatAt).getTime() > 60_000;
    return stale && w.status !== 'offline' ? { ...w, status: 'offline' as const } : w;
  });

  const onlineWorkers = workers.filter((w) => w.status !== 'offline').length;
  const runningTasks = s.tasks.filter((t) => t.status === 'running' || t.status === 'planning').length;
  const queuedTasks = s.tasks.filter((t) => t.status === 'queued').length;
  const pendingApprovals = s.approvals.filter((a) => a.status === 'pending').length;
  const activeTrainingJobs = s.trainingJobs.filter((j) =>
    ['queued', 'dispatched', 'running'].includes(j.status)
  ).length;
  const totalDatasetRows = s.datasets.reduce((sum, d) => sum + d.qualityReport.cleanedRows, 0);
  const verifiedCheckpointCount = s.models.reduce(
    (sum, m) => sum + m.checkpoints.filter((c) => c.verified).length,
    0
  );
  const cutoff24h = nowMs - 86_400_000;
  const apiRequestsLast24h = s.apiRequestLogs.filter(
    (l) => new Date(l.timestamp).getTime() > cutoff24h
  ).length;

  return {
    stats: {
      activeAgents: s.agents.length,
      runningTasks,
      queuedTasks,
      pendingApprovals,
      activeTrainingJobs,
      connectedWorkers: onlineWorkers,
      datasetCount: s.datasets.length,
      totalDatasetRows,
      architectureCount: s.architectures.length,
      modelCount: s.models.length,
      verifiedCheckpointCount,
      evaluationCount: s.evaluations.length,
      apiRequestsLast24h,
      recentErrors: s.recentErrors.length,
    },
    geminiConfigured: isGeminiConfigured(),
    agents: s.agents,
    tasks: s.tasks,
    approvals: s.approvals,
    workers,
    trainingJobs: s.trainingJobs,
    architectures: s.architectures,
    tokenizers: (s.tokenizers ?? []).map(summarizeTokenizer),
    datasets: s.datasets.map(({ records: _r, splits: _s, ...meta }) => meta),
    models: s.models,
    inferenceRequests: s.inferenceRequests ?? [],
    evaluations: s.evaluations,
    deployments: s.deployments,
    recentAudit: s.auditLogs.slice(0, 80),
    recentErrors: s.recentErrors.slice(0, 20),
    security: s.security,
  };
}

function handleRouteError(res: Response, err: unknown) {
  if (err instanceof GeminiConfigError) {
    res.status(503).json({ error: err.message, code: 'GEMINI_NOT_CONFIGURED' });
    return;
  }
  if (err instanceof z.ZodError) {
    res.status(400).json({ error: err.issues.map((i) => `${i.path.join('.')}: ${i.message}`).join('; ') });
    return;
  }
  const message = err instanceof Error ? err.message : 'Unexpected server error';
  res.status(500).json({ error: message });
}

// ---------------------------------------------------------------------------
// SSE Real-time Event Stream
// ---------------------------------------------------------------------------
router.get('/events', (req, res) => {
  res.setHeader('Content-Type', 'text/event-stream');
  res.setHeader('Cache-Control', 'no-cache');
  res.setHeader('Connection', 'keep-alive');
  res.flushHeaders?.();

  res.write(`event: connected\ndata: ${JSON.stringify({ ts: new Date().toISOString() })}\n\n`);

  const unsub = subscribeStoreEvents((event, payload) => {
    res.write(`event: ${event}\ndata: ${JSON.stringify(payload ?? { ts: new Date().toISOString() })}\n\n`);
  });

  const keepAlive = setInterval(() => {
    res.write(': ping\n\n');
  }, 25_000);

  req.on('close', () => {
    clearInterval(keepAlive);
    unsub();
  });
});

// ---------------------------------------------------------------------------
// Health & Snapshot
// ---------------------------------------------------------------------------
router.get('/health', (_req, res) => {
  res.json({ status: 'ok', geminiConfigured: isGeminiConfigured(), time: new Date().toISOString() });
});

router.get('/snapshot', (_req, res) => {
  res.json(buildSnapshot());
});

// ---------------------------------------------------------------------------
// Auth & Operator Session
// ---------------------------------------------------------------------------
router.get('/auth/session', (req, res) => {
  const session = resolveSession(req);
  res.json({
    authenticated: Boolean(session),
    adminClaimed: isAdminClaimed(),
    envOverrideActive: Boolean(getEnvAdminPasscode()),
    user: session
      ? { id: session.userId, name: session.name, email: session.email, role: session.role }
      : undefined,
  });
});

router.post('/auth/claim', (req, res) => {
  try {
    const body = z
      .object({
        name: z.string().min(2).max(80),
        email: z.string().email(),
        password: z.string().min(8).max(128),
      })
      .parse(req.body);
    const session = claimFirstRunAdmin(body.name, body.email, body.password);
    res.status(201).json({
      token: session.token,
      user: { id: session.userId, name: session.name, email: session.email, role: session.role },
    });
  } catch (err) {
    handleRouteError(res, err);
  }
});

router.post('/auth/login', (req, res) => {
  try {
    const body = z
      .object({
        email: z.string().email().optional().default('admin@medicoai.local'),
        password: z.string().min(1),
      })
      .parse(req.body);
    const session = loginOperator(body.email, body.password);
    if (!session) {
      res.status(401).json({ error: 'Invalid credentials.' });
      return;
    }
    res.json({
      token: session.token,
      user: { id: session.userId, name: session.name, email: session.email, role: session.role },
    });
  } catch (err) {
    handleRouteError(res, err);
  }
});

router.post('/auth/logout', (req, res) => {
  const tok = extractBearerToken(req);
  if (tok) revokeSession(tok);
  res.json({ ok: true });
});

// ---------------------------------------------------------------------------
// Module A & B: Orchestration & Agent Factory
// ---------------------------------------------------------------------------
router.post('/orchestrate', async (req, res) => {
  try {
    const body = z.object({ command: z.string().min(4).max(1200) }).parse(req.body);
    const session = resolveSession(req);
    const task = await executeOrchestrationCommand(body.command, session?.email ?? 'researcher');
    res.json(task);
  } catch (err) {
    handleRouteError(res, err);
  }
});

router.patch('/agents/:id', (req, res) => {
  try {
    const id = req.params.id;
    const body = z
      .object({
        systemInstruction: z.string().min(10).max(4000).optional(),
        model: z.string().min(3).max(80).optional(),
        memoryMode: z.enum(['stateless', 'shared_context', 'bounded_window']).optional(),
        permissions: z
          .array(z.enum(['read', 'research', 'generate_code', 'edit_files', 'run_tests', 'start_training', 'deploy']))
          .optional(),
        versionSummary: z.string().max(240).optional(),
      })
      .parse(req.body);

    const updated = mutateStore((draft) => {
      const ag = draft.agents.find((a) => a.id === id);
      if (!ag) return null;
      if (body.systemInstruction !== undefined) ag.systemInstruction = body.systemInstruction;
      if (body.model !== undefined) ag.model = body.model;
      if (body.memoryMode !== undefined) ag.memoryMode = body.memoryMode;
      if (body.permissions !== undefined) ag.permissions = body.permissions;
      const parts = ag.version.split('.').map(Number);
      parts[2] = (parts[2] || 0) + 1;
      ag.version = parts.join('.');
      ag.versionHistory.unshift({
        version: ag.version,
        updatedAt: new Date().toISOString(),
        summary: body.versionSummary || 'Updated configuration',
        model: ag.model,
      });
      appendAuditLog(draft, 'operator', 'researcher', 'AGENT_UPDATED', id, `Updated to v${ag.version}`, 'info');
      return ag;
    }, 'agent_updated');

    if (!updated) {
      res.status(404).json({ error: 'Agent not found.' });
      return;
    }
    res.json(updated);
  } catch (err) {
    handleRouteError(res, err);
  }
});

router.post('/agents/:id/run', async (req, res) => {
  try {
    const body = z.object({ prompt: z.string().min(2).max(4000) }).parse(req.body);
    const result = await runSingleAgentTest(req.params.id, body.prompt);
    res.json(result);
  } catch (err) {
    handleRouteError(res, err);
  }
});

// Approvals queue (human-in-the-loop gate)
router.post('/approvals/:id/decide', (req, res) => {
  try {
    const body = z
      .object({
        decision: z.enum(['approved', 'rejected']),
        note: z.string().max(400).optional(),
      })
      .parse(req.body);

    const session = resolveSession(req);
    if (isAdminClaimed() && !session) {
      res.status(401).json({ error: 'Operator sign-in required to decide approvals.' });
      return;
    }

    const updated = mutateStore((draft) => {
      const apr = draft.approvals.find((a) => a.id === req.params.id);
      if (!apr) return null;
      apr.status = body.decision;
      apr.decidedBy = session?.email ?? 'local-reviewer';
      apr.decidedAt = new Date().toISOString();
      apr.decisionNote = body.note;

      // Propagate to linked orchestration task or training job
      if (apr.category === 'training_launch' && apr.relatedId.startsWith('job-')) {
        const job = draft.trainingJobs.find((j) => j.id === apr.relatedId);
        if (job) {
          job.status = body.decision === 'approved' ? 'queued' : 'cancelled';
          job.updatedAt = new Date().toISOString();
          job.logs.push({
            timestamp: new Date().toISOString(),
            level: body.decision === 'approved' ? 'info' : 'warn',
            message: `Human approval ${body.decision} by ${apr.decidedBy}. ${body.note ?? ''}`.trim(),
          });
        }
      } else if (apr.relatedId.includes(':')) {
        const [taskId, subId] = apr.relatedId.split(':');
        const t = draft.tasks.find((x) => x.id === taskId);
        const sub = t?.subtasks.find((s) => s.id === subId);
        if (sub) sub.status = body.decision === 'approved' ? 'completed' : 'rejected';
        if (t) {
          t.status =
            t.subtasks.some((s) => s.status === 'awaiting_approval')
              ? 'awaiting_approval'
              : body.decision === 'approved'
                ? 'completed'
                : 'rejected';
          t.updatedAt = new Date().toISOString();
        }
        const ag = draft.agents.find((a) => a.id === apr.requestedByAgentId);
        if (ag && ag.status === 'awaiting_approval') ag.status = 'idle';
      }

      appendAuditLog(
        draft,
        apr.decidedBy,
        session?.role ?? 'reviewer',
        `APPROVAL_${body.decision.toUpperCase()}`,
        apr.id,
        `${apr.title} — ${body.note ?? 'No note'}`,
        body.decision === 'approved' ? 'warning' : 'info'
      );
      return apr;
    }, 'approval_updated');

    if (!updated) {
      res.status(404).json({ error: 'Approval request not found.' });
      return;
    }
    res.json(updated);
  } catch (err) {
    handleRouteError(res, err);
  }
});

// ---------------------------------------------------------------------------
// Module C: Data Lab (Ingestion, Cleaning, PHI scan, Split, Live PubMed Search)
// ---------------------------------------------------------------------------
router.get('/datasets/:id', (req, res) => {
  const ds = getStore().datasets.find((d) => d.id === req.params.id);
  if (!ds) {
    res.status(404).json({ error: 'Dataset not found.' });
    return;
  }
  res.json(ds);
});

router.post('/datasets', (req, res) => {
  try {
    const body = z
      .object({
        name: z.string().min(2).max(120),
        category: z.enum([
          'medical_textbooks',
          'biomedical_literature',
          'medical_qa',
          'clinical_cases',
          'medical_conversations',
          'medical_documents',
          'drug_information',
          'terminology_coding',
          'indian_healthcare',
          'synthetic_ehr',
        ]),
        format: z.enum(['jsonl', 'qa', 'extraction', 'conversational', 'retrieval']),
        source: z.string().min(2).max(160),
        provenance: z.string().min(2).max(400),
        license: z.string().min(2).max(160),
        domain: z.enum(['modern_medicine', 'ayurveda', 'bilingual_general', 'operations']),
        containsPatientData: z.boolean().default(false),
        consentVerified: z.boolean().default(false),
        deidentified: z.boolean().default(false),
        legalReviewApproved: z.boolean().default(false),
        rawContent: z.string().min(1).max(200_000),
        trainRatio: z.number().min(0.5).max(0.9).default(0.8),
        valRatio: z.number().min(0.05).max(0.3).default(0.1),
        seed: z.number().int().min(1).max(99999).default(42),
      })
      .parse(req.body);

    const parsed = parseRawInput(body.rawContent, body.format);
    const { cleaned, report } = cleanDedupeAndAnalyze(parsed.rows, parsed.invalidRows);
    const splits = splitDatasetDeterministically(cleaned, body.trainRatio, body.valRatio, body.seed);
    report.leakageCount = splits.leakageCount;

    const now = new Date().toISOString();
    const id = `ds-${Date.now()}-${Math.random().toString(36).slice(2, 6)}`;
    const dataset = {
      id,
      name: body.name,
      category: body.category,
      format: body.format,
      source: body.source,
      provenance: body.provenance,
      license: body.license,
      containsPatientData: body.containsPatientData,
      consentVerified: body.consentVerified,
      deidentified: body.deidentified,
      legalReviewApproved: body.legalReviewApproved,
      domain: body.domain,
      currentVersion: '1.0.0',
      versions: [
        {
          version: '1.0.0',
          createdAt: now,
          rowCount: cleaned.length,
          trainCount: splits.train.length,
          valCount: splits.val.length,
          testCount: splits.test.length,
          checksum: computeSimpleChecksum(JSON.stringify(cleaned)),
          notes: `Ingested from ${body.source} (seed=${body.seed}).`,
        },
      ],
      records: cleaned,
      splits: { train: splits.train, val: splits.val, test: splits.test },
      qualityReport: report,
      createdAt: now,
      updatedAt: now,
    };

    mutateStore((draft) => {
      draft.datasets.unshift(dataset);
      appendAuditLog(
        draft,
        'operator',
        'researcher',
        'DATASET_INGESTED',
        id,
        `${body.name}: ${cleaned.length} cleaned rows, ${report.duplicatesRemoved} dupes removed, ${report.phiFindings.length} PHI pattern groups.`,
        report.phiFindings.length > 0 || body.containsPatientData ? 'warning' : 'info'
      );
    }, 'dataset_updated');

    res.status(201).json(dataset);
  } catch (err) {
    handleRouteError(res, err);
  }
});

router.delete('/datasets/:id', (req, res) => {
  const session = resolveSession(req);
  if (isAdminClaimed() && !session) {
    res.status(401).json({ error: 'Operator sign-in required to delete datasets.' });
    return;
  }
  const removed = mutateStore((draft) => {
    const idx = draft.datasets.findIndex((d) => d.id === req.params.id);
    if (idx === -1) return null;
    const [del] = draft.datasets.splice(idx, 1);
    appendAuditLog(draft, session?.email ?? 'operator', 'admin', 'DATASET_DELETED', del.id, del.name, 'warning');
    return del;
  }, 'dataset_updated');
  if (!removed) {
    res.status(404).json({ error: 'Dataset not found.' });
    return;
  }
  res.json({ deleted: removed.id });
});

router.get('/datasets/:id/export', (req, res) => {
  const ds = getStore().datasets.find((d) => d.id === req.params.id);
  if (!ds) {
    res.status(404).json({ error: 'Dataset not found.' });
    return;
  }
  const security = getStore().security;
  const split = String(req.query.split || 'all');
  if (
    security.enforcePatientConsentGate &&
    ds.containsPatientData &&
    (!ds.consentVerified || !ds.deidentified || !ds.legalReviewApproved)
  ) {
    res.status(403).json({
      error: 'Export blocked by patient consent gate. Requires verified consent, de-identification, and legal review.',
    });
    return;
  }
  const rows =
    split === 'train' ? ds.splits.train : split === 'val' ? ds.splits.val : split === 'test' ? ds.splits.test : ds.records;
  const format = String(req.query.format || 'jsonl');
  if (format === 'json') {
    res.setHeader('Content-Type', 'application/json; charset=utf-8');
    res.json({ datasetId: ds.id, version: ds.currentVersion, split, rows });
    return;
  }
  const jsonl = rows.map((r) => JSON.stringify(r)).join('\n');
  res.setHeader('Content-Type', 'application/x-ndjson; charset=utf-8');
  res.setHeader('Content-Disposition', `attachment; filename="${ds.id}-${split}.jsonl"`);
  res.send(jsonl);
});

router.post('/datasets/:id/stats', (req, res) => {
  try {
    const body = z
      .object({
        tokenizerId: z.string().min(1),
        contextLength: z.number().int().min(16).max(131072).default(256),
        minTrainTokens: z.number().int().min(4).max(10000).default(32),
      })
      .parse(req.body);

    const store = getStore();
    const ds = store.datasets.find((d) => d.id === req.params.id);
    if (!ds) {
      res.status(404).json({ error: 'Dataset not found.' });
      return;
    }
    const tok = store.tokenizers.find((t) => t.id === body.tokenizerId);
    if (!tok) {
      res.status(404).json({ error: 'Tokenizer not found.' });
      return;
    }
    const report = validateDatasetForTraining(
      ds.splits.train,
      ds.splits.val,
      body.contextLength,
      toTrainedTokenizer(tok),
      body.minTrainTokens
    );
    res.json({
      datasetId: ds.id,
      tokenizerId: tok.id,
      tokenizerName: tok.name,
      contextLength: body.contextLength,
      ...report,
    });
  } catch (err) {
    handleRouteError(res, err);
  }
});

// ---------------------------------------------------------------------------
// Saved BPE Tokenizers (exact parity with worker/medico_tokenizer.py)
// ---------------------------------------------------------------------------
router.get('/tokenizers', (_req, res) => {
  res.json({ tokenizers: getStore().tokenizers.map(summarizeTokenizer) });
});

router.get('/tokenizers/:id', (req, res) => {
  const tok = getStore().tokenizers.find((t) => t.id === req.params.id);
  if (!tok) {
    res.status(404).json({ error: 'Tokenizer not found.' });
    return;
  }
  res.json(tok);
});

router.get('/tokenizers/:id/download', (req, res) => {
  const tok = getStore().tokenizers.find((t) => t.id === req.params.id);
  if (!tok) {
    res.status(404).json({ error: 'Tokenizer not found.' });
    return;
  }
  res.setHeader('Content-Type', 'application/json; charset=utf-8');
  res.setHeader('Content-Disposition', `attachment; filename="${tok.id}.json"`);
  res.send(serializeTokenizer(toTrainedTokenizer(tok)));
});

router.post('/tokenizers', (req, res) => {
  try {
    const body = z
      .object({
        name: z.string().min(2).max(100),
        version: z.string().min(1).max(24).default('1.0.0'),
        corpus: z.string().min(20).max(200_000),
        targetMerges: z.number().int().min(1).max(400).default(120),
        languages: z.array(z.string().min(2).max(10)).optional().default(['en', 'hi']),
      })
      .parse(req.body);

    const trained = trainBpeTokenizer(body.corpus, body.targetMerges, body.name);
    const saved: SavedTokenizer = {
      id: `tok-${Date.now()}-${Math.random().toString(36).slice(2, 5)}`,
      name: body.name,
      version: body.version,
      specialTokens: trained.specialTokens,
      vocab: trained.vocab,
      tokenToId: trained.tokenToId,
      merges: trained.merges,
      trainedOnChars: trained.trainedOnChars,
      languages: body.languages,
      corpusChecksum: computeSimpleChecksum(body.corpus),
      createdAt: new Date().toISOString(),
    };

    mutateStore((draft) => {
      draft.tokenizers.unshift(saved);
      appendAuditLog(
        draft,
        'operator',
        'researcher',
        'TOKENIZER_SAVED',
        saved.id,
        `${saved.name} v${saved.version} (${saved.vocab.length} vocab, ${saved.merges.length} merges)`,
        'info'
      );
    }, 'tokenizer_updated');

    res.status(201).json(summarizeTokenizer(saved));
  } catch (err) {
    handleRouteError(res, err);
  }
});

router.post('/tokenizers/:id/encode', (req, res) => {
  try {
    const body = z.object({ text: z.string().max(20_000) }).parse(req.body);
    const tok = getStore().tokenizers.find((t) => t.id === req.params.id);
    if (!tok) {
      res.status(404).json({ error: 'Tokenizer not found.' });
      return;
    }
    res.json(encodeWithTokenizer(body.text, toTrainedTokenizer(tok)));
  } catch (err) {
    handleRouteError(res, err);
  }
});

// Live PubMed E-Utilities open biomedical literature discovery connector (allowlisted fixed host)
router.get('/connectors/pubmed', async (req, res) => {
  try {
    const query = String(req.query.q ?? '').trim();
    if (query.length < 2) {
      res.status(400).json({ error: 'Query parameter q must be at least 2 characters.' });
      return;
    }
    const maxResults = Math.min(8, Math.max(1, Number(req.query.limit ?? 5)));
    const searchUrl = new URL('https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi');
    searchUrl.searchParams.set('db', 'pubmed');
    searchUrl.searchParams.set('retmode', 'json');
    searchUrl.searchParams.set('retmax', String(maxResults));
    searchUrl.searchParams.set('term', query);

    const searchRes = await fetch(searchUrl.toString(), { signal: AbortSignal.timeout(8000) });
    if (!searchRes.ok) {
      throw new Error(`PubMed E-Utilities returned HTTP ${searchRes.status}`);
    }
    const searchJson = (await searchRes.json()) as { esearchresult?: { idlist?: string[] } };
    const ids = searchJson.esearchresult?.idlist ?? [];
    if (ids.length === 0) {
      res.json({ query, articles: [] });
      return;
    }

    const summaryUrl = new URL('https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi');
    summaryUrl.searchParams.set('db', 'pubmed');
    summaryUrl.searchParams.set('retmode', 'json');
    summaryUrl.searchParams.set('id', ids.join(','));
    const sumRes = await fetch(summaryUrl.toString(), { signal: AbortSignal.timeout(8000) });
    if (!sumRes.ok) {
      throw new Error(`PubMed summary returned HTTP ${sumRes.status}`);
    }
    const sumJson = (await sumRes.json()) as { result?: Record<string, Record<string, unknown>> };
    const resultMap = sumJson.result ?? {};
    const articles = ids
      .map((id) => {
        const rec = resultMap[id];
        if (!rec) return null;
        return {
          pmid: id,
          title: String(rec.title ?? ''),
          journal: String(rec.fulljournalname ?? rec.source ?? ''),
          pubDate: String(rec.pubdate ?? ''),
          authors: Array.isArray(rec.authors)
            ? rec.authors.slice(0, 4).map((a: { name?: string }) => a.name ?? '').filter(Boolean)
            : [],
          url: `https://pubmed.ncbi.nlm.nih.gov/${id}/`,
        };
      })
      .filter(Boolean);

    res.json({ query, articles, source: 'NCBI PubMed E-Utilities (live metadata)' });
  } catch (err) {
    handleRouteError(res, err);
  }
});

// ---------------------------------------------------------------------------
// Module D: Model Architecture Lab
// ---------------------------------------------------------------------------
router.post('/architectures', (req, res) => {
  try {
    const body = z
      .object({
        name: z.string().min(2).max(80),
        version: z.string().min(1).max(24),
        track: z.enum(['MEDICO-LM-Research', 'MEDICO-Clinical']),
        family: z.enum(['decoder_only', 'encoder_only', 'encoder_decoder']),
        vocabSize: z.number().int().min(512).max(256000),
        hiddenSize: z.number().int().min(64).max(12288),
        numLayers: z.number().int().min(1).max(96),
        numAttentionHeads: z.number().int().min(1).max(96),
        numKeyValueHeads: z.number().int().min(1).max(96),
        intermediateSize: z.number().int().min(128).max(49152),
        contextLength: z.number().int().min(128).max(131072),
        normalization: z.enum(['RMSNorm', 'LayerNorm']),
        positionalEncoding: z.enum(['RoPE', 'Learned', 'ALiBi', 'Sinusoidal']),
        activation: z.enum(['SwiGLU', 'GELU', 'SiLU']),
        attentionMechanism: z.enum(['causal_sdpa', 'manual_causal']).optional().default('causal_sdpa'),
        tieEmbeddings: z.boolean(),
        dropout: z.number().min(0).max(0.5),
        notes: z.string().max(1000).optional().default(''),
      })
      .parse(req.body);

    const now = new Date().toISOString();
    const arch: TransformerConfig = {
      id: `arch-${Date.now()}-${Math.random().toString(36).slice(2, 6)}`,
      ...body,
      createdAt: now,
      updatedAt: now,
    };
    const est = estimateTransformer(arch);
    if (est.validationErrors.length > 0) {
      res.status(400).json({ error: est.validationErrors.join(' '), validationErrors: est.validationErrors });
      return;
    }

    mutateStore((draft) => {
      draft.architectures.unshift(arch);
      // Automatically register an untrained blueprint entry in Model Registry
      draft.models.unshift({
        id: `mdl-${Date.now()}-${Math.random().toString(36).slice(2, 5)}`,
        name: arch.name,
        version: `${arch.version}-blueprint`,
        track: arch.track,
        architectureId: arch.id,
        architectureVersion: arch.version,
        parameterCount: est.totalParams,
        tokenizerVersion: 'custom-bpe-draft',
        datasetVersions: [],
        checkpoints: [],
        evaluationIds: [],
        license: 'Internal Research Blueprint',
        deploymentStatus: 'blueprint_untrained',
        exportFormats: ['pytorch'],
        createdAt: now,
        updatedAt: now,
      });
      appendAuditLog(
        draft,
        'operator',
        'researcher',
        'ARCHITECTURE_SAVED',
        arch.id,
        `${arch.name} v${arch.version} (${est.totalParams.toLocaleString()} params, blueprint only)`,
        'info'
      );
    }, 'architecture_updated');

    res.status(201).json({ architecture: arch, estimates: est });
  } catch (err) {
    handleRouteError(res, err);
  }
});

router.get('/architectures/:id/export', (req, res) => {
  const arch = getStore().architectures.find((a) => a.id === req.params.id);
  if (!arch) {
    res.status(404).json({ error: 'Architecture not found.' });
    return;
  }
  const type = req.query.type === 'config' ? 'config' : 'pytorch';
  if (type === 'config') {
    res.setHeader('Content-Type', 'application/json');
    res.send(generateConfigJson(arch));
  } else {
    res.setHeader('Content-Type', 'text/plain; charset=utf-8');
    res.send(generatePyTorchModelCode(arch));
  }
});

// ---------------------------------------------------------------------------
// Module E: Training Studio & Remote GPU Worker Protocol
// ---------------------------------------------------------------------------
router.get('/workers/limits', requireWorkerAuth, (_req, res) => {
  res.json({
    maxSingleUploadBytes: MAX_SINGLE_UPLOAD_BYTES,
    maxChunkBytes: MAX_CHUNK_BYTES,
    recommendedChunkBytes: RECOMMENDED_CHUNK_BYTES,
    maxTotalUploadBytes: MAX_TOTAL_UPLOAD_BYTES,
    workerAuthConfigured: isWorkerAuthConfigured(),
    chunkedUploadSupported: true,
    hostingNote:
      'Use chunked uploads (4 MB chunks) whenever checkpoint size exceeds 32 MB to stay safely within Cloud Run HTTP/1 request limits.',
  });
});

router.post('/compatibility/check', (req, res) => {
  try {
    const body = z
      .object({
        architectureId: z.string().min(1),
        tokenizerId: z.string().min(1),
        strictExact: z.boolean().optional().default(false),
      })
      .parse(req.body);
    const store = getStore();
    const arch = store.architectures.find((a) => a.id === body.architectureId);
    const tok = store.tokenizers.find((t) => t.id === body.tokenizerId);
    if (!arch) {
      res.status(404).json({ error: 'Architecture not found.' });
      return;
    }
    if (!tok) {
      res.status(404).json({ error: 'Tokenizer not found.' });
      return;
    }
    const archErrors = validateTransformerConfig(arch);
    const compat = verifyTokenizerModelCompatibility(toTrainedTokenizer(tok), arch.vocabSize, {
      strictExact: body.strictExact,
    });
    res.json({
      architectureId: arch.id,
      architectureName: arch.name,
      tokenizerId: tok.id,
      tokenizerName: tok.name,
      architectureValid: archErrors.length === 0,
      architectureErrors: archErrors,
      ...compat,
      errors: [...archErrors, ...compat.errors],
      compatible: archErrors.length === 0 && compat.compatible,
    });
  } catch (err) {
    handleRouteError(res, err);
  }
});

router.post('/workers/register', requireWorkerAuth, (req, res) => {
  try {
    const body = z
      .object({
        name: z.string().min(2).max(100),
        provider: z.enum(['colab', 'remote_pytorch', 'cloud_gpu', 'local']),
        gpuModel: z.string().min(2).max(100),
        deviceType: z.enum(['cuda', 'mps', 'cpu', 'unknown']).optional(),
        vramTotalGb: z.number().min(0).max(2048),
        pythonVersion: z.string().max(40).optional(),
        torchVersion: z.string().max(40).optional(),
        cudaVersion: z.string().max(40).optional(),
      })
      .parse(req.body);

    const id = `wrk-${Date.now()}-${Math.random().toString(36).slice(2, 6)}`;
    const inferredDevice =
      body.deviceType ??
      (body.cudaVersion && body.cudaVersion !== 'none' && body.cudaVersion !== 'mps'
        ? 'cuda'
        : body.cudaVersion === 'mps'
          ? 'mps'
          : 'cpu');
    const worker = {
      id,
      ...body,
      deviceType: inferredDevice,
      vramUsedGb: 0,
      gpuUtilizationPct: 0,
      status: 'online' as const,
      lastHeartbeatAt: new Date().toISOString(),
    };
    mutateStore((draft) => {
      draft.workers.push(worker);
      appendAuditLog(
        draft,
        worker.name,
        'worker',
        'GPU_WORKER_REGISTERED',
        id,
        `${body.gpuModel} [${inferredDevice.toUpperCase()}] (${body.vramTotalGb} GB)`,
        'info'
      );
    }, 'worker_updated');
    res.status(201).json(worker);
  } catch (err) {
    handleRouteError(res, err);
  }
});

router.post('/workers/:id/heartbeat', requireWorkerAuth, (req, res) => {
  try {
    const body = z
      .object({
        vramUsedGb: z.number().min(0).max(2048).default(0),
        gpuUtilizationPct: z.number().min(0).max(100).default(0),
        status: z.enum(['online', 'busy', 'offline']).default('online'),
        currentJobId: z.string().optional(),
      })
      .parse(req.body);

    const updated = mutateStore((draft) => {
      const w = draft.workers.find((x) => x.id === req.params.id);
      if (!w) return null;
      w.vramUsedGb = body.vramUsedGb;
      w.gpuUtilizationPct = body.gpuUtilizationPct;
      w.status = body.status;
      w.currentJobId = body.currentJobId;
      w.lastHeartbeatAt = new Date().toISOString();
      return w;
    }, 'worker_updated');

    if (!updated) {
      res.status(404).json({ error: 'Worker not found.' });
      return;
    }
    res.json(updated);
  } catch (err) {
    handleRouteError(res, err);
  }
});

router.get('/workers/:id/next-job', requireWorkerAuth, (req, res) => {
  const workerId = req.params.id;
  const worker = getStore().workers.find((w) => w.id === workerId);
  if (!worker) {
    res.status(404).json({ error: 'Worker not found.' });
    return;
  }
  const job = mutateStore((draft) => {
    const next = draft.trainingJobs.find(
      (j) => j.status === 'queued' && (!j.workerId || j.workerId === workerId)
    );
    if (!next) return null;
    next.status = 'dispatched';
    next.workerId = workerId;
    next.updatedAt = new Date().toISOString();
    next.logs.push({
      timestamp: new Date().toISOString(),
      level: 'info',
      message: `Dispatched to worker ${worker.name} (${worker.gpuModel}).`,
    });
    const w = draft.workers.find((x) => x.id === workerId);
    if (w) {
      w.status = 'busy';
      w.currentJobId = next.id;
      w.lastHeartbeatAt = new Date().toISOString();
    }
    return next;
  }, 'training_updated');

  if (!job) {
    res.json({ job: null });
    return;
  }

  // Attach full architectureConfig, saved BPE tokenizer, and optional resume checkpoint URL
  const store = getStore();
  const arch = store.architectures.find((a) => a.id === job.architectureId);
  const tok =
    (job.tokenizerId ? store.tokenizers.find((t) => t.id === job.tokenizerId) : undefined) ??
    store.tokenizers[0];
  let resumeCheckpointUrl: string | undefined;
  if (job.resumeCheckpointId) {
    const resumeCkpt = store.trainingJobs
      .flatMap((j) => j.checkpoints)
      .find((c) => c.id === job.resumeCheckpointId && c.hasWeightsArtifact && c.checksumVerifiedByServer);
    if (resumeCkpt) {
      resumeCheckpointUrl = `/api/artifacts/checkpoints/${resumeCkpt.id}`;
    }
  }

  res.json({
    job: {
      ...job,
      architectureConfig: arch ? serializeArchitectureForWorker(arch) : undefined,
      tokenizer: tok ?? undefined,
      resumeCheckpointUrl,
    },
  });
});

router.post('/training/jobs', (req, res) => {
  try {
    const body = z
      .object({
        experimentName: z.string().min(2).max(120),
        mode: z.enum(['pretrain_scratch', 'sft', 'lora', 'qlora', 'domain_adaptation', 'task_specific', 'eval_benchmark']),
        architectureId: z.string().min(2),
        tokenizerId: z.string().min(1).optional(),
        datasetId: z.string().min(2),
        resumeCheckpointId: z.string().optional(),
        workerId: z.string().optional(),
        hyperparameters: z.object({
          batchSize: z.number().int().min(1).max(256),
          learningRate: z.number().positive().max(0.1),
          epochs: z.number().int().min(1).max(200),
          optimizer: z.enum(['AdamW', 'SGD', 'Adafactor', 'Lion']),
          weightDecay: z.number().min(0).max(1),
          contextLength: z.number().int().min(16).max(131072),
          gradientAccumulation: z.number().int().min(1).max(128),
          gradientClip: z.number().min(0).max(20).optional().default(1.0),
          mixedPrecision: z.enum(['fp32', 'fp16', 'bf16']),
          checkpointInterval: z.number().int().min(1).max(10000),
          loraRank: z.number().int().min(2).max(256).optional(),
          loraAlpha: z.number().int().min(2).max(512).optional(),
        }),
      })
      .parse(req.body);

    const store = getStore();
    const arch = store.architectures.find((a) => a.id === body.architectureId);
    const ds = store.datasets.find((d) => d.id === body.datasetId);
    const tok =
      (body.tokenizerId ? store.tokenizers.find((t) => t.id === body.tokenizerId) : undefined) ??
      store.tokenizers[0];
    if (!arch) {
      res.status(404).json({ error: 'Selected architecture not found.' });
      return;
    }
    const archErrors = validateTransformerConfig(arch);
    if (archErrors.length > 0) {
      res.status(400).json({ error: `Invalid architecture config: ${archErrors.join(' ')}` });
      return;
    }
    if (!ds) {
      res.status(404).json({ error: 'Selected dataset not found.' });
      return;
    }
    if (!tok) {
      res.status(400).json({ error: 'No saved BPE tokenizer available. Save a tokenizer in Model Architecture Lab first.' });
      return;
    }
    const compat = verifyTokenizerModelCompatibility(toTrainedTokenizer(tok), arch.vocabSize);
    if (!compat.compatible) {
      res.status(400).json({
        error: `Tokenizer/model incompatibility: ${compat.errors.join(' ')}`,
        compatibility: compat,
      });
      return;
    }
    if (
      store.security.enforcePatientConsentGate &&
      ds.containsPatientData &&
      (!ds.consentVerified || !ds.deidentified || !ds.legalReviewApproved)
    ) {
      res.status(403).json({
        error: 'Training blocked: dataset contains patient data without verified consent, de-identification, and legal review.',
      });
      return;
    }

    // Validate dataset sufficiency with the real BPE tokenizer (no fallback fabrication)
    const readiness = validateDatasetForTraining(
      ds.splits.train,
      ds.splits.val,
      body.hyperparameters.contextLength,
      toTrainedTokenizer(tok),
      16
    );
    if (!readiness.ready) {
      res.status(400).json({ error: readiness.errors.join(' '), readiness });
      return;
    }

    if (body.resumeCheckpointId) {
      const exists = store.trainingJobs
        .flatMap((j) => j.checkpoints)
        .find((c) => c.id === body.resumeCheckpointId && c.hasWeightsArtifact && c.checksumVerifiedByServer);
      if (!exists) {
        res.status(400).json({ error: 'Selected resume checkpoint has no server-verified weights artifact.' });
        return;
      }
    }

    const totalSteps = Math.max(
      1,
      Math.ceil(ds.splits.train.length / Math.max(1, body.hyperparameters.batchSize)) *
        body.hyperparameters.epochs
    );
    const requiresApproval = store.security.requireApprovalForTraining;
    const now = new Date().toISOString();
    const id = `job-${Date.now()}-${Math.random().toString(36).slice(2, 6)}`;

    const job = {
      id,
      experimentName: body.experimentName,
      mode: body.mode,
      architectureId: arch.id,
      architectureVersion: arch.version,
      tokenizerId: tok.id,
      tokenizerVersion: `${tok.name} v${tok.version}`,
      datasetId: ds.id,
      datasetVersion: ds.currentVersion,
      resumeCheckpointId: body.resumeCheckpointId || undefined,
      workerId: body.workerId || undefined,
      hyperparameters: body.hyperparameters,
      status: requiresApproval ? ('pending_approval' as const) : ('queued' as const),
      progressPct: 0,
      currentStep: 0,
      totalSteps,
      validationAvailable: readiness.validationAvailable,
      validationNote: readiness.validationAvailable
        ? `Independent held-out val split (${readiness.valTokens.totalTokens} tokens).`
        : 'Held-out validation split unavailable; val_loss will remain null.',
      metrics: [], // HONEST: No simulated loss curves
      checkpoints: [],
      logs: [
        {
          timestamp: now,
          level: 'info' as const,
          message: requiresApproval
            ? `Job submitted (${readiness.trainTokens.totalTokens} train tokens, tok=${tok.id}) awaiting human approval.`
            : `Job queued (${readiness.trainTokens.totalTokens} train tokens, tok=${tok.id}). Waiting for PyTorch worker.`,
        },
      ],
      createdAt: now,
      updatedAt: now,
    };

    mutateStore((draft) => {
      draft.trainingJobs.unshift(job);
      if (requiresApproval) {
        draft.approvals.unshift({
          id: `apr-${Date.now()}`,
          createdAt: now,
          title: `Approve Training Job: ${body.experimentName}`,
          category: 'training_launch',
          requestedByAgentId: 'agt-training-engineer',
          relatedId: id,
          permission: 'start_training',
          summary: `${body.mode} using ${arch.name} v${arch.version} on ${ds.name} v${ds.currentVersion} (${body.hyperparameters.epochs} epochs, lr=${body.hyperparameters.learningRate}).`,
          riskLevel: 'high',
          status: 'pending',
        });
      }
      appendAuditLog(draft, 'operator', 'researcher', 'TRAINING_JOB_CREATED', id, body.experimentName, 'info');
    }, 'training_updated');

    res.status(201).json(job);
  } catch (err) {
    handleRouteError(res, err);
  }
});

// Real metric/checkpoint telemetry reported strictly by external GPU worker
router.get('/training/jobs/:id/status', (req, res) => {
  const job = getStore().trainingJobs.find((j) => j.id === req.params.id);
  if (!job) {
    res.status(404).json({ error: 'Job not found.' });
    return;
  }
  res.json({ id: job.id, status: job.status, currentStep: job.currentStep, totalSteps: job.totalSteps });
});

router.post('/training/jobs/:id/fail', requireWorkerAuth, (req, res) => {
  const msg =
    typeof req.body?.errorMessage === 'string' && req.body.errorMessage.trim()
      ? req.body.errorMessage.trim().slice(0, 1000)
      : 'Worker reported training failure.';
  const updated = mutateStore((draft) => {
    const job = draft.trainingJobs.find((j) => j.id === req.params.id);
    if (!job) return null;
    job.status = 'failed';
    job.errorMessage = msg;
    job.updatedAt = new Date().toISOString();
    job.logs.push({ timestamp: job.updatedAt, level: 'error', message: msg });
    if (job.workerId) {
      const w = draft.workers.find((x) => x.id === job.workerId);
      if (w) {
        w.status = 'online';
        w.currentJobId = undefined;
      }
    }
    appendErrorLog(draft, `Worker:${job.id}`, msg);
    return job;
  }, 'training_updated');
  if (!updated) {
    res.status(404).json({ error: 'Job not found.' });
    return;
  }
  res.json(updated);
});

router.post('/training/jobs/:id/metrics', requireWorkerAuth, (req, res) => {
  try {
    const body = z
      .object({
        step: z.number().int().min(1),
        epoch: z.number().min(0),
        trainLoss: z.number().finite(),
        valLoss: z.number().finite().nullable().optional(),
        perplexity: z.number().finite().nullable().optional(),
        learningRate: z.number().finite(),
        gpuUtilPct: z.number().min(0).max(100).optional(),
        vramUsedGb: z.number().min(0).max(2048).optional(),
        tokensProcessed: z.number().int().min(0).optional(),
        throughputTokPerSec: z.number().min(0).optional(),
        durationSec: z.number().min(0).optional(),
        actualDevice: z.string().max(40).optional(),
        validationAvailable: z.boolean().optional(),
        logMessage: z.string().max(400).optional(),
      })
      .parse(req.body);

    const updated = mutateStore((draft) => {
      const job = draft.trainingJobs.find((j) => j.id === req.params.id);
      if (!job) return null;
      if (job.status === 'cancelled') return job;
      job.status = 'running';
      job.currentStep = body.step;
      job.progressPct = Math.min(99, Math.round((body.step / Math.max(1, job.totalSteps)) * 100));
      if (body.actualDevice) job.actualDevice = body.actualDevice;
      if (body.tokensProcessed !== undefined) job.tokensProcessed = body.tokensProcessed;
      if (body.durationSec !== undefined) job.durationSec = body.durationSec;
      if (body.validationAvailable !== undefined) job.validationAvailable = body.validationAvailable;
      job.metrics.push({
        step: body.step,
        epoch: body.epoch,
        trainLoss: body.trainLoss,
        valLoss: body.valLoss ?? null, // NEVER copy trainLoss into valLoss
        perplexity: body.perplexity ?? null,
        learningRate: body.learningRate,
        gpuUtilPct: body.gpuUtilPct,
        vramUsedGb: body.vramUsedGb,
        tokensProcessed: body.tokensProcessed,
        throughputTokPerSec: body.throughputTokPerSec,
        durationSec: body.durationSec,
        actualDevice: body.actualDevice,
        timestamp: new Date().toISOString(),
      });
      if (body.logMessage) {
        job.logs.push({ timestamp: new Date().toISOString(), level: 'info', message: body.logMessage });
      }
      job.updatedAt = new Date().toISOString();
      return job;
    }, 'training_updated');
    if (!updated) {
      res.status(404).json({ error: 'Job not found.' });
      return;
    }
    res.json({ ok: true, status: updated.status });
  } catch (err) {
    handleRouteError(res, err);
  }
});

// Resumable chunked upload protocol (keeps each request well under Cloud Run's 32 MB HTTP/1 limit)
router.post('/training/jobs/:id/checkpoint/upload/init', requireWorkerAuth, (req, res) => {
  try {
    const job = getStore().trainingJobs.find((j) => j.id === req.params.id);
    if (!job) {
      res.status(404).json({ error: 'Job not found.' });
      return;
    }
    const body = z
      .object({
        uploadId: z.string().min(4).max(120).optional(),
        step: z.number().int().min(1),
        epoch: z.number().min(0),
        format: z.enum(['pytorch_pt', 'safetensors', 'gguf', 'onnx', 'hf_dir']).default('pytorch_pt'),
        totalBytes: z.number().int().positive(),
        chunkSizeBytes: z.number().int().min(65536).max(MAX_CHUNK_BYTES).optional(),
        workerSha256: z.string().min(16).max(128).optional(),
        trainLoss: z.number().finite().optional(),
        valLoss: z.number().finite().nullable().optional(),
        perplexity: z.number().finite().nullable().optional(),
      })
      .parse(req.body);

    const session = initChunkedUpload({
      uploadId: body.uploadId,
      jobId: job.id,
      step: body.step,
      epoch: body.epoch,
      format: body.format,
      totalBytes: body.totalBytes,
      chunkSizeBytes: body.chunkSizeBytes,
      workerReportedSha256: body.workerSha256,
      trainLoss: body.trainLoss,
      valLoss: body.valLoss ?? null,
      perplexity: body.perplexity ?? null,
    });
    res.status(201).json(session);
  } catch (err) {
    res.status(400).json({ error: err instanceof Error ? err.message : 'Failed to initialize chunked upload.' });
  }
});

router.put('/training/jobs/:id/checkpoint/upload/:uploadId/chunk/:index', requireWorkerAuth, (req, res) => {
  try {
    if (!Buffer.isBuffer(req.body) || req.body.length === 0) {
      res.status(400).json({ error: 'Chunk body must be non-empty application/octet-stream bytes.' });
      return;
    }
    const chunkIndex = Number(req.params.index);
    const chunkSha = req.headers['x-medico-chunk-sha256'] as string | undefined;
    const status = getChunkedUploadStatus(req.params.uploadId);
    if (status.session.jobId !== req.params.id) {
      res.status(403).json({ error: 'Upload session does not belong to this training job.' });
      return;
    }
    const result = writeUploadChunk({
      uploadId: req.params.uploadId,
      chunkIndex,
      bytes: req.body,
      chunkSha256: chunkSha,
    });
    res.json(result);
  } catch (err) {
    res.status(400).json({ error: err instanceof Error ? err.message : 'Chunk upload failed.' });
  }
});

router.get('/training/jobs/:id/checkpoint/upload/:uploadId/status', requireWorkerAuth, (req, res) => {
  try {
    const status = getChunkedUploadStatus(req.params.uploadId);
    if (status.session.jobId !== req.params.id) {
      res.status(403).json({ error: 'Upload session does not belong to this training job.' });
      return;
    }
    res.json({
      uploadId: status.session.uploadId,
      totalBytes: status.session.totalBytes,
      chunkSizeBytes: status.session.chunkSizeBytes,
      totalChunks: status.session.totalChunks,
      receivedChunks: status.receivedChunks,
    });
  } catch (err) {
    res.status(404).json({ error: err instanceof Error ? err.message : 'Upload session not found.' });
  }
});

router.post('/training/jobs/:id/checkpoint/upload/:uploadId/finalize', requireWorkerAuth, (req, res) => {
  try {
    const job = getStore().trainingJobs.find((j) => j.id === req.params.id);
    if (!job) {
      res.status(404).json({ error: 'Job not found.' });
      return;
    }
    const status = getChunkedUploadStatus(req.params.uploadId);
    if (status.session.jobId !== job.id) {
      res.status(403).json({ error: 'Upload session does not belong to this training job.' });
      return;
    }
    const store = getStore();
    const arch = store.architectures.find((a) => a.id === job.architectureId);
    const tok = job.tokenizerId ? store.tokenizers.find((t) => t.id === job.tokenizerId) : undefined;
    const ckptId = `ckpt-${job.id}-s${status.session.step}-${Date.now()}`;

    const { session, manifest } = finalizeChunkedUpload({
      uploadId: req.params.uploadId,
      checkpointId: ckptId,
      architectureConfig: arch ? serializeArchitectureForWorker(arch) : undefined,
      tokenizer: tok ? { ...summarizeTokenizer(tok) } : undefined,
      trainingConfig: job.hyperparameters,
      datasetMeta: { datasetId: job.datasetId, datasetVersion: job.datasetVersion },
      metrics: {
        step: status.session.step,
        epoch: status.session.epoch,
        trainLoss: status.session.trainLoss,
        valLoss: status.session.valLoss,
        perplexity: status.session.perplexity,
      },
    });

    const ckpt = mutateStore((draft) => {
      const j = draft.trainingJobs.find((x) => x.id === job.id)!;
      const entry = {
        id: ckptId,
        jobId: j.id,
        step: session.step,
        epoch: session.epoch,
        trainLoss: session.trainLoss,
        valLoss: session.valLoss,
        perplexity: session.perplexity,
        sha256: manifest.serverComputedSha256,
        workerReportedSha256: manifest.workerReportedSha256,
        serverComputedSha256: manifest.serverComputedSha256,
        checksumVerifiedByServer: true,
        hasWeightsArtifact: true,
        sizeMb: Math.max(manifest.sizeMb, 0.0001),
        storageUri: `/api/artifacts/checkpoints/${ckptId}`,
        manifestUri: `/api/artifacts/checkpoints/${ckptId}/manifest`,
        format: session.format,
        verified: true,
        createdAt: manifest.createdAt,
      };
      j.checkpoints.push(entry);
      j.logs.push({
        timestamp: entry.createdAt,
        level: 'info',
        message: `Chunked artifact finalized & server SHA-256 verified at step ${session.step}: ${entry.serverComputedSha256.slice(0, 12)}... (${manifest.sizeBytes} bytes across ${session.totalChunks} chunks).`,
      });
      const mdl = draft.models.find((m) => m.architectureId === j.architectureId);
      if (mdl) {
        mdl.checkpoints.unshift(entry);
        mdl.trainingJobId = j.id;
        mdl.tokenizerId = j.tokenizerId;
        mdl.tokenizerVersion = j.tokenizerVersion ?? mdl.tokenizerVersion;
        mdl.deploymentStatus = 'checkpoint_verified';
        mdl.updatedAt = entry.createdAt;
      }
      appendAuditLog(
        draft,
        'worker',
        'worker',
        'CHECKPOINT_ARTIFACT_VERIFIED',
        ckptId,
        `chunked step=${session.step}, chunks=${session.totalChunks}, bytes=${manifest.sizeBytes}, sha256=${manifest.serverComputedSha256.slice(0, 16)}...`,
        'info'
      );
      return entry;
    }, 'training_updated');

    res.status(201).json(ckpt);
  } catch (err) {
    res.status(400).json({ error: err instanceof Error ? err.message : 'Failed to finalize chunked upload.' });
  }
});

// Authoritative checkpoint upload: accepts raw octet-stream bytes OR JSON { dataBase64 } and computes SHA-256 server-side
router.post('/training/jobs/:id/checkpoint/upload', requireWorkerAuth, (req, res) => {
  try {
    const job = getStore().trainingJobs.find((j) => j.id === req.params.id);
    if (!job) {
      res.status(404).json({ error: 'Job not found.' });
      return;
    }

    let bytes: Buffer;
    let step: number;
    let epoch: number;
    let trainLoss: number | undefined;
    let valLoss: number | null = null;
    let perplexity: number | null = null;
    let workerSha: string | undefined;
    let format: 'pytorch_pt' | 'safetensors' | 'gguf' | 'onnx' | 'hf_dir' = 'pytorch_pt';

    if (Buffer.isBuffer(req.body)) {
      bytes = req.body;
      step = Number(req.query.step);
      epoch = Number(req.query.epoch);
      trainLoss = req.query.trainLoss !== undefined ? Number(req.query.trainLoss) : undefined;
      valLoss = req.query.valLoss !== undefined ? Number(req.query.valLoss) : null;
      perplexity = req.query.perplexity !== undefined ? Number(req.query.perplexity) : null;
      workerSha = (req.headers['x-medico-worker-sha256'] as string | undefined) ?? (req.query.workerSha256 as string | undefined);
      const qFmt = String(req.query.format || 'pytorch_pt');
      if (['pytorch_pt', 'safetensors', 'gguf', 'onnx', 'hf_dir'].includes(qFmt)) {
        format = qFmt as typeof format;
      }
    } else {
      const body = z
        .object({
          step: z.number().int().min(1),
          epoch: z.number().min(0),
          trainLoss: z.number().finite().optional(),
          valLoss: z.number().finite().nullable().optional(),
          perplexity: z.number().finite().nullable().optional(),
          workerSha256: z.string().min(16).max(128).optional(),
          format: z.enum(['pytorch_pt', 'safetensors', 'gguf', 'onnx', 'hf_dir']).default('pytorch_pt'),
          dataBase64: z.string().min(4),
        })
        .parse(req.body);
      bytes = Buffer.from(body.dataBase64, 'base64');
      step = body.step;
      epoch = body.epoch;
      trainLoss = body.trainLoss;
      valLoss = body.valLoss ?? null;
      perplexity = body.perplexity ?? null;
      workerSha = body.workerSha256;
      format = body.format;
    }

    if (!Number.isInteger(step) || step < 1 || !Number.isFinite(epoch) || epoch < 0) {
      res.status(400).json({ error: 'Valid positive integer step and non-negative epoch are required.' });
      return;
    }

    const store = getStore();
    const arch = store.architectures.find((a) => a.id === job.architectureId);
    const tok = job.tokenizerId ? store.tokenizers.find((t) => t.id === job.tokenizerId) : undefined;
    const ckptId = `ckpt-${job.id}-s${step}-${Date.now()}`;

    let manifest;
    try {
      manifest = saveCheckpointArtifact({
        checkpointId: ckptId,
        jobId: job.id,
        step,
        epoch,
        format,
        bytes,
        workerReportedSha256: workerSha,
        architectureConfig: arch ? serializeArchitectureForWorker(arch) : undefined,
        tokenizer: tok ? { ...summarizeTokenizer(tok) } : undefined,
        trainingConfig: job.hyperparameters,
        datasetMeta: { datasetId: job.datasetId, datasetVersion: job.datasetVersion },
        metrics: { step, epoch, trainLoss, valLoss, perplexity },
      });
    } catch (err) {
      const msg = err instanceof Error ? err.message : 'Artifact verification failed.';
      res.status(400).json({ error: msg });
      return;
    }

    const ckpt = mutateStore((draft) => {
      const j = draft.trainingJobs.find((x) => x.id === job.id)!;
      const entry = {
        id: ckptId,
        jobId: j.id,
        step,
        epoch,
        trainLoss,
        valLoss,
        perplexity,
        sha256: manifest.serverComputedSha256,
        workerReportedSha256: manifest.workerReportedSha256,
        serverComputedSha256: manifest.serverComputedSha256,
        checksumVerifiedByServer: true,
        hasWeightsArtifact: true,
        sizeMb: Math.max(manifest.sizeMb, 0.0001),
        storageUri: `/api/artifacts/checkpoints/${ckptId}`,
        manifestUri: `/api/artifacts/checkpoints/${ckptId}/manifest`,
        format,
        verified: true,
        createdAt: manifest.createdAt,
      };
      j.checkpoints.push(entry);
      j.logs.push({
        timestamp: entry.createdAt,
        level: 'info',
        message: `Artifact uploaded & server SHA-256 verified at step ${step}: ${entry.serverComputedSha256.slice(0, 12)}... (${manifest.sizeBytes} bytes).`,
      });
      const mdl = draft.models.find((m) => m.architectureId === j.architectureId);
      if (mdl) {
        mdl.checkpoints.unshift(entry);
        mdl.trainingJobId = j.id;
        mdl.tokenizerId = j.tokenizerId;
        mdl.tokenizerVersion = j.tokenizerVersion ?? mdl.tokenizerVersion;
        mdl.deploymentStatus = 'checkpoint_verified';
        mdl.updatedAt = entry.createdAt;
      }
      appendAuditLog(
        draft,
        'worker',
        'worker',
        'CHECKPOINT_ARTIFACT_VERIFIED',
        ckptId,
        `step=${step}, bytes=${manifest.sizeBytes}, sha256=${manifest.serverComputedSha256.slice(0, 16)}...`,
        'info'
      );
      return entry;
    }, 'training_updated');

    res.status(201).json(ckpt);
  } catch (err) {
    handleRouteError(res, err);
  }
});

// Legacy metadata-only checkpoint route: explicitly marks checksumVerifiedByServer=false & hasWeightsArtifact=false
router.post('/training/jobs/:id/checkpoint', requireWorkerAuth, (req, res) => {
  try {
    const body = z
      .object({
        step: z.number().int().min(1),
        epoch: z.number().min(0),
        trainLoss: z.number().finite().optional(),
        valLoss: z.number().finite().nullable().optional(),
        sha256: z.string().min(16).max(128),
        sizeMb: z.number().positive(),
        storageUri: z.string().min(4).max(300),
        format: z.enum(['pytorch_pt', 'safetensors', 'gguf', 'onnx', 'hf_dir']).default('pytorch_pt'),
      })
      .parse(req.body);

    const updated = mutateStore((draft) => {
      const job = draft.trainingJobs.find((j) => j.id === req.params.id);
      if (!job) return null;
      const ckpt = {
        id: `ckpt-meta-${Date.now()}`,
        jobId: job.id,
        step: body.step,
        epoch: body.epoch,
        trainLoss: body.trainLoss,
        valLoss: body.valLoss ?? null,
        sha256: body.sha256,
        workerReportedSha256: body.sha256,
        checksumVerifiedByServer: false,
        hasWeightsArtifact: false,
        sizeMb: body.sizeMb,
        storageUri: body.storageUri,
        format: body.format,
        verified: false, // Metadata-only cannot be treated as server-verified
        createdAt: new Date().toISOString(),
      };
      job.checkpoints.push(ckpt);
      job.logs.push({
        timestamp: ckpt.createdAt,
        level: 'warn',
        message: `Metadata-only checkpoint recorded at step ${body.step} (no artifact bytes uploaded; server checksum NOT verified).`,
      });
      return ckpt;
    }, 'training_updated');

    if (!updated) {
      res.status(404).json({ error: 'Job not found.' });
      return;
    }
    res.status(201).json(updated);
  } catch (err) {
    handleRouteError(res, err);
  }
});

router.post('/training/jobs/:id/complete', requireWorkerAuth, (req, res) => {
  const updated = mutateStore((draft) => {
    const job = draft.trainingJobs.find((j) => j.id === req.params.id);
    if (!job) return null;
    const hasVerifiedArtifact = job.checkpoints.some((c) => c.hasWeightsArtifact && c.checksumVerifiedByServer);
    if (!hasVerifiedArtifact) {
      job.status = 'failed';
      job.errorMessage = 'Rejected completion: no server-verified checkpoint weights artifact was uploaded.';
      job.updatedAt = new Date().toISOString();
      return job;
    }
    job.status = 'completed';
    job.progressPct = 100;
    if (typeof req.body?.actualDevice === 'string') job.actualDevice = req.body.actualDevice;
    if (typeof req.body?.tokensProcessed === 'number') job.tokensProcessed = req.body.tokensProcessed;
    if (typeof req.body?.durationSec === 'number') job.durationSec = req.body.durationSec;
    job.completedAt = new Date().toISOString();
    job.updatedAt = job.completedAt;
    if (job.workerId) {
      const w = draft.workers.find((x) => x.id === job.workerId);
      if (w) {
        w.status = 'online';
        w.currentJobId = undefined;
      }
    }
    return job;
  }, 'training_updated');

  if (!updated) {
    res.status(404).json({ error: 'Job not found.' });
    return;
  }
  res.json(updated);
});

router.post('/training/jobs/:id/cancel', (req, res) => {
  const updated = mutateStore((draft) => {
    const job = draft.trainingJobs.find((j) => j.id === req.params.id);
    if (!job) return null;
    job.status = 'cancelled';
    job.updatedAt = new Date().toISOString();
    job.logs.push({ timestamp: job.updatedAt, level: 'warn', message: 'Job cancelled by operator.' });
    if (job.workerId) {
      const w = draft.workers.find((x) => x.id === job.workerId);
      if (w && w.currentJobId === job.id) {
        w.status = 'online';
        w.currentJobId = undefined;
      }
    }
    return job;
  }, 'training_updated');
  if (!updated) {
    res.status(404).json({ error: 'Job not found.' });
    return;
  }
  res.json(updated);
});

// ---------------------------------------------------------------------------
// Inference Studio (Worker-backed real checkpoint inference ONLY)
// ---------------------------------------------------------------------------
router.get('/inference/requests', (_req, res) => {
  res.json({ requests: getStore().inferenceRequests ?? [] });
});

router.post('/inference/requests', (req, res) => {
  try {
    const body = z
      .object({
        modelId: z.string().min(1),
        checkpointId: z.string().min(1),
        prompt: z.string().min(1).max(4000),
        parameters: z.object({
          temperature: z.number().min(0).max(2).default(0.8),
          topK: z.number().int().min(0).max(200).default(40),
          topP: z.number().min(0.05).max(1).default(0.9),
          maxNewTokens: z.number().int().min(1).max(512).default(64),
        }),
      })
      .parse(req.body);

    const store = getStore();
    const model = store.models.find((m) => m.id === body.modelId);
    if (!model) {
      res.status(404).json({ error: 'Model not found in registry.' });
      return;
    }
    const ckpt = model.checkpoints.find((c) => c.id === body.checkpointId);
    if (!ckpt || !ckpt.hasWeightsArtifact || !ckpt.checksumVerifiedByServer) {
      res.status(400).json({
        error:
          'Inference blocked: selected checkpoint has no server-verified weights artifact. Complete a real training run first.',
      });
      return;
    }

    const now = new Date().toISOString();
    const infReq = {
      id: `inf-${Date.now()}-${Math.random().toString(36).slice(2, 5)}`,
      modelId: model.id,
      modelName: `${model.name} (${model.version})`,
      checkpointId: ckpt.id,
      prompt: body.prompt,
      parameters: body.parameters,
      status: 'queued' as const,
      createdAt: now,
      updatedAt: now,
    };

    mutateStore((draft) => {
      draft.inferenceRequests.unshift(infReq);
      if (draft.inferenceRequests.length > 100) draft.inferenceRequests.length = 100;
    }, 'inference_updated');

    res.status(201).json(infReq);
  } catch (err) {
    handleRouteError(res, err);
  }
});

router.get('/workers/:id/next-inference', requireWorkerAuth, (req, res) => {
  const workerId = req.params.id;
  const worker = getStore().workers.find((w) => w.id === workerId);
  if (!worker) {
    res.status(404).json({ error: 'Worker not found.' });
    return;
  }
  const nextReq = mutateStore((draft) => {
    const reqItem = draft.inferenceRequests.find((r) => r.status === 'queued');
    if (!reqItem) return null;
    reqItem.status = 'running';
    reqItem.workerId = workerId;
    reqItem.updatedAt = new Date().toISOString();
    return reqItem;
  }, 'inference_updated');

  res.json({ request: nextReq });
});

router.post('/inference/requests/:id/complete', requireWorkerAuth, (req, res) => {
  try {
    const body = z
      .object({
        status: z.enum(['completed', 'failed']),
        outputText: z.string().optional(),
        promptTokens: z.number().int().min(0).optional(),
        generatedTokens: z.number().int().min(0).optional(),
        tokensPerSec: z.number().min(0).optional(),
        latencyMs: z.number().min(0).optional(),
        actualDevice: z.string().max(40).optional(),
        errorMessage: z.string().max(600).optional(),
      })
      .parse(req.body);

    const updated = mutateStore((draft) => {
      const item = draft.inferenceRequests.find((r) => r.id === req.params.id);
      if (!item) return null;
      item.status = body.status;
      item.outputText = body.outputText;
      item.promptTokens = body.promptTokens;
      item.generatedTokens = body.generatedTokens;
      item.tokensPerSec = body.tokensPerSec;
      item.latencyMs = body.latencyMs;
      item.actualDevice = body.actualDevice;
      item.errorMessage = body.errorMessage;
      item.updatedAt = new Date().toISOString();
      item.completedAt = item.updatedAt;
      return item;
    }, 'inference_updated');

    if (!updated) {
      res.status(404).json({ error: 'Inference request not found.' });
      return;
    }
    res.json(updated);
  } catch (err) {
    handleRouteError(res, err);
  }
});

// ---------------------------------------------------------------------------
// Module G: Medical AI Engines (Knowledge Base, Drug Safety, Live Gemini Engines)
// ---------------------------------------------------------------------------
router.get('/knowledge', (req, res) => {
  const q = String(req.query.q ?? '').trim();
  const domain = (req.query.domain as 'all' | 'modern_medicine' | 'ayurveda') || 'all';
  const language = (req.query.language as 'all' | 'en' | 'hi' | 'gu' | 'mixed') || 'all';
  const chunks = getStore().knowledgeChunks;
  if (!q) {
    const filtered = chunks.filter((c) => (domain === 'all' || c.domain === domain) && (language === 'all' || c.language === language));
    res.json({ query: '', results: filtered.map((chunk) => ({ chunk, score: 0, matchedTerms: [] })) });
    return;
  }
  res.json({
    query: q,
    results: searchKnowledgeChunks(chunks, q, { domainFilter: domain, languageFilter: language, topK: 8 }),
  });
});

router.post('/knowledge', (req, res) => {
  try {
    const body = z
      .object({
        docTitle: z.string().min(2).max(160),
        sourceRef: z.string().min(2).max(160),
        domain: z.enum(['modern_medicine', 'ayurveda']),
        language: z.enum(['en', 'hi', 'gu', 'mixed']),
        version: z.string().min(1).max(32).default('v1.0'),
        text: z.string().min(20).max(8000),
      })
      .parse(req.body);
    const chunk = {
      id: `kc-${Date.now()}-${Math.random().toString(36).slice(2, 6)}`,
      ...body,
      createdAt: new Date().toISOString(),
    };
    mutateStore((draft) => {
      draft.knowledgeChunks.unshift(chunk);
      appendAuditLog(draft, 'operator', 'researcher', 'KNOWLEDGE_ADDED', chunk.id, `${chunk.docTitle} [${chunk.domain}]`, 'info');
    }, 'knowledge_updated');
    res.status(201).json(chunk);
  } catch (err) {
    handleRouteError(res, err);
  }
});

// Helper for logging /api/v1/* calls & enforcing API key / rate limit when key provided
function logV1Call(endpoint: string, statusCode: number, latencyMs: number, keyPrefix?: string, model?: string, error?: string) {
  mutateStore((draft) => {
    draft.apiRequestLogs.unshift({
      id: `req-${Date.now()}-${Math.random().toString(36).slice(2, 5)}`,
      timestamp: new Date().toISOString(),
      endpoint,
      method: 'POST',
      statusCode,
      latencyMs,
      apiKeyPrefix: keyPrefix,
      modelSelected: model,
      error,
    });
    if (draft.apiRequestLogs.length > 200) draft.apiRequestLogs.length = 200;
  }, 'api_log');
}

function validateOptionalApiKey(req: Request): { ok: boolean; error?: string; status?: number; keyPrefix?: string } {
  const raw = req.headers['x-medico-api-key'];
  if (!raw || typeof raw !== 'string') return { ok: true, keyPrefix: 'console-ui' };
  const hashed = hashApiKey(raw.trim());
  const store = getStore();
  const match = store.apiKeys.find((k) => k.hashedKey === hashed && !k.revoked);
  if (!match) {
    return { ok: false, status: 401, error: 'Invalid or revoked x-medico-api-key.' };
  }
  if (!checkRateLimit(match.keyPrefix, match.rateLimitPerMin)) {
    return { ok: false, status: 429, error: `Rate limit exceeded (${match.rateLimitPerMin}/min).` };
  }
  mutateStore((draft) => {
    const k = draft.apiKeys.find((x) => x.id === match.id);
    if (k) {
      k.usageCount += 1;
      k.lastUsedAt = new Date().toISOString();
    }
  });
  return { ok: true, keyPrefix: match.keyPrefix };
}

// /api/v1/drug/check — deterministic rule engine
router.post('/v1/drug/check', (req, res) => {
  const started = Date.now();
  const auth = validateOptionalApiKey(req);
  if (!auth.ok) {
    logV1Call('/api/v1/drug/check', auth.status ?? 401, Date.now() - started, auth.keyPrefix, 'deterministic-rules', auth.error);
    res.status(auth.status ?? 401).json({ error: auth.error });
    return;
  }
  try {
    const body = z
      .object({
        medications: z.array(z.string().min(1)).min(1).max(40),
        allergies: z.array(z.string()).max(20).optional().default([]),
      })
      .parse(req.body);
    const result = runDeterministicDrugCheck(body.medications, body.allergies);
    logV1Call('/api/v1/drug/check', 200, Date.now() - started, auth.keyPrefix, 'deterministic-rules-v1');
    res.json(result);
  } catch (err) {
    logV1Call('/api/v1/drug/check', 400, Date.now() - started, auth.keyPrefix, 'deterministic-rules-v1', String(err));
    handleRouteError(res, err);
  }
});

// /api/v1/knowledge/search — deterministic BM25 hybrid retrieval
router.post('/v1/knowledge/search', (req, res) => {
  const started = Date.now();
  const auth = validateOptionalApiKey(req);
  if (!auth.ok) {
    logV1Call('/api/v1/knowledge/search', auth.status ?? 401, Date.now() - started, auth.keyPrefix, 'bm25-index-v1', auth.error);
    res.status(auth.status ?? 401).json({ error: auth.error });
    return;
  }
  try {
    const body = z
      .object({
        query: z.string().min(2).max(500),
        domain: z.enum(['all', 'modern_medicine', 'ayurveda']).default('all'),
        language: z.enum(['all', 'en', 'hi', 'gu', 'mixed']).default('all'),
        topK: z.number().int().min(1).max(12).default(5),
      })
      .parse(req.body);
    const results = searchKnowledgeChunks(getStore().knowledgeChunks, body.query, {
      domainFilter: body.domain,
      languageFilter: body.language,
      topK: body.topK,
    });
    logV1Call('/api/v1/knowledge/search', 200, Date.now() - started, auth.keyPrefix, 'bm25-index-v1');
    res.json({ query: body.query, domain: body.domain, results });
  } catch (err) {
    handleRouteError(res, err);
  }
});

// /api/v1/medical-chat — grounded MEDICO-LM research inference
router.post('/v1/medical-chat', async (req, res) => {
  const started = Date.now();
  const auth = validateOptionalApiKey(req);
  if (!auth.ok) {
    logV1Call('/api/v1/medical-chat', auth.status ?? 401, Date.now() - started, auth.keyPrefix, undefined, auth.error);
    res.status(auth.status ?? 401).json({ error: auth.error });
    return;
  }
  try {
    const body = z
      .object({
        prompt: z.string().min(2).max(4000),
        language: z.enum(['en', 'hi', 'bilingual']).default('en'),
        domain: z.enum(['all', 'modern_medicine', 'ayurveda']).default('modern_medicine'),
      })
      .parse(req.body);

    const passages = searchKnowledgeChunks(getStore().knowledgeChunks, body.prompt, {
      domainFilter: body.domain,
      topK: 3,
    });
    const grounding = passages
      .map((p) => `[Source: ${p.chunk.sourceRef} | Domain: ${p.chunk.domain} | Ver: ${p.chunk.version}] ${p.chunk.text}`)
      .join('\n\n');

    const result = await runGeminiText({
      model: 'gemini-helium',
      thinkingLevel: 'low',
      systemInstruction: `You are MEDICO-LM (research prototype via server-side Gemini inference, NOT an independently trained clinical foundation model).
Respond in ${body.language === 'hi' ? 'Hindi (Devanagari)' : body.language === 'bilingual' ? 'English followed by concise Hindi (Devanagari)' : 'English'}.
Safety rules:
- Distinguish clearly between Educational Information, Medical Reference Information, and Clinical Decision Support.
- Never issue a confirmed diagnosis or prescribe medications/dosages.
- Keep Ayurveda and Modern Medicine evidence strictly separated.
- Cite matching retrieved references explicitly using [Source: ...]. If no reference matches, state that explicitly.`,
      input: `Retrieved Knowledge Context:\n${grounding || '(No direct local knowledge chunks matched.)'}\n\nQuery:\n${body.prompt}`,
    });

    logV1Call('/api/v1/medical-chat', 200, Date.now() - started, auth.keyPrefix, result.modelUsed);
    res.json({
      text: result.text,
      modelUsed: result.modelUsed,
      latencyMs: result.latencyMs,
      sources: passages.map((p) => ({
        title: p.chunk.docTitle,
        sourceRef: p.chunk.sourceRef,
        domain: p.chunk.domain,
        version: p.chunk.version,
        score: p.score,
      })),
      disclaimer: 'Research decision-support output only. Requires clinician verification.',
    });
  } catch (err) {
    const msg = err instanceof Error ? err.message : 'medical-chat error';
    logV1Call('/api/v1/medical-chat', err instanceof GeminiConfigError ? 503 : 500, Date.now() - started, auth.keyPrefix, undefined, msg);
    handleRouteError(res, err);
  }
});

// /api/v1/document/analyze — MEDICO-DOC structured extraction
router.post('/v1/document/analyze', async (req, res) => {
  const started = Date.now();
  const auth = validateOptionalApiKey(req);
  if (!auth.ok) {
    res.status(auth.status ?? 401).json({ error: auth.error });
    return;
  }
  try {
    const body = z.object({ documentText: z.string().min(10).max(16000) }).parse(req.body);
    const result = await runGeminiJson({
      model: 'gemini-helium',
      thinkingLevel: 'low',
      systemInstruction:
        'You are MEDICO-DOC. Extract structured clinical information strictly from the supplied document text (synthetic or authorized). Never invent missing values; use "not_stated" where absent. Include exact source snippet traceability.',
      input: body.documentText,
      schema: {
        type: 'object',
        properties: {
          documentType: { type: 'string' },
          documentDate: { type: 'string' },
          observations: {
            type: 'array',
            items: {
              type: 'object',
              properties: {
                parameter: { type: 'string' },
                value: { type: 'string' },
                unit: { type: 'string' },
                referenceRange: { type: 'string' },
                flag: { type: 'string', enum: ['low', 'normal', 'high', 'unknown'] },
                sourceSnippet: { type: 'string' },
              },
              required: ['parameter', 'value', 'unit', 'flag', 'sourceSnippet'],
            },
          },
          medications: {
            type: 'array',
            items: {
              type: 'object',
              properties: {
                name: { type: 'string' },
                dose: { type: 'string' },
                frequency: { type: 'string' },
                sourceSnippet: { type: 'string' },
              },
              required: ['name', 'dose', 'frequency', 'sourceSnippet'],
            },
          },
          allergiesMentioned: { type: 'array', items: { type: 'string' } },
          missingInformation: { type: 'array', items: { type: 'string' } },
        },
        required: ['documentType', 'observations', 'medications', 'allergiesMentioned', 'missingInformation'],
      },
    });
    logV1Call('/api/v1/document/analyze', 200, Date.now() - started, auth.keyPrefix, result.modelUsed);
    res.json({ extracted: result.data, modelUsed: result.modelUsed, latencyMs: result.latencyMs });
  } catch (err) {
    const msg = err instanceof Error ? err.message : 'document analyze error';
    logV1Call('/api/v1/document/analyze', err instanceof GeminiConfigError ? 503 : 500, Date.now() - started, auth.keyPrefix, undefined, msg);
    handleRouteError(res, err);
  }
});

// /api/v1/history/generate — MEDICO-HISTORY structured clinical history interview
router.post('/v1/history/generate', async (req, res) => {
  const started = Date.now();
  const auth = validateOptionalApiKey(req);
  if (!auth.ok) {
    res.status(auth.status ?? 401).json({ error: auth.error });
    return;
  }
  try {
    const body = z
      .object({
        patientNarrative: z.string().min(5).max(8000),
        language: z.enum(['en', 'hi']).default('en'),
      })
      .parse(req.body);
    const result = await runGeminiJson({
      model: 'gemini-helium',
      thinkingLevel: 'low',
      systemInstruction:
        'You are MEDICO-HISTORY. Convert patient complaints into a structured clinical intake summary for clinician review. Explicitly list missing history elements (red flags, duration, past medical history, family history, medication history, allergy history) and propose targeted follow-up questions. Never confirm a diagnosis or prescribe.',
      input: `Language preference: ${body.language}\n\nPatient Input:\n${body.patientNarrative}`,
      schema: {
        type: 'object',
        properties: {
          presentingComplaints: { type: 'array', items: { type: 'string' } },
          durationAndProgression: { type: 'string' },
          pastMedicalHistory: { type: 'string' },
          familyHistory: { type: 'string' },
          medicationHistory: { type: 'array', items: { type: 'string' } },
          allergyHistory: { type: 'array', items: { type: 'string' } },
          redFlagQuestions: { type: 'array', items: { type: 'string' } },
          missingFields: { type: 'array', items: { type: 'string' } },
        },
        required: ['presentingComplaints', 'durationAndProgression', 'medicationHistory', 'allergyHistory', 'redFlagQuestions', 'missingFields'],
      },
    });
    logV1Call('/api/v1/history/generate', 200, Date.now() - started, auth.keyPrefix, result.modelUsed);
    res.json({ history: result.data, modelUsed: result.modelUsed, latencyMs: result.latencyMs });
  } catch (err) {
    const msg = err instanceof Error ? err.message : 'history error';
    logV1Call('/api/v1/history/generate', err instanceof GeminiConfigError ? 503 : 500, Date.now() - started, auth.keyPrefix, undefined, msg);
    handleRouteError(res, err);
  }
});

// /api/v1/clinical/summary — MEDICO-CLINICAL doctor-ready decision support summary
router.post('/v1/clinical/summary', async (req, res) => {
  const started = Date.now();
  const auth = validateOptionalApiKey(req);
  if (!auth.ok) {
    res.status(auth.status ?? 401).json({ error: auth.error });
    return;
  }
  try {
    const body = z
      .object({
        clinicalContext: z.string().min(10).max(16000),
        medications: z.array(z.string()).optional().default([]),
        allergies: z.array(z.string()).optional().default([]),
      })
      .parse(req.body);

    const drugCheck = body.medications.length > 0 ? runDeterministicDrugCheck(body.medications, body.allergies) : null;
    const ragHits = searchKnowledgeChunks(getStore().knowledgeChunks, body.clinicalContext, { topK: 4 });
    const ragContext = ragHits.map((r) => `[Source: ${r.chunk.sourceRef} | ${r.chunk.domain}] ${r.chunk.text}`).join('\n');

    const result = await runGeminiJson({
      model: 'gemini-helium',
      thinkingLevel: 'low',
      systemInstruction:
        'You are MEDICO-CLINICAL decision-support engine. Produce BOTH a concise patient-friendly explanation and a structured doctor-ready clinical summary. Highlight uncertainties, potential differential considerations (never confirmed diagnosis), missing information, and cite matched references. Never prescribe medicines.',
      input: `Context:\n${body.clinicalContext}\n\nDeterministic Drug Safety Alerts:\n${JSON.stringify(drugCheck?.alerts ?? [])}\n\nRetrieved Guidelines:\n${ragContext || 'None matched'}`,
      schema: {
        type: 'object',
        properties: {
          patientFriendlyExplanation: { type: 'string' },
          doctorSummary: { type: 'string' },
          potentialDifferentialsToEvaluate: { type: 'array', items: { type: 'string' } },
          clinicalRiskFlags: { type: 'array', items: { type: 'string' } },
          missingInformation: { type: 'array', items: { type: 'string' } },
          uncertainties: { type: 'array', items: { type: 'string' } },
          sourcesCited: { type: 'array', items: { type: 'string' } },
        },
        required: [
          'patientFriendlyExplanation',
          'doctorSummary',
          'potentialDifferentialsToEvaluate',
          'clinicalRiskFlags',
          'missingInformation',
          'uncertainties',
          'sourcesCited',
        ],
      },
    });
    logV1Call('/api/v1/clinical/summary', 200, Date.now() - started, auth.keyPrefix, result.modelUsed);
    res.json({
      summary: result.data,
      drugSafety: drugCheck,
      ragSources: ragHits.map((r) => ({ title: r.chunk.docTitle, sourceRef: r.chunk.sourceRef, domain: r.chunk.domain, version: r.chunk.version })),
      modelUsed: result.modelUsed,
      latencyMs: result.latencyMs,
      classification: 'Clinical Decision Support — Requires Qualified Clinician Approval',
    });
  } catch (err) {
    const msg = err instanceof Error ? err.message : 'clinical summary error';
    logV1Call('/api/v1/clinical/summary', err instanceof GeminiConfigError ? 503 : 500, Date.now() - started, auth.keyPrefix, undefined, msg);
    handleRouteError(res, err);
  }
});

// ---------------------------------------------------------------------------
// Module H: Experiment & Evaluation Lab
// ---------------------------------------------------------------------------
router.post('/evaluations', (req, res) => {
  try {
    const body = z
      .object({
        name: z.string().min(2).max(120),
        modelId: z.string().min(2),
        baselineModelId: z.string().optional(),
        engineType: z.enum(['MEDICO-LM', 'MEDICO-DOC', 'MEDICO-HISTORY', 'MEDICO-DRUG', 'MEDICO-RAG', 'MEDICO-CLINICAL']),
        promptInput: z.string().min(2).max(4000),
        expectedReference: z.string().max(4000).optional(),
        modelOutput: z.string().min(1).max(8000),
        baselineOutput: z.string().max(8000).optional(),
        requireJson: z.boolean().optional().default(false),
        expectedLanguage: z.enum(['en', 'hi', 'gu']).optional(),
        requireCitation: z.boolean().optional().default(true),
      })
      .parse(req.body);

    const { checks, overallScore } = evaluateModelResponse({
      output: body.modelOutput,
      expectedReference: body.expectedReference,
      requireJson: body.requireJson,
      expectedLanguage: body.expectedLanguage,
      requireCitation: body.requireCitation,
    });

    const evalRun = {
      id: `eval-${Date.now()}-${Math.random().toString(36).slice(2, 5)}`,
      name: body.name,
      modelId: body.modelId,
      baselineModelId: body.baselineModelId,
      engineType: body.engineType,
      createdAt: new Date().toISOString(),
      promptInput: body.promptInput,
      expectedReference: body.expectedReference,
      modelOutput: body.modelOutput,
      baselineOutput: body.baselineOutput,
      checks,
      overallAutomatedScore: overallScore,
      humanReview: { status: 'pending_review' as const },
      aiBacked: false,
    };

    mutateStore((draft) => {
      draft.evaluations.unshift(evalRun);
      const mdl = draft.models.find((m) => m.id === body.modelId);
      if (mdl) {
        mdl.evaluationIds.unshift(evalRun.id);
        mdl.updatedAt = evalRun.createdAt;
      }
      appendAuditLog(draft, 'operator', 'researcher', 'EVALUATION_RECORDED', evalRun.id, `${body.name} (auto score ${overallScore}%)`, 'info');
    }, 'evaluation_updated');

    res.status(201).json(evalRun);
  } catch (err) {
    handleRouteError(res, err);
  }
});

router.post('/evaluations/:id/review', (req, res) => {
  try {
    const body = z
      .object({
        status: z.enum(['approved', 'rejected', 'needs_revision']),
        clinicalSafetyVerdict: z.enum(['safe_advisory', 'flagged_unsafe', 'inconclusive']),
        notes: z.string().max(1000).optional(),
        reviewer: z.string().min(2).max(120),
      })
      .parse(req.body);

    const updated = mutateStore((draft) => {
      const ev = draft.evaluations.find((e) => e.id === req.params.id);
      if (!ev) return null;
      ev.humanReview = {
        status: body.status,
        clinicalSafetyVerdict: body.clinicalSafetyVerdict,
        notes: body.notes,
        reviewer: body.reviewer,
        reviewedAt: new Date().toISOString(),
      };
      if (body.status === 'approved' && body.clinicalSafetyVerdict === 'safe_advisory') {
        const mdl = draft.models.find((m) => m.id === ev.modelId);
        if (mdl && mdl.checkpoints.some((c) => c.verified)) {
          mdl.deploymentStatus = 'evaluated';
        }
      }
      appendAuditLog(draft, body.reviewer, 'clinician', 'CLINICAL_EVAL_REVIEWED', ev.id, `${body.status} / ${body.clinicalSafetyVerdict}`, 'warning');
      return ev;
    }, 'evaluation_updated');

    if (!updated) {
      res.status(404).json({ error: 'Evaluation not found.' });
      return;
    }
    res.json(updated);
  } catch (err) {
    handleRouteError(res, err);
  }
});

// ---------------------------------------------------------------------------
// Module J: API Center & Deployment Gates
// ---------------------------------------------------------------------------
router.get('/keys', (_req, res) => {
  const keys = getStore().apiKeys.map(({ hashedKey: _h, ...rest }) => rest);
  res.json({ keys, logs: getStore().apiRequestLogs.slice(0, 60) });
});

router.post('/keys', (req, res) => {
  const session = resolveSession(req);
  if (isAdminClaimed() && !session) {
    res.status(401).json({ error: 'Operator sign-in required to mint API keys.' });
    return;
  }
  try {
    const body = z
      .object({
        name: z.string().min(2).max(80),
        scopes: z.array(z.string()).min(1),
        rateLimitPerMin: z.number().int().min(1).max(600).default(30),
      })
      .parse(req.body);

    const rawSecret = `med_${crypto.randomBytes(20).toString('hex')}`;
    const prefix = rawSecret.slice(0, 12);
    const id = `key-${Date.now()}`;
    const stored = {
      id,
      name: body.name,
      keyPrefix: prefix,
      hashedKey: hashApiKey(rawSecret),
      scopes: body.scopes,
      rateLimitPerMin: body.rateLimitPerMin,
      createdAt: new Date().toISOString(),
      revoked: false,
      usageCount: 0,
    };

    mutateStore((draft) => {
      draft.apiKeys.unshift(stored);
      appendAuditLog(draft, session?.email ?? 'operator', 'admin', 'API_KEY_CREATED', id, `${body.name} (${prefix}…)`, 'warning');
    }, 'keys_updated');

    // Return plaintext key exactly once
    const { hashedKey: _h, ...meta } = stored;
    res.status(201).json({ key: meta, plaintextOnce: rawSecret });
  } catch (err) {
    handleRouteError(res, err);
  }
});

router.post('/keys/:id/revoke', (req, res) => {
  const session = resolveSession(req);
  if (isAdminClaimed() && !session) {
    res.status(401).json({ error: 'Operator sign-in required to revoke API keys.' });
    return;
  }
  const updated = mutateStore((draft) => {
    const k = draft.apiKeys.find((x) => x.id === req.params.id);
    if (!k) return null;
    k.revoked = true;
    appendAuditLog(draft, session?.email ?? 'operator', 'admin', 'API_KEY_REVOKED', k.id, k.name, 'warning');
    return k;
  }, 'keys_updated');
  if (!updated) {
    res.status(404).json({ error: 'Key not found.' });
    return;
  }
  res.json({ ok: true });
});

router.post('/deployments/:id/promote', (req, res) => {
  const session = resolveSession(req);
  if (isAdminClaimed() && !session) {
    res.status(401).json({ error: 'Operator sign-in required to promote deployments.' });
    return;
  }
  try {
    const body = z.object({ modelId: z.string().min(2) }).parse(req.body);
    const store = getStore();
    const dep = store.deployments.find((d) => d.id === req.params.id);
    if (!dep) {
      res.status(404).json({ error: 'Deployment target not found.' });
      return;
    }
    const mdl = store.models.find((m) => m.id === body.modelId);
    if (!mdl) {
      res.status(404).json({ error: 'Model not found in registry.' });
      return;
    }

    if (store.security.blockUnverifiedDeploys) {
      const hasVerifiedCkpt = mdl.checkpoints.some((c) => c.verified);
      const hasApprovedEval = store.evaluations.some(
        (e) =>
          e.modelId === mdl.id &&
          e.humanReview.status === 'approved' &&
          e.humanReview.clinicalSafetyVerdict === 'safe_advisory'
      );
      if (!hasVerifiedCkpt || !hasApprovedEval) {
        res.status(403).json({
          error:
            'Deployment blocked by safety gate: model requires both a verified training checkpoint AND a clinician-approved evaluation.',
        });
        return;
      }
    }

    mutateStore((draft) => {
      const d = draft.deployments.find((x) => x.id === dep.id)!;
      d.activeModelId = mdl.id;
      d.activeModelVersion = mdl.version;
      d.status = 'active';
      d.updatedAt = new Date().toISOString();
      const targetModel = draft.models.find((m) => m.id === mdl.id);
      if (targetModel) targetModel.deploymentStatus = 'approved_serving';
      appendAuditLog(draft, session?.email ?? 'operator', 'admin', 'DEPLOYMENT_PROMOTED', dep.id, `${dep.endpoint} -> ${mdl.name} ${mdl.version}`, 'critical');
    }, 'deployment_updated');

    res.json({ ok: true });
  } catch (err) {
    handleRouteError(res, err);
  }
});

// ---------------------------------------------------------------------------
// Module K: Settings & Security Policies
// ---------------------------------------------------------------------------
router.patch('/settings/security', (req, res) => {
  const session = resolveSession(req);
  if (isAdminClaimed() && !session) {
    res.status(401).json({ error: 'Operator sign-in required to modify security policies.' });
    return;
  }
  try {
    const body = z
      .object({
        enforcePatientConsentGate: z.boolean().optional(),
        blockUnverifiedDeploys: z.boolean().optional(),
        requireApprovalForTraining: z.boolean().optional(),
        ayurvedaDomainSeparationStrict: z.boolean().optional(),
        retentionDays: z.number().int().min(7).max(3650).optional(),
      })
      .parse(req.body);

    const updated = mutateStore((draft) => {
      Object.assign(draft.security, body);
      appendAuditLog(draft, session?.email ?? 'operator', 'admin', 'SECURITY_POLICY_UPDATED', 'settings/security', JSON.stringify(body), 'warning');
      return draft.security;
    }, 'security_updated');
    res.json(updated);
  } catch (err) {
    handleRouteError(res, err);
  }
});

// Download real PyTorch / Colab worker bundle, artifacts & PostgreSQL schema (protected via requireWorkerAuth)
router.get('/artifacts/worker-script', requireWorkerAuth, (_req, res) => {
  res.download('worker/medico_worker.py', 'medico_worker.py');
});

router.get('/artifacts/model-py', requireWorkerAuth, (_req, res) => {
  res.download('worker/medico_model.py', 'medico_model.py');
});

router.get('/artifacts/tokenizer-py', requireWorkerAuth, (_req, res) => {
  res.download('worker/medico_tokenizer.py', 'medico_tokenizer.py');
});

router.get('/artifacts/colab-notebook', requireWorkerAuth, (_req, res) => {
  res.download('worker/MEDICO_AI_Foundry_Colab.ipynb', 'MEDICO_AI_Foundry_Colab.ipynb');
});

router.get('/artifacts/checkpoints/:id/manifest', requireWorkerAuth, (req, res) => {
  try {
    const manifest = readCheckpointManifest(req.params.id);
    if (!manifest) {
      res.status(404).json({ error: 'Checkpoint manifest not found.' });
      return;
    }
    res.json(manifest);
  } catch (err) {
    res.status(400).json({ error: err instanceof Error ? err.message : 'Invalid checkpoint id.' });
  }
});

router.get('/artifacts/checkpoints/:id', requireWorkerAuth, (req, res) => {
  try {
    const manifest = readCheckpointManifest(req.params.id);
    if (!manifest) {
      res.status(404).json({ error: 'Checkpoint artifact not found.' });
      return;
    }
    const filePath = readCheckpointWeightsPath(req.params.id, manifest.format);
    if (!filePath) {
      res.status(404).json({ error: 'Checkpoint weights file missing on disk.' });
      return;
    }
    const ext = filePath.endsWith('.safetensors') ? '.safetensors' : filePath.endsWith('.gguf') ? '.gguf' : filePath.endsWith('.onnx') ? '.onnx' : '.pt';
    res.download(filePath, `${req.params.id}${ext}`);
  } catch (err) {
    res.status(400).json({ error: err instanceof Error ? err.message : 'Invalid checkpoint id.' });
  }
});

router.get('/artifacts/schema-sql', (_req, res) => {
  res.download('worker/schema.sql', 'medico_foundry_schema.sql');
});

// Protected middleware reference export check
router.get('/admin/audit', requireOperator, (_req, res) => {
  res.json({ auditLogs: getStore().auditLogs });
});

// Catch errors on appendError helper reference
router.post('/client-error', (req, res) => {
  const msg = typeof req.body?.message === 'string' ? req.body.message.slice(0, 300) : 'Unknown client error';
  mutateStore((draft) => {
    appendErrorLog(draft, 'Browser UI', msg);
  });
  res.json({ ok: true });
});

export default router;

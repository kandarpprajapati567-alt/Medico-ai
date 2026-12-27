export type ModuleId =
  | 'command-center'
  | 'agent-factory'
  | 'data-lab'
  | 'model-architecture'
  | 'training-studio'
  | 'model-registry'
  | 'inference-studio'
  | 'medical-engines'
  | 'experiment-lab'
  | 'workflow-simulator'
  | 'api-center'
  | 'settings-security';

export type TaskPermission =
  | 'read'
  | 'research'
  | 'generate_code'
  | 'edit_files'
  | 'run_tests'
  | 'start_training'
  | 'deploy';

export type AgentStatus = 'idle' | 'running' | 'awaiting_approval' | 'error';

export interface AgentVersionEntry {
  version: string;
  updatedAt: string;
  summary: string;
  model: string;
}

export interface AgentExecutionRecord {
  id: string;
  taskId: string;
  timestamp: string;
  input: string;
  output: string;
  status: 'completed' | 'failed' | 'awaiting_approval';
  latencyMs: number;
  error?: string;
}

export interface FoundryAgent {
  id: string;
  name: string;
  role: string;
  responsibilities: string[];
  systemInstruction: string;
  model: string;
  knowledgeSources: string[];
  tools: string[];
  memoryMode: 'stateless' | 'shared_context' | 'bounded_window';
  permissions: TaskPermission[];
  status: AgentStatus;
  version: string;
  versionHistory: AgentVersionEntry[];
  executionHistory: AgentExecutionRecord[];
  errorLogs: { id: string; timestamp: string; message: string }[];
  metrics: {
    runs: number;
    successes: number;
    failures: number;
    avgLatencyMs: number;
  };
}

export type TaskStatus =
  | 'queued'
  | 'planning'
  | 'running'
  | 'awaiting_approval'
  | 'completed'
  | 'failed'
  | 'rejected';

export interface SubTask {
  id: string;
  title: string;
  description: string;
  agentId: string;
  permission: TaskPermission;
  dependsOn: string[];
  requiresApproval: boolean;
  status: TaskStatus;
  output?: string;
  error?: string;
  startedAt?: string;
  completedAt?: string;
}

export interface OrchestrationTask {
  id: string;
  command: string;
  createdAt: string;
  updatedAt: string;
  status: TaskStatus;
  planSummary: string;
  subtasks: SubTask[];
  error?: string;
  aiBacked: boolean;
  modelUsed?: string;
}

export interface ApprovalRequest {
  id: string;
  createdAt: string;
  title: string;
  category: 'deployment' | 'training_launch' | 'patient_data' | 'security_policy' | 'agent_action';
  requestedByAgentId: string;
  relatedId: string;
  permission: TaskPermission;
  summary: string;
  riskLevel: 'high' | 'critical' | 'medium';
  status: 'pending' | 'approved' | 'rejected';
  decidedBy?: string;
  decidedAt?: string;
  decisionNote?: string;
}

export type DatasetCategory =
  | 'medical_textbooks'
  | 'biomedical_literature'
  | 'medical_qa'
  | 'clinical_cases'
  | 'medical_conversations'
  | 'medical_documents'
  | 'drug_information'
  | 'terminology_coding'
  | 'indian_healthcare'
  | 'synthetic_ehr';

export type DatasetFormat = 'jsonl' | 'qa' | 'extraction' | 'conversational' | 'retrieval';

export interface DatasetQualityReport {
  totalRows: number;
  cleanedRows: number;
  removedEmpty: number;
  duplicatesRemoved: number;
  languages: Record<string, number>;
  phiFindings: { type: string; count: number; sample: string }[];
  validJsonlRows: number;
  invalidRows: number;
  avgCharsPerRow: number;
  leakageCount: number;
}

export interface DatasetVersion {
  version: string;
  createdAt: string;
  rowCount: number;
  trainCount: number;
  valCount: number;
  testCount: number;
  checksum: string;
  notes: string;
}

export interface MedicalDataset {
  id: string;
  name: string;
  category: DatasetCategory;
  format: DatasetFormat;
  source: string;
  provenance: string;
  license: string;
  containsPatientData: boolean;
  consentVerified: boolean;
  deidentified: boolean;
  legalReviewApproved: boolean;
  domain: 'modern_medicine' | 'ayurveda' | 'bilingual_general' | 'operations';
  currentVersion: string;
  versions: DatasetVersion[];
  records: Record<string, unknown>[];
  splits: {
    train: Record<string, unknown>[];
    val: Record<string, unknown>[];
    test: Record<string, unknown>[];
  };
  qualityReport: DatasetQualityReport;
  createdAt: string;
  updatedAt: string;
}

export type ModelTrack = 'MEDICO-LM-Research' | 'MEDICO-Clinical';
export type ArchitectureFamily = 'decoder_only' | 'encoder_only' | 'encoder_decoder';

export type AttentionMechanism = 'causal_sdpa' | 'manual_causal' | 'bidirectional_sdpa';

export interface TokenizerModelCompatibilityReport {
  compatible: boolean;
  exactVocabMatch: boolean;
  tokenizerVocabSize: number;
  modelVocabSize: number;
  unusedEmbeddingSlots: number;
  specialTokenIds: Record<string, number>;
  errors: string[];
  warnings: string[];
}

export interface TransformerConfig {
  id: string;
  name: string;
  version: string;
  track: ModelTrack;
  family: ArchitectureFamily;
  vocabSize: number;
  hiddenSize: number;
  numLayers: number;
  numAttentionHeads: number;
  numKeyValueHeads: number;
  intermediateSize: number;
  contextLength: number;
  normalization: 'RMSNorm' | 'LayerNorm';
  positionalEncoding: 'RoPE' | 'Learned' | 'ALiBi' | 'Sinusoidal';
  activation: 'SwiGLU' | 'GELU' | 'SiLU';
  attentionMechanism?: AttentionMechanism;
  tieEmbeddings: boolean;
  dropout: number;
  notes: string;
  createdAt: string;
  updatedAt: string;
}

export interface BpeMergeRule {
  a: string;
  b: string;
  merged: string;
  frequency: number;
}

export interface SavedTokenizer {
  id: string;
  name: string;
  version: string;
  specialTokens: string[];
  vocab: string[];
  tokenToId: Record<string, number>;
  merges: BpeMergeRule[];
  trainedOnChars: number;
  languages: string[];
  corpusChecksum?: string;
  createdAt: string;
}

export interface TokenizerSummary {
  id: string;
  name: string;
  version: string;
  vocabSize: number;
  mergeCount: number;
  specialTokens: string[];
  trainedOnChars: number;
  languages: string[];
  corpusChecksum?: string;
  createdAt: string;
}

export interface ArchitectureEstimates {
  embeddingParams: number;
  attentionParamsPerLayer: number;
  ffnParamsPerLayer: number;
  normParamsPerLayer: number;
  decoderExtraParams: number;
  lmHeadParams: number;
  totalParams: number;
  weightsFp32Mb: number;
  weightsBf16Mb: number;
  weightsInt8Mb: number;
  weightsInt4Mb: number;
  adamwTrainingVramGb: number;
  kvCacheFp16MbAtFullCtx: number;
  estimatedFlopsPerToken: number;
  isValidHeadDivisibility: boolean;
  validationErrors: string[];
  warnings: string[];
}

export interface GpuWorker {
  id: string;
  name: string;
  provider: 'colab' | 'remote_pytorch' | 'cloud_gpu' | 'local';
  gpuModel: string;
  deviceType?: 'cuda' | 'mps' | 'cpu' | 'unknown';
  vramTotalGb: number;
  vramUsedGb: number;
  gpuUtilizationPct: number;
  status: 'online' | 'busy' | 'offline';
  lastHeartbeatAt: string;
  pythonVersion?: string;
  torchVersion?: string;
  cudaVersion?: string;
  currentJobId?: string;
}

export type TrainingMode =
  | 'pretrain_scratch'
  | 'sft'
  | 'lora'
  | 'qlora'
  | 'domain_adaptation'
  | 'task_specific'
  | 'eval_benchmark';

export interface TrainingMetricPoint {
  step: number;
  epoch: number;
  trainLoss: number;
  valLoss?: number | null;
  perplexity?: number | null;
  learningRate: number;
  gpuUtilPct?: number;
  vramUsedGb?: number;
  tokensProcessed?: number;
  throughputTokPerSec?: number;
  durationSec?: number;
  actualDevice?: string;
  timestamp: string;
}

export interface ModelCheckpoint {
  id: string;
  jobId: string;
  step: number;
  epoch: number;
  trainLoss?: number;
  valLoss?: number | null;
  perplexity?: number | null;
  sha256: string;
  workerReportedSha256?: string;
  serverComputedSha256?: string;
  checksumVerifiedByServer?: boolean;
  hasWeightsArtifact?: boolean;
  sizeMb: number;
  storageUri: string;
  manifestUri?: string;
  format: 'pytorch_pt' | 'safetensors' | 'gguf' | 'onnx' | 'hf_dir';
  verified: boolean;
  createdAt: string;
}

export interface TrainingJob {
  id: string;
  experimentName: string;
  mode: TrainingMode;
  architectureId: string;
  architectureVersion: string;
  tokenizerId?: string;
  tokenizerVersion?: string;
  datasetId: string;
  datasetVersion: string;
  resumeCheckpointId?: string;
  workerId?: string;
  actualDevice?: string;
  hyperparameters: {
    batchSize: number;
    learningRate: number;
    epochs: number;
    optimizer: 'AdamW' | 'SGD' | 'Adafactor' | 'Lion';
    weightDecay: number;
    contextLength: number;
    gradientAccumulation: number;
    gradientClip?: number;
    mixedPrecision: 'fp32' | 'fp16' | 'bf16';
    checkpointInterval: number;
    loraRank?: number;
    loraAlpha?: number;
  };
  status: 'pending_approval' | 'queued' | 'dispatched' | 'running' | 'completed' | 'failed' | 'cancelled';
  progressPct: number;
  currentStep: number;
  totalSteps: number;
  tokensProcessed?: number;
  durationSec?: number;
  validationAvailable?: boolean;
  validationNote?: string;
  metrics: TrainingMetricPoint[];
  checkpoints: ModelCheckpoint[];
  logs: { timestamp: string; level: 'info' | 'warn' | 'error'; message: string }[];
  errorMessage?: string;
  createdAt: string;
  updatedAt: string;
  completedAt?: string;
}

export type RegistryStatus = 'blueprint_untrained' | 'checkpoint_verified' | 'evaluated' | 'approved_serving' | 'deprecated';

export interface ModelRegistryEntry {
  id: string;
  name: string;
  version: string;
  track: ModelTrack;
  architectureId: string;
  architectureVersion: string;
  tokenizerId?: string;
  parameterCount: number;
  tokenizerVersion: string;
  datasetVersions: string[];
  trainingJobId?: string;
  trainingConfig?: Record<string, unknown>;
  checkpoints: ModelCheckpoint[];
  evaluationIds: string[];
  lineageParentId?: string;
  license: string;
  deploymentStatus: RegistryStatus;
  exportFormats: ('pytorch' | 'hf' | 'gguf' | 'onnx')[];
  quantizationNote?: string;
  createdAt: string;
  updatedAt: string;
}

export interface InferenceRequest {
  id: string;
  modelId: string;
  modelName: string;
  checkpointId: string;
  workerId?: string;
  prompt: string;
  parameters: {
    temperature: number;
    topK: number;
    topP: number;
    maxNewTokens: number;
  };
  status: 'queued' | 'running' | 'completed' | 'failed';
  outputText?: string;
  promptTokens?: number;
  generatedTokens?: number;
  tokensPerSec?: number;
  latencyMs?: number;
  actualDevice?: string;
  errorMessage?: string;
  createdAt: string;
  updatedAt: string;
  completedAt?: string;
}

export interface EvaluationCheckResult {
  id: string;
  name: string;
  passed: boolean;
  score: number;
  details: string;
  category: 'schema' | 'safety' | 'citation' | 'language' | 'consistency';
}

export interface EvaluationRun {
  id: string;
  name: string;
  modelId: string;
  baselineModelId?: string;
  datasetId?: string;
  engineType: 'MEDICO-LM' | 'MEDICO-DOC' | 'MEDICO-HISTORY' | 'MEDICO-DRUG' | 'MEDICO-RAG' | 'MEDICO-CLINICAL';
  createdAt: string;
  promptInput: string;
  expectedReference?: string;
  modelOutput: string;
  baselineOutput?: string;
  checks: EvaluationCheckResult[];
  overallAutomatedScore: number;
  humanReview: {
    status: 'pending_review' | 'approved' | 'rejected' | 'needs_revision';
    reviewer?: string;
    reviewedAt?: string;
    notes?: string;
    clinicalSafetyVerdict?: 'safe_advisory' | 'flagged_unsafe' | 'inconclusive';
  };
  aiBacked: boolean;
}

export interface KnowledgeChunk {
  id: string;
  docTitle: string;
  sourceRef: string;
  domain: 'modern_medicine' | 'ayurveda';
  language: 'en' | 'hi' | 'gu' | 'mixed';
  version: string;
  text: string;
  createdAt: string;
}

export interface ApiKeyRecord {
  id: string;
  name: string;
  keyPrefix: string;
  scopes: string[];
  rateLimitPerMin: number;
  createdAt: string;
  lastUsedAt?: string;
  revoked: boolean;
  usageCount: number;
}

export interface ApiRequestLog {
  id: string;
  timestamp: string;
  endpoint: string;
  method: string;
  statusCode: number;
  latencyMs: number;
  apiKeyPrefix?: string;
  modelSelected?: string;
  error?: string;
}

export interface DeploymentTarget {
  id: string;
  endpoint: string;
  engineName: string;
  activeModelId: string;
  activeModelVersion: string;
  environment: 'staging' | 'production';
  rateLimitPerMin: number;
  evaluationId?: string;
  approvalId?: string;
  status: 'gated' | 'active' | 'rolled_back';
  updatedAt: string;
}

export interface AuditLogEntry {
  id: string;
  timestamp: string;
  actor: string;
  role: string;
  action: string;
  resource: string;
  details: string;
  severity: 'info' | 'warning' | 'critical';
}

export interface SecuritySettings {
  enforcePatientConsentGate: boolean;
  blockUnverifiedDeploys: boolean;
  requireApprovalForTraining: boolean;
  retentionDays: number;
  encryptionAtRestNote: string;
  encryptionInTransitNote: string;
  ayurvedaDomainSeparationStrict: boolean;
}

export interface FoundryUserSession {
  authenticated: boolean;
  adminClaimed: boolean;
  envOverrideActive: boolean;
  user?: {
    id: string;
    name: string;
    email: string;
    role: 'admin' | 'researcher' | 'clinician' | 'viewer';
  };
}

export interface DashboardSnapshot {
  stats: {
    activeAgents: number;
    runningTasks: number;
    queuedTasks: number;
    pendingApprovals: number;
    activeTrainingJobs: number;
    connectedWorkers: number;
    datasetCount: number;
    totalDatasetRows: number;
    architectureCount: number;
    modelCount: number;
    verifiedCheckpointCount: number;
    evaluationCount: number;
    apiRequestsLast24h: number;
    recentErrors: number;
  };
  geminiConfigured: boolean;
  agents: FoundryAgent[];
  tasks: OrchestrationTask[];
  approvals: ApprovalRequest[];
  workers: GpuWorker[];
  trainingJobs: TrainingJob[];
  architectures: TransformerConfig[];
  tokenizers: TokenizerSummary[];
  datasets: Omit<MedicalDataset, 'records' | 'splits'>[];
  models: ModelRegistryEntry[];
  inferenceRequests: InferenceRequest[];
  evaluations: EvaluationRun[];
  deployments: DeploymentTarget[];
  recentAudit: AuditLogEntry[];
  recentErrors: { id: string; source: string; message: string; timestamp: string }[];
  security: SecuritySettings;
}

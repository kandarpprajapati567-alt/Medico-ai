import fs from 'node:fs';
import path from 'node:path';
import type {
  ApiKeyRecord,
  ApiRequestLog,
  ApprovalRequest,
  AuditLogEntry,
  DeploymentTarget,
  EvaluationRun,
  FoundryAgent,
  GpuWorker,
  InferenceRequest,
  KnowledgeChunk,
  MedicalDataset,
  ModelRegistryEntry,
  OrchestrationTask,
  SavedTokenizer,
  SecuritySettings,
  TrainingJob,
  TransformerConfig,
} from '../src/types/foundry';
import { SEED_KNOWLEDGE_CHUNKS } from '../src/lib/ragEngine';
import { cleanDedupeAndAnalyze, computeSimpleChecksum, splitDatasetDeterministically } from '../src/lib/dataPipeline';
import { estimateTransformer } from '../src/lib/architecture';
import { DEFAULT_MULTILINGUAL_CORPUS, trainBpeTokenizer } from '../src/lib/tokenizer';

export interface StoredApiKey extends ApiKeyRecord {
  hashedKey: string;
}

export interface StoredAdminCredential {
  id: string;
  name: string;
  email: string;
  hash: string;
  salt: string;
  role: 'admin';
  claimedAt: string;
}

export interface FoundryStoreData {
  schemaVersion: number;
  adminCredential?: StoredAdminCredential;
  agents: FoundryAgent[];
  tasks: OrchestrationTask[];
  approvals: ApprovalRequest[];
  datasets: MedicalDataset[];
  architectures: TransformerConfig[];
  tokenizers: SavedTokenizer[];
  workers: GpuWorker[];
  trainingJobs: TrainingJob[];
  models: ModelRegistryEntry[];
  inferenceRequests: InferenceRequest[];
  evaluations: EvaluationRun[];
  knowledgeChunks: KnowledgeChunk[];
  apiKeys: StoredApiKey[];
  apiRequestLogs: ApiRequestLog[];
  deployments: DeploymentTarget[];
  auditLogs: AuditLogEntry[];
  security: SecuritySettings;
  recentErrors: { id: string; source: string; message: string; timestamp: string }[];
}

const DATA_DIR = path.resolve(process.cwd(), 'data');
const STORE_PATH = path.join(DATA_DIR, 'foundry-store.json');

type Listener = (event: string, payload?: unknown) => void;
const listeners = new Set<Listener>();

export function subscribeStoreEvents(fn: Listener): () => void {
  listeners.add(fn);
  return () => listeners.delete(fn);
}

export function emitStoreEvent(event: string, payload?: unknown) {
  for (const fn of listeners) {
    try {
      fn(event, payload);
    } catch {
      // ignore subscriber failure
    }
  }
}

function createInitialAgents(): FoundryAgent[] {
  const baseDate = '2026-12-01T08:00:00Z';
  const defs: Array<{
    id: string;
    name: string;
    role: string;
    responsibilities: string[];
    systemInstruction: string;
    knowledgeSources: string[];
    tools: string[];
    permissions: FoundryAgent['permissions'];
  }> = [
    {
      id: 'agt-chief-architect',
      name: 'Chief Architect Agent',
      role: 'Central Orchestration & Systems Architecture',
      responsibilities: [
        'Understands MEDICO AI end-to-end architecture across all 11 modules.',
        'Decomposes engineering objectives into dependency-ordered subtasks.',
        'Delegates work to specialized agents and tracks completion or failure.',
        'Enforces human approval gates before training launches, patient data access, or deployments.',
      ],
      systemInstruction:
        'You are the Chief Architect Agent of MEDICO AI Foundry, an India-focused healthcare AI R&D platform supporting English and Hindi (with planned Gujarati expansion). Decompose goals into realistic engineering subtasks mapped strictly to real available agents and tools. Never claim a model is trained or a GPU is online unless verified tool telemetry confirms it. Always preserve human clinical approval gates.',
      knowledgeSources: ['System Blueprint', 'Module Registry', 'Safety Governance Policy'],
      tools: ['decompose_task', 'inspect_store', 'request_approval', 'delegate_agent'],
      permissions: ['read', 'research', 'generate_code', 'run_tests'],
    },
    {
      id: 'agt-research',
      name: 'Research Agent',
      role: 'Biomedical & ML Architecture Research',
      responsibilities: [
        'Surveys efficient medical Transformer architectures and multilingual tokenizers.',
        'Evaluates open-license biomedical datasets (PubMed, MedlinePlus, PhysioNet).',
        'Tracks source citations, provenance, and licensing constraints.',
      ],
      systemInstruction:
        'You are the Research Agent for MEDICO AI Foundry. Analyze biomedical ML papers, Indian-language tokenization trade-offs (Devanagari/Gujarati fertility), and dataset licenses. Always separate verified evidence from hypotheses and cite provenance. Treat ABDM as an interoperability ecosystem, not a bulk training dump.',
      knowledgeSources: ['PubMed E-Utilities', 'MedlinePlus Index', 'ML Paper Notes'],
      tools: ['pubmed_search', 'license_check', 'source_citation_log'],
      permissions: ['read', 'research'],
    },
    {
      id: 'agt-data-engineer',
      name: 'Data Engineer Agent',
      role: 'Medical Corpus Curation & Quality Engineering',
      responsibilities: [
        'Parses JSONL, CSV, PDF/text excerpts from permitted sources.',
        'Executes cleaning, deduplication, Unicode script ID, and PHI regex scanning.',
        'Generates leakage-free deterministic train/validation/test splits with checksums.',
      ],
      systemInstruction:
        'You are the Data Engineer Agent for MEDICO AI Foundry. Design clean medical JSONL schemas (instruction/input/output, QA, extraction, retrieval). Enforce deduplication, train/eval leakage checks, and strict consent/de-identification gating for any patient-derived data.',
      knowledgeSources: ['Data Lab Registry', 'PHI Policy Rules'],
      tools: ['parse_dataset', 'scan_phi', 'deduplicate', 'split_dataset'],
      permissions: ['read', 'research', 'run_tests'],
    },
    {
      id: 'agt-model-architect',
      name: 'Model Architect Agent',
      role: 'Neural Architecture & Tokenizer Engineering',
      responsibilities: [
        'Designs Decoder-Only, Encoder-Only, and Encoder-Decoder Transformers.',
        'Tunes RoPE, RMSNorm, SwiGLU, GQA, and context windows.',
        'Estimates exact parameters, KV-cache, and VRAM budgets; emits PyTorch code.',
      ],
      systemInstruction:
        'You are the Model Architect Agent for MEDICO AI Foundry. Maintain two clear tracks: MEDICO-LM-Research (small from-scratch experimental Transformers) and MEDICO-Clinical (licensed foundation adaptation + SFT + RAG). Never claim a small research Transformer matches production clinical foundation models.',
      knowledgeSources: ['Architecture Specs', 'Tokenizer Vocab Tables'],
      tools: ['estimate_params', 'train_bpe_tokenizer', 'generate_pytorch_code'],
      permissions: ['read', 'research', 'generate_code'],
    },
    {
      id: 'agt-training-engineer',
      name: 'Training Engineer Agent',
      role: 'Experiment Config & Remote GPU Orchestration',
      responsibilities: [
        'Prepares reproducible training configs (SFT, LoRA, QLoRA, pre-training).',
        'Queues jobs for remote Colab / PyTorch GPU workers.',
        'Diagnoses loss divergence, OOM errors, and worker disconnections.',
      ],
      systemInstruction:
        'You are the Training Engineer Agent. Prepare realistic PyTorch hyperparameters scaled to actual connected GPU VRAM (e.g., Colab T4 15GB requires small models or QLoRA). Never fabricate training curves or claim completion without a verified checkpoint artifact.',
      knowledgeSources: ['Worker Pool Telemetry', 'Training Logs'],
      tools: ['prepare_training_job', 'inspect_worker_pool', 'diagnose_loss'],
      permissions: ['read', 'generate_code', 'start_training'],
    },
    {
      id: 'agt-clinical-knowledge',
      name: 'Clinical Knowledge Agent',
      role: 'Verified Modern Medicine & Ayurveda Curation',
      responsibilities: [
        'Structures evidence-backed medical knowledge chunks for India.',
        'Maintains strict domain separation between Modern Medicine and Ayurveda.',
        'Flags unsupported claims and documents source version dates.',
      ],
      systemInstruction:
        'You are the Clinical Knowledge Agent for MEDICO AI. Clearly distinguish Modern Medicine (ICMR, MoHFW STG, NFI, WHO) from classical Ayurveda (Ayurvedic Pharmacopoeia of India). Never blend traditions without explicit domain labels or flag unverified efficacy claims as evidence.',
      knowledgeSources: ['MEDICO-RAG Knowledge Base', 'NFI / ICMR Workflows', 'API Ayurveda'],
      tools: ['rag_search', 'domain_tag_check'],
      permissions: ['read', 'research'],
    },
    {
      id: 'agt-document-intel',
      name: 'Document Intelligence Agent',
      role: 'Prescription, Lab Report & Discharge Extraction',
      responsibilities: [
        'Extracts structured JSON fields from unstructured clinical documents.',
        'Captures lab analyte names, numeric values, units, reference ranges, and dates.',
        'Maintains line-level source traceability back to uploaded excerpts.',
      ],
      systemInstruction:
        'You are the Document Intelligence Agent (MEDICO-DOC). Extract medications, laboratory values, units, dates, and abnormal markers strictly from the supplied text. Mark missing or unreadable fields as "not_stated" — never invent missing lab values.',
      knowledgeSources: ['Extraction Schemas', 'LOINC/Unit Reference'],
      tools: ['structured_extract', 'flag_reference_ranges'],
      permissions: ['read', 'run_tests'],
    },
    {
      id: 'agt-drug-safety',
      name: 'Drug Safety Agent',
      role: 'Deterministic Medication & Interaction Safety',
      responsibilities: [
        'Resolves Indian brand names to active generic ingredients.',
        'Detects duplicate therapy, drug-drug, herb-drug, and allergy alerts.',
        'Provides source-grounded advisories; never prescribes medications.',
      ],
      systemInstruction:
        'You are the Drug Safety Agent (MEDICO-DRUG). Rely strictly on deterministic database verification for duplicate ingredients, interactions, and allergy matches. Always explain mechanism and cite source monographs. Never autonomously prescribe, change doses, or instruct patients to stop medications without clinician review.',
      knowledgeSources: ['NFI 6th Ed. Subset', 'Herb-Drug Compendium'],
      tools: ['deterministic_drug_check'],
      permissions: ['read', 'run_tests'],
    },
    {
      id: 'agt-rag-engineer',
      name: 'RAG Engineer Agent',
      role: 'Retrieval Pipeline & Grounding Architecture',
      responsibilities: [
        'Manages chunking, BM25/hybrid indexing, and citation metadata.',
        'Maintains domain filters separating Modern Medicine and Ayurveda.',
        'Tracks document version lineage so answers cite exact revisions.',
      ],
      systemInstruction:
        'You are the RAG Engineer Agent for MEDICO-RAG. Optimize retrieval precision, chunk boundaries, hybrid lexical+dense ranking, and versioned citation attachment. Flag zero-match queries honestly rather than fabricating citations.',
      knowledgeSources: ['Knowledge Chunks Index', 'Retrieval Benchmarks'],
      tools: ['rag_search', 'chunk_analyzer'],
      permissions: ['read', 'research', 'generate_code'],
    },
    {
      id: 'agt-qa-eval',
      name: 'QA & Evaluation Agent',
      role: 'Safety Verification & Release Gating',
      responsibilities: [
        'Validates factual grounding, JSON schema integrity, and Hindi/English alignment.',
        'Detects prohibited autonomous prescribing/diagnosis language.',
        'Blocks unverified model promotion pending clinician sign-off.',
      ],
      systemInstruction:
        'You are the QA and Evaluation Agent for MEDICO AI Foundry. Critically inspect model outputs for hallucinations, missing citations, unsafe clinical assertions, and bilingual errors. Never approve a model solely on self-generated scores; require human clinician review before deployment.',
      knowledgeSources: ['Evaluation Suite', 'Safety Checklists'],
      tools: ['run_deterministic_eval', 'block_release_gate'],
      permissions: ['read', 'run_tests'],
    },
    {
      id: 'agt-security',
      name: 'Security Agent',
      role: 'Privacy, RBAC, Consent & Audit Compliance',
      responsibilities: [
        'Audits authentication, API key scoping, and rate limiting.',
        'Reviews patient consent gates, de-identification, and retention policies.',
        'Maintains immutable audit trails of sensitive approvals and exports.',
      ],
      systemInstruction:
        'You are the Security Agent for MEDICO AI Foundry. Review authentication boundaries, secrets hygiene, PHI de-identification, consent policies, and deployment approvals. Recommend least-privilege fixes aligned with healthcare data protection practices in India (DPDP readiness, encryption in transit/at rest).',
      knowledgeSources: ['Audit Log Stream', 'Security Settings'],
      tools: ['audit_scan', 'policy_check'],
      permissions: ['read', 'research', 'run_tests'],
    },
  ];

  return defs.map((d) => ({
    ...d,
    model: 'gemini-helium',
    memoryMode: d.id === 'agt-chief-architect' ? 'shared_context' : 'bounded_window',
    status: 'idle',
    version: '1.0.0',
    versionHistory: [
      {
        version: '1.0.0',
        updatedAt: baseDate,
        summary: 'Initial MEDICO AI Foundry specialized specification',
        model: 'gemini-helium',
      },
    ],
    executionHistory: [],
    errorLogs: [],
    metrics: { runs: 0, successes: 0, failures: 0, avgLatencyMs: 0 },
  }));
}

function createInitialArchitectures(): TransformerConfig[] {
  return [
    {
      id: 'arch-medico-lm-nano',
      name: 'MEDICO-LM-Nano-Research',
      version: '0.2.0',
      track: 'MEDICO-LM-Research',
      family: 'decoder_only',
      vocabSize: 32000,
      hiddenSize: 512,
      numLayers: 8,
      numAttentionHeads: 8,
      numKeyValueHeads: 4,
      intermediateSize: 1408,
      contextLength: 2048,
      normalization: 'RMSNorm',
      positionalEncoding: 'RoPE',
      activation: 'SwiGLU',
      tieEmbeddings: true,
      dropout: 0.05,
      notes: 'Small from-scratch bilingual Transformer blueprint designed to fit comfortably on a single free Google Colab T4 (15 GB) GPU for tokenizer and pre-training pipeline research.',
      createdAt: '2026-12-01T09:00:00Z',
      updatedAt: '2026-12-01T09:00:00Z',
    },
    {
      id: 'arch-medico-doc-enc',
      name: 'MEDICO-Doc-Encoder',
      version: '0.1.0',
      track: 'MEDICO-LM-Research',
      family: 'encoder_only',
      vocabSize: 32000,
      hiddenSize: 384,
      numLayers: 6,
      numAttentionHeads: 6,
      numKeyValueHeads: 6,
      intermediateSize: 1536,
      contextLength: 1024,
      normalization: 'LayerNorm',
      positionalEncoding: 'Learned',
      activation: 'GELU',
      tieEmbeddings: true,
      dropout: 0.1,
      notes: 'Compact bidirectional encoder architecture for prescription section classification and lab analyte entity tagging.',
      createdAt: '2026-12-02T10:00:00Z',
      updatedAt: '2026-12-02T10:00:00Z',
    },
    {
      id: 'arch-medico-clinical-3b',
      name: 'MEDICO-Clinical-3B-SFT',
      version: '0.1.0',
      track: 'MEDICO-Clinical',
      family: 'decoder_only',
      vocabSize: 64000,
      hiddenSize: 2560,
      numLayers: 24,
      numAttentionHeads: 20,
      numKeyValueHeads: 4,
      intermediateSize: 6912,
      contextLength: 8192,
      normalization: 'RMSNorm',
      positionalEncoding: 'RoPE',
      activation: 'SwiGLU',
      tieEmbeddings: true,
      dropout: 0.0,
      notes: 'Reference architecture sizing for licensed open-source foundation adaptation via LoRA/QLoRA supervised fine-tuning and MEDICO-RAG clinical grounding.',
      createdAt: '2026-12-03T11:00:00Z',
      updatedAt: '2026-12-03T11:00:00Z',
    },
  ];
}

function createInitialDatasets(): MedicalDataset[] {
  const bilingualQaRows = [
    {
      instruction: 'Explain elevated HbA1c value in plain language for clinician review.',
      input: 'HbA1c: 7.4% (Reference <5.7%), Fasting Glucose: 142 mg/dL',
      output: 'HbA1c of 7.4% reflects average blood glucose over roughly 3 months above the non-diabetic reference range. Recommend clinician review of glycemic targets, kidney function (eGFR), and adherence before any therapy change. [Source: ICMR T2DM STW]',
    },
    {
      instruction: 'रोगी के लिए हीमोग्लोबिन रिपोर्ट का सरल विवरण दें।',
      input: 'Hemoglobin: 10.2 g/dL (Adult female ref: 12.0-15.5 g/dL)',
      output: 'हीमोग्लोबिन 10.2 g/dL सामान्य सीमा से कम है, जो हल्के से मध्यम एनीमिया का संकेत हो सकता है। कारण की पुष्टि (जैसे आयरन या विटामिन B12 की कमी) के लिए चिकित्सक से जांच कराएं। [Source: MedlinePlus / ICMR]',
    },
    {
      instruction: 'Explain duplicate paracetamol risk when taking brand medicines in India.',
      input: 'Medications: Crocin 500mg, Dolo 650mg',
      output: 'Both Crocin and Dolo contain paracetamol (acetaminophen). Taking them together risks exceeding the maximum safe daily dose and causing liver toxicity. Confirm total dosing with a doctor or pharmacist. [Source: NFI 6th Ed.]',
    },
    {
      instruction: 'Identify missing information before assessing acute fever triage.',
      input: 'Patient reports fever since 2 days.',
      output: 'Missing critical context: temperature readings, rash/bleeding signs, platelet count if endemic area (dengue risk), travel/mosquito exposure, comorbidities, current medications, and allergies. [Source: ICMR AMSP]',
    },
    {
      instruction: 'रक्तचाप 154/96 mmHg का क्या अर्थ है?',
      input: 'BP: 154/96 mmHg (single seated clinic reading)',
      output: 'एक बार की रीडिंग 154/96 mmHg उच्च स्तर दर्शाती है। पुष्टि के लिए शांत अवस्था में दोहराकर जांच और चिकित्सक द्वारा मूल्यांकन आवश्यक है। [Source: MoHFW HTN STG]',
    },
    {
      instruction: 'Clarify separation between Ayurvedic supplement and anticoagulant therapy.',
      input: 'Current drug: Warfarin 5mg; Supplement: Ashwagandha powder',
      output: 'Warfarin requires strict INR monitoring. Classical Ayurveda references describe Ashwagandha separately as an adaptogen, not an anticoagulant substitute; consult the prescribing physician before co-administration due to potential interaction literature. [Source: API / PubMed]',
    },
  ];

  const { cleaned, report } = cleanDedupeAndAnalyze(bilingualQaRows, 0);
  const splits = splitDatasetDeterministically(cleaned, 0.67, 0.16, 42);
  report.leakageCount = splits.leakageCount;

  const syntheticEhrRows = [
    {
      case_id: 'SYN-EHR-001',
      note: 'Synthetic test case: 54yo adult, T2DM x 6 yrs, HTN x 4 yrs. Meds: Metformin 500mg BD, Telmisartan 40mg OD, Crocin SOS. No known drug allergies. Recent labs: HbA1c 7.1%, Creatinine 0.9 mg/dL, BP 136/84 mmHg.',
    },
    {
      case_id: 'SYN-EHR-002',
      note: 'Synthetic test case: 62yo adult on Warfarin 5mg OD for AF. Reports self-medicating Ibuprofen 400mg for knee pain and taking Ashwagandha churna nightly. Needs medication safety review.',
    },
    {
      case_id: 'SYN-EHR-003',
      note: 'Synthetic Hindi note: 38 वर्ष, 3 दिन से तेज बुखार और शरीर में दर्द। रोगी ने Dolo 650 और Combiflam ली। डेंगू क्षेत्र में निवास। प्लेटलेट जांच लंबित।',
    },
  ];

  const ehrProcessed = cleanDedupeAndAnalyze(syntheticEhrRows, 0);
  const ehrSplits = splitDatasetDeterministically(ehrProcessed.cleaned, 0.67, 0.33, 99);
  ehrProcessed.report.leakageCount = ehrSplits.leakageCount;

  return [
    {
      id: 'ds-medico-qa-bilingual-seed',
      name: 'MEDICO Bilingual QA Seed (EN/HI)',
      category: 'medical_qa',
      format: 'jsonl',
      source: 'Curated Synthetic / Open Guideline Excerpts',
      provenance: 'Created internally for pipeline validation & evaluation smoke tests; zero patient data.',
      license: 'Internal Synthetic / CC-BY Reference Derived',
      containsPatientData: false,
      consentVerified: true,
      deidentified: true,
      legalReviewApproved: true,
      domain: 'bilingual_general',
      currentVersion: '1.0.0',
      versions: [
        {
          version: '1.0.0',
          createdAt: '2026-12-01T10:00:00Z',
          rowCount: cleaned.length,
          trainCount: splits.train.length,
          valCount: splits.val.length,
          testCount: splits.test.length,
          checksum: computeSimpleChecksum(JSON.stringify(cleaned)),
          notes: 'Initial bilingual seed pack for tokenizer & evaluator verification.',
        },
      ],
      records: cleaned,
      splits: { train: splits.train, val: splits.val, test: splits.test },
      qualityReport: report,
      createdAt: '2026-12-01T10:00:00Z',
      updatedAt: '2026-12-01T10:00:00Z',
    },
    {
      id: 'ds-synthetic-ehr-smoke',
      name: 'Synthetic EHR Test Fixtures (Software QA)',
      category: 'synthetic_ehr',
      format: 'extraction',
      source: 'Synthetic Generator',
      provenance: '100% synthetic cases created for MEDICO-DOC and Workflow Simulator QA only.',
      license: 'CC0 Synthetic Test Data',
      containsPatientData: false,
      consentVerified: true,
      deidentified: true,
      legalReviewApproved: true,
      domain: 'modern_medicine',
      currentVersion: '1.0.0',
      versions: [
        {
          version: '1.0.0',
          createdAt: '2026-12-02T10:00:00Z',
          rowCount: ehrProcessed.cleaned.length,
          trainCount: ehrSplits.train.length,
          valCount: ehrSplits.val.length,
          testCount: ehrSplits.test.length,
          checksum: computeSimpleChecksum(JSON.stringify(ehrProcessed.cleaned)),
          notes: 'Synthetic test EHR records — not for production clinical training.',
        },
      ],
      records: ehrProcessed.cleaned,
      splits: { train: ehrSplits.train, val: ehrSplits.val, test: ehrSplits.test },
      qualityReport: ehrProcessed.report,
      createdAt: '2026-12-02T10:00:00Z',
      updatedAt: '2026-12-02T10:00:00Z',
    },
  ];
}

function createInitialTokenizer(): SavedTokenizer {
  const trained = trainBpeTokenizer(DEFAULT_MULTILINGUAL_CORPUS, 120, 'MEDICO-LM Multilingual BPE (EN/HI/GU)');
  return {
    id: 'tok-medico-bpe-seed',
    name: trained.name,
    version: '1.0.0',
    specialTokens: trained.specialTokens,
    vocab: trained.vocab,
    tokenToId: trained.tokenToId,
    merges: trained.merges,
    trainedOnChars: trained.trainedOnChars,
    languages: ['en', 'hi', 'gu'],
    corpusChecksum: computeSimpleChecksum(DEFAULT_MULTILINGUAL_CORPUS),
    createdAt: '2026-12-01T10:00:00Z',
  };
}

function createSmokeArchitecture(seedTokenizer: SavedTokenizer): TransformerConfig {
  return {
    id: 'arch-medico-smoke-seed',
    name: 'MEDICO-LM-Smoke-Seed',
    version: '0.1.0',
    track: 'MEDICO-LM-Research',
    family: 'decoder_only',
    vocabSize: seedTokenizer.vocab.length, // Exact match to tok-medico-bpe-seed (219)
    hiddenSize: 64,
    numLayers: 2,
    numAttentionHeads: 4,
    numKeyValueHeads: 2,
    intermediateSize: 192,
    contextLength: 128,
    normalization: 'RMSNorm',
    positionalEncoding: 'RoPE',
    activation: 'SwiGLU',
    attentionMechanism: 'causal_sdpa',
    tieEmbeddings: true,
    dropout: 0.0,
    notes: 'Minimal decoder-only smoke-test Transformer whose vocabSize exactly equals tok-medico-bpe-seed. Not for clinical modeling; used strictly to verify training, checkpoint upload, SHA-256, reload, and generation end to end.',
    createdAt: '2026-12-27T00:00:00Z',
    updatedAt: '2026-12-27T00:00:00Z',
  };
}

function createSmokeModelEntry(arch: TransformerConfig, seedTokenizer: SavedTokenizer): ModelRegistryEntry {
  const est = estimateTransformer(arch);
  return {
    id: 'mdl-medico-smoke-seed-bp',
    name: arch.name,
    version: `${arch.version}-blueprint`,
    track: arch.track,
    architectureId: arch.id,
    architectureVersion: arch.version,
    parameterCount: est.totalParams,
    tokenizerId: seedTokenizer.id,
    tokenizerVersion: `${seedTokenizer.name} v${seedTokenizer.version}`,
    datasetVersions: ['ds-synthetic-nonmed-smoke@1.0.0'],
    checkpoints: [],
    evaluationIds: [],
    license: 'Internal Smoke Test Fixture (Non-Clinical)',
    deploymentStatus: 'blueprint_untrained',
    exportFormats: ['pytorch'],
    createdAt: '2026-12-27T00:00:00Z',
    updatedAt: '2026-12-27T00:00:00Z',
  };
}

function createSyntheticNonMedDataset(): MedicalDataset {
  const nonMedRows = [
    { text: 'The sky is blue on a clear sunny morning. Birds fly across the quiet park.' },
    { text: 'A triangle has three straight sides and three angles that add up to 180 degrees.' },
    { text: 'Water boils at 100 degrees Celsius at standard sea level pressure.' },
    { text: 'आज सुबह मौसम साफ है और आसमान नीला दिखाई दे रहा है।' },
    { text: 'एक सप्ताह में सात दिन होते हैं: सोमवार से रविवार तक।' },
    { text: 'Fresh green leaves grow rapidly when sunlight and rain arrive in spring.' },
    { text: 'Two plus two equals four, and ten divided by two equals five.' },
    { text: 'किताबें पढ़ने से नई भाषा और विज्ञान सीखने में मदद मिलती है।' },
    { text: 'The train arrives at platform three every morning at eight o clock.' },
    { text: 'A square has four equal sides and four right angles.' },
  ];
  const { cleaned, report } = cleanDedupeAndAnalyze(nonMedRows, 0);
  const splits = splitDatasetDeterministically(cleaned, 0.8, 0.2, 7);
  report.leakageCount = splits.leakageCount;

  return {
    id: 'ds-synthetic-nonmed-smoke',
    name: 'Synthetic Non-Medical Smoke Test Corpus',
    category: 'terminology_coding',
    format: 'jsonl',
    source: 'Internal Synthetic Non-Medical Fixture',
    provenance: '100% synthetic non-medical English/Hindi sentences strictly for GPU pipeline smoke tests. Zero clinical or patient data.',
    license: 'CC0 Synthetic Test Data',
    containsPatientData: false,
    consentVerified: true,
    deidentified: true,
    legalReviewApproved: true,
    domain: 'operations',
    currentVersion: '1.0.0',
    versions: [
      {
        version: '1.0.0',
        createdAt: '2026-12-27T00:00:00Z',
        rowCount: cleaned.length,
        trainCount: splits.train.length,
        valCount: splits.val.length,
        testCount: splits.test.length,
        checksum: computeSimpleChecksum(JSON.stringify(cleaned)),
        notes: 'Tiny non-medical corpus for validating CUDA training, checkpoint upload, SHA-256, reload, and generation.',
      },
    ],
    records: cleaned,
    splits: { train: splits.train, val: splits.val, test: splits.test },
    qualityReport: report,
    createdAt: '2026-12-27T00:00:00Z',
    updatedAt: '2026-12-27T00:00:00Z',
  };
}

function createInitialStore(): FoundryStoreData {
  const seedTokenizer = createInitialTokenizer();
  const smokeArch = createSmokeArchitecture(seedTokenizer);
  const architectures = [...createInitialArchitectures(), smokeArch];
  const datasets = [...createInitialDatasets(), createSyntheticNonMedDataset()];
  const nanoEst = estimateTransformer(architectures[0]);
  const encEst = estimateTransformer(architectures[1]);
  const clinEst = estimateTransformer(architectures[2]);

  return {
    schemaVersion: 3,
    agents: createInitialAgents(),
    tasks: [],
    approvals: [],
    datasets,
    architectures,
    tokenizers: [seedTokenizer],
    workers: [], // HONEST: 0 fake GPUs connected at boot
    trainingJobs: [], // HONEST: 0 fake training runs or simulated loss curves
    inferenceRequests: [],
    models: [
      {
        id: 'mdl-medico-lm-nano-bp',
        name: 'MEDICO-LM-Nano-Research',
        version: '0.2.0-blueprint',
        track: 'MEDICO-LM-Research',
        architectureId: architectures[0].id,
        architectureVersion: architectures[0].version,
        parameterCount: nanoEst.totalParams,
        tokenizerVersion: 'bpe-en-hi-gu-v0.1',
        datasetVersions: ['ds-medico-qa-bilingual-seed@1.0.0'],
        checkpoints: [], // HONEST: No checkpoint exists until a real GPU worker completes a run
        evaluationIds: [],
        license: 'Proprietary Internal Research Draft',
        deploymentStatus: 'blueprint_untrained',
        exportFormats: ['pytorch'],
        createdAt: '2026-12-01T12:00:00Z',
        updatedAt: '2026-12-01T12:00:00Z',
      },
      {
        id: 'mdl-medico-doc-enc-bp',
        name: 'MEDICO-Doc-Encoder',
        version: '0.1.0-blueprint',
        track: 'MEDICO-LM-Research',
        architectureId: architectures[1].id,
        architectureVersion: architectures[1].version,
        parameterCount: encEst.totalParams,
        tokenizerVersion: 'bpe-en-hi-gu-v0.1',
        datasetVersions: ['ds-synthetic-ehr-smoke@1.0.0'],
        checkpoints: [],
        evaluationIds: [],
        license: 'Proprietary Internal Research Draft',
        deploymentStatus: 'blueprint_untrained',
        exportFormats: ['pytorch'],
        createdAt: '2026-12-02T12:00:00Z',
        updatedAt: '2026-12-02T12:00:00Z',
      },
      {
        id: 'mdl-medico-clinical-3b-bp',
        name: 'MEDICO-Clinical-3B-SFT',
        version: '0.1.0-blueprint',
        track: 'MEDICO-Clinical',
        architectureId: architectures[2].id,
        architectureVersion: architectures[2].version,
        parameterCount: clinEst.totalParams,
        tokenizerVersion: 'pending-foundation-tokenizer',
        datasetVersions: [],
        checkpoints: [],
        evaluationIds: [],
        license: 'Pending Licensed Foundation Selection',
        deploymentStatus: 'blueprint_untrained',
        exportFormats: ['hf', 'gguf', 'onnx'],
        createdAt: '2026-12-03T12:00:00Z',
        updatedAt: '2026-12-03T12:00:00Z',
      },
      createSmokeModelEntry(smokeArch, seedTokenizer),
    ],
    evaluations: [],
    knowledgeChunks: SEED_KNOWLEDGE_CHUNKS,
    apiKeys: [],
    apiRequestLogs: [],
    deployments: [
      {
        id: 'dep-drug-check',
        endpoint: '/api/v1/drug/check',
        engineName: 'MEDICO-DRUG (Deterministic)',
        activeModelId: 'deterministic-rules-v1',
        activeModelVersion: '1.0.0',
        environment: 'staging',
        rateLimitPerMin: 60,
        status: 'active',
        updatedAt: '2026-12-01T12:00:00Z',
      },
      {
        id: 'dep-knowledge-search',
        endpoint: '/api/v1/knowledge/search',
        engineName: 'MEDICO-RAG (BM25 Hybrid)',
        activeModelId: 'bm25-index-v1',
        activeModelVersion: '1.0.0',
        environment: 'staging',
        rateLimitPerMin: 60,
        status: 'active',
        updatedAt: '2026-12-01T12:00:00Z',
      },
      {
        id: 'dep-medical-chat',
        endpoint: '/api/v1/medical-chat',
        engineName: 'MEDICO-LM',
        activeModelId: 'mdl-medico-lm-nano-bp',
        activeModelVersion: '0.2.0-blueprint',
        environment: 'production',
        rateLimitPerMin: 30,
        status: 'gated',
        updatedAt: '2026-12-01T12:00:00Z',
      },
      {
        id: 'dep-doc-analyze',
        endpoint: '/api/v1/document/analyze',
        engineName: 'MEDICO-DOC',
        activeModelId: 'mdl-medico-doc-enc-bp',
        activeModelVersion: '0.1.0-blueprint',
        environment: 'staging',
        rateLimitPerMin: 30,
        status: 'gated',
        updatedAt: '2026-12-01T12:00:00Z',
      },
      {
        id: 'dep-history-gen',
        endpoint: '/api/v1/history/generate',
        engineName: 'MEDICO-HISTORY',
        activeModelId: 'mdl-medico-clinical-3b-bp',
        activeModelVersion: '0.1.0-blueprint',
        environment: 'staging',
        rateLimitPerMin: 30,
        status: 'gated',
        updatedAt: '2026-12-01T12:00:00Z',
      },
      {
        id: 'dep-clinical-summary',
        endpoint: '/api/v1/clinical/summary',
        engineName: 'MEDICO-CLINICAL',
        activeModelId: 'mdl-medico-clinical-3b-bp',
        activeModelVersion: '0.1.0-blueprint',
        environment: 'production',
        rateLimitPerMin: 20,
        status: 'gated',
        updatedAt: '2026-12-01T12:00:00Z',
      },
    ],
    auditLogs: [
      {
        id: 'aud-boot-1',
        timestamp: new Date().toISOString(),
        actor: 'system',
        role: 'system',
        action: 'FOUNDRY_INITIALIZED',
        resource: 'control-plane',
        details: 'Initialized persistent store with 11 agents, 3 Transformer blueprints, 2 synthetic datasets, 0 connected GPU workers.',
        severity: 'info',
      },
    ],
    security: {
      enforcePatientConsentGate: true,
      blockUnverifiedDeploys: true,
      requireApprovalForTraining: true,
      retentionDays: 90,
      encryptionAtRestNote: 'OS/volume-level encryption required in production Cloud Run + Cloud Storage.',
      encryptionInTransitNote: 'TLS 1.3 enforced at platform ingress.',
      ayurvedaDomainSeparationStrict: true,
    },
    recentErrors: [],
  };
}

let cachedStore: FoundryStoreData | null = null;

function ensureDir() {
  if (!fs.existsSync(DATA_DIR)) {
    fs.mkdirSync(DATA_DIR, { recursive: true });
  }
}

export function getStore(): FoundryStoreData {
  if (cachedStore) return cachedStore;
  ensureDir();
  if (fs.existsSync(STORE_PATH)) {
    try {
      const raw = fs.readFileSync(STORE_PATH, 'utf-8');
      const parsed = JSON.parse(raw) as FoundryStoreData;
      // Backward-compatible hydration for v1/v2 stores without altering existing records
      if (!Array.isArray(parsed.tokenizers) || parsed.tokenizers.length === 0) {
        parsed.tokenizers = [createInitialTokenizer()];
      }
      if (!Array.isArray(parsed.inferenceRequests)) {
        parsed.inferenceRequests = [];
      }
      const seedTok = parsed.tokenizers.find((t) => t.id === 'tok-medico-bpe-seed') ?? parsed.tokenizers[0];
      if (!parsed.architectures.some((a) => a.id === 'arch-medico-smoke-seed')) {
        const smokeArch = createSmokeArchitecture(seedTok);
        parsed.architectures.push(smokeArch);
        if (!parsed.models.some((m) => m.architectureId === smokeArch.id)) {
          parsed.models.push(createSmokeModelEntry(smokeArch, seedTok));
        }
      }
      if (!parsed.datasets.some((d) => d.id === 'ds-synthetic-nonmed-smoke')) {
        parsed.datasets.push(createSyntheticNonMedDataset());
      }
      parsed.schemaVersion = 3;
      cachedStore = parsed;
      return cachedStore;
    } catch {
      // Back up corrupt store rather than silently overwriting silently
      fs.copyFileSync(STORE_PATH, `${STORE_PATH}.bak-${Date.now()}`);
    }
  }
  cachedStore = createInitialStore();
  persistStore(cachedStore);
  return cachedStore;
}

function persistStore(data: FoundryStoreData) {
  ensureDir();
  const tmpPath = `${STORE_PATH}.tmp-${process.pid}-${Date.now()}`;
  fs.writeFileSync(tmpPath, JSON.stringify(data, null, 2), 'utf-8');
  fs.renameSync(tmpPath, STORE_PATH);
}

export function mutateStore<T>(mutator: (draft: FoundryStoreData) => T, eventName = 'store_updated'): T {
  const store = getStore();
  const result = mutator(store);
  persistStore(store);
  emitStoreEvent(eventName);
  return result;
}

export function appendAuditLog(
  draft: FoundryStoreData,
  actor: string,
  role: string,
  action: string,
  resource: string,
  details: string,
  severity: AuditLogEntry['severity'] = 'info'
) {
  draft.auditLogs.unshift({
    id: `aud-${Date.now()}-${Math.random().toString(36).slice(2, 6)}`,
    timestamp: new Date().toISOString(),
    actor,
    role,
    action,
    resource,
    details,
    severity,
  });
  if (draft.auditLogs.length > 250) draft.auditLogs.length = 250;
}

export function appendErrorLog(draft: FoundryStoreData, source: string, message: string) {
  draft.recentErrors.unshift({
    id: `err-${Date.now()}-${Math.random().toString(36).slice(2, 6)}`,
    source,
    message,
    timestamp: new Date().toISOString(),
  });
  if (draft.recentErrors.length > 50) draft.recentErrors.length = 50;
}

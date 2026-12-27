-- MEDICO AI Foundry — Production PostgreSQL + pgvector Reference Schema
-- Control-plane entities mapped directly to src/types/foundry.ts

CREATE EXTENSION IF NOT EXISTS vector;
CREATE EXTENSION IF NOT EXISTS pgcrypto;

CREATE TABLE agents (
  id TEXT PRIMARY KEY,
  name TEXT NOT NULL,
  role TEXT NOT NULL,
  system_instruction TEXT NOT NULL,
  model_id TEXT NOT NULL,
  memory_mode TEXT NOT NULL CHECK (memory_mode IN ('stateless','shared_context','bounded_window')),
  permissions JSONB NOT NULL DEFAULT '[]'::jsonb,
  version TEXT NOT NULL,
  status TEXT NOT NULL DEFAULT 'idle',
  updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE datasets (
  id TEXT PRIMARY KEY,
  name TEXT NOT NULL,
  category TEXT NOT NULL,
  format TEXT NOT NULL,
  source TEXT NOT NULL,
  provenance TEXT NOT NULL,
  license TEXT NOT NULL,
  domain TEXT NOT NULL CHECK (domain IN ('modern_medicine','ayurveda','bilingual_general','operations')),
  contains_patient_data BOOLEAN NOT NULL DEFAULT FALSE,
  consent_verified BOOLEAN NOT NULL DEFAULT FALSE,
  deidentified BOOLEAN NOT NULL DEFAULT FALSE,
  legal_review_approved BOOLEAN NOT NULL DEFAULT FALSE,
  current_version TEXT NOT NULL,
  checksum TEXT NOT NULL,
  quality_report JSONB NOT NULL,
  created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE architectures (
  id TEXT PRIMARY KEY,
  name TEXT NOT NULL,
  version TEXT NOT NULL,
  track TEXT NOT NULL,
  family TEXT NOT NULL,
  config_json JSONB NOT NULL,
  estimated_params BIGINT NOT NULL,
  created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE gpu_workers (
  id TEXT PRIMARY KEY,
  name TEXT NOT NULL,
  provider TEXT NOT NULL,
  gpu_model TEXT NOT NULL,
  vram_total_gb NUMERIC(8,2) NOT NULL,
  vram_used_gb NUMERIC(8,2) NOT NULL DEFAULT 0,
  status TEXT NOT NULL,
  last_heartbeat_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE training_jobs (
  id TEXT PRIMARY KEY,
  experiment_name TEXT NOT NULL,
  mode TEXT NOT NULL,
  architecture_id TEXT REFERENCES architectures(id),
  dataset_id TEXT REFERENCES datasets(id),
  worker_id TEXT REFERENCES gpu_workers(id),
  hyperparameters JSONB NOT NULL,
  status TEXT NOT NULL,
  progress_pct INT NOT NULL DEFAULT 0,
  created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
  completed_at TIMESTAMPTZ
);

CREATE TABLE model_checkpoints (
  id TEXT PRIMARY KEY,
  job_id TEXT REFERENCES training_jobs(id),
  step INT NOT NULL,
  val_loss DOUBLE PRECISION,
  sha256 TEXT NOT NULL,
  storage_uri TEXT NOT NULL,
  format TEXT NOT NULL,
  verified BOOLEAN NOT NULL DEFAULT FALSE,
  created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE knowledge_chunks (
  id TEXT PRIMARY KEY,
  doc_title TEXT NOT NULL,
  source_ref TEXT NOT NULL,
  domain TEXT NOT NULL CHECK (domain IN ('modern_medicine','ayurveda')),
  language TEXT NOT NULL,
  version TEXT NOT NULL,
  text_content TEXT NOT NULL,
  embedding vector(768),
  created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE audit_logs (
  id TEXT PRIMARY KEY,
  timestamp TIMESTAMPTZ NOT NULL DEFAULT NOW(),
  actor TEXT NOT NULL,
  role TEXT NOT NULL,
  action TEXT NOT NULL,
  resource TEXT NOT NULL,
  details TEXT NOT NULL,
  severity TEXT NOT NULL
);

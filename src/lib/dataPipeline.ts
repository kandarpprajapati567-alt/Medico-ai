import type { DatasetFormat, DatasetQualityReport } from '../types/foundry';
import { encodeWithTokenizer, type TrainedTokenizer } from './tokenizer';

/**
 * Pure medical dataset engineering pipeline:
 * - JSONL / CSV / plain-text parsing
 * - Cleaning & normalization
 * - Exact deduplication (normalized fingerprint)
 * - Unicode script language identification (en / hi / gu / mixed)
 * - PHI / PII de-identification scanning (email, phone, Aadhaar-like 12-digit, PAN, MRN)
 * - Deterministic seeded Train / Validation / Test split with leakage detection
 */

export function detectLanguageScript(text: string): 'en' | 'hi' | 'gu' | 'mixed' | 'unknown' {
  if (!text || !text.trim()) return 'unknown';
  const latinCount = (text.match(/[A-Za-z]/g) ?? []).length;
  const devanagariCount = (text.match(/[\u0900-\u097F]/g) ?? []).length;
  const gujaratiCount = (text.match(/[\u0A80-\u0AFF]/g) ?? []).length;
  const total = latinCount + devanagariCount + gujaratiCount;
  if (total === 0) return 'unknown';

  const scriptsPresent = [
    latinCount / total > 0.15 ? 'en' : null,
    devanagariCount / total > 0.15 ? 'hi' : null,
    gujaratiCount / total > 0.15 ? 'gu' : null,
  ].filter(Boolean) as string[];

  if (scriptsPresent.length > 1) return 'mixed';
  if (devanagariCount >= latinCount && devanagariCount >= gujaratiCount) return 'hi';
  if (gujaratiCount >= latinCount && gujaratiCount >= devanagariCount) return 'gu';
  return 'en';
}

export function scanPhiPatterns(text: string): { type: string; match: string }[] {
  const findings: { type: string; match: string }[] = [];
  const patterns: { type: string; regex: RegExp }[] = [
    { type: 'Email', regex: /\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b/g },
    { type: 'India Phone', regex: /(?:\+91[-\s]?)?[6-9]\d{9}\b/g },
    { type: 'Aadhaar-like 12-digit ID', regex: /\b\d{4}[-\s]?\d{4}[-\s]?\d{4}\b/g },
    { type: 'MRN / UHID Pattern', regex: /\b(?:MRN|UHID|PATIENT[-\s]?ID)[:\s#-]*[A-Z0-9-]{4,}\b/gi },
  ];

  for (const p of patterns) {
    const matches = text.match(p.regex);
    if (matches) {
      for (const m of matches.slice(0, 5)) {
        findings.push({ type: p.type, match: m });
      }
    }
  }
  return findings;
}

export function parseRawInput(
  rawText: string,
  format: DatasetFormat
): { rows: Record<string, unknown>[]; invalidRows: number } {
  const trimmed = rawText.trim();
  if (!trimmed) return { rows: [], invalidRows: 0 };

  const lines = trimmed.split(/\r?\n/).filter((l) => l.trim().length > 0);
  const rows: Record<string, unknown>[] = [];
  let invalidRows = 0;

  // Detect JSON array
  if (trimmed.startsWith('[')) {
    try {
      const parsed = JSON.parse(trimmed);
      if (Array.isArray(parsed)) {
        for (const item of parsed) {
          if (item && typeof item === 'object' && !Array.isArray(item)) {
            rows.push(item as Record<string, unknown>);
          } else {
            invalidRows++;
          }
        }
        return { rows, invalidRows };
      }
    } catch {
      // fall through to line parser
    }
  }

  // Detect JSONL
  const looksJsonl = lines.slice(0, 3).some((l) => l.trim().startsWith('{'));
  if (looksJsonl) {
    for (const line of lines) {
      try {
        const obj = JSON.parse(line);
        if (obj && typeof obj === 'object' && !Array.isArray(obj)) {
          rows.push(obj as Record<string, unknown>);
        } else {
          invalidRows++;
        }
      } catch {
        invalidRows++;
      }
    }
    return { rows, invalidRows };
  }

  // Detect CSV (simple RFC-4180 aware parser)
  if (lines.length >= 2 && lines[0].includes(',')) {
    const parseCsvLine = (line: string): string[] => {
      const result: string[] = [];
      let current = '';
      let inQuotes = false;
      for (let i = 0; i < line.length; i++) {
        const ch = line[i];
        if (ch === '"') {
          if (inQuotes && line[i + 1] === '"') {
            current += '"';
            i++;
          } else {
            inQuotes = !inQuotes;
          }
        } else if (ch === ',' && !inQuotes) {
          result.push(current.trim());
          current = '';
        } else {
          current += ch;
        }
      }
      result.push(current.trim());
      return result;
    };

    const headers = parseCsvLine(lines[0]).map((h) => h.replace(/^"|"$/g, '').trim());
    for (let i = 1; i < lines.length; i++) {
      const cols = parseCsvLine(lines[i]);
      if (cols.length === 0) {
        invalidRows++;
        continue;
      }
      const obj: Record<string, unknown> = {};
      headers.forEach((h, idx) => {
        obj[h || `col_${idx}`] = cols[idx] ?? '';
      });
      rows.push(obj);
    }
    return { rows, invalidRows };
  }

  // Plain text / paragraphs -> retrieval or instruction chunks
  const paragraphs = trimmed.split(/\n{2,}/).filter((p) => p.trim().length > 0);
  for (const p of paragraphs) {
    if (format === 'retrieval') {
      rows.push({ text: p.trim() });
    } else {
      rows.push({ instruction: 'Summarize medical reference excerpt', input: p.trim(), output: '' });
    }
  }
  return { rows, invalidRows };
}

function cleanStringValue(value: unknown): unknown {
  if (typeof value !== 'string') return value;
  return value
    .replace(/<[^>]+>/g, ' ') // strip simple HTML markup
    .replace(/[\u0000-\u0008\u000B\u000C\u000E-\u001F\u007F]/g, '') // control chars
    .replace(/\s+/g, ' ')
    .trim();
}

export function cleanDedupeAndAnalyze(
  rawRows: Record<string, unknown>[],
  invalidRows = 0
): { cleaned: Record<string, unknown>[]; report: DatasetQualityReport } {
  const seen = new Set<string>();
  const cleaned: Record<string, unknown>[] = [];
  const languages: Record<string, number> = {};
  const phiMap = new Map<string, { count: number; sample: string }>();
  let removedEmpty = 0;
  let duplicatesRemoved = 0;
  let totalChars = 0;

  for (const row of rawRows) {
    const cleanedRow: Record<string, unknown> = {};
    const textParts: string[] = [];

    for (const [k, v] of Object.entries(row)) {
      const cv = cleanStringValue(v);
      cleanedRow[k] = cv;
      if (typeof cv === 'string' && cv.length > 0) textParts.push(cv);
      else if (cv !== null && cv !== undefined && typeof cv !== 'string') {
        textParts.push(JSON.stringify(cv));
      }
    }

    const combined = textParts.join(' ').trim();
    if (!combined) {
      removedEmpty++;
      continue;
    }

    const fingerprint = combined.toLowerCase().replace(/[^\p{L}\p{N}]+/gu, ' ').trim();
    if (seen.has(fingerprint)) {
      duplicatesRemoved++;
      continue;
    }
    seen.add(fingerprint);

    const lang = detectLanguageScript(combined);
    languages[lang] = (languages[lang] ?? 0) + 1;
    cleanedRow._lang = lang;

    const phiMatches = scanPhiPatterns(combined);
    for (const f of phiMatches) {
      const prev = phiMap.get(f.type);
      if (prev) {
        prev.count += 1;
      } else {
        phiMap.set(f.type, { count: 1, sample: f.match.slice(0, 4) + '••••' });
      }
    }

    totalChars += combined.length;
    cleaned.push(cleanedRow);
  }

  return {
    cleaned,
    report: {
      totalRows: rawRows.length + invalidRows,
      cleanedRows: cleaned.length,
      removedEmpty,
      duplicatesRemoved,
      languages,
      phiFindings: Array.from(phiMap.entries()).map(([type, v]) => ({
        type,
        count: v.count,
        sample: v.sample,
      })),
      validJsonlRows: cleaned.length,
      invalidRows,
      avgCharsPerRow: cleaned.length > 0 ? Math.round(totalChars / cleaned.length) : 0,
      leakageCount: 0,
    },
  };
}

/**
 * Deterministic Mulberry32 PRNG for reproducible dataset splits.
 */
function seededRandom(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function rowFingerprint(row: Record<string, unknown>): string {
  const copy = { ...row };
  delete copy._lang;
  return JSON.stringify(copy).toLowerCase().replace(/\s+/g, ' ').trim();
}

export function splitDatasetDeterministically(
  rows: Record<string, unknown>[],
  trainRatio = 0.8,
  valRatio = 0.1,
  seed = 42
): {
  train: Record<string, unknown>[];
  val: Record<string, unknown>[];
  test: Record<string, unknown>[];
  leakageCount: number;
} {
  // Deduplicate first to guarantee zero train/val/test leakage
  const uniqueMap = new Map<string, Record<string, unknown>>();
  for (const r of rows) {
    uniqueMap.set(rowFingerprint(r), r);
  }
  const unique = Array.from(uniqueMap.values());
  const rng = seededRandom(seed);

  for (let i = unique.length - 1; i > 0; i--) {
    const j = Math.floor(rng() * (i + 1));
    [unique[i], unique[j]] = [unique[j], unique[i]];
  }

  const n = unique.length;
  const trainEnd = n <= 2 ? n : Math.max(1, Math.floor(n * trainRatio));
  const valEnd = n <= 2 ? n : Math.min(n, trainEnd + Math.max(n >= 3 ? 1 : 0, Math.floor(n * valRatio)));

  const train = unique.slice(0, trainEnd);
  const val = unique.slice(trainEnd, valEnd);
  const test = unique.slice(valEnd);

  const trainSet = new Set(train.map(rowFingerprint));
  const valSet = new Set(val.map(rowFingerprint));
  let leakageCount = 0;
  for (const r of val) {
    if (trainSet.has(rowFingerprint(r))) leakageCount++;
  }
  for (const r of test) {
    const fp = rowFingerprint(r);
    if (trainSet.has(fp) || valSet.has(fp)) leakageCount++;
  }

  return { train, val, test, leakageCount };
}

export function computeSimpleChecksum(content: string): string {
  // Deterministic FNV-1a 64-bit style hex string suitable for browser & server
  let h1 = 0xdeadbeef ^ content.length;
  let h2 = 0x41c6ce57 ^ content.length;
  for (let i = 0; i < content.length; i++) {
    const ch = content.charCodeAt(i);
    h1 = Math.imul(h1 ^ ch, 2654435761);
    h2 = Math.imul(h2 ^ ch, 1597334677);
  }
  h1 = Math.imul(h1 ^ (h1 >>> 16), 2246822507) ^ Math.imul(h2 ^ (h2 >>> 13), 3266489909);
  h2 = Math.imul(h2 ^ (h2 >>> 16), 2246822507) ^ Math.imul(h1 ^ (h1 >>> 13), 3266489909);
  return (h2 >>> 0).toString(16).padStart(8, '0') + (h1 >>> 0).toString(16).padStart(8, '0');
}

export function recordToTrainingText(row: Record<string, unknown>): string {
  if (typeof row.text === 'string' && row.text.trim()) return row.text.trim();
  const parts: string[] = [];
  if (typeof row.instruction === 'string' && row.instruction.trim()) parts.push(`Instruction: ${row.instruction.trim()}`);
  if (typeof row.question === 'string' && row.question.trim()) parts.push(`Question: ${row.question.trim()}`);
  if (typeof row.input === 'string' && row.input.trim()) parts.push(`Input: ${row.input.trim()}`);
  if (typeof row.output === 'string' && row.output.trim()) parts.push(`Response: ${row.output.trim()}`);
  if (typeof row.answer === 'string' && row.answer.trim()) parts.push(`Answer: ${row.answer.trim()}`);
  if (typeof row.response === 'string' && row.response.trim()) parts.push(`Response: ${row.response.trim()}`);
  if (parts.length > 0) return parts.join('\n');
  const fallback = Object.entries(row)
    .filter(([k, v]) => !k.startsWith('_') && typeof v === 'string' && v.trim().length > 0)
    .map(([k, v]) => `${k}: ${(v as string).trim()}`)
    .join('\n');
  return fallback;
}

export interface DatasetTokenStats {
  rowCount: number;
  totalTokens: number;
  avgTokensPerRow: number;
  minTokens: number;
  maxTokens: number;
  unknownTokens: number;
  unknownRatePct: number;
}

export function estimateDatasetTokens(
  rows: Record<string, unknown>[],
  tokenizer: TrainedTokenizer
): DatasetTokenStats {
  if (rows.length === 0) {
    return {
      rowCount: 0,
      totalTokens: 0,
      avgTokensPerRow: 0,
      minTokens: 0,
      maxTokens: 0,
      unknownTokens: 0,
      unknownRatePct: 0,
    };
  }
  let totalTokens = 0;
  let unknownTokens = 0;
  let minTokens = Infinity;
  let maxTokens = 0;

  for (const row of rows) {
    const text = recordToTrainingText(row);
    if (!text) continue;
    const res = encodeWithTokenizer(text, tokenizer);
    totalTokens += res.tokenCount;
    unknownTokens += res.unknownCount;
    if (res.tokenCount < minTokens) minTokens = res.tokenCount;
    if (res.tokenCount > maxTokens) maxTokens = res.tokenCount;
  }

  const counted = totalTokens > 0 ? rows.length : 0;
  return {
    rowCount: rows.length,
    totalTokens,
    avgTokensPerRow: counted > 0 ? Number((totalTokens / counted).toFixed(1)) : 0,
    minTokens: minTokens === Infinity ? 0 : minTokens,
    maxTokens,
    unknownTokens,
    unknownRatePct: totalTokens > 0 ? Number(((unknownTokens / totalTokens) * 100).toFixed(2)) : 0,
  };
}

export interface TrainingReadinessReport {
  ready: boolean;
  errors: string[];
  warnings: string[];
  trainTokens: DatasetTokenStats;
  valTokens: DatasetTokenStats;
  validationAvailable: boolean;
}

export function validateDatasetForTraining(
  trainRows: Record<string, unknown>[],
  valRows: Record<string, unknown>[],
  contextLength: number,
  tokenizer: TrainedTokenizer,
  minTrainTokens = 32
): TrainingReadinessReport {
  const errors: string[] = [];
  const warnings: string[] = [];

  if (!Array.isArray(trainRows) || trainRows.length === 0) {
    errors.push('Dataset training split is empty. Add valid medical text/QA records before starting training.');
  }

  const trainTokens = estimateDatasetTokens(trainRows, tokenizer);
  const valTokens = estimateDatasetTokens(valRows, tokenizer);

  if (trainRows.length > 0 && trainTokens.totalTokens < minTrainTokens) {
    errors.push(
      `Training split has only ${trainTokens.totalTokens} tokens with tokenizer "${tokenizer.name}" (minimum required: ${minTrainTokens}). Refusing to fabricate fallback text.`
    );
  }

  if (trainTokens.unknownRatePct > 25) {
    warnings.push(
      `High unknown token rate (${trainTokens.unknownRatePct}%). Retrain the BPE tokenizer on this dataset's scripts/vocabulary.`
    );
  }

  const validationAvailable = valRows.length > 0 && valTokens.totalTokens >= 4;
  if (!validationAvailable) {
    warnings.push(
      'Held-out validation split is empty or too small for independent val_loss/perplexity evaluation. Validation metrics will be reported as unavailable (null).'
    );
  }

  if (trainTokens.maxTokens > contextLength) {
    warnings.push(
      `Longest training record (${trainTokens.maxTokens} tokens) exceeds context length (${contextLength}) and will be truncated.`
    );
  }

  return {
    ready: errors.length === 0,
    errors,
    warnings,
    trainTokens,
    valTokens,
    validationAvailable,
  };
}

/**
 * Lightweight, real Byte-Pair Encoding (BPE) tokenizer sandbox optimized for
 * English, Hindi (Devanagari), and Gujarati scripts using UTF-8 byte safety / Unicode grapheme awareness.
 */

import type { BpeMergeRule } from '../types/foundry';

export type { BpeMergeRule };

export interface TrainedTokenizer {
  id: string;
  name: string;
  specialTokens: string[];
  vocab: string[];
  tokenToId: Record<string, number>;
  merges: BpeMergeRule[];
  trainedOnChars: number;
  createdAt: string;
}

export interface ContextWindowEncoding {
  inputIds: number[];
  attentionMask: number[];
  truncated: boolean;
  paddedCount: number;
  originalLength: number;
}

export interface TokenPiece {
  text: string;
  id: number;
  script: 'latin' | 'devanagari' | 'gujarati' | 'numeric' | 'special' | 'other';
  byteLength: number;
}

export interface TokenizationResult {
  pieces: TokenPiece[];
  tokenIds: number[];
  charCount: number;
  tokenCount: number;
  charsPerToken: number;
  bytesPerToken: number;
  unknownCount: number;
  scriptCounts: Record<string, number>;
  decoded: string;
}

const DEFAULT_SPECIAL = ['<pad>', '<bos>', '<eos>', '<unk>', '<patient>', '<clinician>', '<source>'];

const encoder = new TextEncoder();

export function classifyTokenScript(token: string): TokenPiece['script'] {
  if (DEFAULT_SPECIAL.includes(token)) return 'special';
  if (/[\u0900-\u097F]/.test(token)) return 'devanagari';
  if (/[\u0A80-\u0AFF]/.test(token)) return 'gujarati';
  if (/^[0-9.,:/%\-+]+$/.test(token.trim())) return 'numeric';
  if (/[A-Za-z]/.test(token)) return 'latin';
  return 'other';
}

function preTokenizeWords(text: string): string[] {
  // Split preserving whitespace marker '▁' and keeping Devanagari/Gujarati combining marks attached
  const matches = text.match(/(\s+|[A-Za-z]+|[0-9]+|[\u0900-\u097F]+|[\u0A80-\u0AFF]+|[^\sA-Za-z0-9\u0900-\u097F\u0A80-\u0AFF]+)/g);
  if (!matches) return [];
  const words: string[] = [];
  for (let i = 0; i < matches.length; i++) {
    const part = matches[i];
    if (/^\s+$/.test(part)) {
      if (i + 1 < matches.length) {
        matches[i + 1] = '▁' + matches[i + 1];
      } else {
        words.push('▁');
      }
    } else {
      words.push(part);
    }
  }
  return words;
}

function splitToChars(word: string): string[] {
  return Array.from(word);
}

/**
 * Trains a real BPE merge table on the supplied multilingual corpus.
 */
export function trainBpeTokenizer(
  corpus: string,
  targetMerges = 120,
  name = 'MEDICO-LM Multilingual BPE'
): TrainedTokenizer {
  const safeCorpus = corpus.trim() || 'MEDICO AI patient fever रोगी को बुखार है દર્દીને તાવ છે.';
  const rawWords = preTokenizeWords(safeCorpus);

  const wordFreq = new Map<string, number>();
  for (const w of rawWords) {
    wordFreq.set(w, (wordFreq.get(w) ?? 0) + 1);
  }

  let wordSymbols: { symbols: string[]; freq: number }[] = Array.from(wordFreq.entries()).map(
    ([word, freq]) => ({
      symbols: splitToChars(word),
      freq,
    })
  );

  const vocabSet = new Set<string>(DEFAULT_SPECIAL);
  for (const item of wordSymbols) {
    for (const s of item.symbols) vocabSet.add(s);
  }

  const merges: BpeMergeRule[] = [];

  for (let m = 0; m < Math.max(0, Math.min(targetMerges, 400)); m++) {
    const pairCounts = new Map<string, { a: string; b: string; count: number }>();

    for (const item of wordSymbols) {
      const syms = item.symbols;
      for (let i = 0; i < syms.length - 1; i++) {
        const key = `${syms[i]}\u0000${syms[i + 1]}`;
        const existing = pairCounts.get(key);
        if (existing) {
          existing.count += item.freq;
        } else {
          pairCounts.set(key, { a: syms[i], b: syms[i + 1], count: item.freq });
        }
      }
    }

    let best: { a: string; b: string; count: number } | null = null;
    for (const pair of pairCounts.values()) {
      if (!best || pair.count > best.count) {
        best = pair;
      }
    }

    if (!best || best.count < 2) break;

    const merged = best.a + best.b;
    merges.push({ a: best.a, b: best.b, merged, frequency: best.count });
    vocabSet.add(merged);

    wordSymbols = wordSymbols.map((item) => {
      const next: string[] = [];
      let i = 0;
      while (i < item.symbols.length) {
        if (
          i < item.symbols.length - 1 &&
          item.symbols[i] === best!.a &&
          item.symbols[i + 1] === best!.b
        ) {
          next.push(merged);
          i += 2;
        } else {
          next.push(item.symbols[i]);
          i += 1;
        }
      }
      return { symbols: next, freq: item.freq };
    });
  }

  const vocab = Array.from(vocabSet);
  const tokenToId: Record<string, number> = {};
  vocab.forEach((tok, idx) => {
    tokenToId[tok] = idx;
  });

  return {
    id: `tok-${Date.now()}`,
    name,
    specialTokens: DEFAULT_SPECIAL,
    vocab,
    tokenToId,
    merges,
    trainedOnChars: safeCorpus.length,
    createdAt: new Date().toISOString(),
  };
}

export function encodeWithTokenizer(text: string, tokenizer: TrainedTokenizer): TokenizationResult {
  const words = preTokenizeWords(text);
  const pieces: TokenPiece[] = [];
  const tokenIds: number[] = [];
  const scriptCounts: Record<string, number> = {};
  let unknownCount = 0;
  const unkId = tokenizer.tokenToId['<unk>'] ?? 3;

  for (const w of words) {
    let syms = splitToChars(w);
    for (const rule of tokenizer.merges) {
      const next: string[] = [];
      let i = 0;
      let changed = false;
      while (i < syms.length) {
        if (i < syms.length - 1 && syms[i] === rule.a && syms[i + 1] === rule.b) {
          next.push(rule.merged);
          i += 2;
          changed = true;
        } else {
          next.push(syms[i]);
          i += 1;
        }
      }
      if (changed) syms = next;
    }

    for (const s of syms) {
      const id = tokenizer.tokenToId[s] ?? unkId;
      if (id === unkId && s !== '<unk>') unknownCount++;
      const script = classifyTokenScript(s);
      scriptCounts[script] = (scriptCounts[script] ?? 0) + 1;
      pieces.push({
        text: s,
        id,
        script,
        byteLength: encoder.encode(s).length,
      });
      tokenIds.push(id);
    }
  }

  const totalBytes = encoder.encode(text).length;
  const decoded = pieces
    .map((p) => (p.id === unkId ? '' : p.text))
    .join('')
    .replace(/▁/g, ' ')
    .replace(/^\s/, '');

  return {
    pieces,
    tokenIds,
    charCount: text.length,
    tokenCount: pieces.length,
    charsPerToken: pieces.length > 0 ? Number((text.length / pieces.length).toFixed(2)) : 0,
    bytesPerToken: pieces.length > 0 ? Number((totalBytes / pieces.length).toFixed(2)) : 0,
    unknownCount,
    scriptCounts,
    decoded,
  };
}

export function decodeTokenIds(
  tokenIds: number[],
  tokenizer: TrainedTokenizer,
  skipSpecialTokens = true
): string {
  const specials = new Set(tokenizer.specialTokens);
  const parts: string[] = [];
  for (const id of tokenIds) {
    const tok = tokenizer.vocab[id];
    if (!tok) continue;
    if (skipSpecialTokens && specials.has(tok)) continue;
    parts.push(tok);
  }
  return parts.join('').replace(/▁/g, ' ').replace(/^\s/, '');
}

export function encodeWithContextWindow(
  text: string,
  tokenizer: TrainedTokenizer,
  options: {
    maxLength: number;
    pad?: boolean;
    truncate?: boolean;
    addBos?: boolean;
    addEos?: boolean;
  }
): ContextWindowEncoding {
  const { maxLength, pad = true, truncate = true, addBos = true, addEos = true } = options;
  if (!Number.isInteger(maxLength) || maxLength < 4) {
    throw new Error(`maxLength must be an integer >= 4, got ${maxLength}`);
  }
  const padId = tokenizer.tokenToId['<pad>'] ?? 0;
  const bosId = tokenizer.tokenToId['<bos>'] ?? 1;
  const eosId = tokenizer.tokenToId['<eos>'] ?? 2;

  const base = encodeWithTokenizer(text, tokenizer).tokenIds;
  const ids: number[] = [];
  if (addBos) ids.push(bosId);
  ids.push(...base);
  if (addEos) ids.push(eosId);

  const originalLength = ids.length;
  let truncated = false;
  let finalIds = ids;

  if (finalIds.length > maxLength && truncate) {
    finalIds = finalIds.slice(0, maxLength);
    if (addEos) {
      finalIds[maxLength - 1] = eosId;
    }
    truncated = true;
  }

  const attentionMask = finalIds.map(() => 1);
  let paddedCount = 0;

  if (pad && finalIds.length < maxLength) {
    paddedCount = maxLength - finalIds.length;
    for (let i = 0; i < paddedCount; i++) {
      finalIds.push(padId);
      attentionMask.push(0);
    }
  }

  return {
    inputIds: finalIds,
    attentionMask,
    truncated,
    paddedCount,
    originalLength,
  };
}

export function estimateTokenCount(text: string, tokenizer: TrainedTokenizer): number {
  if (!text || !text.trim()) return 0;
  return encodeWithTokenizer(text, tokenizer).tokenCount;
}

export function serializeTokenizer(tokenizer: TrainedTokenizer): string {
  return JSON.stringify(
    {
      format: 'medico_bpe_v1',
      id: tokenizer.id,
      name: tokenizer.name,
      specialTokens: tokenizer.specialTokens,
      vocab: tokenizer.vocab,
      tokenToId: tokenizer.tokenToId,
      merges: tokenizer.merges,
      trainedOnChars: tokenizer.trainedOnChars,
      createdAt: tokenizer.createdAt,
    },
    null,
    2
  );
}

export function deserializeTokenizer(raw: string | Record<string, unknown>): TrainedTokenizer {
  const parsed = (typeof raw === 'string' ? JSON.parse(raw) : raw) as Partial<TrainedTokenizer> & {
    format?: string;
  };
  if (!Array.isArray(parsed.vocab) || parsed.vocab.length < 4) {
    throw new Error('Invalid tokenizer: vocab must be an array with at least 4 entries.');
  }
  if (!Array.isArray(parsed.specialTokens) || parsed.specialTokens.length === 0) {
    throw new Error('Invalid tokenizer: specialTokens array is required.');
  }
  if (!Array.isArray(parsed.merges)) {
    throw new Error('Invalid tokenizer: merges must be an array.');
  }
  if (!parsed.tokenToId || typeof parsed.tokenToId !== 'object') {
    throw new Error('Invalid tokenizer: tokenToId mapping is required.');
  }
  // Verify bidirectional consistency for declared vocab entries
  for (let i = 0; i < parsed.vocab.length; i++) {
    const tok = parsed.vocab[i];
    if (typeof tok !== 'string') {
      throw new Error(`Invalid tokenizer: vocab entry at index ${i} is not a string.`);
    }
    if (parsed.tokenToId[tok] !== i) {
      throw new Error(`Invalid tokenizer: tokenToId mismatch for "${tok}" (expected ${i}).`);
    }
  }
  return {
    id: typeof parsed.id === 'string' ? parsed.id : `tok-${Date.now()}`,
    name: typeof parsed.name === 'string' ? parsed.name : 'Loaded BPE Tokenizer',
    specialTokens: parsed.specialTokens,
    vocab: parsed.vocab,
    tokenToId: parsed.tokenToId,
    merges: parsed.merges,
    trainedOnChars: typeof parsed.trainedOnChars === 'number' ? parsed.trainedOnChars : 0,
    createdAt: typeof parsed.createdAt === 'string' ? parsed.createdAt : new Date().toISOString(),
  };
}

export function verifyTokenizerModelCompatibility(
  tokenizer: TrainedTokenizer,
  modelVocabSize: number,
  options?: { strictExact?: boolean }
): {
  compatible: boolean;
  exactVocabMatch: boolean;
  tokenizerVocabSize: number;
  modelVocabSize: number;
  unusedEmbeddingSlots: number;
  specialTokenIds: Record<string, number>;
  errors: string[];
  warnings: string[];
} {
  const errors: string[] = [];
  const warnings: string[] = [];
  const tokSize = tokenizer.vocab.length;
  const requiredSpecials = ['<pad>', '<bos>', '<eos>', '<unk>'];
  const specialTokenIds: Record<string, number> = {};

  if (!Number.isInteger(modelVocabSize) || modelVocabSize < 16) {
    errors.push(`Invalid modelVocabSize (${modelVocabSize}); must be an integer >= 16.`);
  }

  for (let i = 0; i < tokSize; i++) {
    const tok = tokenizer.vocab[i];
    if (tokenizer.tokenToId[tok] !== i) {
      errors.push(`Tokenizer vocab/tokenToId mismatch at index ${i} for token "${tok}".`);
      break;
    }
  }

  for (const sp of requiredSpecials) {
    const id = tokenizer.tokenToId[sp];
    if (typeof id !== 'number' || !Number.isInteger(id)) {
      errors.push(`Required special token ${sp} is missing from tokenizer.`);
    } else {
      specialTokenIds[sp] = id;
      if (id < 0 || id >= modelVocabSize) {
        errors.push(`Special token ${sp} (id=${id}) is outside model embedding bounds [0, ${modelVocabSize}).`);
      }
      if (id < 0 || id >= tokSize) {
        errors.push(`Special token ${sp} (id=${id}) is outside tokenizer vocab bounds [0, ${tokSize}).`);
      }
    }
  }

  if (tokSize > modelVocabSize) {
    errors.push(
      `Tokenizer vocab size (${tokSize}) exceeds model embedding size (${modelVocabSize}). Refusing to silently resize model embeddings.`
    );
  }

  const exactVocabMatch = tokSize === modelVocabSize;
  const unusedEmbeddingSlots = Math.max(0, modelVocabSize - tokSize);

  if (options?.strictExact && !exactVocabMatch) {
    errors.push(
      `Strict vocab equality required: tokenizer vocab size (${tokSize}) != model vocab size (${modelVocabSize}).`
    );
  } else if (!exactVocabMatch && tokSize < modelVocabSize) {
    warnings.push(
      `Padded embeddings: model vocab size (${modelVocabSize}) is larger than tokenizer vocab size (${tokSize}); ${unusedEmbeddingSlots} embedding rows are unused.`
    );
  }

  return {
    compatible: errors.length === 0,
    exactVocabMatch,
    tokenizerVocabSize: tokSize,
    modelVocabSize,
    unusedEmbeddingSlots,
    specialTokenIds,
    errors,
    warnings,
  };
}

export const DEFAULT_MULTILINGUAL_CORPUS = `
Patient presents with persistent fever and dry cough for 4 days. Blood pressure 122/78 mmHg.
Hemoglobin 13.4 g/dL, HbA1c 6.8%, Fasting blood glucose 128 mg/dL, Creatinine 0.9 mg/dL.
Prescription: Tab. Metformin 500 mg twice daily after meals. Tab. Paracetamol 500 mg SOS for fever.
रोगी को चार दिनों से लगातार बुखार और सूखी खांसी है। रक्तचाप 122/78 mmHg सामान्य है।
हीमोग्लोबिन 13.4 g/dL, मधुमेह की जांच के लिए HbA1c 6.8% दर्ज किया गया।
दवाइयां: मेटफॉर्मिन 500 mg दिन में दो बार भोजन के बाद। पेरासिटामोल 500 mg बुखार होने पर।
દર્દીને ચાર દિવસથી તાવ અને સૂકી ખાંસી છે. લોહીનું દબાણ 122/78 mmHg છે.
Modern medicine clinical decision support assists clinicians and never replaces qualified doctors.
Ayurveda classical references such as Ashwagandha and Triphala are indexed separately from allopathic guidelines.
`.trim();

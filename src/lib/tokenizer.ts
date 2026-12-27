/**
 * Lightweight, real Byte-Pair Encoding (BPE) tokenizer sandbox optimized for
 * English, Hindi (Devanagari), and Gujarati scripts using UTF-8 byte safety / Unicode grapheme awareness.
 */

export interface BpeMergeRule {
  a: string;
  b: string;
  merged: string;
  frequency: number;
}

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

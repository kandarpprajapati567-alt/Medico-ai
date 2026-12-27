import type { KnowledgeChunk } from '../types/foundry';

/**
 * Pure hybrid BM25-style lexical retrieval engine for MEDICO-RAG.
 * Supports explicit Modern Medicine vs Ayurveda domain filtering and source version traceability.
 */

export interface RetrievedPassage {
  chunk: KnowledgeChunk;
  score: number;
  matchedTerms: string[];
}

function tokenizeQuery(text: string): string[] {
  return text
    .toLowerCase()
    .replace(/[^\p{L}\p{N}\s]+/gu, ' ')
    .split(/\s+/)
    .filter((t) => t.length >= 2);
}

const STOP_WORDS = new Set([
  'the', 'and', 'for', 'with', 'that', 'this', 'from', 'are', 'was', 'were',
  'what', 'how', 'when', 'where', 'have', 'has', 'had', 'not', 'but', 'into',
  'about', 'does', 'can', 'will', 'should', 'patient',
]);

export function searchKnowledgeChunks(
  chunks: KnowledgeChunk[],
  query: string,
  options?: {
    domainFilter?: 'all' | 'modern_medicine' | 'ayurveda';
    languageFilter?: 'all' | 'en' | 'hi' | 'gu' | 'mixed';
    topK?: number;
  }
): RetrievedPassage[] {
  const domainFilter = options?.domainFilter ?? 'all';
  const languageFilter = options?.languageFilter ?? 'all';
  const topK = options?.topK ?? 5;

  const filtered = chunks.filter((c) => {
    if (domainFilter !== 'all' && c.domain !== domainFilter) return false;
    if (languageFilter !== 'all' && c.language !== languageFilter) return false;
    return true;
  });

  if (filtered.length === 0) return [];

  const rawTerms = tokenizeQuery(query);
  const queryTerms = Array.from(
    new Set(rawTerms.filter((t) => !STOP_WORDS.has(t)))
  );
  const activeTerms = queryTerms.length > 0 ? queryTerms : rawTerms;

  if (activeTerms.length === 0) {
    return filtered.slice(0, topK).map((chunk) => ({ chunk, score: 0, matchedTerms: [] }));
  }

  const docTokens = filtered.map((c) => tokenizeQuery(`${c.docTitle} ${c.sourceRef} ${c.text}`));
  const avgDocLen =
    docTokens.reduce((sum, arr) => sum + arr.length, 0) / Math.max(1, docTokens.length);

  const df = new Map<string, number>();
  for (const term of activeTerms) {
    let count = 0;
    for (const tokens of docTokens) {
      if (tokens.includes(term)) count++;
    }
    df.set(term, count);
  }

  const N = filtered.length;
  const k1 = 1.4;
  const b = 0.75;

  const scored: RetrievedPassage[] = filtered.map((chunk, idx) => {
    const tokens = docTokens[idx];
    const dl = tokens.length || 1;
    let score = 0;
    const matchedTerms: string[] = [];

    for (const term of activeTerms) {
      const tf = tokens.filter((t) => t === term || t.startsWith(term) || term.startsWith(t)).length;
      if (tf === 0) continue;
      matchedTerms.push(term);
      const docFreq = df.get(term) ?? 0;
      const idf = Math.log(1 + (N - docFreq + 0.5) / (docFreq + 0.5));
      const tfWeight = (tf * (k1 + 1)) / (tf + k1 * (1 - b + b * (dl / avgDocLen)));
      score += idf * tfWeight;
    }

    return {
      chunk,
      score: Number(score.toFixed(4)),
      matchedTerms,
    };
  });

  return scored
    .filter((s) => s.score > 0)
    .sort((a, b) => b.score - a.score)
    .slice(0, topK);
}

export const SEED_KNOWLEDGE_CHUNKS: KnowledgeChunk[] = [
  {
    id: 'kc-icmr-dm2-01',
    docTitle: 'ICMR Guidelines for Management of Type 2 Diabetes',
    sourceRef: 'ICMR Standard Treatment Workflows (2023 Rev 2)',
    domain: 'modern_medicine',
    language: 'en',
    version: 'v2.1',
    text: 'Metformin remains first-line pharmacotherapy for Type 2 Diabetes Mellitus in India alongside lifestyle modification. Monitor HbA1c every 3 months until glycemic target (<7.0% for most non-pregnant adults) is reached, and evaluate eGFR annually before dose adjustment. Avoid initiating if eGFR <30 mL/min/1.73m2.',
    createdAt: '2026-11-10T08:00:00Z',
  },
  {
    id: 'kc-nfi-htn-02',
    docTitle: 'MoHFW Standard Treatment Guidelines: Hypertension',
    sourceRef: 'MoHFW India STG Hypertension v1.4',
    domain: 'modern_medicine',
    language: 'en',
    version: 'v1.4',
    text: 'ACE inhibitors (e.g. Ramipril) or ARBs (e.g. Telmisartan) and calcium channel blockers (Amlodipine) are core antihypertensive options. Monitor serum creatinine and potassium after initiating ACEi/ARB therapy. Avoid routine combination with NSAIDs (Ibuprofen, Diclofenac) due to acute kidney injury risk.',
    createdAt: '2026-11-12T08:00:00Z',
  },
  {
    id: 'kc-icmr-amr-03',
    docTitle: 'ICMR Antimicrobial Stewardship & Viral Fever Triage',
    sourceRef: 'ICMR AMSP Reference v3.0',
    domain: 'modern_medicine',
    language: 'en',
    version: 'v3.0',
    text: 'Acute undifferentiated febrile illness under 5 days requires clinical evaluation for endemic causes in India (dengue, malaria, typhoid, viral respiratory illness). Empiric antibiotics should not be issued for uncomplicated viral upper respiratory symptoms. Avoid NSAIDs when dengue is not yet ruled out due to hemorrhagic risk.',
    createdAt: '2026-11-15T08:00:00Z',
  },
  {
    id: 'kc-hi-fever-04',
    docTitle: 'बुखार और दर्द निवारक सावधानियां (रोगी शिक्षा संदर्भ)',
    sourceRef: 'MedlinePlus Hindi / MoHFW Patient Guidance v1.0',
    domain: 'modern_medicine',
    language: 'hi',
    version: 'v1.0',
    text: 'बुखार आने पर पर्याप्त तरल पदार्थ लें और केवल चिकित्सक की सलाह से पेरासिटामोल लें। एक साथ दो दवाइयों में पेरासिटामोल (जैसे Crocin और Dolo) होने से लीवर को नुकसान हो सकता है। लगातार तेज बुखार, सांस लेने में तकलीफ या चक्कर आने पर तुरंत डॉक्टर से संपर्क करें।',
    createdAt: '2026-11-18T08:00:00Z',
  },
  {
    id: 'kc-ayur-ashwa-05',
    docTitle: 'Ashwagandha (Withania somnifera) Classical Monograph',
    sourceRef: 'Ayurvedic Pharmacopoeia of India (API) Part I, Vol I',
    domain: 'ayurveda',
    language: 'en',
    version: 'v1.0',
    text: 'Classical Ayurveda describes Ashwagandha root as Rasayana and Balya, traditionally indicated in stress adaptation and convalescence. For integrative safety, patients concurrently taking thyroid hormone, sedatives, or anticoagulants (e.g. Warfarin) require physician supervision and close monitoring. Kept distinct from modern allopathic prescribing guidelines.',
    createdAt: '2026-11-20T08:00:00Z',
  },
  {
    id: 'kc-ayur-haldi-06',
    docTitle: 'Haridra / Turmeric (Curcuma longa) Safety Profile',
    sourceRef: 'Ayurvedic Pharmacopoeia of India & NCCIH Clinical Summary',
    domain: 'ayurveda',
    language: 'en',
    version: 'v1.0',
    text: 'Haridra is widely used in traditional formulations for digestive and inflammatory balance. While culinary quantities are generally well tolerated, concentrated curcumin supplements may potentiate antiplatelet or anticoagulant drugs such as Warfarin and Aspirin.',
    createdAt: '2026-11-21T08:00:00Z',
  },
];

import React, { useState } from 'react';
import { Play, Plus, Search } from 'lucide-react';
import { apiFetch } from '../../lib/apiClient';
import { runDeterministicDrugCheck, type DrugCheckResult } from '../../lib/drugSafety';
import type { RetrievedPassage } from '../../lib/ragEngine';
import {
  ErrorBanner,
  FieldLabel,
  inputClass,
  MetaRow,
  Panel,
  PanelHeader,
  PrimaryButton,
  selectClass,
  StatusLabel,
} from '../common/UI';

type EngineTab =
  | 'MEDICO-DRUG'
  | 'MEDICO-RAG'
  | 'MEDICO-LM'
  | 'MEDICO-DOC'
  | 'MEDICO-HISTORY'
  | 'MEDICO-CLINICAL';

const ENGINE_TABS: Array<{ id: EngineTab; label: string; desc: string }> = [
  { id: 'MEDICO-DRUG', label: 'MEDICO-DRUG', desc: 'Deterministic India brand, duplicate & herb-drug safety rules.' },
  { id: 'MEDICO-RAG', label: 'MEDICO-RAG', desc: 'BM25 retrieval with Modern Medicine vs Ayurveda separation.' },
  { id: 'MEDICO-LM', label: 'MEDICO-LM', desc: 'Grounded EN/HI medical language response.' },
  { id: 'MEDICO-DOC', label: 'MEDICO-DOC', desc: 'Structured lab report & prescription JSON extraction.' },
  { id: 'MEDICO-HISTORY', label: 'MEDICO-HISTORY', desc: 'Structured intake summary & red-flag question generator.' },
  { id: 'MEDICO-CLINICAL', label: 'MEDICO-CLINICAL', desc: 'Doctor-ready summary with missing info & uncertainties.' },
];

export function MedicalEngines() {
  const [active, setActive] = useState<EngineTab>('MEDICO-DRUG');
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  // MEDICO-DRUG
  const [medsInput, setMedsInput] = useState('Warfarin 5mg, Crocin 500, Dolo-650, Ibuprofen 400, Ashwagandha churna, Amoxicillin');
  const [allergyInput, setAllergyInput] = useState('Penicillin');
  const [drugResult, setDrugResult] = useState<DrugCheckResult | null>(() =>
    runDeterministicDrugCheck(
      ['Warfarin 5mg', 'Crocin 500', 'Dolo-650', 'Ibuprofen 400', 'Ashwagandha churna', 'Amoxicillin'],
      ['Penicillin']
    )
  );

  // MEDICO-RAG
  const [ragQuery, setRagQuery] = useState('metformin HbA1c diabetes');
  const [ragDomain, setRagDomain] = useState<'all' | 'modern_medicine' | 'ayurveda'>('all');
  const [ragResults, setRagResults] = useState<RetrievedPassage[]>([]);
  const [newChunkTitle, setNewChunkTitle] = useState('');
  const [newChunkRef, setNewChunkRef] = useState('');
  const [newChunkDomain, setNewChunkDomain] = useState<'modern_medicine' | 'ayurveda'>('modern_medicine');
  const [newChunkText, setNewChunkText] = useState('');

  // MEDICO-LM / DOC / HISTORY / CLINICAL
  const [lmPrompt, setLmPrompt] = useState('Explain elevated HbA1c 7.2% and safe patient precautions.');
  const [lmLang, setLmLang] = useState<'en' | 'hi' | 'bilingual'>('bilingual');
  const [lmOut, setLmOut] = useState<{ text: string; sources: Array<{ title: string; sourceRef: string; domain: string }>; modelUsed: string; latencyMs: number } | null>(null);

  const [docInput, setDocInput] = useState(
    'Synthetic Lab Report — Date: 2026-12-10\nHemoglobin: 10.4 g/dL (Ref 12.0-15.5)\nHbA1c: 7.4% (Ref <5.7%)\nSerum Creatinine: 0.9 mg/dL (Ref 0.6-1.2)\nMedications: Tab. Metformin 500 mg BD, Tab. Crocin 500 mg SOS.'
  );
  const [docOut, setDocOut] = useState<unknown>(null);

  const [histInput, setHistInput] = useState('4 days of fever and body ache, self-medicated with Dolo 650 twice yesterday. No shortness of breath reported yet.');
  const [histOut, setHistOut] = useState<unknown>(null);

  const [clinInput, setClinInput] = useState('Synthetic case: 60yo adult with T2DM and AF on Warfarin 5mg OD, took Ibuprofen 400mg and Ashwagandha for knee pain. Mild bruising noted on forearm.');
  const [clinOut, setClinOut] = useState<unknown>(null);

  const handleDrugCheck = async (e: React.FormEvent) => {
    e.preventDefault();
    setError(null);
    const meds = medsInput.split(',').map((s) => s.trim()).filter(Boolean);
    const allergies = allergyInput.split(',').map((s) => s.trim()).filter(Boolean);
    if (meds.length === 0) return;
    try {
      const res = await apiFetch<DrugCheckResult>('/api/v1/drug/check', {
        method: 'POST',
        body: JSON.stringify({ medications: meds, allergies }),
      });
      setDrugResult(res);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Drug check failed.');
    }
  };

  const handleRagSearch = async (e: React.FormEvent) => {
    e.preventDefault();
    setError(null);
    try {
      const res = await apiFetch<{ results: RetrievedPassage[] }>('/api/v1/knowledge/search', {
        method: 'POST',
        body: JSON.stringify({ query: ragQuery, domain: ragDomain, topK: 6 }),
      });
      setRagResults(res.results);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'RAG search failed.');
    }
  };

  const handleAddChunk = async (e: React.FormEvent) => {
    e.preventDefault();
    setError(null);
    try {
      await apiFetch('/api/knowledge', {
        method: 'POST',
        body: JSON.stringify({
          docTitle: newChunkTitle,
          sourceRef: newChunkRef,
          domain: newChunkDomain,
          language: 'en',
          version: 'v1.0',
          text: newChunkText,
        }),
      });
      setNewChunkTitle('');
      setNewChunkRef('');
      setNewChunkText('');
      const res = await apiFetch<{ results: RetrievedPassage[] }>('/api/v1/knowledge/search', {
        method: 'POST',
        body: JSON.stringify({ query: ragQuery || newChunkTitle, domain: 'all', topK: 6 }),
      });
      setRagResults(res.results);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to index knowledge chunk.');
    }
  };

  const runLiveEngine = async (url: string, body: unknown, setter: (v: any) => void) => {
    setBusy(true);
    setError(null);
    try {
      const res = await apiFetch(url, { method: 'POST', body: JSON.stringify(body) });
      setter(res);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Engine execution failed.');
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="space-y-6">
      <div className="flex flex-col sm:flex-row sm:items-end justify-between gap-3">
        <div>
          <h2 className="text-lg font-semibold text-[#E6ECF5]">Medical AI Engine Factory</h2>
          <p className="text-xs text-[#8A99B0] mt-0.5">
            Assists healthcare professionals — never autonomously diagnoses or prescribes medicines.
          </p>
        </div>
        <div className="text-[11px] font-mono text-[#6F8099]">
          Deterministic rules: DRUG & RAG · Live inference: LM / DOC / HISTORY / CLINICAL
        </div>
      </div>

      {/* Engine selector tabs */}
      <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-6 gap-2">
        {ENGINE_TABS.map((t) => (
          <button
            key={t.id}
            type="button"
            onClick={() => {
              setActive(t.id);
              setError(null);
            }}
            className={`text-left p-3 rounded-md border transition-colors cursor-pointer ${
              active === t.id
                ? 'bg-[#172536] border-[#06B6D4] text-[#E6ECF5]'
                : 'bg-[#141923] border-[#1F2837] text-[#9AA8BE] hover:text-white hover:border-[#2C394E]'
            }`}
          >
            <div className="text-xs font-mono font-semibold">{t.label}</div>
            <div className="mt-1 text-[10px] leading-snug text-[#7D8DA6] line-clamp-2">{t.desc}</div>
          </button>
        ))}
      </div>

      {error && <ErrorBanner message={error} onDismiss={() => setError(null)} />}

      {/* 1. MEDICO-DRUG */}
      {active === 'MEDICO-DRUG' && (
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
          <Panel className="lg:col-span-5">
            <PanelHeader title="Medication & Allergy Safety Check" subtitle="Deterministic lookup against curated NFI / API / herb-drug rules." />
            <form onSubmit={handleDrugCheck} className="p-5 space-y-4">
              <div>
                <FieldLabel htmlFor="drug-meds">Medications / Supplements (comma-separated)</FieldLabel>
                <textarea
                  id="drug-meds"
                  rows={4}
                  value={medsInput}
                  onChange={(e) => setMedsInput(e.target.value)}
                  className={inputClass}
                />
              </div>
              <div>
                <FieldLabel htmlFor="drug-allergies">Documented Allergies</FieldLabel>
                <input
                  id="drug-allergies"
                  value={allergyInput}
                  onChange={(e) => setAllergyInput(e.target.value)}
                  placeholder="Penicillin, NSAID..."
                  className={inputClass}
                />
              </div>
              <PrimaryButton type="submit" className="w-full">
                Run Deterministic Check
              </PrimaryButton>
              <p className="text-[11px] text-[#7D8DA6] leading-relaxed">
                Supports Indian brand mapping (Crocin / Dolo-650 → paracetamol; Combiflam → ibuprofen + paracetamol; Glycomet → metformin) and Ayurvedic herb-drug checks.
              </p>
            </form>
          </Panel>

          <Panel className="lg:col-span-7">
            <PanelHeader
              title={`Safety Findings (${drugResult?.alerts.length ?? 0} alerts)`}
              subtitle={drugResult?.deterministicNotice}
            />
            <div className="p-5 space-y-4">
              {drugResult && drugResult.alerts.length > 0 && (
                <div className="space-y-3">
                  {drugResult.alerts.map((al, idx) => (
                    <div
                      key={idx}
                      className={`p-3.5 rounded-md border space-y-1.5 ${
                        al.severity === 'critical'
                          ? 'bg-[#231216] border-[#612530]'
                          : al.severity === 'major'
                            ? 'bg-[#241D11] border-[#5E481F]'
                            : 'bg-[#121D2B] border-[#263C57]'
                      }`}
                    >
                      <div className="flex flex-wrap items-center justify-between gap-2">
                        <span className="text-xs font-semibold text-[#F1F5F9]">{al.title}</span>
                        <StatusLabel
                          tone={al.severity === 'critical' ? 'error' : al.severity === 'major' ? 'warning' : 'info'}
                          label={`${al.severity} · ${al.type.replace(/_/g, ' ')}`}
                        />
                      </div>
                      <p className="text-xs text-[#CBD5E1] leading-relaxed">{al.details}</p>
                      <div className="text-[11px] font-mono text-[#8A99B0]">Source: {al.sourceRef}</div>
                    </div>
                  ))}
                </div>
              )}

              {drugResult && (
                <div className="pt-3 border-t border-[#1F2837] space-y-2">
                  <div className="text-xs font-semibold text-[#CBD5E1]">
                    Identified Ingredients ({drugResult.identifiedDrugs.length})
                  </div>
                  <div className="divide-y divide-[#1F2837] text-xs">
                    {drugResult.identifiedDrugs.map((d, i) => (
                      <div key={i} className="py-2 flex flex-wrap items-center justify-between gap-2">
                        <span className="text-[#E6ECF5]">
                          {d.inputTerm} → <strong className="font-mono text-[#22D3EE]">{d.generic}</strong>
                        </span>
                        <MetaRow items={[d.domain, d.drugClass]} />
                      </div>
                    ))}
                  </div>
                  {drugResult.unrecognizedTerms.length > 0 && (
                    <div className="text-xs text-[#FBBF24] pt-2">
                      Not in local subset: {drugResult.unrecognizedTerms.join(', ')} (verify in full pharmacopoeia)
                    </div>
                  )}
                </div>
              )}
            </div>
          </Panel>
        </div>
      )}

      {/* 2. MEDICO-RAG */}
      {active === 'MEDICO-RAG' && (
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
          <Panel className="lg:col-span-7">
            <PanelHeader title="Hybrid BM25 Knowledge Retrieval" subtitle="Modern Medicine and Ayurveda collections are strictly filter-separated." />
            <div className="p-5 space-y-4">
              <form onSubmit={handleRagSearch} className="flex flex-col sm:flex-row gap-2.5">
                <input value={ragQuery} onChange={(e) => setRagQuery(e.target.value)} className={inputClass} placeholder="Search indexed references..." />
                <select value={ragDomain} onChange={(e) => setRagDomain(e.target.value as typeof ragDomain)} className={`${selectClass} sm:w-44`}>
                  <option value="all">All Domains</option>
                  <option value="modern_medicine">Modern Medicine Only</option>
                  <option value="ayurveda">Ayurveda Only</option>
                </select>
                <PrimaryButton type="submit">
                  <Search className="w-3.5 h-3.5" aria-hidden="true" />
                  Search
                </PrimaryButton>
              </form>

              <div className="divide-y divide-[#1F2837]">
                {ragResults.length === 0 ? (
                  <p className="py-6 text-xs text-[#7D8DA6]">Click Search to retrieve ranked passages with versioned source references.</p>
                ) : (
                  ragResults.map((r) => (
                    <div key={r.chunk.id} className="py-3.5 space-y-1.5">
                      <div className="flex flex-wrap items-center justify-between gap-2">
                        <span className="text-xs font-semibold text-[#E6ECF5]">{r.chunk.docTitle}</span>
                        <MetaRow items={[r.chunk.domain, r.chunk.language.toUpperCase(), r.chunk.version, `score ${r.score}`]} />
                      </div>
                      <p className="text-xs text-[#A8B7CC] leading-relaxed">{r.chunk.text}</p>
                      <div className="text-[11px] font-mono text-[#22D3EE]">Ref: {r.chunk.sourceRef}</div>
                    </div>
                  ))
                )}
              </div>
            </div>
          </Panel>

          <Panel className="lg:col-span-5">
            <PanelHeader title="Index New Reference Chunk" subtitle="Adds directly to the persistent MEDICO-RAG store." />
            <form onSubmit={handleAddChunk} className="p-5 space-y-3.5">
              <div>
                <FieldLabel htmlFor="rag-title">Document Title</FieldLabel>
                <input id="rag-title" required value={newChunkTitle} onChange={(e) => setNewChunkTitle(e.target.value)} className={inputClass} />
              </div>
              <div className="grid grid-cols-2 gap-3">
                <div>
                  <FieldLabel htmlFor="rag-ref">Source Reference</FieldLabel>
                  <input id="rag-ref" required value={newChunkRef} onChange={(e) => setNewChunkRef(e.target.value)} placeholder="ICMR / API / PubMed" className={inputClass} />
                </div>
                <div>
                  <FieldLabel htmlFor="rag-dom">Domain</FieldLabel>
                  <select id="rag-dom" value={newChunkDomain} onChange={(e) => setNewChunkDomain(e.target.value as typeof newChunkDomain)} className={selectClass}>
                    <option value="modern_medicine">Modern Medicine</option>
                    <option value="ayurveda">Ayurveda</option>
                  </select>
                </div>
              </div>
              <div>
                <FieldLabel htmlFor="rag-text">Passage Text</FieldLabel>
                <textarea id="rag-text" required minLength={20} rows={5} value={newChunkText} onChange={(e) => setNewChunkText(e.target.value)} className={inputClass} />
              </div>
              <PrimaryButton type="submit" className="w-full">
                <Plus className="w-3.5 h-3.5" aria-hidden="true" />
                Add to Retrieval Index
              </PrimaryButton>
            </form>
          </Panel>
        </div>
      )}

      {/* 3. MEDICO-LM */}
      {active === 'MEDICO-LM' && (
        <Panel>
          <PanelHeader title="MEDICO-LM (Grounded Research Inference)" subtitle="Uses retrieved local references + server-side Gemini Interactions API." />
          <div className="p-5 space-y-4">
            <div className="grid grid-cols-1 sm:grid-cols-4 gap-3">
              <div className="sm:col-span-3">
                <FieldLabel htmlFor="lm-q">Clinical Reference or Education Query</FieldLabel>
                <input id="lm-q" value={lmPrompt} onChange={(e) => setLmPrompt(e.target.value)} className={inputClass} />
              </div>
              <div>
                <FieldLabel htmlFor="lm-lang">Response Language</FieldLabel>
                <select id="lm-lang" value={lmLang} onChange={(e) => setLmLang(e.target.value as typeof lmLang)} className={selectClass}>
                  <option value="en">English</option>
                  <option value="hi">Hindi (Devanagari)</option>
                  <option value="bilingual">Bilingual (EN + HI)</option>
                </select>
              </div>
            </div>
            <PrimaryButton
              disabled={busy}
              onClick={() => runLiveEngine('/api/v1/medical-chat', { prompt: lmPrompt, language: lmLang, domain: 'all' }, setLmOut)}
            >
              <Play className="w-3.5 h-3.5" aria-hidden="true" />
              {busy ? 'Generating...' : 'Run Grounded Query'}
            </PrimaryButton>
            {lmOut && (
              <div className="p-4 rounded bg-[#0E131B] border border-[#243043] space-y-3">
                <MetaRow items={[lmOut.modelUsed, `${lmOut.latencyMs}ms`, `${lmOut.sources.length} RAG refs`]} />
                <pre className="text-xs text-[#E6ECF5] whitespace-pre-wrap font-sans leading-relaxed">{lmOut.text}</pre>
                {lmOut.sources.length > 0 && (
                  <div className="pt-2 border-t border-[#1F2837] text-[11px] font-mono text-[#22D3EE]">
                    Grounded in: {lmOut.sources.map((s) => `${s.sourceRef} [${s.domain}]`).join(' · ')}
                  </div>
                )}
              </div>
            )}
          </div>
        </Panel>
      )}

      {/* 4. MEDICO-DOC */}
      {active === 'MEDICO-DOC' && (
        <Panel>
          <PanelHeader title="MEDICO-DOC (Structured Extraction)" subtitle="Extracts observations, units, reference flags, medications, and exact source snippets." />
          <div className="p-5 space-y-4">
            <textarea rows={6} value={docInput} onChange={(e) => setDocInput(e.target.value)} className={`${inputClass} font-mono text-[11px]`} />
            <PrimaryButton disabled={busy} onClick={() => runLiveEngine('/api/v1/document/analyze', { documentText: docInput }, setDocOut)}>
              <Play className="w-3.5 h-3.5" aria-hidden="true" />
              {busy ? 'Extracting...' : 'Parse Document'}
            </PrimaryButton>
            {docOut !== null && (
              <pre className="p-4 rounded bg-[#0E131B] border border-[#1F2837] font-mono text-[11px] text-[#B8C4D6] overflow-x-auto">
                {JSON.stringify(docOut, null, 2)}
              </pre>
            )}
          </div>
        </Panel>
      )}

      {/* 5. MEDICO-HISTORY */}
      {active === 'MEDICO-HISTORY' && (
        <Panel>
          <PanelHeader title="MEDICO-HISTORY (Structured Clinical Intake)" subtitle="Converts patient narrative into structured history + missing fields + red-flag prompts." />
          <div className="p-5 space-y-4">
            <textarea rows={5} value={histInput} onChange={(e) => setHistInput(e.target.value)} className={inputClass} />
            <PrimaryButton disabled={busy} onClick={() => runLiveEngine('/api/v1/history/generate', { patientNarrative: histInput, language: 'en' }, setHistOut)}>
              <Play className="w-3.5 h-3.5" aria-hidden="true" />
              {busy ? 'Structuring...' : 'Generate Structured History'}
            </PrimaryButton>
            {histOut !== null && (
              <pre className="p-4 rounded bg-[#0E131B] border border-[#1F2837] font-mono text-[11px] text-[#B8C4D6] overflow-x-auto">
                {JSON.stringify(histOut, null, 2)}
              </pre>
            )}
          </div>
        </Panel>
      )}

      {/* 6. MEDICO-CLINICAL */}
      {active === 'MEDICO-CLINICAL' && (
        <Panel>
          <PanelHeader title="MEDICO-CLINICAL (Decision-Support Summary)" subtitle="Combines deterministic drug checks + RAG references + missing-information audit." />
          <div className="p-5 space-y-4">
            <textarea rows={5} value={clinInput} onChange={(e) => setClinInput(e.target.value)} className={inputClass} />
            <PrimaryButton
              disabled={busy}
              onClick={() =>
                runLiveEngine(
                  '/api/v1/clinical/summary',
                  { clinicalContext: clinInput, medications: ['Warfarin 5mg', 'Ibuprofen 400mg', 'Ashwagandha'], allergies: [] },
                  setClinOut
                )
              }
            >
              <Play className="w-3.5 h-3.5" aria-hidden="true" />
              {busy ? 'Synthesizing...' : 'Generate Doctor-Ready Summary'}
            </PrimaryButton>
            {clinOut !== null && (
              <pre className="p-4 rounded bg-[#0E131B] border border-[#1F2837] font-mono text-[11px] text-[#B8C4D6] overflow-x-auto">
                {JSON.stringify(clinOut, null, 2)}
              </pre>
            )}
          </div>
        </Panel>
      )}
    </div>
  );
}

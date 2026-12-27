import React, { useState } from 'react';
import { Play } from 'lucide-react';
import { apiFetch } from '../../lib/apiClient';
import { runDeterministicDrugCheck, type DrugCheckResult } from '../../lib/drugSafety';
import type { RetrievedPassage } from '../../lib/ragEngine';
import { ErrorBanner, FieldLabel, inputClass, MetaRow, Panel, PanelHeader, PrimaryButton, StatusLabel } from '../common/UI';

const SYNTHETIC_CASES = [
  {
    id: 'case-anticoag',
    label: 'Synthetic Case 1: Anticoagulant + Herb-Drug',
    text: 'Date: 2026-12-12 | Age: 61 | Sex: M\nHistory: Atrial fibrillation on Warfarin 5mg OD, Hypertension on Telmisartan 40mg OD.\nSelf-medication: Ibuprofen 400mg for knee pain, Ashwagandha churna nightly.\nLabs: INR 3.8 (High, target 2.0-3.0), Creatinine 1.3 mg/dL, BP 146/90 mmHg.\nAllergies: Penicillin.',
    medications: ['Warfarin 5mg', 'Telmisartan 40mg', 'Ibuprofen 400mg', 'Ashwagandha churna'],
    allergies: ['Penicillin'],
  },
  {
    id: 'case-fever-hi',
    label: 'Synthetic Case 2: Bilingual Acute Fever (EN/HI)',
    text: 'दिनांक: 2026-12-18 | 36 वर्ष\nशिकायत: 3 दिन से तेज बुखार और शरीर में दर्द (3 days high fever and myalgia).\nदवाइयां: Dolo 650 mg, Crocin 500 mg, Combiflam.\nLabs: Hemoglobin 12.9 g/dL, Platelets pending (डेंगू क्षेत्र में निवास). Allergies: None documented.',
    medications: ['Dolo 650 mg', 'Crocin 500 mg', 'Combiflam'],
    allergies: [],
  },
];

interface SimOutput {
  drugCheck: DrugCheckResult;
  ragPassages: RetrievedPassage[];
  liveSummary?: unknown;
  liveError?: string;
}

export function WorkflowSimulator() {
  const [recordText, setRecordText] = useState(SYNTHETIC_CASES[0].text);
  const [meds, setMeds] = useState(SYNTHETIC_CASES[0].medications.join(', '));
  const [allergies, setAllergies] = useState(SYNTHETIC_CASES[0].allergies.join(', '));
  const [busy, setBusy] = useState(false);
  const [output, setOutput] = useState<SimOutput | null>(null);
  const [error, setError] = useState<string | null>(null);

  const loadCase = (c: (typeof SYNTHETIC_CASES)[number]) => {
    setRecordText(c.text);
    setMeds(c.medications.join(', '));
    setAllergies(c.allergies.join(', '));
    setOutput(null);
    setError(null);
  };

  const runSimulation = async () => {
    setBusy(true);
    setError(null);
    try {
      const medList = meds.split(',').map((s) => s.trim()).filter(Boolean);
      const allergyList = allergies.split(',').map((s) => s.trim()).filter(Boolean);

      // Deterministic steps run instantaneously regardless of external LLM availability
      const drugCheck = runDeterministicDrugCheck(medList, allergyList);
      const ragRes = await apiFetch<{ results: RetrievedPassage[] }>('/api/v1/knowledge/search', {
        method: 'POST',
        body: JSON.stringify({ query: `${recordText} ${meds}`, domain: 'all', topK: 4 }),
      });

      let liveSummary: unknown = undefined;
      let liveError: string | undefined = undefined;
      try {
        const clin = await apiFetch('/api/v1/clinical/summary', {
          method: 'POST',
          body: JSON.stringify({ clinicalContext: recordText, medications: medList, allergies: allergyList }),
        });
        liveSummary = clin;
      } catch (llmErr) {
        liveError = llmErr instanceof Error ? llmErr.message : 'Live clinical synthesis unavailable.';
      }

      setOutput({
        drugCheck,
        ragPassages: ragRes.results,
        liveSummary,
        liveError,
      });
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Workflow execution failed.');
    } finally {
      setBusy(false);
    }
  };

  const parsedLines = recordText.split('\n').filter((l) => l.trim().length > 0);

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h2 className="text-lg font-semibold text-[#E6ECF5]">MEDICO Patient Workflow Simulator</h2>
          <p className="text-xs text-[#8A99B0] mt-0.5">
            Controlled synthetic test environment validating end-to-end record parsing, timeline, RAG grounding, drug safety, and clinician summary generation.
          </p>
        </div>
        <div className="flex flex-wrap gap-2">
          {SYNTHETIC_CASES.map((c) => (
            <button
              key={c.id}
              type="button"
              onClick={() => loadCase(c)}
              className="px-3 py-1.5 rounded-md text-xs bg-[#141923] border border-[#253042] text-[#CBD5E1] hover:border-[#06B6D4] cursor-pointer"
            >
              {c.label}
            </button>
          ))}
        </div>
      </div>

      {error && <ErrorBanner message={error} onDismiss={() => setError(null)} />}

      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
        <Panel className="lg:col-span-5">
          <PanelHeader title="Synthetic Record Input" subtitle="Never paste identifiable real patient PHI." />
          <div className="p-5 space-y-4">
            <div>
              <FieldLabel htmlFor="sim-text">Clinical Note / Lab Excerpt</FieldLabel>
              <textarea id="sim-text" rows={8} value={recordText} onChange={(e) => setRecordText(e.target.value)} className={`${inputClass} font-mono text-[11px] leading-relaxed`} />
            </div>
            <div>
              <FieldLabel htmlFor="sim-meds">Extracted Medications</FieldLabel>
              <input id="sim-meds" value={meds} onChange={(e) => setMeds(e.target.value)} className={inputClass} />
            </div>
            <div>
              <FieldLabel htmlFor="sim-all">Documented Allergies</FieldLabel>
              <input id="sim-all" value={allergies} onChange={(e) => setAllergies(e.target.value)} className={inputClass} />
            </div>
            <PrimaryButton onClick={runSimulation} disabled={busy} className="w-full">
              <Play className="w-3.5 h-3.5" aria-hidden="true" />
              {busy ? 'Running 10-Step Pipeline...' : 'Run End-to-End Workflow'}
            </PrimaryButton>
          </div>
        </Panel>

        <Panel className="lg:col-span-7">
          <PanelHeader title="Pipeline Trace & Safety Audit" subtitle="Distinguishes deterministic checks from live LLM synthesis." />
          <div className="p-5 space-y-5 text-xs">
            {/* Step 1-4 deterministic timeline */}
            <div className="space-y-2">
              <div className="flex items-center justify-between">
                <span className="font-semibold text-[#E6ECF5]">1. Parsed Record Lines & Timeline</span>
                <StatusLabel tone="nominal" label={`${parsedLines.length} lines extracted`} />
              </div>
              <div className="p-3 rounded bg-[#0E131B] border border-[#1F2837] font-mono text-[11px] text-[#9AA8BE] space-y-1">
                {parsedLines.map((line, i) => (
                  <div key={i}>
                    <span className="text-[#4F6078] mr-2">{String(i + 1).padStart(2, '0')}</span>
                    {line}
                  </div>
                ))}
              </div>
            </div>

            {output && (
              <>
                <div className="space-y-2 pt-3 border-t border-[#1F2837]">
                  <div className="flex items-center justify-between">
                    <span className="font-semibold text-[#E6ECF5]">2. MEDICO-DRUG Safety Check</span>
                    <StatusLabel
                      tone={output.drugCheck.alerts.length > 0 ? 'warning' : 'nominal'}
                      label={`${output.drugCheck.alerts.length} alerts`}
                    />
                  </div>
                  {output.drugCheck.alerts.map((a, idx) => (
                    <div key={idx} className="p-3 rounded bg-[#211A11] border border-[#59421D] text-[#FDE68A] space-y-0.5">
                      <div className="font-semibold">{a.title} ({a.severity})</div>
                      <div className="text-[11px] text-[#E5D2B5]">{a.details}</div>
                      <div className="text-[10px] font-mono text-[#BFA57C]">{a.sourceRef}</div>
                    </div>
                  ))}
                </div>

                <div className="space-y-2 pt-3 border-t border-[#1F2837]">
                  <span className="font-semibold text-[#E6ECF5]">3. MEDICO-RAG Grounded Sources</span>
                  {output.ragPassages.length === 0 ? (
                    <p className="text-[#7D8DA6]">No indexed knowledge matched.</p>
                  ) : (
                    <div className="space-y-1.5">
                      {output.ragPassages.map((p) => (
                        <div key={p.chunk.id} className="p-2.5 rounded bg-[#0E131B] border border-[#1F2837]">
                          <div className="font-medium text-[#CBD5E1]">{p.chunk.docTitle}</div>
                          <MetaRow items={[p.chunk.domain, p.chunk.sourceRef, `score ${p.score}`]} />
                        </div>
                      ))}
                    </div>
                  )}
                </div>

                <div className="space-y-2 pt-3 border-t border-[#1F2837]">
                  <span className="font-semibold text-[#E6ECF5]">4. Patient Explanation & Doctor-Ready Summary</span>
                  {output.liveError ? (
                    <ErrorBanner message={output.liveError} />
                  ) : (
                    <pre className="p-3 rounded bg-[#0E131B] border border-[#1F2837] font-mono text-[11px] text-[#B8C4D6] overflow-x-auto max-h-80">
                      {JSON.stringify(output.liveSummary, null, 2)}
                    </pre>
                  )}
                </div>
              </>
            )}
          </div>
        </Panel>
      </div>
    </div>
  );
}

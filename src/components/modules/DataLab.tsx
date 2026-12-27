import React, { useState } from 'react';
import { Download, Search, Trash2, Upload } from 'lucide-react';
import type { DatasetCategory, DatasetFormat, MedicalDataset, TokenizerSummary } from '../../types/foundry';
import { apiFetch } from '../../lib/apiClient';
import {
  DangerButton,
  EmptyState,
  ErrorBanner,
  FieldLabel,
  inputClass,
  MetaRow,
  Panel,
  PanelHeader,
  PrimaryButton,
  SecondaryButton,
  selectClass,
  StatusLabel,
} from '../common/UI';
import { LanguageDistributionBars } from '../charts/ScientificCharts';

const SAMPLE_JSONL = `{"instruction":"Explain elevated fasting blood sugar","input":"FBG: 138 mg/dL","output":"Value exceeds normal fasting range (<100 mg/dL). Clinician evaluation and repeat HbA1c recommended. [Source: ICMR T2DM]"}
{"instruction":"मधुमेह जांच की जानकारी दें","input":"HbA1c: 6.9%","output":"HbA1c 6.9% पिछले 3 महीनों के औसत रक्त शर्करा स्तर को उच्च दर्शाता है। चिकित्सक से परामर्श आवश्यक है।"}
{"instruction":"Explain elevated fasting blood sugar","input":"FBG: 138 mg/dL","output":"Value exceeds normal fasting range (<100 mg/dL). Clinician evaluation and repeat HbA1c recommended. [Source: ICMR T2DM]"}
{"instruction":"Explain BP reading","input":"BP: 120/78 mmHg","output":"Seated reading is within normal adult reference limits. [Source: MoHFW HTN STG]"}
{"instruction":"દરદી માટે HbA1c સમજાવો","input":"HbA1c: 6.2%","output":"આ પ્રી-ડાયાબિટીસ રેન્જ દર્શાવે છે. ડોક્ટરની સલાહ લો."}`;

export function DataLab({
  datasets,
  tokenizers,
  onRefresh,
}: {
  datasets: Omit<MedicalDataset, 'records' | 'splits'>[];
  tokenizers: TokenizerSummary[];
  onRefresh: () => Promise<void>;
}) {
  const [tab, setTab] = useState<'catalog' | 'ingest' | 'connectors'>('catalog');
  const [selectedId, setSelectedId] = useState<string | null>(datasets[0]?.id ?? null);
  const [detail, setDetail] = useState<MedicalDataset | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);
  const [statsTokenizerId, setStatsTokenizerId] = useState(tokenizers[0]?.id ?? '');
  const [tokenStats, setTokenStats] = useState<{
    ready: boolean;
    errors: string[];
    warnings: string[];
    trainTokens: { rowCount: number; totalTokens: number; unknownRatePct: number; maxTokens: number };
    valTokens: { rowCount: number; totalTokens: number; unknownRatePct: number };
    validationAvailable: boolean;
  } | null>(null);

  // Ingestion form state
  const [name, setName] = useState('');
  const [category, setCategory] = useState<DatasetCategory>('medical_qa');
  const [format, setFormat] = useState<DatasetFormat>('jsonl');
  const [source, setSource] = useState('Open Guideline Excerpts');
  const [provenance, setProvenance] = useState('Curated synthetic / licensed open reference');
  const [license, setLicense] = useState('CC-BY-4.0 / Synthetic');
  const [domain, setDomain] = useState<MedicalDataset['domain']>('bilingual_general');
  const [containsPatientData, setContainsPatientData] = useState(false);
  const [consentVerified, setConsentVerified] = useState(false);
  const [deidentified, setDeidentified] = useState(false);
  const [legalReviewApproved, setLegalReviewApproved] = useState(false);
  const [rawContent, setRawContent] = useState(SAMPLE_JSONL);
  const [seed, setSeed] = useState(42);

  // Live PubMed connector
  const [pubmedQuery, setPubmedQuery] = useState('India diabetes HbA1c guidelines');
  const [pubmedResults, setPubmedResults] = useState<
    Array<{ pmid: string; title: string; journal: string; pubDate: string; authors: string[]; url: string }>
  >([]);

  const loadDetail = async (id: string) => {
    setSelectedId(id);
    setTokenStats(null);
    setError(null);
    try {
      const ds = await apiFetch<MedicalDataset>(`/api/datasets/${id}`);
      setDetail(ds);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to load dataset detail.');
    }
  };

  const handleCheckTokenStats = async (datasetId: string) => {
    const tokId = statsTokenizerId || tokenizers[0]?.id;
    if (!tokId) return;
    setError(null);
    try {
      const res = await apiFetch<NonNullable<typeof tokenStats>>(`/api/datasets/${datasetId}/stats`, {
        method: 'POST',
        body: JSON.stringify({ tokenizerId: tokId, contextLength: 256, minTrainTokens: 16 }),
      });
      setTokenStats(res);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to estimate dataset token counts.');
    }
  };

  const handleFileUpload = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    const reader = new FileReader();
    reader.onload = () => {
      if (typeof reader.result === 'string') {
        setRawContent(reader.result.slice(0, 180_000));
        if (!name) setName(file.name.replace(/\.[^.]+$/, ''));
      }
    };
    reader.readAsText(file);
  };

  const handleIngest = async (e: React.FormEvent) => {
    e.preventDefault();
    setBusy(true);
    setError(null);
    setNotice(null);
    try {
      const created = await apiFetch<MedicalDataset>('/api/datasets', {
        method: 'POST',
        body: JSON.stringify({
          name: name.trim(),
          category,
          format,
          source,
          provenance,
          license,
          domain,
          containsPatientData,
          consentVerified,
          deidentified,
          legalReviewApproved,
          rawContent,
          seed,
          trainRatio: 0.7,
          valRatio: 0.15,
        }),
      });
      await onRefresh();
      setDetail(created);
      setSelectedId(created.id);
      setTab('catalog');
      setNotice(
        `Ingested "${created.name}": ${created.qualityReport.cleanedRows} clean rows, ${created.qualityReport.duplicatesRemoved} duplicates removed, ${created.qualityReport.leakageCount} split leakage.`
      );
      setName('');
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Dataset ingestion failed.');
    } finally {
      setBusy(false);
    }
  };

  const handleDelete = async (id: string) => {
    setError(null);
    try {
      await apiFetch(`/api/datasets/${id}`, { method: 'DELETE' });
      await onRefresh();
      setDetail(null);
      setSelectedId(null);
      setNotice('Dataset deleted.');
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to delete dataset.');
    }
  };

  const handlePubmedSearch = async (e: React.FormEvent) => {
    e.preventDefault();
    setBusy(true);
    setError(null);
    try {
      const res = await apiFetch<{ articles: typeof pubmedResults }>(
        `/api/connectors/pubmed?q=${encodeURIComponent(pubmedQuery)}&limit=6`
      );
      setPubmedResults(res.articles);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'PubMed metadata search failed.');
    } finally {
      setBusy(false);
    }
  };

  const activeMeta = detail ?? datasets.find((d) => d.id === selectedId) ?? datasets[0];

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap lg:flex-nowrap items-start lg:items-center justify-between gap-4">
        <div className="min-w-0">
          <h2 className="text-lg font-semibold text-[#E6ECF5]">Medical Data Lab</h2>
          <p className="text-xs text-[#8A99B0] mt-0.5 max-w-xl">
            Ingest, clean, deduplicate, scan for PHI, track licenses, and build leakage-free train/val/test splits.
          </p>
        </div>
        <div className="flex items-center gap-1 p-1 bg-[#141923] border border-[#1F2837] rounded-md shrink-0">
          {([
            ['catalog', `Datasets (${datasets.length})`],
            ['ingest', 'Ingest & Process'],
            ['connectors', 'Source Connectors'],
          ] as const).map(([key, label]) => (
            <button
              key={key}
              type="button"
              onClick={() => setTab(key)}
              className={`px-3 py-1.5 rounded text-xs font-medium whitespace-nowrap transition-colors cursor-pointer ${
                tab === key ? 'bg-[#1E2A3C] text-[#E6ECF5]' : 'text-[#8A99B0] hover:text-white'
              }`}
            >
              {label}
            </button>
          ))}
        </div>
      </div>

      {error && <ErrorBanner message={error} onDismiss={() => setError(null)} />}
      {notice && (
        <div className="px-4 py-2.5 rounded-md bg-[#0E241E] border border-[#1D4E3F] text-xs text-[#6EE7B7]">
          {notice}
        </div>
      )}

      {tab === 'catalog' && (
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
          <Panel className="lg:col-span-4">
            <PanelHeader title="Versioned Collections" subtitle="Select a dataset to inspect quality & splits." />
            <div className="divide-y divide-[#1F2837]">
              {datasets.length === 0 ? (
                <EmptyState title="No datasets" description="Ingest a JSONL, CSV, or text corpus to begin." />
              ) : (
                datasets.map((ds) => {
                  const active = activeMeta?.id === ds.id;
                  return (
                    <button
                      key={ds.id}
                      type="button"
                      onClick={() => loadDetail(ds.id)}
                      className={`w-full text-left px-4 py-3.5 transition-colors cursor-pointer ${
                        active ? 'bg-[#182435]' : 'hover:bg-[#171E2B]'
                      }`}
                    >
                      <div className="text-xs font-semibold text-[#E6ECF5]">{ds.name}</div>
                      <div className="mt-1">
                        <MetaRow
                          items={[
                            ds.format.toUpperCase(),
                            `${ds.qualityReport.cleanedRows} rows`,
                            `v${ds.currentVersion}`,
                          ]}
                        />
                      </div>
                      <div className="mt-1.5 flex items-center gap-2">
                        <StatusLabel
                          tone={ds.containsPatientData && !ds.consentVerified ? 'error' : 'nominal'}
                          label={ds.containsPatientData ? 'Patient data' : 'No patient PHI'}
                        />
                      </div>
                    </button>
                  );
                })
              )}
            </div>
          </Panel>

          <Panel className="lg:col-span-8">
            {!activeMeta ? (
              <EmptyState title="Select a dataset" description="Click any collection on the left to view metrics." />
            ) : (
              <>
                <PanelHeader
                  title={activeMeta.name}
                  subtitle={`${activeMeta.source} · License: ${activeMeta.license}`}
                  action={
                    <div className="flex items-center gap-2 shrink-0 flex-nowrap">
                      <a
                        href={`/api/datasets/${activeMeta.id}/export?split=train&format=jsonl`}
                        className="inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-md text-xs font-medium bg-[#19202D] border border-[#283447] text-[#D7E0EE] hover:bg-[#20293A] whitespace-nowrap"
                      >
                        <Download className="w-3.5 h-3.5" aria-hidden="true" />
                        Train
                      </a>
                      <a
                        href={`/api/datasets/${activeMeta.id}/export?split=val&format=jsonl`}
                        className="inline-flex items-center gap-1 px-2.5 py-1.5 rounded-md text-xs font-medium bg-[#19202D] border border-[#283447] text-[#9AA8BE] hover:text-white whitespace-nowrap"
                      >
                        Val
                      </a>
                      <DangerButton onClick={() => handleDelete(activeMeta.id)}>
                        <Trash2 className="w-3.5 h-3.5" aria-hidden="true" />
                        Delete
                      </DangerButton>
                    </div>
                  }
                />
                <div className="p-5 space-y-6">
                  <div className="grid grid-cols-2 sm:grid-cols-4 gap-4 pb-4 border-b border-[#1F2837]">
                    <div>
                      <div className="text-[11px] text-[#8A99B0]">Cleaned Rows</div>
                      <div className="mt-1 text-lg font-mono tabular-nums text-[#E6ECF5]">
                        {activeMeta.qualityReport.cleanedRows}
                      </div>
                    </div>
                    <div>
                      <div className="text-[11px] text-[#8A99B0]">Dupes Removed</div>
                      <div className="mt-1 text-lg font-mono tabular-nums text-[#E6ECF5]">
                        {activeMeta.qualityReport.duplicatesRemoved}
                      </div>
                    </div>
                    <div>
                      <div className="text-[11px] text-[#8A99B0]">Leakage Count</div>
                      <div className="mt-1 text-lg font-mono tabular-nums text-[#34D399]">
                        {activeMeta.qualityReport.leakageCount}
                      </div>
                    </div>
                    <div>
                      <div className="text-[11px] text-[#8A99B0]">Avg Chars / Row</div>
                      <div className="mt-1 text-lg font-mono tabular-nums text-[#E6ECF5]">
                        {activeMeta.qualityReport.avgCharsPerRow}
                      </div>
                    </div>
                  </div>

                  <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
                    <div>
                      <h4 className="text-xs font-semibold text-[#CBD5E1] mb-3">Detected Script Distribution</h4>
                      <LanguageDistributionBars counts={activeMeta.qualityReport.languages} />
                    </div>
                    <div className="space-y-3">
                      <h4 className="text-xs font-semibold text-[#CBD5E1]">PHI / PII & Consent Gate</h4>
                      {activeMeta.qualityReport.phiFindings.length === 0 ? (
                        <StatusLabel tone="nominal" label="Zero regex PHI patterns detected" />
                      ) : (
                        <div className="space-y-1.5">
                          {activeMeta.qualityReport.phiFindings.map((f) => (
                            <div key={f.type} className="text-xs text-[#FBBF24]">
                              {f.type}: {f.count} match(es) ({f.sample})
                            </div>
                          ))}
                        </div>
                      )}
                      <div className="text-xs text-[#8A99B0] space-y-1 pt-2 border-t border-[#1F2837]">
                        <div>Domain: <span className="text-[#CBD5E1]">{activeMeta.domain}</span></div>
                        <div>Provenance: <span className="text-[#CBD5E1]">{activeMeta.provenance}</span></div>
                        <div>
                          Consent / De-ID / Legal:{' '}
                          <span className="font-mono text-[#CBD5E1]">
                            {activeMeta.consentVerified ? 'Y' : 'N'} / {activeMeta.deidentified ? 'Y' : 'N'} / {activeMeta.legalReviewApproved ? 'Y' : 'N'}
                          </span>
                        </div>
                      </div>
                    </div>
                  </div>

                  {/* Tokenizer-Backed Training Readiness */}
                  <div className="pt-4 border-t border-[#1F2837] space-y-3">
                    <div className="flex flex-wrap items-center justify-between gap-3">
                      <h4 className="text-xs font-semibold text-[#CBD5E1]">Tokenizer Stats & Training Readiness</h4>
                      <div className="flex items-center gap-2">
                        <select
                          aria-label="Tokenizer for token count check"
                          value={statsTokenizerId || tokenizers[0]?.id || ''}
                          onChange={(e) => setStatsTokenizerId(e.target.value)}
                          className={`${selectClass} py-1 text-xs max-w-[240px]`}
                        >
                          {tokenizers.map((t) => (
                            <option key={t.id} value={t.id}>
                              {t.name} ({t.vocabSize}v)
                            </option>
                          ))}
                        </select>
                        <SecondaryButton onClick={() => handleCheckTokenStats(activeMeta.id)} disabled={tokenizers.length === 0}>
                          Compute Tokens
                        </SecondaryButton>
                      </div>
                    </div>
                    {tokenStats && (
                      <div className="p-3.5 rounded bg-[#0E131B] border border-[#1F2837] space-y-2 text-xs">
                        <div className="flex flex-wrap items-center justify-between gap-2">
                          <StatusLabel
                            tone={tokenStats.ready ? 'nominal' : 'error'}
                            label={tokenStats.ready ? 'Ready for PyTorch training' : 'Blocked — insufficient data'}
                          />
                          <MetaRow
                            items={[
                              `train: ${tokenStats.trainTokens.totalTokens} tok (${tokenStats.trainTokens.unknownRatePct}% unk)`,
                              `val: ${tokenStats.valTokens.totalTokens} tok`,
                              tokenStats.validationAvailable ? 'val split OK' : 'val unavailable',
                            ]}
                          />
                        </div>
                        {tokenStats.errors.map((e) => (
                          <div key={e} className="text-[11px] text-[#FCA5A5]">• {e}</div>
                        ))}
                        {tokenStats.warnings.map((w) => (
                          <div key={w} className="text-[11px] text-[#FBBF24]">• {w}</div>
                        ))}
                      </div>
                    )}
                  </div>

                  {detail && detail.id === activeMeta.id && (
                    <div className="pt-4 border-t border-[#1F2837] space-y-2.5">
                      <div className="flex items-center justify-between">
                        <h4 className="text-xs font-semibold text-[#CBD5E1]">Record Preview (First 4)</h4>
                        <MetaRow
                          items={[
                            `train ${detail.splits.train.length}`,
                            `val ${detail.splits.val.length}`,
                            `test ${detail.splits.test.length}`,
                          ]}
                        />
                      </div>
                      <div className="space-y-2">
                        {detail.records.slice(0, 4).map((r, idx) => (
                          <pre
                            key={idx}
                            className="p-3 rounded bg-[#0E131B] border border-[#1F2837] font-mono text-[11px] text-[#B8C4D6] overflow-x-auto"
                          >
                            {JSON.stringify(r, null, 2)}
                          </pre>
                        ))}
                      </div>
                    </div>
                  )}
                </div>
              </>
            )}
          </Panel>
        </div>
      )}

      {tab === 'ingest' && (
        <Panel>
          <PanelHeader
            title="Ingest, Clean, Scan & Split Dataset"
            subtitle="Supports JSONL, JSON arrays, RFC-4180 CSV, and plain-text paragraphs."
            action={
              <label className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-md text-xs font-medium bg-[#19202D] border border-[#283447] text-[#D7E0EE] hover:bg-[#20293A] cursor-pointer whitespace-nowrap">
                <Upload className="w-3.5 h-3.5" aria-hidden="true" />
                Load File
                <input type="file" accept=".jsonl,.json,.csv,.txt,.md" onChange={handleFileUpload} className="sr-only" />
              </label>
            }
          />
          <form onSubmit={handleIngest} className="p-5 space-y-4">
            <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
              <div className="lg:col-span-2">
                <FieldLabel htmlFor="ds-name">Dataset Name</FieldLabel>
                <input
                  id="ds-name"
                  required
                  value={name}
                  onChange={(e) => setName(e.target.value)}
                  placeholder="MEDICO-QA-Hindi-Batch-02"
                  className={inputClass}
                />
              </div>
              <div>
                <FieldLabel htmlFor="ds-cat">Category</FieldLabel>
                <select id="ds-cat" value={category} onChange={(e) => setCategory(e.target.value as DatasetCategory)} className={selectClass}>
                  <option value="medical_qa">Medical QA</option>
                  <option value="medical_textbooks">Medical Textbooks / Ref</option>
                  <option value="biomedical_literature">Biomedical Literature</option>
                  <option value="clinical_cases">Clinical Cases</option>
                  <option value="medical_conversations">Medical Conversations</option>
                  <option value="medical_documents">Medical Documents</option>
                  <option value="drug_information">Drug Information</option>
                  <option value="terminology_coding">Terminology & Coding</option>
                  <option value="indian_healthcare">Indian Healthcare</option>
                  <option value="synthetic_ehr">Synthetic EHR (QA)</option>
                </select>
              </div>
              <div>
                <FieldLabel htmlFor="ds-domain">Knowledge Domain</FieldLabel>
                <select id="ds-domain" value={domain} onChange={(e) => setDomain(e.target.value as MedicalDataset['domain'])} className={selectClass}>
                  <option value="modern_medicine">Modern Medicine</option>
                  <option value="ayurveda">Ayurveda (Separate)</option>
                  <option value="bilingual_general">Bilingual General (EN/HI)</option>
                  <option value="operations">Operations / Testing</option>
                </select>
              </div>
            </div>

            <div className="grid grid-cols-1 sm:grid-cols-3 gap-4">
              <div>
                <FieldLabel htmlFor="ds-fmt">Format</FieldLabel>
                <select id="ds-fmt" value={format} onChange={(e) => setFormat(e.target.value as DatasetFormat)} className={selectClass}>
                  <option value="jsonl">JSONL (instruction/input/output)</option>
                  <option value="qa">Medical QA</option>
                  <option value="extraction">Structured Extraction</option>
                  <option value="conversational">Conversational</option>
                  <option value="retrieval">Retrieval Knowledge</option>
                </select>
              </div>
              <div>
                <FieldLabel htmlFor="ds-license">License</FieldLabel>
                <input id="ds-license" required value={license} onChange={(e) => setLicense(e.target.value)} className={inputClass} />
              </div>
              <div>
                <FieldLabel htmlFor="ds-seed">Split Seed</FieldLabel>
                <input
                  id="ds-seed"
                  type="number"
                  value={seed}
                  onChange={(e) => setSeed(Number(e.target.value) || 42)}
                  className={`${inputClass} font-mono tabular-nums`}
                />
              </div>
            </div>

            <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
              <div>
                <FieldLabel htmlFor="ds-source">Source</FieldLabel>
                <input id="ds-source" required value={source} onChange={(e) => setSource(e.target.value)} className={inputClass} />
              </div>
              <div>
                <FieldLabel htmlFor="ds-prov">Provenance Note</FieldLabel>
                <input id="ds-prov" required value={provenance} onChange={(e) => setProvenance(e.target.value)} className={inputClass} />
              </div>
            </div>

            <div className="flex flex-wrap gap-x-6 gap-y-2 py-2 border-y border-[#1F2837] text-xs text-[#CBD5E1]">
              <label className="inline-flex items-center gap-2 cursor-pointer">
                <input type="checkbox" checked={containsPatientData} onChange={(e) => setContainsPatientData(e.target.checked)} />
                Contains patient-derived data
              </label>
              <label className="inline-flex items-center gap-2 cursor-pointer">
                <input type="checkbox" checked={consentVerified} onChange={(e) => setConsentVerified(e.target.checked)} />
                Consent verified
              </label>
              <label className="inline-flex items-center gap-2 cursor-pointer">
                <input type="checkbox" checked={deidentified} onChange={(e) => setDeidentified(e.target.checked)} />
                De-identified
              </label>
              <label className="inline-flex items-center gap-2 cursor-pointer">
                <input type="checkbox" checked={legalReviewApproved} onChange={(e) => setLegalReviewApproved(e.target.checked)} />
                Legal review approved
              </label>
            </div>

            <div>
              <FieldLabel htmlFor="ds-raw">Dataset Payload (JSONL / CSV / Text)</FieldLabel>
              <textarea
                id="ds-raw"
                rows={8}
                required
                value={rawContent}
                onChange={(e) => setRawContent(e.target.value)}
                className={`${inputClass} font-mono text-[11px] leading-relaxed`}
              />
            </div>

            <div className="flex justify-end">
              <PrimaryButton type="submit" disabled={busy || !name.trim()}>
                {busy ? 'Processing...' : 'Clean, Scan PHI & Save Dataset'}
              </PrimaryButton>
            </div>
          </form>
        </Panel>
      )}

      {tab === 'connectors' && (
        <div className="space-y-6">
          <Panel>
            <PanelHeader
              title="Live PubMed E-Utilities Metadata Search"
              subtitle="Queries NCBI PubMed directly from the server for legally accessible biomedical citations."
            />
            <div className="p-5 space-y-4">
              <form onSubmit={handlePubmedSearch} className="flex flex-col sm:flex-row gap-3">
                <input
                  value={pubmedQuery}
                  onChange={(e) => setPubmedQuery(e.target.value)}
                  placeholder="Search PubMed biomedical literature..."
                  className={inputClass}
                />
                <PrimaryButton type="submit" disabled={busy}>
                  <Search className="w-3.5 h-3.5" aria-hidden="true" />
                  Search PubMed
                </PrimaryButton>
              </form>
              {pubmedResults.length > 0 && (
                <div className="divide-y divide-[#1F2837]">
                  {pubmedResults.map((a) => (
                    <div key={a.pmid} className="py-3 space-y-1">
                      <a
                        href={a.url}
                        target="_blank"
                        rel="noopener noreferrer"
                        className="text-xs font-semibold text-[#38BDF8] hover:underline"
                      >
                        {a.title}
                      </a>
                      <MetaRow items={[`PMID ${a.pmid}`, a.journal, a.pubDate, a.authors.join(', ')]} />
                    </div>
                  ))}
                </div>
              )}
            </div>
          </Panel>

          <Panel>
            <PanelHeader title="Open Source & Ecosystem Integration Guide" subtitle="Provenance & legal boundaries for India healthcare AI." />
            <div className="divide-y divide-[#1F2837] text-xs">
              {[
                { name: 'MedlinePlus (NLM)', status: 'Open reference XML/API for patient education (check licensing per subset).' },
                { name: 'PhysioNet', status: 'Requires credentialed researcher access and signed Data Use Agreement (DUA).' },
                { name: 'ICMR / MoHFW Guidelines', status: 'Verify public-domain/attribution permissions before commercial redistribution.' },
                { name: 'ABDM (Ayushman Bharat Digital Mission)', status: 'Healthcare interoperability ecosystem — NOT a bulk public dataset for model training.' },
              ].map((item) => (
                <div key={item.name} className="px-5 py-3.5 flex flex-col sm:flex-row sm:items-center justify-between gap-2">
                  <span className="font-semibold text-[#E6ECF5]">{item.name}</span>
                  <span className="text-[#9AA8BE]">{item.status}</span>
                </div>
              ))}
            </div>
          </Panel>
        </div>
      )}
    </div>
  );
}

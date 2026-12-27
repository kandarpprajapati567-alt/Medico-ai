import React, { useMemo, useState } from 'react';
import { Code2, Download, Save } from 'lucide-react';
import type { AttentionMechanism, TokenizerSummary, TransformerConfig } from '../../types/foundry';
import {
  estimateTransformer,
  formatParamCount,
  generateConfigJson,
  generatePyTorchModelCode,
} from '../../lib/architecture';
import {
  DEFAULT_MULTILINGUAL_CORPUS,
  encodeWithTokenizer,
  trainBpeTokenizer,
} from '../../lib/tokenizer';
import { apiFetch } from '../../lib/apiClient';
import {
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
import { AllocationBar } from '../charts/ScientificCharts';

const PIPELINE_STAGES = [
  'Text',
  'Tokenizer',
  'Token IDs',
  'Embeddings',
  'Position',
  'Blocks',
  'Attention',
  'FFN',
  'Output',
];

export function ModelArchitectureLab({
  architectures,
  savedTokenizers,
  onRefresh,
}: {
  architectures: TransformerConfig[];
  savedTokenizers: TokenizerSummary[];
  onRefresh: () => Promise<void>;
}) {
  const [selectedPresetId, setSelectedPresetId] = useState(architectures[0]?.id ?? '');
  const [cfg, setCfg] = useState<TransformerConfig>(
    architectures[0] ?? {
      id: 'draft',
      name: 'MEDICO-LM-Nano',
      version: '0.3.0',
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
      notes: '',
      createdAt: '',
      updatedAt: '',
    }
  );
  const [tab, setTab] = useState<'designer' | 'tokenizer' | 'code'>('designer');
  const [saving, setSaving] = useState(false);
  const [notice, setNotice] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  // Live multilingual tokenizer sandbox
  const [tokName, setTokName] = useState('MEDICO-BPE-Custom');
  const [tokVersion, setTokVersion] = useState('1.0.0');
  const [corpus, setCorpus] = useState(DEFAULT_MULTILINGUAL_CORPUS);
  const [mergeSteps, setMergeSteps] = useState(80);
  const [probeText, setProbeText] = useState('Patient has fever · रोगी को बुखार है · દર્દીને તાવ છે');
  const [savingTok, setSavingTok] = useState(false);

  const estimates = useMemo(() => estimateTransformer(cfg), [cfg]);
  const pytorchCode = useMemo(() => generatePyTorchModelCode(cfg), [cfg]);
  const configJson = useMemo(() => generateConfigJson(cfg), [cfg]);

  const tokenizer = useMemo(() => trainBpeTokenizer(corpus, mergeSteps), [corpus, mergeSteps]);
  const tokResult = useMemo(() => encodeWithTokenizer(probeText, tokenizer), [probeText, tokenizer]);

  const loadPreset = (id: string) => {
    setSelectedPresetId(id);
    const found = architectures.find((a) => a.id === id);
    if (found) setCfg({ ...found });
  };

  const handleSaveVersion = async () => {
    setSaving(true);
    setError(null);
    setNotice(null);
    try {
      await apiFetch('/api/architectures', {
        method: 'POST',
        body: JSON.stringify({
          name: cfg.name,
          version: cfg.version,
          track: cfg.track,
          family: cfg.family,
          vocabSize: cfg.vocabSize,
          hiddenSize: cfg.hiddenSize,
          numLayers: cfg.numLayers,
          numAttentionHeads: cfg.numAttentionHeads,
          numKeyValueHeads: cfg.numKeyValueHeads,
          intermediateSize: cfg.intermediateSize,
          contextLength: cfg.contextLength,
          normalization: cfg.normalization,
          positionalEncoding: cfg.positionalEncoding,
          activation: cfg.activation,
          attentionMechanism: cfg.attentionMechanism ?? 'causal_sdpa',
          tieEmbeddings: cfg.tieEmbeddings,
          dropout: cfg.dropout,
          notes: cfg.notes,
        }),
      });
      await onRefresh();
      setNotice(`Saved ${cfg.name} v${cfg.version} as an untrained blueprint in Model Registry.`);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to save architecture.');
    } finally {
      setSaving(false);
    }
  };

  const handleSaveTokenizer = async () => {
    setSavingTok(true);
    setError(null);
    setNotice(null);
    try {
      const saved = await apiFetch<TokenizerSummary>('/api/tokenizers', {
        method: 'POST',
        body: JSON.stringify({
          name: tokName.trim() || 'MEDICO-BPE-Custom',
          version: tokVersion.trim() || '1.0.0',
          corpus,
          targetMerges: mergeSteps,
          languages: ['en', 'hi', 'gu'],
        }),
      });
      await onRefresh();
      setNotice(
        `Saved BPE tokenizer "${saved.name}" v${saved.version} (${saved.vocabSize} vocab, ${saved.mergeCount} merges) to server.`
      );
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to save tokenizer.');
    } finally {
      setSavingTok(false);
    }
  };

  const downloadText = (filename: string, content: string) => {
    const blob = new Blob([content], { type: 'text/plain;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = filename;
    a.click();
    URL.revokeObjectURL(url);
  };

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap lg:flex-nowrap items-start lg:items-center justify-between gap-4">
        <div className="min-w-0">
          <h2 className="text-lg font-semibold text-[#E6ECF5]">Model Architecture Lab</h2>
          <p className="text-xs text-[#8A99B0] mt-0.5 max-w-xl">
            Design custom Transformers, compute exact parameter & VRAM budgets, train a bilingual BPE tokenizer, and export PyTorch code.
          </p>
        </div>
        <div className="flex items-center gap-1 p-1 bg-[#141923] border border-[#1F2837] rounded-md shrink-0">
          {([
            ['designer', 'Architecture Builder'],
            ['tokenizer', 'BPE Tokenizer Lab'],
            ['code', 'PyTorch Export'],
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

      {/* Interactive SVG Neural Pipeline Diagram */}
      <Panel>
        <PanelHeader
          title="Transformer Forward Pipeline"
          subtitle={`${cfg.track} · ${cfg.family.replace('_', '-')} · ${cfg.numLayers} layers × ${cfg.hiddenSize} dim · ${cfg.numAttentionHeads}Q / ${cfg.numKeyValueHeads}KV · ${cfg.positionalEncoding} · ${cfg.normalization} · ${cfg.activation}`}
        />
        <div className="p-5 overflow-x-auto">
          <div className="flex items-center gap-2 min-w-[780px]">
            {PIPELINE_STAGES.map((stage, idx) => (
              <React.Fragment key={stage}>
                <div className="flex-1 px-2.5 py-3 rounded-md bg-[#0E131B] border border-[#243043] text-center">
                  <div className="text-[11px] font-semibold text-[#E6ECF5]">{stage}</div>
                  <div className="mt-1 font-mono text-[10px] text-[#22D3EE] tabular-nums">
                    {stage === 'Tokenizer'
                      ? `${cfg.vocabSize.toLocaleString()} vocab`
                      : stage === 'Embeddings'
                        ? `d=${cfg.hiddenSize}`
                        : stage === 'Position'
                          ? cfg.positionalEncoding
                          : stage === 'Blocks'
                            ? `×${cfg.numLayers}`
                            : stage === 'Attention'
                              ? `${cfg.numAttentionHeads}H/${cfg.numKeyValueHeads}KV`
                              : stage === 'FFN'
                                ? `${cfg.activation} ${cfg.intermediateSize}`
                                : stage === 'Output'
                                  ? cfg.family === 'encoder_only'
                                    ? 'Classifier'
                                    : 'Logits'
                                  : `L≤${cfg.contextLength}`}
                  </div>
                </div>
                {idx < PIPELINE_STAGES.length - 1 && (
                  <span className="text-[#3B82F6] font-mono text-xs shrink-0" aria-hidden="true">
                    →
                  </span>
                )}
              </React.Fragment>
            ))}
          </div>
        </div>
      </Panel>

      {tab === 'designer' && (
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
          {/* Config Editor */}
          <Panel className="lg:col-span-7">
            <PanelHeader
              title="Configuration Editor"
              subtitle="Load a saved blueprint or modify dimensions to evaluate hardware fit."
              action={
                <PrimaryButton
                  onClick={handleSaveVersion}
                  disabled={saving || estimates.validationErrors.length > 0}
                >
                  <Save className="w-3.5 h-3.5" aria-hidden="true" />
                  {saving ? 'Saving...' : 'Save Version'}
                </PrimaryButton>
              }
            />
            <div className="p-5 space-y-4">
              <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
                <div>
                  <FieldLabel htmlFor="arch-preset">Saved Blueprint</FieldLabel>
                  <select id="arch-preset" value={selectedPresetId} onChange={(e) => loadPreset(e.target.value)} className={selectClass}>
                    {architectures.map((a) => (
                      <option key={a.id} value={a.id}>
                        {a.name} (v{a.version})
                      </option>
                    ))}
                  </select>
                </div>
                <div>
                  <FieldLabel htmlFor="arch-track">Model Track</FieldLabel>
                  <select
                    id="arch-track"
                    value={cfg.track}
                    onChange={(e) => setCfg({ ...cfg, track: e.target.value as TransformerConfig['track'] })}
                    className={selectClass}
                  >
                    <option value="MEDICO-LM-Research">MEDICO-LM-Research (From Scratch)</option>
                    <option value="MEDICO-Clinical">MEDICO-Clinical (Foundation Adapt)</option>
                  </select>
                </div>
              </div>

              <div className="grid grid-cols-1 sm:grid-cols-3 gap-4">
                <div className="sm:col-span-2">
                  <FieldLabel htmlFor="arch-name">Architecture Name</FieldLabel>
                  <input id="arch-name" value={cfg.name} onChange={(e) => setCfg({ ...cfg, name: e.target.value })} className={inputClass} />
                </div>
                <div>
                  <FieldLabel htmlFor="arch-ver">Version</FieldLabel>
                  <input id="arch-ver" value={cfg.version} onChange={(e) => setCfg({ ...cfg, version: e.target.value })} className={`${inputClass} font-mono`} />
                </div>
              </div>

              <div className="grid grid-cols-2 sm:grid-cols-3 gap-4">
                <div>
                  <FieldLabel htmlFor="arch-family">Family</FieldLabel>
                  <select id="arch-family" value={cfg.family} onChange={(e) => setCfg({ ...cfg, family: e.target.value as TransformerConfig['family'] })} className={selectClass}>
                    <option value="decoder_only">Decoder-Only LM</option>
                    <option value="encoder_only">Encoder-Only</option>
                    <option value="encoder_decoder">Encoder-Decoder</option>
                  </select>
                </div>
                <div>
                  <FieldLabel htmlFor="arch-norm">Normalization</FieldLabel>
                  <select id="arch-norm" value={cfg.normalization} onChange={(e) => setCfg({ ...cfg, normalization: e.target.value as TransformerConfig['normalization'] })} className={selectClass}>
                    <option value="RMSNorm">RMSNorm</option>
                    <option value="LayerNorm">LayerNorm</option>
                  </select>
                </div>
                <div>
                  <FieldLabel htmlFor="arch-pos">Positional Enc.</FieldLabel>
                  <select id="arch-pos" value={cfg.positionalEncoding} onChange={(e) => setCfg({ ...cfg, positionalEncoding: e.target.value as TransformerConfig['positionalEncoding'] })} className={selectClass}>
                    <option value="RoPE">RoPE</option>
                    <option value="ALiBi">ALiBi</option>
                    <option value="Learned">Learned</option>
                    <option value="Sinusoidal">Sinusoidal</option>
                  </select>
                </div>
              </div>

              <div className="grid grid-cols-2 sm:grid-cols-4 gap-4">
                <div>
                  <FieldLabel htmlFor="arch-vocab">Vocab Size</FieldLabel>
                  <input id="arch-vocab" type="number" step={1000} min={512} value={cfg.vocabSize} onChange={(e) => setCfg({ ...cfg, vocabSize: Number(e.target.value) || 512 })} className={`${inputClass} font-mono tabular-nums`} />
                </div>
                <div>
                  <FieldLabel htmlFor="arch-hidden">Hidden Dim</FieldLabel>
                  <input id="arch-hidden" type="number" step={64} min={64} value={cfg.hiddenSize} onChange={(e) => setCfg({ ...cfg, hiddenSize: Number(e.target.value) || 64 })} className={`${inputClass} font-mono tabular-nums`} />
                </div>
                <div>
                  <FieldLabel htmlFor="arch-layers">Layers</FieldLabel>
                  <input id="arch-layers" type="number" min={1} max={96} value={cfg.numLayers} onChange={(e) => setCfg({ ...cfg, numLayers: Number(e.target.value) || 1 })} className={`${inputClass} font-mono tabular-nums`} />
                </div>
                <div>
                  <FieldLabel htmlFor="arch-ctx">Context Len</FieldLabel>
                  <input id="arch-ctx" type="number" step={256} min={128} value={cfg.contextLength} onChange={(e) => setCfg({ ...cfg, contextLength: Number(e.target.value) || 128 })} className={`${inputClass} font-mono tabular-nums`} />
                </div>
              </div>

              <div className="grid grid-cols-2 sm:grid-cols-4 gap-4">
                <div>
                  <FieldLabel htmlFor="arch-heads">Q Heads</FieldLabel>
                  <input id="arch-heads" type="number" min={1} value={cfg.numAttentionHeads} onChange={(e) => setCfg({ ...cfg, numAttentionHeads: Number(e.target.value) || 1 })} className={`${inputClass} font-mono tabular-nums`} />
                </div>
                <div>
                  <FieldLabel htmlFor="arch-kv">KV Heads</FieldLabel>
                  <input id="arch-kv" type="number" min={1} value={cfg.numKeyValueHeads} onChange={(e) => setCfg({ ...cfg, numKeyValueHeads: Number(e.target.value) || 1 })} className={`${inputClass} font-mono tabular-nums`} />
                </div>
                <div>
                  <FieldLabel htmlFor="arch-ffn">FFN Dim</FieldLabel>
                  <input id="arch-ffn" type="number" step={128} min={128} value={cfg.intermediateSize} onChange={(e) => setCfg({ ...cfg, intermediateSize: Number(e.target.value) || 128 })} className={`${inputClass} font-mono tabular-nums`} />
                </div>
                <div>
                  <FieldLabel htmlFor="arch-act">Activation</FieldLabel>
                  <select id="arch-act" value={cfg.activation} onChange={(e) => setCfg({ ...cfg, activation: e.target.value as TransformerConfig['activation'] })} className={selectClass}>
                    <option value="SwiGLU">SwiGLU</option>
                    <option value="GELU">GELU</option>
                    <option value="SiLU">SiLU</option>
                  </select>
                </div>
              </div>

              <div className="grid grid-cols-1 sm:grid-cols-2 gap-4 pt-1 items-end">
                <div>
                  <FieldLabel htmlFor="arch-attn">Attention Mechanism</FieldLabel>
                  <select
                    id="arch-attn"
                    value={cfg.attentionMechanism ?? 'causal_sdpa'}
                    onChange={(e) =>
                      setCfg({ ...cfg, attentionMechanism: e.target.value as AttentionMechanism })
                    }
                    className={selectClass}
                  >
                    <option value="causal_sdpa">Causal SDPA (PyTorch Flash/Mem-Eff)</option>
                    <option value="manual_causal">Manual Causal Mask (Explicit Softmax)</option>
                  </select>
                </div>
                <label className="inline-flex items-center gap-2 cursor-pointer text-xs text-[#CBD5E1] pb-2">
                  <input
                    type="checkbox"
                    checked={cfg.tieEmbeddings}
                    onChange={(e) => setCfg({ ...cfg, tieEmbeddings: e.target.checked })}
                  />
                  Tie input/output embeddings
                </label>
              </div>
            </div>
          </Panel>

          {/* Real Parameter & Memory Budget */}
          <Panel className="lg:col-span-5">
            <PanelHeader title="Parameter & Memory Budget" subtitle="Computed deterministically from tensor shapes." />
            <div className="p-5 space-y-5">
              <div>
                <div className="text-xs text-[#8A99B0]">Total Parameters</div>
                <div className="mt-1 flex items-baseline gap-2.5">
                  <span className="text-3xl font-mono font-semibold tabular-nums text-[#F1F5F9]">
                    {formatParamCount(estimates.totalParams)}
                  </span>
                  <span className="text-xs font-mono tabular-nums text-[#6F8099]">
                    {estimates.totalParams.toLocaleString()}
                  </span>
                </div>
              </div>

              <AllocationBar
                segments={[
                  { label: 'Embeddings', value: estimates.embeddingParams, color: '#06B6D4' },
                  { label: 'Attention', value: estimates.attentionParamsPerLayer * cfg.numLayers, color: '#3B82F6' },
                  { label: 'FFN / MLP', value: estimates.ffnParamsPerLayer * cfg.numLayers, color: '#14B8A6' },
                  { label: 'LM Head', value: estimates.lmHeadParams, color: '#8B5CF6' },
                ]}
              />

              <div className="grid grid-cols-2 gap-3 pt-3 border-t border-[#1F2837] text-xs">
                <div className="p-3 rounded bg-[#0E131B] border border-[#1F2837]">
                  <div className="text-[#8A99B0]">BF16 Weights</div>
                  <div className="mt-1 font-mono tabular-nums text-[#E6ECF5]">
                    {estimates.weightsBf16Mb.toFixed(1)} MB
                  </div>
                </div>
                <div className="p-3 rounded bg-[#0E131B] border border-[#1F2837]">
                  <div className="text-[#8A99B0]">INT4 Quantized</div>
                  <div className="mt-1 font-mono tabular-nums text-[#E6ECF5]">
                    {estimates.weightsInt4Mb.toFixed(1)} MB
                  </div>
                </div>
                <div className="p-3 rounded bg-[#0E131B] border border-[#1F2837]">
                  <div className="text-[#8A99B0]">AdamW Training VRAM</div>
                  <div className="mt-1 font-mono tabular-nums text-[#E6ECF5]">
                    {estimates.adamwTrainingVramGb.toFixed(2)} GB
                  </div>
                </div>
                <div className="p-3 rounded bg-[#0E131B] border border-[#1F2837]">
                  <div className="text-[#8A99B0]">KV Cache (Full Ctx)</div>
                  <div className="mt-1 font-mono tabular-nums text-[#E6ECF5]">
                    {estimates.kvCacheFp16MbAtFullCtx.toFixed(1)} MB
                  </div>
                </div>
              </div>

              {estimates.validationErrors.length > 0 && (
                <div className="space-y-1.5 pt-2 border-t border-[#1F2837]">
                  <StatusLabel tone="error" label={`${estimates.validationErrors.length} incompatible config error(s)`} />
                  {estimates.validationErrors.map((err) => (
                    <div key={err} className="text-[11px] text-[#FCA5A5] leading-relaxed">
                      • {err}
                    </div>
                  ))}
                </div>
              )}

              {estimates.warnings.length > 0 ? (
                <div className="space-y-2 pt-2 border-t border-[#1F2837]">
                  {estimates.warnings.map((w) => (
                    <div key={w} className="text-[11px] text-[#FBBF24] leading-relaxed">
                      • {w}
                    </div>
                  ))}
                </div>
              ) : estimates.validationErrors.length === 0 ? (
                <StatusLabel tone="nominal" label="Dimensions valid · fits single T4 budget" />
              ) : null}
            </div>
          </Panel>
        </div>
      )}

      {tab === 'tokenizer' && (
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
          <Panel className="lg:col-span-5">
            <PanelHeader
              title="Multilingual BPE Corpus"
              subtitle="Trains a real BPE merge table in-browser across EN/HI/GU."
              action={
                <PrimaryButton onClick={handleSaveTokenizer} disabled={savingTok || corpus.trim().length < 20}>
                  <Save className="w-3.5 h-3.5" aria-hidden="true" />
                  {savingTok ? 'Saving...' : 'Save Tokenizer'}
                </PrimaryButton>
              }
            />
            <div className="p-5 space-y-4">
              <div className="grid grid-cols-3 gap-3">
                <div className="col-span-2">
                  <FieldLabel htmlFor="tok-name">Tokenizer Name</FieldLabel>
                  <input id="tok-name" value={tokName} onChange={(e) => setTokName(e.target.value)} className={inputClass} />
                </div>
                <div>
                  <FieldLabel htmlFor="tok-ver">Version</FieldLabel>
                  <input id="tok-ver" value={tokVersion} onChange={(e) => setTokVersion(e.target.value)} className={`${inputClass} font-mono`} />
                </div>
              </div>
              <div>
                <FieldLabel htmlFor="tok-merges" hint={`${mergeSteps} merges`}>
                  Target Merge Operations
                </FieldLabel>
                <input
                  id="tok-merges"
                  type="range"
                  min={10}
                  max={250}
                  value={mergeSteps}
                  onChange={(e) => setMergeSteps(Number(e.target.value))}
                  className="w-full accent-[#06B6D4]"
                />
              </div>
              <div>
                <FieldLabel htmlFor="tok-corpus">Training Corpus</FieldLabel>
                <textarea
                  id="tok-corpus"
                  rows={8}
                  value={corpus}
                  onChange={(e) => setCorpus(e.target.value)}
                  className={`${inputClass} font-mono text-[11px] leading-relaxed`}
                />
              </div>
              <MetaRow items={[`vocab: ${tokenizer.vocab.length}`, `merges: ${tokenizer.merges.length}`, `saved: ${savedTokenizers.length}`]} />
              {savedTokenizers.length > 0 && (
                <div className="pt-3 border-t border-[#1F2837] space-y-2">
                  <div className="text-[11px] font-semibold text-[#CBD5E1]">Saved Tokenizers (Shared with PyTorch Worker)</div>
                  <div className="space-y-1.5 max-h-40 overflow-y-auto">
                    {savedTokenizers.map((t) => (
                      <div key={t.id} className="flex items-center justify-between gap-2 text-[11px] p-2 rounded bg-[#0E131B] border border-[#1F2837]">
                        <div className="min-w-0 truncate">
                          <span className="text-[#E6ECF5] font-medium">{t.name}</span>{' '}
                          <span className="font-mono text-[#6F8099]">v{t.version} · {t.vocabSize}v / {t.mergeCount}m</span>
                        </div>
                        <a href={`/api/tokenizers/${t.id}/download`} className="text-[#22D3EE] hover:underline shrink-0">
                          JSON
                        </a>
                      </div>
                    ))}
                  </div>
                </div>
              )}
            </div>
          </Panel>

          <Panel className="lg:col-span-7">
            <PanelHeader title="Tokenization & Script Fertility Inspector" subtitle="Live encoding across English, Devanagari (Hindi), and Gujarati." />
            <div className="p-5 space-y-4">
              <div>
                <FieldLabel htmlFor="tok-probe">Input Probe Text</FieldLabel>
                <input
                  id="tok-probe"
                  value={probeText}
                  onChange={(e) => setProbeText(e.target.value)}
                  className={inputClass}
                />
              </div>

              <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 text-xs">
                <div className="p-3 rounded bg-[#0E131B] border border-[#1F2837]">
                  <div className="text-[#8A99B0]">Tokens</div>
                  <div className="mt-1 font-mono text-lg tabular-nums text-[#22D3EE]">{tokResult.tokenCount}</div>
                </div>
                <div className="p-3 rounded bg-[#0E131B] border border-[#1F2837]">
                  <div className="text-[#8A99B0]">Chars / Token</div>
                  <div className="mt-1 font-mono text-lg tabular-nums text-[#E6ECF5]">{tokResult.charsPerToken}</div>
                </div>
                <div className="p-3 rounded bg-[#0E131B] border border-[#1F2837]">
                  <div className="text-[#8A99B0]">Bytes / Token</div>
                  <div className="mt-1 font-mono text-lg tabular-nums text-[#E6ECF5]">{tokResult.bytesPerToken}</div>
                </div>
                <div className="p-3 rounded bg-[#0E131B] border border-[#1F2837]">
                  <div className="text-[#8A99B0]">Unknowns</div>
                  <div className="mt-1 font-mono text-lg tabular-nums text-[#E6ECF5]">{tokResult.unknownCount}</div>
                </div>
              </div>

              <div className="space-y-2">
                <div className="text-xs font-medium text-[#CBD5E1]">Encoded Pieces</div>
                <div className="flex flex-wrap gap-1.5 p-3 rounded bg-[#0E131B] border border-[#1F2837] font-mono text-xs">
                  {tokResult.pieces.map((p, i) => (
                    <span
                      key={i}
                      title={`ID ${p.id} · ${p.script} · ${p.byteLength}B`}
                      className={`px-1.5 py-0.5 rounded border ${
                        p.script === 'devanagari'
                          ? 'bg-[#0E2630] border-[#1E5366] text-[#67E8F9]'
                          : p.script === 'gujarati'
                            ? 'bg-[#122926] border-[#1E5C54] text-[#5EEAD4]'
                            : 'bg-[#172133] border-[#283B5C] text-[#BFDBFE]'
                      }`}
                    >
                      {p.text}
                    </span>
                  ))}
                </div>
              </div>

              <div className="text-xs text-[#8A99B0] space-y-1">
                <div>Roundtrip decoded: <span className="text-[#E6ECF5]">{tokResult.decoded}</span></div>
                <div className="font-mono text-[11px] truncate">
                  IDs: [{tokResult.tokenIds.join(', ')}]
                </div>
              </div>
            </div>
          </Panel>
        </div>
      )}

      {tab === 'code' && (
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
          <Panel className="lg:col-span-8">
            <PanelHeader
              title="Generated PyTorch Module"
              subtitle="Exact runnable implementation matching your architecture parameters."
              action={
                <SecondaryButton onClick={() => downloadText(`${cfg.name.toLowerCase()}.py`, pytorchCode)}>
                  <Download className="w-3.5 h-3.5" aria-hidden="true" />
                  Download model.py
                </SecondaryButton>
              }
            />
            <pre className="p-5 font-mono text-[11px] text-[#CBD5E1] overflow-x-auto max-h-[540px] leading-relaxed bg-[#0E131B]">
              {pytorchCode}
            </pre>
          </Panel>
          <Panel className="lg:col-span-4">
            <PanelHeader
              title="config.json"
              subtitle="Hugging Face-compatible metadata."
              action={
                <SecondaryButton onClick={() => downloadText('config.json', configJson)}>
                  <Code2 className="w-3.5 h-3.5" aria-hidden="true" />
                  Save JSON
                </SecondaryButton>
              }
            />
            <pre className="p-5 font-mono text-[11px] text-[#B8C4D6] overflow-x-auto max-h-[540px] leading-relaxed bg-[#0E131B]">
              {configJson}
            </pre>
          </Panel>
        </div>
      )}
    </div>
  );
}

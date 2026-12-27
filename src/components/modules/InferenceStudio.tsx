import React, { useMemo, useState } from 'react';
import { Download, Play, Terminal } from 'lucide-react';
import type {
  GpuWorker,
  InferenceRequest,
  ModelRegistryEntry,
  ModuleId,
} from '../../types/foundry';
import { apiFetch } from '../../lib/apiClient';
import {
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

export function InferenceStudio({
  models,
  workers,
  requests,
  onRefresh,
  onNavigate,
}: {
  models: ModelRegistryEntry[];
  workers: GpuWorker[];
  requests: InferenceRequest[];
  onRefresh: () => Promise<void>;
  onNavigate: (id: ModuleId) => void;
}) {
  const loadableModels = useMemo(
    () =>
      models
        .map((m) => ({
          model: m,
          checkpoints: m.checkpoints.filter(
            (c) => c.hasWeightsArtifact === true && c.checksumVerifiedByServer === true
          ),
        }))
        .filter((entry) => entry.checkpoints.length > 0),
    [models]
  );

  const [selectedModelId, setSelectedModelId] = useState(loadableModels[0]?.model.id ?? '');
  const activeEntry =
    loadableModels.find((x) => x.model.id === selectedModelId) ?? loadableModels[0];

  const [selectedCheckpointId, setSelectedCheckpointId] = useState(
    activeEntry?.checkpoints[0]?.id ?? ''
  );
  const activeCheckpoint =
    activeEntry?.checkpoints.find((c) => c.id === selectedCheckpointId) ??
    activeEntry?.checkpoints[0];

  const [prompt, setPrompt] = useState('Patient presents with persistent fever and dry cough.');
  const [temperature, setTemperature] = useState(0.7);
  const [topK, setTopK] = useState(40);
  const [topP, setTopP] = useState(0.9);
  const [maxNewTokens, setMaxNewTokens] = useState(64);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);

  const onlineWorkers = workers.filter((w) => w.status !== 'offline');

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!activeEntry || !activeCheckpoint) return;
    setBusy(true);
    setError(null);
    setNotice(null);
    try {
      const created = await apiFetch<InferenceRequest>('/api/inference/requests', {
        method: 'POST',
        body: JSON.stringify({
          modelId: activeEntry.model.id,
          checkpointId: activeCheckpoint.id,
          prompt: prompt.trim(),
          parameters: {
            temperature,
            topK,
            topP,
            maxNewTokens,
          },
        }),
      });
      await onRefresh();
      setNotice(
        `Queued inference request ${created.id} for checkpoint step ${activeCheckpoint.step}. Connected PyTorch workers pull automatically.`
      );
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to queue inference request.');
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap lg:flex-nowrap items-start lg:items-center justify-between gap-4">
        <div className="min-w-0">
          <h2 className="text-lg font-semibold text-[#E6ECF5]">Inference Studio</h2>
          <p className="text-xs text-[#8A99B0] mt-0.5 max-w-xl">
            Runs real autoregressive generation strictly against server-verified PyTorch checkpoints loaded by a connected worker. Zero mock inference.
          </p>
        </div>
        <div className="flex items-center gap-3 shrink-0 whitespace-nowrap">
          <StatusLabel
            tone={onlineWorkers.length > 0 ? 'nominal' : 'warning'}
            label={
              onlineWorkers.length > 0
                ? `${onlineWorkers.length} worker online`
                : 'No PyTorch worker connected'
            }
          />
          <SecondaryButton onClick={() => onNavigate('training-studio')}>
            Open Training Studio
          </SecondaryButton>
        </div>
      </div>

      {error && <ErrorBanner message={error} onDismiss={() => setError(null)} />}
      {notice && (
        <div className="px-4 py-2.5 rounded-md bg-[#0E241E] border border-[#1D4E3F] text-xs text-[#6EE7B7]">
          {notice}
        </div>
      )}

      {loadableModels.length === 0 ? (
        <Panel>
          <PanelHeader
            title="No Loadable Verified Checkpoints"
            subtitle="Untrained blueprints cannot run inference."
          />
          <div className="p-6 space-y-4">
            <EmptyState
              title="Complete a real training run first"
              description="Inference Studio only unlocks models that have an uploaded .pt checkpoint artifact whose SHA-256 checksum was computed and verified by the Foundry server."
            />
            <div className="flex flex-wrap justify-center gap-3">
              <PrimaryButton onClick={() => onNavigate('training-studio')}>
                Configure Training Job
              </PrimaryButton>
              <a
                href="/api/artifacts/colab-notebook"
                className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded-md text-xs font-medium bg-[#19202D] border border-[#283447] text-[#E6ECF5] hover:bg-[#20293A]"
              >
                <Download className="w-3.5 h-3.5 text-[#22D3EE]" aria-hidden="true" />
                Download Colab Notebook
              </a>
            </div>
          </div>
        </Panel>
      ) : (
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
          <Panel className="lg:col-span-5">
            <PanelHeader
              title="Generation Configuration"
              subtitle="Worker reloads exact checkpoint config and BPE tokenizer."
            />
            <form onSubmit={handleSubmit} className="p-5 space-y-4">
              <div>
                <FieldLabel htmlFor="inf-model">Verified Model</FieldLabel>
                <select
                  id="inf-model"
                  value={activeEntry?.model.id ?? ''}
                  onChange={(e) => {
                    const next = loadableModels.find((x) => x.model.id === e.target.value);
                    setSelectedModelId(e.target.value);
                    setSelectedCheckpointId(next?.checkpoints[0]?.id ?? '');
                  }}
                  className={selectClass}
                >
                  {loadableModels.map(({ model, checkpoints }) => (
                    <option key={model.id} value={model.id}>
                      {model.name} ({checkpoints.length} verified ckpt)
                    </option>
                  ))}
                </select>
              </div>

              <div>
                <FieldLabel htmlFor="inf-ckpt">Checkpoint Artifact</FieldLabel>
                <select
                  id="inf-ckpt"
                  value={activeCheckpoint?.id ?? ''}
                  onChange={(e) => setSelectedCheckpointId(e.target.value)}
                  className={selectClass}
                >
                  {(activeEntry?.checkpoints ?? []).map((c) => (
                    <option key={c.id} value={c.id}>
                      Step {c.step} · {c.sizeMb.toFixed(3)} MB · sha256:{(c.serverComputedSha256 ?? c.sha256).slice(0, 10)}
                    </option>
                  ))}
                </select>
              </div>

              {activeCheckpoint && (
                <div className="p-3 rounded bg-[#0E131B] border border-[#1F2837] text-[11px] space-y-1 text-[#9AA8BE]">
                  <div className="font-mono text-[#6EE7B7]">
                    Server SHA-256: {(activeCheckpoint.serverComputedSha256 ?? activeCheckpoint.sha256).slice(0, 24)}…
                  </div>
                  <div className="flex flex-wrap items-center gap-3">
                    <span>
                      Val loss:{' '}
                      <span className="font-mono text-[#E6ECF5]">
                        {activeCheckpoint.valLoss !== null && activeCheckpoint.valLoss !== undefined
                          ? activeCheckpoint.valLoss.toFixed(4)
                          : 'unavailable'}
                      </span>
                    </span>
                    <a
                      href={`/api/artifacts/checkpoints/${activeCheckpoint.id}/manifest`}
                      className="text-[#22D3EE] hover:underline"
                    >
                      manifest.json
                    </a>
                    <a
                      href={`/api/artifacts/checkpoints/${activeCheckpoint.id}`}
                      className="text-[#9AA8BE] hover:text-white"
                    >
                      download .pt
                    </a>
                  </div>
                </div>
              )}

              <div>
                <FieldLabel htmlFor="inf-prompt">Prompt</FieldLabel>
                <textarea
                  id="inf-prompt"
                  rows={4}
                  required
                  value={prompt}
                  onChange={(e) => setPrompt(e.target.value)}
                  className={`${inputClass} font-mono text-xs`}
                />
              </div>

              <div className="grid grid-cols-2 sm:grid-cols-4 gap-3">
                <div>
                  <FieldLabel htmlFor="inf-temp">Temp</FieldLabel>
                  <input
                    id="inf-temp"
                    type="number"
                    step={0.1}
                    min={0}
                    max={2}
                    value={temperature}
                    onChange={(e) => setTemperature(Number(e.target.value))}
                    className={`${inputClass} font-mono tabular-nums`}
                  />
                </div>
                <div>
                  <FieldLabel htmlFor="inf-topk">Top-K</FieldLabel>
                  <input
                    id="inf-topk"
                    type="number"
                    min={0}
                    max={200}
                    value={topK}
                    onChange={(e) => setTopK(Number(e.target.value))}
                    className={`${inputClass} font-mono tabular-nums`}
                  />
                </div>
                <div>
                  <FieldLabel htmlFor="inf-topp">Top-P</FieldLabel>
                  <input
                    id="inf-topp"
                    type="number"
                    step={0.05}
                    min={0.05}
                    max={1}
                    value={topP}
                    onChange={(e) => setTopP(Number(e.target.value))}
                    className={`${inputClass} font-mono tabular-nums`}
                  />
                </div>
                <div>
                  <FieldLabel htmlFor="inf-max">Max Tok</FieldLabel>
                  <input
                    id="inf-max"
                    type="number"
                    min={1}
                    max={512}
                    value={maxNewTokens}
                    onChange={(e) => setMaxNewTokens(Number(e.target.value) || 64)}
                    className={`${inputClass} font-mono tabular-nums`}
                  />
                </div>
              </div>

              <PrimaryButton type="submit" disabled={busy || !activeCheckpoint} className="w-full">
                <Play className="w-3.5 h-3.5" aria-hidden="true" />
                {busy ? 'Queueing...' : 'Queue Checkpoint Inference'}
              </PrimaryButton>
            </form>
          </Panel>

          <Panel className="lg:col-span-7">
            <PanelHeader
              title={`Inference Requests (${requests.length})`}
              subtitle="Completed outputs include real latency, throughput (tok/s), and actual device reported by the worker."
            />
            {requests.length === 0 ? (
              <div className="p-6">
                <EmptyState
                  title="No inference requests yet"
                  description="Queue a prompt on the left. Your connected Colab/PyTorch worker will load the checkpoint, run MedicoTransformer.generate(), and return output here."
                />
              </div>
            ) : (
              <div className="divide-y divide-[#1F2837]">
                {requests.map((r) => (
                  <div key={r.id} className="p-5 space-y-2.5 text-xs">
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <div className="flex items-center gap-2 font-semibold text-[#E6ECF5]">
                        <Terminal className="w-3.5 h-3.5 text-[#22D3EE]" aria-hidden="true" />
                        <span>{r.modelName}</span>
                      </div>
                      <StatusLabel
                        tone={
                          r.status === 'completed'
                            ? 'nominal'
                            : r.status === 'failed'
                              ? 'error'
                              : 'info'
                        }
                        label={r.status}
                      />
                    </div>
                    <MetaRow
                      items={[
                        r.id,
                        `temp=${r.parameters.temperature}`,
                        `topK=${r.parameters.topK}`,
                        r.actualDevice ? r.actualDevice.toUpperCase() : 'awaiting worker',
                        r.latencyMs !== undefined ? `${r.latencyMs.toFixed(0)} ms` : '—',
                        r.tokensPerSec !== undefined ? `${r.tokensPerSec.toFixed(1)} tok/s` : '—',
                      ]}
                    />
                    <div className="p-2.5 rounded bg-[#0E131B] border border-[#1F2837] font-mono text-[11px] text-[#9AA8BE]">
                      Prompt: {r.prompt}
                    </div>
                    {r.status === 'completed' && (
                      <div className="p-3 rounded bg-[#0F1B24] border border-[#1E3B4A] font-mono text-[11px] text-[#E6ECF5] whitespace-pre-wrap">
                        {r.outputText || '(empty output)'}
                      </div>
                    )}
                    {r.status === 'failed' && r.errorMessage && (
                      <div className="text-[11px] text-[#FCA5A5]">{r.errorMessage}</div>
                    )}
                  </div>
                ))}
              </div>
            )}
          </Panel>
        </div>
      )}
    </div>
  );
}

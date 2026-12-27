import React, { useState } from 'react';
import { Download, Play, Server } from 'lucide-react';
import type {
  GpuWorker,
  MedicalDataset,
  TokenizerSummary,
  TrainingJob,
  TrainingMode,
  TransformerConfig,
} from '../../types/foundry';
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
import { LossCurveChart } from '../charts/ScientificCharts';

export function TrainingStudio({
  architectures,
  tokenizers,
  datasets,
  workers,
  jobs,
  onRefresh,
}: {
  architectures: TransformerConfig[];
  tokenizers: TokenizerSummary[];
  datasets: Omit<MedicalDataset, 'records' | 'splits'>[];
  workers: GpuWorker[];
  jobs: TrainingJob[];
  onRefresh: () => Promise<void>;
}) {
  const [experimentName, setExperimentName] = useState('medico-nano-bilingual-exp01');
  const [mode, setMode] = useState<TrainingMode>('pretrain_scratch');
  const [architectureId, setArchitectureId] = useState(architectures[0]?.id ?? '');
  const [tokenizerId, setTokenizerId] = useState(tokenizers[0]?.id ?? '');
  const [datasetId, setDatasetId] = useState(datasets[0]?.id ?? '');
  const [resumeCheckpointId, setResumeCheckpointId] = useState('');
  const [batchSize, setBatchSize] = useState(4);
  const [learningRate, setLearningRate] = useState(0.0003);
  const [epochs, setEpochs] = useState(3);
  const [optimizer, setOptimizer] = useState<'AdamW' | 'SGD' | 'Adafactor' | 'Lion'>('AdamW');
  const [mixedPrecision, setMixedPrecision] = useState<'fp32' | 'fp16' | 'bf16'>('bf16');
  const [contextLength, setContextLength] = useState(256);
  const [gradAccum, setGradAccum] = useState(4);
  const [gradClip, setGradClip] = useState(1.0);
  const [ckptInterval, setCkptInterval] = useState(10);
  const [selectedJobId, setSelectedJobId] = useState<string | null>(jobs[0]?.id ?? null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);

  const selectedJob = jobs.find((j) => j.id === selectedJobId) ?? jobs[0];
  const resumableCheckpoints = jobs.flatMap((j) =>
    j.checkpoints
      .filter((c) => c.hasWeightsArtifact === true && c.checksumVerifiedByServer === true)
      .map((c) => ({ jobName: j.experimentName, ckpt: c }))
  );

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    setBusy(true);
    setError(null);
    setNotice(null);
    try {
      const created = await apiFetch<TrainingJob>('/api/training/jobs', {
        method: 'POST',
        body: JSON.stringify({
          experimentName: experimentName.trim(),
          mode,
          architectureId,
          tokenizerId: tokenizerId || undefined,
          datasetId,
          resumeCheckpointId: resumeCheckpointId || undefined,
          hyperparameters: {
            batchSize,
            learningRate,
            epochs,
            optimizer,
            weightDecay: 0.01,
            contextLength,
            gradientAccumulation: gradAccum,
            gradientClip: gradClip,
            mixedPrecision,
            checkpointInterval: ckptInterval,
          },
        }),
      });
      await onRefresh();
      setSelectedJobId(created.id);
      setNotice(
        created.status === 'pending_approval'
          ? `Experiment "${created.experimentName}" submitted. Approve it in Agent Factory → Approvals to release into the remote GPU worker queue.`
          : `Experiment "${created.experimentName}" queued for a connected GPU worker.`
      );
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to create training job.');
    } finally {
      setBusy(false);
    }
  };

  const handleCancel = async (id: string) => {
    await apiFetch(`/api/training/jobs/${id}/cancel`, { method: 'POST' });
    await onRefresh();
  };

  const onlineCount = workers.filter((w) => w.status !== 'offline').length;

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap lg:flex-nowrap items-start lg:items-center justify-between gap-4">
        <div className="min-w-0">
          <h2 className="text-lg font-semibold text-[#E6ECF5]">Training Studio & Remote GPU Control Plane</h2>
          <p className="text-xs text-[#8A99B0] mt-0.5 max-w-xl">
            Decoupled control plane. No simulated training curves or fake GPU telemetry — connect a real Google Colab or PyTorch worker.
          </p>
        </div>
        <div className="flex items-center gap-2 shrink-0 flex-wrap sm:flex-nowrap">
          <a
            href="/api/artifacts/colab-notebook"
            className="inline-flex items-center gap-1.5 px-3 py-2 rounded-md text-xs font-medium bg-[#122430] border border-[#1E4B5C] text-[#67E8F9] hover:bg-[#173040] whitespace-nowrap"
          >
            <Download className="w-3.5 h-3.5" aria-hidden="true" />
            Colab .ipynb
          </a>
          <a
            href="/api/artifacts/model-py"
            className="inline-flex items-center gap-1.5 px-3 py-2 rounded-md text-xs font-medium bg-[#19202D] border border-[#283447] text-[#CBD5E1] hover:bg-[#20293A] whitespace-nowrap"
          >
            model.py
          </a>
          <a
            href="/api/artifacts/tokenizer-py"
            className="inline-flex items-center gap-1.5 px-3 py-2 rounded-md text-xs font-medium bg-[#19202D] border border-[#283447] text-[#CBD5E1] hover:bg-[#20293A] whitespace-nowrap"
          >
            tokenizer.py
          </a>
          <a
            href="/api/artifacts/worker-script"
            className="inline-flex items-center gap-1.5 px-3 py-2 rounded-md text-xs font-medium bg-[#19202D] border border-[#283447] text-[#E6ECF5] hover:bg-[#20293A] whitespace-nowrap"
          >
            worker.py
          </a>
        </div>
      </div>

      {error && <ErrorBanner message={error} onDismiss={() => setError(null)} />}
      {notice && (
        <div className="px-4 py-2.5 rounded-md bg-[#0E241E] border border-[#1D4E3F] text-xs text-[#6EE7B7]">
          {notice}
        </div>
      )}

      {/* Remote Compute Pool Status */}
      <Panel>
        <PanelHeader
          title={`Remote GPU Workers (${onlineCount} online / ${workers.length} registered)`}
          subtitle="Run medico_worker.py on Google Colab T4/L4 or any CUDA server to register live VRAM and pull queued jobs."
        />
        {workers.length === 0 ? (
          <div className="p-5 grid grid-cols-1 lg:grid-cols-12 gap-5 items-center">
            <div className="lg:col-span-5 flex items-start gap-3">
              <Server className="w-5 h-5 text-[#6D7E96] shrink-0 mt-0.5" aria-hidden="true" />
              <div className="space-y-1">
                <div className="text-xs font-semibold text-[#E6ECF5]">No GPU worker connected</div>
                <p className="text-xs text-[#8A99B0] leading-relaxed">
                  The web server operates strictly as the control plane. Launch the real Python worker in Google Colab or your GPU machine to execute training and upload verified checkpoints.
                </p>
              </div>
            </div>
            <pre className="lg:col-span-7 p-3.5 rounded-md bg-[#0E131B] border border-[#1F2837] font-mono text-[11px] text-[#B8C4D6] whitespace-pre-wrap break-words leading-relaxed">
{`pip install torch requests
python3 medico_worker.py \\
  --url "${window.location.origin}" \\
  --name "Colab-T4-01" --provider colab`}
            </pre>
          </div>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-xs">
              <thead className="bg-[#0F141C] text-[#8A99B0] border-b border-[#1F2837]">
                <tr>
                  <th className="text-left px-5 py-2.5 font-medium">Worker</th>
                  <th className="text-left px-4 py-2.5 font-medium">Provider / GPU</th>
                  <th className="text-right px-4 py-2.5 font-medium">VRAM</th>
                  <th className="text-right px-4 py-2.5 font-medium">Utilization</th>
                  <th className="text-left px-5 py-2.5 font-medium">Status</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[#1F2837]">
                {workers.map((w) => (
                  <tr key={w.id}>
                    <td className="px-5 py-3 text-[#E6ECF5] font-medium">{w.name}</td>
                    <td className="px-4 py-3 text-[#9AA8BE]">
                      {w.provider} · {w.gpuModel}{' '}
                      <span className="font-mono text-[10px] text-[#67E8F9]">
                        [{(w.deviceType ?? 'unknown').toUpperCase()}]
                      </span>
                    </td>
                    <td className="px-4 py-3 text-right font-mono tabular-nums text-[#CBD5E1]">
                      {w.vramUsedGb.toFixed(1)} / {w.vramTotalGb.toFixed(1)} GB
                    </td>
                    <td className="px-4 py-3 text-right font-mono tabular-nums text-[#CBD5E1]">
                      {w.gpuUtilizationPct}%
                    </td>
                    <td className="px-5 py-3">
                      <StatusLabel
                        tone={w.status === 'online' ? 'nominal' : w.status === 'busy' ? 'info' : 'error'}
                        label={w.status}
                      />
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </Panel>

      {/* Create job + Active Telemetry */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
        <Panel className="lg:col-span-5">
          <PanelHeader title="Configure Training Experiment" subtitle="Respects consent gates & approval policy." />
          <form onSubmit={handleSubmit} className="p-5 space-y-4">
            <div>
              <FieldLabel htmlFor="trn-name">Experiment Name</FieldLabel>
              <input id="trn-name" required value={experimentName} onChange={(e) => setExperimentName(e.target.value)} className={inputClass} />
            </div>
            <div className="grid grid-cols-2 gap-3">
              <div>
                <FieldLabel htmlFor="trn-mode">Training Mode</FieldLabel>
                <select id="trn-mode" value={mode} onChange={(e) => setMode(e.target.value as TrainingMode)} className={selectClass}>
                  <option value="pretrain_scratch">Pre-train from scratch</option>
                  <option value="sft">Supervised Fine-Tuning</option>
                  <option value="lora">LoRA Fine-Tuning</option>
                  <option value="qlora">QLoRA (4-bit)</option>
                  <option value="domain_adaptation">Domain Adaptation</option>
                  <option value="task_specific">Task-Specific</option>
                  <option value="eval_benchmark">Evaluation Only</option>
                </select>
              </div>
              <div>
                <FieldLabel htmlFor="trn-opt">Optimizer</FieldLabel>
                <select id="trn-opt" value={optimizer} onChange={(e) => setOptimizer(e.target.value as typeof optimizer)} className={selectClass}>
                  <option value="AdamW">AdamW</option>
                  <option value="Adafactor">Adafactor</option>
                  <option value="Lion">Lion</option>
                  <option value="SGD">SGD</option>
                </select>
              </div>
            </div>
            <div>
              <FieldLabel htmlFor="trn-arch">Architecture Blueprint</FieldLabel>
              <select id="trn-arch" value={architectureId} onChange={(e) => setArchitectureId(e.target.value)} className={selectClass}>
                {architectures.map((a) => (
                  <option key={a.id} value={a.id}>
                    {a.name} (v{a.version})
                  </option>
                ))}
              </select>
            </div>
            <div>
              <FieldLabel htmlFor="trn-tok">Saved BPE Tokenizer</FieldLabel>
              <select id="trn-tok" value={tokenizerId} onChange={(e) => setTokenizerId(e.target.value)} className={selectClass}>
                {tokenizers.map((t) => (
                  <option key={t.id} value={t.id}>
                    {t.name} v{t.version} ({t.vocabSize} vocab)
                  </option>
                ))}
              </select>
            </div>
            <div>
              <FieldLabel htmlFor="trn-ds">Versioned Dataset</FieldLabel>
              <select id="trn-ds" value={datasetId} onChange={(e) => setDatasetId(e.target.value)} className={selectClass}>
                {datasets.map((d) => (
                  <option key={d.id} value={d.id}>
                    {d.name} ({d.qualityReport.cleanedRows} rows)
                  </option>
                ))}
              </select>
            </div>
            {resumableCheckpoints.length > 0 && (
              <div>
                <FieldLabel htmlFor="trn-resume">Resume from Verified Checkpoint (Optional)</FieldLabel>
                <select
                  id="trn-resume"
                  value={resumeCheckpointId}
                  onChange={(e) => setResumeCheckpointId(e.target.value)}
                  className={selectClass}
                >
                  <option value="">Start from scratch</option>
                  {resumableCheckpoints.map(({ jobName, ckpt }) => (
                    <option key={ckpt.id} value={ckpt.id}>
                      {jobName} · step {ckpt.step} ({ckpt.sizeMb.toFixed(3)} MB)
                    </option>
                  ))}
                </select>
              </div>
            )}
            <div className="grid grid-cols-3 gap-3">
              <div>
                <FieldLabel htmlFor="trn-bs">Batch Size</FieldLabel>
                <input id="trn-bs" type="number" min={1} max={128} value={batchSize} onChange={(e) => setBatchSize(Number(e.target.value) || 1)} className={`${inputClass} font-mono tabular-nums`} />
              </div>
              <div>
                <FieldLabel htmlFor="trn-ep">Epochs</FieldLabel>
                <input id="trn-ep" type="number" min={1} max={100} value={epochs} onChange={(e) => setEpochs(Number(e.target.value) || 1)} className={`${inputClass} font-mono tabular-nums`} />
              </div>
              <div>
                <FieldLabel htmlFor="trn-prec">Precision</FieldLabel>
                <select id="trn-prec" value={mixedPrecision} onChange={(e) => setMixedPrecision(e.target.value as typeof mixedPrecision)} className={selectClass}>
                  <option value="bf16">BF16</option>
                  <option value="fp16">FP16</option>
                  <option value="fp32">FP32</option>
                </select>
              </div>
            </div>
            <div className="grid grid-cols-3 gap-3">
              <div>
                <FieldLabel htmlFor="trn-lr">Learning Rate</FieldLabel>
                <input id="trn-lr" type="number" step="0.0001" min="0.000001" value={learningRate} onChange={(e) => setLearningRate(Number(e.target.value) || 0.0003)} className={`${inputClass} font-mono tabular-nums`} />
              </div>
              <div>
                <FieldLabel htmlFor="trn-ctx">Context Len</FieldLabel>
                <input id="trn-ctx" type="number" step={64} min={64} value={contextLength} onChange={(e) => setContextLength(Number(e.target.value) || 512)} className={`${inputClass} font-mono tabular-nums`} />
              </div>
              <div>
                <FieldLabel htmlFor="trn-ga">Grad Accum</FieldLabel>
                <input id="trn-ga" type="number" min={1} max={64} value={gradAccum} onChange={(e) => setGradAccum(Number(e.target.value) || 1)} className={`${inputClass} font-mono tabular-nums`} />
              </div>
            </div>
            <div className="grid grid-cols-2 gap-3">
              <div>
                <FieldLabel htmlFor="trn-clip">Gradient Clip</FieldLabel>
                <input id="trn-clip" type="number" step="0.1" min={0} max={20} value={gradClip} onChange={(e) => setGradClip(Number(e.target.value))} className={`${inputClass} font-mono tabular-nums`} />
              </div>
              <div>
                <FieldLabel htmlFor="trn-ci">Checkpoint Every (steps)</FieldLabel>
                <input id="trn-ci" type="number" min={1} max={1000} value={ckptInterval} onChange={(e) => setCkptInterval(Number(e.target.value) || 10)} className={`${inputClass} font-mono tabular-nums`} />
              </div>
            </div>

            <PrimaryButton type="submit" disabled={busy || !architectureId || !datasetId} className="w-full">
              <Play className="w-3.5 h-3.5" aria-hidden="true" />
              {busy ? 'Submitting...' : 'Submit Training Job'}
            </PrimaryButton>
          </form>
        </Panel>

        <Panel className="lg:col-span-7">
          <PanelHeader
            title="Job Queue & Loss Telemetry"
            subtitle={selectedJob ? `${selectedJob.experimentName} · ${selectedJob.progressPct}%` : 'No experiments queued yet'}
            action={
              selectedJob && !['completed', 'cancelled', 'failed'].includes(selectedJob.status) ? (
                <DangerButton onClick={() => handleCancel(selectedJob.id)}>Cancel Job</DangerButton>
              ) : undefined
            }
          />
          <div className="p-5 space-y-5">
            {jobs.length === 0 ? (
              <EmptyState
                title="No training experiments submitted"
                description="Create a job on the left. Approved jobs wait honestly in the queue until your remote GPU worker pulls them."
              />
            ) : (
              <>
                <div className="flex flex-wrap gap-2">
                  {jobs.map((j) => (
                    <SecondaryButton
                      key={j.id}
                      onClick={() => setSelectedJobId(j.id)}
                      className={selectedJob?.id === j.id ? 'border-[#06B6D4] text-white' : ''}
                    >
                      {j.experimentName}
                    </SecondaryButton>
                  ))}
                </div>

                {selectedJob && (
                  <div className="space-y-4">
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <MetaRow
                        items={[
                          selectedJob.mode,
                          `step ${selectedJob.currentStep}/${selectedJob.totalSteps}`,
                          `device: ${(selectedJob.actualDevice ?? 'pending').toUpperCase()}`,
                          `tokens: ${selectedJob.tokensProcessed?.toLocaleString() ?? '0'}`,
                          `ckpts: ${selectedJob.checkpoints.length}`,
                        ]}
                      />
                      <StatusLabel
                        tone={
                          selectedJob.status === 'completed'
                            ? 'nominal'
                            : selectedJob.status === 'failed'
                              ? 'error'
                              : selectedJob.status === 'pending_approval'
                                ? 'warning'
                                : 'info'
                        }
                        label={selectedJob.status.replace('_', ' ')}
                      />
                    </div>

                    {(() => {
                      const last = selectedJob.metrics[selectedJob.metrics.length - 1];
                      if (!last) return null;
                      return (
                        <div className="grid grid-cols-2 sm:grid-cols-4 gap-2 text-[11px]">
                          <div className="p-2.5 rounded bg-[#0E131B] border border-[#1F2837]">
                            <div className="text-[#8A99B0]">Train Loss</div>
                            <div className="font-mono tabular-nums text-[#E6ECF5] mt-0.5">{last.trainLoss.toFixed(4)}</div>
                          </div>
                          <div className="p-2.5 rounded bg-[#0E131B] border border-[#1F2837]">
                            <div className="text-[#8A99B0]">Val Loss</div>
                            <div className="font-mono tabular-nums text-[#E6ECF5] mt-0.5">
                              {last.valLoss !== null && last.valLoss !== undefined ? last.valLoss.toFixed(4) : 'unavailable'}
                            </div>
                          </div>
                          <div className="p-2.5 rounded bg-[#0E131B] border border-[#1F2837]">
                            <div className="text-[#8A99B0]">Perplexity</div>
                            <div className="font-mono tabular-nums text-[#E6ECF5] mt-0.5">
                              {last.perplexity !== null && last.perplexity !== undefined ? last.perplexity.toFixed(2) : 'unavailable'}
                            </div>
                          </div>
                          <div className="p-2.5 rounded bg-[#0E131B] border border-[#1F2837]">
                            <div className="text-[#8A99B0]">Throughput</div>
                            <div className="font-mono tabular-nums text-[#22D3EE] mt-0.5">
                              {last.throughputTokPerSec !== undefined ? `${last.throughputTokPerSec.toFixed(1)} tok/s` : '—'}
                            </div>
                          </div>
                        </div>
                      );
                    })()}

                    <LossCurveChart points={selectedJob.metrics} height={210} />

                    <div className="space-y-1.5">
                      <div className="text-xs font-semibold text-[#CBD5E1]">Worker & Control Logs</div>
                      <div className="max-h-40 overflow-y-auto p-3 rounded bg-[#0E131B] border border-[#1F2837] font-mono text-[11px] space-y-1">
                        {selectedJob.logs.map((l, idx) => (
                          <div key={idx} className={l.level === 'error' ? 'text-[#FCA5A5]' : l.level === 'warn' ? 'text-[#FBBF24]' : 'text-[#9AA8BE]'}>
                            [{new Date(l.timestamp).toLocaleTimeString()}] {l.message}
                          </div>
                        ))}
                      </div>
                    </div>
                  </div>
                )}
              </>
            )}
          </div>
        </Panel>
      </div>

      {jobs.length > 1 && (
        <Panel>
          <PanelHeader title="Experiment Comparison" subtitle="Side-by-side metrics from actual worker reports." />
          <div className="overflow-x-auto">
            <table className="w-full text-xs">
              <thead className="bg-[#0F141C] text-[#8A99B0] border-b border-[#1F2837]">
                <tr>
                  <th className="text-left px-5 py-2.5 font-medium">Experiment</th>
                  <th className="text-left px-4 py-2.5 font-medium">Device</th>
                  <th className="text-right px-4 py-2.5 font-medium">Steps</th>
                  <th className="text-right px-4 py-2.5 font-medium">Train Loss</th>
                  <th className="text-right px-4 py-2.5 font-medium">Val Loss</th>
                  <th className="text-right px-4 py-2.5 font-medium">PPL</th>
                  <th className="text-left px-5 py-2.5 font-medium">Status</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[#1F2837]">
                {jobs.map((j) => {
                  const last = j.metrics[j.metrics.length - 1];
                  return (
                    <tr key={j.id} className="hover:bg-[#171E2B]">
                      <td className="px-5 py-2.5 font-medium text-[#E6ECF5]">{j.experimentName}</td>
                      <td className="px-4 py-2.5 font-mono text-[#9AA8BE]">{(j.actualDevice ?? '—').toUpperCase()}</td>
                      <td className="px-4 py-2.5 text-right font-mono tabular-nums text-[#CBD5E1]">{j.currentStep}/{j.totalSteps}</td>
                      <td className="px-4 py-2.5 text-right font-mono tabular-nums text-[#E6ECF5]">{last ? last.trainLoss.toFixed(4) : '—'}</td>
                      <td className="px-4 py-2.5 text-right font-mono tabular-nums text-[#E6ECF5]">
                        {last && last.valLoss !== null && last.valLoss !== undefined ? last.valLoss.toFixed(4) : 'n/a'}
                      </td>
                      <td className="px-4 py-2.5 text-right font-mono tabular-nums text-[#E6ECF5]">
                        {last && last.perplexity !== null && last.perplexity !== undefined ? last.perplexity.toFixed(2) : 'n/a'}
                      </td>
                      <td className="px-5 py-2.5">
                        <StatusLabel tone={j.status === 'completed' ? 'nominal' : j.status === 'failed' ? 'error' : 'info'} label={j.status} />
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </Panel>
      )}
    </div>
  );
}

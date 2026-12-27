import React, { useState } from 'react';
import { ArrowRight, Play, Terminal } from 'lucide-react';
import type { DashboardSnapshot, ModuleId, OrchestrationTask } from '../../types/foundry';
import {
  EmptyState,
  ErrorBanner,
  MetaRow,
  Panel,
  PanelHeader,
  PrimaryButton,
  SecondaryButton,
  StatusLabel,
} from '../common/UI';
import { LossCurveChart } from '../charts/ScientificCharts';
import { formatParamCount } from '../../lib/architecture';

const EXAMPLE_COMMANDS = [
  'Build a tokenizer plan for MEDICO-LM supporting English and Hindi Devanagari.',
  'Inspect the current Transformer architecture and suggest a Colab T4 training config.',
  'Prepare a medical QA dataset schema with PHI checks and Ayurveda domain separation.',
  'Identify weaknesses in clinical reasoning checks and draft an evaluation checklist.',
];

export function CommandCenter({
  snapshot,
  onOrchestrate,
  onNavigate,
  onOpenTasks,
}: {
  snapshot: DashboardSnapshot;
  onOrchestrate: (command: string) => Promise<OrchestrationTask>;
  onNavigate: (id: ModuleId) => void;
  onOpenTasks: () => void;
}) {
  const [command, setCommand] = useState('');
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const handleRun = async (e?: React.FormEvent, preset?: string) => {
    e?.preventDefault();
    const text = (preset ?? command).trim();
    if (!text) return;
    setError(null);
    setSubmitting(true);
    try {
      const task = await onOrchestrate(text);
      if (task.status === 'failed' && task.error) {
        setError(task.error);
      }
      if (!preset) setCommand('');
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Orchestration failed.');
    } finally {
      setSubmitting(false);
    }
  };

  const latestJob = snapshot.trainingJobs.find((j) => j.metrics.length > 0) ?? snapshot.trainingJobs[0];
  const latestTask = snapshot.tasks[0];

  const kpis = [
    {
      label: 'Specialized Agents',
      value: snapshot.stats.activeAgents,
      unit: 'configured',
      note: `${snapshot.stats.runningTasks} running · ${snapshot.stats.queuedTasks} queued`,
      module: 'agent-factory' as ModuleId,
    },
    {
      label: 'Remote GPU Workers',
      value: snapshot.stats.connectedWorkers,
      unit: 'online',
      note: snapshot.stats.connectedWorkers === 0 ? 'Connect Colab / PyTorch worker' : 'Reporting heartbeats',
      module: 'training-studio' as ModuleId,
    },
    {
      label: 'Datasets & Corpus',
      value: snapshot.stats.totalDatasetRows,
      unit: 'cleaned rows',
      note: `${snapshot.stats.datasetCount} versioned collections`,
      module: 'data-lab' as ModuleId,
    },
    {
      label: 'Model Registry',
      value: snapshot.stats.modelCount,
      unit: 'entries',
      note: `${snapshot.stats.verifiedCheckpointCount} verified checkpoints`,
      module: 'model-registry' as ModuleId,
    },
  ];

  return (
    <div className="space-y-6">
      {/* Hero overview banner with tasteful scientific lattice artwork */}
      <section className="relative overflow-hidden rounded-lg border border-[#1F2837] bg-[#0F141C]">
        <img
          src="/src/assets/images/foundry_neural_lattice_1798357971360.jpg"
          alt="Isometric neural transformer lattice visualization"
          referrerPolicy="no-referrer"
          className="absolute inset-0 w-full h-full object-cover opacity-35 pointer-events-none"
        />
        <div
          className="absolute inset-0 bg-gradient-to-r from-[#0B0E14] via-[#0B0E14]/90 to-[#0B0E14]/55 pointer-events-none"
          aria-hidden="true"
        />
        <div className="relative z-10 p-6 lg:p-8 grid lg:grid-cols-12 gap-6 items-end">
          <div className="lg:col-span-7 space-y-3">
            <div className="text-xs font-medium text-[#22D3EE]">
              MEDICO AI · India Healthcare AI Infrastructure
            </div>
            <h2 className="text-2xl lg:text-3xl font-semibold text-[#F1F5F9] tracking-tight leading-tight text-balance">
              Central Research, Agent Orchestration & Medical Model Foundry
            </h2>
            <p className="text-sm text-[#A3B3CA] max-w-2xl leading-relaxed">
              Design proprietary bilingual Transformers, curate licensed medical datasets, coordinate 11 specialized engineering agents, and dispatch real PyTorch jobs to remote GPU workers. Clinical decision support only — human approval remains mandatory for safety-critical actions.
            </p>
            <div className="pt-1 flex flex-wrap items-center gap-3 text-xs text-[#9AA8BE]">
              <StatusLabel
                tone={snapshot.geminiConfigured ? 'nominal' : 'warning'}
                label={snapshot.geminiConfigured ? 'AI orchestration key ready' : 'GEMINI_API_KEY not set'}
              />
              <span aria-hidden="true" className="text-[#45546B]">·</span>
              <StatusLabel
                tone={snapshot.stats.connectedWorkers > 0 ? 'nominal' : 'muted'}
                label={snapshot.stats.connectedWorkers > 0 ? `${snapshot.stats.connectedWorkers} GPU worker online` : 'No GPU attached'}
              />
              {snapshot.stats.pendingApprovals > 0 && (
                <>
                  <span aria-hidden="true" className="text-[#45546B]">·</span>
                  <button
                    type="button"
                    onClick={onOpenTasks}
                    className="text-[#FBBF24] hover:underline font-medium cursor-pointer"
                  >
                    {snapshot.stats.pendingApprovals} approval pending
                  </button>
                </>
              )}
            </div>
          </div>

          <div className="lg:col-span-5 flex flex-wrap lg:justify-end gap-2.5">
            <PrimaryButton onClick={() => onNavigate('model-architecture')}>
              Architecture Lab
              <ArrowRight className="w-3.5 h-3.5" aria-hidden="true" />
            </PrimaryButton>
            <SecondaryButton onClick={() => onNavigate('medical-engines')}>
              Medical Engines
            </SecondaryButton>
          </div>
        </div>
      </section>

      {/* Primary KPI row */}
      <section className="grid grid-cols-1 sm:grid-cols-2 xl:grid-cols-4 gap-4">
        {kpis.map((k) => (
          <button
            key={k.label}
            type="button"
            onClick={() => onNavigate(k.module)}
            className="text-left p-5 rounded-lg bg-[#141923] border border-[#1F2837] hover:border-[#2F3F57] transition-colors cursor-pointer"
          >
            <div className="text-xs font-medium text-[#8A99B0]">{k.label}</div>
            <div className="mt-2 flex items-baseline gap-2">
              <span className="text-2xl font-mono font-semibold tabular-nums text-[#F1F5F9]">
                {k.value.toLocaleString()}
              </span>
              <span className="text-xs font-mono text-[#6F8099]">{k.unit}</span>
            </div>
            <div className="mt-2 text-xs text-[#7D8DA6]">{k.note}</div>
          </button>
        ))}
      </section>

      {/* Natural-language Chief Architect Command Interface */}
      <Panel>
        <PanelHeader
          title="Chief Architect Command Interface"
          subtitle="Delegates real subtasks to specialized agents via the orchestration backend, pausing at human approval gates."
        />
        <div className="p-5 space-y-4">
          {error && <ErrorBanner message={error} onDismiss={() => setError(null)} />}

          <form onSubmit={handleRun} className="flex flex-col sm:flex-row gap-3">
            <div className="relative flex-1">
              <Terminal
                className="w-4 h-4 text-[#6D7E96] absolute left-3 top-1/2 -translate-y-1/2 pointer-events-none"
                aria-hidden="true"
              />
              <input
                type="text"
                aria-label="Chief Architect natural-language command"
                value={command}
                onChange={(e) => setCommand(e.target.value)}
                placeholder="Example: Build a tokenizer plan for MEDICO-LM supporting English and Hindi."
                className="w-full pl-9 pr-3 py-2.5 rounded-md text-xs bg-[#0E131B] border border-[#253042] text-[#E6ECF5] placeholder-[#5A6A82] focus:border-[#06B6D4] focus:outline-none"
              />
            </div>
            <PrimaryButton type="submit" disabled={submitting || !command.trim()}>
              <Play className="w-3.5 h-3.5" aria-hidden="true" />
              {submitting ? 'Orchestrating...' : 'Dispatch Command'}
            </PrimaryButton>
          </form>

          <div className="flex flex-wrap gap-2">
            {EXAMPLE_COMMANDS.map((ex) => (
              <button
                key={ex}
                type="button"
                disabled={submitting}
                onClick={() => handleRun(undefined, ex)}
                className="text-left px-3 py-1.5 rounded-md text-[11px] bg-[#19202D] border border-[#243043] text-[#A8B7CC] hover:text-white hover:border-[#364863] transition-colors cursor-pointer disabled:opacity-50"
              >
                {ex}
              </button>
            ))}
          </div>

          {latestTask && (
            <div className="pt-3 border-t border-[#1F2837] space-y-3">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="text-xs font-semibold text-[#E6ECF5]">
                  Latest Run: {latestTask.command}
                </div>
                <StatusLabel
                  tone={
                    latestTask.status === 'completed'
                      ? 'nominal'
                      : latestTask.status === 'failed' || latestTask.status === 'rejected'
                        ? 'error'
                        : latestTask.status === 'awaiting_approval'
                          ? 'warning'
                          : 'info'
                  }
                  label={latestTask.status.replace('_', ' ')}
                />
              </div>
              <p className="text-xs text-[#9AA8BE] leading-relaxed">{latestTask.planSummary}</p>
              {latestTask.subtasks.length > 0 && (
                <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
                  {latestTask.subtasks.map((st) => (
                    <div key={st.id} className="p-3.5 rounded-md bg-[#0E131B] border border-[#1F2837] space-y-1.5">
                      <div className="flex items-start justify-between gap-2">
                        <span className="text-xs font-medium text-[#E6ECF5]">{st.title}</span>
                        <StatusLabel
                          tone={
                            st.status === 'completed'
                              ? 'nominal'
                              : st.status === 'failed'
                                ? 'error'
                                : st.status === 'awaiting_approval'
                                  ? 'warning'
                                  : 'muted'
                          }
                          label={st.status.replace('_', ' ')}
                        />
                      </div>
                      <MetaRow items={[st.agentId, `perm: ${st.permission}`]} />
                      {st.output && (
                        <p className="text-[11px] text-[#9AA8BE] leading-relaxed whitespace-pre-wrap line-clamp-4">
                          {st.output}
                        </p>
                      )}
                      {st.error && <p className="text-[11px] text-[#FCA5A5]">{st.error}</p>}
                    </div>
                  ))}
                </div>
              )}
            </div>
          )}
        </div>
      </Panel>

      {/* Main split: Honest Training Loss Telemetry + Inventory/Activity */}
      <div className="grid grid-cols-1 xl:grid-cols-12 gap-6">
        <Panel className="xl:col-span-7">
          <PanelHeader
            title="Training Loss & Experiment Telemetry"
            subtitle={
              latestJob
                ? `${latestJob.experimentName} · ${latestJob.mode}`
                : 'No completed or active remote GPU training runs'
            }
            action={
              <SecondaryButton onClick={() => onNavigate('training-studio')}>
                Open Training Studio
              </SecondaryButton>
            }
          />
          <div className="p-5">
            <LossCurveChart points={latestJob?.metrics ?? []} height={220} />
            <div className="mt-4 pt-3 border-t border-[#1F2837] flex flex-wrap items-center justify-between gap-2 text-xs text-[#8A99B0]">
              <span>
                Queued experiments: <strong className="font-mono text-[#E6ECF5]">{snapshot.stats.activeTrainingJobs}</strong>
              </span>
              <span>
                Evaluations logged: <strong className="font-mono text-[#E6ECF5]">{snapshot.stats.evaluationCount}</strong>
              </span>
              <span>
                API calls (24h): <strong className="font-mono text-[#E6ECF5]">{snapshot.stats.apiRequestsLast24h}</strong>
              </span>
            </div>
          </div>
        </Panel>

        <Panel className="xl:col-span-5">
          <PanelHeader
            title="Model Inventory"
            subtitle="Checkpoints must be verified before training status updates."
            action={
              <SecondaryButton onClick={() => onNavigate('model-registry')}>
                View Registry
              </SecondaryButton>
            }
          />
          <div className="divide-y divide-[#1F2837]">
            {snapshot.models.slice(0, 4).map((m) => (
              <div key={m.id} className="px-5 py-3.5 flex items-center justify-between gap-3">
                <div className="min-w-0">
                  <div className="text-xs font-semibold text-[#E6ECF5] truncate">{m.name}</div>
                  <MetaRow items={[m.track, `${formatParamCount(m.parameterCount)} params`]} />
                </div>
                <StatusLabel
                  tone={
                    m.deploymentStatus === 'approved_serving'
                      ? 'nominal'
                      : m.deploymentStatus === 'checkpoint_verified' || m.deploymentStatus === 'evaluated'
                        ? 'info'
                        : 'muted'
                  }
                  label={
                    m.deploymentStatus === 'blueprint_untrained'
                      ? 'Blueprint'
                      : m.deploymentStatus.replace('_', ' ')
                  }
                />
              </div>
            ))}
          </div>
        </Panel>
      </div>

      {/* Bottom split: Research & Audit Activity + Recent Errors */}
      <div className="grid grid-cols-1 xl:grid-cols-12 gap-6">
        <Panel className="xl:col-span-7">
          <PanelHeader
            title="Research & Security Audit Trail"
            subtitle="Immutable log of datasets, architectures, approvals, and deployments."
          />
          <div className="divide-y divide-[#1F2837]">
            {snapshot.recentAudit.length === 0 ? (
              <EmptyState title="No audit activity yet" description="Actions taken across the platform are recorded here." />
            ) : (
              snapshot.recentAudit.slice(0, 6).map((a) => (
                <div key={a.id} className="px-5 py-3 flex flex-col sm:flex-row sm:items-center justify-between gap-1">
                  <div className="min-w-0">
                    <div className="text-xs font-medium text-[#D7E0EE]">
                      {a.action} <span className="text-[#6F8099] font-normal">on {a.resource}</span>
                    </div>
                    <div className="text-[11px] text-[#8A99B0] truncate">{a.details}</div>
                  </div>
                  <div className="text-[11px] font-mono tabular-nums text-[#6F8099] shrink-0">
                    {new Date(a.timestamp).toLocaleTimeString()}
                  </div>
                </div>
              ))
            )}
          </div>
        </Panel>

        <Panel className="xl:col-span-5">
          <PanelHeader
            title="Recent Errors"
            subtitle="Live backend and agent failure diagnostics."
          />
          {snapshot.recentErrors.length === 0 ? (
            <EmptyState
              title="No active runtime errors"
              description="Failed agent executions, missing credentials, and worker disconnects appear here transparently."
            />
          ) : (
            <div className="divide-y divide-[#1F2837]">
              {snapshot.recentErrors.slice(0, 5).map((e) => (
                <div key={e.id} className="px-5 py-3 space-y-1">
                  <div className="flex items-center justify-between gap-2">
                    <span className="text-xs font-medium text-[#FCA5A5]">{e.source}</span>
                    <span className="text-[11px] font-mono text-[#6F8099]">
                      {new Date(e.timestamp).toLocaleTimeString()}
                    </span>
                  </div>
                  <p className="text-[11px] text-[#CBD5E1] leading-relaxed">{e.message}</p>
                </div>
              ))}
            </div>
          )}
        </Panel>
      </div>
    </div>
  );
}

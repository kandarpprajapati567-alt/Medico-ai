import React, { useState } from 'react';
import { Play, Save } from 'lucide-react';
import type { ApprovalRequest, FoundryAgent, TaskPermission } from '../../types/foundry';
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

const ALL_PERMISSIONS: TaskPermission[] = [
  'read',
  'research',
  'generate_code',
  'edit_files',
  'run_tests',
  'start_training',
  'deploy',
];

const MODEL_OPTIONS = [
  { id: 'gemini-helium', label: 'Gemini Helium (Fast / Default)' },
  { id: 'gemini-3.5-flash-lite', label: 'Gemini 3.5 Flash-Lite' },
  { id: 'gemini-4-hydrogen', label: 'Gemini 4 Hydrogen' },
];

export function AgentFactory({
  agents,
  approvals,
  onRefresh,
  onDecideApproval,
}: {
  agents: FoundryAgent[];
  approvals: ApprovalRequest[];
  onRefresh: () => Promise<void>;
  onDecideApproval: (id: string, decision: 'approved' | 'rejected', note: string) => Promise<void>;
}) {
  const [selectedId, setSelectedId] = useState(agents[0]?.id ?? 'agt-chief-architect');
  const [tab, setTab] = useState<'config' | 'test' | 'history' | 'approvals'>('config');
  const [testPrompt, setTestPrompt] = useState('');
  const [testOutput, setTestOutput] = useState<{ text: string; modelUsed: string; latencyMs: number } | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);

  const agent = agents.find((a) => a.id === selectedId) ?? agents[0];

  const [draftInstruction, setDraftInstruction] = useState(agent?.systemInstruction ?? '');
  const [draftModel, setDraftModel] = useState(agent?.model ?? 'gemini-helium');
  const [draftMemory, setDraftMemory] = useState<FoundryAgent['memoryMode']>(agent?.memoryMode ?? 'bounded_window');
  const [draftPerms, setDraftPerms] = useState<TaskPermission[]>(agent?.permissions ?? ['read']);

  const selectAgent = (ag: FoundryAgent) => {
    setSelectedId(ag.id);
    setDraftInstruction(ag.systemInstruction);
    setDraftModel(ag.model);
    setDraftMemory(ag.memoryMode);
    setDraftPerms(ag.permissions);
    setTestOutput(null);
    setError(null);
    setNotice(null);
  };

  const togglePerm = (perm: TaskPermission) => {
    setDraftPerms((prev) => (prev.includes(perm) ? prev.filter((p) => p !== perm) : [...prev, perm]));
  };

  const handleSave = async () => {
    if (!agent) return;
    setBusy(true);
    setError(null);
    setNotice(null);
    try {
      await apiFetch(`/api/agents/${agent.id}`, {
        method: 'PATCH',
        body: JSON.stringify({
          systemInstruction: draftInstruction,
          model: draftModel,
          memoryMode: draftMemory,
          permissions: draftPerms,
          versionSummary: 'Updated instruction, model, and permissions in Agent Factory',
        }),
      });
      await onRefresh();
      setNotice(`Saved configuration for ${agent.name}.`);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to save agent configuration.');
    } finally {
      setBusy(false);
    }
  };

  const handleRunTest = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!agent || !testPrompt.trim()) return;
    setBusy(true);
    setError(null);
    setTestOutput(null);
    try {
      const res = await apiFetch<{ output: string; modelUsed: string; latencyMs: number }>(
        `/api/agents/${agent.id}/run`,
        { method: 'POST', body: JSON.stringify({ prompt: testPrompt.trim() }) }
      );
      setTestOutput({ text: res.output, modelUsed: res.modelUsed, latencyMs: res.latencyMs });
      await onRefresh();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Agent test execution failed.');
    } finally {
      setBusy(false);
    }
  };

  const pendingApprovals = approvals.filter((a) => a.status === 'pending');

  if (!agent) return null;

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap lg:flex-nowrap items-start lg:items-center justify-between gap-4">
        <div className="min-w-0">
          <h2 className="text-lg font-semibold text-[#E6ECF5]">AI Agent Factory</h2>
          <p className="text-xs text-[#8A99B0] mt-0.5 max-w-xl">
            Configure, test, version, and audit the 11 specialized MEDICO AI agents.
          </p>
        </div>
        <div className="flex items-center gap-1 p-1 bg-[#141923] border border-[#1F2837] rounded-md shrink-0">
          {([
            ['config', 'Configuration'],
            ['test', 'Run Test'],
            ['history', 'History & Logs'],
            ['approvals', `Approvals (${pendingApprovals.length})`],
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

      {tab === 'approvals' ? (
        <Panel>
          <PanelHeader
            title="Human-in-the-Loop Approval Checkpoints"
            subtitle="Sensitive actions (training launch, file edits, deployment, patient data) pause here for human sign-off."
          />
          <div className="divide-y divide-[#1F2837]">
            {approvals.length === 0 ? (
              <EmptyState
                title="No approval requests logged"
                description="When an agent requests a high-impact operation or a training job awaits launch, it will appear here."
              />
            ) : (
              approvals.map((apr) => (
                <div key={apr.id} className="p-5 flex flex-col md:flex-row md:items-center justify-between gap-4">
                  <div className="space-y-1.5 max-w-2xl">
                    <div className="flex items-center gap-2.5">
                      <span className="text-sm font-semibold text-[#E6ECF5]">{apr.title}</span>
                      <StatusLabel
                        tone={apr.status === 'pending' ? 'warning' : apr.status === 'approved' ? 'nominal' : 'error'}
                        label={apr.status}
                      />
                    </div>
                    <p className="text-xs text-[#9AA8BE] leading-relaxed">{apr.summary}</p>
                    <MetaRow items={[apr.category, `perm: ${apr.permission}`, `risk: ${apr.riskLevel}`, apr.requestedByAgentId]} />
                  </div>
                  {apr.status === 'pending' && (
                    <div className="flex items-center gap-2 shrink-0">
                      <PrimaryButton onClick={() => onDecideApproval(apr.id, 'approved', 'Approved in Agent Factory')}>
                        Approve
                      </PrimaryButton>
                      <DangerButton onClick={() => onDecideApproval(apr.id, 'rejected', 'Rejected in Agent Factory')}>
                        Reject
                      </DangerButton>
                    </div>
                  )}
                </div>
              ))
            )}
          </div>
        </Panel>
      ) : (
        <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
          {/* Roster of 11 specialized agents */}
          <Panel className="lg:col-span-4 overflow-hidden">
            <PanelHeader title="Specialized Agents (11)" subtitle="Select an agent to inspect or configure." />
            <div className="divide-y divide-[#1F2837] max-h-[640px] overflow-y-auto">
              {agents.map((ag) => {
                const active = ag.id === agent.id;
                return (
                  <button
                    key={ag.id}
                    type="button"
                    onClick={() => selectAgent(ag)}
                    className={`w-full text-left px-4 py-3.5 transition-colors cursor-pointer ${
                      active ? 'bg-[#182435]' : 'hover:bg-[#171E2B]'
                    }`}
                  >
                    <div className="flex items-center justify-between gap-2">
                      <span className="text-xs font-semibold text-[#E6ECF5] truncate">{ag.name}</span>
                      <StatusLabel
                        tone={
                          ag.status === 'running'
                            ? 'info'
                            : ag.status === 'error'
                              ? 'error'
                              : ag.status === 'awaiting_approval'
                                ? 'warning'
                                : 'muted'
                        }
                        label={ag.status.replace('_', ' ')}
                      />
                    </div>
                    <p className="mt-0.5 text-[11px] text-[#8A99B0] line-clamp-1">{ag.role}</p>
                    <div className="mt-1">
                      <MetaRow items={[`v${ag.version}`, `${ag.metrics.runs} runs`, `${ag.permissions.length} perms`]} />
                    </div>
                  </button>
                );
              })}
            </div>
          </Panel>

          {/* Detail workspace */}
          <Panel className="lg:col-span-8">
            <PanelHeader
              title={agent.name}
              subtitle={`${agent.id} · ${agent.role} · v${agent.version}`}
              action={
                tab === 'config' ? (
                  <PrimaryButton onClick={handleSave} disabled={busy}>
                    <Save className="w-3.5 h-3.5" aria-hidden="true" />
                    {busy ? 'Saving...' : 'Save Version'}
                  </PrimaryButton>
                ) : undefined
              }
            />

            {tab === 'config' && (
              <div className="p-5 space-y-5">
                <div>
                  <h4 className="text-xs font-semibold text-[#CBD5E1] mb-2">Responsibilities</h4>
                  <ul className="space-y-1 text-xs text-[#9AA8BE] list-disc list-inside">
                    {agent.responsibilities.map((r) => (
                      <li key={r}>{r}</li>
                    ))}
                  </ul>
                </div>

                <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
                  <div>
                    <FieldLabel htmlFor="agent-model">Underlying Model</FieldLabel>
                    <select
                      id="agent-model"
                      value={draftModel}
                      onChange={(e) => setDraftModel(e.target.value)}
                      className={selectClass}
                    >
                      {MODEL_OPTIONS.map((m) => (
                        <option key={m.id} value={m.id}>
                          {m.label}
                        </option>
                      ))}
                    </select>
                  </div>
                  <div>
                    <FieldLabel htmlFor="agent-memory">Memory Configuration</FieldLabel>
                    <select
                      id="agent-memory"
                      value={draftMemory}
                      onChange={(e) => setDraftMemory(e.target.value as FoundryAgent['memoryMode'])}
                      className={selectClass}
                    >
                      <option value="stateless">Stateless (store: false)</option>
                      <option value="bounded_window">Bounded Context Window</option>
                      <option value="shared_context">Shared Project Context</option>
                    </select>
                  </div>
                </div>

                <div>
                  <FieldLabel htmlFor="agent-sys">System Instructions</FieldLabel>
                  <textarea
                    id="agent-sys"
                    rows={5}
                    value={draftInstruction}
                    onChange={(e) => setDraftInstruction(e.target.value)}
                    className={`${inputClass} leading-relaxed font-mono text-[11px]`}
                  />
                </div>

                <div>
                  <FieldLabel>Task-Level Permissions</FieldLabel>
                  <div className="flex flex-wrap gap-2">
                    {ALL_PERMISSIONS.map((perm) => {
                      const checked = draftPerms.includes(perm);
                      return (
                        <button
                          key={perm}
                          type="button"
                          onClick={() => togglePerm(perm)}
                          className={`px-3 py-1.5 rounded text-xs font-mono border transition-colors cursor-pointer ${
                            checked
                              ? 'bg-[#122D36] border-[#06B6D4] text-[#67E8F9]'
                              : 'bg-[#0E131B] border-[#253042] text-[#8A99B0] hover:text-white'
                          }`}
                        >
                          {perm}
                        </button>
                      );
                    })}
                  </div>
                </div>

                <div className="grid grid-cols-1 sm:grid-cols-2 gap-4 pt-3 border-t border-[#1F2837] text-xs">
                  <div>
                    <div className="font-semibold text-[#CBD5E1] mb-1">Knowledge Sources</div>
                    <MetaRow items={agent.knowledgeSources} />
                  </div>
                  <div>
                    <div className="font-semibold text-[#CBD5E1] mb-1">Registered Tools</div>
                    <MetaRow items={agent.tools} />
                  </div>
                </div>
              </div>
            )}

            {tab === 'test' && (
              <div className="p-5 space-y-4">
                <form onSubmit={handleRunTest} className="space-y-3">
                  <FieldLabel htmlFor="agent-test-prompt">
                    Live Execution Prompt (invokes server-side Gemini Interactions API)
                  </FieldLabel>
                  <textarea
                    id="agent-test-prompt"
                    rows={4}
                    value={testPrompt}
                    onChange={(e) => setTestPrompt(e.target.value)}
                    placeholder={`Give ${agent.name} a concrete MEDICO AI engineering or safety task...`}
                    className={inputClass}
                  />
                  <div className="flex items-center justify-between gap-3">
                    <MetaRow items={[`model: ${agent.model}`, `runs: ${agent.metrics.runs}`, `avg: ${agent.metrics.avgLatencyMs}ms`]} />
                    <PrimaryButton type="submit" disabled={busy || !testPrompt.trim()}>
                      <Play className="w-3.5 h-3.5" aria-hidden="true" />
                      {busy ? 'Running...' : 'Execute Agent'}
                    </PrimaryButton>
                  </div>
                </form>

                {testOutput && (
                  <div className="p-4 rounded-md bg-[#0E131B] border border-[#243043] space-y-2">
                    <div className="flex items-center justify-between">
                      <span className="text-xs font-semibold text-[#22D3EE]">Live Response</span>
                      <MetaRow items={[testOutput.modelUsed, `${testOutput.latencyMs}ms`]} />
                    </div>
                    <pre className="text-xs text-[#DCE4F0] whitespace-pre-wrap leading-relaxed font-sans">
                      {testOutput.text}
                    </pre>
                  </div>
                )}
              </div>
            )}

            {tab === 'history' && (
              <div className="p-5 space-y-6">
                <section className="space-y-2.5">
                  <h4 className="text-xs font-semibold text-[#CBD5E1]">
                    Execution History ({agent.executionHistory.length})
                  </h4>
                  {agent.executionHistory.length === 0 ? (
                    <p className="text-xs text-[#708199]">No executions recorded for this agent yet.</p>
                  ) : (
                    agent.executionHistory.map((ex) => (
                      <div key={ex.id} className="p-3 rounded-md bg-[#0E131B] border border-[#1F2837] space-y-1.5">
                        <div className="flex items-center justify-between gap-2">
                          <MetaRow items={[new Date(ex.timestamp).toLocaleString(), `${ex.latencyMs}ms`, ex.taskId]} />
                          <StatusLabel
                            tone={ex.status === 'completed' ? 'nominal' : ex.status === 'failed' ? 'error' : 'warning'}
                            label={ex.status}
                          />
                        </div>
                        <div className="text-xs text-[#CBD5E1] font-medium">{ex.input}</div>
                        {ex.output && (
                          <div className="text-[11px] text-[#9AA8BE] whitespace-pre-wrap line-clamp-4">{ex.output}</div>
                        )}
                        {ex.error && <div className="text-[11px] text-[#FCA5A5]">{ex.error}</div>}
                      </div>
                    ))
                  )}
                </section>

                <section className="space-y-2.5 pt-4 border-t border-[#1F2837]">
                  <h4 className="text-xs font-semibold text-[#CBD5E1]">
                    Version History ({agent.versionHistory.length})
                  </h4>
                  {agent.versionHistory.map((v) => (
                    <div key={`${v.version}-${v.updatedAt}`} className="flex items-center justify-between text-xs py-1.5 border-b border-[#1A2230]">
                      <span className="font-mono text-[#22D3EE]">v{v.version}</span>
                      <span className="text-[#9AA8BE] truncate mx-3 flex-1">{v.summary}</span>
                      <MetaRow items={[v.model, new Date(v.updatedAt).toLocaleDateString()]} />
                    </div>
                  ))}
                </section>

                {agent.errorLogs.length > 0 && (
                  <section className="space-y-2 pt-4 border-t border-[#1F2837]">
                    <h4 className="text-xs font-semibold text-[#F87171]">Error Logs</h4>
                    {agent.errorLogs.map((el) => (
                      <div key={el.id} className="text-xs text-[#FCA5A5] bg-[#221216] border border-[#4D222A] p-2.5 rounded">
                        {el.message}
                      </div>
                    ))}
                  </section>
                )}
              </div>
            )}
          </Panel>
        </div>
      )}
    </div>
  );
}

import { runGeminiJson, runGeminiText, isGeminiConfigured } from './gemini';
import { appendAuditLog, appendErrorLog, getStore, mutateStore } from './store';
import type { ApprovalRequest, OrchestrationTask, SubTask, TaskPermission } from '../src/types/foundry';

const SENSITIVE_PERMISSIONS: TaskPermission[] = ['start_training', 'deploy', 'edit_files'];

const VALID_AGENT_IDS = [
  'agt-chief-architect',
  'agt-research',
  'agt-data-engineer',
  'agt-model-architect',
  'agt-training-engineer',
  'agt-clinical-knowledge',
  'agt-document-intel',
  'agt-drug-safety',
  'agt-rag-engineer',
  'agt-qa-eval',
  'agt-security',
];

function buildSharedProjectContext(): string {
  const s = getStore();
  const onlineWorkers = s.workers.filter((w) => w.status !== 'offline').length;
  return JSON.stringify({
    company: 'MEDICO AI (India healthcare AI infrastructure)',
    languages: ['en', 'hi', 'planned: gu'],
    connectedGpuWorkers: onlineWorkers,
    datasets: s.datasets.map((d) => ({
      id: d.id,
      name: d.name,
      rows: d.qualityReport.cleanedRows,
      domain: d.domain,
      containsPatientData: d.containsPatientData,
      consentVerified: d.consentVerified,
    })),
    architectures: s.architectures.map((a) => ({
      id: a.id,
      name: a.name,
      version: a.version,
      track: a.track,
      family: a.family,
      layers: a.numLayers,
      hidden: a.hiddenSize,
      vocab: a.vocabSize,
    })),
    models: s.models.map((m) => ({
      id: m.id,
      name: m.name,
      status: m.deploymentStatus,
      verifiedCheckpoints: m.checkpoints.filter((c) => c.verified).length,
    })),
    activeTrainingJobs: s.trainingJobs.filter((j) => j.status === 'running' || j.status === 'queued').length,
    knowledgeChunksCount: s.knowledgeChunks.length,
  });
}

interface DecomposedPlan {
  planSummary: string;
  subtasks: Array<{
    title: string;
    description: string;
    agentId: string;
    permission: TaskPermission;
    requiresApproval: boolean;
    dependsOnIndex?: number[];
  }>;
}

/**
 * Executes a real Chief Architect orchestration command using the Gemini Interactions API.
 * Honest failure reporting: if GEMINI_API_KEY is missing or fails, task status becomes 'failed'
 * with the real error rather than returning simulated agent responses.
 */
export async function executeOrchestrationCommand(command: string, actor = 'operator'): Promise<OrchestrationTask> {
  const taskId = `tsk-${Date.now()}-${Math.random().toString(36).slice(2, 6)}`;
  const now = new Date().toISOString();

  const initialTask: OrchestrationTask = {
    id: taskId,
    command: command.trim(),
    createdAt: now,
    updatedAt: now,
    status: 'planning',
    planSummary: 'Chief Architect Agent is analyzing the request against current foundry state.',
    subtasks: [],
    aiBacked: true,
  };

  mutateStore((draft) => {
    draft.tasks.unshift(initialTask);
    if (draft.tasks.length > 60) draft.tasks.length = 60;
    appendAuditLog(draft, actor, 'operator', 'ORCHESTRATION_SUBMITTED', taskId, command.slice(0, 140), 'info');
  }, 'task_updated');

  if (!isGeminiConfigured()) {
    const errMsg =
      'GEMINI_API_KEY is not configured in the server environment. Configure it in Settings > Secrets to run real multi-agent orchestration.';
    mutateStore((draft) => {
      const t = draft.tasks.find((x) => x.id === taskId);
      if (t) {
        t.status = 'failed';
        t.error = errMsg;
        t.planSummary = 'Orchestration halted — live AI backend key unavailable.';
        t.updatedAt = new Date().toISOString();
      }
      appendErrorLog(draft, 'Chief Architect Orchestrator', errMsg);
    }, 'task_updated');
    return getStore().tasks.find((x) => x.id === taskId)!;
  }

  try {
    const contextJson = buildSharedProjectContext();
    const agentCatalog = getStore().agents.map((a) => `${a.id}: ${a.name} (${a.role})`).join('\n');

    const { data: plan, modelUsed } = await runGeminiJson<DecomposedPlan>({
      model: 'gemini-helium',
      thinkingLevel: 'low',
      systemInstruction: `You are the Chief Architect Agent of MEDICO AI Foundry. Break the user command into 2 to 4 concrete, realistic engineering subtasks delegated across our real specialized agents.
Available agent IDs:
${agentCatalog}

Rules:
- Only use valid agentId values from the list above.
- Mark requiresApproval: true whenever permission is start_training, deploy, or edit_files, or whenever touching patient data / external deployment.
- Keep descriptions specific to MEDICO AI's actual current state below.
- Never claim GPUs are attached when connectedGpuWorkers is 0.
Current foundry state: ${contextJson}`,
      input: command,
      schema: {
        type: 'object',
        properties: {
          planSummary: { type: 'string' },
          subtasks: {
            type: 'array',
            items: {
              type: 'object',
              properties: {
                title: { type: 'string' },
                description: { type: 'string' },
                agentId: { type: 'string' },
                permission: {
                  type: 'string',
                  enum: ['read', 'research', 'generate_code', 'edit_files', 'run_tests', 'start_training', 'deploy'],
                },
                requiresApproval: { type: 'boolean' },
                dependsOnIndex: {
                  type: 'array',
                  items: { type: 'integer' },
                },
              },
              required: ['title', 'description', 'agentId', 'permission', 'requiresApproval'],
            },
          },
        },
        required: ['planSummary', 'subtasks'],
      },
    });

    const subtasks: SubTask[] = (plan.subtasks ?? []).slice(0, 4).map((st, idx) => {
      const safeAgentId = VALID_AGENT_IDS.includes(st.agentId) ? st.agentId : 'agt-chief-architect';
      const perm = st.permission;
      const mustApprove = Boolean(st.requiresApproval || SENSITIVE_PERMISSIONS.includes(perm));
      return {
        id: `${taskId}-s${idx + 1}`,
        title: st.title,
        description: st.description,
        agentId: safeAgentId,
        permission: perm,
        dependsOn: (st.dependsOnIndex ?? [])
          .filter((d) => d >= 0 && d < idx)
          .map((d) => `${taskId}-s${d + 1}`),
        requiresApproval: mustApprove,
        status: 'queued',
      };
    });

    mutateStore((draft) => {
      const t = draft.tasks.find((x) => x.id === taskId);
      if (!t) return;
      t.planSummary = plan.planSummary;
      t.subtasks = subtasks;
      t.modelUsed = modelUsed;
      t.status = 'running';
      t.updatedAt = new Date().toISOString();
    }, 'task_updated');

    // Execute non-gated subtasks sequentially so agents pass real context downstream; pause on approval checkpoints.
    let priorOutputs = '';
    let haltedForApproval = false;

    for (let i = 0; i < subtasks.length; i++) {
      const st = subtasks[i];
      if (st.requiresApproval) {
        haltedForApproval = true;
        const approvalId = `apr-${Date.now()}-${i}`;
        const approval: ApprovalRequest = {
          id: approvalId,
          createdAt: new Date().toISOString(),
          title: st.title,
          category:
            st.permission === 'deploy'
              ? 'deployment'
              : st.permission === 'start_training'
                ? 'training_launch'
                : 'agent_action',
          requestedByAgentId: st.agentId,
          relatedId: `${taskId}:${st.id}`,
          permission: st.permission,
          summary: st.description,
          riskLevel: st.permission === 'deploy' || st.permission === 'start_training' ? 'critical' : 'high',
          status: 'pending',
        };
        mutateStore((draft) => {
          const t = draft.tasks.find((x) => x.id === taskId);
          const sub = t?.subtasks.find((s) => s.id === st.id);
          if (sub) sub.status = 'awaiting_approval';
          if (t) {
            t.status = 'awaiting_approval';
            t.updatedAt = new Date().toISOString();
          }
          const ag = draft.agents.find((a) => a.id === st.agentId);
          if (ag) ag.status = 'awaiting_approval';
          draft.approvals.unshift(approval);
          appendAuditLog(
            draft,
            st.agentId,
            'agent',
            'APPROVAL_REQUESTED',
            approvalId,
            `Paused task ${taskId} pending human sign-off for: ${st.title}`,
            'warning'
          );
        }, 'approval_updated');
        continue;
      }

      if (haltedForApproval) {
        // Leave dependent downstream tasks queued until approval is decided
        continue;
      }

      const agent = getStore().agents.find((a) => a.id === st.agentId);
      const startedAt = new Date().toISOString();
      mutateStore((draft) => {
        const t = draft.tasks.find((x) => x.id === taskId);
        const sub = t?.subtasks.find((s) => s.id === st.id);
        if (sub) {
          sub.status = 'running';
          sub.startedAt = startedAt;
        }
        const ag = draft.agents.find((a) => a.id === st.agentId);
        if (ag) ag.status = 'running';
      }, 'task_updated');

      try {
        const resp = await runGeminiText({
          model: agent?.model ?? 'gemini-helium',
          thinkingLevel: 'low',
          systemInstruction: `${agent?.systemInstruction ?? 'You are a MEDICO AI Foundry specialist.'}\n\nProvide a concise, grounded engineering deliverable in plain structured prose/markdown (max ~220 words). Be honest about current real foundry state (0 connected GPUs if 0, blueprint-only models if untrained). Never claim code was executed or models trained unless tool logs confirm it.`,
          input: `Parent Command: ${command}\n\nYour Subtask: ${st.title}\nDetails: ${st.description}\n\nCurrent Foundry Context: ${contextJson}${priorOutputs ? `\n\nUpstream Agent Outputs:\n${priorOutputs}` : ''}`,
        });

        priorOutputs += `\n[${agent?.name ?? st.agentId}] ${st.title}:\n${resp.text}\n`;
        const completedAt = new Date().toISOString();

        mutateStore((draft) => {
          const t = draft.tasks.find((x) => x.id === taskId);
          const sub = t?.subtasks.find((s) => s.id === st.id);
          if (sub) {
            sub.status = 'completed';
            sub.output = resp.text;
            sub.completedAt = completedAt;
          }
          const ag = draft.agents.find((a) => a.id === st.agentId);
          if (ag) {
            ag.status = 'idle';
            ag.metrics.runs += 1;
            ag.metrics.successes += 1;
            ag.metrics.avgLatencyMs = Math.round(
              (ag.metrics.avgLatencyMs * (ag.metrics.runs - 1) + resp.latencyMs) / ag.metrics.runs
            );
            ag.executionHistory.unshift({
              id: `exec-${Date.now()}-${i}`,
              taskId,
              timestamp: completedAt,
              input: st.description,
              output: resp.text,
              status: 'completed',
              latencyMs: resp.latencyMs,
            });
            if (ag.executionHistory.length > 25) ag.executionHistory.length = 25;
          }
        }, 'task_updated');
      } catch (subErr) {
        const msg = subErr instanceof Error ? subErr.message : 'Agent execution error';
        mutateStore((draft) => {
          const t = draft.tasks.find((x) => x.id === taskId);
          const sub = t?.subtasks.find((s) => s.id === st.id);
          if (sub) {
            sub.status = 'failed';
            sub.error = msg;
            sub.completedAt = new Date().toISOString();
          }
          const ag = draft.agents.find((a) => a.id === st.agentId);
          if (ag) {
            ag.status = 'error';
            ag.metrics.runs += 1;
            ag.metrics.failures += 1;
            ag.errorLogs.unshift({ id: `ael-${Date.now()}`, timestamp: new Date().toISOString(), message: msg });
            ag.executionHistory.unshift({
              id: `exec-${Date.now()}-${i}`,
              taskId,
              timestamp: new Date().toISOString(),
              input: st.description,
              output: '',
              status: 'failed',
              latencyMs: 0,
              error: msg,
            });
          }
          appendErrorLog(draft, agent?.name ?? st.agentId, msg);
        }, 'task_updated');
      }
    }

    mutateStore((draft) => {
      const t = draft.tasks.find((x) => x.id === taskId);
      if (!t) return;
      const anyAwaiting = t.subtasks.some((s) => s.status === 'awaiting_approval');
      const anyFailed = t.subtasks.some((s) => s.status === 'failed');
      t.status = anyAwaiting ? 'awaiting_approval' : anyFailed ? 'failed' : 'completed';
      t.updatedAt = new Date().toISOString();
    }, 'task_updated');
  } catch (err) {
    const msg = err instanceof Error ? err.message : 'Orchestration planner failed';
    mutateStore((draft) => {
      const t = draft.tasks.find((x) => x.id === taskId);
      if (t) {
        t.status = 'failed';
        t.error = msg;
        t.planSummary = 'Chief Architect encountered an error calling the live model API.';
        t.updatedAt = new Date().toISOString();
      }
      appendErrorLog(draft, 'Chief Architect Agent', msg);
    }, 'task_updated');
  }

  return getStore().tasks.find((x) => x.id === taskId)!;
}

export async function runSingleAgentTest(agentId: string, prompt: string): Promise<{
  output: string;
  modelUsed: string;
  latencyMs: number;
}> {
  const agent = getStore().agents.find((a) => a.id === agentId);
  if (!agent) {
    throw new Error(`Agent ${agentId} not found.`);
  }

  mutateStore((draft) => {
    const ag = draft.agents.find((a) => a.id === agentId);
    if (ag) ag.status = 'running';
  });

  try {
    const context = buildSharedProjectContext();
    const res = await runGeminiText({
      model: agent.model || 'gemini-helium',
      thinkingLevel: 'low',
      systemInstruction: `${agent.systemInstruction}\n\nRespond accurately and concisely with source awareness. Current foundry state: ${context}`,
      input: prompt,
    });

    mutateStore((draft) => {
      const ag = draft.agents.find((a) => a.id === agentId);
      if (ag) {
        ag.status = 'idle';
        ag.metrics.runs += 1;
        ag.metrics.successes += 1;
        ag.metrics.avgLatencyMs = Math.round(
          (ag.metrics.avgLatencyMs * (ag.metrics.runs - 1) + res.latencyMs) / ag.metrics.runs
        );
        ag.executionHistory.unshift({
          id: `exec-${Date.now()}`,
          taskId: 'sandbox-test',
          timestamp: new Date().toISOString(),
          input: prompt,
          output: res.text,
          status: 'completed',
          latencyMs: res.latencyMs,
        });
        if (ag.executionHistory.length > 25) ag.executionHistory.length = 25;
      }
    }, 'agent_updated');

    return { output: res.text, modelUsed: res.modelUsed, latencyMs: res.latencyMs };
  } catch (err) {
    const msg = err instanceof Error ? err.message : 'Agent run failed';
    mutateStore((draft) => {
      const ag = draft.agents.find((a) => a.id === agentId);
      if (ag) {
        ag.status = 'error';
        ag.metrics.runs += 1;
        ag.metrics.failures += 1;
        ag.errorLogs.unshift({ id: `ael-${Date.now()}`, timestamp: new Date().toISOString(), message: msg });
        if (ag.errorLogs.length > 20) ag.errorLogs.length = 20;
      }
      appendErrorLog(draft, agent.name, msg);
    }, 'agent_updated');
    throw err;
  }
}

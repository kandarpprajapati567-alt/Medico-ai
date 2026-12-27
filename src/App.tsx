import React, { useCallback, useEffect, useState } from 'react';
import type {
  DashboardSnapshot,
  FoundryUserSession,
  ModuleId,
  OrchestrationTask,
} from './types/foundry';
import { apiFetch, setAuthToken } from './lib/apiClient';
import { Sidebar } from './components/layout/Sidebar';
import { TopBar } from './components/layout/TopBar';
import { TaskDrawer } from './components/layout/TaskDrawer';
import { AuthModal } from './components/layout/AuthModal';
import { ErrorBanner } from './components/common/UI';
import { CommandCenter } from './components/modules/CommandCenter';
import { AgentFactory } from './components/modules/AgentFactory';
import { DataLab } from './components/modules/DataLab';
import { ModelArchitectureLab } from './components/modules/ModelArchitectureLab';
import { TrainingStudio } from './components/modules/TrainingStudio';
import { ModelRegistry } from './components/modules/ModelRegistry';
import { InferenceStudio } from './components/modules/InferenceStudio';
import { MedicalEngines } from './components/modules/MedicalEngines';
import { ExperimentLab } from './components/modules/ExperimentLab';
import { WorkflowSimulator } from './components/modules/WorkflowSimulator';
import { ApiCenter } from './components/modules/ApiCenter';
import { SettingsSecurity } from './components/modules/SettingsSecurity';

export default function App() {
  const [activeModule, setActiveModule] = useState<ModuleId>('command-center');
  const [mobileMenuOpen, setMobileMenuOpen] = useState(false);
  const [taskDrawerOpen, setTaskDrawerOpen] = useState(false);
  const [authModalOpen, setAuthModalOpen] = useState(false);

  const [snapshot, setSnapshot] = useState<DashboardSnapshot | null>(null);
  const [session, setSession] = useState<FoundryUserSession | null>(null);
  const [loading, setLoading] = useState(true);
  const [loadError, setLoadError] = useState<string | null>(null);

  const fetchSnapshot = useCallback(async () => {
    try {
      const data = await apiFetch<DashboardSnapshot>('/api/snapshot');
      setSnapshot(data);
      setLoadError(null);
    } catch (err) {
      setLoadError(err instanceof Error ? err.message : 'Unable to reach foundry control plane.');
    } finally {
      setLoading(false);
    }
  }, []);

  const fetchSession = useCallback(async () => {
    try {
      const data = await apiFetch<FoundryUserSession>('/api/auth/session');
      setSession(data);
    } catch {
      // ignore transient auth poll errors
    }
  }, []);

  useEffect(() => {
    void fetchSnapshot();
    void fetchSession();

    // Real-time SSE updates from backend store mutations
    let source: EventSource | null = null;
    try {
      source = new EventSource('/api/events');
      const onRefreshEvent = () => {
        void fetchSnapshot();
      };
      [
        'store_updated',
        'task_updated',
        'agent_updated',
        'approval_updated',
        'dataset_updated',
        'architecture_updated',
        'tokenizer_updated',
        'worker_updated',
        'training_updated',
        'inference_updated',
        'evaluation_updated',
        'deployment_updated',
        'security_updated',
      ].forEach((ev) => source?.addEventListener(ev, onRefreshEvent));
    } catch {
      // fallback silently if EventSource unsupported
    }

    return () => {
      source?.close();
    };
  }, [fetchSnapshot, fetchSession]);

  const handleOrchestrate = async (command: string): Promise<OrchestrationTask> => {
    const task = await apiFetch<OrchestrationTask>('/api/orchestrate', {
      method: 'POST',
      body: JSON.stringify({ command }),
    });
    await fetchSnapshot();
    return task;
  };

  const handleDecideApproval = async (
    id: string,
    decision: 'approved' | 'rejected',
    note: string
  ) => {
    await apiFetch(`/api/approvals/${id}/decide`, {
      method: 'POST',
      body: JSON.stringify({ decision, note }),
    });
    await fetchSnapshot();
  };

  const handleClaimAdmin = async (name: string, email: string, password: string) => {
    const res = await apiFetch<{ token: string; user: FoundryUserSession['user'] }>('/api/auth/claim', {
      method: 'POST',
      body: JSON.stringify({ name, email, password }),
    });
    setAuthToken(res.token);
    await fetchSession();
    await fetchSnapshot();
  };

  const handleLogin = async (email: string, password: string) => {
    const res = await apiFetch<{ token: string; user: FoundryUserSession['user'] }>('/api/auth/login', {
      method: 'POST',
      body: JSON.stringify({ email, password }),
    });
    setAuthToken(res.token);
    await fetchSession();
  };

  const handleLogout = async () => {
    try {
      await apiFetch('/api/auth/logout', { method: 'POST' });
    } finally {
      setAuthToken(null);
      await fetchSession();
    }
  };

  return (
    <div className="min-h-screen flex bg-[#0B0E14] text-[#E6ECF5]">
      <Sidebar
        activeModule={activeModule}
        onSelect={setActiveModule}
        mobileOpen={mobileMenuOpen}
        onCloseMobile={() => setMobileMenuOpen(false)}
        pendingApprovals={snapshot?.stats.pendingApprovals ?? 0}
        connectedWorkers={snapshot?.stats.connectedWorkers ?? 0}
      />

      <div className="flex-1 min-w-0 flex flex-col">
        <TopBar
          activeModule={activeModule}
          onOpenMobileMenu={() => setMobileMenuOpen(true)}
          onOpenTasks={() => setTaskDrawerOpen(true)}
          onOpenAuth={() => setAuthModalOpen(true)}
          pendingApprovals={snapshot?.stats.pendingApprovals ?? 0}
          runningTasks={snapshot?.stats.runningTasks ?? 0}
          session={session}
        />

        <main className="flex-1 p-4 lg:p-6 max-w-[1440px] w-full mx-auto">
          {loadError && (
            <div className="mb-4">
              <ErrorBanner message={loadError} onDismiss={() => setLoadError(null)} />
            </div>
          )}

          {loading && !snapshot ? (
            <div className="space-y-4">
              <div className="h-44 rounded-lg bg-[#141923] border border-[#1F2837] animate-pulse" />
              <div className="grid grid-cols-1 sm:grid-cols-2 xl:grid-cols-4 gap-4">
                {[1, 2, 3, 4].map((n) => (
                  <div key={n} className="h-28 rounded-lg bg-[#141923] border border-[#1F2837] animate-pulse" />
                ))}
              </div>
            </div>
          ) : snapshot ? (
            <>
              {activeModule === 'command-center' && (
                <CommandCenter
                  snapshot={snapshot}
                  onOrchestrate={handleOrchestrate}
                  onNavigate={setActiveModule}
                  onOpenTasks={() => setTaskDrawerOpen(true)}
                />
              )}
              {activeModule === 'agent-factory' && (
                <AgentFactory
                  agents={snapshot.agents}
                  approvals={snapshot.approvals}
                  onRefresh={fetchSnapshot}
                  onDecideApproval={handleDecideApproval}
                />
              )}
              {activeModule === 'data-lab' && (
                <DataLab
                  datasets={snapshot.datasets}
                  tokenizers={snapshot.tokenizers}
                  onRefresh={fetchSnapshot}
                />
              )}
              {activeModule === 'model-architecture' && (
                <ModelArchitectureLab
                  architectures={snapshot.architectures}
                  savedTokenizers={snapshot.tokenizers}
                  onRefresh={fetchSnapshot}
                />
              )}
              {activeModule === 'training-studio' && (
                <TrainingStudio
                  architectures={snapshot.architectures}
                  tokenizers={snapshot.tokenizers}
                  datasets={snapshot.datasets}
                  workers={snapshot.workers}
                  jobs={snapshot.trainingJobs}
                  onRefresh={fetchSnapshot}
                />
              )}
              {activeModule === 'model-registry' && (
                <ModelRegistry
                  models={snapshot.models}
                  evaluations={snapshot.evaluations}
                  onNavigate={setActiveModule}
                />
              )}
              {activeModule === 'inference-studio' && (
                <InferenceStudio
                  models={snapshot.models}
                  workers={snapshot.workers}
                  requests={snapshot.inferenceRequests}
                  onRefresh={fetchSnapshot}
                  onNavigate={setActiveModule}
                />
              )}
              {activeModule === 'medical-engines' && <MedicalEngines />}
              {activeModule === 'experiment-lab' && (
                <ExperimentLab
                  models={snapshot.models}
                  evaluations={snapshot.evaluations}
                  onRefresh={fetchSnapshot}
                />
              )}
              {activeModule === 'workflow-simulator' && <WorkflowSimulator />}
              {activeModule === 'api-center' && (
                <ApiCenter
                  deployments={snapshot.deployments}
                  models={snapshot.models}
                  onRefresh={fetchSnapshot}
                />
              )}
              {activeModule === 'settings-security' && (
                <SettingsSecurity
                  security={snapshot.security}
                  auditLogs={snapshot.recentAudit}
                  session={session}
                  onRefresh={fetchSnapshot}
                  onOpenAuth={() => setAuthModalOpen(true)}
                />
              )}
            </>
          ) : null}
        </main>
      </div>

      <TaskDrawer
        open={taskDrawerOpen}
        onClose={() => setTaskDrawerOpen(false)}
        approvals={snapshot?.approvals ?? []}
        tasks={snapshot?.tasks ?? []}
        recentErrors={snapshot?.recentErrors ?? []}
        onDecideApproval={handleDecideApproval}
      />

      <AuthModal
        open={authModalOpen}
        onClose={() => setAuthModalOpen(false)}
        session={session}
        onClaimAdmin={handleClaimAdmin}
        onLogin={handleLogin}
        onLogout={handleLogout}
      />
    </div>
  );
}

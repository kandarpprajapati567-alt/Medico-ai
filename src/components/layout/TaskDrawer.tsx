import React, { useState } from 'react';
import { X } from 'lucide-react';
import type { ApprovalRequest, OrchestrationTask } from '../../types/foundry';
import { DangerButton, PrimaryButton, StatusLabel, MetaRow } from '../common/UI';

export function TaskDrawer({
  open,
  onClose,
  approvals,
  tasks,
  recentErrors,
  onDecideApproval,
}: {
  open: boolean;
  onClose: () => void;
  approvals: ApprovalRequest[];
  tasks: OrchestrationTask[];
  recentErrors: { id: string; source: string; message: string; timestamp: string }[];
  onDecideApproval: (id: string, decision: 'approved' | 'rejected', note: string) => Promise<void>;
}) {
  const [busyId, setBusyId] = useState<string | null>(null);

  if (!open) return null;

  const pendingApprovals = approvals.filter((a) => a.status === 'pending');

  const handleDecision = async (id: string, decision: 'approved' | 'rejected') => {
    setBusyId(id);
    try {
      await onDecideApproval(id, decision, `Reviewed from global drawer`);
    } finally {
      setBusyId(null);
    }
  };

  return (
    <div className="fixed inset-0 z-50 flex justify-end" role="dialog" aria-label="Tasks and approvals">
      <div className="fixed inset-0 bg-black/65" onClick={onClose} aria-hidden="true" />
      <div className="relative z-10 w-full max-w-md bg-[#0F141C] border-l border-[#1F2837] h-full flex flex-col">
        <div className="flex items-center justify-between px-5 h-14 border-b border-[#1F2837] shrink-0">
          <h2 className="text-sm font-semibold text-[#E6ECF5]">Global Tasks & Approvals</h2>
          <button
            type="button"
            onClick={onClose}
            aria-label="Close drawer"
            className="p-1.5 rounded text-[#8A99B0] hover:text-white cursor-pointer"
          >
            <X className="w-4 h-4" />
          </button>
        </div>

        <div className="flex-1 overflow-y-auto p-5 space-y-6">
          {/* Pending human approvals */}
          <section className="space-y-3">
            <h3 className="text-xs font-semibold text-[#CBD5E1]">
              Pending Human Approvals ({pendingApprovals.length})
            </h3>
            {pendingApprovals.length === 0 ? (
              <p className="text-xs text-[#708199]">No high-impact actions waiting for approval.</p>
            ) : (
              pendingApprovals.map((apr) => (
                <div key={apr.id} className="p-3.5 rounded-md bg-[#141923] border border-[#2C394E] space-y-2.5">
                  <div className="flex items-start justify-between gap-2">
                    <span className="text-xs font-semibold text-[#E6ECF5]">{apr.title}</span>
                    <StatusLabel tone="warning" label={apr.riskLevel} />
                  </div>
                  <p className="text-xs text-[#9AA8BE] leading-relaxed">{apr.summary}</p>
                  <MetaRow items={[apr.category, apr.permission, apr.requestedByAgentId]} />
                  <div className="flex items-center gap-2 pt-1">
                    <PrimaryButton
                      disabled={busyId === apr.id}
                      onClick={() => handleDecision(apr.id, 'approved')}
                    >
                      Approve
                    </PrimaryButton>
                    <DangerButton
                      disabled={busyId === apr.id}
                      onClick={() => handleDecision(apr.id, 'rejected')}
                    >
                      Reject
                    </DangerButton>
                  </div>
                </div>
              ))
            )}
          </section>

          {/* Recent orchestration tasks */}
          <section className="space-y-3 pt-4 border-t border-[#1F2837]">
            <h3 className="text-xs font-semibold text-[#CBD5E1]">
              Recent Orchestration Runs ({tasks.length})
            </h3>
            {tasks.length === 0 ? (
              <p className="text-xs text-[#708199]">Submit a command in Command Center to start orchestration.</p>
            ) : (
              tasks.slice(0, 8).map((t) => (
                <div key={t.id} className="p-3 rounded-md bg-[#141923] border border-[#1F2837] space-y-1.5">
                  <div className="flex items-start justify-between gap-2">
                    <p className="text-xs font-medium text-[#E6ECF5] line-clamp-2">{t.command}</p>
                    <StatusLabel
                      tone={
                        t.status === 'completed'
                          ? 'nominal'
                          : t.status === 'failed' || t.status === 'rejected'
                            ? 'error'
                            : t.status === 'awaiting_approval'
                              ? 'warning'
                              : 'info'
                      }
                      label={t.status.replace('_', ' ')}
                    />
                  </div>
                  <MetaRow items={[`${t.subtasks.length} subtasks`, new Date(t.createdAt).toLocaleTimeString()]} />
                  {t.error && <p className="text-[11px] text-[#FCA5A5]">{t.error}</p>}
                </div>
              ))
            )}
          </section>

          {/* Recent errors */}
          {recentErrors.length > 0 && (
            <section className="space-y-2.5 pt-4 border-t border-[#1F2837]">
              <h3 className="text-xs font-semibold text-[#F87171]">
                Recent Errors ({recentErrors.length})
              </h3>
              {recentErrors.slice(0, 5).map((err) => (
                <div key={err.id} className="p-2.5 rounded bg-[#221216] border border-[#4D222A] text-xs space-y-1">
                  <div className="font-medium text-[#FCA5A5]">{err.source}</div>
                  <div className="text-[#E2B5BD] leading-relaxed">{err.message}</div>
                </div>
              ))}
            </section>
          )}
        </div>
      </div>
    </div>
  );
}

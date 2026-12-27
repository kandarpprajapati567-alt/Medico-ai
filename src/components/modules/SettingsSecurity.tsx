import React, { useState } from 'react';
import { Download, ShieldCheck } from 'lucide-react';
import type { AuditLogEntry, FoundryUserSession, SecuritySettings } from '../../types/foundry';
import { apiFetch } from '../../lib/apiClient';
import { ErrorBanner, Panel, PanelHeader, PrimaryButton, StatusLabel } from '../common/UI';

export function SettingsSecurity({
  security,
  auditLogs,
  session,
  onRefresh,
  onOpenAuth,
}: {
  security: SecuritySettings;
  auditLogs: AuditLogEntry[];
  session: FoundryUserSession | null;
  onRefresh: () => Promise<void>;
  onOpenAuth: () => void;
}) {
  const [error, setError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);

  const togglePolicy = async (key: keyof Pick<
    SecuritySettings,
    'enforcePatientConsentGate' | 'blockUnverifiedDeploys' | 'requireApprovalForTraining' | 'ayurvedaDomainSeparationStrict'
  >) => {
    setError(null);
    setNotice(null);
    try {
      await apiFetch('/api/settings/security', {
        method: 'PATCH',
        body: JSON.stringify({ [key]: !security[key] }),
      });
      await onRefresh();
      setNotice('Security policy updated and recorded in audit log.');
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to update policy.');
    }
  };

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h2 className="text-lg font-semibold text-[#E6ECF5]">Settings, Privacy & Security Governance</h2>
          <p className="text-xs text-[#8A99B0] mt-0.5">
            Role-based access controls, patient consent gates, encryption notes, audit logs, and production database schema.
          </p>
        </div>
        <a
          href="/api/artifacts/schema-sql"
          className="inline-flex items-center gap-2 px-3.5 py-2 rounded-md text-xs font-medium bg-[#19202D] border border-[#283447] text-[#E6ECF5] hover:bg-[#20293A] whitespace-nowrap"
        >
          <Download className="w-3.5 h-3.5 text-[#22D3EE]" aria-hidden="true" />
          Download schema.sql
        </a>
      </div>

      {error && <ErrorBanner message={error} onDismiss={() => setError(null)} />}
      {notice && (
        <div className="px-4 py-2.5 rounded-md bg-[#0E241E] border border-[#1D4E3F] text-xs text-[#6EE7B7]">
          {notice}
        </div>
      )}

      {/* Subtle architectural schematic card for healthcare safety posture */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
        <Panel className="lg:col-span-5 overflow-hidden">
          <div className="relative h-36 bg-[#0E131B]">
            <img
              src="/src/assets/images/medical_compute_schematic_1798357971054.jpg"
              alt="Optical quartz wafer etched grid schematic"
              referrerPolicy="no-referrer"
              className="w-full h-full object-cover opacity-70"
            />
            <div className="absolute inset-0 bg-gradient-to-t from-[#141923] via-[#141923]/30 to-transparent" />
            <div className="absolute bottom-3 left-5 right-5 flex items-center justify-between">
              <span className="text-sm font-semibold text-[#F1F5F9]">Operator Access & RBAC</span>
              <ShieldCheck className="w-4 h-4 text-[#22D3EE]" aria-hidden="true" />
            </div>
          </div>
          <div className="p-5 space-y-4 text-xs">
            <div className="space-y-1">
              <div className="text-[#8A99B0]">Session State</div>
              <StatusLabel
                tone={session?.authenticated ? 'nominal' : 'warning'}
                label={
                  session?.authenticated
                    ? `Signed in (${session.user?.role})`
                    : session?.adminClaimed
                      ? 'Unauthenticated · Sign in for admin actions'
                      : 'First-run setup available'
                }
              />
            </div>
            <p className="text-[#9AA8BE] leading-relaxed">
              Admin credentials are hashed server-side using salted <code className="font-mono text-[#CBD5E1]">scrypt</code>. Session tokens remain strictly in browser memory.
            </p>
            <PrimaryButton onClick={onOpenAuth}>
              {session?.authenticated
                ? 'Manage Active Session'
                : session?.adminClaimed
                  ? 'Sign In as Operator'
                  : 'Claim First-Run Admin Credentials'}
            </PrimaryButton>
          </div>
        </Panel>

        <Panel className="lg:col-span-7">
          <PanelHeader title="Healthcare AI Governance Policies" subtitle="Changes are audited and require operator auth once claimed." />
          <div className="divide-y divide-[#1F2837] text-xs">
            {[
              {
                key: 'enforcePatientConsentGate' as const,
                title: 'Enforce Patient Data Consent Gate',
                desc: 'Blocks training and JSONL export if patient-derived data lacks verified consent, de-identification, and legal review.',
              },
              {
                key: 'blockUnverifiedDeploys' as const,
                title: 'Block Unverified Deployments',
                desc: 'Requires both a verified GPU worker checkpoint and a clinician-approved evaluation before serving promotion.',
              },
              {
                key: 'requireApprovalForTraining' as const,
                title: 'Require Human Approval for Training Jobs',
                desc: 'Routes newly submitted training experiments through the approval queue before worker dispatch.',
              },
              {
                key: 'ayurvedaDomainSeparationStrict' as const,
                title: 'Strict Modern Medicine / Ayurveda Separation',
                desc: 'Preserves explicit domain labels across datasets, RAG chunks, and clinical decision-support outputs.',
              },
            ].map((item) => {
              const enabled = security[item.key];
              return (
                <div key={item.key} className="px-5 py-4 flex items-start justify-between gap-4">
                  <div className="space-y-0.5">
                    <div className="font-semibold text-[#E6ECF5]">{item.title}</div>
                    <p className="text-[#8A99B0] leading-relaxed">{item.desc}</p>
                  </div>
                  <button
                    type="button"
                    onClick={() => togglePolicy(item.key)}
                    className={`px-3 py-1.5 rounded text-xs font-medium whitespace-nowrap shrink-0 border transition-colors cursor-pointer ${
                      enabled
                        ? 'bg-[#0F2C24] border-[#1F614E] text-[#6EE7B7]'
                        : 'bg-[#19202D] border-[#2C394E] text-[#9AA8BE]'
                    }`}
                  >
                    {enabled ? 'Enabled' : 'Disabled'}
                  </button>
                </div>
              );
            })}
            <div className="px-5 py-3.5 text-[#8A99B0] flex flex-wrap justify-between gap-2">
              <span>Retention Policy: <strong className="font-mono text-[#E6ECF5]">{security.retentionDays} days</strong></span>
              <span>{security.encryptionInTransitNote}</span>
            </div>
          </div>
        </Panel>
      </div>

      {/* Audit Log Viewer */}
      <Panel>
        <PanelHeader title={`Immutable Audit Log (${auditLogs.length})`} subtitle="Chronological record of security, dataset, approval, and API events." />
        <div className="overflow-x-auto max-h-[420px]">
          <table className="w-full text-xs">
            <thead className="bg-[#0F141C] text-[#8A99B0] border-b border-[#1F2837]">
              <tr>
                <th className="text-left px-5 py-2.5 font-medium">Timestamp</th>
                <th className="text-left px-4 py-2.5 font-medium">Action</th>
                <th className="text-left px-4 py-2.5 font-medium">Actor</th>
                <th className="text-left px-4 py-2.5 font-medium">Details</th>
                <th className="text-left px-5 py-2.5 font-medium">Severity</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-[#1F2837]">
              {auditLogs.map((a) => (
                <tr key={a.id}>
                  <td className="px-5 py-2.5 font-mono tabular-nums text-[#8A99B0] whitespace-nowrap">
                    {new Date(a.timestamp).toLocaleString()}
                  </td>
                  <td className="px-4 py-2.5 font-mono text-[#E6ECF5] whitespace-nowrap">{a.action}</td>
                  <td className="px-4 py-2.5 text-[#9AA8BE] whitespace-nowrap">{a.actor}</td>
                  <td className="px-4 py-2.5 text-[#CBD5E1]">{a.details}</td>
                  <td className="px-5 py-2.5">
                    <StatusLabel
                      tone={a.severity === 'critical' ? 'error' : a.severity === 'warning' ? 'warning' : 'info'}
                      label={a.severity}
                    />
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </Panel>
    </div>
  );
}

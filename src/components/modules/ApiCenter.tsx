import React, { useEffect, useState } from 'react';
import { KeyRound, ShieldAlert } from 'lucide-react';
import type { ApiKeyRecord, ApiRequestLog, DeploymentTarget, ModelRegistryEntry } from '../../types/foundry';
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
  selectClass,
  StatusLabel,
} from '../common/UI';

export function ApiCenter({
  deployments,
  models,
  onRefresh,
}: {
  deployments: DeploymentTarget[];
  models: ModelRegistryEntry[];
  onRefresh: () => Promise<void>;
}) {
  const [keys, setKeys] = useState<ApiKeyRecord[]>([]);
  const [logs, setLogs] = useState<ApiRequestLog[]>([]);
  const [keyName, setKeyName] = useState('');
  const [rateLimit, setRateLimit] = useState(30);
  const [newKeyOnce, setNewKeyOnce] = useState<string | null>(null);
  const [promoteModelId, setPromoteModelId] = useState(models[0]?.id ?? '');
  const [error, setError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);

  const loadKeys = async () => {
    try {
      const res = await apiFetch<{ keys: ApiKeyRecord[]; logs: ApiRequestLog[] }>('/api/keys');
      setKeys(res.keys);
      setLogs(res.logs);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to load API keys.');
    }
  };

  useEffect(() => {
    void loadKeys();
  }, []);

  const handleMintKey = async (e: React.FormEvent) => {
    e.preventDefault();
    setError(null);
    setNewKeyOnce(null);
    try {
      const res = await apiFetch<{ key: ApiKeyRecord; plaintextOnce: string }>('/api/keys', {
        method: 'POST',
        body: JSON.stringify({
          name: keyName.trim(),
          scopes: ['drug:check', 'rag:search', 'medical:chat'],
          rateLimitPerMin: rateLimit,
        }),
      });
      setNewKeyOnce(res.plaintextOnce);
      setKeyName('');
      await loadKeys();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to create API key.');
    }
  };

  const handleRevoke = async (id: string) => {
    setError(null);
    try {
      await apiFetch(`/api/keys/${id}/revoke`, { method: 'POST' });
      await loadKeys();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to revoke key.');
    }
  };

  const handlePromote = async (depId: string) => {
    setError(null);
    setNotice(null);
    try {
      await apiFetch(`/api/deployments/${depId}/promote`, {
        method: 'POST',
        body: JSON.stringify({ modelId: promoteModelId }),
      });
      await onRefresh();
      setNotice('Deployment promoted after passing verification gates.');
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Deployment blocked by safety gate.');
    }
  };

  return (
    <div className="space-y-6">
      <div>
        <h2 className="text-lg font-semibold text-[#E6ECF5]">API & Deployment Center</h2>
        <p className="text-xs text-[#8A99B0] mt-0.5">
          Manage SHA-256 hashed API keys, rate limits, request telemetry, and evaluation-gated model deployments.
        </p>
      </div>

      {error && <ErrorBanner message={error} onDismiss={() => setError(null)} />}
      {notice && (
        <div className="px-4 py-2.5 rounded-md bg-[#0E241E] border border-[#1D4E3F] text-xs text-[#6EE7B7]">
          {notice}
        </div>
      )}
      {newKeyOnce && (
        <div className="p-4 rounded-md bg-[#122630] border border-[#1E5668] text-xs space-y-1.5">
          <div className="font-semibold text-[#67E8F9]">Copy your API key now (shown once — stored hashed on server)</div>
          <code className="block p-2 rounded bg-[#0B0E14] font-mono text-[#E6ECF5] break-all select-all">
            {newKeyOnce}
          </code>
        </div>
      )}

      {/* Deployment targets */}
      <Panel>
        <PanelHeader
          title="Serving Endpoints & Safety Gates"
          subtitle="Promoting a model requires a verified checkpoint AND clinician-approved evaluation."
          action={
            <select
              aria-label="Model candidate to promote"
              value={promoteModelId}
              onChange={(e) => setPromoteModelId(e.target.value)}
              className={`${selectClass} w-52`}
            >
              {models.map((m) => (
                <option key={m.id} value={m.id}>
                  {m.name} ({m.deploymentStatus === 'blueprint_untrained' ? 'blueprint' : 'ckpt'})
                </option>
              ))}
            </select>
          }
        />
        <div className="overflow-x-auto">
          <table className="w-full text-xs">
            <thead className="bg-[#0F141C] text-[#8A99B0] border-b border-[#1F2837]">
              <tr>
                <th className="text-left px-5 py-2.5 font-medium">Endpoint</th>
                <th className="text-left px-4 py-2.5 font-medium">Engine</th>
                <th className="text-left px-4 py-2.5 font-medium">Active Version</th>
                <th className="text-right px-4 py-2.5 font-medium">Rate Limit</th>
                <th className="text-left px-4 py-2.5 font-medium">Status</th>
                <th className="text-right px-5 py-2.5 font-medium">Action</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-[#1F2837]">
              {deployments.map((d) => (
                <tr key={d.id}>
                  <td className="px-5 py-3 font-mono text-[#22D3EE]">{d.endpoint}</td>
                  <td className="px-4 py-3 text-[#E6ECF5]">{d.engineName}</td>
                  <td className="px-4 py-3 font-mono text-[#9AA8BE]">{d.activeModelVersion}</td>
                  <td className="px-4 py-3 text-right font-mono tabular-nums text-[#CBD5E1]">{d.rateLimitPerMin}/min</td>
                  <td className="px-4 py-3">
                    <StatusLabel
                      tone={d.status === 'active' ? 'nominal' : 'warning'}
                      label={d.status === 'active' ? 'Active' : 'Gated'}
                    />
                  </td>
                  <td className="px-5 py-3 text-right">
                    <button
                      type="button"
                      onClick={() => handlePromote(d.id)}
                      className="inline-flex items-center gap-1 text-xs font-medium text-[#38BDF8] hover:underline cursor-pointer whitespace-nowrap"
                    >
                      <ShieldAlert className="w-3.5 h-3.5" aria-hidden="true" />
                      Promote
                    </button>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </Panel>

      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
        <Panel className="lg:col-span-5">
          <PanelHeader title="API Keys" subtitle="Send via x-medico-api-key header." />
          <div className="p-5 space-y-4">
            <form onSubmit={handleMintKey} className="space-y-3">
              <div>
                <FieldLabel htmlFor="key-name">Client Name</FieldLabel>
                <input id="key-name" required value={keyName} onChange={(e) => setKeyName(e.target.value)} placeholder="Staging Hospital App" className={inputClass} />
              </div>
              <div>
                <FieldLabel htmlFor="key-rl">Rate Limit (requests / min)</FieldLabel>
                <input id="key-rl" type="number" min={1} max={600} value={rateLimit} onChange={(e) => setRateLimit(Number(e.target.value) || 30)} className={`${inputClass} font-mono tabular-nums`} />
              </div>
              <PrimaryButton type="submit" className="w-full">
                <KeyRound className="w-3.5 h-3.5" aria-hidden="true" />
                Mint API Key
              </PrimaryButton>
            </form>

            <div className="divide-y divide-[#1F2837] pt-2">
              {keys.length === 0 ? (
                <p className="text-xs text-[#7D8DA6] py-2">No external client keys created yet.</p>
              ) : (
                keys.map((k) => (
                  <div key={k.id} className="py-3 flex items-center justify-between gap-2">
                    <div className="min-w-0">
                      <div className="text-xs font-medium text-[#E6ECF5]">{k.name}</div>
                      <MetaRow items={[`${k.keyPrefix}…`, `${k.rateLimitPerMin}/min`, `${k.usageCount} hits`]} />
                    </div>
                    {k.revoked ? (
                      <StatusLabel tone="error" label="Revoked" />
                    ) : (
                      <DangerButton onClick={() => handleRevoke(k.id)}>Revoke</DangerButton>
                    )}
                  </div>
                ))
              )}
            </div>
          </div>
        </Panel>

        <Panel className="lg:col-span-7">
          <PanelHeader title="Recent API Request Logs" subtitle="Live telemetry from /api/v1/* endpoints." />
          {logs.length === 0 ? (
            <EmptyState
              title="No API requests logged yet"
              description="Run a check in Medical Engines or Workflow Simulator to populate live request logs."
            />
          ) : (
            <div className="overflow-x-auto max-h-[380px]">
              <table className="w-full text-xs">
                <thead className="bg-[#0F141C] text-[#8A99B0] border-b border-[#1F2837]">
                  <tr>
                    <th className="text-left px-4 py-2 font-medium">Time</th>
                    <th className="text-left px-4 py-2 font-medium">Endpoint</th>
                    <th className="text-right px-4 py-2 font-medium">Status</th>
                    <th className="text-right px-4 py-2 font-medium">Latency</th>
                    <th className="text-left px-4 py-2 font-medium">Caller</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-[#1F2837] font-mono tabular-nums">
                  {logs.map((l) => (
                    <tr key={l.id}>
                      <td className="px-4 py-2 text-[#8A99B0]">{new Date(l.timestamp).toLocaleTimeString()}</td>
                      <td className="px-4 py-2 text-[#E6ECF5]">{l.endpoint}</td>
                      <td className={`px-4 py-2 text-right ${l.statusCode >= 400 ? 'text-[#F87171]' : 'text-[#34D399]'}`}>
                        {l.statusCode}
                      </td>
                      <td className="px-4 py-2 text-right text-[#CBD5E1]">{l.latencyMs}ms</td>
                      <td className="px-4 py-2 text-[#8A99B0]">{l.apiKeyPrefix ?? '-'}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </Panel>
      </div>
    </div>
  );
}

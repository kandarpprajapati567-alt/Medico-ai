import React, { useState } from 'react';
import { Download, Terminal } from 'lucide-react';
import type { EvaluationRun, ModelRegistryEntry, ModuleId } from '../../types/foundry';
import { formatParamCount } from '../../lib/architecture';
import { MetaRow, Panel, PanelHeader, SecondaryButton, StatusLabel } from '../common/UI';

export function ModelRegistry({
  models,
  evaluations,
  onNavigate,
}: {
  models: ModelRegistryEntry[];
  evaluations: EvaluationRun[];
  onNavigate?: (id: ModuleId) => void;
}) {
  const [selectedIds, setSelectedIds] = useState<string[]>(models.slice(0, 2).map((m) => m.id));

  const toggleCompare = (id: string) => {
    setSelectedIds((prev) =>
      prev.includes(id) ? prev.filter((x) => x !== id) : prev.length < 3 ? [...prev, id] : [...prev.slice(1), id]
    );
  };

  const compared = models.filter((m) => selectedIds.includes(m.id));

  return (
    <div className="space-y-6">
      <div>
        <h2 className="text-lg font-semibold text-[#E6ECF5]">Model Registry & Lineage</h2>
        <p className="text-xs text-[#8A99B0] mt-0.5">
          Models remain marked as untrained blueprints until a real GPU worker uploads a verified checkpoint with training metadata.
        </p>
      </div>

      <Panel>
        <PanelHeader
          title={`Registered Models (${models.length})`}
          subtitle="Select up to 3 entries to compare parameters, checkpoints, and evaluations side by side."
        />
        <div className="overflow-x-auto">
          <table className="w-full text-xs">
            <thead className="bg-[#0F141C] text-[#8A99B0] border-b border-[#1F2837]">
              <tr>
                <th className="text-left px-5 py-2.5 font-medium">Compare</th>
                <th className="text-left px-4 py-2.5 font-medium">Model / Version</th>
                <th className="text-left px-4 py-2.5 font-medium">Track</th>
                <th className="text-right px-4 py-2.5 font-medium">Parameters</th>
                <th className="text-right px-4 py-2.5 font-medium">Checkpoints</th>
                <th className="text-left px-4 py-2.5 font-medium">Status</th>
                <th className="text-right px-5 py-2.5 font-medium">Artifacts</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-[#1F2837]">
              {models.map((m) => {
                const verifiedCkpts = m.checkpoints.filter((c) => c.verified).length;
                const evalCount = evaluations.filter((e) => e.modelId === m.id).length;
                return (
                  <tr key={m.id} className="hover:bg-[#171E2B]">
                    <td className="px-5 py-3">
                      <input
                        type="checkbox"
                        aria-label={`Compare ${m.name}`}
                        checked={selectedIds.includes(m.id)}
                        onChange={() => toggleCompare(m.id)}
                      />
                    </td>
                    <td className="px-4 py-3">
                      <div className="font-semibold text-[#E6ECF5]">{m.name}</div>
                      <MetaRow items={[`v${m.version}`, m.license, `${evalCount} evals`]} />
                    </td>
                    <td className="px-4 py-3 text-[#9AA8BE] whitespace-nowrap">{m.track}</td>
                    <td className="px-4 py-3 text-right font-mono tabular-nums text-[#E6ECF5]">
                      {formatParamCount(m.parameterCount)}
                    </td>
                    <td className="px-4 py-3 text-right font-mono tabular-nums text-[#CBD5E1]">
                      {verifiedCkpts}
                    </td>
                    <td className="px-4 py-3">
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
                            ? 'Untrained blueprint'
                            : m.deploymentStatus.replace('_', ' ')
                        }
                      />
                    </td>
                    <td className="px-5 py-3 text-right whitespace-nowrap">
                      <a
                        href={`/api/architectures/${m.architectureId}/export?type=pytorch`}
                        className="inline-flex items-center gap-1 text-[#22D3EE] hover:underline font-medium mr-3"
                      >
                        <Download className="w-3 h-3" aria-hidden="true" />
                        PyTorch
                      </a>
                      <a
                        href={`/api/architectures/${m.architectureId}/export?type=config`}
                        className="inline-flex items-center gap-1 text-[#9AA8BE] hover:text-white"
                      >
                        config.json
                      </a>
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </Panel>

      {compared.length > 0 && (
        <Panel>
          <PanelHeader title="Side-by-Side Comparison" subtitle="Lineage, tokenizer, export readiness, and deployment gating." />
          <div
            className={`grid grid-cols-1 divide-y md:divide-y-0 md:divide-x divide-[#1F2837] ${
              compared.length === 1
                ? 'md:grid-cols-1'
                : compared.length === 2
                  ? 'md:grid-cols-2'
                  : 'md:grid-cols-3'
            }`}
          >
            {compared.map((m) => {
              const verifiedCkpts = m.checkpoints.filter((c) => c.verified);
              const approvedEval = evaluations.some(
                (e) => e.modelId === m.id && e.humanReview.status === 'approved'
              );
              return (
                <div key={m.id} className="p-5 space-y-3 text-xs">
                  <div>
                    <div className="text-sm font-semibold text-[#E6ECF5]">{m.name}</div>
                    <div className="font-mono text-[#6F8099]">{m.id}</div>
                  </div>
                  <div className="space-y-1.5 text-[#9AA8BE]">
                    <div>Track: <span className="text-[#E6ECF5]">{m.track}</span></div>
                    <div>Parameters: <span className="font-mono text-[#E6ECF5]">{m.parameterCount.toLocaleString()}</span></div>
                    <div>Tokenizer: <span className="font-mono text-[#E6ECF5]">{m.tokenizerVersion}</span></div>
                    <div>Datasets: <span className="font-mono text-[#E6ECF5]">{m.datasetVersions.length > 0 ? m.datasetVersions.join(', ') : 'none assigned'}</span></div>
                    <div>Formats: <span className="font-mono text-[#E6ECF5]">{m.exportFormats.join(' / ').toUpperCase()}</span></div>
                  </div>
                  <div className="pt-2 border-t border-[#1F2837] space-y-2">
                    <StatusLabel
                      tone={verifiedCkpts.length > 0 ? 'nominal' : 'warning'}
                      label={verifiedCkpts.length > 0 ? `${verifiedCkpts.length} verified checkpoint` : 'No verified checkpoint yet'}
                    />
                    {verifiedCkpts[0] && (
                      <div className="space-y-1 text-[11px] font-mono text-[#9AA8BE]">
                        <div>
                          sha256: {(verifiedCkpts[0].serverComputedSha256 ?? verifiedCkpts[0].sha256).slice(0, 18)}…
                        </div>
                        <div className="flex flex-wrap gap-3 font-sans">
                          <span className={verifiedCkpts[0].checksumVerifiedByServer ? 'text-[#6EE7B7]' : 'text-[#FBBF24]'}>
                            {verifiedCkpts[0].checksumVerifiedByServer
                              ? 'Server SHA-256 verified'
                              : 'Metadata only (unverified)'}
                          </span>
                          {verifiedCkpts[0].hasWeightsArtifact && (
                            <>
                              <a
                                href={`/api/artifacts/checkpoints/${verifiedCkpts[0].id}`}
                                className="text-[#22D3EE] hover:underline"
                              >
                                weights .pt
                              </a>
                              <a
                                href={`/api/artifacts/checkpoints/${verifiedCkpts[0].id}/manifest`}
                                className="text-[#9AA8BE] hover:text-white"
                              >
                                manifest
                              </a>
                            </>
                          )}
                        </div>
                      </div>
                    )}
                    <div>
                      <StatusLabel
                        tone={approvedEval ? 'nominal' : 'muted'}
                        label={approvedEval ? 'Clinician evaluation approved' : 'Pending clinician review'}
                      />
                    </div>
                    {onNavigate && verifiedCkpts.some((c) => c.hasWeightsArtifact && c.checksumVerifiedByServer) && (
                      <SecondaryButton onClick={() => onNavigate('inference-studio')} className="mt-1">
                        <Terminal className="w-3.5 h-3.5" aria-hidden="true" />
                        Open in Inference Studio
                      </SecondaryButton>
                    )}
                  </div>
                </div>
              );
            })}
          </div>
        </Panel>
      )}
    </div>
  );
}

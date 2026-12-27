import React from 'react';
import {
  Activity,
  Bot,
  Box,
  Cpu,
  Database,
  FlaskConical,
  GitBranch,
  KeyRound,
  LayoutDashboard,
  ShieldCheck,
  Stethoscope,
  Terminal,
  Workflow,
  X,
} from 'lucide-react';
import type { ModuleId } from '../../types/foundry';

interface NavGroup {
  label: string;
  items: { id: ModuleId; label: string; icon: React.ComponentType<{ className?: string }> }[];
}

export const NAV_GROUPS: NavGroup[] = [
  {
    label: 'Overview',
    items: [
      { id: 'command-center', label: 'Command Center', icon: LayoutDashboard },
      { id: 'agent-factory', label: 'Agent Factory', icon: Bot },
    ],
  },
  {
    label: 'Research & Models',
    items: [
      { id: 'data-lab', label: 'Data Lab', icon: Database },
      { id: 'model-architecture', label: 'Model Architecture', icon: GitBranch },
      { id: 'training-studio', label: 'Training Studio', icon: Cpu },
      { id: 'model-registry', label: 'Model Registry', icon: Box },
      { id: 'inference-studio', label: 'Inference Studio', icon: Terminal },
    ],
  },
  {
    label: 'Clinical Systems',
    items: [
      { id: 'medical-engines', label: 'Medical AI Engines', icon: Stethoscope },
      { id: 'experiment-lab', label: 'Experiment Lab', icon: FlaskConical },
      { id: 'workflow-simulator', label: 'Workflow Simulator', icon: Workflow },
    ],
  },
  {
    label: 'Platform',
    items: [
      { id: 'api-center', label: 'API Center', icon: KeyRound },
      { id: 'settings-security', label: 'Settings & Security', icon: ShieldCheck },
    ],
  },
];

export const ALL_NAV_ITEMS = NAV_GROUPS.flatMap((g) => g.items);

export function Sidebar({
  activeModule,
  onSelect,
  mobileOpen,
  onCloseMobile,
  pendingApprovals,
  connectedWorkers,
}: {
  activeModule: ModuleId;
  onSelect: (id: ModuleId) => void;
  mobileOpen: boolean;
  onCloseMobile: () => void;
  pendingApprovals: number;
  connectedWorkers: number;
}) {
  const content = (
    <div className="flex flex-col h-full bg-[#0F141C] border-r border-[#1F2837] w-[244px]">
      {/* Brand mark */}
      <div className="flex items-center justify-between px-5 h-16 border-b border-[#1F2837] shrink-0">
        <div className="flex items-center gap-2.5 min-w-0">
          <div className="w-7 h-7 rounded-md bg-[#122430] border border-[#1E4B5C] flex items-center justify-center shrink-0">
            <Activity className="w-4 h-4 text-[#22D3EE]" aria-hidden="true" />
          </div>
          <span className="text-[14px] font-bold tracking-tight text-[#E6ECF5] whitespace-nowrap truncate">
            MEDICO AI Foundry
          </span>
        </div>
        <button
          type="button"
          onClick={onCloseMobile}
          aria-label="Close navigation menu"
          className="lg:hidden p-1.5 rounded text-[#8A99B0] hover:text-white cursor-pointer"
        >
          <X className="w-4 h-4" />
        </button>
      </div>

      {/* Navigation groups */}
      <nav aria-label="Primary modules" className="flex-1 overflow-y-auto px-3 py-4 space-y-5">
        {NAV_GROUPS.map((group) => (
          <div key={group.label}>
            <div className="px-2.5 mb-1.5 text-[11px] font-medium text-[#63748C]">
              {group.label}
            </div>
            <div className="space-y-0.5">
              {group.items.map((item) => {
                const Icon = item.icon;
                const active = activeModule === item.id;
                return (
                  <button
                    key={item.id}
                    type="button"
                    onClick={() => {
                      onSelect(item.id);
                      onCloseMobile();
                    }}
                    aria-current={active ? 'page' : undefined}
                    className={`w-full flex items-center justify-between gap-2 px-2.5 py-2 rounded-md text-[13px] transition-colors whitespace-nowrap cursor-pointer ${
                      active
                        ? 'bg-[#172230] text-[#E6ECF5] font-semibold'
                        : 'text-[#9AA8BE] hover:text-[#E6ECF5] hover:bg-[#141B26] font-normal'
                    }`}
                  >
                    <span className="flex items-center gap-2.5 min-w-0 truncate">
                      <Icon
                        className={`w-4 h-4 shrink-0 ${active ? 'text-[#22D3EE]' : 'text-[#6D7E96]'}`}
                        aria-hidden="true"
                      />
                      <span className="truncate">{item.label}</span>
                    </span>
                    {item.id === 'agent-factory' && pendingApprovals > 0 && (
                      <span className="font-mono tabular-nums text-[11px] text-[#FBBF24]">
                        {pendingApprovals}
                      </span>
                    )}
                    {item.id === 'training-studio' && (
                      <span className="font-mono tabular-nums text-[11px] text-[#6F8099]">
                        {connectedWorkers}
                      </span>
                    )}
                  </button>
                );
              })}
            </div>
          </div>
        ))}
      </nav>

      {/* Honest compute footer */}
      <div className="px-4 py-3.5 border-t border-[#1F2837] shrink-0 text-[11px] text-[#7D8DA6] space-y-1">
        <div className="flex items-center justify-between">
          <span>GPU Workers</span>
          <span
            className={`font-mono tabular-nums ${
              connectedWorkers > 0 ? 'text-[#34D399]' : 'text-[#8A99B0]'
            }`}
          >
            {connectedWorkers} online
          </span>
        </div>
        <div className="text-[#5C6C84]">India · EN / HI · GU planned</div>
      </div>
    </div>
  );

  return (
    <>
      <aside className="hidden lg:block shrink-0 h-screen sticky top-0">{content}</aside>
      {mobileOpen && (
        <div className="fixed inset-0 z-50 lg:hidden flex">
          <div
            className="fixed inset-0 bg-black/70"
            onClick={onCloseMobile}
            aria-hidden="true"
          />
          <div className="relative z-10 h-full">{content}</div>
        </div>
      )}
    </>
  );
}

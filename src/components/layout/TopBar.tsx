import React from 'react';
import { Bell, Menu, UserCheck, UserCircle2 } from 'lucide-react';
import type { FoundryUserSession, ModuleId } from '../../types/foundry';
import { ALL_NAV_ITEMS } from './Sidebar';

export function TopBar({
  activeModule,
  onOpenMobileMenu,
  onOpenTasks,
  onOpenAuth,
  pendingApprovals,
  runningTasks,
  session,
}: {
  activeModule: ModuleId;
  onOpenMobileMenu: () => void;
  onOpenTasks: () => void;
  onOpenAuth: () => void;
  pendingApprovals: number;
  runningTasks: number;
  session: FoundryUserSession | null;
}) {
  const current = ALL_NAV_ITEMS.find((i) => i.id === activeModule);
  const badgeCount = pendingApprovals + runningTasks;

  return (
    <header className="sticky top-0 z-30 h-14 bg-[#0B0E14]/95 backdrop-blur border-b border-[#1F2837] px-4 lg:px-6 flex items-center justify-between gap-4">
      <div className="flex items-center gap-3 min-w-0">
        <button
          type="button"
          onClick={onOpenMobileMenu}
          aria-label="Open navigation menu"
          className="lg:hidden p-2 -ml-2 rounded-md text-[#9AA8BE] hover:text-white hover:bg-[#141923] cursor-pointer"
        >
          <Menu className="w-5 h-5" />
        </button>
        <div className="flex items-center gap-2 min-w-0 text-sm">
          <span className="hidden sm:inline text-[#6F8099] whitespace-nowrap shrink-0">Foundry</span>
          <span className="hidden sm:inline text-[#3D4B61]" aria-hidden="true">
            /
          </span>
          <h1 className="font-semibold text-[#E6ECF5] truncate whitespace-nowrap">
            {current?.label ?? 'Command Center'}
          </h1>
        </div>
      </div>

      <div className="flex items-center gap-2 shrink-0">
        <button
          type="button"
          onClick={onOpenTasks}
          aria-label="Open tasks and approvals drawer"
          className="inline-flex items-center gap-2 px-3 py-1.5 rounded-md text-xs font-medium bg-[#141923] border border-[#1F2837] text-[#CBD5E1] hover:bg-[#1A2130] whitespace-nowrap shrink-0 cursor-pointer transition-colors"
        >
          <Bell className="w-3.5 h-3.5 text-[#22D3EE]" aria-hidden="true" />
          <span className="hidden sm:inline">Tasks & Approvals</span>
          {badgeCount > 0 && (
            <span className="font-mono tabular-nums text-[#FBBF24]">{badgeCount}</span>
          )}
        </button>

        <button
          type="button"
          onClick={onOpenAuth}
          aria-label={session?.authenticated ? 'Operator account' : 'Sign in as operator'}
          className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-md text-xs font-medium bg-[#141923] border border-[#1F2837] text-[#CBD5E1] hover:bg-[#1A2130] whitespace-nowrap shrink-0 cursor-pointer transition-colors"
        >
          {session?.authenticated ? (
            <>
              <UserCheck className="w-3.5 h-3.5 text-[#34D399]" aria-hidden="true" />
              <span className="hidden sm:inline max-w-[120px] truncate">{session.user?.name}</span>
            </>
          ) : (
            <>
              <UserCircle2 className="w-3.5 h-3.5 text-[#8A99B0]" aria-hidden="true" />
              <span className="hidden sm:inline">Operator Sign In</span>
            </>
          )}
        </button>
      </div>
    </header>
  );
}

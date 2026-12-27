import React from 'react';
import { AlertTriangle, CheckCircle2, Info, MinusCircle, XCircle } from 'lucide-react';

export function Panel({
  children,
  className = '',
}: {
  children: React.ReactNode;
  className?: string;
}) {
  return (
    <div className={`bg-[#141923] border border-[#1F2837] rounded-lg ${className}`}>
      {children}
    </div>
  );
}

export function PanelHeader({
  title,
  subtitle,
  action,
}: {
  title: string;
  subtitle?: string;
  action?: React.ReactNode;
}) {
  return (
    <div className="flex flex-wrap sm:flex-nowrap items-start justify-between gap-3 px-5 py-4 border-b border-[#1F2837]">
      <div className="min-w-0 flex-1">
        <h3 className="text-[15px] font-semibold text-[#E6ECF5] tracking-tight">{title}</h3>
        {subtitle && <p className="mt-0.5 text-xs text-[#8A99B0]">{subtitle}</p>}
      </div>
      {action && <div className="flex items-center gap-2 shrink-0">{action}</div>}
    </div>
  );
}

export function PrimaryButton({
  children,
  onClick,
  type = 'button',
  disabled = false,
  className = '',
  title,
}: {
  children: React.ReactNode;
  onClick?: () => void;
  type?: 'button' | 'submit' | 'reset';
  disabled?: boolean;
  className?: string;
  title?: string;
}) {
  return (
    <button
      type={type}
      onClick={onClick}
      disabled={disabled}
      title={title}
      className={`inline-flex items-center justify-center gap-2 px-4 py-2 rounded-md text-xs font-semibold whitespace-nowrap shrink-0 bg-[#06B6D4] text-[#071017] hover:bg-[#22D3EE] disabled:opacity-45 disabled:cursor-not-allowed transition-colors cursor-pointer ${className}`}
    >
      {children}
    </button>
  );
}

export function SecondaryButton({
  children,
  onClick,
  type = 'button',
  disabled = false,
  className = '',
  title,
}: {
  children: React.ReactNode;
  onClick?: () => void;
  type?: 'button' | 'submit' | 'reset';
  disabled?: boolean;
  className?: string;
  title?: string;
}) {
  return (
    <button
      type={type}
      onClick={onClick}
      disabled={disabled}
      title={title}
      className={`inline-flex items-center justify-center gap-2 px-3.5 py-2 rounded-md text-xs font-medium whitespace-nowrap shrink-0 bg-[#19202D] text-[#D7E0EE] border border-[#283447] hover:bg-[#20293A] hover:border-[#35455E] disabled:opacity-45 disabled:cursor-not-allowed transition-colors cursor-pointer ${className}`}
    >
      {children}
    </button>
  );
}

export function DangerButton({
  children,
  onClick,
  disabled = false,
  className = '',
}: {
  children: React.ReactNode;
  onClick?: () => void;
  disabled?: boolean;
  className?: string;
}) {
  return (
    <button
      type="button"
      onClick={onClick}
      disabled={disabled}
      className={`inline-flex items-center justify-center gap-2 px-3.5 py-2 rounded-md text-xs font-medium whitespace-nowrap shrink-0 bg-[#2A161A] text-[#F87171] border border-[#5B252E] hover:bg-[#361B21] disabled:opacity-45 disabled:cursor-not-allowed transition-colors cursor-pointer ${className}`}
    >
      {children}
    </button>
  );
}

/**
 * Text-first semantic status indicator (never hue-only, never decorative pulsing dots).
 */
export function StatusLabel({
  tone,
  label,
}: {
  tone: 'nominal' | 'warning' | 'error' | 'info' | 'muted';
  label: string;
}) {
  const styles = {
    nominal: 'text-[#34D399]',
    warning: 'text-[#FBBF24]',
    error: 'text-[#F87171]',
    info: 'text-[#38BDF8]',
    muted: 'text-[#8A99B0]',
  }[tone];

  const Icon =
    tone === 'nominal'
      ? CheckCircle2
      : tone === 'warning'
        ? AlertTriangle
        : tone === 'error'
          ? XCircle
          : tone === 'info'
            ? Info
            : MinusCircle;

  return (
    <span className={`inline-flex items-center gap-1.5 text-xs font-medium whitespace-nowrap shrink-0 ${styles}`}>
      <Icon className="w-3.5 h-3.5 shrink-0" aria-hidden="true" />
      <span>{label}</span>
    </span>
  );
}

export function MetaRow({ items }: { items: Array<string | number | null | undefined> }) {
  const filtered = items.filter((i) => i !== null && i !== undefined && String(i).trim() !== '');
  return (
    <div className="flex flex-wrap items-center gap-x-2 gap-y-0.5 text-xs text-[#8A99B0] font-mono tabular-nums">
      {filtered.map((item, idx) => (
        <React.Fragment key={idx}>
          {idx > 0 && (
            <span className="text-[#45546B]" aria-hidden="true">
              ·
            </span>
          )}
          <span>{item}</span>
        </React.Fragment>
      ))}
    </div>
  );
}

export function EmptyState({
  title,
  description,
  action,
}: {
  title: string;
  description: string;
  action?: React.ReactNode;
}) {
  return (
    <div className="flex flex-col items-center justify-center text-center px-6 py-12">
      <p className="text-sm font-medium text-[#CBD5E1]">{title}</p>
      <p className="mt-1.5 text-xs text-[#8A99B0] max-w-md leading-relaxed">{description}</p>
      {action && <div className="mt-5">{action}</div>}
    </div>
  );
}

export function ErrorBanner({
  message,
  onDismiss,
}: {
  message: string;
  onDismiss?: () => void;
}) {
  return (
    <div
      role="alert"
      className="flex items-start justify-between gap-3 px-4 py-3 rounded-md bg-[#241317] border border-[#5B252E] text-xs text-[#FCA5A5]"
    >
      <div className="flex items-start gap-2.5">
        <AlertTriangle className="w-4 h-4 text-[#F87171] shrink-0 mt-0.5" aria-hidden="true" />
        <span className="leading-relaxed">{message}</span>
      </div>
      {onDismiss && (
        <button
          type="button"
          onClick={onDismiss}
          className="text-[#FCA5A5] hover:text-white whitespace-nowrap shrink-0 cursor-pointer"
        >
          Dismiss
        </button>
      )}
    </div>
  );
}

export function FieldLabel({
  htmlFor,
  children,
  hint,
}: {
  htmlFor?: string;
  children: React.ReactNode;
  hint?: string;
}) {
  return (
    <label htmlFor={htmlFor} className="block text-xs font-medium text-[#B8C4D6] mb-1.5">
      <span>{children}</span>
      {hint && <span className="ml-2 text-[#6F8099] font-normal">{hint}</span>}
    </label>
  );
}

export const inputClass =
  'w-full px-3 py-2 rounded-md text-xs bg-[#0E131B] border border-[#253042] text-[#E6ECF5] placeholder-[#5A6A82] focus:border-[#06B6D4] focus:outline-none transition-colors';

export const selectClass =
  'w-full px-3 py-2 rounded-md text-xs bg-[#0E131B] border border-[#253042] text-[#E6ECF5] focus:border-[#06B6D4] focus:outline-none transition-colors';

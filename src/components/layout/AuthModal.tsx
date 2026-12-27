import React, { useState } from 'react';
import { X } from 'lucide-react';
import type { FoundryUserSession } from '../../types/foundry';
import { DangerButton, ErrorBanner, FieldLabel, inputClass, PrimaryButton } from '../common/UI';

export function AuthModal({
  open,
  onClose,
  session,
  onClaimAdmin,
  onLogin,
  onLogout,
}: {
  open: boolean;
  onClose: () => void;
  session: FoundryUserSession | null;
  onClaimAdmin: (name: string, email: string, password: string) => Promise<void>;
  onLogin: (email: string, password: string) => Promise<void>;
  onLogout: () => Promise<void>;
}) {
  const [name, setName] = useState('');
  const [email, setEmail] = useState('');
  const [password, setPassword] = useState('');
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  if (!open) return null;

  const isClaimMode = !session?.adminClaimed && !session?.envOverrideActive;

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    setError(null);
    setBusy(true);
    try {
      if (isClaimMode) {
        await onClaimAdmin(name.trim(), email.trim(), password);
      } else {
        await onLogin(email.trim(), password);
      }
      setPassword('');
      onClose();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Authentication failed');
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center p-4" role="dialog" aria-label="Operator authentication">
      <div className="fixed inset-0 bg-black/70" onClick={onClose} aria-hidden="true" />
      <div className="relative z-10 w-full max-w-md bg-[#141923] border border-[#2C394E] rounded-lg overflow-hidden">
        <div className="flex items-center justify-between px-5 py-4 border-b border-[#1F2837]">
          <h2 className="text-sm font-semibold text-[#E6ECF5]">
            {session?.authenticated
              ? 'Active Operator Session'
              : isClaimMode
                ? 'First-Run Admin Setup'
                : 'Operator Sign In'}
          </h2>
          <button
            type="button"
            onClick={onClose}
            aria-label="Close modal"
            className="p-1 text-[#8A99B0] hover:text-white cursor-pointer"
          >
            <X className="w-4 h-4" />
          </button>
        </div>

        <div className="p-5 space-y-4">
          {session?.authenticated ? (
            <div className="space-y-4">
              <div className="text-xs text-[#9AA8BE] space-y-1">
                <p>
                  Signed in as <span className="text-[#E6ECF5] font-medium">{session.user?.name}</span>
                </p>
                <p className="font-mono text-[#7D8DA6]">
                  {session.user?.email} · role: {session.user?.role}
                </p>
                <p className="pt-2 text-[#7D8DA6]">
                  Session tokens are held strictly in memory and cleared automatically on page reload or sign-out.
                </p>
              </div>
              <DangerButton
                onClick={async () => {
                  await onLogout();
                  onClose();
                }}
              >
                Sign Out
              </DangerButton>
            </div>
          ) : (
            <form onSubmit={handleSubmit} className="space-y-4">
              <p className="text-xs text-[#9AA8BE] leading-relaxed">
                {isClaimMode
                  ? 'No admin passcode is currently configured. Claim first-run operator credentials (hashed server-side with scrypt) to lock API keys, approvals, deployments, and dataset deletion.'
                  : 'Sign in with your operator credentials to approve deployments, manage API keys, and change security policies.'}
              </p>

              {error && <ErrorBanner message={error} onDismiss={() => setError(null)} />}

              {isClaimMode && (
                <div>
                  <FieldLabel htmlFor="auth-name">Full Name</FieldLabel>
                  <input
                    id="auth-name"
                    required
                    value={name}
                    onChange={(e) => setName(e.target.value)}
                    placeholder="Dr. A. Sharma"
                    className={inputClass}
                  />
                </div>
              )}

              <div>
                <FieldLabel htmlFor="auth-email">Email</FieldLabel>
                <input
                  id="auth-email"
                  type="email"
                  required
                  value={email}
                  onChange={(e) => setEmail(e.target.value)}
                  placeholder="operator@medicoai.in"
                  className={inputClass}
                />
              </div>

              <div>
                <FieldLabel htmlFor="auth-password" hint={isClaimMode ? 'Min 8 characters' : undefined}>
                  Password / Passcode
                </FieldLabel>
                <input
                  id="auth-password"
                  type="password"
                  required
                  minLength={isClaimMode ? 8 : 1}
                  value={password}
                  onChange={(e) => setPassword(e.target.value)}
                  placeholder="Enter password"
                  className={inputClass}
                />
              </div>

              <div className="flex justify-end gap-2 pt-2">
                <PrimaryButton type="submit" disabled={busy}>
                  {busy ? 'Verifying...' : isClaimMode ? 'Claim Admin Access' : 'Sign In'}
                </PrimaryButton>
              </div>
            </form>
          )}
        </div>
      </div>
    </div>
  );
}

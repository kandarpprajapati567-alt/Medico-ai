import crypto from 'node:crypto';
import type { Request, Response, NextFunction } from 'express';
import { getStore, mutateStore } from './store';

export interface AuthSession {
  token: string;
  userId: string;
  name: string;
  email: string;
  role: 'admin' | 'researcher' | 'clinician' | 'viewer';
  expiresAt: number;
}

const activeSessions = new Map<string, AuthSession>();
const SESSION_TTL_MS = 1000 * 60 * 60 * 12; // 12 hours

export function hashPassword(password: string, salt?: string): { hash: string; salt: string } {
  const useSalt = salt ?? crypto.randomBytes(16).toString('hex');
  const derived = crypto.scryptSync(password, useSalt, 64).toString('hex');
  return { hash: derived, salt: useSalt };
}

export function verifyPassword(password: string, storedHash: string, salt: string): boolean {
  const derived = crypto.scryptSync(password, salt, 64);
  const storedBuf = Buffer.from(storedHash, 'hex');
  if (derived.length !== storedBuf.length) return false;
  return crypto.timingSafeEqual(derived, storedBuf);
}

export function hashApiKey(rawKey: string): string {
  return crypto.createHash('sha256').update(rawKey).digest('hex');
}

export function createSession(user: {
  id: string;
  name: string;
  email: string;
  role: 'admin' | 'researcher' | 'clinician' | 'viewer';
}): AuthSession {
  const token = crypto.randomBytes(32).toString('hex');
  const session: AuthSession = {
    token,
    userId: user.id,
    name: user.name,
    email: user.email,
    role: user.role,
    expiresAt: Date.now() + SESSION_TTL_MS,
  };
  activeSessions.set(token, session);
  return session;
}

export function revokeSession(token: string) {
  activeSessions.delete(token);
}

export function getEnvAdminPasscode(): string | null {
  const val = process.env.FOUNDRY_ADMIN_PASSCODE?.trim();
  return val && val.length > 0 ? val : null;
}

export function isAdminClaimed(): boolean {
  const store = getStore();
  return Boolean(store.adminCredential?.hash || getEnvAdminPasscode());
}

export function extractBearerToken(req: Request): string | null {
  const header = req.headers.authorization;
  if (!header || !header.startsWith('Bearer ')) return null;
  return header.slice(7).trim() || null;
}

export function resolveSession(req: Request): AuthSession | null {
  const token = extractBearerToken(req);
  if (!token) return null;
  const session = activeSessions.get(token);
  if (!session) return null;
  if (Date.now() > session.expiresAt) {
    activeSessions.delete(token);
    return null;
  }
  return session;
}

/**
 * Requires an authenticated operator session when admin credentials are configured/claimed,
 * or rejects unauthenticated writes to security-sensitive routes.
 */
export function requireOperator(req: Request, res: Response, next: NextFunction) {
  const session = resolveSession(req);
  if (!session) {
    res.status(401).json({
      error: isAdminClaimed()
        ? 'Operator sign-in required for this protected action.'
        : 'Claim operator access in Settings & Security before performing this protected action.',
      code: 'AUTH_REQUIRED',
    });
    return;
  }
  (req as Request & { session?: AuthSession }).session = session;
  next();
}

export function requireAdminOrSetupCheck(req: Request, res: Response, next: NextFunction) {
  const session = resolveSession(req);
  if (!session || (session.role !== 'admin' && session.role !== 'clinician')) {
    res.status(401).json({
      error: 'Administrator or Clinician Reviewer sign-in required.',
      code: 'AUTH_REQUIRED',
    });
    return;
  }
  (req as Request & { session?: AuthSession }).session = session;
  next();
}

export function getEnvWorkerToken(): string | null {
  const val = process.env.FOUNDRY_WORKER_TOKEN?.trim();
  return val && val.length > 0 ? val : null;
}

export function isWorkerAuthConfigured(): boolean {
  if (getEnvWorkerToken()) return true;
  const store = getStore();
  return store.apiKeys.some(
    (k) => !k.revoked && (k.scopes.includes('worker') || k.scopes.includes('*') || k.scopes.includes('all'))
  );
}

export function isLoopbackRequest(req: Request): boolean {
  const raw = req.socket?.remoteAddress || req.ip || '';
  const fwd = String(req.headers['x-forwarded-for'] || '').trim();
  // Never treat forwarded external proxy traffic as local loopback
  if (fwd) {
    const firstHop = fwd.split(',')[0].trim();
    return firstHop === '127.0.0.1' || firstHop === '::1' || firstHop === '::ffff:127.0.0.1';
  }
  return raw === '127.0.0.1' || raw === '::1' || raw === '::ffff:127.0.0.1';
}

function timingSafeStringMatch(a: string, b: string): boolean {
  const bufA = Buffer.from(a);
  const bufB = Buffer.from(b);
  if (bufA.length !== bufB.length) return false;
  return crypto.timingSafeEqual(bufA, bufB);
}

/**
 * Protects machine-to-machine worker and artifact endpoints via HTTPS Bearer token
 * (FOUNDRY_WORKER_TOKEN, a worker-scoped API key, or an active operator session).
 * Never disables auth globally; remote non-loopback requests without valid credentials get HTTP 401.
 */
export function requireWorkerAuth(req: Request, res: Response, next: NextFunction) {
  const bearer = extractBearerToken(req);

  if (bearer) {
    const envWorkerToken = getEnvWorkerToken();
    if (envWorkerToken && timingSafeStringMatch(bearer, envWorkerToken)) {
      next();
      return;
    }
    const session = resolveSession(req);
    if (session) {
      (req as Request & { session?: AuthSession }).session = session;
      next();
      return;
    }
    const hashed = hashApiKey(bearer);
    const keyRecord = getStore().apiKeys.find((k) => {
      if (k.revoked) return false;
      const scopeOk = k.scopes.includes('worker') || k.scopes.includes('*') || k.scopes.includes('all');
      return scopeOk && timingSafeStringMatch(k.hashedKey, hashed);
    });
    if (keyRecord) {
      next();
      return;
    }
    res.status(401).json({
      error: 'Invalid or revoked worker bearer credential.',
      code: 'WORKER_AUTH_INVALID',
    });
    return;
  }

  // Allow strictly local loopback traffic ONLY when no worker token/key and no admin credential are configured.
  if (!isWorkerAuthConfigured() && !isAdminClaimed() && isLoopbackRequest(req)) {
    next();
    return;
  }

  res.status(401).json({
    error: 'Worker authentication required. Supply Authorization: Bearer <FOUNDRY_WORKER_TOKEN or worker API key>.',
    code: 'WORKER_AUTH_REQUIRED',
  });
}

export function claimFirstRunAdmin(name: string, email: string, password: string): AuthSession {
  const store = getStore();
  if (store.adminCredential?.hash || getEnvAdminPasscode()) {
    throw new Error('Admin access has already been claimed or configured via environment variable.');
  }
  const { hash, salt } = hashPassword(password);
  const adminId = 'usr-admin-01';
  mutateStore((draft) => {
    draft.adminCredential = {
      id: adminId,
      name: name.trim() || 'Foundry Admin',
      email: email.trim() || 'admin@medicoai.local',
      hash,
      salt,
      role: 'admin',
      claimedAt: new Date().toISOString(),
    };
    draft.auditLogs.unshift({
      id: `aud-${Date.now()}`,
      timestamp: new Date().toISOString(),
      actor: email.trim() || 'admin@medicoai.local',
      role: 'admin',
      action: 'ADMIN_CREDENTIAL_CLAIMED',
      resource: 'settings/security',
      details: 'First-run operator credentials claimed using scrypt password hashing.',
      severity: 'critical',
    });
  });
  return createSession({
    id: adminId,
    name: name.trim() || 'Foundry Admin',
    email: email.trim() || 'admin@medicoai.local',
    role: 'admin',
  });
}

export function loginOperator(email: string, password: string): AuthSession | null {
  const envPass = getEnvAdminPasscode();
  if (envPass) {
    const a = Buffer.from(password);
    const b = Buffer.from(envPass);
    if (a.length === b.length && crypto.timingSafeEqual(a, b)) {
      return createSession({
        id: 'usr-env-admin',
        name: 'Environment Admin',
        email: email.trim() || 'admin@medicoai.local',
        role: 'admin',
      });
    }
    return null;
  }

  const store = getStore();
  const cred = store.adminCredential;
  if (!cred) return null;
  if (!verifyPassword(password, cred.hash, cred.salt)) return null;
  return createSession({
    id: cred.id,
    name: cred.name,
    email: cred.email,
    role: 'admin',
  });
}

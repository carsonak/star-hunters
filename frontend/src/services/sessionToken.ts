/**
 * Anonymous server-issued session token (`X-SH-Session`).
 *
 * The backend mints a signed token on the first API response that lacks a valid one. We keep
 * it in `sessionStorage` (per tab, no cookie) and echo it back so the cold-miss limiter can
 * give each browsing session its own bucket instead of lumping everyone behind one NAT IP.
 */
export const SESSION_HEADER = 'X-SH-Session';
const STORAGE_KEY = 'sh-session-token';

let memoryToken: string | null = null;

function storage(): Storage | null {
  try {
    return globalThis.sessionStorage ?? null;
  } catch {
    return null;
  }
}

/** Return the current session token, if one has been issued. */
export function getSessionToken(): string | null {
  if (memoryToken) return memoryToken;
  memoryToken = storage()?.getItem(STORAGE_KEY) ?? null;
  return memoryToken;
}

/** Adopt a token returned by the server (no-op when the response carries none). */
export function rememberSessionToken(res: Pick<Response, 'headers'>): void {
  const token = res.headers?.get?.(SESSION_HEADER);
  if (!token || token === memoryToken) return;
  memoryToken = token;
  try {
    storage()?.setItem(STORAGE_KEY, token);
  } catch {
    // Storage may be unavailable (private mode); the in-memory token still works.
  }
}

/** Merge the session header into request headers when a token is available. */
export function withSessionHeader(
  headers?: Record<string, string>,
): Record<string, string> | undefined {
  const token = getSessionToken();
  if (!token) return headers;
  return { ...headers, [SESSION_HEADER]: token };
}

/** Test helper: forget any cached token. */
export function resetSessionTokenForTests(): void {
  memoryToken = null;
  try {
    storage()?.removeItem(STORAGE_KEY);
  } catch {
    // ignore
  }
}

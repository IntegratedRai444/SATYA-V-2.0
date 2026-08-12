/**
 * Auth Store Re-export
 * Re-exports from store/authStore.ts to provide a single source of truth.
 * This prevents duplicate Zustand stores and ensures WebSocket auth stays in sync.
 */

export { useAuthStore, getSession, getUser, isAuthenticated, subscribeToAuth } from '../store/authStore';
export type { AuthState, AuthStore } from '../store/authStore';

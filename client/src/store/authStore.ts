import { create } from 'zustand';
import { User, Session } from '@supabase/supabase-js';
import { supabase } from '@/lib/supabaseSingleton';

interface AuthState {
  user: User | null;
  session: Session | null;
  loading: boolean;
  error: string | null;
  
  // Actions
  initialize: () => Promise<void>;
  signIn: (email: string, password: string) => Promise<void>;
  signUp: (email: string, password: string, metadata?: Record<string, unknown>) => Promise<void>;
  signOut: () => Promise<void>;
  clearError: () => void;
}

// Single auth listener flag to prevent race conditions
let authListenerSetup = false;
let isInitializing = false;

export const useAuthStore = create<AuthState>((set) => ({
  user: null,
  session: null,
  loading: true,
  error: null,

  initialize: async () => {
    // Prevent multiple initializations
    if (isInitializing || authListenerSetup) return;
    isInitializing = true;

    try {
      // Get initial session
      const { data: { session } } = await supabase.auth.getSession();
      
      if (!authListenerSetup) {
        // Set up single auth state listener
        authListenerSetup = true;
        supabase.auth.onAuthStateChange(
          (event, session) => {
            console.log(`[AUTH] State changed: ${event}`);
            set({ 
              user: session?.user ?? null, 
              session, 
              loading: false,
              error: null 
            });
          }
        );
      }

      // Set initial state
      set({ 
        user: session?.user ?? null, 
        session, 
        loading: false 
      });
    } catch (error) {
      set({ 
        error: error instanceof Error ? error.message : 'Failed to initialize auth',
        loading: false 
      });
    } finally {
      isInitializing = false;
    }
  },

  signIn: async (email: string, password: string) => {
    set({ loading: true, error: null });
    try {
      const { error } = await supabase.auth.signInWithPassword({ email, password });
      if (error) throw error;
      // Auth state change will update the store
    } catch (err) {
      set({ error: err instanceof Error ? err.message : 'Failed to sign in' });
    } finally {
      set({ loading: false });
    }
  },

  signUp: async (email: string, password: string, metadata?: Record<string, unknown>) => {
    set({ loading: true, error: null });
    try {
      const { error } = await supabase.auth.signUp({ 
        email, 
        password,
        options: { data: metadata }
      });
      if (error) throw error;
    } catch (err) {
      set({ error: err instanceof Error ? err.message : 'Failed to sign up' });
    } finally {
      set({ loading: false });
    }
  },

  signOut: async () => {
    set({ loading: true, error: null });
    try {
      const { error } = await supabase.auth.signOut();
      if (error) throw error;
      // Auth state change will update the store
    } catch (err) {
      set({ error: err instanceof Error ? err.message : 'Failed to sign out' });
    } finally {
      set({ loading: false });
    }
  },

  clearError: () => set({ error: null }),
}));

// Initialize auth store once on import
const initializeAuthStore = async () => {
  try {
    if (!authListenerSetup && !isInitializing) {
      const store = useAuthStore.getState();
      await store.initialize();
    }
  } catch (error) {
    console.error('Failed to initialize auth store:', error);
  }
};

// Initialize asynchronously to avoid blocking
initializeAuthStore();

// Additional exports for backward compatibility
export const getSession = () => useAuthStore.getState().session;
export const getUser = () => useAuthStore.getState().user;
export const isAuthenticated = () => !!useAuthStore.getState().session;
export const subscribeToAuth = (callback: (state: AuthState) => void) => {
  return useAuthStore.subscribe(callback);
};
export type { AuthState };
export { useAuthStore as AuthStore };

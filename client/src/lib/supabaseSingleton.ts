/**
 * Supabase Singleton Module
 * Ensures only one instance of Supabase client exists across the entire application
 */

// Console filter to suppress Supabase debug noise (scoped to Supabase only)
const originalConsoleLog = console.log;
const supabaseLogFilter = (...args: any[]) => {
  const msg = args?.[0]?.toString() ?? '';
  // Only filter known Supabase noise, let everything else through
  const isSupabaseNoise = msg.includes('GoTrueClient') || 
                           msg.includes('_acquireLock') || 
                           msg.includes('auto refresh token') || 
                           msg.includes('refreshSession') || 
                           msg.includes('No session');
  
  if (!isSupabaseNoise) {
    originalConsoleLog(...args);
  }
};

// Apply filter only in development
if (typeof window !== 'undefined' && import.meta.env.DEV) {
  console.log = supabaseLogFilter;
}

import { createClient } from '@supabase/supabase-js';
import type { Database } from '@/types/supabase.types';

// Extend Window interface for our custom property
declare global {
  interface Window {
    supabaseLogged?: boolean;
    _supabaseClientInstance?: ReturnType<typeof createClient<Database>>;
    _supabaseInitialized?: boolean;
  }
}

// Environment configuration
const supabaseUrl = import.meta.env.VITE_SUPABASE_URL;
const supabaseAnonKey = import.meta.env.VITE_SUPABASE_ANON_KEY;

// More graceful error handling
if (!supabaseUrl || !supabaseAnonKey) {
  console.error('❌ Missing Supabase environment variables:', {
    url: !!supabaseUrl,
    key: !!supabaseAnonKey
  });
  // FAIL FAST - No mock client allowed
  throw new Error('Supabase not configured. Please set VITE_SUPABASE_URL and VITE_SUPABASE_ANON_KEY environment variables.');
}

// Validate Supabase URL format
if (!supabaseUrl.includes('supabase.co')) {
  console.error('Invalid Supabase URL format:', supabaseUrl);
  throw new Error('Invalid Supabase URL. Please check your VITE_SUPABASE_URL environment variable.');
}

// Validate Supabase key format
// Key validation is handled by Supabase client

// Token refresh settings
const TOKEN_REFRESH_MARGIN = 5 * 60 * 1000; // 5 minutes before expiry
let refreshTimeout: ReturnType<typeof setTimeout> | null = null;

// Set up auth state change listener only once
let authListenerSetup = false;
function setupSessionManagement(client: ReturnType<typeof createClient<Database>>) {
  // Prevent multiple listeners
  if (authListenerSetup) {
    console.warn('Auth listener already setup, skipping duplicate initialization');
    return;
  }
  authListenerSetup = true;
  // Schedule token refresh before it expires
  function scheduleTokenRefresh(expiresAt: number | undefined) {
    if (!expiresAt) return;
    clearRefreshTimeout();
    
    const expiresInMs = expiresAt * 1000 - Date.now();
    const refreshInMs = Math.max(expiresInMs - TOKEN_REFRESH_MARGIN, 1000);
  
    if (refreshInMs > 0) {
      refreshTimeout = setTimeout(async () => {
        try {
          const { data, error } = await client.auth.refreshSession();
          if (error) throw error;
          if (data.session?.expires_at) {
            scheduleTokenRefresh(data.session.expires_at);
          }
        } catch (error) {
          console.error('Error refreshing session:', error);
          // Retry with exponential backoff
          setTimeout(() => scheduleTokenRefresh(expiresAt), 30000);
        }
      }, refreshInMs);
    }
  }

  // Clear any pending refresh
  function clearRefreshTimeout() {
    if (refreshTimeout) {
      clearTimeout(refreshTimeout);
      refreshTimeout = null;
    }
  }

  // Initialize session refresh on first load (simplified)
  if (typeof window !== 'undefined' && !window._supabaseInitialized) {
    client.auth.getSession().then(({ data: { session } }) => {
      if (session?.expires_at) {
        scheduleTokenRefresh(session.expires_at);
      }
    }).catch(error => {
      console.warn('Failed to get initial session:', error);
    });
  }
}

// Create and export singleton Supabase client
let supabaseClient: ReturnType<typeof createClient<Database>>;

if (supabaseUrl && supabaseAnonKey) {
  if (typeof window !== 'undefined' && window._supabaseInitialized && window._supabaseClientInstance) {
    supabaseClient = window._supabaseClientInstance;
  } else {
    supabaseClient = createClient<Database>(supabaseUrl, supabaseAnonKey, {
      auth: {
        persistSession: true,
        autoRefreshToken: false,
        detectSessionInUrl: true,
        debug: false,
      },
      global: {
        headers: {
          'x-application-name': 'satyaai-client',
          'x-client-version': '1.0.0',
        },
      },
      db: {
        schema: 'public',
      },
    });

    setupSessionManagement(supabaseClient);

    if (typeof window !== 'undefined') {
      window._supabaseInitialized = true;
      window._supabaseClientInstance = supabaseClient;
    }
  }
} else {
  throw new Error('Supabase not configured. Please set VITE_SUPABASE_URL and VITE_SUPABASE_ANON_KEY environment variables.');
}

if (typeof window !== 'undefined') {
  window._supabaseClientInstance = supabaseClient;
}

// Export singleton
export const supabase = supabaseClient;

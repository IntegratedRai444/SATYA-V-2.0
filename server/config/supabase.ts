/**
 * Supabase Configuration - DEPRECATED
 * This file is deprecated. Use server/lib/supabase.ts instead.
 * Keeping for backward compatibility during migration.
 */

import { config } from './environment';
import { Request, Response, NextFunction } from 'express';
import { createClient } from '@supabase/supabase-js';

// Re-export from centralized client with proper typing
export async function getSupabaseClient() {
  const { getSupabaseClient: client } = await import('../lib/supabase');
  return client();
}

export async function getUserFromJWT(authHeader: string | undefined) {
  const { getUserFromJWT } = await import('../lib/supabase');
  return await getUserFromJWT(authHeader);
}

export async function testSupabaseConnection() {
  const { testSupabaseConnection } = await import('../lib/supabase');
  return await testSupabaseConnection();
}

// Create a direct reference for backward compatibility
let supabaseAdminInstance: Awaited<ReturnType<typeof getSupabaseClient>> | null = null;
export async function getSupabaseAdmin() {
  if (!supabaseAdminInstance) {
    supabaseAdminInstance = await getSupabaseClient();
  }
  return supabaseAdminInstance;
}

// Legacy export name
export { getSupabaseAdmin as supabaseAdmin };

// Legacy configuration object
export const supabaseConfig = {
  url: config.SUPABASE_URL,
  anonKey: config.SUPABASE_ANON_KEY,
  serviceRoleKey: config.SUPABASE_SERVICE_ROLE_KEY,
  jwtSecret: config.SUPABASE_JWT_SECRET,
} as const;

// Legacy auth verification - re-export from centralized
export async function verifyAuthHeader(authHeader: string | undefined) {
  const { getUserFromJWT } = await import('../lib/supabase');
  const result = await getUserFromJWT(authHeader);
  return {
    valid: result.valid,
    user: result.user,
    error: result.error
  };
}

// Legacy middleware - re-export from centralized
export const requireAuth = async (req: Request, res: Response, next: NextFunction) => {
  const { getUserFromJWT } = await import('../lib/supabase');
  const authHeader = req.headers.authorization || req.headers.Authorization as string | undefined;
  const result = await getUserFromJWT(authHeader);
  
  if (!result.valid) {
    return res.status(401).json({ 
      success: false, 
      error: result.error || 'Not authenticated' 
    });
  }
  
  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  (req as any).user = result.user;
  next();
};

// Create a legacy anon client for compatibility (deprecated)
export const supabase = createClient(
  supabaseConfig.url,
  supabaseConfig.anonKey,
  {
    auth: {
      autoRefreshToken: false,
      persistSession: false,
      detectSessionInUrl: false,
    },
  }
);

// Legacy export
export default {
  supabase,
  get supabaseAdmin() { return getSupabaseClient(); },
  config: supabaseConfig,
  async testConnection() { 
    const { testSupabaseConnection } = await import('../lib/supabase');
    return await testSupabaseConnection(); 
  },
  verifyAuthHeader,
  requireAuth,
};

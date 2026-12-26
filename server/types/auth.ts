import { Request } from 'express';
import { SupabaseClient, User } from '@supabase/supabase-js';

// Custom user interface for authenticated requests
export interface AuthenticatedUser {
  id: string;
  email: string;
  role?: string;
  email_verified?: boolean;
  user_metadata?: Record<string, unknown>;
}

// Legacy AuthUser type (kept for compatibility with existing middleware)
export type AuthUser = {
  id: string;
  email: string;
  role: string;
  email_verified: boolean;
  user_metadata?: Record<string, unknown>;
};

// Type alias for convenience
export type AuthenticatedRequest = Request & {
  user?: AuthenticatedUser;
  supabase?: SupabaseClient;
  locals?: {
    requestId?: string;
    [key: string]: unknown;
  };
  rateLimit?: {
    limit: number;
    current: number;
    remaining: number;
    resetTime?: Date;
  };
};

// WebSocket authenticated request interface
export interface WebSocketAuthenticatedRequest {
  userId: string;
  username?: string;
  sessionId: string;
  ipAddress: string;
  token?: string;
  user?: User;
}

import { Request as ExpressRequest, Response, NextFunction } from 'express';
import { getSupabaseClient, getUserSupabaseClient, ensureUserExists } from '../lib/supabase';
import { logger } from '../config/logger';
import rateLimit from 'express-rate-limit';
import slowDown from 'express-slow-down';
import { z } from 'zod';
import { ZodError } from 'zod';
import { AuthenticatedRequest, AuthenticatedUser } from '../types/auth';
import { User } from '@supabase/supabase-js';
import { setInterval } from 'timers';

const supabase = getSupabaseClient();

// In-memory store for rate limiting when Redis is not available
class MemoryStore {
  private hits: Map<string, { count: number; resetTime: number }> = new Map();
  private windowMs: number;

  constructor(options: { windowMs: number }) {
    this.windowMs = options.windowMs;
  }

  async increment(key: string): Promise<{ totalHits: number; resetTime: Date }> {
    const now = Date.now();
    const resetTime = new Date(now + this.windowMs);
    
    const hit = this.hits.get(key);
    if (!hit || now > hit.resetTime) {
      this.hits.set(key, { count: 1, resetTime: now + this.windowMs });
      return { totalHits: 1, resetTime };
    }
    
    hit.count++;
    return { totalHits: hit.count, resetTime };
  }

  async decrement(key: string): Promise<void> {
    const hit = this.hits.get(key);
    if (hit) {
      hit.count = Math.max(0, hit.count - 1);
    }
  }

  async resetKey(key: string): Promise<void> {
    this.hits.delete(key);
  }
}

// Initialize rate limiting store
let rateLimitStore: MemoryStore;

// Create a function to initialize the rate limit store
const initializeRateLimitStore = async () => {
  // Use MemoryStore for now since Redis rate limiting has compatibility issues with Upstash
  logger.info('Using in-memory store for rate limiting (Redis compatibility issues with Upstash)');
  rateLimitStore = new MemoryStore({ windowMs: 15 * 60 * 1000 });
  return rateLimitStore;
};

// Initialize the store immediately and store the promise
const storePromise = initializeRateLimitStore();

// Auth state cache to prevent repeated Supabase calls with TTL
const authCache = new Map<string, { user: AuthenticatedUser; expires: number }>();
const CACHE_TTL = 5 * 60 * 1000; // 5 minutes

// Clear a specific token from the auth cache (used on logout)
export const clearAuthCache = (token: string | null): void => {
  if (!token) return;
  authCache.delete(token);
};

// FIXED: Convert Supabase User to AuthenticatedUser format
const convertToAuthenticatedUser = (user: User): AuthenticatedUser => ({
  id: user.id,
  email: user.email || '',
  role: user.user_metadata?.role as string || 'user',
  email_verified: !!user.email_confirmed_at,
  user_metadata: user.user_metadata || {}
});

// FIXED: Supabase token validation function
export const validateSupabaseToken = async (token: string): Promise<AuthenticatedUser | null> => {
  try {
    const { data: { user }, error } = await supabase.auth.getUser(token);
    
    if (error || !user) {
      return null;
    }
    
    ensureUserExists(
      user.id,
      user.email,
      (user.user_metadata?.full_name || user.user_metadata?.name) as string | undefined
    ).catch(() => {});

    return convertToAuthenticatedUser(user);
  } catch (error) {
    logger.error('Supabase token validation error:', error);
    return null;
  }
};

// FIXED: Extract token from Authorization header
const extractTokenFromHeader = (authHeader?: string): string | null => {
  if (!authHeader) return null;
  
  // Support both "Bearer token" and direct token formats
  if (authHeader.startsWith('Bearer ')) {
    return authHeader.slice(7);
  }
  
  return authHeader;
};

// Cleanup expired cache entries
const cleanupAuthCache = () => {
  const now = Date.now();
  for (const [key, value] of authCache.entries()) {
    if (now > value.expires) {
      authCache.delete(key);
    }
  }
};

// Schedule cleanup every minute
if (typeof setInterval !== 'undefined') {
  setInterval(cleanupAuthCache, 60 * 1000);
}

// Rate limiting configuration - Adjusted for better user experience
const RATE_LIMIT_WINDOW_MS = 15 * 60 * 1000; // 15 minutes
const MAX_REQUESTS_PER_WINDOW = 1000; // Increased for development/testing
const MAX_AUTH_REQUESTS = 50; // Auth-specific endpoints - more reasonable for testing
const MAX_REFRESH_REQUESTS = 10; // Refresh token requests per window - increased

// Create rate limiters as functions that return the configured middleware
const createRateLimiters = async () => {
  const store = await storePromise;
  
  // Main rate limiter for all requests
  const apiRateLimiter = rateLimit({
    windowMs: RATE_LIMIT_WINDOW_MS,
    max: MAX_REQUESTS_PER_WINDOW,
    store: store,
    skip: (req: ExpressRequest) => {
      // Skip rate limiting for health checks, static files, and test endpoints
      return req.path === '/health' || 
             req.path.startsWith('/static/') || 
             req.path.startsWith('/api/v2/test') ||
             req.path.includes('test-analysis');
    },
    keyGenerator: (req) => {
      return (req.ip || 'unknown') + ':' + (req.user?.id || 'anonymous');
    },
    handler: (req: ExpressRequest, res: Response) => {
      res.status(429).json({
        success: false,
        code: 'RATE_LIMIT_EXCEEDED',
        message: 'Too many requests, please try again later.',
        retryAfter: Math.ceil(RATE_LIMIT_WINDOW_MS / 1000)
      });
    }
  });

  const authRateLimiter = rateLimit({
    windowMs: RATE_LIMIT_WINDOW_MS,
    max: MAX_AUTH_REQUESTS,
    message: 'Too many authentication attempts, please try again later.',
    standardHeaders: true,
    legacyHeaders: false,
    store: store,
    keyGenerator: (req: ExpressRequest) => {
      // Include both IP and email if available for auth endpoints
      const identifier = req.body?.email || 'unknown';
      return `auth:${req.ip || 'unknown'}:${identifier}`;
    },
    skip: (req) => {
      // Skip rate limiting for password reset requests and test endpoints
      return req.path.includes('reset-password') || 
             req.path.includes('test-analysis') ||
             req.path.startsWith('/api/v2/test');
    },
    handler: (req: ExpressRequest, res: Response) => {
      res.status(429).json({
        success: false,
        code: 'AUTH_RATE_LIMIT_EXCEEDED',
        message: 'Too many authentication attempts, please try again later.',
        retryAfter: Math.ceil(RATE_LIMIT_WINDOW_MS / 1000)
      });
    }
  });

  // Dedicated rate limiter for refresh tokens
  const refreshTokenRateLimiter = rateLimit({
    windowMs: RATE_LIMIT_WINDOW_MS,
    max: MAX_REFRESH_REQUESTS,
    message: 'Too many refresh token attempts, please try again later.',
    standardHeaders: true,
    legacyHeaders: false,
    store: store,
    keyGenerator: (req: ExpressRequest) => {
      // Use IP + user ID if available, otherwise just IP
      const userId = req.user?.id || 'anonymous';
      const refreshToken = req.body?.refresh_token || 'none';
      return `refresh:${req.ip || 'unknown'}:${userId}:${refreshToken.substring(0, 10)}`;
    },
    handler: (req: ExpressRequest, res: Response) => {
      const retryAfter = Math.ceil(RATE_LIMIT_WINDOW_MS / 1000);
      res.status(429).json({
        success: false,
        code: 'REFRESH_RATE_LIMIT_EXCEEDED',
        message: `Too many refresh attempts. Please try again in ${retryAfter} seconds.`,
        retryAfter
      });
    }
  });

  return {
    apiRateLimiter,
    authRateLimiter,
    refreshTokenRateLimiter
  };
};

// Initialize rate limiters
let rateLimiters: Awaited<ReturnType<typeof createRateLimiters>>;

// Export rate limiters with initialization
export const getRateLimiters = async () => {
  if (!rateLimiters) {
    rateLimiters = await createRateLimiters();
  }
  return rateLimiters;
};

// Export rate limiters with initialization wrapper
export const apiLimiter = async (req: ExpressRequest, res: Response, next: NextFunction) => {
  const { apiRateLimiter } = await getRateLimiters();
  return apiRateLimiter(req as unknown as Parameters<typeof apiRateLimiter>[0], res, next);
};

export const loginLimiter = async (req: ExpressRequest, res: Response, next: NextFunction) => {
  const { authRateLimiter } = await getRateLimiters();
  return authRateLimiter(req as unknown as Parameters<typeof authRateLimiter>[0], res, next);
};

export const refreshTokenLimiter = async (req: ExpressRequest, res: Response, next: NextFunction) => {
  const { refreshTokenRateLimiter } = await getRateLimiters();
  return refreshTokenRateLimiter(req as unknown as Parameters<typeof refreshTokenRateLimiter>[0], res, next);
};

// Slow down for brute force protection
export const speedLimiter = slowDown({
  windowMs: 5 * 60 * 1000, // 5 minutes
  delayAfter: 3, // Allow 3 requests per 5 minutes, then...
  delayMs: () => 1000, // Add 1 second of delay per request above delayAfter
  validate: { delayMs: false } // Disable validation warning
});

// Helper function to safely validate user authentication
export const validateAuth = (req: AuthenticatedRequest, res: Response): boolean => {
  if (!req.user || !req.user.id) {
    res.status(401).json({ 
      success: false, 
      error: "Unauthorized" 
    });
    return false;
  }
  return true;
};

// Helper function to get safe user ID
export const getUserId = (req: AuthenticatedRequest): string | null => {
  return req.user?.id || null;
};

// Authentication middleware
export const authenticateToken = async (req: AuthenticatedRequest, res: Response, next: NextFunction) => {
  try {
    const authHeader = req.headers.authorization;
    const token = extractTokenFromHeader(authHeader);
    
    if (!token) {
      return res.status(401).json({
        success: false,
        error: "Access token required",
        code: "TOKEN_REQUIRED"
      });
    }

    // Check cache first
    const cached = authCache.get(token);
    const now = Date.now();
    
    if (cached && now < cached.expires) {
      req.user = cached.user;
      return next();
    }

    // Validate token with Supabase
    const user = await validateSupabaseToken(token);
    
    if (!user) {
      return res.status(401).json({
        success: false,
        error: "Invalid or expired token",
        code: "TOKEN_INVALID"
      });
    }

    // Cache the result
    authCache.set(token, { user, expires: now + CACHE_TTL });
    req.user = user;

    // Attach a user-scoped Supabase client (respects RLS) for this request
    try {
      req.supabase = getUserSupabaseClient(token);
    } catch {
      req.supabase = getSupabaseClient(); // fallback to admin client
    }

    next();
  } catch (error) {
    logger.error('Authentication error:', error);
    return res.status(500).json({
      success: false,
      error: "Authentication failed",
      code: "AUTH_ERROR"
    });
  }
};

// Optional authentication middleware (doesn't fail if no token)
export const optionalAuth = async (req: AuthenticatedRequest, res: Response, next: NextFunction) => {
  try {
    const authHeader = req.headers.authorization;
    const token = extractTokenFromHeader(authHeader);
    
    if (token) {
      // Check cache first
      const cached = authCache.get(token);
      const now = Date.now();
      
      if (cached && now < cached.expires) {
        req.user = cached.user;
        return next();
      }

      // Try to validate token
      const user = await validateSupabaseToken(token);
      
      if (user) {
        // Cache the result
        authCache.set(token, { user, expires: now + CACHE_TTL });
        req.user = user;

        // Attach a user-scoped Supabase client (respects RLS)
        try {
          req.supabase = getUserSupabaseClient(token);
        } catch {
          req.supabase = getSupabaseClient();
        }
      }
    }
    
    next();
  } catch (error) {
    logger.warn('Optional authentication error (continuing):', error);
    next(); // Continue without authentication on error
  }
};

// Role-based access control
export const requireRole = (roles: string | string[]) => {
  return (req: AuthenticatedRequest, res: Response, next: NextFunction) => {
    if (!validateAuth(req, res)) return;

    const allowedRoles = Array.isArray(roles) ? roles : [roles];
    const userRole = req.user?.role || 'user';
    
    if (!allowedRoles.includes(userRole)) {
      return res.status(403).json({
        success: false,
        error: "Insufficient permissions",
        code: "INSUFFICIENT_PERMISSIONS",
        required: allowedRoles,
        current: userRole
      });
    }
    
    next();
  };
};

// Admin-only middleware
export const requireAdmin = requireRole(['admin', 'superadmin']);

// Self or admin middleware (users can access their own data or admins can access any)
export const requireSelfOrAdmin = (req: AuthenticatedRequest, res: Response, next: NextFunction) => {
  if (!validateAuth(req, res)) return;

  const userId = req.user?.id;
  const targetUserId = req.params.id || req.params.userId || req.body.userId;
  
  // Allow if user is accessing their own data or is an admin
  if (userId === targetUserId || (req.user?.role === 'admin') || (req.user?.role === 'superadmin')) {
    return next();
  }
  
  return res.status(403).json({
    success: false,
    error: "Access denied",
    code: "ACCESS_DENIED"
  });
};

// Email verification middleware
export const requireEmailVerified = (req: AuthenticatedRequest, res: Response, next: NextFunction) => {
  if (!validateAuth(req, res)) return;

  if (!req.user?.email_verified) {
    return res.status(403).json({
      success: false,
      error: "Email verification required",
      code: "EMAIL_NOT_VERIFIED"
    });
  }
  
  next();
};

// Request validation middleware
export const validateRequest = (schema: z.ZodSchema) => {
  return (req: ExpressRequest, res: Response, next: NextFunction) => {
    try {
      schema.parse(req.body);
      next();
    } catch (error) {
      if (error instanceof ZodError) {
        return res.status(400).json({
          success: false,
          error: "Validation failed",
          code: "VALIDATION_ERROR",
          details: error.issues.map((err: z.ZodIssue) => ({
            field: err.path.join('.'),
            message: err.message
          }))
        });
      }
      
      return res.status(400).json({
        success: false,
        error: "Invalid request data",
        code: "INVALID_REQUEST"
      });
    }
  };
};

// Export all middleware for easy importing
export default {
  authenticateToken,
  optionalAuth,
  requireRole,
  requireAdmin,
  requireSelfOrAdmin,
  requireEmailVerified,
  validateRequest,
  validateAuth,
  getUserId,
  apiLimiter,
  loginLimiter,
  refreshTokenLimiter,
  speedLimiter
};

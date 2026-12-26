import * as dotenv from 'dotenv';
import express, { Request, Response, NextFunction } from 'express';
import { createServer } from 'http';
import path from 'path';
import cookieParser from 'cookie-parser';
import { setInterval } from 'timers';
import webSocketManager from './services/websocket-manager';
import { routes } from './routes';

import healthRouter from './routes/health';
import { reconcileStaleJobs, cleanupRunningJobs } from './startup/reconcileJobs';
import globalErrorHandlers from './config/global-error-handlers';
import { sanitizeInput } from './middleware/validation';
import { logger, createRequestLogger } from './config/logger';
import axios from 'axios';
import { getSupabaseClient } from './lib/supabase';

// Load environment variables
dotenv.config({ path: path.resolve(process.cwd(), '.env') });

// 🔴 CRITICAL: Validate environment variables at startup
import { validateEnvironment } from './utils/env-validator';
try {
  validateEnvironment();
} catch (error) {
  console.error('❌ ENVIRONMENT VALIDATION FAILED - SERVER CANNOT START');
  console.error('Please fix the environment configuration and restart');
  process.exit(1);
}

// GLOBAL PROMISE SAFETY: Setup global error handlers before server start
globalErrorHandlers.setup();

const app = express();
const port = process.env.PORT || 5001;

// Trust proxy for production environments (Render, Vercel, Cloudflare, Nginx)
app.set('trust proxy', 1);

// Universal CORS middleware - strict allowlist, no origin reflection
const allowedOrigins = (process.env.CORS_ORIGINS || process.env.CORS_ORIGIN || 'http://localhost:3000,http://localhost:5173,http://127.0.0.1:3000,http://127.0.0.1:5173')
  .split(',')
  .map(o => o.trim())
  .filter(Boolean);

const isAllowedOrigin = (origin: string): boolean => {
  if (process.env.NODE_ENV === 'development') return true;
  return allowedOrigins.includes(origin);
};

app.use((req: Request, res: Response, next: NextFunction) => {
  const origin = req.headers.origin;

  if (origin && isAllowedOrigin(origin)) {
    res.header('Access-Control-Allow-Origin', origin);
    res.header('Access-Control-Allow-Credentials', 'true');
    res.header('Vary', 'Origin');
  }

  res.header('Access-Control-Allow-Methods', 'GET, POST, PUT, DELETE, PATCH, OPTIONS, HEAD');
  res.header('Access-Control-Allow-Headers', 'Content-Type, Authorization, X-Requested-With, x-request-id, x-csrf-token, x-api-version, Cookie, Accept, Origin, Cache-Control, Pragma');
  res.header('Access-Control-Expose-Headers', 'Set-Cookie, x-response-time');

  if (req.method === 'OPTIONS') {
    res.status(204).end();
    return;
  }

  next();
});

// Explicit OPTIONS wildcard handler
app.options('/{*any}', (req: Request, res: Response) => {
  const origin = req.headers.origin;
  if (origin && isAllowedOrigin(origin)) {
    res.header('Access-Control-Allow-Origin', origin);
    res.header('Access-Control-Allow-Credentials', 'true');
    res.header('Vary', 'Origin');
  }
  res.header('Access-Control-Allow-Methods', 'GET, POST, PUT, DELETE, PATCH, OPTIONS, HEAD');
  res.header('Access-Control-Allow-Headers', 'Content-Type, Authorization, X-Requested-With, x-request-id, x-csrf-token, x-api-version, Cookie, Accept, Origin, Cache-Control, Pragma');
  res.header('Access-Control-Expose-Headers', 'Set-Cookie, x-response-time');
  res.status(204).end();
});

// 🔥 FIX 5 — Memory Hard Floor: Add memory monitoring
const HARD_LIMIT_MB = 4096; // 4GB hard cap
const WARNING_LIMIT_MB = 3072; // 3GB warning threshold

// Memory monitoring function with improved management
const checkMemoryUsage = () => {
  const memUsage = process.memoryUsage();
  const rssMB = memUsage.rss / 1024 / 1024;
  const heapUsedMB = memUsage.heapUsed / 1024 / 1024;
  const heapTotalMB = memUsage.heapTotal / 1024 / 1024;
  const externalMB = memUsage.external / 1024 / 1024;
  
  // Log memory usage metrics
  if (rssMB > WARNING_LIMIT_MB) {
    logger.warn('[MEMORY] High memory usage detected', {
      rss: `${rssMB.toFixed(2)}MB`,
      heapUsed: `${heapUsedMB.toFixed(2)}MB`,
      heapTotal: `${heapTotalMB.toFixed(2)}MB`,
      external: `${externalMB.toFixed(2)}MB`,
      warning: WARNING_LIMIT_MB,
      hard: HARD_LIMIT_MB
    });
  }
  
  if (rssMB > HARD_LIMIT_MB) {
    logger.error('[MEMORY] HARD MEMORY CAP REACHED', {
      rss: `${rssMB.toFixed(2)}MB`,
      heapUsed: `${heapUsedMB.toFixed(2)}MB`,
      heapTotal: `${heapTotalMB.toFixed(2)}MB`,
      external: `${externalMB.toFixed(2)}MB`,
      limit: `${HARD_LIMIT_MB}MB`
    });
    
    // Trigger emergency cleanup
    logger.error('[MEMORY] Triggering emergency cleanup due to memory pressure');
    
    // Force garbage collection if available
    if (global.gc) {
      logger.info('[MEMORY] Forcing garbage collection');
      global.gc();
      
      // Check memory after GC
      setTimeout(() => {
        const afterGC = process.memoryUsage();
        const afterGCMB = afterGC.rss / 1024 / 1024;
        logger.info('[MEMORY] Memory after garbage collection', {
          before: `${rssMB.toFixed(2)}MB`,
          after: `${afterGCMB.toFixed(2)}MB`,
          freed: `${(rssMB - afterGCMB).toFixed(2)}MB`
        });
      }, 1000);
    }
    
    // In production, initiate graceful shutdown if memory is still critical
    if (process.env.NODE_ENV === 'production') {
      logger.error('[MEMORY] Memory limit exceeded in production - initiating graceful shutdown');
      setTimeout(() => {
        process.exit(1);
      }, 5000); // Give 5 seconds for cleanup
    }
  }
};

// Check memory every 30 seconds
setInterval(checkMemoryUsage, 30000);

// Body parsing middleware
app.use(cookieParser());
app.use(express.json({ limit: '50mb' }));
app.use(express.urlencoded({ extended: true, limit: '50mb' }));

// Input sanitization middleware
app.use(sanitizeInput);

// Performance monitoring middleware
app.use((req: Request, res: Response, next: NextFunction) => {
  const start = Date.now();
  
  // Add response time header (before sending)
  const originalSend = res.send;
  res.send = function(data) {
    const duration = Date.now() - start;
    res.setHeader('x-response-time', `${duration}ms`);
    
    // Log slow requests
    if (duration > 1000) {
      logger.warn(`Slow request detected: ${req.method} ${req.originalUrl} took ${duration}ms`);
    }
    
    return originalSend.call(this, data);
  };
  
  next();
});

// Request logging middleware (SECURITY: Disabled in production)
if (process.env.NODE_ENV === 'development') {
  app.use((req, res, next) => {
    console.log('🔍 REQUEST DEBUG', {
      path: req.path,
      method: req.method,
      headers: req.headers,
      cookies: req.cookies,
      rawCookies: req.headers.cookie
    });
    next();
  });
}

app.use(createRequestLogger());

// Security headers middleware
app.use((req: Request, res: Response, next: NextFunction) => {
  // Prevent clickjacking
  res.setHeader('X-Frame-Options', 'DENY');
  
  // Prevent MIME type sniffing
  res.setHeader('X-Content-Type-Options', 'nosniff');
  
  // Enable XSS protection
  res.setHeader('X-XSS-Protection', '1; mode=block');
  
  // Force HTTPS in production
  if (process.env.NODE_ENV === 'production') {
    res.setHeader('Strict-Transport-Security', 'max-age=31536000; includeSubDomains');
  }
  
  // Content Security Policy
  res.setHeader('Content-Security-Policy', 
    "default-src 'self'; " +
    "script-src 'self' 'unsafe-inline' 'unsafe-eval'; " +
    "style-src 'self' 'unsafe-inline'; " +
    "img-src 'self' data: blob:; " +
    "font-src 'self'; " +
    "connect-src 'self' ws: wss:;"
  );
  
  // Referrer policy
  res.setHeader('Referrer-Policy', 'strict-origin-when-cross-origin');
  
  next();
});

// Root and basic health endpoints
app.get('/', (req: Request, res: Response) => {
  res.json({
    status: 'ok',
    service: 'SatyaAI Backend API Gateway',
    version: '2.0.0',
    timestamp: new Date().toISOString()
  });
});
app.get(['/api', '/api/v2'], (req: Request, res: Response) => {
  res.json({
    status: 'ok',
    service: 'SatyaAI Backend API v2 Gateway',
    version: '2.0.0',
    documentation: 'https://satyaai-three.vercel.app',
    endpoints: {
      imageAnalysis: '/api/v2/analysis/unified/image',
      videoAnalysis: '/api/v2/analysis/unified/video',
      audioAnalysis: '/api/v2/analysis/unified/audio',
      textAnalysis: '/api/v2/analysis/text',
      health: '/health'
    },
    timestamp: new Date().toISOString()
  });
});
app.head(['/', '/api', '/api/v2'], (req: Request, res: Response) => {
  res.status(200).end();
});

// Health endpoints - delegated to healthRouter (provides /health, /health/simple, /health/ready)
app.use('/health', healthRouter);
app.use('/api/health', healthRouter);
app.use('/api/v2/health', healthRouter);

// API routes are handled by the router
app.use('/api/v2', routes);
app.use('/system', healthRouter);

// Error handling middleware (SECURITY: Limited information exposure)
app.use((err: Error, req: Request, res: Response, next: NextFunction) => {
  console.error('Unhandled error:', err);
  console.error('Error details:', {
    message: err.message,
    path: req.path,
    method: req.method,
    // Don't log entire request body for security
    headers: req.headers
  });
  
  // Check if res is valid
  if (!res || typeof res.status !== 'function') {
    console.error('Invalid response object in error handler');
    return;
  }
  
  const origin = req.headers.origin;
  if (origin) {
    res.header('Access-Control-Allow-Origin', origin);
    res.header('Access-Control-Allow-Credentials', 'true');
  } else {
    res.header('Access-Control-Allow-Origin', '*');
  }
  
  res.status(500).json({
    success: false,
    error: 'INTERNAL_SERVER_ERROR',
    message: 'An unexpected error occurred',
    ...(process.env.NODE_ENV === 'development' && {
      details: err.message,
      stack: err.stack
    })
  });
});

// WebSocket endpoint implementation - handled by webSocketManager
const httpServer = createServer(app);

// System startup validation
const validateSystemStartup = async () => {
  console.log('🔍 Starting system startup validation...');
  
  const validationResults: Record<string, { status: string, error?: string }> = {};
  
  // 2. Check Python service availability (with retries for cold startup)
  const pythonServiceUrl = process.env.PYTHON_SERVICE_URL || 'http://localhost:8000';
  let pythonReady = false;
  let lastPythonError = 'Unknown error';
  const MAX_STARTUP_POLLS = 20;

  for (let attempt = 1; attempt <= MAX_STARTUP_POLLS; attempt++) {
    try {
      const response = await (axios as any).get(`${pythonServiceUrl}/health`, {
        timeout: 3000,
        headers: { 'User-Agent': 'SatyaAI-Startup-Check/1.0' }
      }) as { status: number; data?: unknown };

      if (response.status === 200) {
        pythonReady = true;
        break;
      }
    } catch (error) {
      lastPythonError = error instanceof Error ? error.message : 'Unknown error';
      if (attempt < MAX_STARTUP_POLLS) {
        await new Promise(resolve => setTimeout(resolve, 1500));
      }
    }
  }

  if (pythonReady) {
    validationResults.python = {
      status: 'ok',
    };
    console.log(`Python ML: OK`);
  } else {
    validationResults.python = {
      status: 'critical',
      error: lastPythonError
    };
    console.log(`Python ML: CRITICAL - Health check failed (${lastPythonError})`);
  }
  
  // 3. Check Database connection
  try {
    const supabase = getSupabaseClient();
    const { error } = await supabase.from('tasks').select('id').limit(1);
    
    validationResults.database = {
      status: error ? 'critical' : 'ok',
      error: error?.message
    };
    console.log(`Database: ${validationResults.database.status.toUpperCase()}`);
  } catch (error) {
    validationResults.database = {
      status: 'critical',
      error: error instanceof Error ? error.message : 'Unknown error'
    };
    console.log('Database: CRITICAL - Connection test failed');
  }
  
  // 4. Check environment variables
  const requiredEnvVars = ['SUPABASE_URL', 'SUPABASE_ANON_KEY', 'JWT_SECRET'];
  const missingEnvVars = requiredEnvVars.filter(envVar => !process.env[envVar]);
  
  validationResults.environment = {
    status: missingEnvVars.length === 0 ? 'ok' : 'warning',
    error: missingEnvVars.length > 0 ? `Missing: ${missingEnvVars.join(', ')}` : undefined
  };
  console.log(`Environment: ${validationResults.environment.status.toUpperCase()}`);
  
  // Overall system readiness
  const allCritical = Object.values(validationResults).some(result => result.status === 'critical');
  const hasWarnings = Object.values(validationResults).some(result => result.status === 'warning');
  
  if (allCritical) {
    console.error('🚨 SYSTEM STARTUP VALIDATION FAILED - Critical services unavailable');
    console.error('Validation Results:', validationResults);
    return false;
  } else if (hasWarnings) {
    console.warn('⚠️ SYSTEM STARTUP VALIDATION COMPLETED WITH WARNINGS');
    console.warn('Validation Results:', validationResults);
    return true; // Allow startup with warnings
  } else {
    console.log('✅ SYSTEM STARTUP VALIDATION PASSED - All services healthy');
    console.log('Validation Results:', validationResults);
    return true;
  }
};

// Start server with validation
httpServer.listen(Number(port), '0.0.0.0', async () => {
  console.log(`Server starting on port ${port}`);
  console.log(`Environment: ${process.env.NODE_ENV || 'development'}`);
  
  // System startup validation
  const systemReady = await validateSystemStartup();
  
  if (!systemReady) {
    console.error('🚨 SERVER STARTUP FAILED - Critical services unavailable');
    console.error('Continuing startup with degraded functionality...');
  }
  
  // 🔥 FIX 3 — Job Reconciliation on Server Boot
  console.log('🔄 Starting job reconciliation...');
  await reconcileStaleJobs();
  console.log('✅ Job reconciliation completed');
  
  // Initialize WebSocket manager
  webSocketManager.initialize(httpServer);
  console.log('WebSocket server initialized');
  
  console.log(`Server running on port ${port}`);
  console.log(`Environment: ${process.env.NODE_ENV || 'development'}`);
});

// 🔥 FIX 3 — Graceful shutdown handlers
function gracefulShutdown(signal: string) {
  console.log(`\n${signal} received - starting graceful shutdown...`);
  
  (async () => {
    try {
      // Cleanup running jobs
      console.log('🧹 Cleaning up running jobs...');
      await cleanupRunningJobs();
      
      // Shutdown WebSocket manager
      console.log('🔌 Shutting down WebSocket manager...');
      webSocketManager.shutdown();
      
      console.log('✅ Graceful shutdown completed');
      process.exit(0);
    } catch (error) {
      console.error('❌ Error during graceful shutdown:', error);
      process.exit(1);
    }
  })();
}

// Register shutdown handlers
process.on('SIGTERM', () => gracefulShutdown('SIGTERM'));
process.on('SIGINT', () => gracefulShutdown('SIGINT'));
process.on('SIGUSR2', () => gracefulShutdown('SIGUSR2')); // For nodemon restarts

// Export the app for testing purposes
export default app;

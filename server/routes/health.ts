import { Router, Request, Response } from 'express';
import { testSupabaseConnection } from '../lib/supabase';
import { pythonConfig } from '../config/python-config';
import { getSupabaseClient } from '../lib/supabase';
import axios from 'axios';
import path from 'path';
import fs from 'fs';
import { performance } from 'perf_hooks';

const router = Router();

// Track startup time
const startupTime = Date.now();

// Health check cache
let healthCache: any = null;
let lastHealthCheck = 0;
const HEALTH_CACHE_DURATION = 30000; // 30 seconds

interface HealthResponse {
  status: string;
  timestamp: string;
  version: string;
  components: Record<string, ComponentStatus>;
  uptime: number;
  memory_usage: Record<string, unknown>;
}

interface ComponentStatus {
  status: 'healthy' | 'unhealthy' | 'degraded' | 'error' | 'critical' | 'unknown';
  [key: string]: unknown;
}

// Simple health check (fast, no external calls)
router.get('/simple', (req: Request, res: Response) => {
  res.json({
    status: 'ok',
    timestamp: new Date().toISOString(),
    version: '2.0.0-PRODUCTION',
    uptime: Date.now() - startupTime
  });
});

router.get('/', async (req: Request, res: Response) => {
  const startTime = performance.now();
  
  try {
    // Check cache first
    const now = Date.now();
    if (healthCache && (now - lastHealthCheck) < HEALTH_CACHE_DURATION) {
      console.log(`Health check from cache in ${(performance.now() - startTime).toFixed(2)}ms`);
      return res.json(healthCache);
    }
    
    // System info
    const uptime = Date.now() - startupTime;
    
    // Component status with parallel execution and timeout protection
    const timeoutGuard = (ms: number) => new Promise<ComponentStatus>((resolve) => 
      setTimeout(() => resolve({ status: 'unknown', error: 'timeout' }), ms)
    );

    const [mlStatus, dbStatus, pyStatus, sysStatus] = await Promise.all([
      Promise.race([checkMLModels(), timeoutGuard(2000)]),
      Promise.race([checkDatabase(), timeoutGuard(2000)]),
      Promise.race([checkPythonService(), timeoutGuard(2000)]),
      checkSystemResources(),
    ]);

    const components: Record<string, ComponentStatus> = {
      ml_models: mlStatus,
      database: dbStatus,
      python_service: pyStatus,
      system: sysStatus,
    };
    
    // Determine overall status
    const allHealthy = Object.values(components).every(
      comp => comp.status === 'healthy'
    );
    const overallStatus = allHealthy ? 'healthy' : 'degraded';
    
    const response: HealthResponse = {
      status: overallStatus,
      timestamp: new Date().toISOString(),
      version: '2.0.0-PRODUCTION',
      components,
      uptime,
      memory_usage: components.system.memory as Record<string, unknown>,
    };
    
    // Cache the result
    healthCache = response;
    lastHealthCheck = now;
    
    console.log(`Health check completed in ${(performance.now() - startTime).toFixed(2)}ms - Status: ${overallStatus}`);
    return res.json(response);
    
  } catch (error) {
    console.error('❌ Health check failed:', error);
    return res.status(503).json({
      status: 'error',
      timestamp: new Date().toISOString(),
      error: (error as Error).message
    });
  }
});

async function checkSystemResources(): Promise<ComponentStatus> {
  try {
    const memUsage = process.memoryUsage();
    const cpuUsage = process.cpuUsage();
    
    return {
      status: 'healthy',
      memory: {
        rss: `${Math.round(memUsage.rss / 1024 / 1024)}MB`,
        heap_used: `${Math.round(memUsage.heapUsed / 1024 / 1024)}MB`,
        heap_total: `${Math.round(memUsage.heapTotal / 1024 / 1024)}MB`,
        external: `${Math.round(memUsage.external / 1024 / 1024)}MB`
      },
      cpu: {
        user: cpuUsage.user,
        system: cpuUsage.system
      }
    };
  } catch (error) {
    return {
      status: 'error',
      error: (error as Error).message
    };
  }
}

async function checkMLModels(): Promise<ComponentStatus> {
  try {
    // Check ML models via Python backend (actual detector status)
    const serviceUrl = process.env.PYTHON_SERVICE_URL || process.env.PYTHON_SERVER_URL || process.env.PYTHON_URL || process.env.PYTHON_API_URL || 'http://localhost:8000';
    const modelsUrl = `${serviceUrl}/api/v2/models/status`;

    try {
      const response = await (axios as any).get(modelsUrl, { timeout: 2000 });

      if (response.status === 200 && response.data) {
        const models = response.data.models || {};
        const availableCount = Object.values(models).filter((m: any) => m.available === true).length;
        const totalCount = Object.keys(models).length;

        return {
          status: availableCount > 0 ? 'healthy' : 'degraded',
          models_available: availableCount,
          total_models: totalCount,
          models: models
        };
      } else {
        return {
          status: 'degraded',
          error: 'Python backend returned non-200 status'
        };
      }
    } catch (error: unknown) {
      if (error && typeof error === 'object' && 'code' in error && (error as { code?: string }).code === 'ECONNREFUSED') {
        return {
          status: 'unhealthy',
          error: 'Python service connection refused'
        };
      }
      if (error && typeof error === 'object' && 'code' in error && (error as { code?: string }).code === 'ECONNABORTED') {
        return {
          status: 'degraded',
          error: 'Python service request timeout'
        };
      }
      return {
        status: 'error',
        error: (error as Error).message
      };
    }
  } catch (error) {
    return {
      status: 'error',
      error: (error as Error).message
    };
  }
}

async function checkDatabase(): Promise<ComponentStatus> {
  try {
    const connectionOk = testSupabaseConnection();
    
    if (!connectionOk) {
      return {
        status: 'unhealthy',
        connection: 'failed',
        error: 'Database connection test failed'
      };
    }
    
    // Test basic operation
    try {
      const supabase = getSupabaseClient();
      await supabase.from('tasks').select('count', { count: 'exact' }).limit(1);
      
      return {
        status: 'healthy',
        connection: 'established',
        basic_operations: 'working',
        tables_accessible: ['tasks']
      };
    } catch (error) {
      return {
        status: 'degraded',
        connection: 'established',
        basic_operations: 'failed',
        error: (error as Error).message
      };
    }
  } catch (error) {
    return {
      status: 'error',
      connection: 'failed',
      error: (error as Error).message
    };
  }
}

async function checkPythonService(): Promise<ComponentStatus> {
  try {
    const serviceUrl = pythonConfig.apiUrl;
    const healthUrl = `${serviceUrl}/health`;
    
    const startTime = performance.now();
    try {
      // Reduced timeout for faster health checks
      const response = await (axios as any).get(healthUrl, { timeout: 2000 });
      const responseTime = performance.now() - startTime;
      
      if (response.status === 200) {
        return {
          status: 'healthy',
          url: serviceUrl,
          response_time_ms: Math.round(responseTime),
          service_status: (response.data as Record<string, unknown>).status || 'unknown'
        };
      } else {
        return {
          status: 'unhealthy',
          url: serviceUrl,
          http_status: response.status
        };
      }
    } catch (error: unknown) {
      if (error && typeof error === 'object' && 'code' in error && (error as { code?: string }).code === 'ECONNREFUSED') {
        return {
          status: 'unhealthy',
          url: serviceUrl,
          error: 'Connection refused'
        };
      }
      if (error && typeof error === 'object' && 'code' in error && (error as { code?: string }).code === 'ECONNABORTED') {
        return {
          status: 'degraded',
          url: serviceUrl,
          error: 'Request timeout'
        };
      }
      return {
        status: 'error',
        url: serviceUrl,
        error: (error as Error).message
      };
    }
  } catch (error) {
    return {
      status: 'error',
      error: (error as Error).message
    };
  }
}

// Ready check endpoint (more comprehensive than basic health)
router.get('/health/ready', async (req: Request, res: Response) => {
  try {
    // Check all critical components
    const database = await checkDatabase();
    const pythonService = await checkPythonService();
    const mlModels = await checkMLModels();
    
    // System is ready if all critical components are healthy or at least functional
    const isReady = [
      database.status !== 'unhealthy' && database.status !== 'error',
      pythonService.status !== 'unhealthy' && pythonService.status !== 'error',
      mlModels.status !== 'error'
    ].every(Boolean);
    
    if (isReady) {
      return res.json({
        status: 'ready',
        timestamp: new Date().toISOString(),
        components: {
          database,
          python_service: pythonService,
          ml_models: mlModels
        }
      });
    } else {
      return res.status(503).json({
        status: 'not_ready',
        timestamp: new Date().toISOString(),
        components: {
          database,
          python_service: pythonService,
          ml_models: mlModels
        },
        issues: [
          ...(database.status === 'unhealthy' || database.status === 'error' ? ['Database unavailable'] : []),
          ...(pythonService.status === 'unhealthy' || pythonService.status === 'error' ? ['Python service unavailable'] : []),
          ...(mlModels.status === 'error' ? ['ML models error'] : [])
        ]
      });
    }
  } catch (error) {
    return res.status(503).json({
      status: 'not_ready',
      timestamp: new Date().toISOString(),
      error: (error as Error).message
    });
  }
});

export default router;

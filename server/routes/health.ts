import { Router, Request, Response } from 'express';
import { testSupabaseConnection, getSupabaseClient } from '../lib/supabase';
import { pythonConfig } from '../config/python-config';
import axios from 'axios';
import os from 'os';
import { performance } from 'perf_hooks';
import * as fs from 'fs';
import * as path from 'path';
import { getRedisHealthStatus } from '../lib/redis-health';

const router = Router();

// Track startup time
const startupTime = Date.now();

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

router.get('/health', async (req: Request, res: Response) => {
  const startTime = performance.now();
  
  try {
    // System info
    const uptime = Date.now() - startupTime;
    
    // Component status
    const components: Record<string, ComponentStatus> = {
      ml_models: await checkMLModels(),
      database: await checkDatabase(),
      python_service: await checkPythonService(),
      system: await checkSystemResources(),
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

async function checkMLModels(): Promise<ComponentStatus> {
  try {
    const modelPath = path.join(__dirname, '../python/models');
    const modelFiles = [
      'resnet50_deepfake.pth',
      'efficientnet_b4_deepfake.bin',
      'xception_c23.pth',
      'haarcascade_frontalface_default.xml'
    ];
    
    const modelsFound = modelFiles.filter(file => 
      fs.existsSync(path.join(modelPath, file))
    );
    
    return {
      status: modelsFound.length >= 2 ? 'healthy' : 'degraded',
      models_available: modelsFound.length,
      total_models: modelFiles.length,
      models_found: modelsFound
    };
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
      const response = await axios.get(healthUrl, { timeout: 5000 });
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

async function checkSystemResources(): Promise<ComponentStatus> {
  try {
    const memUsage = process.memoryUsage();
    
    const memory = {
      total_gb: Math.round(os.totalmem() / 1024 / 1024 / 1024 * 100) / 100,
      free_gb: Math.round(os.freemem() / 1024 / 1024 / 1024 * 100) / 100,
      used_gb: Math.round(memUsage.heapUsed / 1024 / 1024 * 100) / 100,
      percent: Math.round((memUsage.heapUsed / os.totalmem()) * 10000) / 100
    };
    
    // Determine status
    let status: 'healthy' | 'degraded' | 'critical' = 'healthy';
    if (memory.percent > 90) {
      status = 'critical';
    } else if (memory.percent > 80) {
      status = 'degraded';
    }
    
    return {
      status,
      memory,
      process_memory: {
        heap_used_mb: Math.round(memUsage.heapUsed / 1024 / 1024 * 100) / 100,
        heap_total_mb: Math.round(memUsage.heapTotal / 1024 / 1024 * 100) / 100,
        external_mb: Math.round(memUsage.external / 1024 / 1024 * 100) / 100
      }
    };
  } catch (error) {
    return {
      status: 'unknown',
      error: (error as Error).message
    };
  }
}

router.get('/health/ready', async (req: Request, res: Response) => {
  try {
    const health = await checkDatabase();
    const mlStatus = await checkMLModels();
    
    // Check critical components
    if (health.status !== 'healthy' || mlStatus.status === 'error') {
      return res.status(503).json({
        status: 'not_ready',
        timestamp: new Date().toISOString(),
        issues: [
          ...(health.status !== 'healthy' ? [`Database: ${health.status}`] : []),
          ...(mlStatus.status === 'error' ? ['ML models: error'] : [])
        ]
      });
    }
    
    return res.json({
      status: 'ready',
      timestamp: new Date().toISOString()
    });
  } catch (error) {
    return res.status(503).json({
      status: 'not_ready',
      timestamp: new Date().toISOString(),
      error: (error as Error).message
    });
  }
});

router.get('/health/live', (req: Request, res: Response) => {
  return res.json({
    status: 'alive',
    timestamp: new Date().toISOString(),
    uptime_seconds: Math.floor((Date.now() - startupTime) / 1000)
  });
});

// Global health endpoint with all services
router.get('/health/global', async (req: Request, res: Response) => {
  const startTime = Date.now();
  
  try {
    // Check all components
    const components: Record<string, ComponentStatus> = {
      ml_models: await checkMLModels(),
      database: await checkDatabase(),
      python_service: await checkPythonService(),
      redis: await checkRedis(),
      system: await checkSystemResources()
    };
    
    // Determine overall status
    const allHealthy = Object.values(components).every(
      comp => comp.status === 'healthy'
    );
    const hasDegraded = Object.values(components).some(
      comp => comp.status === 'degraded'
    );
    const hasCritical = Object.values(components).some(
      comp => comp.status === 'critical' || comp.status === 'error'
    );
    
    let overallStatus: string;
    if (hasCritical) {
      overallStatus = 'critical';
    } else if (hasDegraded) {
      overallStatus = 'degraded';
    } else if (allHealthy) {
      overallStatus = 'healthy';
    } else {
      overallStatus = 'partial';
    }
    
    const response = {
      status: overallStatus,
      timestamp: new Date().toISOString(),
      uptime_seconds: Math.floor((Date.now() - startupTime) / 1000),
      components,
      summary: {
        healthy: Object.values(components).filter(c => c.status === 'healthy').length,
        degraded: Object.values(components).filter(c => c.status === 'degraded').length,
        critical: Object.values(components).filter(c => c.status === 'critical' || c.status === 'error').length,
        total: Object.keys(components).length
      }
    };
    
    // Set HTTP status based on overall health
    const statusCode = overallStatus === 'critical' ? 503 : 
                      overallStatus === 'degraded' ? 200 : 200;
    
    res.status(statusCode).json(response);
    
  } catch (error) {
    res.status(500).json({
      status: 'error',
      timestamp: new Date().toISOString(),
      error: (error as Error).message
    });
  }
});

// Redis health check
async function checkRedis(): Promise<ComponentStatus> {
  try {
    const redisHealth = getRedisHealthStatus();
    
    if (redisHealth.available) {
      return {
        status: 'healthy',
        latency: redisHealth.latency ? `${redisHealth.latency}ms` : undefined
      };
    } else {
      return {
        status: 'unhealthy',
        error: redisHealth.error || 'Unknown Redis error'
      };
    }
  } catch (error) {
    return {
      status: 'error',
      error: (error as Error).message
    };
  }
}

// Queue metrics endpoint
router.get('/health/queue', async (req: Request, res: Response) => {
  try {
    const redisHealth = getRedisHealthStatus();
    
    if (!redisHealth.available) {
      return res.status(503).json({
        status: 'unavailable',
        error: 'Redis not available for queue metrics',
        timestamp: new Date().toISOString()
      });
    }
    
    // Try to get queue metrics (simplified version)
    const metrics = {
      status: 'available',
      timestamp: new Date().toISOString(),
      redis_health: {
        available: redisHealth.available,
        latency: redisHealth.latency ? `${redisHealth.latency}ms` : undefined
      },
      note: 'Queue metrics available - detailed metrics require BullMQ inspection'
    };
    
    res.json(metrics);
    
  } catch (error) {
    res.status(500).json({
      status: 'error',
      error: (error as Error).message,
      timestamp: new Date().toISOString()
    });
  }
});

export default router;

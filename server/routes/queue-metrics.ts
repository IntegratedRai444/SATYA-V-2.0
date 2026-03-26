import { Router, Request, Response } from 'express';
import { getRedisHealthStatus } from '../lib/redis-health';
import { logger } from '../config/logger';

const router = Router();

// GET /api/queue/metrics - Comprehensive queue metrics
router.get('/metrics', async (req: Request, res: Response) => {
  try {
    // Check Redis health first
    const redisHealth = getRedisHealthStatus();
    
    if (!redisHealth.available) {
      return res.status(503).json({
        success: false,
        status: 'unavailable',
        error: 'Redis not available for queue metrics',
        timestamp: new Date().toISOString(),
        redis: {
          available: false,
          error: redisHealth.error
        }
      });
    }

    // Get queue statistics
    const queueStats = await getQueueStatistics();
    
    const metrics = {
      success: true,
      status: 'available',
      timestamp: new Date().toISOString(),
      redis: {
        available: true,
        latency: redisHealth.latency ? `${redisHealth.latency}ms` : undefined
      },
      queue: queueStats,
      performance: {
        avg_processing_time: (queueStats as any).avg_processing_time || 'N/A',
        success_rate: queueStats.success_rate || 0,
        failure_rate: queueStats.failure_rate || 0
      },
      health: {
        status: getQueueHealthStatus(queueStats),
        issues: identifyQueueIssues(queueStats)
      }
    };
    
    res.json(metrics);
    
  } catch (error) {
    logger.error('Queue metrics error:', error);
    res.status(500).json({
      success: false,
      status: 'error',
      error: (error as Error).message,
      timestamp: new Date().toISOString()
    });
  }
});

// Helper function to get queue statistics
async function getQueueStatistics() {
  try {
    // Import BullMQ queue dynamically to avoid startup issues
    const { deepfakeQueue } = await import('../queue/deepfake-queue');
    
    const stats = await deepfakeQueue.getQueueStats();
    
    // Calculate derived metrics
    const total = stats.waiting + stats.active + stats.completed + stats.failed;
    const success_rate = total > 0 ? (stats.completed / total) * 100 : 0;
    const failure_rate = total > 0 ? (stats.failed / total) * 100 : 0;
    
    return {
      ...stats,
      total,
      success_rate: Math.round(success_rate * 100) / 100,
      failure_rate: Math.round(failure_rate * 100) / 100,
      avg_processing_time: 'N/A' // Would need job duration tracking
    };
  } catch (error) {
    logger.error('Failed to get queue statistics:', error);
    return {
      waiting: 0,
      active: 0,
      completed: 0,
      failed: 0,
      delayed: 0,
      paused: 0,
      total: 0,
      success_rate: 0,
      failure_rate: 0,
      error: (error as Error).message
    };
  }
}

// Helper function to determine queue health status
function getQueueHealthStatus(stats: any): 'healthy' | 'degraded' | 'critical' | 'unknown' {
  if (!stats || stats.error) {
    return 'unknown';
  }
  
  const { waiting, active, failed, success_rate, failure_rate } = stats;
  
  // Critical conditions
  if (waiting > 1000 || failure_rate > 50) {
    return 'critical';
  }
  
  // Degraded conditions
  if (waiting > 100 || failed > 10 || failure_rate > 20) {
    return 'degraded';
  }
  
  // Healthy conditions
  if (success_rate > 80 && waiting < 50) {
    return 'healthy';
  }
  
  return 'degraded';
}

// Helper function to identify queue issues
function identifyQueueIssues(stats: any): string[] {
  const issues: string[] = [];
  
  if (!stats || stats.error) {
    issues.push('Unable to retrieve queue statistics');
    return issues;
  }
  
  const { waiting, active, failed, success_rate, failure_rate } = stats;
  
  if (waiting > 1000) {
    issues.push('High queue backlog (>1000 jobs waiting)');
  } else if (waiting > 100) {
    issues.push('Elevated queue backlog (>100 jobs waiting)');
  }
  
  if (failed > 50) {
    issues.push('High number of failed jobs (>50)');
  } else if (failed > 10) {
    issues.push('Elevated number of failed jobs (>10)');
  }
  
  if (failure_rate > 50) {
    issues.push('Very high failure rate (>50%)');
  } else if (failure_rate > 20) {
    issues.push('High failure rate (>20%)');
  }
  
  if (success_rate < 50) {
    issues.push('Low success rate (<50%)');
  }
  
  if (active === 0 && waiting > 0) {
    issues.push('No active workers despite pending jobs');
  }
  
  return issues;
}

// GET /api/queue/health - Simple queue health check
router.get('/health', async (req: Request, res: Response) => {
  try {
    const redisHealth = getRedisHealthStatus();
    
    if (!redisHealth.available) {
      return res.status(503).json({
        status: 'unhealthy',
        timestamp: new Date().toISOString(),
        redis: {
          available: false,
          error: redisHealth.error
        }
      });
    }

    const stats = await getQueueStatistics();
    const health = getQueueHealthStatus(stats);
    
    const statusCode = health === 'critical' ? 503 : 
                      health === 'degraded' ? 200 : 200;
    
    res.status(statusCode).json({
      status: health,
      timestamp: new Date().toISOString(),
      redis: {
        available: true,
        latency: redisHealth.latency ? `${redisHealth.latency}ms` : undefined
      },
      queue: {
        waiting: stats.waiting,
        active: stats.active,
        failed: stats.failed,
        success_rate: stats.success_rate
      },
      issues: identifyQueueIssues(stats)
    });
    
  } catch (error) {
    res.status(500).json({
      status: 'error',
      timestamp: new Date().toISOString(),
      error: (error as Error).message
    });
  }
});

export default router;

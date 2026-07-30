import { Request, Response, NextFunction } from 'express';
import { performance } from 'perf_hooks';

interface RequestMetrics {
  method: string;
  url: string;
  responseTime: number;
  statusCode: number;
  timestamp: number;
}

class PerformanceMonitor {
  private metrics: RequestMetrics[] = [];
  private maxMetrics: number = 1000;
  private slowRequestThreshold: number = 500; // 500ms

  middleware() {
    return (req: Request, res: Response, next: NextFunction) => {
      const startTime = performance.now();
      
      // Override res.end to capture response time
      const self = this;
      const originalEnd = res.end;
      res.end = function(this: any, ...args: any[]): Response<any, Record<string, any>> {
        const endTime = performance.now();
        const responseTime = endTime - startTime;
        
        // Store metrics
        const metric: RequestMetrics = {
          method: req.method,
          url: req.url,
          responseTime,
          statusCode: res.statusCode,
          timestamp: Date.now()
        };
        
        // Add to metrics array
        if (self.metrics.length >= self.maxMetrics) {
          self.metrics.shift(); // Remove oldest metric
        }
        self.metrics.push(metric);
        
        // Log slow requests
        if (responseTime > self.slowRequestThreshold) {
          console.warn(`🐌 Slow request: ${req.method} ${req.url} - ${responseTime.toFixed(2)}ms`);
        }
        
        // Call original end
        return originalEnd.apply(this || res, args as any);
      };
      
      next();
    };
  }

  getMetrics(): RequestMetrics[] {
    return [...this.metrics];
  }

  getAverageResponseTime(): number {
    if (this.metrics.length === 0) return 0;
    const total = this.metrics.reduce((sum, m) => sum + m.responseTime, 0);
    return total / this.metrics.length;
  }

  getSlowRequests(): RequestMetrics[] {
    return this.metrics.filter(m => m.responseTime > this.slowRequestThreshold);
  }

  getEndpointStats(): Record<string, { count: number; avgTime: number; slowCount: number }> {
    const stats: Record<string, { count: number; totalTime: number; slowCount: number }> = {};
    
    this.metrics.forEach(metric => {
      const key = `${metric.method} ${metric.url}`;
      if (!stats[key]) {
        stats[key] = { count: 0, totalTime: 0, slowCount: 0 };
      }
      stats[key].count++;
      stats[key].totalTime += metric.responseTime;
      if (metric.responseTime > this.slowRequestThreshold) {
        stats[key].slowCount++;
      }
    });
    
    // Convert to final format
    const result: Record<string, { count: number; avgTime: number; slowCount: number }> = {};
    Object.keys(stats).forEach(key => {
      result[key] = {
        count: stats[key].count,
        avgTime: stats[key].totalTime / stats[key].count,
        slowCount: stats[key].slowCount
      };
    });
    
    return result;
  }

  clearMetrics(): void {
    this.metrics = [];
  }
}

export const performanceMonitor = new PerformanceMonitor();

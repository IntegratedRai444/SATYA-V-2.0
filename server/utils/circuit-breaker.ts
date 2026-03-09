/**
 * Circuit Breaker Pattern Implementation for Python Service
 * Prevents cascading failures when Python ML service is down
 */

import { logger } from '../config/logger';

export enum CircuitState {
  CLOSED = 'CLOSED',     // Normal operation
  OPEN = 'OPEN',         // Service is down, fail fast
  HALF_OPEN = 'HALF_OPEN' // Testing if service recovered
}

export interface CircuitBreakerOptions {
  failureThreshold: number;    // Number of failures before opening
  recoveryTimeout: number;     // Time to wait before trying again (ms)
  monitoringPeriod: number;    // Time window to count failures (ms)
  expectedRecoveryTime: number; // Expected time for service to recover (ms)
}

export interface CircuitBreakerStats {
  state: CircuitState;
  failureCount: number;
  successCount: number;
  lastFailureTime?: number;
  nextAttemptTime?: number;
  totalRequests: number;
  totalFailures: number;
  successRate: number;
}

export class CircuitBreaker {
  private state: CircuitState = CircuitState.CLOSED;
  private failureCount = 0;
  private successCount = 0;
  private lastFailureTime?: number;
  private nextAttemptTime?: number;
  private totalRequests = 0;
  private totalFailures = 0;
  private failures: number[] = []; // Timestamps of recent failures

  constructor(private options: CircuitBreakerOptions) {
    logger.info('[CIRCUIT_BREAKER] Initialized', {
      failureThreshold: options.failureThreshold,
      recoveryTimeout: options.recoveryTimeout,
      monitoringPeriod: options.monitoringPeriod
    });
  }

  /**
   * Execute an operation with circuit breaker protection
   */
  async execute<T>(operation: () => Promise<T>): Promise<T> {
    this.totalRequests++;

    // Check if circuit should reject requests
    if (this.shouldRejectRequest()) {
      const error = new Error('Circuit breaker is OPEN - service unavailable') as Error & { code: string };
      error.code = 'CIRCUIT_BREAKER_OPEN';
      throw error;
    }

    try {
      const result = await operation();
      this.onSuccess();
      return result;
    } catch (error) {
      this.onFailure();
      throw error;
    }
  }

  /**
   * Check if request should be rejected based on circuit state
   */
  private shouldRejectRequest(): boolean {
    const now = Date.now();

    switch (this.state) {
      case CircuitState.OPEN:
        // Check if recovery timeout has passed
        if (now >= (this.nextAttemptTime || 0)) {
          this.state = CircuitState.HALF_OPEN;
          logger.info('[CIRCUIT_BREAKER] Transitioning to HALF_OPEN');
          return false;
        }
        return true;

      case CircuitState.HALF_OPEN:
        // Allow limited requests in half-open state
        return false;

      case CircuitState.CLOSED:
        // Check if failure threshold is exceeded
        this.cleanupOldFailures(now);
        return this.failures.length >= this.options.failureThreshold;

      default:
        return false;
    }
  }

  /**
   * Handle successful operation
   */
  private onSuccess(): void {
    this.successCount++;
    
    if (this.state === CircuitState.HALF_OPEN) {
      // Service recovered, close the circuit
      this.state = CircuitState.CLOSED;
      this.failureCount = 0;
      this.failures = [];
      logger.info('[CIRCUIT_BREAKER] Service recovered, circuit CLOSED');
    }
  }

  /**
   * Handle failed operation
   */
  private onFailure(): void {
    const now = Date.now();
    this.totalFailures++;
    this.failureCount++;
    this.lastFailureTime = now;
    this.failures.push(now);

    this.cleanupOldFailures(now);

    if (this.state === CircuitState.HALF_OPEN) {
      // Failed in half-open state, open circuit again
      this.state = CircuitState.OPEN;
      this.nextAttemptTime = now + this.options.recoveryTimeout;
      logger.warn('[CIRCUIT_BREAKER] Failed in HALF_OPEN, opening circuit', {
        nextAttempt: new Date(this.nextAttemptTime)
      });
    } else if (this.failures.length >= this.options.failureThreshold) {
      // Too many failures, open circuit
      this.state = CircuitState.OPEN;
      this.nextAttemptTime = now + this.options.recoveryTimeout;
      logger.warn('[CIRCUIT_BREAKER] Failure threshold reached, opening circuit', {
        failureCount: this.failures.length,
        threshold: this.options.failureThreshold,
        nextAttempt: new Date(this.nextAttemptTime)
      });
    }
  }

  /**
   * Clean up old failures outside monitoring period
   */
  private cleanupOldFailures(now: number): void {
    const cutoff = now - this.options.monitoringPeriod;
    this.failures = this.failures.filter(timestamp => timestamp > cutoff);
  }

  /**
   * Get current circuit breaker statistics
   */
  getStats(): CircuitBreakerStats {
    const successRate = this.totalRequests > 0 
      ? (this.totalRequests - this.totalFailures) / this.totalRequests 
      : 1;

    return {
      state: this.state,
      failureCount: this.failureCount,
      successCount: this.successCount,
      lastFailureTime: this.lastFailureTime,
      nextAttemptTime: this.nextAttemptTime,
      totalRequests: this.totalRequests,
      totalFailures: this.totalFailures,
      successRate
    };
  }

  /**
   * Manually reset circuit breaker to closed state
   */
  reset(): void {
    this.state = CircuitState.CLOSED;
    this.failureCount = 0;
    this.successCount = 0;
    this.lastFailureTime = undefined;
    this.nextAttemptTime = undefined;
    this.failures = [];
    logger.info('[CIRCUIT_BREAKER] Manually reset to CLOSED state');
  }

  /**
   * Force circuit breaker to open state (for testing)
   */
  forceOpen(): void {
    this.state = CircuitState.OPEN;
    this.nextAttemptTime = Date.now() + this.options.recoveryTimeout;
    logger.info('[CIRCUIT_BREAKER] Forced to OPEN state');
  }
}

// Default circuit breaker configuration for Python service
export const pythonServiceCircuitBreaker = new CircuitBreaker({
  failureThreshold: 5,           // Open after 5 failures
  recoveryTimeout: 60000,       // Wait 1 minute before retrying
  monitoringPeriod: 300000,     // Count failures within 5 minutes
  expectedRecoveryTime: 30000   // Expect service to recover within 30 seconds
});

/**
 * Wrapper for Python HTTP bridge with circuit breaker protection
 */
export function withCircuitBreaker<T>(
  operation: () => Promise<T>,
  circuitBreaker: CircuitBreaker = pythonServiceCircuitBreaker
): Promise<T> {
  return circuitBreaker.execute(operation);
}

export default {
  CircuitBreaker,
  CircuitState,
  pythonServiceCircuitBreaker,
  withCircuitBreaker
};

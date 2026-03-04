import {
  AxiosInstance,
  AxiosRequestConfig,
  AxiosResponse,
  AxiosError,
  AxiosPromise
} from 'axios';
import { apiClient } from './client';

type RetryConfig = {
  retries?: number;
  retryDelay?: number;
  retryOn?: (error: AxiosError) => boolean;
};

type CacheConfig = {
  enabled?: boolean;
  ttl?: number;
  maxSize?: number;
};

// Extended request config with our custom options
export interface EnhancedRequestConfig extends AxiosRequestConfig {
  id?: string;
  retryCount?: number;
  skipAuth?: boolean;
  _retry?: boolean;
  cacheKey?: string;
  dedupe?: boolean;
  timeout?: number;
  retry?: RetryConfig;
  cache?: CacheConfig | boolean;
  metadata?: {
    startTime?: number;
    [key: string]: unknown;
  };
  [key: string]: unknown;
}

interface PendingRequest {
  id: string;
  url: string;
  method: string;
  params: unknown;
  data: unknown;
  controller: AbortController;
  timestamp: number;
  cacheKey: string;
  promise: Promise<AxiosResponse>;
  resolve: (value: AxiosResponse) => void;
  reject: (reason?: unknown) => void;
}

class EnhancedApiClient {
  private pendingRequests = new Map<string, PendingRequest>();
  private client: AxiosInstance = apiClient;
  private cache: Map<string, { data: unknown; timestamp: number; expiry: number }> = new Map();
  
  private metrics: {
    totalRequests: number;
    failedRequests: number;
    cacheHits: number;
    cacheMisses: number;
    averageResponseTime: number;
  } = {
    totalRequests: 0,
    failedRequests: 0,
    cacheHits: 0,
    cacheMisses: 0,
    averageResponseTime: 0,
  };

  constructor() {
    // Use the existing apiClient from client.ts instead of creating a new one
    this.client = apiClient;

    // 🔥 CRITICAL FIX: DO NOT add interceptors - apiClient already has them!
    // Adding more interceptors causes double auth injection and conflicts

    // Clean up stale cache entries periodically
    this.setupCacheCleanup();
  }

  private cacheCleanupInterval: NodeJS.Timeout | null = null;

  /**
   * Set up periodic cache cleanup
   */
  private setupCacheCleanup(): void {
    this.cacheCleanupInterval = setInterval(() => {
      const now = Date.now();
      for (const [key, entry] of this.cache.entries()) {
        if (now - entry.timestamp > entry.expiry) {
          this.cache.delete(key);
        }
      }
    }, 60 * 1000); // Check every minute
  }

  /**
   * Clean up intervals to prevent memory leaks
   */
  public cleanup(): void {
    if (this.cacheCleanupInterval) {
      clearInterval(this.cacheCleanupInterval);
      this.cacheCleanupInterval = null;
    }
  }

  /**
   * Core request method - delegates to apiClient
   */
  private request<T = unknown>(config: EnhancedRequestConfig): AxiosPromise<T> {
    return this.client.request(config);
  }

  // HTTP method implementations
  public get<T = any>(url: string, config?: EnhancedRequestConfig): AxiosPromise<T> {
    return this.request<T>({ ...config, method: 'GET', url });
  }

  public post<T = any, D = any>(
    url: string,
    data?: D,
    config?: EnhancedRequestConfig
  ): AxiosPromise<T> {
    return this.request<T>({ ...config, method: 'POST', url, data });
  }

  public put<T = any, D = any>(
    url: string,
    data?: D,
    config?: EnhancedRequestConfig
  ): AxiosPromise<T> {
    return this.request<T>({ ...config, method: 'PUT', url, data });
  }

  public patch<T = any, D = any>(
    url: string,
    data?: D,
    config?: EnhancedRequestConfig
  ): AxiosPromise<T> {
    return this.request<T>({ ...config, method: 'PATCH', url, data });
  }

  public delete<T = any>(
    url: string,
    config?: EnhancedRequestConfig
  ): AxiosPromise<T> {
    return this.request<T>({ ...config, method: 'DELETE', url });
  }

  /**
   * Get request metrics
   */
  getMetrics() {
    return { ...this.metrics };
  }

  /**
   * Update user profile
   */
  public updateProfile<T = unknown, D = unknown>(
    data?: D,
    config?: EnhancedRequestConfig
  ): AxiosPromise<T> {
    return this.request<T>({ ...config, method: 'PUT', url: '/user/profile', data });
  }

  /**
   * Change user password
   */
  public changePassword<T = unknown>(
    currentPassword: string,
    newPassword: string,
    config?: EnhancedRequestConfig
  ): AxiosPromise<T> {
    return this.request<T>({ 
      ...config, 
      method: 'POST', 
      url: '/auth/change-password',
      data: { currentPassword, newPassword }
    });
  }

  /**
   * Delete user account
   */
  public deleteAccount<T = unknown>(
    config?: EnhancedRequestConfig
  ): AxiosPromise<T> {
    return this.request<T>({ ...config, method: 'DELETE', url: '/user/account' });
  }
  
  /**
   * Clear the request cache
   */
  clearCache(): void {
    this.cache.clear();
  }
  
  /**
   * Cancel all pending requests
   */
  cancelAllRequests(reason = 'Request cancelled by user'): void {
    for (const request of this.pendingRequests.values()) {
      request.controller.abort(reason);
      request.reject(new Error(reason));
    }
    this.pendingRequests.clear();
  }
}

// Create and export a singleton instance
export const enhancedApiClient = new EnhancedApiClient();

export default enhancedApiClient;

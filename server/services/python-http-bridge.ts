import axios from 'axios';
import { pythonServiceCircuitBreaker } from '../services/circuit-breaker';
import { logger } from '../config/logger';
import { pythonConfig } from '../config/python-config';
import { PythonApiError, RetryConfig, ApiResponse } from '../types/python-api';

// Define custom types since axios types are problematic
type CustomAxiosRequestConfig = {
  url?: string;
  method?: string;
  baseURL?: string;
  headers?: Record<string, string>;
  data?: unknown;
  params?: Record<string, unknown>;
  timeout?: number;
  retryCount?: number;
  validateStatus?: (status: number) => boolean;
  userContext?: {
    token?: string;
    requestId?: string;
    userId?: string;
    email?: string;
  };
};

type CustomAxiosError = {
  response?: {
    data: unknown;
    status: number;
    statusText: string;
    headers?: Record<string, string>;
  };
  message: string;
  code?: string;
  config?: CustomAxiosRequestConfig;
};

type CustomAxiosResponse<T = unknown> = {
  data: T;
  status: number;
  statusText: string;
  headers?: Record<string, string>;
  config?: CustomAxiosRequestConfig;
};

type CustomAxiosInstance = {
  request<T = unknown>(config: CustomAxiosRequestConfig): Promise<CustomAxiosResponse<T>>;
  get<T = unknown>(url: string, config?: CustomAxiosRequestConfig): Promise<CustomAxiosResponse<T>>;
  post<T = unknown>(url: string, data?: unknown, config?: CustomAxiosRequestConfig): Promise<CustomAxiosResponse<T>>;
  put<T = unknown>(url: string, data?: unknown, config?: CustomAxiosRequestConfig): Promise<CustomAxiosResponse<T>>;
  delete<T = unknown>(url: string, config?: CustomAxiosRequestConfig): Promise<CustomAxiosResponse<T>>;
  interceptors: {
    request: {
      use(onFulfilled: (config: CustomAxiosRequestConfig) => CustomAxiosRequestConfig, onRejected?: (error: unknown) => unknown): void;
    };
    response: {
      use(onFulfilled: (response: CustomAxiosResponse) => CustomAxiosResponse, onRejected: (error: CustomAxiosError) => unknown): void;
    };
  };
  defaults: {
    headers: {
      common: Record<string, string>;
    };
    baseURL?: string;
  };
};

// Interface for error response structure
interface ErrorResponseData {
  error?: { 
    message?: string; 
    code?: string | number; 
    details?: Record<string, unknown>; 
  };
  message?: string;
  code?: string | number;
  details?: Record<string, unknown>;
}

// Helper function to check if error is axios error
const isCustomAxiosError = (error: unknown): error is CustomAxiosError => {
  const err = error as Record<string, unknown>;
  return !!(err && (err.response || err.message));
};

// CONTRACT VERIFIED: Node ↔ Python unified routes aligned


// Default configuration with increased timeout for ML operations
const DEFAULT_CONFIG: CustomAxiosRequestConfig = {
  baseURL: pythonConfig.apiUrl,
  timeout: pythonConfig.requestTimeout, // 15 minutes for ML operations
  headers: {
    'Content-Type': 'application/json',
    // API Key removed - Python service is now stateless
  },
  validateStatus: (status: number) => status < 500, // Don't throw for 4xx errors
};

const DEFAULT_RETRY_CONFIG: RetryConfig = {
  maxRetries: pythonConfig.maxRetries,
  retryDelay: pythonConfig.retryDelay,
  maxRetryDelay: pythonConfig.maxRetryDelay,
  retryBackoffFactor: pythonConfig.retryBackoffFactor,
};

export class PythonBridgeError extends Error {
  public error: string;
  public code: number;
  public details?: Record<string, any>;

  constructor(error: string, code: number = 500, details?: Record<string, any>) {
    super(error);
    this.name = 'PythonBridgeError';
    this.error = error;
    this.code = code;
    this.details = details || {};
    Object.setPrototypeOf(this, PythonBridgeError.prototype);
  }
}

class PythonHttpBridge {
  private client: CustomAxiosInstance;
  private isAvailable: boolean = false;
  private lastCheck: number = 0;
  private readonly CHECK_INTERVAL = 30000; // 30 seconds
  private readonly retryConfig: RetryConfig;
  public executeWithCircuitBreaker: <T>(operation: () => Promise<T>) => Promise<T>;


  constructor(config: CustomAxiosRequestConfig = {}, retryConfig: Partial<RetryConfig> = {}) {
    this.retryConfig = { ...DEFAULT_RETRY_CONFIG, ...retryConfig };
    
    this.client = (axios as unknown as { create: (config?: unknown) => CustomAxiosInstance }).create({
      ...DEFAULT_CONFIG,
      ...config,
    });

    // Add circuit breaker protection
    this.executeWithCircuitBreaker = async <T>(operation: () => Promise<T>): Promise<T> => {
      return pythonServiceCircuitBreaker.execute(operation);
    };

    // Add request interceptor for authentication
    this.client.interceptors.request.use(
      (config) => {
        // Add auth token if available
        const token = process.env.PYTHON_SERVICE_TOKEN;
        if (token) {
          config.headers = config.headers || {};
          config.headers.Authorization = `Bearer ${token}`;
        }
        return config;
      },
      (error) => Promise.reject(this.normalizeError(error as CustomAxiosError))
    );

    // Add response interceptor for error handling and retries
    this.client.interceptors.response.use(
      (response) => response,
      async (error: CustomAxiosError) => {
        const { config } = error;
        
        // If no config or max retries exceeded, reject
        if (!config || !this.shouldRetry(error)) {
          return Promise.reject(this.normalizeError(error));
        }

        // Set up retry config
        config.retryCount = (config.retryCount || 0) + 1;
        const delay = this.calculateRetryDelay(config.retryCount);

        // Add jitter to prevent thundering herd
        const jitter = Math.random() * 1000;
        
        // Wait for the delay before retrying
        await new Promise(resolve => setTimeout(resolve, delay + jitter));

        // Retry the request
        return (this.client.request as (config: CustomAxiosRequestConfig) => Promise<CustomAxiosResponse>)(config);
      }
    );
  }

  private shouldRetry(error: CustomAxiosError): boolean {
    const retryCount = error.config?.retryCount || 0;
    
    // Don't retry if we've exceeded max retries
    if (retryCount >= this.retryConfig.maxRetries) {
      return false;
    }

    // Network connection errors (ECONNREFUSED, socket hang up) are always safe to retry
    if (!error.response) {
      return true;
    }

    // Don't retry on file upload endpoints when the server already received and processed the body
    const isUploadEndpoint = error.config?.url?.includes('/upload') || 
                           error.config?.url?.includes('/analysis/');

    // Retry on 5xx server errors and rate limits (except in-flight uploads)
    return (
      (error.response.status >= 500 && !isUploadEndpoint) ||
      (error.response.status === 429 && !isUploadEndpoint)
    );
  }

  private calculateRetryDelay(retryCount: number): number {
    const delay = Math.min(
      this.retryConfig.retryDelay * Math.pow(this.retryConfig.retryBackoffFactor, retryCount - 1),
      this.retryConfig.maxRetryDelay
    );
    return delay;
  }

  private normalizeError(error: CustomAxiosError | Error): PythonBridgeError {
    if (isCustomAxiosError(error)) {
      const { response } = error as CustomAxiosError;
      
      if (response) {
        const status = response.status;
        
        // Standardize error codes based on HTTP status
        let code: string;
        let message: string;
        
        switch (status) {
          case 400:
            code = 'INVALID_REQUEST';
            message = 'Invalid request to AI service';
            break;
          case 401:
            code = 'PYTHON_AUTH_ERROR';
            message = 'AI service authentication failed';
            break;
          case 403:
            code = 'PYTHON_FORBIDDEN';
            message = 'AI service access forbidden';
            break;
          case 404:
            code = 'PYTHON_NOT_FOUND';
            message = 'AI service endpoint not found';
            break;
          case 422:
            code = 'VALIDATION_ERROR';
            message = 'Invalid data provided to AI service';
            break;
          case 500:
            code = 'PYTHON_ERROR';
            message = 'AI service internal error';
            break;
          case 502:
            code = 'PYTHON_DOWN';
            message = 'AI engine temporarily unavailable';
            break;
          case 503:
            code = 'SERVICE_UNAVAILABLE';
            message = 'AI service temporarily unavailable';
            break;
          case 504:
            code = 'ANALYSIS_TIMEOUT';
            message = 'Analysis request timed out';
            break;
          default:
            code = 'PYTHON_ERROR';
            message = `AI service error (${status})`;
        }
        
        const errorMsg = (response.data as { error?: string; message?: string })?.error || 
                         (response.data as { error?: string; message?: string })?.message || 
                         message;

        return new PythonBridgeError(
          typeof errorMsg === 'string' ? errorMsg : message,
          status,
          {
            code,
            message: typeof errorMsg === 'string' ? errorMsg : message,
            originalError: (response.data as { error?: string })?.error,
            status,
            statusText: response.statusText,
            url: error.config?.url,
            timestamp: new Date().toISOString()
          }
        );
      }

      // Network error or timeout
      if (error.code === 'ECONNABORTED') {
        return new PythonBridgeError(
          'The analysis request timed out',
          504,
          {
            code: 'ANALYSIS_TIMEOUT',
            message: 'The analysis request timed out',
            timeout: pythonConfig.requestTimeout,
            timestamp: new Date().toISOString()
          }
        );
      }

      // Connection refused
      if (error.code === 'ECONNREFUSED') {
        return new PythonBridgeError(
          'Cannot connect to AI service (engine offline)',
          503,
          {
            code: 'PYTHON_DOWN',
            message: 'Cannot connect to AI service',
            url: error.config?.url,
            timestamp: new Date().toISOString()
          }
        );
      }

      // Other network errors
      return new PythonBridgeError(
        error.message || 'A network error occurred connecting to AI engine',
        500,
        {
          code: 'NETWORK_ERROR',
          message: error.message || 'A network error occurred',
          timestamp: new Date().toISOString()
        }
      );
    }

    // Non-axios error
    return new PythonBridgeError(
      error.message || 'An unexpected error occurred in AI bridge',
      500,
      {
        code: 'UNKNOWN_ERROR',
        message: error.message || 'An unexpected error occurred',
        timestamp: new Date().toISOString()
      }
    );
  }


  /**
   * Make a request to the Python service with user context
   */
  private async requestWithUser<T = unknown>(
    config: CustomAxiosRequestConfig, 
    user?: { id: string; email: string; role?: string }
  ): Promise<CustomAxiosResponse<ApiResponse<T>>> {
    try {
      // CIRCUIT BREAKER FIX: Execute request within circuit breaker protection
      return await this.executeWithCircuitBreaker(async () => {
        // Add user context to headers if available
        if (user) {
          config.headers = config.headers || {};
          config.headers['X-User-ID'] = user.id;
          config.headers['X-User-Email'] = user.email;
          config.headers['X-User-Role'] = user.role || 'user';
        }
        
        const response = await this.client.request<ApiResponse<T>>({
          ...config,
          retryCount: 0, // Initialize retry count
        });
        return response;
      });
    } catch (error) {
      throw this.normalizeError(error as CustomAxiosError);
    }
  }

  public async postWithUser<T = unknown, D = unknown>(
    url: string, 
    data?: D, 
    user?: { id: string; email: string; role?: string },
    config?: CustomAxiosRequestConfig
  ): Promise<T> {
    const response = await this.requestWithUser<T>({ ...config, method: 'POST', url, data }, user);
    return this.handleResponse(response);
  }

  public async get<T = unknown>(url: string, config?: CustomAxiosRequestConfig): Promise<T> {
    const response = await this.requestWithUser<T>({ ...config, method: 'GET', url });
    return this.handleResponse(response);
  }

  public async post<T = unknown, D = unknown>(url: string, data?: D, config?: CustomAxiosRequestConfig): Promise<T> {
    const response = await this.requestWithUser<T>({ ...config, method: 'POST', url, data });
    return this.handleResponse(response);
  }

  public async put<T = unknown, D = unknown>(url: string, data?: D, config?: CustomAxiosRequestConfig): Promise<T> {
    const response = await this.requestWithUser<T>({ ...config, method: 'PUT', url, data });
    return this.handleResponse(response);
  }

  public async delete<T = unknown>(url: string, config?: CustomAxiosRequestConfig): Promise<T> {
    const response = await this.requestWithUser<T>({ ...config, method: 'DELETE', url });
    return this.handleResponse(response);
  }

  private handleResponse<T>(response: CustomAxiosResponse<ApiResponse<T>>): T {
    // RESPONSE SAFETY FIX: Guard against malformed Python payloads
    if (!response?.data) {
      const error = new Error('Invalid response from AI service') as Error & {
        code?: number | string;
        details?: Record<string, unknown>;
        isTimeout?: boolean;
      };
      error.code = 'INVALID_RESPONSE';
      error.details = {
        code: 'MALFORMED_RESPONSE',
        message: 'AI service returned invalid response',
        timestamp: new Date().toISOString()
      };
      throw error;
    }
    
    const responseData = response.data as any;

    // Check if explicitly marked as error
    if (responseData.status === 'error' || responseData.success === false) {
      const error = new Error(
        responseData.error?.message || 
        responseData.message || 
        (typeof responseData.error === 'string' ? responseData.error : undefined) ||
        'Request failed'
      ) as Error & {
        code?: number | string;
        details?: Record<string, unknown>;
        isTimeout?: boolean;
      };
      
      error.code = responseData.error?.code || responseData.code || (response.status >= 400 ? response.status : 500);
      error.details = responseData.error?.details || responseData.details || {};
      
      if (response.status === 408 || 
          String(responseData.error?.code) === 'TIMEOUT' || 
          responseData.error?.code === 408 ||
          String(responseData.code) === 'TIMEOUT') {
        error.isTimeout = true;
      }
      
      throw error;
    }
    
    // For HTTP 2xx successful responses
    if (response.status >= 200 && response.status < 300) {
      if (responseData.data !== undefined && responseData.success === true) {
        return responseData.data as T;
      }
      return responseData as T;
    }

    // Fail with structured error for non-2xx statuses
    const error = new Error(
      responseData.error?.message || 
      responseData.message || 
      (typeof responseData.error === 'string' ? responseData.error : undefined) ||
      `Request failed with status ${response.status}`
    ) as Error & {
      code?: number | string;
      details?: Record<string, unknown>;
      isTimeout?: boolean;
    };
    
    error.code = responseData.error?.code || responseData.code || response.status || 500;
    error.details = responseData.error?.details || responseData.details || {};
    throw error;
  }

  async checkServiceHealth(): Promise<boolean> {
    const now = Date.now();
    
    // Only check once per CHECK_INTERVAL
    if (now - this.lastCheck < this.CHECK_INTERVAL) {
      return this.isAvailable;
    }

    try {
      const response = await this.requestWithUser({
        url: '/health',
        method: 'GET',
        timeout: 5000,
      });
      
      this.isAvailable = response.status === 200 && ((response.data as { status?: string })?.status === 'healthy' || (response.data as { status?: string })?.status === 'alive' || response.data?.success === true);
    } catch (error) {
      logger.error('Python service health check failed', { 
        error: error instanceof Error ? error.message : 'Unknown error' 
      });
      this.isAvailable = false;
    }

    this.lastCheck = now;
    return this.isAvailable;
  }

  /**
   * Refresh the authentication token
   */
  private async refreshToken(): Promise<void> {
    try {
      const response = await (axios as { post: (url: string, data?: unknown, config?: unknown) => Promise<{ data: { token: string } }> }).post(
        `${DEFAULT_CONFIG.baseURL}/auth/refresh`,
        {},
        {
          headers: {
            'Content-Type': 'application/json',
          },
        }
      );

      const { token } = response.data;
      // Update the default headers
      this.client.defaults.headers.common['Authorization'] = `Bearer ${token}`;
      
      // Update the environment variable if needed
      if (process.env.PYTHON_SERVICE_TOKEN) {
        process.env.PYTHON_SERVICE_TOKEN = token;
      }
    } catch (error) {
      logger.error('Failed to refresh Python service token', {
        error: error instanceof Error ? error.message : 'Unknown error',
      });
      // TOKEN REFRESH SAFETY: Add safe fallback if token refresh fails
      // Don't throw - continue with existing token and let auth be handled at request level
      logger.warn('Continuing with existing token - auth will be validated per request');
    }
  }


  /**
   * Get the current status of the Python service
   */
  getStatus() {
    return {
      isAvailable: this.isAvailable,
      lastCheck: new Date(this.lastCheck).toISOString(),
      baseURL: this.client.defaults.baseURL,
    };
  }
}

// Create a singleton instance
export const pythonBridge = new PythonHttpBridge();

// Export for health checks
export const checkPythonService = (): Promise<boolean> => {
  return pythonBridge.checkServiceHealth();
};

export default pythonBridge;

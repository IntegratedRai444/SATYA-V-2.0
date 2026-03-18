import axios, { AxiosInstance, AxiosResponse, AxiosRequestConfig } from 'axios';
import { supabase } from '@/lib/supabaseSingleton';
import { handleError, NetworkError, TimeoutError, AuthenticationError, AuthorizationError, NotFoundError, RateLimitError, ServerError } from '@/lib/utils/errorHandling';

// Export types needed by services
export interface ApiResponse<T = unknown> {
  success: boolean;
  data?: T;
  error?: string;
}

export interface DashboardStats {
  totalScans: number;
  manipulatedScans: number;
  averageConfidence: number;
  scanRate: number;
}

export interface ExtendedDashboardStats {
  analyzedMedia: { count: number; growth: string };
  detectedDeepfakes: { count: number; growth: string };
  avgDetectionTime: { time: string; improvement: string };
  detectionAccuracy: { percentage: number; improvement: string };
  dailyActivity: Array<{
    date: string;
    analyses: number;
    deepfakes: number;
  }>;
}

// Request configuration
export interface RequestConfig extends AxiosRequestConfig {
  timeout?: number;
}

// Default timeouts for different request types
const DEFAULT_TIMEOUTS = {
  default: 30000,
  upload: 300000, // 5 minutes for uploads
  analysis: 600000, // 10 minutes for analysis
};

// Create base axios instance
const createApiClient = (): AxiosInstance => {
  const baseURL = import.meta.env.VITE_API_URL || 'http://localhost:5001/api/v2'; // ✅ FIXED: Include /v2 in baseURL
  
  const client = axios.create({
    baseURL,
    timeout: DEFAULT_TIMEOUTS.default,
    headers: {
      'Content-Type': 'application/json',
    },
  });

  // Request interceptor for authentication
  client.interceptors.request.use(
    async (config) => {
      try {
        // Wait for session to be ready
        let retries = 0;
        const maxRetries = 5;
        let session = null;
        
        while (!session && retries < maxRetries) {
          const { data: sessionData } = await supabase.auth.getSession();
          session = sessionData.session;
          
          if (!session) {
            // Wait a bit and retry
            await new Promise(resolve => setTimeout(resolve, 100));
            retries++;
          }
        }
        
        if (session?.access_token) {
          config.headers.Authorization = `Bearer ${session.access_token}`;
        } else if ((config as any).requiresAuth !== false) {
          // Only throw error if auth is required for this request
          throw new Error('Authentication required but no session available');
        }
      } catch (error) {
        console.warn('Failed to get auth token for request:', error);
        if ((config as any).requiresAuth !== false) {
          throw error;
        }
      }
      
      // Add request ID for tracking
      config.headers['X-Request-ID'] = crypto.randomUUID();
      return config;
    },
    (error) => Promise.reject(error)
  );

  // Response interceptor for error handling
  client.interceptors.response.use(
    (response) => response,
    (error) => {
      // Convert axios errors to standardized application errors
      if (error.code === 'ECONNABORTED') {
        throw new TimeoutError('Request timed out');
      }

      if (!error.response) {
        throw new NetworkError('Network error occurred');
      }

      const { status, data } = error.response;
      
      switch (status) {
        case 401:
          throw new AuthenticationError(data?.message || 'Authentication failed');
        case 403:
          throw new AuthorizationError(data?.message || 'Access denied');
        case 404:
          throw new NotFoundError(data?.message || 'Resource not found');
        case 429:
          throw new RateLimitError(data?.message || 'Too many requests');
        case 500:
        case 502:
        case 503:
        case 504:
          throw new ServerError(data?.message || 'Server error occurred');
        default:
          throw handleError(error, 'API Request');
      }
    }
  );

  return client;
};

// Create and export singleton instance
export const apiClient = createApiClient();

// Simplified HTTP methods
export const api = {
  get: <T = unknown>(url: string, config?: RequestConfig): Promise<AxiosResponse<T>> => {
    return apiClient.get<T>(url, { 
      ...config, 
      timeout: config?.timeout || DEFAULT_TIMEOUTS.default 
    });
  },

  post: <T = unknown>(url: string, data?: unknown, config?: RequestConfig): Promise<AxiosResponse<T>> => {
    return apiClient.post<T>(url, data, { 
      ...config, 
      timeout: config?.timeout || DEFAULT_TIMEOUTS.default 
    });
  },

  put: <T = unknown>(url: string, data?: unknown, config?: RequestConfig): Promise<AxiosResponse<T>> => {
    return apiClient.put<T>(url, data, { 
      ...config, 
      timeout: config?.timeout || DEFAULT_TIMEOUTS.default 
    });
  },

  patch: <T = unknown>(url: string, data?: unknown, config?: RequestConfig): Promise<AxiosResponse<T>> => {
    return apiClient.patch<T>(url, data, { 
      ...config, 
      timeout: config?.timeout || DEFAULT_TIMEOUTS.default 
    });
  },

  delete: <T = unknown>(url: string, config?: RequestConfig): Promise<AxiosResponse<T>> => {
    return apiClient.delete<T>(url, { 
      ...config, 
      timeout: config?.timeout || DEFAULT_TIMEOUTS.default 
    });
  },

  // Specialized methods for different request types
  upload: <T = unknown>(url: string, data: FormData, config?: RequestConfig): Promise<AxiosResponse<T>> => {
    return apiClient.post<T>(url, data, { 
      ...config, 
      timeout: config?.timeout || DEFAULT_TIMEOUTS.upload,
      headers: {
        'Content-Type': 'multipart/form-data',
        ...config?.headers,
      }
    });
  },

  analysis: <T = unknown>(url: string, data?: unknown, config?: RequestConfig): Promise<AxiosResponse<T>> => {
    return apiClient.post<T>(url, data, { 
      ...config, 
      timeout: config?.timeout || DEFAULT_TIMEOUTS.analysis 
    });
  },
};

export default api;

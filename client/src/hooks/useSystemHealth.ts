import { useState, useEffect, useCallback } from 'react';

export interface SystemHealth {
  aiEngine: 'Online' | 'Offline';
  inferenceMode: 'CPU' | 'GPU';
  modelsLoaded: {
    image: boolean;
    video: boolean;
    audio: boolean;
    multimodal: boolean;
  };
  apiStatus: 'Running' | 'Error';
  pythonService: 'Connected' | 'Disconnected';
  lastInference: string | null;
  avgInferenceTime: number | null;
}

export const useSystemHealth = () => {
  const [systemHealth, setSystemHealth] = useState<SystemHealth>({
    aiEngine: 'Online',
    inferenceMode: 'CPU',
    modelsLoaded: {
      image: true,
      video: true,
      audio: true,
      multimodal: true,
    },
    apiStatus: 'Running',
    pythonService: 'Connected',
    lastInference: null,
    avgInferenceTime: null,
  });

  const [isChecking, setIsChecking] = useState(false);

  const checkSystemHealth = useCallback(async () => {
    setIsChecking(true);
    
    try {
      const apiUrl = import.meta.env.VITE_API_URL || '';
      // Build health endpoint URL from VITE_API_URL or relative /health
      const baseUrl = apiUrl.replace(/\/api\/v2\/?$/, '').replace(/\/api\/?$/, '');
      const healthUrl = baseUrl ? `${baseUrl}/health` : '/health';

      const response = await fetch(healthUrl, { method: 'GET' })
        .then(async (res) => {
          if (!res.ok) return false;
          return await res.json().catch(() => ({ status: 'ok' }));
        })
        .catch(() => false);

      const isHealthy = Boolean(response);

      setSystemHealth(prev => ({
        ...prev,
        apiStatus: isHealthy ? 'Running' : 'Error',
        pythonService: isHealthy ? 'Connected' : 'Disconnected',
        aiEngine: isHealthy ? 'Online' : 'Offline',
      }));
    } catch {
      setSystemHealth(prev => ({
        ...prev,
        apiStatus: 'Error',
        pythonService: 'Disconnected',
        aiEngine: 'Offline',
      }));
    } finally {
      setIsChecking(false);
    }
  }, []);

  // Health check deferred to avoid blocking initial render
  useEffect(() => {
    const timer = setTimeout(() => {
      checkSystemHealth();
    }, 2000);

    return () => clearTimeout(timer);
  }, [checkSystemHealth]);

  // Update inference metrics
  const updateInferenceMetrics = useCallback((data: {
    timestamp: string;
    inferenceTime: number;
  }) => {
    setSystemHealth(prev => ({
      ...prev,
      lastInference: data.timestamp,
      avgInferenceTime: data.inferenceTime,
    }));
  }, []);

  return {
    systemHealth,
    isChecking,
    checkSystemHealth,
    updateInferenceMetrics,
  };
};

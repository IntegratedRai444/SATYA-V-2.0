

import { useQuery, useMutation, useQueryClient } from '@tanstack/react-query';
import { apiClient } from '../lib/api';
import { analysisService } from '../lib/api/services/analysisService';

// Types
export interface AnalysisResult {
  id: string;
  type: 'image' | 'video' | 'audio' | 'text';
  status: 'processing' | 'completed' | 'failed';
  proof?: AnalysisProof;
  result?: {
    isAuthentic: boolean;
    confidence: number;
    details: Record<string, unknown>;
    metrics: {
      processingTime: number;
      modelVersion: string;
    };
  };
  error?: string;
  createdAt: string;
  updatedAt: string;
  fileName: string;
  fileSize: number;
  userId?: string;
  requestId?: string;
}

export interface AnalysisProof {
  model_name: string;
  model_version: string;
  modality: string;
  timestamp: string;
  inference_duration: number;
  frames_analyzed: number;
  signature: string;
  metadata: {
    request_id: string;
    user_id: string;
    analysis_type: string;
    content_size: number;
  };
}

export interface HistoryItem {
  id: string;
  reportCode?: string;
  jobId?: string;
  fileName?: string;
  file_name?: string;
  filename?: string;
  modality: 'image' | 'video' | 'audio' | 'text' | string;
  type?: string;
  status?: string;
  confidence?: number;
  confidence_score?: number;
  isAuthentic?: boolean;
  is_deepfake?: boolean;
  authenticity?: string;
  created_at?: string;
  createdAt?: string;
  timestamp?: string;
  updated_at?: string;
  result?: any;
  detection_details?: any;
  detectionDetails?: any;
  metadata?: Record<string, any>;
  summary?: {
    findings?: string[];
  };
  key_findings?: string[];
}

const LOCAL_STORAGE_KEY = 'satya_local_scan_history';

export const getLocalScanHistory = (): HistoryItem[] => {
  try {
    const raw = localStorage.getItem(LOCAL_STORAGE_KEY);
    return raw ? JSON.parse(raw) : [];
  } catch {
    return [];
  }
};

export const saveLocalScanRecord = (item: Partial<HistoryItem>) => {
  try {
    const existing = getLocalScanHistory();
    const id = item.id || item.jobId || `scan_${Date.now()}`;
    const normalized: HistoryItem = {
      id,
      jobId: id,
      reportCode: item.reportCode || `SATYA-${new Date().toISOString().slice(0,10).replace(/-/g, '')}-${Math.floor(1000 + Math.random() * 9000)}`,
      fileName: item.fileName || item.file_name || item.filename || 'media_analysis',
      modality: item.modality || item.type || 'image',
      confidence: typeof item.confidence === 'number' ? item.confidence : 0.95,
      isAuthentic: item.isAuthentic !== undefined ? item.isAuthentic : !item.is_deepfake,
      authenticity: item.authenticity || (item.is_deepfake ? 'MANIPULATED MEDIA' : 'AUTHENTIC MEDIA'),
      status: item.status || 'completed',
      created_at: item.created_at || item.createdAt || new Date().toISOString(),
      createdAt: item.created_at || item.createdAt || new Date().toISOString(),
      result: item.result || null,
      detection_details: item.detection_details || item.detectionDetails || null,
      key_findings: item.key_findings || []
    };
    const updated = [normalized, ...existing.filter(e => e.id !== id)].slice(0, 100);
    localStorage.setItem(LOCAL_STORAGE_KEY, JSON.stringify(updated));
  } catch (err) {
    console.warn('Failed to save local scan record:', err);
  }
};

export const clearLocalScanHistory = () => {
  try {
    localStorage.removeItem(LOCAL_STORAGE_KEY);
  } catch (_err) {
    // Ignore storage clear errors in restricted browser contexts
  }
};

export interface DashboardStats {
  totalAnalyses: number;
  deepfakeDetected: number;
  realDetected: number;
  avgConfidence: number;
  last7Days: Array<{
    date: string;
    count: number;
    deepfakes: number;
  }>;
}

export interface UserAnalytics {
  usageByType: {
    image: number;
    audio: number;
    video: number;
    text: number;
  };
  recentActivity: Array<{
    id: string;
    modality: string;
    createdAt: string;
    confidence: number;
    isAuthentic: boolean;
    fileName: string;
  }>;
}

// Analysis Hooks
export const useImageAnalysis = () => {
  const queryClient = useQueryClient();
  
  const analyzeImage = useMutation({
    mutationFn: async ({ file, options }: { file: File; options?: Record<string, unknown> }) => {
      const response = await analysisService.analyzeImage(file, options);
      return response;
    },
    onSuccess: (data, variables) => {
      const isFake = data?.result?.prediction === 'FAKE' || data?.result?.is_deepfake || data?.data?.result?.prediction === 'FAKE';
      const conf = data?.result?.confidence ?? data?.data?.result?.confidence ?? 0.95;
      saveLocalScanRecord({
        id: data?.jobId || data?.data?.jobId,
        fileName: variables.file.name,
        modality: 'image',
        confidence: conf,
        isAuthentic: !isFake,
        authenticity: isFake ? 'MANIPULATED MEDIA' : 'AUTHENTIC MEDIA',
        result: data?.result || data?.data?.result,
        detection_details: data?.details || data?.data?.details
      });
      queryClient.invalidateQueries({ queryKey: ['analysis-history'] });
      queryClient.invalidateQueries({ queryKey: ['dashboard-stats'] });
    }
  });

  return {
    analyzeImage: analyzeImage.mutateAsync,
    isAnalyzing: analyzeImage.isPending,
    error: analyzeImage.error,
    data: analyzeImage.data
  };
};

export const useAudioAnalysis = () => {
  const queryClient = useQueryClient();
  
  const analyzeAudio = useMutation({
    mutationFn: async ({ file, options }: { file: File; options?: Record<string, unknown> }) => {
      const response = await analysisService.analyzeAudio(file, options);
      return response;
    },
    onSuccess: (data, variables) => {
      const isFake = data?.result?.prediction === 'FAKE' || data?.result?.is_deepfake || data?.data?.result?.prediction === 'FAKE';
      const conf = data?.result?.confidence ?? data?.data?.result?.confidence ?? 0.95;
      saveLocalScanRecord({
        id: data?.jobId || data?.data?.jobId,
        fileName: variables.file.name,
        modality: 'audio',
        confidence: conf,
        isAuthentic: !isFake,
        authenticity: isFake ? 'MANIPULATED MEDIA' : 'AUTHENTIC MEDIA',
        result: data?.result || data?.data?.result,
        detection_details: data?.details || data?.data?.details
      });
      queryClient.invalidateQueries({ queryKey: ['analysis-history'] });
      queryClient.invalidateQueries({ queryKey: ['dashboard-stats'] });
    }
  });

  return {
    analyzeAudio: analyzeAudio.mutateAsync,
    isAnalyzing: analyzeAudio.isPending,
    error: analyzeAudio.error,
    data: analyzeAudio.data
  };
};

export const useVideoAnalysis = () => {
  const queryClient = useQueryClient();
  
  const analyzeVideo = useMutation({
    mutationFn: async ({ file, options }: { file: File; options?: Record<string, unknown> }) => {
      const response = await analysisService.analyzeVideo(file, options);
      return response;
    },
    onSuccess: (data, variables) => {
      const isFake = data?.result?.prediction === 'FAKE' || data?.result?.is_deepfake || data?.data?.result?.prediction === 'FAKE';
      const conf = data?.result?.confidence ?? data?.data?.result?.confidence ?? 0.95;
      saveLocalScanRecord({
        id: data?.jobId || data?.data?.jobId,
        fileName: variables.file.name,
        modality: 'video',
        confidence: conf,
        isAuthentic: !isFake,
        authenticity: isFake ? 'MANIPULATED MEDIA' : 'AUTHENTIC MEDIA',
        result: data?.result || data?.data?.result,
        detection_details: data?.details || data?.data?.details
      });
      queryClient.invalidateQueries({ queryKey: ['analysis-history'] });
      queryClient.invalidateQueries({ queryKey: ['dashboard-stats'] });
    }
  });

  return {
    analyzeVideo: analyzeVideo.mutateAsync,
    isAnalyzing: analyzeVideo.isPending,
    error: analyzeVideo.error,
    data: analyzeVideo.data
  };
};

// Text Analysis Hook
export const useTextAnalysis = () => {
  const queryClient = useQueryClient();
  
  const analyzeText = useMutation({
    mutationFn: async ({ text }: { text: string }) => {
      const response = await apiClient.post('/analysis/text', { text });
      
      if (!response?.data?.success) {
        throw new Error(response?.data?.error || 'Failed to start text analysis');
      }
      
      return response.data;
    },
    onSuccess: (data, variables) => {
      const res = data?.data?.result || data?.result;
      const isFake = res?.prediction === 'AI-GENERATED' || res?.prediction === 'FAKE' || res?.is_deepfake;
      const conf = res?.confidence ?? 0.95;
      const snippet = variables.text.length > 35 ? variables.text.slice(0, 35) + '...' : variables.text;
      saveLocalScanRecord({
        id: data?.data?.jobId || data?.jobId,
        fileName: `Text: "${snippet}"`,
        modality: 'text',
        confidence: conf,
        isAuthentic: !isFake,
        authenticity: isFake ? 'MANIPULATED MEDIA' : 'AUTHENTIC MEDIA',
        result: res,
        detection_details: data?.data?.details || data?.details
      });
      queryClient.invalidateQueries({ queryKey: ['analysis-history'] });
      queryClient.invalidateQueries({ queryKey: ['dashboard-stats'] });
    }
  });

  return {
    analyzeText: analyzeText.mutateAsync,
    isAnalyzing: analyzeText.isPending,
    error: analyzeText.error,
    data: analyzeText.data
  };
};

// History Hooks
export const useAnalysisHistory = (options?: { limit?: number }) => {
  const queryClient = useQueryClient();
  
  const { data, isLoading, error, refetch } = useQuery({
    queryKey: ['analysis-history', options?.limit],
    queryFn: async () => {
      try {
        const response: any = await apiClient.get('/history', {
          params: options
        });
        const serverJobs = response?.data?.data?.jobs || response?.data?.jobs || response?.jobs || [];
        const localJobs = getLocalScanHistory();
        
        // Merge server and local history seamlessly by ID
        const seen = new Set();
        const merged: HistoryItem[] = [];
        
        for (const job of [...serverJobs, ...localJobs]) {
          const id = job.id || job.jobId;
          if (id && !seen.has(id)) {
            seen.add(id);
            merged.push(job);
          } else if (!id) {
            merged.push(job);
          }
        }
        
        return merged;
      } catch (err) {
        console.warn('Backend history fetch failed, using local cache:', err);
        return getLocalScanHistory();
      }
    },
    staleTime: 5 * 1000,
  });

  const clearHistory = async () => {
    try {
      await apiClient.delete('/history');
    } catch (_err) {
      // Ignore backend delete error and proceed with local cache invalidation
    }
    clearLocalScanHistory();
    queryClient.invalidateQueries({ queryKey: ['analysis-history'] });
    queryClient.invalidateQueries({ queryKey: ['dashboard-stats'] });
  };

  const deleteHistoryItem = async (jobId: string) => {
    try {
      await apiClient.delete(`/history/${jobId}`);
    } catch (_err) {
      // Ignore remote delete failures and clean local state
    }
    try {
      const local = getLocalScanHistory().filter(j => j.id !== jobId && j.jobId !== jobId);
      localStorage.setItem(LOCAL_STORAGE_KEY, JSON.stringify(local));
    } catch (_err) {
      // Ignore local storage errors
    }
    queryClient.invalidateQueries({ queryKey: ['analysis-history'] });
    queryClient.invalidateQueries({ queryKey: ['dashboard-stats'] });
  };

  return {
    history: Array.isArray(data) ? data : [],
    isLoading,
    error,
    refetch,
    clearHistory,
    deleteHistoryItem
  };
};

// Dashboard Hooks
export const useDashboardStats = () => {
  return useQuery({
    queryKey: ['dashboard-stats'],
    queryFn: async () => {
      const response = await apiClient.get('/dashboard/stats');
      return response.data as DashboardStats;
    },
    staleTime: 5 * 60 * 1000, // 5 minutes
    refetchInterval: 30 * 1000, // 30 seconds
    placeholderData: {
      totalAnalyses: 0,
      deepfakeDetected: 0,
      realDetected: 0,
      avgConfidence: 0,
      last7Days: []
    }
  });
};

export const useUserAnalytics = () => {
  return useQuery({
    queryKey: ['user-analytics'],
    queryFn: async () => {
      const response = await apiClient.get('/dashboard/analytics');
      return response.data as UserAnalytics;
    },
    staleTime: 10 * 60 * 1000, // 10 minutes
  });
};
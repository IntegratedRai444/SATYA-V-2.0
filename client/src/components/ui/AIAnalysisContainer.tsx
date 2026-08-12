import React, { useState, useCallback, useEffect, useRef } from 'react';
import { motion, AnimatePresence } from 'framer-motion';
import { Upload, AlertCircle } from 'lucide-react';
import { AIAnalysisLoader } from './AIAnalysisLoader';
import { AIResultDisplay } from './AIResultDisplay';
import apiClient from '@/lib/api';

type AnalysisState = 'idle' | 'uploading' | 'processing' | 'completed' | 'error';

interface AIAnalysisContainerProps {
  onAnalysisComplete?: (result: any) => void;
  acceptTypes?: string;
  maxFileSize?: number;
}

export interface JobResult {
  status: 'processing' | 'completed' | 'failed';
  result?: {
    prediction: 'real' | 'fake';
    confidence: number;
    processingTime?: number;
    analysis?: any;
  };
  error?: string;
}

export const AIAnalysisContainer: React.FC<AIAnalysisContainerProps> = ({
  onAnalysisComplete,
  acceptTypes = "image/*,video/*", // Audio disabled for production
  maxFileSize = 50 * 1024 * 1024 // 50MB
}) => {
  const [state, setState] = useState<AnalysisState>('idle');
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [result, setResult] = useState<any>(null);
  const [error, setError] = useState<string | null>(null);
  const [dragActive, setDragActive] = useState(false);
  const [jobId, setJobId] = useState<string | null>(null);
  const pollingIntervalRef = useRef<ReturnType<typeof setTimeout> | null>(null);

  const handleFileSelect = useCallback((file: File) => {
    // Validate file size
    if (file.size > maxFileSize) {
      setError(`File size exceeds ${maxFileSize / (1024 * 1024)}MB limit`);
      setState('error');
      return;
    }

    // Validate file type
    const validTypes = acceptTypes.split(',').map(type => type.trim());
    const isValidType = validTypes.some(type => {
      if (type.endsWith('/*')) {
        return file.type.startsWith(type.slice(0, -1));
      }
      return file.type === type;
    });

    if (!isValidType) {
      setError(`Invalid file type. Accepted types: ${acceptTypes}`);
      setState('error');
      return;
    }

    setSelectedFile(file);
    setError(null);
    setState('uploading');

    // Call real backend API
    uploadAndAnalyze(file);
  }, [maxFileSize, acceptTypes]);

  const uploadAndAnalyze = async (file: File) => {
    try {
      // Create FormData for file upload
      const formData = new FormData();
      formData.append('file', file);

      // Submit to backend for analysis
      const response = await apiClient.post<{ 
        success: boolean; 
        data: { 
          taskId: string; 
          jobId: string; 
          status: string;
        };
        message: string;
      }>('/api/v2/analyze', formData, {
        headers: {
          'Content-Type': 'multipart/form-data',
        },
        timeout: 300000, // 5 minutes for upload
      });

      if (!response.data.success || !response.data.data.jobId) {
        throw new Error('No job ID received from server');
      }

      setJobId(response.data.data.jobId);
      setState('processing');
      
      // Start polling for results
      startPolling(response.data.data.jobId);
      
    } catch (err) {
      const errorMessage = err instanceof Error ? err.message : 'Upload failed';
      setError(errorMessage);
      setState('error');
    }
  };

  const startPolling = (targetJobId: string) => {
    // Clear any existing polling
    if (pollingIntervalRef.current) {
      clearInterval(pollingIntervalRef.current);
    }

    // Poll every 2 seconds
    pollingIntervalRef.current = setInterval(() => {
      checkJobStatus(targetJobId);
    }, 2000);
  };

  const checkJobStatus = async (targetJobId: string) => {
    try {
      const response = await apiClient.get<{
        success: boolean;
        data?: {
          id: string;
          status: 'pending' | 'processing' | 'completed' | 'failed';
          result?: any;
          confidence_score?: number;
          detection_details?: any;
          error?: string;
        };
      }>(`/api/v2/tasks/${targetJobId}`);
      const taskData = response.data.data;

      if (!response.data.success || !taskData) {
        // Task not found or error - continue polling
        return;
      }

      if (taskData.status === 'completed' && taskData.result) {
        // Job completed - show real result
        const confidenceScore = taskData.confidence_score ?? 0;
        const result = {
          prediction: confidenceScore > 0.7 ? 'fake' : 'real',
          confidence: confidenceScore,
          processingTime: taskData.result?.processingTime || 0,
          analysis: taskData.detection_details || taskData.result,
          case_id: targetJobId || jobId || taskData.id,
          analysis_date: new Date().toISOString()
        };
        
        setResult(result);
        setState('completed');
        onAnalysisComplete?.(result);
        
        // Stop polling
        if (pollingIntervalRef.current) {
          clearInterval(pollingIntervalRef.current);
          pollingIntervalRef.current = null;
        }
      } else if (taskData.status === 'failed') {
        // Job failed
        setError(taskData.error || 'Analysis failed');
        setState('error');
        
        // Stop polling
        if (pollingIntervalRef.current) {
          clearInterval(pollingIntervalRef.current);
          pollingIntervalRef.current = null;
        }
      }
      // If still pending or processing, continue polling
    } catch (err) {
      console.error('Error checking job status:', err);
      // Don't stop polling on network errors, just continue
    }
  };

  // Cleanup polling on unmount
  useEffect(() => {
    return () => {
      if (pollingIntervalRef.current) {
        clearInterval(pollingIntervalRef.current);
      }
    };
  }, []);

  const handleDrag = useCallback((e: React.DragEvent) => {
    e.preventDefault();
    e.stopPropagation();
    if (e.type === "dragenter" || e.type === "dragover") {
      setDragActive(true);
    } else if (e.type === "dragleave") {
      setDragActive(false);
    }
  }, []);

  const handleDrop = useCallback((e: React.DragEvent) => {
    e.preventDefault();
    e.stopPropagation();
    setDragActive(false);

    if (e.dataTransfer.files && e.dataTransfer.files[0]) {
      handleFileSelect(e.dataTransfer.files[0]);
    }
  }, [handleFileSelect]);

  const handleFileChange = useCallback((e: React.ChangeEvent<HTMLInputElement>) => {
    if (e.target.files && e.target.files[0]) {
      handleFileSelect(e.target.files[0]);
    }
  }, [handleFileSelect]);

  const handleReset = useCallback(() => {
    // Stop polling if active
    if (pollingIntervalRef.current) {
      clearInterval(pollingIntervalRef.current);
      pollingIntervalRef.current = null;
    }
    
    setState('idle');
    setSelectedFile(null);
    setResult(null);
    setError(null);
    setJobId(null);
  }, []);

  return (
    <div className="w-full max-w-4xl mx-auto">
      <AnimatePresence mode="wait">
        {state === 'idle' && (
          <motion.div
            initial={{ opacity: 0, scale: 0.95 }}
            animate={{ opacity: 1, scale: 1 }}
            exit={{ opacity: 0, scale: 0.95 }}
            className="space-y-6"
          >
            {/* Upload Area */}
            <div
              className={`relative border-2 border-dashed rounded-3xl p-12 text-center transition-all ${
                dragActive
                  ? 'border-blue-500 bg-blue-500/10 scale-105'
                  : 'border-slate-600 bg-slate-800/50 hover:border-slate-500 hover:bg-slate-800/70'
              }`}
              onDragEnter={handleDrag}
              onDragLeave={handleDrag}
              onDragOver={handleDrag}
              onDrop={handleDrop}
            >
              <input
                type="file"
                accept={acceptTypes}
                onChange={handleFileChange}
                className="absolute inset-0 w-full h-full opacity-0 cursor-pointer"
              />
              
              <div className="space-y-4">
                <motion.div
                  animate={{ y: dragActive ? -5 : 0 }}
                  transition={{ type: "spring", stiffness: 300, damping: 20 }}
                >
                  <Upload className="w-16 h-16 text-blue-400 mx-auto" />
                </motion.div>
                
                <div>
                  <h3 className="text-xl font-semibold text-white mb-2">
                    Drop your file here or click to browse
                  </h3>
                  <p className="text-slate-400">
                    Supported formats: {acceptTypes.replace(/\*/g, 'files')}
                  </p>
                  <p className="text-slate-500 text-sm mt-1">
                    Maximum file size: {maxFileSize / (1024 * 1024)}MB
                  </p>
                </div>
              </div>
            </div>

            {/* Feature Cards */}
            <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
              {[
                {
                  icon: '🧠',
                  title: 'AI-Powered',
                  description: 'Advanced deepfake detection using neural networks'
                },
                {
                  icon: '⚡',
                  title: 'Fast Analysis',
                  description: 'Get results in seconds with optimized models'
                },
                {
                  icon: '🛡️',
                  title: 'Secure & Private',
                  description: 'Your files are processed securely and never stored'
                }
              ].map((feature, index) => (
                <motion.div
                  key={index}
                  initial={{ opacity: 0, y: 20 }}
                  animate={{ opacity: 1, y: 0 }}
                  transition={{ delay: index * 0.1 }}
                  className="bg-gradient-to-br from-slate-800/50 to-slate-900/50 backdrop-blur-sm rounded-xl p-6 border border-slate-700/50"
                >
                  <div className="text-3xl mb-3">{feature.icon}</div>
                  <h4 className="text-lg font-semibold text-white mb-2">{feature.title}</h4>
                  <p className="text-slate-400 text-sm">{feature.description}</p>
                </motion.div>
              ))}
            </div>
          </motion.div>
        )}

        {(state === 'processing' || state === 'uploading') && (
          <AIAnalysisLoader
            isActive={true}
            onComplete={() => setState('completed')}
            error={error}
            fileName={selectedFile?.name}
          />
        )}

        {state === 'completed' && result && (
          <AIResultDisplay
            result={result}
            fileName={selectedFile?.name}
            onReset={handleReset}
          />
        )}

        {state === 'error' && (
          <motion.div
            initial={{ opacity: 0, scale: 0.95 }}
            animate={{ opacity: 1, scale: 1 }}
            className="text-center space-y-6"
          >
            <div className="bg-red-900/20 border border-red-500/50 rounded-3xl p-8 backdrop-blur-sm">
              <div className="w-16 h-16 bg-red-500/20 rounded-full flex items-center justify-center mx-auto mb-4">
                <AlertCircle className="w-8 h-8 text-red-400" />
              </div>
              
              <h3 className="text-xl font-semibold text-white mb-2">Analysis Failed</h3>
              <p className="text-slate-300 mb-6">{error}</p>
              
              <div className="space-y-3">
                <button
                  onClick={handleReset}
                  className="px-6 py-3 bg-blue-500 text-white font-medium rounded-xl hover:bg-blue-600 transition-colors"
                >
                  Try Again
                </button>
                <button
                  onClick={handleReset}
                  className="block mx-auto text-slate-400 hover:text-white transition-colors"
                >
                  Start Over
                </button>
              </div>
            </div>
          </motion.div>
        )}
      </AnimatePresence>
    </div>
  );
};

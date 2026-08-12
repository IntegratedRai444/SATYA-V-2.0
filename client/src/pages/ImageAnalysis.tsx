import React, { useState, useCallback, useEffect } from 'react';
import { Loader2, Upload, Eye, CheckCircle, AlertCircle, FileText, BarChart3, Camera } from 'lucide-react';
import { useImageAnalysis } from '@/hooks/useApi';
import { useWebSocket } from '@/hooks/useWebSocket';
import { ErrorBoundary } from '@/components/ui/ErrorBoundary';

interface LocalAnalysisResult {
  result: {
    isAuthentic: boolean;
    confidence: number;
    details: {
      isDeepfake: boolean;
      modelInfo: Record<string, unknown>;
    };
    metrics: {
      processingTime: number;
      modelVersion: string;
    };
  };
  error?: string;
  key_findings?: string[];
  detailed_analysis?: Record<string, unknown>;
  case_id?: string;
  analysis_date?: string;
  technical_details?: {
    processing_time_seconds?: number;
    model_used?: string;
    model_version?: string;
  };
}

const ImageAnalysis = () => {
  const [dragActive, setDragActive] = useState(false);
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [error, setError] = useState('');
  const [analysisResult, setAnalysisResult] = useState<LocalAnalysisResult | null>(null);
  const [jobId, setJobId] = useState<string | null>(null);
  const { analyzeImage, isAnalyzing } = useImageAnalysis();
  
  // 🔧 WEBSOCKET LISTENER FOR JOB UPDATES
  const { subscribeToJob, getJobProgress, unsubscribeFromJob } = useWebSocket({ autoConnect: true });
  
  // Subscribe to job updates when jobId changes
  useEffect(() => {
    if (jobId) {
      console.log('🔍 DEBUG: Subscribing to job updates for:', jobId);
      subscribeToJob(jobId);
      
      // Check for existing progress
      const progress = getJobProgress(jobId);
      if (progress) {
        console.log('🔍 DEBUG: Found existing job progress:', progress);
        
        if (progress.status === 'completed') {
          setAnalysisResult({
            result: {
              isAuthentic: !(progress.result as any)?.details?.isDeepfake || true,
              confidence: (progress.metrics as any)?.confidence || 0,
              details: {
                isDeepfake: (progress.result as any)?.details?.isDeepfake || false,
                modelInfo: (progress.result as any)?.details?.modelInfo || {},
              },
              metrics: {
                processingTime: (progress.metrics as any)?.processingTime || 0,
                modelVersion: (progress.metrics as any)?.modelVersion || 'unknown'
              }
            },
            key_findings: [
              !(progress.result as any)?.details?.isDeepfake 
                ? 'No signs of manipulation detected' 
                : 'Potential signs of manipulation found',
              `Confidence: ${(((progress.metrics as any)?.confidence || 0) * 100).toFixed(1)}%`,
              `Model: ${(progress.result as any)?.details?.modelInfo?.name || 'SatyaAI'}`,
              'Analysis completed successfully'
            ],
            case_id: `CASE_${Math.random().toString(36).substr(2, 9).toUpperCase()}`,
            analysis_date: new Date().toISOString(),
            technical_details: {
              processing_time_seconds: (progress.metrics as any)?.processingTime || 0,
              model_used: (progress.result as any)?.details?.modelInfo?.name || 'SatyaAI',
              model_version: (progress.metrics as any)?.modelVersion || 'unknown'
            }
          });
        } else if (progress.status === 'failed') {
          setError(progress.error || 'Analysis failed');
        }
      }
    }
  }, [jobId, subscribeToJob, getJobProgress]);

  // Cleanup WebSocket subscription on unmount
  useEffect(() => {
    return () => {
      if (jobId) {
        unsubscribeFromJob(jobId);
      }
    };
  }, [jobId, unsubscribeFromJob]);

  // Handler functions
  const handleFileChange = useCallback((e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;

    // Validate file type
    const validTypes = ['image/jpeg', 'image/jpg', 'image/png', 'image/webp', 'image/gif'];
    if (!validTypes.includes(file.type)) {
      setError('Invalid file type. Please upload an image (JPEG, PNG, WebP, GIF)');
      return;
    }

    // Validate file size (50MB)
    if (file.size > 50 * 1024 * 1024) {
      setError('File is too large. Maximum size is 50MB');
      return;
    }

    setSelectedFile(file);
    setError('');
  }, []);

  const handleDrag = useCallback((e: React.DragEvent) => {
    e.preventDefault();
    e.stopPropagation();
    if (e.type === 'dragenter' || e.type === 'dragover') {
      setDragActive(true);
    } else if (e.type === 'dragleave') {
      setDragActive(false);
    }
  }, []);

  const handleDrop = useCallback((e: React.DragEvent) => {
    e.preventDefault();
    e.stopPropagation();
    setDragActive(false);
    if (e.dataTransfer.files && e.dataTransfer.files[0]) {
      const file = e.dataTransfer.files[0];
      // Create a proper synthetic event that matches ChangeEvent<HTMLInputElement>
      const syntheticEvent = {
        target: { files: [file] }
      } as unknown as React.ChangeEvent<HTMLInputElement>;
      handleFileChange(syntheticEvent);
    }
  }, [handleFileChange]);

  const handleAnalyze = useCallback(async () => {
    if (!selectedFile) return;
    
    setError('');
    setAnalysisResult(null);
    
    try {
      const response = await analyzeImage({ file: selectedFile, options: {} });
      const apiResult = response?.data?.result;
      
      if (apiResult) {
        const confidence = apiResult.metrics?.confidence || apiResult.confidence || 0;
        setAnalysisResult({
          result: {
            isAuthentic: !apiResult.details?.isDeepfake || true,
            confidence: confidence,
            details: {
              isDeepfake: apiResult.details?.isDeepfake || false,
              modelInfo: apiResult.details?.modelInfo || {},
            },
            metrics: {
              processingTime: apiResult.metrics?.processingTime || 0,
              modelVersion: apiResult.metrics?.modelVersion || 'unknown'
            }
          },
          key_findings: apiResult.details?.key_findings || ['Analysis completed successfully'],
          case_id: `CASE_${Math.random().toString(36).substr(2, 9).toUpperCase()}`,
          analysis_date: new Date().toISOString(),
          technical_details: {
            processing_time_seconds: apiResult.metrics?.processingTime || 0,
            model_used: apiResult.details?.modelInfo?.name || 'SatyaAI',
            model_version: apiResult.metrics?.modelVersion || 'unknown'
          }
        });
      } else {
        setJobId(response?.data?.jobId || response?.jobId);
      }
      
      console.log('🔍 DEBUG: Analysis initiated', {
        hasDirectResult: !!apiResult,
        jobId: response?.data?.jobId || response?.jobId
      });
      
    } catch (err) {
      if (import.meta.env.DEV) {
        console.error('Analysis failed:', err);
      }
      setError(err instanceof Error ? err.message : 'Failed to analyze image. Please try again.');
    }
  }, [selectedFile, analyzeImage]);

  // 🔧 REMOVED: Hook now handles polling directly
  // useEffect(() => {
  //   if (jobId && analysisStatus === 'processing') {
  //     const polling = pollAnalysisResult(jobId, {
  //       onProgress: () => {
  //         // Update progress if needed
  //       }
  //     });
      
  //     // Handle the polling promise
  //     polling.promise
  //       .then((job: AnalysisJobStatus) => {
  //         const normalizedJob = normalizeJobResponse(job);
  //         if (normalizedJob.status === 'completed' && normalizedJob.result) {
  //           const analysisResult: LocalAnalysisResult = {
  //             result: {
  //               isAuthentic: !normalizedJob.result.details.isDeepfake, // Use normalized response
  //               confidence: normalizedJob.result.confidence,
  //               details: {
  //                 isDeepfake: normalizedJob.result.details.isDeepfake,
  //                 modelInfo: normalizedJob.result.details.modelInfo,
  //               },
  //               metrics: {
  //                 processingTime: normalizedJob.result.metrics.processingTime,
  //                 modelVersion: normalizedJob.result.metrics.modelVersion
  //               }
  //             },
  //             key_findings: [
  //               !normalizedJob.result.details.isDeepfake 
  //                 ? 'No signs of manipulation detected' 
  //                 : 'Potential signs of manipulation found',
  //               `Confidence: ${(normalizedJob.result.confidence * 100).toFixed(1)}%`,
  //               `Model: ${normalizedJob.result.details.modelInfo?.name || 'SatyaAI'}`,
  //               'Analysis completed successfully'
  //             ],
  //             case_id: normalizedJob.id || `CASE_${Math.random().toString(36).substr(2, 9).toUpperCase()}`,
  //             analysis_date: new Date().toISOString(),
  //             technical_details: {
  //               processing_time_seconds: normalizedJob.result.metrics.processingTime,
  //               model_used: normalizedJob.result.details.modelInfo?.name as string || 'SatyaAI',
  //               model_version: normalizedJob.result.metrics.modelVersion
  //             }
  //           };
  //           setAnalysisResult(analysisResult);
  //           setAnalysisStatus('completed');
  //         }
  //       })
  //       .catch((err: PollError) => {
  //         setError(err.message);
  //         setAnalysisStatus('failed');
  //       });
      
  //     // Return cleanup function
  //     return polling.cancel;
  //   }
  // }, [jobId, analysisStatus]);

  return (
    <ErrorBoundary level="page">
      <div className="container mx-auto px-4 py-8">
        <div className="mb-8">
          <div className="flex items-center gap-4 mb-3">
            <div className="w-14 h-14 bg-[#00bfff]/10 rounded-xl flex items-center justify-center border border-[#00bfff]/20">
              <img src="/image-icon.svg" alt="Image Analysis" className="w-7 h-7 text-[#00bfff]" />
            </div>
            <div>
              <h1 className="text-3xl font-bold text-white">Image Analysis</h1>
              <p className="text-gray-400 text-sm">Advanced deepfake detection for images with 98.2% accuracy</p>
            </div>
          </div>
        </div>

        <div className="flex items-center justify-between mb-3">
          <div className="flex items-center gap-2">
            <div className={`w-2 h-2 rounded-full bg-green-500 animate-pulse`}></div>
            <span className="text-sm text-gray-400">System Ready</span>
          </div>
        </div>

        <div className="bg-[#2a2e39] border border-gray-700/50 rounded-xl p-8 mb-6">
          <div className="text-center mb-6">
            <h2 className="text-xl font-semibold text-white mb-2">Upload Image for Analysis</h2>
            <p className="text-gray-400 text-sm">Drag and drop your image here, or click to browse</p>
          </div>

          <div
            className={`border-2 border-dashed rounded-xl p-16 transition-all duration-200 ${
              dragActive
                ? 'border-[#00bfff] bg-[#00bfff]/5'
                : selectedFile
                  ? 'border-green-500/50 bg-green-500/5'
                  : error
                    ? 'border-red-500/50 bg-red-500/5'
                    : 'border-[#00bfff]/40 bg-[#1e2128] hover:bg-[#252930] hover:border-[#00bfff]/60'
            } ${selectedFile ? 'cursor-default' : 'cursor-pointer'}`}
            onDragEnter={handleDrag}
            onDragLeave={handleDrag}
            onDragOver={handleDrag}
            onDrop={handleDrop}
            onClick={() => !selectedFile && document.getElementById('imageFileInput')?.click()}
          >
            <input
              id="imageFileInput"
              type="file"
              accept="image/jpeg,image/jpg,image/png,image/webp,image/gif"
              onChange={handleFileChange}
              className="hidden"
            />

            <div className="flex flex-col items-center gap-4">
              {selectedFile ? (
                <>
                  <div className="w-20 h-20 bg-green-500/10 rounded-full flex items-center justify-center">
                    <CheckCircle className="w-10 h-10 text-green-500" />
                  </div>
                  <div>
                    <p className="text-lg font-medium text-white mb-1">{selectedFile.name}</p>
                    <p className="text-gray-400 text-sm">{(selectedFile.size / 1024 / 1024).toFixed(2)} MB</p>
                  </div>
                  <div className="flex gap-3">
                    <button
                      onClick={(e) => {
                        e.stopPropagation();
                        handleAnalyze();
                      }}
                      disabled={isAnalyzing}
                      className="bg-[#00bfff] hover:bg-[#00a8e6] disabled:bg-gray-600 disabled:cursor-not-allowed text-white px-8 py-3 rounded-lg font-medium transition-all duration-200 flex items-center gap-2"
                    >
                      {isAnalyzing ? (
                        <>
                          <Loader2 className="w-5 h-5 animate-spin" />
                          Analyzing...
                        </>
                      ) : (
                        <>
                          <Eye className="w-5 h-5" />
                          Analyze Image
                        </>
                      )}
                    </button>
                    <button
                      onClick={(e) => {
                        e.stopPropagation();
                        setSelectedFile(null);
                        setAnalysisResult(null);
                        setError('');
                      }}
                      disabled={isAnalyzing}
                      className="bg-gray-700 hover:bg-gray-600 disabled:bg-gray-800 disabled:cursor-not-allowed text-white px-6 py-3 rounded-lg font-medium transition-all duration-200 flex items-center gap-2"
                    >
                      <Upload className="w-5 h-5" />
                      Change File
                    </button>
                  </div>
                </>
              ) : error ? (
                <>
                  <div className="w-20 h-20 bg-red-500/10 rounded-full flex items-center justify-center">
                    <AlertCircle className="w-10 h-10 text-red-500" />
                  </div>
                  <div>
                    <p className="text-lg font-medium text-red-400 mb-1">Invalid File</p>
                    <p className="text-gray-400 text-sm">{error}</p>
                  </div>
                  <button className="bg-[#00bfff] hover:bg-[#00a8e6] text-white px-8 py-3 rounded-lg font-medium transition-all duration-200">
                    Choose Another File
                  </button>
                </>
              ) : (
                <>
                  <div className="w-20 h-20 bg-[#00bfff]/10 rounded-full flex items-center justify-center">
                    <Camera className="w-10 h-10 text-[#00bfff]" />
                  </div>
                  <div>
                    <p className="text-lg font-medium text-white mb-1">Drop your image here</p>
                    <p className="text-gray-400 text-sm">Supports JPG, PNG, WebP, GIF up to 50MB</p>
                  </div>
                  <button className="bg-[#00bfff] hover:bg-[#00a8e6] text-white px-8 py-3 rounded-lg font-medium transition-all duration-200">
                    Choose File
                  </button>
                </>
              )}
            </div>
          </div>

          <div className="flex items-center gap-2 mt-4 text-sm text-gray-400">
            <svg
              className="w-4 h-4 text-[#00bfff]"
              fill="none"
              stroke="currentColor"
              viewBox="0 0 24 24"
            >
              <path
                strokeLinecap="round"
                strokeLinejoin="round"
                strokeWidth={2}
                d="M13 16h-1v-4h-1m1-4h.01M21 12a9 9 0 11-18 0 9 9 0 0118 0z"
              />
            </svg>
            <span>Only image files are accepted • Maximum file size: 50MB</span>
          </div>
        </div>

        {/* Analysis Results */}
        {analysisResult?.result && !isAnalyzing && (
          <div className="bg-[#2a2e39] border border-gray-700/50 rounded-xl p-8 mb-6">
            <div className="flex items-center gap-4 mb-6">
              <div
                className={`w-16 h-16 rounded-full flex items-center justify-center ${
                  analysisResult.result.isAuthentic
                    ? 'bg-green-500/10 border-2 border-green-500/30'
                    : 'bg-red-500/10 border-2 border-red-500/30'
                }`}
              >
                {analysisResult.result.isAuthentic ? (
                  <CheckCircle className="w-8 h-8 text-green-500" />
                ) : (
                  <AlertCircle className="w-8 h-8 text-red-500" />
                )}
              </div>
              <div>
                <h2 className="text-2xl font-bold text-white mb-1">
                  {analysisResult.result.isAuthentic ? 'Authentic Media' : 'Potential Deepfake'}
                </h2>
                <p className="text-gray-400">
                  Confidence:{' '}
                  <span className="text-white font-semibold">
                    {(analysisResult.result.confidence * 100).toFixed(1)}%
                  </span>
                </p>
              </div>
            </div>

            <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
              <div className="space-y-4">
                <h3 className="text-lg font-semibold text-white flex items-center gap-2">
                  <FileText className="w-5 h-5 text-[#00bfff]" />
                  Key Findings
                </h3>
                <div className="space-y-2">
                  {analysisResult.key_findings?.map((finding, index) => (
                    <div key={index} className="flex items-start gap-2">
                      <div className="w-2 h-2 bg-[#00bfff] rounded-full mt-2 flex-shrink-0" />
                      <p className="text-gray-300 text-sm">{finding}</p>
                    </div>
                  ))}
                </div>
              </div>

              <div className="space-y-4">
                <h3 className="text-lg font-semibold text-white flex items-center gap-2">
                  <BarChart3 className="w-5 h-5 text-[#00bfff]" />
                  Analysis Scores
                </h3>
                <div className="space-y-3">
                  {analysisResult.technical_details?.processing_time_seconds && (
                    <div className="flex justify-between items-center">
                      <span className="text-gray-300 text-sm">Processing Time</span>
                      <span className="text-white font-semibold">
                        {analysisResult.result.metrics.processingTime.toFixed(2)}s
                      </span>
                    </div>
                  )}
                  
                  {/* Model Source Information */}
                  {analysisResult.result.details.modelInfo && (
                    <>
                      <div className={`flex justify-between items-center p-3 rounded-lg ${
                        (analysisResult.result.details.modelInfo as any)?.modelAuthenticity?.is_real_deepfake_model 
                          ? 'bg-green-500/10 border border-green-500/30' 
                          : 'bg-yellow-500/10 border border-yellow-500/30'
                      }`}>
                        <span className="text-gray-300 text-sm font-medium">Model Source</span>
                        <div className="text-right">
                          <span className={`text-sm font-semibold ${
                            (analysisResult.result.details.modelInfo as any)?.modelAuthenticity?.is_real_deepfake_model 
                              ? 'text-green-400' 
                              : 'text-yellow-400'
                          }`}>
                            {(analysisResult.result.details.modelInfo as any)?.modelAuthenticity?.user_friendly_source}
                          </span>
                          {(analysisResult.result.details.modelInfo as any)?.modelAuthenticity?.warning && (
                            <div className="text-xs text-yellow-400 mt-1">
                              {(analysisResult.result.details.modelInfo as any)?.modelAuthenticity?.warning}
                            </div>
                          )}
                        </div>
                      </div>
                      
                      {/* Model Type */}
                      <div className="flex justify-between items-center">
                        <span className="text-gray-300 text-sm">Model Type</span>
                        <span className="text-white font-semibold text-sm">
                          {(analysisResult.result.details.modelInfo as any)?.model_type?.toUpperCase() || 'UNKNOWN'}
                        </span>
                      </div>
                      
                      {/* Confidence Transparency */}
                      {(analysisResult.result.details.modelInfo as any)?.confidence_transparency && (
                        <div className="flex justify-between items-center">
                          <span className="text-gray-300 text-sm">Confidence</span>
                          <span className="text-green-400 font-semibold text-sm">
                            {(analysisResult.result.details.modelInfo as any)?.confidence_transparency?.is_raw_confidence ? 'Raw (Unadjusted)' : 'Adjusted'}
                          </span>
                        </div>
                      )}
                    </>
                  )}
                </div>
              </div>
            </div>
          </div>
        )}

        <div className="grid grid-cols-1 md:grid-cols-3 gap-4 mt-8">
          <div className="bg-[#2a2e39] border border-gray-700/50 rounded-xl p-6 hover:border-[#00bfff]/50 transition-colors">
            <h3 className="text-lg font-semibold text-white mb-2">Quick Analysis</h3>
            <p className="text-gray-400 text-sm mb-4">Fast detection using core models</p>
            <div className="text-3xl font-bold text-[#00bfff]">~30s</div>
          </div>

          <div className="bg-[#2a2e39] border border-gray-700/50 rounded-xl p-6 hover:border-[#00bfff]/50 transition-colors">
            <h3 className="text-lg font-semibold text-white mb-2">Comprehensive</h3>
            <p className="text-gray-400 text-sm mb-4">Deep analysis with all models</p>
            <div className="text-3xl font-bold text-[#00bfff]">~2min</div>
          </div>

          <div className="bg-[#2a2e39] border border-gray-700/50 rounded-xl p-6 hover:border-[#00bfff]/50 transition-colors">
            <h3 className="text-lg font-semibold text-white mb-2">Forensic Grade</h3>
            <p className="text-lg font-semibold text-white mb-2">Maximum accuracy analysis</p>
            <div className="text-3xl font-bold text-[#00bfff]">~5min</div>
          </div>
        </div>
      </div>
    </ErrorBoundary>
  );
};

export default ImageAnalysis;

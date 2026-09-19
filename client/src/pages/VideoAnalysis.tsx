import React, { useState, useCallback, useEffect } from 'react';
import { 
  Loader2, 
  Upload, 
  Video, 
  CheckCircle, 
  AlertCircle, 
  Eye, 
  Film,
  Sparkles,
  ShieldAlert
} from 'lucide-react';
import { useVideoAnalysis } from '@/hooks/useApi';
import { useWebSocket } from '@/hooks/useWebSocket';
import { formatFileSize } from '@/lib/file-utils';
import { ErrorBoundary } from '@/components/ui/ErrorBoundary';
import { AnalysisProcessingCard } from '@/components/analysis/AnalysisProcessingCard';
import { ForensicVerdictCard } from '@/components/analysis/ForensicVerdictCard';
import { normalizeAnalysisResponse, NormalizedAnalysisResult } from '@/utils/analysisResponseNormalizer';

export default function VideoAnalysis() {
  const [dragActive, setDragActive] = useState(false);
  const [jobId, setJobId] = useState<string | null>(null);
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [videoPreviewUrl, setVideoPreviewUrl] = useState<string | null>(null);
  const [error, setError] = useState<string>('');
  const [analysisResult, setAnalysisResult] = useState<NormalizedAnalysisResult | null>(null);
  const { analyzeVideo, isAnalyzing } = useVideoAnalysis();
  
  // 🔧 WEBSOCKET LISTENER FOR JOB UPDATES
  const { subscribeToJob, getJobProgress, unsubscribeFromJob } = useWebSocket({ autoConnect: true });

  const validateFile = (file: File): boolean => {
    const validTypes = ['video/mp4', 'video/mpeg', 'video/quicktime', 'video/x-msvideo', 'video/webm'];
    const maxSize = 100 * 1024 * 1024; // 100MB

    if (!validTypes.includes(file.type)) {
      setError('Please upload only video files (MP4, MOV, AVI, WebM)');
      return false;
    }

    if (file.size > maxSize) {
      setError('File size must be less than 100MB');
      return false;
    }

    setError('');
    return true;
  };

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
      const file = e.dataTransfer.files[0];
      if (validateFile(file)) {
        setSelectedFile(file);
        setVideoPreviewUrl(URL.createObjectURL(file));
        setAnalysisResult(null);
      }
    }
  }, []);

  const handleFileChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    if (e.target.files && e.target.files[0]) {
      const file = e.target.files[0];
      if (validateFile(file)) {
        setSelectedFile(file);
        setVideoPreviewUrl(URL.createObjectURL(file));
        setAnalysisResult(null);
      }
    }
  };

  const handleAnalyzeVideo = async () => {
    if (!selectedFile) return;
    
    setError('');
    setAnalysisResult(null);
    
    try {
      const response = await analyzeVideo({ 
        file: selectedFile, 
        options: { includeDetails: true } 
      });
      
      const normalized = normalizeAnalysisResponse(response, 'video');
      setAnalysisResult(normalized);
      
    } catch (err) {
      console.error('Video analysis error:', err);
      setError(err instanceof Error ? err.message : 'Failed to analyze video. Please try again.');
    }
  };

  // Subscribe to job updates when jobId changes
  useEffect(() => {
    if (jobId) {
      subscribeToJob(jobId);
      
      const progress = getJobProgress(jobId);
      if (progress) {
        if (progress.status === 'completed') {
          try {
            const normalized = normalizeAnalysisResponse(progress.result || progress, 'video');
            setAnalysisResult(normalized);
          } catch (err) {
            console.error('Failed to normalize video progress result:', err);
          }
        } else if (progress.status === 'failed') {
          setError(progress.error || 'Video analysis failed');
        }
      }
    }
  }, [jobId, subscribeToJob, getJobProgress]);

  // Cleanup WebSocket subscription & video preview URL
  useEffect(() => {
    return () => {
      if (jobId) {
        unsubscribeFromJob(jobId);
      }
      if (videoPreviewUrl) {
        URL.revokeObjectURL(videoPreviewUrl);
      }
    };
  }, [jobId, unsubscribeFromJob, videoPreviewUrl]);

  const handleReset = () => {
    setSelectedFile(null);
    if (videoPreviewUrl) {
      URL.revokeObjectURL(videoPreviewUrl);
      setVideoPreviewUrl(null);
    }
    setAnalysisResult(null);
    setError('');
    setJobId(null);
  };

  return (
    <ErrorBoundary level="page">
      <div className="container mx-auto px-4 py-8 max-w-6xl">
        {/* Header */}
        <div className="mb-8">
          <div className="flex items-center gap-4 mb-3">
            <div className="w-14 h-14 bg-purple-500/10 rounded-2xl flex items-center justify-center border border-purple-500/30 shadow-lg shadow-purple-500/10">
              <Film className="w-7 h-7 text-purple-400" />
            </div>
            <div>
              <h1 className="text-3xl font-black text-white tracking-tight flex items-center gap-2">
                Video Deepfake Forensics
                <span className="text-xs px-2.5 py-0.5 rounded-full bg-emerald-500/20 text-emerald-400 font-mono border border-emerald-500/30">
                  Temporal Engine Active
                </span>
              </h1>
              <p className="text-gray-400 text-sm">
                Frame-by-frame temporal consistency, face tracking, and 3D optical flow deepfake detection
              </p>
            </div>
          </div>
        </div>

        {/* Live Processing Card */}
        {isAnalyzing && (
          <AnalysisProcessingCard 
            modality="video" 
            fileName={selectedFile?.name} 
          />
        )}

        {/* Forensic Verdict Results Card */}
        {analysisResult && !isAnalyzing && (
          <ForensicVerdictCard 
            result={analysisResult} 
            onReset={handleReset} 
            modality="video" 
          />
        )}

        {/* Upload Dropzone */}
        {!analysisResult && (
          <div className="bg-[#12161f] border border-gray-800/80 rounded-2xl p-6 lg:p-8 mb-6 shadow-xl relative overflow-hidden">
            <div className="text-center mb-6">
              <h2 className="text-xl font-bold text-white mb-1">
                Upload Video for Deepfake Forensics
              </h2>
              <p className="text-gray-400 text-sm">
                Supports MP4, MOV, AVI, and WebM up to 100MB
              </p>
            </div>

            <div
              className={`border-2 border-dashed rounded-xl p-10 lg:p-14 transition-all duration-300 relative ${
                dragActive
                  ? 'border-purple-400 bg-purple-500/10'
                  : selectedFile
                  ? 'border-emerald-500/50 bg-emerald-500/5'
                  : error
                  ? 'border-rose-500/50 bg-rose-500/5'
                  : 'border-gray-700 bg-[#0b0e14]/60 hover:bg-[#0f131a] hover:border-purple-500/50'
              } ${selectedFile ? 'cursor-default' : 'cursor-pointer'}`}
              onDragEnter={handleDrag}
              onDragLeave={handleDrag}
              onDragOver={handleDrag}
              onDrop={handleDrop}
              onClick={() => !selectedFile && document.getElementById('videoFileInput')?.click()}
            >
              <input
                id="videoFileInput"
                type="file"
                accept="video/mp4,video/mpeg,video/quicktime,video/x-msvideo,video/webm"
                onChange={handleFileChange}
                className="hidden"
                disabled={isAnalyzing}
              />

              <div className="flex flex-col items-center gap-4 text-center">
                {selectedFile ? (
                  <>
                    {videoPreviewUrl ? (
                      <div className="w-full max-w-md rounded-xl overflow-hidden border-2 border-purple-500/40 shadow-lg shadow-purple-500/20 bg-black aspect-video">
                        <video 
                          src={videoPreviewUrl} 
                          controls 
                          className="w-full h-full object-contain"
                        />
                      </div>
                    ) : (
                      <div className="w-20 h-20 bg-emerald-500/10 rounded-full flex items-center justify-center border border-emerald-500/30">
                        <CheckCircle className="w-10 h-10 text-emerald-400" />
                      </div>
                    )}

                    <div>
                      <p className="text-lg font-bold text-white mb-0.5">{selectedFile.name}</p>
                      <p className="text-gray-400 text-xs font-mono">{formatFileSize(selectedFile.size)} • Temporal Frame Extraction Ready</p>
                    </div>

                    <div className="flex flex-wrap gap-3 justify-center mt-2">
                      <button
                        onClick={(e) => {
                          e.stopPropagation();
                          handleAnalyzeVideo();
                        }}
                        disabled={isAnalyzing}
                        className="bg-gradient-to-r from-purple-600 to-indigo-600 hover:from-purple-500 hover:to-indigo-500 disabled:opacity-50 text-white font-bold px-8 py-3 rounded-xl shadow-lg shadow-purple-600/25 transition-all duration-200 flex items-center gap-2"
                      >
                        {isAnalyzing ? (
                          <>
                            <Loader2 className="w-5 h-5 animate-spin" />
                            Analyzing Video Frames...
                          </>
                        ) : (
                          <>
                            <Eye className="w-5 h-5" />
                            Run Video Forensics
                          </>
                        )}
                      </button>

                      <button
                        onClick={(e) => {
                          e.stopPropagation();
                          handleReset();
                        }}
                        disabled={isAnalyzing}
                        className="bg-gray-800 hover:bg-gray-700 disabled:opacity-50 text-gray-300 px-6 py-3 rounded-xl font-medium transition-all duration-200 flex items-center gap-2 border border-gray-700"
                      >
                        <Upload className="w-4 h-4" />
                        Change Video
                      </button>
                    </div>
                  </>
                ) : error ? (
                  <>
                    <div className="w-16 h-16 bg-rose-500/10 rounded-full flex items-center justify-center border border-rose-500/30">
                      <AlertCircle className="w-8 h-8 text-rose-400" />
                    </div>
                    <div>
                      <p className="text-lg font-bold text-rose-400 mb-1">Upload Error</p>
                      <p className="text-gray-400 text-sm max-w-md">{error}</p>
                    </div>
                    <button 
                      onClick={() => document.getElementById('videoFileInput')?.click()}
                      className="bg-purple-600 hover:bg-purple-500 text-white px-6 py-2.5 rounded-xl font-medium text-sm transition-all duration-200"
                    >
                      Choose Another Video
                    </button>
                  </>
                ) : (
                  <>
                    <div className="w-20 h-20 bg-purple-500/10 rounded-2xl flex items-center justify-center border border-purple-500/20 group-hover:scale-105 transition-transform duration-200">
                      <Video className="w-10 h-10 text-purple-400" />
                    </div>
                    <div>
                      <p className="text-lg font-bold text-white mb-1">Drop video here or click to browse</p>
                      <p className="text-gray-400 text-xs">Supports MP4, MOV, AVI, WebM up to 100MB</p>
                    </div>
                    <button 
                      type="button"
                      className="bg-purple-500/10 hover:bg-purple-500/20 border border-purple-500/30 text-purple-300 px-6 py-2.5 rounded-xl font-medium text-sm transition-all duration-200 flex items-center gap-2"
                    >
                      <Sparkles className="w-4 h-4 text-purple-400" />
                      Select Local Video
                    </button>
                  </>
                )}
              </div>
            </div>

            <div className="flex items-center gap-2 mt-4 text-xs text-gray-500">
              <ShieldAlert className="w-4 h-4 text-purple-400/80" />
              <span>Video frames are extracted and processed locally in-memory without remote data persistence.</span>
            </div>
          </div>
        )}
      </div>
    </ErrorBoundary>
  );
}

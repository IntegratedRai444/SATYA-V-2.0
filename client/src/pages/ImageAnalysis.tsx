import React, { useState, useCallback, useEffect } from 'react';
import { 
  Loader2, 
  Upload, 
  Eye, 
  CheckCircle, 
  AlertCircle, 
  Camera, 
  ImageIcon,
  Sparkles,
  ShieldAlert
} from 'lucide-react';
import { useImageAnalysis } from '@/hooks/useApi';
import { useWebSocket } from '@/hooks/useWebSocket';
import { ErrorBoundary } from '@/components/ui/ErrorBoundary';
import { AnalysisProcessingCard } from '@/components/analysis/AnalysisProcessingCard';
import { ForensicVerdictCard } from '@/components/analysis/ForensicVerdictCard';
import { normalizeAnalysisResponse, NormalizedAnalysisResult } from '@/utils/analysisResponseNormalizer';

const ImageAnalysis: React.FC = () => {
  const [dragActive, setDragActive] = useState(false);
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [error, setError] = useState('');
  const [analysisResult, setAnalysisResult] = useState<NormalizedAnalysisResult | null>(null);
  const [jobId, setJobId] = useState<string | null>(null);
  const { analyzeImage, isAnalyzing } = useImageAnalysis();
  
  // 🔧 WEBSOCKET LISTENER FOR JOB UPDATES
  const { subscribeToJob, getJobProgress, unsubscribeFromJob } = useWebSocket({ autoConnect: true });
  
  // Subscribe to job updates when jobId changes
  useEffect(() => {
    if (jobId) {
      subscribeToJob(jobId);
      
      const progress = getJobProgress(jobId);
      if (progress) {
        if (progress.status === 'completed') {
          try {
            const normalized = normalizeAnalysisResponse(progress.result || progress, 'image');
            setAnalysisResult(normalized);
          } catch (err) {
            console.error('Failed to normalize websocket result:', err);
          }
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

  // Cleanup preview URL on unmount or file change
  useEffect(() => {
    return () => {
      if (previewUrl) {
        URL.revokeObjectURL(previewUrl);
      }
    };
  }, [previewUrl]);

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
    setPreviewUrl(URL.createObjectURL(file));
    setError('');
    setAnalysisResult(null);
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
      
      // Normalize any nested payload structure
      const normalized = normalizeAnalysisResponse(response, 'image');
      setAnalysisResult(normalized);
      
    } catch (err) {
      console.error('Analysis error:', err);
      setError(err instanceof Error ? err.message : 'Failed to analyze image. Please try again.');
    }
  }, [selectedFile, analyzeImage]);

  const handleReset = () => {
    setSelectedFile(null);
    if (previewUrl) {
      URL.revokeObjectURL(previewUrl);
      setPreviewUrl(null);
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
            <div className="w-14 h-14 bg-cyan-500/10 rounded-2xl flex items-center justify-center border border-cyan-500/30 shadow-lg shadow-cyan-500/10">
              <ImageIcon className="w-7 h-7 text-cyan-400" />
            </div>
            <div>
              <h1 className="text-3xl font-black text-white tracking-tight flex items-center gap-2">
                Image Deepfake Forensics
                <span className="text-xs px-2.5 py-0.5 rounded-full bg-emerald-500/20 text-emerald-400 font-mono border border-emerald-500/30">
                  Real ML Active
                </span>
              </h1>
              <p className="text-gray-400 text-sm">
                Facial artifact extraction, Error Level Analysis (ELA), and DFDC EfficientNet-B7 deepfake detection
              </p>
            </div>
          </div>
        </div>

        {/* Error Notice Banner */}
        {error && !isAnalyzing && (
          <div className="mb-6 p-4 rounded-xl bg-rose-500/10 border border-rose-500/30 flex items-start gap-3 text-rose-400 shadow-lg">
            <AlertCircle className="w-5 h-5 flex-shrink-0 mt-0.5 text-rose-400" />
            <div className="text-sm">
              <p className="font-semibold text-rose-300">Analysis Error</p>
              <p className="text-gray-300 mt-0.5">{error}</p>
            </div>
          </div>
        )}

        {/* Live Processing Card (Active during analysis) */}
        {isAnalyzing && (
          <AnalysisProcessingCard 
            modality="image" 
            fileName={selectedFile?.name} 
          />
        )}

        {/* Forensic Verdict Results Card (Shown when analysis is complete) */}
        {analysisResult && !isAnalyzing && (
          <ForensicVerdictCard 
            result={analysisResult} 
            onReset={handleReset} 
            modality="image" 
          />
        )}

        {/* Main Upload Box (Shown when not analyzing or ready for input) */}
        {!analysisResult && (
          <div className="bg-[#12161f] border border-gray-800/80 rounded-2xl p-6 lg:p-8 mb-6 shadow-xl relative overflow-hidden">
            <div className="text-center mb-6">
              <h2 className="text-xl font-bold text-white mb-1">
                Upload Image for Forensic Inspection
              </h2>
              <p className="text-gray-400 text-sm">
                Drag and drop your image here, or browse from your device
              </p>
            </div>

            <div
              className={`border-2 border-dashed rounded-xl p-10 lg:p-14 transition-all duration-300 relative ${
                dragActive
                  ? 'border-cyan-400 bg-cyan-500/10'
                  : selectedFile
                  ? 'border-emerald-500/50 bg-emerald-500/5'
                  : error
                  ? 'border-rose-500/50 bg-rose-500/5'
                  : 'border-gray-700 bg-[#0b0e14]/60 hover:bg-[#0f131a] hover:border-cyan-500/50'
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
                disabled={isAnalyzing}
              />

              <div className="flex flex-col items-center gap-4 text-center">
                {selectedFile ? (
                  <>
                    {/* Thumbnail preview */}
                    {previewUrl ? (
                      <div className="relative w-28 h-28 rounded-2xl overflow-hidden border-2 border-[#00BFFF]/60 shadow-md">
                        <img 
                          src={previewUrl} 
                          alt="Upload preview" 
                          className="w-full h-full object-cover" 
                        />
                      </div>
                    ) : (
                      <div className="w-20 h-20 bg-emerald-500/10 rounded-full flex items-center justify-center border border-emerald-500/30">
                        <CheckCircle className="w-10 h-10 text-emerald-400" />
                      </div>
                    )}

                    <div>
                      <p className="text-lg font-bold text-white mb-0.5">{selectedFile.name}</p>
                      <p className="text-gray-400 text-xs font-mono">{(selectedFile.size / 1024 / 1024).toFixed(2)} MB • Ready for ML Pipeline</p>
                    </div>

                    <div className="flex flex-wrap gap-3 justify-center mt-2">
                      <button
                        onClick={(e) => {
                          e.stopPropagation();
                          handleAnalyze();
                        }}
                        disabled={isAnalyzing}
                        className="bg-[#00BFFF] hover:bg-[#0099cc] disabled:opacity-50 text-white font-semibold px-7 py-2.5 rounded-xl transition-all duration-150 flex items-center gap-2"
                      >
                        {isAnalyzing ? (
                          <>
                            <Loader2 className="w-5 h-5 animate-spin" />
                            Analyzing Image...
                          </>
                        ) : (
                          <>
                            <Eye className="w-5 h-5" />
                            Run Deepfake Detection
                          </>
                        )}
                      </button>

                      <button
                        onClick={(e) => {
                          e.stopPropagation();
                          handleReset();
                        }}
                        disabled={isAnalyzing}
                        className="bg-[#1e2330] hover:bg-[#282f40] disabled:opacity-50 text-gray-200 px-5 py-2.5 rounded-xl font-medium transition-all duration-150 flex items-center gap-2 border border-gray-700/80"
                      >
                        <Upload className="w-4 h-4" />
                        Change Image
                      </button>
                    </div>
                  </>
                ) : error ? (
                  <>
                    <div className="w-16 h-16 bg-rose-500/10 rounded-full flex items-center justify-center border border-rose-500/30">
                      <AlertCircle className="w-8 h-8 text-rose-400" />
                    </div>
                    <div>
                      <p className="text-lg font-bold text-rose-400 mb-1">File Selection Error</p>
                      <p className="text-gray-400 text-sm max-w-md">{error}</p>
                    </div>
                    <button 
                      onClick={() => document.getElementById('imageFileInput')?.click()}
                      className="bg-cyan-500 hover:bg-cyan-400 text-white px-6 py-2.5 rounded-xl font-medium text-sm transition-all duration-200"
                    >
                      Choose Another File
                    </button>
                  </>
                ) : (
                  <>
                    <div className="w-20 h-20 bg-cyan-500/10 rounded-2xl flex items-center justify-center border border-cyan-500/20 group-hover:scale-105 transition-transform duration-200">
                      <Camera className="w-10 h-10 text-cyan-400" />
                    </div>
                    <div>
                      <p className="text-lg font-bold text-white mb-1">Drop image here or click to browse</p>
                      <p className="text-gray-400 text-xs">Supports JPG, PNG, WebP, GIF up to 50MB</p>
                    </div>
                    <button 
                      type="button"
                      className="bg-cyan-500/10 hover:bg-cyan-500/20 border border-cyan-500/30 text-cyan-300 px-6 py-2.5 rounded-xl font-medium text-sm transition-all duration-200 flex items-center gap-2"
                    >
                      <Sparkles className="w-4 h-4 text-cyan-400" />
                      Select Local Image
                    </button>
                  </>
                )}
              </div>
            </div>

            <div className="flex items-center gap-2 mt-4 text-xs text-gray-500">
              <ShieldAlert className="w-4 h-4 text-cyan-500/80" />
              <span>Media is processed securely in isolated memory and never shared with third parties.</span>
            </div>
          </div>
        )}
      </div>
    </ErrorBoundary>
  );
};

export default ImageAnalysis;

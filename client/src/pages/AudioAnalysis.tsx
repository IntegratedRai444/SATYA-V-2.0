import React, { useState, useCallback, useEffect } from 'react';
import { 
  Loader2, 
  Upload, 
  Mic, 
  AlertCircle, 
  Eye, 
  Sparkles, 
  ShieldAlert,
  Volume2
} from 'lucide-react';
import { useAudioAnalysis } from '@/hooks/useApi';
import { useWebSocket } from '@/hooks/useWebSocket';
import { ErrorBoundary } from '@/components/ui/ErrorBoundary';
import { AnalysisProcessingCard } from '@/components/analysis/AnalysisProcessingCard';
import { ForensicVerdictCard } from '@/components/analysis/ForensicVerdictCard';
import { normalizeAnalysisResponse, NormalizedAnalysisResult } from '@/utils/analysisResponseNormalizer';

export default function AudioAnalysis() {
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [audioPreviewUrl, setAudioPreviewUrl] = useState<string | null>(null);
  const [jobId, setJobId] = useState<string | null>(null);
  const [error, setError] = useState<string>('');
  const [analysisResult, setAnalysisResult] = useState<NormalizedAnalysisResult | null>(null);
  
  const { analyzeAudio, isAnalyzing } = useAudioAnalysis();
  
  // 🔧 WEBSOCKET LISTENER FOR JOB UPDATES
  const { subscribeToJob, getJobProgress, unsubscribeFromJob } = useWebSocket({ autoConnect: true });

  const validateFile = (file: File): boolean => {
    const validTypes = ['audio/mp3', 'audio/wav', 'audio/ogg', 'audio/m4a', 'audio/mp4', 'audio/webm', 'audio/x-wav', 'audio/mpeg'];
    const maxSize = 50 * 1024 * 1024; // 50MB

    if (!validTypes.includes(file.type) && !file.name.match(/\.(mp3|wav|ogg|m4a|aac|flac)$/i)) {
      setError('Invalid file type. Please upload an audio file (MP3, WAV, OGG, M4A, AAC, FLAC).');
      return false;
    }

    if (file.size > maxSize) {
      setError('File is too large. Maximum size is 50MB.');
      return false;
    }

    setError('');
    return true;
  };

  const handleDrop = useCallback((e: React.DragEvent) => {
    e.preventDefault();
    e.stopPropagation();

    if (e.dataTransfer.files && e.dataTransfer.files[0]) {
      const file = e.dataTransfer.files[0];
      if (validateFile(file)) {
        setSelectedFile(file);
        setAudioPreviewUrl(URL.createObjectURL(file));
        setAnalysisResult(null);
        setError('');
      }
    }
  }, []);

  const handleFileChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    if (e.target.files && e.target.files[0]) {
      const file = e.target.files[0];
      if (validateFile(file)) {
        setSelectedFile(file);
        setAudioPreviewUrl(URL.createObjectURL(file));
        setAnalysisResult(null);
        setError('');
      }
    }
  };

  const handleAnalyzeAudio = useCallback(async () => {
    if (!selectedFile) return;

    setError('');
    setAnalysisResult(null);

    try {
      const response = await analyzeAudio({ 
        file: selectedFile, 
        options: { includeDetails: true } 
      });

      const normalized = normalizeAnalysisResponse(response, 'audio');
      setAnalysisResult(normalized);

    } catch (err) {
      console.error('Audio analysis failed:', err);
      setError(err instanceof Error ? err.message : 'Failed to analyze audio. Please try again.');
    }
  }, [selectedFile, analyzeAudio]);

  // Subscribe to job updates when jobId changes
  useEffect(() => {
    if (jobId) {
      subscribeToJob(jobId);
      
      const progress = getJobProgress(jobId);
      if (progress) {
        if (progress.status === 'completed') {
          try {
            const normalized = normalizeAnalysisResponse(progress.result || progress, 'audio');
            setAnalysisResult(normalized);
          } catch (err) {
            console.error('Failed to normalize audio progress result:', err);
          }
        } else if (progress.status === 'failed') {
          setError(progress.error || 'Audio analysis failed');
        }
      }
    }
  }, [jobId, subscribeToJob, getJobProgress]);

  // Cleanup WebSocket subscription & audio preview URL
  useEffect(() => {
    return () => {
      if (jobId) {
        unsubscribeFromJob(jobId);
      }
      if (audioPreviewUrl) {
        URL.revokeObjectURL(audioPreviewUrl);
      }
    };
  }, [jobId, unsubscribeFromJob, audioPreviewUrl]);

  const handleReset = () => {
    setSelectedFile(null);
    if (audioPreviewUrl) {
      URL.revokeObjectURL(audioPreviewUrl);
      setAudioPreviewUrl(null);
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
            <div className="w-14 h-14 bg-emerald-500/10 rounded-2xl flex items-center justify-center border border-emerald-500/30 shadow-lg shadow-emerald-500/10">
              <Mic className="w-7 h-7 text-emerald-400" />
            </div>
            <div>
              <h1 className="text-3xl font-black text-white tracking-tight flex items-center gap-2">
                Audio & Voice Clone Forensics
                <span className="text-xs px-2.5 py-0.5 rounded-full bg-emerald-500/20 text-emerald-400 font-mono border border-emerald-500/30">
                  Wav2Vec2 Active
                </span>
              </h1>
              <p className="text-gray-400 text-sm">
                Synthetic speech detection, acoustic frequency anomaly mapping, and voice clone identification
              </p>
            </div>
          </div>
        </div>

        {/* Live Processing Card */}
        {isAnalyzing && (
          <AnalysisProcessingCard 
            modality="audio" 
            fileName={selectedFile?.name} 
          />
        )}

        {/* Forensic Verdict Results Card */}
        {analysisResult && !isAnalyzing && (
          <ForensicVerdictCard 
            result={analysisResult} 
            onReset={handleReset} 
            modality="audio" 
          />
        )}

        {/* Upload Dropzone */}
        {!analysisResult && (
          <div className="bg-[#12161f] border border-gray-800/80 rounded-2xl p-6 lg:p-8 mb-6 shadow-xl relative overflow-hidden">
            <div className="text-center mb-6">
              <h2 className="text-xl font-bold text-white mb-1">
                Upload Audio for Forensic Speech Analysis
              </h2>
              <p className="text-gray-400 text-sm">
                Supports MP3, WAV, OGG, M4A, AAC, and FLAC up to 50MB
              </p>
            </div>

            <div
              className={`border-2 border-dashed rounded-xl p-10 lg:p-14 transition-all duration-300 relative ${
                selectedFile
                  ? 'border-emerald-500/50 bg-emerald-500/5'
                  : error
                  ? 'border-rose-500/50 bg-rose-500/5'
                  : 'border-gray-700 bg-[#0b0e14]/60 hover:bg-[#0f131a] hover:border-emerald-500/50'
              } ${selectedFile ? 'cursor-default' : 'cursor-pointer'}`}
              onDragOver={(e) => e.preventDefault()}
              onDrop={handleDrop}
              onClick={() => !selectedFile && document.getElementById('audioFileInput')?.click()}
            >
              <input
                id="audioFileInput"
                type="file"
                accept="audio/*"
                onChange={handleFileChange}
                className="hidden"
                disabled={isAnalyzing}
              />

              <div className="flex flex-col items-center gap-4 text-center">
                {selectedFile ? (
                  <>
                    <div className="w-20 h-20 bg-emerald-500/10 rounded-full flex items-center justify-center border border-emerald-500/30">
                      <Volume2 className="w-10 h-10 text-emerald-400 animate-pulse" />
                    </div>

                    <div>
                      <p className="text-lg font-bold text-white mb-0.5">{selectedFile.name}</p>
                      <p className="text-gray-400 text-xs font-mono">{(selectedFile.size / 1024 / 1024).toFixed(2)} MB • Ready for Wav2Vec2 Ingestion</p>
                    </div>

                    {/* Audio Player Preview */}
                    {audioPreviewUrl && (
                      <div className="w-full max-w-md my-2">
                        <audio 
                          src={audioPreviewUrl} 
                          controls 
                          className="w-full h-10 rounded-lg bg-gray-900 border border-gray-700" 
                        />
                      </div>
                    )}

                    <div className="flex flex-wrap gap-3 justify-center mt-2">
                      <button
                        onClick={(e) => {
                          e.stopPropagation();
                          handleAnalyzeAudio();
                        }}
                        disabled={isAnalyzing}
                        className="bg-gradient-to-r from-emerald-500 to-teal-500 hover:from-emerald-400 hover:to-teal-400 disabled:opacity-50 text-white font-bold px-8 py-3 rounded-xl shadow-lg shadow-emerald-500/25 transition-all duration-200 flex items-center gap-2"
                      >
                        {isAnalyzing ? (
                          <>
                            <Loader2 className="w-5 h-5 animate-spin" />
                            Analyzing Audio Spectrum...
                          </>
                        ) : (
                          <>
                            <Eye className="w-5 h-5" />
                            Run Voice Clone Detection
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
                        Change Audio
                      </button>
                    </div>
                  </>
                ) : error ? (
                  <>
                    <div className="w-16 h-16 bg-rose-500/10 rounded-full flex items-center justify-center border border-rose-500/30">
                      <AlertCircle className="w-8 h-8 text-rose-400" />
                    </div>
                    <div>
                      <p className="text-lg font-bold text-rose-400 mb-1">Audio Upload Error</p>
                      <p className="text-gray-400 text-sm max-w-md">{error}</p>
                    </div>
                    <button 
                      onClick={() => document.getElementById('audioFileInput')?.click()}
                      className="bg-emerald-500 hover:bg-emerald-400 text-white px-6 py-2.5 rounded-xl font-medium text-sm transition-all duration-200"
                    >
                      Choose Another Audio File
                    </button>
                  </>
                ) : (
                  <>
                    <div className="w-20 h-20 bg-emerald-500/10 rounded-2xl flex items-center justify-center border border-emerald-500/20 group-hover:scale-105 transition-transform duration-200">
                      <Mic className="w-10 h-10 text-emerald-400" />
                    </div>
                    <div>
                      <p className="text-lg font-bold text-white mb-1">Drop audio file here or click to browse</p>
                      <p className="text-gray-400 text-xs">Supports MP3, WAV, OGG, M4A up to 50MB</p>
                    </div>
                    <button 
                      type="button"
                      className="bg-emerald-500/10 hover:bg-emerald-500/20 border border-emerald-500/30 text-emerald-300 px-6 py-2.5 rounded-xl font-medium text-sm transition-all duration-200 flex items-center gap-2"
                    >
                      <Sparkles className="w-4 h-4 text-emerald-400" />
                      Select Audio File
                    </button>
                  </>
                )}
              </div>
            </div>

            <div className="flex items-center gap-2 mt-4 text-xs text-gray-500">
              <ShieldAlert className="w-4 h-4 text-emerald-400/80" />
              <span>Voiceprints and spectrograms are computed in-memory with strict privacy guarantees.</span>
            </div>
          </div>
        )}
      </div>
    </ErrorBoundary>
  );
}

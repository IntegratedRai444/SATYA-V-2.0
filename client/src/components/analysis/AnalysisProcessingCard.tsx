import React, { useState, useEffect } from 'react';
import { 
  Loader2, 
  ShieldCheck, 
  FileSearch,
  Zap
} from 'lucide-react';

interface AnalysisProcessingCardProps {
  modality: 'image' | 'video' | 'audio' | 'text';
  fileName?: string;
}

export const AnalysisProcessingCard: React.FC<AnalysisProcessingCardProps> = ({
  modality,
  fileName
}) => {
  const [progress, setProgress] = useState(15);
  const [secondsElapsed, setSecondsElapsed] = useState(0);

  // Smooth realistic progress animation
  useEffect(() => {
    const timer = setInterval(() => {
      setProgress((prev) => {
        if (prev < 40) return prev + Math.random() * 5 + 3;
        if (prev < 75) return prev + Math.random() * 3 + 1.5;
        if (prev < 92) return prev + Math.random() * 1.5 + 0.8;
        if (prev < 97) return prev + 0.4;
        return prev;
      });
    }, 450);

    const secondsTimer = setInterval(() => {
      setSecondsElapsed((s) => s + 1);
    }, 1000);

    return () => {
      clearInterval(timer);
      clearInterval(secondsTimer);
    };
  }, []);

  const roundedProgress = Math.min(99, Math.round(progress));

  const modalityLabels = {
    image: 'Image Forensics',
    video: 'Video Forensics',
    audio: 'Audio Forensics',
    text: 'Text Analysis'
  };

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center p-4 bg-black/80 backdrop-blur-md animate-in fade-in duration-200">
      {/* Center Modal Card */}
      <div className="relative w-full max-w-lg bg-[#12161f] border border-[#00BFFF]/30 rounded-2xl p-7 md:p-8 shadow-2xl shadow-black/90 overflow-hidden">
        {/* Ambient background glow */}
        <div className="absolute -top-12 -left-12 w-48 h-48 bg-[#00BFFF]/10 rounded-full blur-3xl pointer-events-none"></div>
        <div className="absolute -bottom-12 -right-12 w-48 h-48 bg-[#00BFFF]/5 rounded-full blur-3xl pointer-events-none"></div>

        {/* Content Container */}
        <div className="relative z-10 flex flex-col items-center text-center">
          {/* Animated Pulse Spinner */}
          <div className="relative mb-5">
            <div className="w-16 h-16 rounded-2xl bg-[#00BFFF]/10 border border-[#00BFFF]/30 flex items-center justify-center relative">
              <Loader2 className="w-8 h-8 text-[#00BFFF] animate-spin" />
              <span className="absolute -top-1 -right-1 flex h-3.5 w-3.5">
                <span className="animate-ping absolute inline-flex h-full w-full rounded-full bg-[#00BFFF] opacity-75"></span>
                <span className="relative inline-flex rounded-full h-3.5 w-3.5 bg-[#00BFFF]"></span>
              </span>
            </div>
          </div>

          {/* Title and Simple Status */}
          <h3 className="text-xl md:text-2xl font-bold text-white mb-1.5 flex items-center justify-center gap-2">
            <span>Analyzing {modalityLabels[modality]}</span>
            <span className="text-xs px-2.5 py-0.5 rounded-full bg-[#00BFFF]/15 text-[#00BFFF] font-mono border border-[#00BFFF]/30">
              {secondsElapsed}s
            </span>
          </h3>

          <p className="text-gray-400 text-sm max-w-md mb-6">
            {fileName ? (
              <span>Scanning <span className="text-[#00BFFF] font-mono font-medium">{fileName}</span> for digital manipulation and artifacts...</span>
            ) : (
              <span>Scanning media for digital manipulation, synthetic markers, and anomalies...</span>
            )}
          </p>

          {/* Smooth Shimmer Progress Bar */}
          <div className="w-full mb-4">
            <div className="flex justify-between items-center text-xs font-mono text-gray-400 mb-2">
              <span className="flex items-center gap-1 text-[#00BFFF]">
                <Zap className="w-3.5 h-3.5 animate-pulse" />
                Processing Media
              </span>
              <span className="text-white font-bold">{roundedProgress}%</span>
            </div>

            <div className="h-2.5 w-full bg-[#0b0e14] rounded-full overflow-hidden p-0.5 border border-gray-800 relative">
              <div 
                className="h-full bg-[#00BFFF] rounded-full transition-all duration-300 ease-out relative overflow-hidden"
                style={{ width: `${roundedProgress}%` }}
              >
                {/* Shimmer light sweep animation */}
                <div className="absolute inset-0 bg-gradient-to-r from-transparent via-white/40 to-transparent animate-shimmer"></div>
              </div>
            </div>
          </div>

          {/* Shimmer Placeholder Skeletons */}
          <div className="w-full bg-[#0b0e14]/80 border border-gray-800 rounded-xl p-4 space-y-3 text-left">
            <div className="flex items-center gap-3">
              <div className="w-9 h-9 rounded-lg bg-gray-800/80 relative overflow-hidden flex-shrink-0 flex items-center justify-center">
                <FileSearch className="w-4 h-4 text-gray-500" />
                <div className="absolute inset-0 bg-gradient-to-r from-transparent via-white/10 to-transparent animate-shimmer"></div>
              </div>
              <div className="flex-1 space-y-2">
                <div className="h-3 w-3/4 bg-gray-800/80 rounded relative overflow-hidden">
                  <div className="absolute inset-0 bg-gradient-to-r from-transparent via-white/10 to-transparent animate-shimmer"></div>
                </div>
                <div className="h-2.5 w-1/2 bg-gray-800/50 rounded relative overflow-hidden">
                  <div className="absolute inset-0 bg-gradient-to-r from-transparent via-white/10 to-transparent animate-shimmer"></div>
                </div>
              </div>
            </div>

            <div className="pt-2 border-t border-gray-800/60 grid grid-cols-2 gap-2">
              <div className="h-5 bg-gray-800/40 rounded relative overflow-hidden">
                <div className="absolute inset-0 bg-gradient-to-r from-transparent via-white/10 to-transparent animate-shimmer"></div>
              </div>
              <div className="h-5 bg-gray-800/40 rounded relative overflow-hidden">
                <div className="absolute inset-0 bg-gradient-to-r from-transparent via-white/10 to-transparent animate-shimmer"></div>
              </div>
            </div>
          </div>

          {/* Footer reassurance */}
          <div className="flex items-center gap-2 mt-5 text-xs text-gray-500 font-medium">
            <ShieldCheck className="w-4 h-4 text-emerald-400/80" />
            <span>Secure in-memory analysis • Results will appear automatically</span>
          </div>
        </div>
      </div>
    </div>
  );
};

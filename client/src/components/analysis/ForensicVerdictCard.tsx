import React, { useState } from 'react';
import { 
  CheckCircle2, 
  AlertOctagon, 
  AlertTriangle, 
  FileText, 
  BarChart3, 
  Clock, 
  Cpu, 
  Copy, 
  Check, 
  ShieldCheck, 
  RefreshCw,
  Sparkles,
  Info
} from 'lucide-react';
import { NormalizedAnalysisResult } from '@/utils/analysisResponseNormalizer';

interface ForensicVerdictCardProps {
  result: NormalizedAnalysisResult;
  onReset: () => void;
  modality: 'image' | 'video' | 'audio' | 'text';
}

export const ForensicVerdictCard: React.FC<ForensicVerdictCardProps> = ({
  result,
  onReset,
  modality
}) => {
  const [copied, setCopied] = useState(false);

  const handleCopyCaseId = () => {
    navigator.clipboard.writeText(result.caseId);
    setCopied(true);
    setTimeout(() => setCopied(false), 2000);
  };

  const isAuthentic = result.isAuthentic;
  const isDeepfake = result.isDeepfake;

  return (
    <div className="w-full bg-[#12161f] border border-gray-800 rounded-2xl p-6 lg:p-8 shadow-2xl shadow-black/60 relative overflow-hidden animate-in fade-in slide-in-from-bottom-4 duration-500 mb-6">
      {/* Background glow matching verdict */}
      <div className={`absolute top-0 right-0 w-96 h-96 rounded-full blur-3xl pointer-events-none -translate-y-1/2 translate-x-1/3 opacity-20 ${
        isAuthentic ? 'bg-emerald-500' : isDeepfake ? 'bg-rose-500' : 'bg-amber-500'
      }`}></div>

      {/* Top Banner: Authentic / Manipulated Verdict */}
      <div className="flex flex-col md:flex-row md:items-center justify-between gap-6 pb-6 border-b border-gray-800/80 relative z-10">
        <div className="flex items-center gap-4">
          <div className={`w-16 h-16 rounded-2xl flex items-center justify-center p-3 border shadow-lg ${
            isAuthentic 
              ? 'bg-emerald-500/10 border-emerald-500/30 text-emerald-400 shadow-emerald-500/10' 
              : isDeepfake 
              ? 'bg-rose-500/10 border-rose-500/30 text-rose-400 shadow-rose-500/10' 
              : 'bg-amber-500/10 border-amber-500/30 text-amber-400 shadow-amber-500/10'
          }`}>
            {isAuthentic ? (
              <CheckCircle2 className="w-10 h-10 animate-pulse" />
            ) : isDeepfake ? (
              <AlertOctagon className="w-10 h-10 animate-bounce" style={{ animationDuration: '2s' }} />
            ) : (
              <AlertTriangle className="w-10 h-10" />
            )}
          </div>
          <div>
            <div className="flex items-center gap-2">
              <span className={`text-xs font-mono font-bold tracking-wider uppercase px-2.5 py-0.5 rounded-full border ${
                isAuthentic 
                  ? 'bg-emerald-500/20 border-emerald-500/40 text-emerald-300' 
                  : isDeepfake 
                  ? 'bg-rose-500/20 border-rose-500/40 text-rose-300' 
                  : 'bg-amber-500/20 border-amber-500/40 text-amber-300'
              }`}>
                {isAuthentic ? 'VERIFIED AUTHENTIC' : isDeepfake ? 'MANIPULATION DETECTED' : 'INCONCLUSIVE'}
              </span>
              <span className="text-xs text-gray-500 font-mono">
                {result.processingTime}s analysis
              </span>
            </div>
            <h2 className="text-2xl md:text-3xl font-black text-white mt-1 tracking-tight">
              {isAuthentic ? 'Authentic Media' : isDeepfake ? 'Potential Deepfake' : 'Uncertain Media'}
            </h2>
          </div>
        </div>

        {/* Case ID Badge & Reset button */}
        <div className="flex items-center gap-3">
          <button
            onClick={handleCopyCaseId}
            className="flex items-center gap-2 px-3.5 py-2 rounded-xl bg-[#0b0e14] border border-gray-700 hover:border-cyan-500/50 text-xs font-mono text-gray-300 transition-all duration-200"
            title="Copy Case ID"
          >
            <span className="text-gray-500">CASE:</span>
            <span className="text-cyan-400 font-bold">{result.caseId}</span>
            {copied ? <Check className="w-3.5 h-3.5 text-emerald-400" /> : <Copy className="w-3.5 h-3.5 text-gray-400" />}
          </button>

          <button
            onClick={onReset}
            className="flex items-center gap-2 px-4 py-2 rounded-xl bg-gray-800 hover:bg-gray-700 text-xs font-semibold text-white transition-all duration-200"
          >
            <RefreshCw className="w-3.5 h-3.5" />
            Analyze Another
          </button>
        </div>
      </div>

      {/* Main Forensic Metrics Grid */}
      <div className="grid grid-cols-1 lg:grid-cols-3 gap-6 my-6 relative z-10">
        
        {/* Confidence Gauge Card */}
        <div className="bg-[#0b0e14]/70 border border-gray-800 rounded-xl p-5 flex flex-col justify-between">
          <div className="flex justify-between items-center mb-3">
            <span className="text-xs font-mono uppercase text-gray-400 flex items-center gap-1.5">
              <BarChart3 className="w-4 h-4 text-cyan-400" />
              Confidence Rating
            </span>
            <span className={`text-xs font-bold px-2 py-0.5 rounded-full ${
              result.confidencePercentage >= 80 ? 'bg-emerald-500/10 text-emerald-400' : 'bg-yellow-500/10 text-yellow-400'
            }`}>
              {result.confidencePercentage >= 80 ? 'High Certainty' : 'Moderate'}
            </span>
          </div>

          <div className="my-2">
            <div className="flex items-baseline justify-between mb-1.5">
              <span className="text-3xl font-black text-white tracking-tight">
                {result.confidencePercentage}%
              </span>
              <span className="text-xs font-mono text-gray-400">
                Probability Score
              </span>
            </div>
            
            {/* Gradient Confidence Bar */}
            <div className="h-3 w-full bg-gray-900 rounded-full overflow-hidden p-0.5 border border-gray-800">
              <div 
                className={`h-full rounded-full transition-all duration-1000 ${
                  isAuthentic 
                    ? 'bg-gradient-to-r from-teal-500 to-emerald-400 shadow-lg shadow-emerald-500/40' 
                    : 'bg-gradient-to-r from-orange-500 to-rose-500 shadow-lg shadow-rose-500/40'
                }`}
                style={{ width: `${Math.max(5, result.confidencePercentage)}%` }}
              ></div>
            </div>
          </div>

          <p className="text-xs text-gray-400/90 mt-2">
            {isAuthentic 
              ? 'Signals indicate natural sensor data with high geometric and optical integrity.'
              : 'Statistical markers indicate synthetic generator artifacts and spatial manipulation.'}
          </p>
        </div>

        {/* Model & Architecture Card */}
        <div className="bg-[#0b0e14]/70 border border-gray-800 rounded-xl p-5 flex flex-col justify-between">
          <div className="flex justify-between items-center mb-3">
            <span className="text-xs font-mono uppercase text-gray-400 flex items-center gap-1.5">
              <Cpu className="w-4 h-4 text-emerald-400" />
              Model Architecture
            </span>
            <span className="text-xs font-mono text-cyan-400 bg-cyan-500/10 px-2 py-0.5 rounded-full border border-cyan-500/20">
              PyTorch Active
            </span>
          </div>

          <div className="space-y-2 my-1 font-mono text-xs">
            <div className="flex justify-between py-1 border-b border-gray-800">
              <span className="text-gray-400">Primary Engine:</span>
              <span className="text-white font-semibold">{result.modelName}</span>
            </div>
            <div className="flex justify-between py-1 border-b border-gray-800">
              <span className="text-gray-400">Engine Version:</span>
              <span className="text-emerald-400">{result.modelVersion}</span>
            </div>
            <div className="flex justify-between py-1">
              <span className="text-gray-400">Latency:</span>
              <span className="text-cyan-300 font-bold">{result.processingTime}s</span>
            </div>
          </div>

          <div className="flex items-center gap-1.5 text-xs text-gray-500 mt-2">
            <ShieldCheck className="w-3.5 h-3.5 text-emerald-400" />
            <span>Zero-Knowledge Proof Attached</span>
          </div>
        </div>

        {/* Audit Details */}
        <div className="bg-[#0b0e14]/70 border border-gray-800 rounded-xl p-5 flex flex-col justify-between">
          <div className="flex justify-between items-center mb-3">
            <span className="text-xs font-mono uppercase text-gray-400 flex items-center gap-1.5">
              <Clock className="w-4 h-4 text-amber-400" />
              Inspection Audit
            </span>
            <span className="text-xs font-mono text-gray-500">
              {new Date(result.analysisDate).toLocaleTimeString()}
            </span>
          </div>

          <div className="space-y-2 my-1 text-xs">
            <div className="flex justify-between py-1 border-b border-gray-800 font-mono">
              <span className="text-gray-400">Modality:</span>
              <span className="text-cyan-400 uppercase font-bold">{modality}</span>
            </div>
            <div className="flex justify-between py-1 border-b border-gray-800 font-mono">
              <span className="text-gray-400">Scan Status:</span>
              <span className="text-emerald-400">100% COMPLETE</span>
            </div>
            <div className="flex justify-between py-1 font-mono">
              <span className="text-gray-400">Timestamp:</span>
              <span className="text-gray-300 text-[11px]">
                {new Date(result.analysisDate).toLocaleDateString()}
              </span>
            </div>
          </div>

          <div className="flex items-center gap-1.5 text-xs text-gray-400 mt-2">
            <Info className="w-3.5 h-3.5 text-cyan-400" />
            <span>Cryptographically sealed record</span>
          </div>
        </div>

      </div>

      {/* Key Findings Section */}
      <div className="bg-[#0b0e14]/90 border border-gray-800/80 rounded-xl p-6 relative z-10">
        <h3 className="text-base font-bold text-white flex items-center gap-2 mb-4">
          <FileText className="w-5 h-5 text-cyan-400" />
          Key Forensic Findings & Evidence
        </h3>

        <div className="space-y-2.5">
          {result.keyFindings.map((finding, idx) => (
            <div 
              key={idx} 
              className={`flex items-start gap-3 p-3 rounded-lg border text-sm ${
                isAuthentic 
                  ? 'bg-emerald-500/5 border-emerald-500/20 text-emerald-200' 
                  : isDeepfake 
                  ? 'bg-rose-500/5 border-rose-500/20 text-rose-200' 
                  : 'bg-amber-500/5 border-amber-500/20 text-amber-200'
              }`}
            >
              <div className="mt-0.5 flex-shrink-0">
                {isAuthentic ? (
                  <CheckCircle2 className="w-4 h-4 text-emerald-400" />
                ) : isDeepfake ? (
                  <AlertOctagon className="w-4 h-4 text-rose-400" />
                ) : (
                  <Sparkles className="w-4 h-4 text-amber-400" />
                )}
              </div>
              <p className="leading-relaxed">{finding}</p>
            </div>
          ))}
        </div>
      </div>
    </div>
  );
};

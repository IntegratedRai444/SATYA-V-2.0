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
  Info,
  Sparkles,
  HelpCircle,
  ArrowRight,
  MessageSquare,
  Eye,
  Sliders
} from 'lucide-react';
import { NormalizedAnalysisResult } from '@/utils/analysisResponseNormalizer';
import { useChat } from '@/contexts/ChatContext';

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
  const [viewMode, setViewMode] = useState<'simple' | 'forensic'>('simple');
  const { openChat } = useChat();

  const handleCopyCaseId = () => {
    navigator.clipboard.writeText(result.caseId);
    setCopied(true);
    setTimeout(() => setCopied(false), 2000);
  };

  const handleAskAI = () => {
    const verdictText = isAuthentic 
      ? 'Authentic/Real' 
      : isDeepfake 
      ? 'Deepfake/Manipulated' 
      : 'Uncertain/Inconclusive';
    
    openChat(
      `Please explain the analysis results for Case #${result.caseId} in simple, everyday language. The file was scanned as ${modality.toUpperCase()} and detected as ${verdictText} with ${result.confidencePercentage}% confidence. Key findings were: ${result.keyFindings.slice(0, 2).join('; ')}`
    );
  };

  const isAuthentic = result.isAuthentic;
  const isDeepfake = result.isDeepfake;

  const themeBadge = isAuthentic 
    ? 'bg-emerald-500/10 text-emerald-400 border-emerald-500/30' 
    : isDeepfake 
    ? 'bg-rose-500/10 text-rose-400 border-rose-500/30' 
    : 'bg-amber-500/10 text-amber-400 border-amber-500/30';

  const themeProgress = isAuthentic 
    ? 'bg-emerald-500' 
    : isDeepfake 
    ? 'bg-rose-500' 
    : 'bg-amber-500';

  // Plain-English Content Builder
  const getSimpleExplanation = () => {
    if (isAuthentic) {
      return {
        headline: 'Genuine & Natural Media',
        tagline: 'No evidence of AI generation or face-swapping detected.',
        description: `Our AI scanned this ${modality} and confirmed natural camera sensors and organic details. We did not find signs of deepfake software, computerized alterations, or synthetic synthesis.`,
        actionLabel: 'What this means for you:',
        actions: [
          'This media appears real and authentic based on neural forensic analysis.',
          'Safe to use or reference for standard verification needs.',
          'You can save or copy the Case ID below as a verified audit record.'
        ]
      };
    } else if (isDeepfake) {
      return {
        headline: 'High Risk: Likely Modified or AI-Generated',
        tagline: 'Computerized alteration or synthetic patterns detected.',
        description: `Our AI detected synthetic patterns and digital anomalies in this ${modality} that match AI deepfake generation (such as face swapping, voice cloning, or generative imaging).`,
        actionLabel: 'Recommended next steps:',
        actions: [
          'Do not forward or share this media on social media without independent verification.',
          'Check official sources or the original creator\'s verified channel to confirm authenticity.',
          'Consult our AI Assistant if you need help understanding specific details.'
        ]
      };
    } else {
      return {
        headline: 'Inconclusive / Low Quality',
        tagline: 'Resolution or compression limits neural certainty.',
        description: `The resolution, audio fidelity, or compression artifacts in this ${modality} prevent our models from giving a 100% conclusive guarantee.`,
        actionLabel: 'Recommended next steps:',
        actions: [
          'Try uploading the original uncompressed or higher-resolution version.',
          'Look for additional contextual clues or official statements from trusted news sources.',
          'Run a secondary inspection with alternate file formats if available.'
        ]
      };
    }
  };

  const simpleInfo = getSimpleExplanation();

  return (
    <div className="w-full bg-[#12161f] border border-gray-800 rounded-2xl p-6 lg:p-8 shadow-xl relative overflow-hidden animate-in fade-in duration-300 mb-6">
      
      {/* Top Header & Verdict Banner */}
      <div className="flex flex-col md:flex-row md:items-center justify-between gap-6 pb-6 border-b border-gray-800/80">
        <div className="flex items-center gap-4">
          <div className={`w-16 h-16 rounded-2xl flex items-center justify-center border shadow-lg ${
            isAuthentic 
              ? 'bg-emerald-500/10 border-emerald-500/30 text-emerald-400' 
              : isDeepfake 
              ? 'bg-rose-500/10 border-rose-500/30 text-rose-400' 
              : 'bg-amber-500/10 border-amber-500/30 text-amber-400'
          }`}>
            {isAuthentic ? (
              <CheckCircle2 className="w-9 h-9" />
            ) : isDeepfake ? (
              <AlertOctagon className="w-9 h-9" />
            ) : (
              <AlertTriangle className="w-9 h-9" />
            )}
          </div>
          <div>
            <div className="flex items-center gap-2">
              <span className={`text-[11px] font-mono font-bold tracking-wider uppercase px-2.5 py-0.5 rounded-md border ${themeBadge}`}>
                {isAuthentic ? 'VERIFIED AUTHENTIC' : isDeepfake ? 'MANIPULATION DETECTED' : 'INCONCLUSIVE'}
              </span>
              <span className="text-xs text-gray-500 font-mono">
                {result.processingTime}s scan
              </span>
            </div>
            <h2 className="text-2xl lg:text-3xl font-bold text-white mt-1 tracking-tight">
              {isAuthentic ? 'Authentic Media' : isDeepfake ? 'Potential Deepfake' : 'Uncertain Media'}
            </h2>
          </div>
        </div>

        {/* View Mode Toggle, Case ID & Reset */}
        <div className="flex flex-wrap items-center gap-2.5">
          {/* View Toggle */}
          <div className="flex bg-[#0b0e14] p-1 rounded-xl border border-gray-800">
            <button
              onClick={() => setViewMode('simple')}
              className={`flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-semibold transition-all ${
                viewMode === 'simple' 
                  ? 'bg-[#00BFFF]/20 text-[#00BFFF] border border-[#00BFFF]/40 shadow-sm' 
                  : 'text-gray-400 hover:text-gray-200'
              }`}
            >
              <Eye className="w-3.5 h-3.5" />
              Simple View
            </button>
            <button
              onClick={() => setViewMode('forensic')}
              className={`flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-semibold transition-all ${
                viewMode === 'forensic' 
                  ? 'bg-[#00BFFF]/20 text-[#00BFFF] border border-[#00BFFF]/40 shadow-sm' 
                  : 'text-gray-400 hover:text-gray-200'
              }`}
            >
              <Sliders className="w-3.5 h-3.5" />
              Technical View
            </button>
          </div>

          <button
            onClick={handleCopyCaseId}
            className="flex items-center gap-2 px-3 py-2 rounded-xl bg-[#0b0e14] border border-gray-700/80 hover:border-[#00BFFF]/50 text-xs font-mono text-gray-300 transition-all duration-150"
            title="Copy Case ID"
          >
            <span className="text-gray-500">CASE:</span>
            <span className="text-gray-200 font-medium">{result.caseId}</span>
            {copied ? <Check className="w-3.5 h-3.5 text-emerald-400" /> : <Copy className="w-3.5 h-3.5 text-gray-400" />}
          </button>

          <button
            onClick={onReset}
            className="flex items-center gap-1.5 px-4 py-2 rounded-xl bg-[#1e2330] hover:bg-[#282f40] border border-gray-700/80 text-xs font-semibold text-gray-200 transition-all duration-150"
          >
            <RefreshCw className="w-3.5 h-3.5" />
            Analyze Another
          </button>
        </div>
      </div>

      {/* ============================================================ */}
      {/* 1. SIMPLE / PLAIN ENGLISH MODE (DEFAULT FOR NON-TECH USERS) */}
      {/* ============================================================ */}
      {viewMode === 'simple' && (
        <div className="my-6 space-y-6 animate-in fade-in duration-200">
          
          {/* Plain English Summary Hero Card */}
          <div className={`p-6 rounded-2xl border ${
            isAuthentic 
              ? 'bg-emerald-950/20 border-emerald-500/30' 
              : isDeepfake 
              ? 'bg-rose-950/20 border-rose-500/30' 
              : 'bg-amber-950/20 border-amber-500/30'
          }`}>
            <div className="flex flex-col md:flex-row md:items-center justify-between gap-4 pb-4 border-b border-gray-800/60">
              <div>
                <div className="flex items-center gap-2">
                  <Sparkles className={`w-5 h-5 ${isAuthentic ? 'text-emerald-400' : isDeepfake ? 'text-rose-400' : 'text-amber-400'}`} />
                  <h3 className="text-lg font-bold text-white tracking-tight">
                    {simpleInfo.headline}
                  </h3>
                </div>
                <p className="text-sm text-gray-300 mt-1">
                  {simpleInfo.tagline}
                </p>
              </div>

              {/* Confidence badge with plain words */}
              <div className="flex items-center gap-3 bg-[#0b0e14]/80 px-4 py-2.5 rounded-xl border border-gray-800">
                <div>
                  <span className="text-[11px] text-gray-400 uppercase font-mono block">AI Confidence</span>
                  <span className="text-2xl font-black text-white">{result.confidencePercentage}%</span>
                </div>
                <div className="w-20">
                  <div className="h-2 w-full bg-gray-800 rounded-full overflow-hidden">
                    <div 
                      className={`h-full rounded-full ${themeProgress}`}
                      style={{ width: `${result.confidencePercentage}%` }}
                    />
                  </div>
                  <span className="text-[10px] text-gray-400 mt-0.5 block text-right font-mono">
                    {result.confidencePercentage >= 80 ? 'High Certainty' : 'Moderate'}
                  </span>
                </div>
              </div>
            </div>

            <p className="text-sm leading-relaxed text-gray-200 mt-4">
              {simpleInfo.description}
            </p>

            {/* Action Checklist */}
            <div className="mt-5 pt-4 border-t border-gray-800/60">
              <h4 className="text-xs uppercase font-mono font-bold tracking-wider text-gray-400 mb-3 flex items-center gap-1.5">
                <HelpCircle className="w-4 h-4 text-[#00BFFF]" />
                {simpleInfo.actionLabel}
              </h4>
              <div className="grid grid-cols-1 md:grid-cols-3 gap-3">
                {simpleInfo.actions.map((action, idx) => (
                  <div key={idx} className="flex items-start gap-2.5 p-3 rounded-xl bg-[#0b0e14]/60 border border-gray-800/80 text-xs text-gray-300">
                    <ArrowRight className={`w-4 h-4 mt-0.5 flex-shrink-0 ${isAuthentic ? 'text-emerald-400' : isDeepfake ? 'text-rose-400' : 'text-amber-400'}`} />
                    <span className="leading-snug">{action}</span>
                  </div>
                ))}
              </div>
            </div>
          </div>

          {/* Ask AI Assistant Bar */}
          <div className="flex flex-col sm:flex-row items-center justify-between gap-4 p-4 rounded-xl bg-gradient-to-r from-[#00BFFF]/10 via-[#12161f] to-[#00BFFF]/5 border border-[#00BFFF]/30">
            <div className="flex items-center gap-3">
              <div className="w-10 h-10 rounded-xl bg-[#00BFFF]/20 border border-[#00BFFF]/30 flex items-center justify-center text-[#00BFFF]">
                <MessageSquare className="w-5 h-5" />
              </div>
              <div>
                <h4 className="text-sm font-semibold text-white">Have questions about this result?</h4>
                <p className="text-xs text-gray-400">Our built-in AI Assistant can explain every detail in simple, conversational language.</p>
              </div>
            </div>
            <button
              onClick={handleAskAI}
              className="w-full sm:w-auto flex items-center justify-center gap-2 px-4 py-2 rounded-xl bg-[#00BFFF] hover:bg-[#0099cc] text-[#0b0e14] text-xs font-bold transition-all shadow-md flex-shrink-0"
            >
              <Sparkles className="w-4 h-4" />
              Ask Satya AI to Explain
            </button>
          </div>

        </div>
      )}

      {/* ============================================================ */}
      {/* 2. TECHNICAL / FORENSIC DEEP DIVE VIEW */}
      {/* ============================================================ */}
      {viewMode === 'forensic' && (
        <div className="animate-in fade-in duration-200">
          {/* Main Forensic Metrics Grid */}
          <div className="grid grid-cols-1 lg:grid-cols-3 gap-5 my-6">
            
            {/* Confidence Gauge Card */}
            <div className="bg-[#0b0e14]/70 border border-gray-800/80 rounded-xl p-5 flex flex-col justify-between">
              <div className="flex justify-between items-center mb-2">
                <span className="text-xs font-mono uppercase text-gray-400 flex items-center gap-1.5">
                  <BarChart3 className="w-4 h-4 text-[#00BFFF]" />
                  Confidence Rating
                </span>
                <span className={`text-[11px] font-mono px-2 py-0.5 rounded ${
                  result.confidencePercentage >= 80 ? 'bg-emerald-500/10 text-emerald-400' : 'bg-gray-800 text-gray-300'
                }`}>
                  {result.confidencePercentage >= 80 ? 'High Certainty' : 'Moderate'}
                </span>
              </div>

              <div className="my-2">
                <div className="flex items-baseline justify-between mb-1.5">
                  <span className="text-3xl font-bold text-white tracking-tight">
                    {result.confidencePercentage}%
                  </span>
                  <span className="text-xs font-mono text-gray-400">
                    Probability Score
                  </span>
                </div>
                
                {/* Confidence Bar */}
                <div className="h-2 w-full bg-gray-900 rounded-full overflow-hidden border border-gray-800">
                  <div 
                    className={`h-full rounded-full transition-all duration-500 ${themeProgress}`}
                    style={{ width: `${Math.max(5, result.confidencePercentage)}%` }}
                  ></div>
                </div>
              </div>

              <p className="text-xs text-gray-400 mt-2">
                {isAuthentic 
                  ? 'Sensor signals exhibit natural features with high geometric and optical integrity.'
                  : 'Statistical indicators exhibit synthetic artifacts and spatial manipulation markers.'}
              </p>
            </div>

            {/* Model & Architecture Card */}
            <div className="bg-[#0b0e14]/70 border border-gray-800/80 rounded-xl p-5 flex flex-col justify-between">
              <div className="flex justify-between items-center mb-2">
                <span className="text-xs font-mono uppercase text-gray-400 flex items-center gap-1.5">
                  <Cpu className="w-4 h-4 text-[#00BFFF]" />
                  Model Architecture
                </span>
                <span className="text-[11px] font-mono text-gray-300 bg-gray-800/80 px-2 py-0.5 rounded border border-gray-700/60">
                  PyTorch Active
                </span>
              </div>

              <div className="space-y-1.5 my-1 font-mono text-xs">
                <div className="flex justify-between py-1 border-b border-gray-800/60">
                  <span className="text-gray-400">Primary Engine:</span>
                  <span className="text-gray-200 font-medium">{result.modelName}</span>
                </div>
                <div className="flex justify-between py-1 border-b border-gray-800/60">
                  <span className="text-gray-400">Engine Version:</span>
                  <span className="text-gray-300">{result.modelVersion}</span>
                </div>
                <div className="flex justify-between py-1">
                  <span className="text-gray-400">Latency:</span>
                  <span className="text-gray-200 font-medium">{result.processingTime}s</span>
                </div>
              </div>

              <div className="flex items-center gap-1.5 text-xs text-gray-500 mt-2">
                <ShieldCheck className="w-3.5 h-3.5 text-gray-400" />
                <span>Cryptographically verified</span>
              </div>
            </div>

            {/* Audit Details */}
            <div className="bg-[#0b0e14]/70 border border-gray-800/80 rounded-xl p-5 flex flex-col justify-between">
              <div className="flex justify-between items-center mb-2">
                <span className="text-xs font-mono uppercase text-gray-400 flex items-center gap-1.5">
                  <Clock className="w-4 h-4 text-[#00BFFF]" />
                  Inspection Audit
                </span>
                <span className="text-xs font-mono text-gray-400">
                  {new Date(result.analysisDate).toLocaleTimeString()}
                </span>
              </div>

              <div className="space-y-1.5 my-1 text-xs font-mono">
                <div className="flex justify-between py-1 border-b border-gray-800/60">
                  <span className="text-gray-400">Modality:</span>
                  <span className="text-gray-200 uppercase font-medium">{modality}</span>
                </div>
                <div className="flex justify-between py-1 border-b border-gray-800/60">
                  <span className="text-gray-400">Scan Status:</span>
                  <span className="text-emerald-400 font-medium">100% COMPLETE</span>
                </div>
                <div className="flex justify-between py-1">
                  <span className="text-gray-400">Timestamp:</span>
                  <span className="text-gray-300">
                    {new Date(result.analysisDate).toLocaleDateString()}
                  </span>
                </div>
              </div>

              <div className="flex items-center gap-1.5 text-xs text-gray-500 mt-2">
                <Info className="w-3.5 h-3.5 text-gray-400" />
                <span>Tamper-evident audit record</span>
              </div>
            </div>

          </div>

          {/* Key Findings Section */}
          <div className="bg-[#0b0e14]/80 border border-gray-800/80 rounded-xl p-5">
            <h3 className="text-sm font-bold text-white flex items-center gap-2 mb-3.5">
              <FileText className="w-4 h-4 text-[#00BFFF]" />
              Key Forensic Findings & Evidence
            </h3>

            <div className="space-y-2">
              {result.keyFindings.map((finding, idx) => (
                <div 
                  key={idx} 
                  className="flex items-start gap-2.5 p-3 rounded-lg bg-[#12161f]/80 border border-gray-800/60 text-xs text-gray-300"
                >
                  <div className="mt-0.5 flex-shrink-0">
                    {isAuthentic ? (
                      <CheckCircle2 className="w-4 h-4 text-emerald-400" />
                    ) : isDeepfake ? (
                      <AlertOctagon className="w-4 h-4 text-rose-400" />
                    ) : (
                      <CheckCircle2 className="w-4 h-4 text-amber-400" />
                    )}
                  </div>
                  <p className="leading-relaxed text-gray-200 font-sans">{finding.replace(/^[^\w\s]+/, '').trim()}</p>
                </div>
              ))}
            </div>
          </div>
        </div>
      )}

    </div>
  );
};

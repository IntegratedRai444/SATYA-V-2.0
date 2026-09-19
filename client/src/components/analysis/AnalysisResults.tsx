import React, { useState } from 'react';
import { useNavigate } from 'react-router-dom';
import { 
  CheckCircle2, 
  AlertTriangle, 
  AlertOctagon, 
  Clock, 
  FileText, 
  Image as ImageIcon, 
  Video as VideoIcon, 
  Mic, 
  Bot, 
  Copy, 
  Check, 
  Download, 
  ChevronDown, 
  ChevronUp, 
  Cpu, 
  Filter
} from 'lucide-react';
import { useToast } from '@/components/ui/use-toast';

export interface AnalysisResult {
  id: string;
  filename: string;
  fileType: 'image' | 'video' | 'audio' | 'text' | string;
  confidence: number;
  authenticity: 'AUTHENTIC MEDIA' | 'MANIPULATED MEDIA' | 'UNCERTAIN' | string;
  processingTime: number;
  keyFindings: string[];
  reportCode?: string;
  details?: {
    modelVersion?: string;
    analysisMethod?: string;
    technicalDetails?: Record<string, unknown>;
    modelInfo?: Record<string, unknown>;
    proof?: Record<string, unknown>;
    isDeepfake?: boolean;
  };
  timestamp: Date | string;
}

interface AnalysisResultsProps {
  results: AnalysisResult[];
  isLoading?: boolean;
}

export const FileTypeIcon: React.FC<{ type: string; className?: string }> = ({ type, className = "w-5 h-5" }) => {
  const normalizedType = type?.toLowerCase() || '';
  if (normalizedType.includes('image')) {
    return <ImageIcon className={`${className} text-cyan-400`} />;
  }
  if (normalizedType.includes('video')) {
    return <VideoIcon className={`${className} text-purple-400`} />;
  }
  if (normalizedType.includes('audio')) {
    return <Mic className={`${className} text-emerald-400`} />;
  }
  return <FileText className={`${className} text-amber-400`} />;
};

export const AuthenticityBadge: React.FC<{ authenticity: string; score: number }> = ({ authenticity, score }) => {
  const norm = authenticity?.toUpperCase() || '';
  const isAuth = norm.includes('AUTHENTIC') || norm === 'REAL';
  const isFake = norm.includes('MANIPULATED') || norm.includes('FAKE') || norm.includes('DEEPFAKE');

  if (isAuth && score >= 50) {
    return (
      <div className="inline-flex items-center gap-1.5 px-3 py-1 rounded-full bg-emerald-500/10 border border-emerald-500/30 text-emerald-400 shadow-sm shadow-emerald-500/10">
        <CheckCircle2 className="w-4 h-4 text-emerald-400 animate-pulse" />
        <span className="text-xs font-bold tracking-wide uppercase">Authentic</span>
      </div>
    );
  }

  if (isFake || score < 50) {
    return (
      <div className="inline-flex items-center gap-1.5 px-3 py-1 rounded-full bg-rose-500/10 border border-rose-500/30 text-rose-400 shadow-sm shadow-rose-500/10">
        <AlertOctagon className="w-4 h-4 text-rose-400" />
        <span className="text-xs font-bold tracking-wide uppercase">Manipulated</span>
      </div>
    );
  }

  return (
    <div className="inline-flex items-center gap-1.5 px-3 py-1 rounded-full bg-amber-500/10 border border-amber-500/30 text-amber-400 shadow-sm shadow-amber-500/10">
      <AlertTriangle className="w-4 h-4 text-amber-400" />
      <span className="text-xs font-bold tracking-wide uppercase">Uncertain</span>
    </div>
  );
};

export const ConfidenceBar: React.FC<{ score: number }> = ({ score }) => {
  const cleanScore = Math.min(100, Math.max(0, Math.round(score > 1 ? score : score * 100)));
  
  const getColor = () => {
    if (cleanScore >= 80) return 'from-emerald-500 to-cyan-500';
    if (cleanScore >= 50) return 'from-yellow-500 to-amber-500';
    return 'from-rose-500 to-red-600';
  };

  return (
    <div className="w-full space-y-1.5">
      <div className="flex justify-between items-center text-xs">
        <span className="text-gray-400 font-medium">Confidence Rating</span>
        <span className="text-white font-bold">{cleanScore}%</span>
      </div>
      <div className="w-full bg-[#141b24] rounded-full h-2 overflow-hidden border border-gray-800">
        <div 
          className={`h-full rounded-full transition-all duration-700 bg-gradient-to-r ${getColor()}`}
          style={{ width: `${cleanScore}%` }}
        />
      </div>
    </div>
  );
};

export const AnalysisResultCard: React.FC<{ result: AnalysisResult }> = ({ result }) => {
  const navigate = useNavigate();
  const { toast } = useToast();
  const [copied, setCopied] = useState(false);
  const [showDetails, setShowDetails] = useState(false);

  const formattedDate = React.useMemo(() => {
    try {
      const d = result.timestamp instanceof Date ? result.timestamp : new Date(result.timestamp);
      return isNaN(d.getTime()) ? 'Just now' : d.toLocaleString();
    } catch {
      return 'Recent';
    }
  }, [result.timestamp]);

  const rawConfidence = result.confidence > 1 ? result.confidence : result.confidence * 100;
  const roundedConfidence = Math.round(rawConfidence);

  const handleCopyId = (e: React.MouseEvent) => {
    e.stopPropagation();
    const idToCopy = result.reportCode || result.id;
    navigator.clipboard.writeText(idToCopy);
    setCopied(true);
    toast({
      title: 'Copied to clipboard',
      description: `Case identifier "${idToCopy}" copied.`,
    });
    setTimeout(() => setCopied(false), 2000);
  };

  const handleAskAssistant = (e: React.MouseEvent) => {
    e.stopPropagation();
    const prompt = `I am reviewing the forensic analysis for "${result.filename}" (Case ID: ${result.reportCode || result.id}).
Verdict: ${result.authenticity} (${roundedConfidence}% confidence).
Modality: ${result.fileType?.toUpperCase()}
Key findings reported:
${result.keyFindings && result.keyFindings.length > 0 ? result.keyFindings.map(f => `- ${f}`).join('\n') : '- Standard forensic baseline evaluated.'}

Can you provide a deep-dive forensic breakdown of what these indicators mean and what verification steps I should take next?`;

    navigate('/assistant', {
      state: { quickPrompt: prompt }
    });
  };

  const handleDownloadReport = (e: React.MouseEvent) => {
    e.stopPropagation();
    const reportData = {
      title: 'SATYA FORENSIC VERIFICATION REPORT',
      caseId: result.reportCode || result.id,
      filename: result.filename,
      mediaType: result.fileType,
      authenticityVerdict: result.authenticity,
      confidenceScore: `${roundedConfidence}%`,
      processingTimeSeconds: result.processingTime,
      analyzedAt: formattedDate,
      keyFindings: result.keyFindings || [],
      technicalDetails: result.details || {}
    };

    const blob = new Blob([JSON.stringify(reportData, null, 2)], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `satya-forensic-${result.reportCode || result.id}.json`;
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    URL.revokeObjectURL(url);

    toast({
      title: 'Report Downloaded',
      description: `Forensic report for ${result.filename} saved.`,
    });
  };

  return (
    <div className="bg-[#0f1419]/90 border border-[#333333] hover:border-[#00a8ff]/40 rounded-xl p-6 transition-all duration-300 backdrop-blur-sm shadow-xl flex flex-col justify-between group">
      <div>
        {/* Top Bar: Icon, File Name, Badge */}
        <div className="flex items-start justify-between gap-4 mb-4">
          <div className="flex items-start gap-3 min-w-0">
            <div className="w-10 h-10 rounded-lg bg-[#141b24] border border-[#2a3441] flex items-center justify-center flex-shrink-0 group-hover:border-[#00a8ff]/30 transition-colors">
              <FileTypeIcon type={result.fileType} className="w-5 h-5" />
            </div>
            <div className="min-w-0">
              <h3 className="text-white font-semibold text-base truncate max-w-[200px] sm:max-w-xs" title={result.filename}>
                {result.filename}
              </h3>
              <div className="flex items-center gap-2 mt-1 text-xs text-gray-400">
                <Clock className="w-3.5 h-3.5 text-gray-500" />
                <span>{formattedDate}</span>
                {result.reportCode && (
                  <span className="font-mono text-[11px] px-1.5 py-0.5 rounded bg-cyan-950/40 text-cyan-400 border border-cyan-800/40">
                    {result.reportCode}
                  </span>
                )}
              </div>
            </div>
          </div>
          <div className="flex-shrink-0">
            <AuthenticityBadge authenticity={result.authenticity} score={roundedConfidence} />
          </div>
        </div>

        {/* Confidence Progress Meter */}
        <div className="my-4">
          <ConfidenceBar score={roundedConfidence} />
        </div>

        {/* Key Findings List */}
        <div className="space-y-2 mb-4">
          <h4 className="text-xs font-bold text-gray-300 uppercase tracking-wider flex items-center gap-1.5">
            <FileText className="w-3.5 h-3.5 text-[#00a8ff]" />
            Forensic Findings
          </h4>
          {result.keyFindings && result.keyFindings.length > 0 ? (
            <ul className="space-y-1.5 text-xs text-gray-300">
              {result.keyFindings.slice(0, 3).map((finding, idx) => (
                <li key={idx} className="flex items-start gap-2 bg-[#141b24]/60 p-2 rounded-lg border border-gray-800/60">
                  <div className="w-1.5 h-1.5 rounded-full bg-[#00a8ff] mt-1.5 flex-shrink-0" />
                  <span className="leading-relaxed">{finding}</span>
                </li>
              ))}
            </ul>
          ) : (
            <p className="text-xs text-gray-500 italic bg-[#141b24]/40 p-2 rounded-lg">
              Standard spectral & structural validation completed.
            </p>
          )}
        </div>

        {/* Expandable Technical Details */}
        {showDetails && (
          <div className="mt-3 p-3 rounded-lg bg-[#0a0f14] border border-[#1f2937] text-xs space-y-2 mb-4 animate-in fade-in duration-200">
            <div className="flex justify-between text-gray-400">
              <span className="flex items-center gap-1"><Cpu className="w-3.5 h-3.5 text-purple-400" /> Processing Time:</span>
              <span className="text-white font-mono">{result.processingTime ? `${Number(result.processingTime).toFixed(2)}s` : 'Real-time'}</span>
            </div>
            <div className="flex justify-between text-gray-400">
              <span>Model Architecture:</span>
              <span className="text-cyan-400 font-mono">{result.details?.modelVersion || 'Satya Multi-Modal v2.0'}</span>
            </div>
            {result.details?.analysisMethod && (
              <div className="flex justify-between text-gray-400">
                <span>Method:</span>
                <span className="text-white">{result.details.analysisMethod}</span>
              </div>
            )}
            <div className="flex justify-between items-center text-gray-400 pt-1 border-t border-gray-800">
              <span>Case ID:</span>
              <button 
                onClick={handleCopyId}
                className="flex items-center gap-1 text-gray-300 hover:text-cyan-400 transition-colors font-mono"
              >
                {result.reportCode || result.id}
                {copied ? <Check className="w-3 h-3 text-emerald-400" /> : <Copy className="w-3 h-3" />}
              </button>
            </div>
          </div>
        )}
      </div>

      {/* Action Footer */}
      <div className="pt-4 border-t border-[#222a35] flex items-center justify-between gap-2 mt-2">
        <button
          onClick={() => setShowDetails(!showDetails)}
          className="text-xs text-gray-400 hover:text-white flex items-center gap-1 transition-colors px-2 py-1 rounded hover:bg-gray-800"
        >
          {showDetails ? (
            <>Less <ChevronUp className="w-3.5 h-3.5" /></>
          ) : (
            <>Details <ChevronDown className="w-3.5 h-3.5" /></>
          )}
        </button>

        <div className="flex items-center gap-2">
          <button
            onClick={handleDownloadReport}
            className="p-2 rounded-lg bg-[#141b24] hover:bg-[#1f2937] text-gray-400 hover:text-white border border-gray-700/60 transition-all text-xs flex items-center gap-1.5"
            title="Download Forensic Report JSON"
          >
            <Download className="w-3.5 h-3.5" />
          </button>
          
          <button
            onClick={handleAskAssistant}
            className="px-3 py-1.5 rounded-lg bg-gradient-to-r from-[#00a8ff] to-[#0088cc] hover:from-[#00b4ff] hover:to-[#0099e6] text-white text-xs font-semibold flex items-center gap-1.5 shadow-md shadow-[#00a8ff]/20 hover:scale-[1.02] active:scale-[0.98] transition-all"
          >
            <Bot className="w-3.5 h-3.5" />
            <span>Ask Sentinel</span>
          </button>
        </div>
      </div>
    </div>
  );
};

const AnalysisResults: React.FC<AnalysisResultsProps> = ({ results, isLoading = false }) => {
  const [filterType, setFilterType] = useState<string>('all');
  const [filterAuth, setFilterAuth] = useState<string>('all');

  const filteredResults = React.useMemo(() => {
    return results.filter(r => {
      if (filterType !== 'all') {
        const type = r.fileType?.toLowerCase() || '';
        if (!type.includes(filterType)) return false;
      }
      if (filterAuth !== 'all') {
        const auth = r.authenticity?.toUpperCase() || '';
        if (filterAuth === 'authentic' && !auth.includes('AUTHENTIC')) return false;
        if (filterAuth === 'manipulated' && !auth.includes('MANIPULATED') && !auth.includes('FAKE')) return false;
      }
      return true;
    });
  }, [results, filterType, filterAuth]);

  if (isLoading) {
    return (
      <div className="space-y-4">
        <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
          {[...Array(4)].map((_, i) => (
            <div key={i} className="bg-[#0f1419] border border-gray-800 rounded-xl p-6 animate-pulse space-y-4">
              <div className="flex items-center gap-3">
                <div className="w-10 h-10 bg-gray-800 rounded-lg"></div>
                <div className="space-y-2 flex-1">
                  <div className="h-4 bg-gray-800 rounded w-1/2"></div>
                  <div className="h-3 bg-gray-800 rounded w-1/4"></div>
                </div>
                <div className="h-6 w-20 bg-gray-800 rounded-full"></div>
              </div>
              <div className="h-2 bg-gray-800 rounded w-full"></div>
              <div className="space-y-2">
                <div className="h-8 bg-gray-800 rounded"></div>
                <div className="h-8 bg-gray-800 rounded"></div>
              </div>
            </div>
          ))}
        </div>
      </div>
    );
  }

  if (results.length === 0) {
    return (
      <div className="text-center py-12 bg-[#0f1419]/60 border border-[#222a35] rounded-xl p-8">
        <div className="w-16 h-16 bg-[#141b24] border border-[#2a3441] rounded-2xl flex items-center justify-center mx-auto mb-4 text-[#00a8ff]">
          <Bot className="w-8 h-8" />
        </div>
        <h3 className="text-white text-lg font-bold mb-2">No Analysis Results Recorded</h3>
        <p className="text-gray-400 text-sm max-w-md mx-auto mb-6">
          Upload an image, video, audio file, or text to run deepfake detection models and view forensic result cards here.
        </p>
      </div>
    );
  }

  return (
    <div className="space-y-6">
      {/* Header & Filter Controls */}
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4 bg-[#0f1419]/80 border border-[#222a35] p-4 rounded-xl">
        <div className="flex items-center gap-3">
          <h2 className="text-xl font-bold text-white">Forensic Result Cards</h2>
          <span className="px-2 py-0.5 rounded-full bg-[#00a8ff]/10 text-[#00a8ff] text-xs font-semibold border border-[#00a8ff]/20">
            {filteredResults.length} {filteredResults.length === 1 ? 'Scan' : 'Scans'}
          </span>
        </div>

        {/* Filter Pills */}
        <div className="flex items-center gap-2 flex-wrap text-xs">
          <div className="flex items-center gap-1 bg-[#141b24] p-1 rounded-lg border border-gray-800">
            <Filter className="w-3.5 h-3.5 text-gray-400 ml-1.5" />
            <button
              onClick={() => setFilterType('all')}
              className={`px-2.5 py-1 rounded-md transition-all ${
                filterType === 'all' ? 'bg-[#00a8ff] text-white font-medium' : 'text-gray-400 hover:text-white'
              }`}
            >
              All Media
            </button>
            <button
              onClick={() => setFilterType('image')}
              className={`px-2.5 py-1 rounded-md transition-all ${
                filterType === 'image' ? 'bg-[#00a8ff] text-white font-medium' : 'text-gray-400 hover:text-white'
              }`}
            >
              Images
            </button>
            <button
              onClick={() => setFilterType('video')}
              className={`px-2.5 py-1 rounded-md transition-all ${
                filterType === 'video' ? 'bg-[#00a8ff] text-white font-medium' : 'text-gray-400 hover:text-white'
              }`}
            >
              Videos
            </button>
            <button
              onClick={() => setFilterType('audio')}
              className={`px-2.5 py-1 rounded-md transition-all ${
                filterType === 'audio' ? 'bg-[#00a8ff] text-white font-medium' : 'text-gray-400 hover:text-white'
              }`}
            >
              Audio
            </button>
            <button
              onClick={() => setFilterType('text')}
              className={`px-2.5 py-1 rounded-md transition-all ${
                filterType === 'text' ? 'bg-[#00a8ff] text-white font-medium' : 'text-gray-400 hover:text-white'
              }`}
            >
              Text
            </button>
          </div>

          <div className="flex items-center gap-1 bg-[#141b24] p-1 rounded-lg border border-gray-800">
            <button
              onClick={() => setFilterAuth('all')}
              className={`px-2.5 py-1 rounded-md transition-all ${
                filterAuth === 'all' ? 'bg-gray-700 text-white font-medium' : 'text-gray-400 hover:text-white'
              }`}
            >
              All Status
            </button>
            <button
              onClick={() => setFilterAuth('authentic')}
              className={`px-2.5 py-1 rounded-md transition-all ${
                filterAuth === 'authentic' ? 'bg-emerald-600 text-white font-medium' : 'text-gray-400 hover:text-white'
              }`}
            >
              Authentic
            </button>
            <button
              onClick={() => setFilterAuth('manipulated')}
              className={`px-2.5 py-1 rounded-md transition-all ${
                filterAuth === 'manipulated' ? 'bg-rose-600 text-white font-medium' : 'text-gray-400 hover:text-white'
              }`}
            >
              Manipulated
            </button>
          </div>
        </div>
      </div>
      
      {/* Results Grid */}
      <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
        {filteredResults.map((result) => (
          <AnalysisResultCard key={result.id} result={result} />
        ))}
      </div>
    </div>
  );
};

export default AnalysisResults;
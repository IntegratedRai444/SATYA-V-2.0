import React, { useState, useEffect, useMemo } from 'react';
import { useTextAnalysis } from '@/hooks/useApi';
import { useWebSocket } from '@/hooks/useWebSocket';
import { 
  Loader2, 
  AlertCircle, 
  FileText, 
  ShieldAlert,
  Trash2,
  Info,
  Eye
} from 'lucide-react';
import { ErrorBoundary } from '@/components/ui/ErrorBoundary';
import { AnalysisProcessingCard } from '@/components/analysis/AnalysisProcessingCard';
import { ForensicVerdictCard } from '@/components/analysis/ForensicVerdictCard';
import { normalizeAnalysisResponse, NormalizedAnalysisResult } from '@/utils/analysisResponseNormalizer';

const MAX_CHARACTERS = 5000;
const MAX_WORDS = 1000;
const MIN_RECOMMENDED_WORDS = 20;

const HUMAN_SAMPLE = `Honestly, I was thinking about grabbing a cup of coffee down on 4th street before the meeting started. Traffic on the highway was absolutely brutal this morning because of some construction near the bridge. Let's catch up after lunch and go through the presentation slides together.`;

const AI_SAMPLE = `Artificial intelligence plays a crucial and multifaceted role in transforming modern technological ecosystems. In conclusion, it is important to remember that navigating the complex tapestry of neural networks offers substantial efficiency gains across various organizational domains while mitigating potential systemic bottlenecks.`;

const TextAnalysis: React.FC = () => {
  const [text, setText] = useState('');
  const [result, setResult] = useState<NormalizedAnalysisResult | null>(null);
  const [error, setError] = useState('');
  const [jobId, setJobId] = useState<string | null>(null);
  
  const { analyzeText, isAnalyzing } = useTextAnalysis();
  
  // WebSocket listener for real-time job updates
  const { subscribeToJob, getJobProgress, unsubscribeFromJob } = useWebSocket({ autoConnect: true });

  const charCount = text.length;
  const wordCount = useMemo(() => {
    const trimmed = text.trim();
    return trimmed ? trimmed.split(/\s+/).length : 0;
  }, [text]);

  const charPercentage = Math.min(100, Math.round((charCount / MAX_CHARACTERS) * 100));
  const isTooShort = wordCount > 0 && wordCount < MIN_RECOMMENDED_WORDS;
  const isOverCharLimit = charCount > MAX_CHARACTERS;
  const isOverWordLimit = wordCount > MAX_WORDS;

  const handleTextChange = (e: React.ChangeEvent<HTMLTextAreaElement>) => {
    setText(e.target.value);
    if (error) setError('');
  };

  const handlePaste = (e: React.ClipboardEvent<HTMLTextAreaElement>) => {
    const pastedText = e.clipboardData.getData('text');
    if (pastedText.length + text.length > MAX_CHARACTERS) {
      // Allow pasting, but truncate with feedback
      e.preventDefault();
      const remainingChars = MAX_CHARACTERS - text.length;
      if (remainingChars > 0) {
        setText((prev) => prev + pastedText.slice(0, remainingChars));
      }
      setError(`Pasted content exceeded limit and was trimmed to ${MAX_CHARACTERS.toLocaleString()} characters.`);
    }
  };

  const handleAnalyze = async () => {
    if (!text.trim()) {
      setError('Please enter or paste text to analyze.');
      return;
    }

    if (isOverCharLimit) {
      setError(`Text exceeds maximum allowed length of ${MAX_CHARACTERS.toLocaleString()} characters.`);
      return;
    }

    setError('');
    setResult(null);

    try {
      const response = await analyzeText({ text });
      const normalized = normalizeAnalysisResponse(response, 'text');
      setResult(normalized);
    } catch (err: unknown) {
      console.error('Text analysis error:', err);
      setError(err instanceof Error ? err.message : 'Failed to analyze text. Please try again.');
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
            const normalized = normalizeAnalysisResponse(progress.result || progress, 'text');
            setResult(normalized);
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

  const handleClear = () => {
    setText('');
    setResult(null);
    setError('');
    setJobId(null);
  };

  const loadSample = (sample: string) => {
    setText(sample);
    setError('');
    setResult(null);
  };

  return (
    <ErrorBoundary level="page">
      <div className="container mx-auto px-4 py-8 max-w-6xl">
        {/* Header */}
        <div className="mb-8">
          <div className="flex items-center gap-4 mb-3">
            <div className="w-14 h-14 bg-[#00BFFF]/10 rounded-2xl flex items-center justify-center border border-[#00BFFF]/30 shadow-md shadow-[#00BFFF]/10">
              <FileText className="w-7 h-7 text-[#00BFFF]" />
            </div>
            <div>
              <h1 className="text-3xl font-black text-white tracking-tight flex items-center gap-2">
                AI Text & Stylometry Forensics
                <span className="text-xs px-2.5 py-0.5 rounded-full bg-emerald-500/20 text-emerald-400 font-mono border border-emerald-500/30">
                  RoBERTa NLP Active
                </span>
              </h1>
              <p className="text-gray-400 text-sm">
                Perplexity calculation, burstiness scoring, and LLM generated sequence detection (ChatGPT, Claude, Gemini, LLaMA)
              </p>
            </div>
          </div>
        </div>

        {/* Live Processing Card */}
        {isAnalyzing && (
          <AnalysisProcessingCard 
            modality="text" 
            fileName={`Snippet (${wordCount} words / ${charCount} chars)`} 
          />
        )}

        {/* Forensic Verdict Results Card */}
        {result && !isAnalyzing && (
          <ForensicVerdictCard 
            result={result} 
            onReset={handleClear} 
            modality="text" 
          />
        )}

        {/* Text Input Workspace */}
        {!result && (
          <div className="bg-[#12161f] border border-gray-800/80 rounded-2xl p-6 lg:p-8 mb-6 shadow-xl relative overflow-hidden">
            <div className="flex flex-col sm:flex-row justify-between items-start sm:items-center gap-3 mb-4">
              <div>
                <h2 className="text-xl font-bold text-white mb-0.5">
                  Input Text for NLP Inspection
                </h2>
                <p className="text-gray-400 text-xs">
                  Paste articles, essays, transcripts, or messages (Max: {MAX_CHARACTERS.toLocaleString()} characters / {MAX_WORDS.toLocaleString()} words)
                </p>
              </div>

              {/* Sample Quick Loaders */}
              <div className="flex items-center gap-2">
                <button
                  type="button"
                  onClick={() => loadSample(HUMAN_SAMPLE)}
                  disabled={isAnalyzing}
                  className="px-3 py-1.5 rounded-lg bg-[#00BFFF]/10 border border-[#00BFFF]/30 hover:bg-[#00BFFF]/20 text-[#00BFFF] text-xs font-medium transition-all"
                >
                  👤 Human Sample
                </button>
                <button
                  type="button"
                  onClick={() => loadSample(AI_SAMPLE)}
                  disabled={isAnalyzing}
                  className="px-3 py-1.5 rounded-lg bg-[#1e2330] border border-gray-700/80 hover:bg-[#282f40] text-gray-200 text-xs font-medium transition-all"
                >
                  🤖 AI Sample
                </button>
              </div>
            </div>

            {error && (
              <div className="flex items-center gap-3 p-3.5 mb-4 bg-rose-500/10 border border-rose-500/30 rounded-xl text-rose-300 text-sm">
                <AlertCircle className="w-5 h-5 flex-shrink-0" />
                <span>{error}</span>
              </div>
            )}

            {isTooShort && !error && (
              <div className="flex items-center gap-2 p-2.5 mb-3 bg-amber-500/10 border border-amber-500/20 rounded-lg text-amber-300 text-xs">
                <Info className="w-4 h-4 flex-shrink-0" />
                <span>Short text detected ({wordCount} words). For best statistical confidence, 20+ words are recommended.</span>
              </div>
            )}

            <div className="relative">
              <textarea
                value={text}
                onChange={handleTextChange}
                onPaste={handlePaste}
                disabled={isAnalyzing}
                rows={9}
                placeholder="Paste the text to analyze here... (e.g., news article, generated essay, email content, or social media post)"
                className={`w-full bg-[#0b0e14]/80 border ${
                  isOverCharLimit 
                    ? 'border-rose-500 focus:border-rose-400 focus:ring-rose-500/20' 
                    : 'border-gray-700/80 hover:border-gray-600 focus:border-[#00BFFF]/70 focus:ring-[#00BFFF]/20'
                } rounded-xl p-4 text-gray-200 text-sm font-sans placeholder-gray-600 transition-all duration-150 resize-y`}
              />
            </div>

            {/* Character & Word Progress Bar */}
            <div className="mt-3 space-y-1.5">
              <div className="flex justify-between items-center text-xs font-mono">
                <span className={isOverCharLimit ? 'text-rose-400 font-bold' : 'text-gray-400'}>
                  {charCount.toLocaleString()} / {MAX_CHARACTERS.toLocaleString()} characters ({wordCount.toLocaleString()} words)
                </span>
                <span className={isOverCharLimit ? 'text-rose-400 font-bold' : 'text-[#00BFFF]'}>
                  {isOverCharLimit ? `+${(charCount - MAX_CHARACTERS).toLocaleString()} OVER LIMIT` : `${charPercentage}% capacity`}
                </span>
              </div>

              <div className="w-full bg-gray-800/80 rounded-full h-1.5 overflow-hidden">
                <div 
                  className={`h-full transition-all duration-200 ${
                    isOverCharLimit 
                      ? 'bg-rose-500' 
                      : 'bg-[#00BFFF]'
                  }`}
                  style={{ width: `${Math.min(100, charPercentage)}%` }}
                />
              </div>
            </div>

            {/* Action Bar */}
            <div className="flex flex-wrap items-center justify-between gap-4 mt-5 pt-4 border-t border-gray-800">
              <div className="flex items-center gap-2 text-xs text-gray-500">
                <ShieldAlert className="w-4 h-4 text-[#00BFFF]/80" />
                <span>Zero text data retained. Evaluated in temporary transformer context.</span>
              </div>

              <div className="flex items-center gap-3">
                {text && (
                  <button
                    onClick={handleClear}
                    disabled={isAnalyzing}
                    className="flex items-center gap-1.5 px-4 py-2.5 rounded-xl bg-gray-800 hover:bg-gray-700 text-xs font-semibold text-gray-300 transition-all duration-200"
                  >
                    <Trash2 className="w-3.5 h-3.5" />
                    Clear
                  </button>
                )}

                <button
                  onClick={handleAnalyze}
                  disabled={isAnalyzing || !text.trim() || isOverCharLimit || isOverWordLimit}
                  className="bg-[#00BFFF] hover:bg-[#0099cc] disabled:opacity-40 disabled:cursor-not-allowed text-white font-semibold px-7 py-2.5 rounded-xl transition-all duration-150 flex items-center gap-2 text-sm"
                >
                  {isAnalyzing ? (
                    <>
                      <Loader2 className="w-4 h-4 animate-spin" />
                      Evaluating Stylometry...
                    </>
                  ) : (
                    <>
                      <Eye className="w-4 h-4" />
                      Detect AI Generation
                    </>
                  )}
                </button>
              </div>
            </div>
          </div>
        )}
      </div>
    </ErrorBoundary>
  );
};

export default TextAnalysis;

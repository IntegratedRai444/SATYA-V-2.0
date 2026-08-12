import React, { useState, useEffect } from 'react';
import { useNavigate } from 'react-router-dom';
import { useTextAnalysis } from '@/hooks/useApi';
import { useWebSocket } from '@/hooks/useWebSocket';
import { Card } from '@/components/ui/card';
import { Button } from '@/components/ui/button';
import { Alert, AlertDescription } from '@/components/ui/alert';
import { Loader2, FileText, CheckCircle, AlertCircle, Brain } from 'lucide-react';

interface TextAnalysisResult {
  success: boolean;
  is_ai_generated: boolean;
  confidence: number;
  explanation: string;
  model_name: string;
}

const TextAnalysis: React.FC = () => {
  const navigate = useNavigate();
  const [text, setText] = useState('');
  const [result, setResult] = useState<TextAnalysisResult | null>(null);
  const [error, setError] = useState('');
  const [jobId, setJobId] = useState<string | null>(null);
  
  const { analyzeText, isAnalyzing } = useTextAnalysis();
  
  // 🔧 WEBSOCKET LISTENER FOR JOB UPDATES
  const { subscribeToJob, getJobProgress, unsubscribeFromJob } = useWebSocket({ autoConnect: true });

  const handleAnalyze = async () => {
    if (!text.trim()) {
      setError('Please enter some text to analyze');
      return;
    }

    try {
      setError('');
      setResult(null);
      
      const response = await analyzeText({ text });
      const apiResult = response?.data?.result;
      
      if (apiResult) {
        const confidence = apiResult.metrics?.confidence || apiResult.confidence || 0;
        const isAiGenerated = apiResult.details?.isDeepfake || apiResult.prediction === 'AI-GENERATED';
        
        setResult({
          success: true,
          is_ai_generated: isAiGenerated,
          confidence: confidence,
          explanation: `Analysis completed using ${apiResult.details?.modelInfo?.name || 'Text Analysis Model'}. ${apiResult.details?.key_findings?.length ? `Key indicators: ${apiResult.details.key_findings.join(', ')}` : ''}`,
          model_name: apiResult.metrics?.modelVersion || 'Text Analysis Model'
        });
      } else {
        setJobId(response?.data?.jobId || response?.jobId);
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Analysis failed');
    }
  };

  // Subscribe to job updates when jobId changes
  useEffect(() => {
    if (jobId) {
      subscribeToJob(jobId);
      
      // Check for existing progress
      const progress = getJobProgress(jobId);
      if (progress) {
        
        if (progress.status === 'completed') {
          const analysisResult: TextAnalysisResult = {
            success: true,
            is_ai_generated: !(progress.result as any)?.isAuthentic, // For text, AI-generated = not authentic
            confidence: (progress.result as any)?.confidence || 0,
            explanation: `Analysis completed using ${(progress.result as any)?.details?.modelInfo?.modelName || 'Text Analysis Model'}. ${(progress.result as any)?.details?.features ? `Key indicators: ${Object.keys((progress.result as any)?.details?.features || {}).join(', ')}` : ''}`,
            model_name: (progress.result as any)?.metrics?.modelVersion || 'Text Analysis Model'
          };
          setResult(analysisResult);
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

  return (
    <div className="min-h-screen bg-[#0f1419] text-white p-6">
      <div className="max-w-4xl mx-auto">
        {/* Header */}
        <div className="mb-8">
          <Button
            variant="ghost"
            onClick={() => navigate('/dashboard')}
            className="mb-4 text-gray-400 hover:text-white"
          >
            ← Back to Dashboard
          </Button>
          
          <div className="flex items-center gap-3 mb-2">
            <div className="w-10 h-10 rounded-md bg-blue-500/10 border border-blue-500/20 flex items-center justify-center">
              <FileText className="w-5 h-5 text-blue-400" strokeWidth={2} />
            </div>
            <h1 className="text-2xl font-bold text-white">Text Authenticity Analysis</h1>
          </div>
          
          <p className="text-gray-400">
            Analyze text content for AI-generated patterns using advanced NLP models
          </p>
        </div>

        {/* Input Section */}
        <Card className="bg-[#1e2128] border border-gray-800/50 p-6 mb-6">
          <div className="space-y-4">
            <div>
              <label htmlFor="text-input" className="block text-sm font-medium text-white mb-2">
                Enter Text for Analysis
              </label>
              <textarea
                id="text-input"
                value={text}
                onChange={(e: React.ChangeEvent<HTMLTextAreaElement>) => setText(e.target.value)}
                placeholder="Paste or type of text you want to analyze for AI-generated content..."
                className="w-full min-h-[200px] bg-[#0f1419] border border-gray-700 text-white placeholder-gray-500 p-3 rounded-md resize-none focus:outline-none focus:ring-2 focus:ring-blue-500"
                disabled={isAnalyzing}
              />
              <div className="mt-2 text-sm text-gray-400">
                {text.length} characters • {text.split(/\s+/).filter(word => word.length > 0).length} words
              </div>
            </div>

            {error && (
              <Alert variant="destructive">
                <AlertCircle className="h-4 w-4" />
                <AlertDescription>{error}</AlertDescription>
              </Alert>
            )}

            <div className="flex gap-3">
              <Button
                onClick={handleAnalyze}
                disabled={isAnalyzing || !text.trim()}
                className="bg-blue-500 hover:bg-blue-600 disabled:bg-gray-600 disabled:cursor-not-allowed text-white flex items-center gap-2"
              >
                {isAnalyzing ? (
                  <>
                    <Loader2 className="w-4 h-4 animate-spin" />
                    Analyzing...
                  </>
                ) : (
                  <>
                    <Brain className="w-4 h-4" />
                    Analyze Text
                  </>
                )}
              </Button>
              
              <Button
                variant="outline"
                onClick={handleClear}
                disabled={isAnalyzing}
                className="border-gray-600 text-gray-300 hover:bg-gray-700"
              >
                Clear
              </Button>
            </div>
          </div>
        </Card>

        {/* Results Section */}
        {result && (
          <Card className="bg-[#2a2e39] border border-gray-700/50 p-6">
            <div className="flex items-center gap-3 mb-6">
              <div className={`w-12 h-12 rounded-full flex items-center justify-center ${
                result.is_ai_generated ? 'bg-red-500/10' : 'bg-green-500/10'
              }`}>
                {result.is_ai_generated ? (
                  <AlertCircle className="w-6 h-6 text-red-500" />
                ) : (
                  <CheckCircle className="w-6 h-6 text-green-500" />
                )}
              </div>
              <div>
                <h3 className="text-xl font-semibold text-white">
                  {result.is_ai_generated ? 'AI-Generated Text Detected' : 'Human-Written Text Detected'}
                </h3>
                <p className="text-gray-400 text-sm">
                  Confidence: {(result.confidence * 100).toFixed(1)}%
                </p>
              </div>
            </div>

            <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
              <div>
                <h4 className="text-white font-medium mb-3 flex items-center gap-2">
                  <FileText className="w-4 h-4 text-blue-400" />
                  Analysis Details
                </h4>
                <div className="space-y-2 text-sm">
                  <div className="flex justify-between">
                    <span className="text-gray-400">Model:</span>
                    <span className="text-white">{result.model_name}</span>
                  </div>
                  <div className="flex justify-between">
                    <span className="text-gray-400">AI Probability:</span>
                    <span className="text-white">
                      {result.is_ai_generated ? `${(result.confidence * 100).toFixed(1)}%` : `${((1 - result.confidence) * 100).toFixed(1)}%`}
                    </span>
                  </div>
                  <div className="flex justify-between">
                    <span className="text-gray-400">Human Probability:</span>
                    <span className="text-white">
                      {result.is_ai_generated ? `${((1 - result.confidence) * 100).toFixed(1)}%` : `${(result.confidence * 100).toFixed(1)}%`}
                    </span>
                  </div>
                </div>
              </div>

              <div>
                <h4 className="text-white font-medium mb-3 flex items-center gap-2">
                  <Brain className="w-4 h-4 text-blue-400" />
                  Explanation
                </h4>
                <p className="text-gray-300 text-sm leading-relaxed">
                  {result.explanation}
                </p>
              </div>
            </div>

            <div className="mt-6 p-4 bg-blue-500/10 border border-blue-500/30 rounded-lg">
              <p className="text-blue-400 text-sm">
                ℹ️ This analysis uses transformer-based NLP models to detect patterns commonly found in AI-generated text. 
                Results should be used as guidance and not as definitive proof.
              </p>
            </div>
          </Card>
        )}
      </div>
    </div>
  );
};

export default TextAnalysis;

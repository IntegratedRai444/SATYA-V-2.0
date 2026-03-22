import { useState } from 'react';
import { motion } from 'framer-motion';
import { AIAnalysisContainer } from '@/components/ui/AIAnalysisContainer';
import { AIGradientBackground } from '@/components/ui/AIGradientBackground';
import { ErrorBoundary } from '@/components/ui/ErrorBoundary';

const EnhancedImageAnalysis = () => {
  const [analysisHistory, setAnalysisHistory] = useState<any[]>([]);

  const handleAnalysisComplete = (result: any) => {
    setAnalysisHistory(prev => [result, ...prev.slice(0, 4)]); // Keep last 5 results
  };

  return (
    <AIGradientBackground>
      {/* Header */}
      <motion.div
        initial={{ opacity: 0, y: -20 }}
        animate={{ opacity: 1, y: 0 }}
        className="text-center py-12 px-4"
      >
        <h1 className="text-5xl font-bold text-white mb-4 bg-gradient-to-r from-blue-400 to-purple-400 bg-clip-text text-transparent">
          AI Deepfake Detection
        </h1>
        <p className="text-xl text-slate-300 max-w-2xl mx-auto">
          Advanced AI-powered analysis to detect synthetic media and deepfakes with industry-leading accuracy
        </p>
      </motion.div>

      {/* Analysis Container */}
      <div className="px-4 pb-12">
        <ErrorBoundary>
          <AIAnalysisContainer
            onAnalysisComplete={handleAnalysisComplete}
            acceptTypes="image/*"
            maxFileSize={50 * 1024 * 1024} // 50MB
          />
        </ErrorBoundary>
      </div>

      {/* Recent Analysis History */}
      {analysisHistory.length > 0 && (
        <motion.div
          initial={{ opacity: 0, y: 20 }}
          animate={{ opacity: 1, y: 0 }}
          className="px-4 pb-12"
        >
          <div className="max-w-4xl mx-auto">
            <h2 className="text-2xl font-semibold text-white mb-6">Recent Analysis</h2>
            <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-4">
              {analysisHistory.map((item, index) => (
                <motion.div
                  key={index}
                  initial={{ opacity: 0, scale: 0.9 }}
                  animate={{ opacity: 1, scale: 1 }}
                  transition={{ delay: index * 0.1 }}
                  className="bg-gradient-to-br from-slate-800/50 to-slate-900/50 backdrop-blur-sm rounded-xl p-4 border border-slate-700/50"
                >
                  <div className="flex items-center justify-between mb-2">
                    <span className={`px-2 py-1 rounded-full text-xs font-medium ${
                      item.prediction === 'real' 
                        ? 'bg-green-500/20 text-green-400'
                        : item.prediction === 'fake'
                        ? 'bg-red-500/20 text-red-400'
                        : 'bg-yellow-500/20 text-yellow-400'
                    }`}>
                      {item.prediction === 'real' ? 'Authentic' : item.prediction === 'fake' ? 'AI Generated' : 'Uncertain'}
                    </span>
                    <span className="text-slate-400 text-xs">
                      {Math.round(item.confidence * 100)}%
                    </span>
                  </div>
                  <div className="text-sm text-slate-300">
                    {item.case_id}
                  </div>
                  <div className="text-xs text-slate-500 mt-1">
                    {new Date(item.analysis_date).toLocaleTimeString()}
                  </div>
                </motion.div>
              ))}
            </div>
          </div>
        </motion.div>
      )}
    </AIGradientBackground>
  );
};

export default EnhancedImageAnalysis;

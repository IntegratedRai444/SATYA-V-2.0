import { useState, useEffect } from 'react';
import { motion, AnimatePresence } from 'framer-motion';
import { 
  CheckCircle2, 
  AlertTriangle, 
  Shield, 
  Eye, 
  Brain,
  Clock,
  FileText,
  BarChart3,
  Zap
} from 'lucide-react';

interface AIResultDisplayProps {
  result: {
    status: string;
    prediction: 'real' | 'fake' | 'uncertain';
    confidence: number;
    model_used: string;
    verified: boolean;
    analysis_date?: string;
    case_id?: string;
    key_findings?: string[];
    detailed_analysis?: {
      ai_model_analysis?: {
        model_used: string;
        faces_detected?: number;
        confidence_threshold?: number;
        analysis_method?: string;
      };
      file_info?: {
        size?: string;
        type?: string;
        hash?: string;
      };
    };
    technical_details?: {
      processing_time_seconds?: number;
      model_used?: string;
      model_version?: string;
    };
  };
  fileName?: string;
  onReset?: () => void;
}

export const AIResultDisplay: React.FC<AIResultDisplayProps> = ({
  result,
  onReset
}) => {
  const [selectedTab, setSelectedTab] = useState<'overview' | 'details' | 'technical'>('overview');

  useEffect(() => {
    // Component mount logic can be added here if needed
  }, []);

  const getPredictionColor = () => {
    switch (result.prediction) {
      case 'real': return 'from-green-500 to-emerald-500';
      case 'fake': return 'from-red-500 to-orange-500';
      case 'uncertain': return 'from-yellow-500 to-amber-500';
      default: return 'from-slate-500 to-slate-600';
    }
  };

  const getPredictionText = () => {
    switch (result.prediction) {
      case 'real': return 'Authentic Content';
      case 'fake': return 'AI Generated / Manipulated';
      case 'uncertain': return 'Uncertain - Further Analysis Needed';
      default: return 'Analysis Complete';
    }
  };

  const tabs = [
    { id: 'overview', label: 'Overview', icon: Eye },
    { id: 'details', label: 'Analysis Details', icon: BarChart3 },
    { id: 'technical', label: 'Technical', icon: FileText }
  ] as const;

  return (
    <AnimatePresence>
      <motion.div
        initial={{ opacity: 0, scale: 0.9 }}
        animate={{ opacity: 1, scale: 1 }}
        exit={{ opacity: 0, scale: 0.9 }}
        className="w-full max-w-4xl mx-auto space-y-6"
      >
        {/* Main Result Card */}
        <motion.div
          initial={{ opacity: 0, y: 20 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ duration: 0.6 }}
          className="relative"
        >
          <div className="bg-gradient-to-br from-slate-900/90 to-slate-800/90 backdrop-blur-xl rounded-3xl border border-slate-700/50 shadow-2xl overflow-hidden">
            {/* Animated Background */}
            <div className={`absolute inset-0 bg-gradient-to-r ${getPredictionColor()}/10 animate-pulse`} />
            
            <div className="relative p-8">
              {/* Header */}
              <div className="text-center space-y-4">
                <motion.div
                  initial={{ scale: 0 }}
                  animate={{ scale: 1 }}
                  transition={{ type: "spring", stiffness: 200, damping: 20 }}
                  className={`inline-flex w-20 h-20 rounded-full bg-gradient-to-r ${getPredictionColor()} items-center justify-center`}
                >
                  {/* Fixed: Use the icon directly instead of creating component */}
                  {result.prediction === 'real' && <CheckCircle2 className="w-10 h-10 text-white" />}
                  {result.prediction === 'fake' && <AlertTriangle className="w-10 h-10 text-white" />}
                  {result.prediction === 'uncertain' && <Eye className="w-10 h-10 text-white" />}
                  {!['real', 'fake', 'uncertain'].includes(result.prediction) && <Brain className="w-10 h-10 text-white" />}
                </motion.div>
                
                <motion.div
                  initial={{ opacity: 0, y: 10 }}
                  animate={{ opacity: 1, y: 0 }}
                  transition={{ delay: 0.2 }}
                >
                  <h2 className="text-3xl font-bold text-white mb-2">
                    {getPredictionText()}
                  </h2>
                  <div className="flex items-center justify-center space-x-4 text-slate-300">
                    <div className="flex items-center space-x-2">
                      <Shield className="w-4 h-4" />
                      <span className="text-sm">Verified Analysis</span>
                    </div>
                    {result.verified && (
                      <div className="flex items-center space-x-1">
                        <CheckCircle2 className="w-4 h-4 text-green-400" />
                        <span className="text-sm text-green-400">Verified</span>
                      </div>
                    )}
                  </div>
                </motion.div>
              </div>

              {/* Confidence Score */}
              <motion.div
                initial={{ opacity: 0, scale: 0.8 }}
                animate={{ opacity: 1, scale: 1 }}
                transition={{ delay: 0.3 }}
                className="mt-8"
              >
                <div className="text-center space-y-3">
                  <h3 className="text-lg font-semibold text-white">Confidence Score</h3>
                  <div className="relative">
                    <div className="text-5xl font-bold text-white">
                      {Math.round(result.confidence * 100)}%
                    </div>
                    <motion.div
                      className="absolute inset-0 flex items-center justify-center"
                      initial={{ opacity: 0 }}
                      animate={{ opacity: [0, 1, 0] }}
                      transition={{ duration: 2, repeat: Infinity }}
                    >
                      <Zap className="w-8 h-8 text-yellow-400/50" />
                    </motion.div>
                  </div>
                  <div className="w-full h-4 bg-slate-700/50 rounded-full overflow-hidden">
                    <motion.div
                      className={`h-full bg-gradient-to-r ${getPredictionColor()} rounded-full`}
                      initial={{ width: "0%" }}
                      animate={{ width: `${result.confidence * 100}%` }}
                      transition={{ duration: 1.5, ease: "easeOut" }}
                    />
                  </div>
                </div>
              </motion.div>

              {/* Quick Stats */}
              <motion.div
                initial={{ opacity: 0, y: 20 }}
                animate={{ opacity: 1, y: 0 }}
                transition={{ delay: 0.4 }}
                className="grid grid-cols-1 md:grid-cols-3 gap-4 mt-8"
              >
                <div className="bg-slate-800/50 rounded-xl p-4 text-center">
                  <Brain className="w-6 h-6 text-blue-400 mx-auto mb-2" />
                  <div className="text-sm text-slate-400">Model Used</div>
                  <div className="text-sm font-medium text-white truncate">
                    {result.model_used}
                  </div>
                </div>
                <div className="bg-slate-800/50 rounded-xl p-4 text-center">
                  <Clock className="w-6 h-6 text-green-400 mx-auto mb-2" />
                  <div className="text-sm text-slate-400">Processing Time</div>
                  <div className="text-sm font-medium text-white">
                    {result.technical_details?.processing_time_seconds?.toFixed(2) || 'N/A'}s
                  </div>
                </div>
                <div className="bg-slate-800/50 rounded-xl p-4 text-center">
                  <FileText className="w-6 h-6 text-purple-400 mx-auto mb-2" />
                  <div className="text-sm text-slate-400">Case ID</div>
                  <div className="text-sm font-medium text-white">
                    {result.case_id || 'N/A'}
                  </div>
                </div>
              </motion.div>
            </div>
          </div>
        </motion.div>

        {/* Detailed Analysis Tabs */}
        <motion.div
          initial={{ opacity: 0, y: 20 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ delay: 0.5 }}
        >
          <div className="bg-gradient-to-br from-slate-900/90 to-slate-800/90 backdrop-blur-xl rounded-3xl border border-slate-700/50 shadow-2xl overflow-hidden">
            {/* Tab Navigation */}
            <div className="flex border-b border-slate-700/50">
              {tabs.map((tab) => {
                const Icon = tab.icon;
                return (
                  <button
                    key={tab.id}
                    onClick={() => setSelectedTab(tab.id)}
                    className={`flex-1 flex items-center justify-center space-x-2 px-4 py-3 text-sm font-medium transition-colors ${
                      selectedTab === tab.id
                        ? 'text-blue-400 border-b-2 border-blue-400 bg-slate-800/50'
                        : 'text-slate-400 hover:text-white hover:bg-slate-800/30'
                    }`}
                  >
                    <Icon className="w-4 h-4" />
                    <span>{tab.label}</span>
                  </button>
                );
              })}
            </div>

            {/* Tab Content */}
            <AnimatePresence mode="wait">
              <motion.div
                key={selectedTab}
                initial={{ opacity: 0, x: 20 }}
                animate={{ opacity: 1, x: 0 }}
                exit={{ opacity: 0, x: -20 }}
                className="p-6"
              >
                {selectedTab === 'overview' && (
                  <div className="space-y-4">
                    {result.key_findings && result.key_findings.length > 0 && (
                      <div>
                        <h4 className="text-lg font-semibold text-white mb-3">Key Findings</h4>
                        <div className="space-y-2">
                          {result.key_findings.map((finding, index) => (
                            <motion.div
                              key={index}
                              initial={{ opacity: 0, x: -20 }}
                              animate={{ opacity: 1, x: 0 }}
                              transition={{ delay: index * 0.1 }}
                              className="flex items-start space-x-3 bg-slate-800/50 rounded-lg p-3"
                            >
                              <CheckCircle2 className="w-5 h-5 text-green-400 mt-0.5 flex-shrink-0" />
                              <span className="text-slate-300 text-sm">{finding}</span>
                            </motion.div>
                          ))}
                        </div>
                      </div>
                    )}
                  </div>
                )}

                {selectedTab === 'details' && (
                  <div className="space-y-4">
                    {result.detailed_analysis?.ai_model_analysis && (
                      <div>
                        <h4 className="text-lg font-semibold text-white mb-3">AI Model Analysis</h4>
                        <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
                          <div className="bg-slate-800/50 rounded-lg p-3">
                            <div className="text-sm text-slate-400">Model</div>
                            <div className="text-white font-medium">
                              {result.detailed_analysis.ai_model_analysis.model_used}
                            </div>
                          </div>
                          <div className="bg-slate-800/50 rounded-lg p-3">
                            <div className="text-sm text-slate-400">Faces Detected</div>
                            <div className="text-white font-medium">
                              {result.detailed_analysis.ai_model_analysis.faces_detected || 'N/A'}
                            </div>
                          </div>
                          <div className="bg-slate-800/50 rounded-lg p-3">
                            <div className="text-sm text-slate-400">Confidence Threshold</div>
                            <div className="text-white font-medium">
                              {result.detailed_analysis.ai_model_analysis.confidence_threshold || 'N/A'}
                            </div>
                          </div>
                          <div className="bg-slate-800/50 rounded-lg p-3">
                            <div className="text-sm text-slate-400">Analysis Method</div>
                            <div className="text-white font-medium">
                              {result.detailed_analysis.ai_model_analysis.analysis_method || 'N/A'}
                            </div>
                          </div>
                        </div>
                      </div>
                    )}
                  </div>
                )}

                {selectedTab === 'technical' && (
                  <div className="space-y-4">
                    <div>
                      <h4 className="text-lg font-semibold text-white mb-3">Technical Details</h4>
                      <div className="space-y-3">
                        <div className="bg-slate-800/50 rounded-lg p-3">
                          <div className="text-sm text-slate-400">Processing Time</div>
                          <div className="text-white font-medium">
                            {result.technical_details?.processing_time_seconds?.toFixed(2) || 'N/A'} seconds
                          </div>
                        </div>
                        <div className="bg-slate-800/50 rounded-lg p-3">
                          <div className="text-sm text-slate-400">Model Version</div>
                          <div className="text-white font-medium">
                            {result.technical_details?.model_version || 'N/A'}
                          </div>
                        </div>
                        <div className="bg-slate-800/50 rounded-lg p-3">
                          <div className="text-sm text-slate-400">Analysis Date</div>
                          <div className="text-white font-medium">
                            {result.analysis_date ? new Date(result.analysis_date).toLocaleString() : 'N/A'}
                          </div>
                        </div>
                        {result.detailed_analysis?.file_info && (
                          <div className="bg-slate-800/50 rounded-lg p-3">
                            <div className="text-sm text-slate-400">File Hash</div>
                            <div className="text-white font-mono text-xs break-all">
                              {result.detailed_analysis.file_info.hash}
                            </div>
                          </div>
                        )}
                      </div>
                    </div>
                  </div>
                )}
              </motion.div>
            </AnimatePresence>
          </div>
        </motion.div>

        {/* Action Button */}
        <motion.div
          initial={{ opacity: 0 }}
          animate={{ opacity: 1 }}
          transition={{ delay: 0.6 }}
          className="text-center"
        >
          <button
            onClick={onReset}
            className="px-8 py-3 bg-gradient-to-r from-blue-500 to-purple-500 text-white font-medium rounded-xl hover:from-blue-600 hover:to-purple-600 transition-all transform hover:scale-105"
          >
            Analyze Another File
          </button>
        </motion.div>
      </motion.div>
    </AnimatePresence>
  );
};

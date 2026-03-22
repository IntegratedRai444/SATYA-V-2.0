import React, { useState, useEffect, useCallback } from 'react';
import { motion, AnimatePresence } from 'framer-motion';
import { 
  Brain, 
  Scan, 
  Network, 
  Scale3d,
  CheckCircle2,
  Loader2,
  Zap,
  Activity
} from 'lucide-react';

interface AnalysisStage {
  id: string;
  title: string;
  description: string;
  icon: React.ComponentType<{ className?: string }>;
  duration: number; // in milliseconds
  progressWeight: number; // how much this stage contributes to total progress
}

interface AIAnalysisLoaderProps {
  isActive: boolean;
  onComplete?: () => void;
  error?: string | null;
  fileName?: string;
}

const ANALYSIS_STAGES: AnalysisStage[] = [
  {
    id: 'uploading',
    title: 'Uploading',
    description: 'Securing your file...',
    icon: Loader2,
    duration: 800,
    progressWeight: 10
  },
  {
    id: 'scanning',
    title: 'Content Detection',
    description: 'Scanning for faces and patterns...',
    icon: Scan,
    duration: 1200,
    progressWeight: 15
  },
  {
    id: 'analyzing',
    title: 'AI Analysis',
    description: 'Running deepfake detection models...',
    icon: Brain,
    duration: 2500,
    progressWeight: 35
  },
  {
    id: 'processing',
    title: 'Pattern Analysis',
    description: 'Analyzing synthetic artifacts...',
    icon: Network,
    duration: 2000,
    progressWeight: 20
  },
  {
    id: 'calculating',
    title: 'Confidence Scoring',
    description: 'Calculating confidence levels...',
    icon: Scale3d,
    duration: 1500,
    progressWeight: 15
  },
  {
    id: 'finalizing',
    title: 'Finalizing',
    description: 'Preparing your results...',
    icon: CheckCircle2,
    duration: 1000,
    progressWeight: 5
  }
];

const LIVE_MESSAGES = {
  scanning: [
    "Detecting facial features...",
    "Analyzing image composition...",
    "Scanning for digital artifacts...",
    "Identifying key regions of interest..."
  ],
  analyzing: [
    "Running neural network inference...",
    "Processing through deepfake models...",
    "Analyzing pixel-level patterns...",
    "Cross-referencing with known signatures..."
  ],
  processing: [
    "Examining compression artifacts...",
    "Analyzing temporal consistency...",
    "Checking for synthetic patterns...",
    "Validating model predictions..."
  ],
  calculating: [
    "Computing confidence scores...",
    "Weighting model predictions...",
    "Finalizing analysis results...",
    "Preparing comprehensive report..."
  ]
};

export const AIAnalysisLoader: React.FC<AIAnalysisLoaderProps> = ({
  isActive,
  onComplete,
  error,
  fileName
}) => {
  const [currentStageIndex, setCurrentStageIndex] = useState(0);
  const [progress, setProgress] = useState(0);
  const [liveMessage, setLiveMessage] = useState('');
  const [isComplete, setIsComplete] = useState(false);
  const [showResult, setShowResult] = useState(false);

  const currentStage = ANALYSIS_STAGES[currentStageIndex];
  const totalProgressWeight = ANALYSIS_STAGES.reduce((sum, stage) => sum + stage.progressWeight, 0);
  const accumulatedProgress = ANALYSIS_STAGES.slice(0, currentStageIndex).reduce((sum, stage) => sum + stage.progressWeight, 0);

  // Calculate progress based on current stage and its progress within that stage
  const calculateProgress = useCallback(() => {
    const stageProgress = (progress / 100) * currentStage.progressWeight;
    const totalProgress = ((accumulatedProgress + stageProgress) / totalProgressWeight) * 100;
    return Math.min(totalProgress, 95); // Cap at 95% until actually complete
  }, [currentStageIndex, progress, accumulatedProgress, currentStage.progressWeight, totalProgressWeight]);

  // Update live messages
  useEffect(() => {
    if (currentStage.id && LIVE_MESSAGES[currentStage.id as keyof typeof LIVE_MESSAGES]) {
      const messages = LIVE_MESSAGES[currentStage.id as keyof typeof LIVE_MESSAGES];
      const randomMessage = messages[Math.floor(Math.random() * messages.length)];
      setLiveMessage(randomMessage);
    }
  }, [currentStage.id]);

  // Stage progression logic
  useEffect(() => {
    if (!isActive || isComplete || error) return;

    const stageTimer = setTimeout(() => {
      if (currentStageIndex < ANALYSIS_STAGES.length - 1) {
        setCurrentStageIndex(prev => prev + 1);
        setProgress(0);
      } else {
        // All stages completed, wait for actual result
        setIsComplete(true);
      }
    }, currentStage.duration);

    return () => clearTimeout(stageTimer);
  }, [currentStageIndex, currentStage.duration, isActive, isComplete, error]);

  // Progress animation within current stage
  useEffect(() => {
    if (!isActive || isComplete || error) return;

    const progressTimer = setTimeout(() => {
      setProgress(100);
    }, 100); // Quick progress to 100% within stage

    return () => clearTimeout(progressTimer);
  }, [currentStageIndex, isActive, isComplete, error]);

  // Handle actual completion
  useEffect(() => {
    if (isComplete && onComplete) {
      const completeTimer = setTimeout(() => {
        setShowResult(true);
        onComplete();
      }, 500);
      return () => clearTimeout(completeTimer);
    }
  }, [isComplete, onComplete]);

  // Handle error state
  useEffect(() => {
    if (error) {
      setIsComplete(true);
      setShowResult(false);
    }
  }, [error]);

  if (!isActive) return null;

  const displayProgress = calculateProgress();

  return (
    <AnimatePresence mode="wait">
      {!showResult && (
        <motion.div
          initial={{ opacity: 0, scale: 0.95 }}
          animate={{ opacity: 1, scale: 1 }}
          exit={{ opacity: 0, scale: 0.95 }}
          className="w-full max-w-2xl mx-auto"
        >
          {/* Main Loading Card */}
          <div className="relative bg-gradient-to-br from-slate-900/90 to-slate-800/90 backdrop-blur-xl rounded-3xl border border-slate-700/50 shadow-2xl overflow-hidden">
            {/* Animated Background Gradient */}
            <div className="absolute inset-0 bg-gradient-to-r from-blue-500/10 via-purple-500/10 to-pink-500/10 animate-pulse" />
            
            {/* Content */}
            <div className="relative p-8 space-y-6">
              {/* Header */}
              <div className="text-center space-y-2">
                <motion.div
                  animate={{ rotate: 360 }}
                  transition={{ duration: 2, repeat: Infinity, ease: "linear" }}
                  className="inline-flex"
                >
                  <Brain className="w-12 h-12 text-blue-400" />
                </motion.div>
                <h3 className="text-2xl font-bold text-white">AI Analysis in Progress</h3>
                {fileName && (
                  <p className="text-slate-400 text-sm">Analyzing: {fileName}</p>
                )}
              </div>

              {/* Current Stage */}
              <AnimatePresence mode="wait">
                <motion.div
                  key={currentStage.id}
                  initial={{ opacity: 0, y: 20 }}
                  animate={{ opacity: 1, y: 0 }}
                  exit={{ opacity: 0, y: -20 }}
                  className="text-center space-y-3"
                >
                  <div className="flex items-center justify-center space-x-3">
                    <currentStage.icon className="w-6 h-6 text-blue-400 animate-pulse" />
                    <h4 className="text-xl font-semibold text-white">{currentStage.title}</h4>
                  </div>
                  <p className="text-slate-300">{liveMessage || currentStage.description}</p>
                </motion.div>
              </AnimatePresence>

              {/* Progress Bar */}
              <div className="space-y-3">
                <div className="flex justify-between text-sm text-slate-400">
                  <span>Analysis Progress</span>
                  <span>{Math.round(displayProgress)}%</span>
                </div>
                <div className="relative h-3 bg-slate-700/50 rounded-full overflow-hidden">
                  <motion.div
                    className="absolute inset-y-0 left-0 bg-gradient-to-r from-blue-500 to-purple-500 rounded-full"
                    initial={{ width: "0%" }}
                    animate={{ width: `${displayProgress}%` }}
                    transition={{ duration: 0.5, ease: "easeOut" }}
                  />
                  <div className="absolute inset-0 bg-gradient-to-r from-transparent via-white/20 to-transparent animate-pulse" />
                </div>
              </div>

              {/* Stage Indicators */}
              <div className="flex justify-between items-center pt-4">
                {ANALYSIS_STAGES.map((stage, index) => (
                  <div key={stage.id} className="flex flex-col items-center space-y-1">
                    <motion.div
                      className={`w-3 h-3 rounded-full border-2 ${
                        index < currentStageIndex
                          ? 'bg-blue-500 border-blue-500'
                          : index === currentStageIndex
                          ? 'bg-blue-400 border-blue-400 animate-pulse'
                          : 'bg-slate-700 border-slate-600'
                      }`}
                      animate={
                        index === currentStageIndex
                          ? { scale: [1, 1.2, 1] }
                          : {}
                      }
                      transition={{ duration: 1, repeat: Infinity }}
                    />
                    <span className="text-xs text-slate-500 hidden md:block">
                      {stage.title}
                    </span>
                  </div>
                ))}
              </div>

              {/* AI Brains Animation */}
              <div className="flex justify-center space-x-2 pt-4">
                {[Brain, Scan, Network, Activity].map((Icon, index) => (
                  <motion.div
                    key={index}
                    animate={{
                      y: [0, -10, 0],
                      opacity: [0.3, 1, 0.3]
                    }}
                    transition={{
                      duration: 2,
                      repeat: Infinity,
                      delay: index * 0.2,
                      ease: "easeInOut"
                    }}
                  >
                    <Icon className="w-4 h-4 text-blue-400/50" />
                  </motion.div>
                ))}
              </div>
            </div>

            {/* Error State */}
            {error && (
              <motion.div
                initial={{ opacity: 0 }}
                animate={{ opacity: 1 }}
                className="absolute inset-0 bg-red-900/90 backdrop-blur-xl flex items-center justify-center"
              >
                <div className="text-center space-y-3 p-8">
                  <div className="w-16 h-16 bg-red-500/20 rounded-full flex items-center justify-center mx-auto">
                    <Zap className="w-8 h-8 text-red-400" />
                  </div>
                  <h4 className="text-xl font-semibold text-white">Analysis Failed</h4>
                  <p className="text-slate-300">{error}</p>
                </div>
              </motion.div>
            )}
          </div>
        </motion.div>
      )}
    </AnimatePresence>
  );
};

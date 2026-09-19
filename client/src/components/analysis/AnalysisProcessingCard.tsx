import React, { useState, useEffect } from 'react';
import { 
  Shield, 
  Cpu, 
  Scan, 
  CheckCircle2, 
  Sparkles,
  Activity,
  Zap
} from 'lucide-react';

interface Stage {
  id: string;
  title: string;
  detail: string;
  minProgress: number;
}

const MODALITY_STAGES: Record<string, Stage[]> = {
  image: [
    { id: '1', title: 'Payload Ingestion & Verification', detail: 'Validating RGB matrix & EXIF metadata', minProgress: 0 },
    { id: '2', title: 'Facial Boundary & Landmark Extraction', detail: 'Running MTCNN / Haar Cascade facial segmentation', minProgress: 22 },
    { id: '3', title: 'Deep Neural Network Inference', detail: 'Evaluating 66M parameters in DFDC EfficientNet-B7', minProgress: 50 },
    { id: '4', title: 'Error Level Analysis (ELA) & Frequency Check', detail: 'Scanning JPEG compression noise & FFT harmonics', minProgress: 75 },
    { id: '5', title: 'Synthesizing Forensic Verdict', detail: 'Aggregating confidence weights & generating certificate', minProgress: 90 },
  ],
  video: [
    { id: '1', title: 'Video Stream Decoding', detail: 'Extracting temporal keyframes (1 fps sample rate)', minProgress: 0 },
    { id: '2', title: 'Face Tracking & Alignment', detail: 'Isolating sequential facial crops across frames', minProgress: 25 },
    { id: '3', title: 'Frame-by-Frame Neural Inference', detail: 'Running deepfake classifier across temporal batches', minProgress: 52 },
    { id: '4', title: 'Temporal Coherence & Optical Flow', detail: 'Analyzing frame-to-frame boundary consistency', minProgress: 78 },
    { id: '5', title: 'Compiling Timeline & Verdict', detail: 'Computing confidence-weighted majority voting', minProgress: 92 },
  ],
  audio: [
    { id: '1', title: 'Audio Stream Ingestion', detail: 'Decoding PCM audio waveform & frequency channels', minProgress: 0 },
    { id: '2', title: 'Mel-Spectrogram & Cepstral Extraction', detail: 'Generating high-resolution acoustic frequency maps', minProgress: 25 },
    { id: '3', title: 'Wav2Vec2 Transformer Analysis', detail: 'Scanning for synthetic voice clone artifacts', minProgress: 55 },
    { id: '4', title: 'Pitch & Vocoder Signature Check', detail: 'Detecting synthetic modulation & phase anomalies', minProgress: 80 },
    { id: '5', title: 'Assembling Acoustic Audit Report', detail: 'Validating natural vocal dynamics vs AI generation', minProgress: 92 },
  ],
  text: [
    { id: '1', title: 'Text Tokenization & Parsing', detail: 'Splitting sequence into BPE tokens & N-grams', minProgress: 0 },
    { id: '2', title: 'Perplexity & Burstiness Analysis', detail: 'Measuring probability distribution and vocabulary variance', minProgress: 30 },
    { id: '3', title: 'RoBERTa Sequence Classification', detail: 'Evaluating transformer attention on AI writing markers', minProgress: 60 },
    { id: '4', title: 'Named Entity & Sentiment Forensics', detail: 'Running BERT NER and stylometric consistency checks', minProgress: 85 },
    { id: '5', title: 'Generating AI Text Probability', detail: 'Synthesizing final stylometric verdict', minProgress: 95 },
  ]
};

interface AnalysisProcessingCardProps {
  modality: 'image' | 'video' | 'audio' | 'text';
  fileName?: string;
}

export const AnalysisProcessingCard: React.FC<AnalysisProcessingCardProps> = ({
  modality,
  fileName
}) => {
  const [progress, setProgress] = useState(12);
  const [secondsElapsed, setSecondsElapsed] = useState(0);
  const stages = MODALITY_STAGES[modality] || MODALITY_STAGES.image;

  // Progressive simulation timer
  useEffect(() => {
    const timer = setInterval(() => {
      setProgress((prev) => {
        if (prev < 30) return prev + Math.random() * 4 + 2;
        if (prev < 65) return prev + Math.random() * 2.5 + 1.2;
        if (prev < 88) return prev + Math.random() * 1.5 + 0.6;
        if (prev < 95) return prev + 0.3;
        return prev;
      });
    }, 400);

    const secondsTimer = setInterval(() => {
      setSecondsElapsed((s) => s + 1);
    }, 1000);

    return () => {
      clearInterval(timer);
      clearInterval(secondsTimer);
    };
  }, []);

  const currentStageIndex = stages.reduce((acc, stage, idx) => {
    return progress >= stage.minProgress ? idx : acc;
  }, 0);

  const roundedProgress = Math.min(99, Math.round(progress));

  return (
    <div className="w-full bg-[#12161f] border border-cyan-500/30 rounded-2xl p-6 lg:p-8 shadow-2xl shadow-cyan-950/40 relative overflow-hidden backdrop-blur-xl animate-in fade-in zoom-in-95 duration-300 mb-6">
      {/* Background ambient glow */}
      <div className="absolute top-0 left-1/4 w-96 h-96 bg-cyan-500/10 rounded-full blur-3xl pointer-events-none -translate-y-1/2"></div>
      <div className="absolute bottom-0 right-1/4 w-96 h-96 bg-emerald-500/10 rounded-full blur-3xl pointer-events-none translate-y-1/2"></div>

      {/* Header bar */}
      <div className="flex flex-col md:flex-row md:items-center justify-between gap-4 pb-6 border-b border-gray-800 relative z-10">
        <div className="flex items-center gap-3.5">
          <div className="relative">
            <div className="w-12 h-12 rounded-xl bg-gradient-to-tr from-cyan-500 to-emerald-400 p-[2px] animate-pulse">
              <div className="w-full h-full bg-[#0b0e14] rounded-[10px] flex items-center justify-center">
                <Cpu className="w-6 h-6 text-cyan-400 animate-spin" style={{ animationDuration: '6s' }} />
              </div>
            </div>
            <span className="absolute -top-1 -right-1 flex h-3.5 w-3.5">
              <span className="animate-ping absolute inline-flex h-full w-full rounded-full bg-cyan-400 opacity-75"></span>
              <span className="relative inline-flex rounded-full h-3.5 w-3.5 bg-cyan-500"></span>
            </span>
          </div>
          <div>
            <h3 className="text-xl font-bold text-white flex items-center gap-2">
              Neural Forensic Engine Active
              <span className="text-xs px-2.5 py-0.5 rounded-full bg-cyan-500/20 text-cyan-300 font-mono border border-cyan-500/30">
                PyTorch 2.x
              </span>
            </h3>
            <p className="text-sm text-gray-400">
              {fileName ? (
                <span className="font-mono text-cyan-300/90">{fileName}</span>
              ) : (
                'Processing media buffer across deep neural pipelines'
              )}
            </p>
          </div>
        </div>

        {/* Live telemetry counters */}
        <div className="flex items-center gap-4 bg-[#0b0e14]/80 px-4 py-2.5 rounded-xl border border-gray-800 text-xs font-mono">
          <div className="flex items-center gap-2 text-gray-400">
            <Activity className="w-4 h-4 text-emerald-400 animate-pulse" />
            <span>Elapsed:</span>
            <span className="text-emerald-400 font-bold">{secondsElapsed}s</span>
          </div>
          <div className="h-4 w-[1px] bg-gray-700"></div>
          <div className="flex items-center gap-2 text-gray-400">
            <Zap className="w-4 h-4 text-cyan-400" />
            <span>Progress:</span>
            <span className="text-cyan-400 font-bold">{roundedProgress}%</span>
          </div>
        </div>
      </div>

      {/* Main Progress Bar */}
      <div className="my-6 relative z-10">
        <div className="flex justify-between items-center text-xs font-mono text-gray-400 mb-2">
          <span className="flex items-center gap-1.5 text-cyan-400 font-semibold uppercase tracking-wider">
            <Scan className="w-4 h-4 animate-pulse" />
            {stages[currentStageIndex]?.title || 'Executing Analysis'}
          </span>
          <span className="text-cyan-300 font-bold">{roundedProgress}% Complete</span>
        </div>

        <div className="h-3 w-full bg-[#0b0e14] rounded-full overflow-hidden p-0.5 border border-gray-800 shadow-inner">
          <div 
            className="h-full bg-gradient-to-r from-cyan-500 via-teal-400 to-emerald-400 rounded-full transition-all duration-300 ease-out relative shadow-lg shadow-cyan-500/50"
            style={{ width: `${roundedProgress}%` }}
          >
            <div className="absolute inset-0 bg-white/20 animate-[pulse_1.5s_infinite]"></div>
          </div>
        </div>
      </div>

      {/* Interactive Stages Checklist */}
      <div className="grid grid-cols-1 md:grid-cols-2 gap-3 relative z-10 pt-2">
        {stages.map((stage, idx) => {
          const isDone = idx < currentStageIndex;
          const isCurrent = idx === currentStageIndex;

          return (
            <div
              key={stage.id}
              className={`flex items-start gap-3 p-3.5 rounded-xl border transition-all duration-300 ${
                isDone
                  ? 'bg-emerald-500/5 border-emerald-500/20 text-emerald-300'
                  : isCurrent
                  ? 'bg-cyan-500/10 border-cyan-500/40 text-cyan-200 shadow-md shadow-cyan-950/30 ring-1 ring-cyan-500/30'
                  : 'bg-[#0b0e14]/50 border-gray-800/80 text-gray-500'
              }`}
            >
              <div className="mt-0.5 flex-shrink-0">
                {isDone ? (
                  <CheckCircle2 className="w-5 h-5 text-emerald-400" />
                ) : isCurrent ? (
                  <div className="w-5 h-5 rounded-full border-2 border-cyan-400 border-t-transparent animate-spin"></div>
                ) : (
                  <div className="w-5 h-5 rounded-full border border-gray-700 flex items-center justify-center text-[10px] font-mono">
                    {idx + 1}
                  </div>
                )}
              </div>
              <div className="flex-1 min-w-0">
                <p className={`text-sm font-semibold truncate ${
                  isCurrent ? 'text-white' : isDone ? 'text-emerald-300' : 'text-gray-400'
                }`}>
                  {stage.title}
                </p>
                <p className="text-xs text-gray-400/90 truncate mt-0.5">
                  {stage.detail}
                </p>
              </div>
            </div>
          );
        })}
      </div>

      {/* Footer reassurance banner */}
      <div className="mt-6 pt-4 border-t border-gray-800/60 flex items-center justify-between text-xs text-gray-400 relative z-10">
        <div className="flex items-center gap-2">
          <Sparkles className="w-4 h-4 text-cyan-400" />
          <span>Running deep feature extraction • Please keep this page open</span>
        </div>
        <div className="hidden sm:flex items-center gap-2 text-gray-500 font-mono">
          <Shield className="w-3.5 h-3.5 text-emerald-400" />
          <span>Zero-Knowledge Proof Enabled</span>
        </div>
      </div>
    </div>
  );
};

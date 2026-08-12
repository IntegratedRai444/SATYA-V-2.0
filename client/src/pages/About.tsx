import { Shield, Zap, Globe, Lock } from 'lucide-react';

export default function About() {
  return (
    <div className="min-h-screen bg-gradient-to-br from-slate-900 via-blue-900 to-slate-900 p-8">
      <div className="max-w-4xl mx-auto">
        <div className="text-center mb-12">
          <h1 className="text-4xl font-bold text-white mb-4">About SATYA AI</h1>
          <p className="text-xl text-gray-300">
            Advanced deepfake detection platform powered by cutting-edge AI
          </p>
        </div>

        <div className="grid md:grid-cols-2 gap-6 mb-12">
          <div className="bg-slate-800/50 border border-slate-700 rounded-xl p-6">
            <Shield className="w-10 h-10 text-blue-400 mb-4" />
            <h3 className="text-lg font-semibold text-white mb-2">Deepfake Detection</h3>
            <p className="text-gray-400 text-sm">
              State-of-the-art ML models detect manipulated images, videos, audio, and text with high accuracy.
            </p>
          </div>

          <div className="bg-slate-800/50 border border-slate-700 rounded-xl p-6">
            <Zap className="w-10 h-10 text-blue-400 mb-4" />
            <h3 className="text-lg font-semibold text-white mb-2">Real-time Analysis</h3>
            <p className="text-gray-400 text-sm">
              Get instant results with our optimized inference pipeline. Upload media and receive detailed forensic analysis.
            </p>
          </div>

          <div className="bg-slate-800/50 border border-slate-700 rounded-xl p-6">
            <Globe className="w-10 h-10 text-blue-400 mb-4" />
            <h3 className="text-lg font-semibold text-white mb-2">Multi-Modal Support</h3>
            <p className="text-gray-400 text-sm">
              Analyze images, videos, audio files, and text content. Our multimodal fusion engine combines signals for maximum accuracy.
            </p>
          </div>

          <div className="bg-slate-800/50 border border-slate-700 rounded-xl p-6">
            <Lock className="w-10 h-10 text-blue-400 mb-4" />
            <h3 className="text-lg font-semibold text-white mb-2">Privacy First</h3>
            <p className="text-gray-400 text-sm">
              Your data is encrypted in transit and at rest. We never store your uploaded media longer than necessary for analysis.
            </p>
          </div>
        </div>

        <div className="bg-slate-800/30 border border-slate-700 rounded-xl p-8 text-center">
          <h2 className="text-2xl font-bold text-white mb-4">SATYA AI v2.0</h2>
          <p className="text-gray-400 mb-2">
            Built with React, TypeScript, Node.js, Python, FastAPI, PyTorch, and Supabase.
          </p>
          <p className="text-gray-500 text-sm">
            Open source under the MIT License.
          </p>
        </div>
      </div>
    </div>
  );
}

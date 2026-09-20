import React, { useState } from 'react';
import { useLocation } from 'react-router-dom';
import ChatInterface from '@/components/chat/ChatInterface';
import { Shield, Sparkles } from 'lucide-react';

const AIAssistant: React.FC = () => {
  const location = useLocation();
  
  // Dynamic prompt from navigation state
  const quickPrompt = (location.state as { quickPrompt?: string } | null)?.quickPrompt || null;
  const [initialPrompt, setInitialPrompt] = useState<string | null>(quickPrompt);

  // Sync if location state changes
  React.useEffect(() => {
    if (quickPrompt) {
      setInitialPrompt(quickPrompt);
    }
  }, [quickPrompt]);

  return (
    <div className="flex flex-col h-full bg-[#0a0a0a]">
      {/* Header */}
      <div className="bg-[#161B22] border-b border-white/10 px-6 py-4">
        <div className="flex items-center justify-between">
          <div className="flex items-center gap-3.5">
            <div className="relative">
              <div className="w-10 h-10 rounded-xl bg-[#00BFFF]/15 border border-[#00BFFF]/30 flex items-center justify-center text-[#00BFFF] shadow-md shadow-cyan-500/10">
                <Shield className="w-5 h-5" strokeWidth={2.2} />
              </div>
              <div className="absolute -top-0.5 -right-0.5 w-3 h-3 bg-[#00BFFF] rounded-full border-2 border-[#161B22] animate-pulse"></div>
            </div>
            <div>
              <h1 className="text-lg font-bold text-white flex items-center gap-2">
                Satya Sentinel
                <span className="text-[11px] font-medium text-[#00BFFF] bg-[#00BFFF]/10 border border-[#00BFFF]/20 px-2 py-0.5 rounded-full">
                  Forensic Copilot
                </span>
              </h1>
              <p className="text-xs text-gray-400">
                Synthetic media detection guidance and forensic anomaly explanation
              </p>
            </div>
          </div>
          <div className="hidden sm:flex items-center gap-2 text-xs text-gray-400 bg-white/5 border border-white/10 px-3 py-1.5 rounded-lg">
            <Sparkles className="w-3.5 h-3.5 text-[#00BFFF]" />
            <span>Multi-modal Forensic Assistant</span>
          </div>
        </div>
      </div>

      {/* Chat Interface */}
      <div className="flex-1 overflow-hidden">
        <ChatInterface initialPrompt={initialPrompt} />
      </div>
    </div>
  );
};

export default AIAssistant;

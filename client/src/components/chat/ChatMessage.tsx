import React from 'react';
import { User, Shield, Loader, AlertCircle, Check } from 'lucide-react';

export type MessageStatus = 'sending' | 'sent' | 'error';

export interface ChatMessageProps {
  content: string;
  isUser: boolean;
  timestamp?: Date;
  status?: MessageStatus;
  error?: string;
  className?: string;
}

const statusIcons = {
  sending: <Loader className="w-3 h-3 animate-spin text-[#00BFFF]" />,
  sent: <Check className="w-3 h-3 text-[#00BFFF]" />,
  error: <AlertCircle className="w-3 h-3 text-red-400" />,
};

// Formatter to render structured markdown, bullet points, headers, and bold text
const renderFormattedText = (rawContent: string) => {
  if (!rawContent) return null;

  // Split lines
  const lines = rawContent.split('\n');

  return lines.map((line, lineIdx) => {
    const trimmed = line.trim();

    if (!trimmed) {
      return <div key={lineIdx} className="h-2" />;
    }

    // Bullet point line (starts with • or - or *)
    const isBullet = trimmed.startsWith('•') || trimmed.startsWith('- ') || trimmed.startsWith('* ');
    const bulletText = isBullet ? trimmed.replace(/^[•\-*]\s*/, '') : trimmed;

    // Check if line is a header (starts with **Title** or has emoji)
    const isMainTitle = trimmed.startsWith('**') && (trimmed.includes('Assessment') || trimmed.includes('Insights') || trimmed.includes('Analysis'));

    // Inline formatting helper for bold (**text**) and italic (*text*)
    const formatInline = (text: string) => {
      // Split by **bold**
      const parts = text.split(/(\*\*[^*]+\*\*|\*[^*]+\*)/g);
      return parts.map((part, pIdx) => {
        if (part.startsWith('**') && part.endsWith('**')) {
          const inner = part.slice(2, -2);
          return (
            <strong key={pIdx} className="font-semibold text-white">
              {inner}
            </strong>
          );
        }
        if (part.startsWith('*') && part.endsWith('*')) {
          const inner = part.slice(1, -1);
          return (
            <em key={pIdx} className="text-gray-300 italic">
              {inner}
            </em>
          );
        }
        return <span key={pIdx}>{part}</span>;
      });
    };

    if (isBullet) {
      return (
        <div key={lineIdx} className="flex items-start gap-2.5 my-1.5 pl-1">
          <span className="w-1.5 h-1.5 rounded-full bg-[#00BFFF] mt-2 shrink-0 shadow-sm shadow-cyan-500/50" />
          <div className="text-[13.5px] leading-relaxed text-gray-200">
            {formatInline(bulletText)}
          </div>
        </div>
      );
    }

    if (isMainTitle) {
      return (
        <div key={lineIdx} className="pb-1 mb-2 border-b border-white/10">
          <h4 className="text-[14.5px] font-bold text-[#00BFFF] tracking-wide flex items-center gap-1.5">
            {formatInline(trimmed)}
          </h4>
        </div>
      );
    }

    // Section numbering header like "1) Quick Summary:" or "2) Key Signals:"
    const isSectionHeader = /^\*\*\d+\)[^*]+\*\*/.test(trimmed);
    if (isSectionHeader) {
      return (
        <div key={lineIdx} className="mt-3 mb-1 text-[13.5px] font-semibold text-white">
          {formatInline(trimmed)}
        </div>
      );
    }

    return (
      <p key={lineIdx} className="text-[13.5px] leading-relaxed text-gray-200 my-1">
        {formatInline(trimmed)}
      </p>
    );
  });
};

const ChatMessage: React.FC<ChatMessageProps> = ({
  content,
  isUser,
  timestamp = new Date(),
  status,
  error,
  className = '',
}) => {
  const statusIcon = status ? statusIcons[status] : null;

  return (
    <div 
      className={`flex ${isUser ? 'justify-end' : 'justify-start'} my-3.5 px-1 ${className}`}
      data-is-user={isUser}
      data-status={status}
    >
      <div className={`flex max-w-[90%] sm:max-w-[82%] items-start gap-3 ${isUser ? 'flex-row-reverse' : 'flex-row'}`}>
        {/* Avatar */}
        <div 
          className={`w-8 h-8 rounded-full flex items-center justify-center shrink-0 mt-0.5 shadow-md ${
            isUser 
              ? 'bg-[#00BFFF]/20 border border-[#00BFFF]/40 text-[#00BFFF]' 
              : 'bg-[#1C2128] border border-[#00BFFF]/40 text-[#00BFFF] shadow-cyan-500/10'
          }`}
        >
          {isUser ? (
            <User className="w-4 h-4" />
          ) : (
            <Shield className="w-4 h-4" />
          )}
        </div>
        
        {/* Message Bubble Container */}
        <div className="flex flex-col min-w-0">
          <div 
            className={`px-4 py-3 rounded-2xl shadow-md transition-all ${
              isUser 
                ? 'bg-[#00BFFF]/15 border border-[#00BFFF]/30 text-white rounded-tr-xs' 
                : 'bg-[#161B22] border border-white/10 text-gray-100 rounded-tl-xs'
            }`}
          >
            {isUser ? (
              <p className="text-[14px] leading-relaxed text-white whitespace-pre-wrap font-normal">
                {content}
              </p>
            ) : (
              <div className="space-y-0.5 font-normal">
                {renderFormattedText(content)}
              </div>
            )}
          </div>

          {/* Timestamp & Status Metadata */}
          <div className={`flex items-center gap-1.5 mt-1 px-1.5 ${isUser ? 'justify-end' : 'justify-start'}`}>
            <span className="text-[11px] text-gray-400 font-medium">
              {timestamp instanceof Date 
                ? timestamp.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' }) 
                : new Date(timestamp).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' })}
            </span>
            {statusIcon && (
              <span className="inline-flex items-center">
                {statusIcon}
              </span>
            )}
          </div>

          {error && (
            <p className="text-[11px] text-red-400 mt-1 px-1.5 flex items-center gap-1">
              <AlertCircle className="w-3 h-3 shrink-0" />
              {error}
            </p>
          )}
        </div>
      </div>
    </div>
  );
};

export default ChatMessage;

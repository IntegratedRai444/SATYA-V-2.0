import React, { useState, useRef, useEffect } from 'react';
import { Shield, X, Minimize2, Maximize2, Send, Loader, Sparkles } from 'lucide-react';
import { useToast } from '@/components/ui/use-toast';
import ChatMessage, { MessageStatus } from './ChatMessage';
import WelcomeMessage from './WelcomeMessage';
import { sendMessage, getChatHistory, getConversation, Message as MessageType } from '@/services/chatService';
import { v4 as uuidv4 } from 'uuid';

interface Message extends MessageType {
  status?: MessageStatus;
  error?: string;
}

interface ChatOverlayProps {
  isOpen: boolean;
  onClose: () => void;
  initialPrompt?: string | null;
}

const ChatOverlay: React.FC<ChatOverlayProps> = ({ isOpen, onClose, initialPrompt }) => {
  const [messages, setMessages] = useState<Message[]>([]);
  const [inputValue, setInputValue] = useState('');
  const [isSending, setIsSending] = useState(false);
  const [isLoadingHistory, setIsLoadingHistory] = useState(true);
  const [conversationId, setConversationId] = useState<string | null>(null);
  const [suggestions, setSuggestions] = useState<string[]>([]);
  const [isMinimized, setIsMinimized] = useState(false);
  const messagesEndRef = useRef<HTMLDivElement>(null);
  const { toast } = useToast();

  // Load conversation history on mount
  useEffect(() => {
    if (isOpen) {
      const loadConversation = async () => {
        try {
          const history = await getChatHistory();
          if (history && history.length > 0) {
            const recentChat = history[0];
            setConversationId(recentChat.id);
            
            // Load full untruncated messages for this conversation
            const fullMessages = await getConversation(recentChat.id);
            if (fullMessages && fullMessages.length > 0) {
              setMessages(fullMessages);
            }
          }
        } catch (error) {
          console.error('Failed to load conversation:', error);
        } finally {
          setIsLoadingHistory(false);
        }
      };

      loadConversation();
    }
  }, [isOpen]);

  // Handle initial prompt
  useEffect(() => {
    if (initialPrompt && !isSending) {
      setInputValue(initialPrompt);
    }
  }, [initialPrompt, isSending]);

  // Auto-scroll to bottom when messages change
  useEffect(() => {
    scrollToBottom();
  }, [messages, suggestions]);

  const scrollToBottom = () => {
    messagesEndRef.current?.scrollIntoView({ behavior: 'smooth' });
  };

  const executeSendMessage = async (textToSend: string) => {
    if (!textToSend.trim() || isSending) return;

    if (textToSend.length > 4000) {
      toast({
        variant: 'destructive',
        title: 'Message too long',
        description: 'Please keep your message under 4000 characters.',
      });
      return;
    }

    const userMessage: Message = {
      id: `msg_${uuidv4()}`,
      content: textToSend,
      isUser: true,
      timestamp: new Date(),
      status: 'sending'
    };

    setMessages(prev => [...prev, userMessage]);
    setInputValue('');
    setSuggestions([]);
    setIsSending(true);

    try {
      const response = await sendMessage(
        textToSend,
        conversationId,
        [],
        {
          model: 'satya-sentinel-v2',
          temperature: 0.7,
          includeSources: true
        }
      );

      setMessages(prev => 
        prev.map(msg => 
          msg.id === userMessage.id 
            ? { ...msg, status: 'sent' as const } 
            : msg
        )
      );

      const botMessage: Message = {
        id: `msg_${uuidv4()}`,
        content: response.response,
        isUser: false,
        timestamp: new Date(),
        status: 'sent'
      };

      setMessages(prev => [...prev, botMessage]);
      
      if (response.suggestions && response.suggestions.length > 0) {
        setSuggestions(response.suggestions);
      }

      if (!conversationId) {
        setConversationId(response.conversationId);
      }
    } catch (error) {
      console.error('Error sending message:', error);
      const errorMessage = error instanceof Error ? error.message : 'Failed to send message';
      
      setMessages(prev => 
        prev.map(msg => 
          msg.id === userMessage.id 
            ? { 
                ...msg, 
                status: 'error', 
                error: errorMessage
              } 
            : msg
        )
      );
    } finally {
      setIsSending(false);
    }
  };

  const handleSendMessage = (e: React.FormEvent) => {
    e.preventDefault();
    executeSendMessage(inputValue);
  };

  const handlePromptSelect = (prompt: string) => {
    executeSendMessage(prompt);
  };

  const toggleMinimize = () => {
    setIsMinimized(!isMinimized);
  };

  if (!isOpen) return null;

  return (
    <div className="fixed bottom-4 right-4 z-50 flex flex-col">
      {/* Chat Window */}
      <div className={`
        bg-[#0d1117] border border-white/15 rounded-2xl shadow-2xl overflow-hidden flex flex-col
        transition-all duration-300 ease-in-out
        ${isMinimized ? 'w-80 h-14' : 'w-96 sm:w-[420px] h-[580px] max-h-[85vh]'}
      `}>
        {/* Header */}
        <div className="bg-[#161B22] border-b border-white/10 px-4 py-3 flex items-center justify-between">
          <div className="flex items-center gap-3">
            <div className="w-8 h-8 rounded-lg bg-[#00BFFF]/15 border border-[#00BFFF]/30 flex items-center justify-center">
              <Shield className="w-4 h-4 text-[#00BFFF]" strokeWidth={2.2} />
            </div>
            <div className="flex-1 min-w-0">
              <div className="flex items-center gap-2">
                <h3 className="text-sm font-bold text-white truncate">Satya Sentinel</h3>
                <span className="w-2 h-2 rounded-full bg-[#00BFFF] animate-pulse" />
              </div>
              {!isMinimized && (
                <p className="text-[11px] text-gray-400">Forensic Copilot</p>
              )}
            </div>
          </div>
          <div className="flex items-center gap-1">
            <button
              onClick={toggleMinimize}
              className="p-1.5 hover:bg-white/10 rounded-md transition-colors"
              title={isMinimized ? "Maximize" : "Minimize"}
            >
              {isMinimized ? (
                <Maximize2 className="w-4 h-4 text-gray-400" />
              ) : (
                <Minimize2 className="w-4 h-4 text-gray-400" />
              )}
            </button>
            <button
              onClick={onClose}
              className="p-1.5 hover:bg-red-500/10 rounded-md transition-colors"
              title="Close"
            >
              <X className="w-4 h-4 text-gray-400 hover:text-red-400" />
            </button>
          </div>
        </div>

        {/* Chat Content (hidden when minimized) */}
        {!isMinimized && (
          <>
            {/* Messages */}
            <div className="flex-1 overflow-y-auto p-4 pb-2">
              {isLoadingHistory ? (
                <div className="flex justify-center items-center h-32">
                  <div className="animate-spin rounded-full h-6 w-6 border-t-2 border-b-2 border-[#00BFFF]"></div>
                </div>
              ) : messages.length === 0 ? (
                <WelcomeMessage onPromptSelect={handlePromptSelect} />
              ) : (
                <div className="space-y-3">
                  {messages.map((message) => (
                    <ChatMessage
                      key={message.id}
                      content={message.content}
                      isUser={message.isUser}
                      timestamp={message.timestamp}
                      status={message.status}
                      error={message.error}
                    />
                  ))}

                  {isSending && (
                    <div className="flex items-start gap-2.5 my-3 px-1">
                      <div className="w-7 h-7 rounded-full bg-[#1C2128] border border-[#00BFFF]/40 flex items-center justify-center text-[#00BFFF] shadow-md shrink-0 mt-0.5">
                        <Loader className="w-3.5 h-3.5 animate-spin text-[#00BFFF]" />
                      </div>
                      <div className="bg-[#161B22] border border-white/10 px-3.5 py-2.5 rounded-xl text-xs text-gray-400">
                        Analyzing...
                      </div>
                    </div>
                  )}

                  {/* Interactive Suggestions */}
                  {suggestions.length > 0 && !isSending && (
                    <div className="pt-2 pb-1 flex flex-wrap items-center gap-1.5">
                      <span className="text-[10px] text-gray-400 font-medium flex items-center gap-1 mr-1">
                        <Sparkles className="w-2.5 h-2.5 text-[#00BFFF]" />
                        Suggested:
                      </span>
                      {suggestions.map((suggestion, sIdx) => (
                        <button
                          key={sIdx}
                          onClick={() => handlePromptSelect(suggestion)}
                          className="text-[11px] px-2.5 py-1 rounded-full bg-[#161B22] border border-[#00BFFF]/30 hover:border-[#00BFFF] hover:bg-[#00BFFF]/10 text-gray-200 hover:text-white transition-all duration-150"
                        >
                          {suggestion}
                        </button>
                      ))}
                    </div>
                  )}

                  <div ref={messagesEndRef} />
                </div>
              )}
            </div>

            {/* Input */}
            <div className="p-3 border-t border-white/10 bg-[#161B22]">
              <form onSubmit={handleSendMessage} className="relative">
                <div className="flex items-center space-x-2">
                  <div className="flex-1 relative">
                    <input
                      type="text"
                      value={inputValue}
                      onChange={(e) => setInputValue(e.target.value)}
                      placeholder="Ask Satya Sentinel about deepfakes…"
                      maxLength={4000}
                      className="w-full bg-[#0d1117] border border-white/15 rounded-xl py-2.5 pl-3.5 pr-10 text-xs text-white placeholder-gray-500 focus:outline-none focus:ring-2 focus:ring-[#00BFFF]/50 focus:border-[#00BFFF] transition-all duration-200"
                      onKeyDown={(e) => {
                        if (e.key === 'Enter' && !e.shiftKey) {
                          e.preventDefault();
                          handleSendMessage(e);
                        }
                      }}
                    />
                    <button
                      type="submit"
                      disabled={!inputValue.trim() || isSending}
                      className={`absolute right-1.5 top-1/2 -translate-y-1/2 p-1.5 rounded-lg flex items-center justify-center transition-all duration-200 ${
                        inputValue.trim() && !isSending
                          ? 'text-white bg-[#00BFFF] hover:bg-[#009ecc] shadow-sm shadow-cyan-500/20'
                          : 'text-gray-500 bg-white/5 cursor-not-allowed'
                      }`}
                    >
                      {isSending ? (
                        <Loader className="w-3.5 h-3.5 animate-spin" />
                      ) : (
                        <Send className="w-3.5 h-3.5" />
                      )}
                    </button>
                  </div>
                </div>
              </form>
            </div>
          </>
        )}
      </div>
    </div>
  );
};

export default ChatOverlay;

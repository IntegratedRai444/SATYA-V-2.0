import React, { useState, useRef, useEffect, useCallback } from 'react';
import { Send, Loader, Sparkles } from 'lucide-react';
import { useToast } from '@/components/ui/use-toast';
import ChatMessage, { MessageStatus } from './ChatMessage';
import WelcomeMessage from './WelcomeMessage';
import { sendMessage, getChatHistory, getConversation, Message as MessageType } from '@/services/chatService';
import { v4 as uuidv4 } from 'uuid';

interface Message extends MessageType {
  status?: MessageStatus;
  error?: string;
}

interface ChatInterfaceProps {
  initialPrompt?: string | null;
}

const ChatInterface: React.FC<ChatInterfaceProps> = ({ initialPrompt }) => {
  const [messages, setMessages] = useState<Message[]>([]);
  const [inputValue, setInputValue] = useState('');
  const [isSending, setIsSending] = useState(false);
  const [isLoadingHistory, setIsLoadingHistory] = useState(true);
  const [conversationId, setConversationId] = useState<string | null>(null);
  const [suggestions, setSuggestions] = useState<string[]>([]);
  const messagesEndRef = useRef<HTMLDivElement>(null);
  const { toast } = useToast();

  // Load conversation history on mount
  useEffect(() => {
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
        console.warn('Could not load prior conversation history:', error);
      } finally {
        setIsLoadingHistory(false);
      }
    };

    loadConversation();
  }, []);

  // Handle initial prompt from navigation
  useEffect(() => {
    if (initialPrompt && !isSending) {
      setInputValue(initialPrompt);
      const input = document.querySelector('input[type="text"]') as HTMLInputElement;
      if (input) {
        input.focus();
      }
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

  const handlePromptSelect = useCallback((prompt: string) => {
    executeSendMessage(prompt);
  }, []);

  return (
    <div className="flex flex-col h-full bg-[#0d1117]">
      {/* Messages container */}
      <div className="flex-1 overflow-y-auto p-4 sm:p-6 pb-4">
        {isLoadingHistory ? (
          <div className="flex justify-center items-center h-full">
            <div className="animate-spin rounded-full h-8 w-8 border-t-2 border-b-2 border-[#00BFFF]" />
          </div>
        ) : messages.length === 0 ? (
          <WelcomeMessage onPromptSelect={handlePromptSelect} />
        ) : (
          <div className="space-y-4 max-w-4xl mx-auto">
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
              <div className="flex items-start gap-3 my-3.5 px-1 max-w-4xl">
                <div className="w-8 h-8 rounded-full bg-[#1C2128] border border-[#00BFFF]/40 flex items-center justify-center text-[#00BFFF] shadow-md shrink-0 mt-0.5">
                  <Loader className="w-4 h-4 animate-spin text-[#00BFFF]" />
                </div>
                <div className="bg-[#161B22] border border-white/10 px-4 py-3 rounded-2xl rounded-tl-xs shadow-md">
                  <p className="text-xs text-gray-400 flex items-center gap-1.5">
                    <span>Analyzing forensic signals</span>
                    <span className="animate-pulse">...</span>
                  </p>
                </div>
              </div>
            )}

            {/* Interactive Suggestions Chips */}
            {suggestions.length > 0 && !isSending && (
              <div className="pt-2 pb-1 flex flex-wrap items-center gap-2">
                <span className="text-[11px] text-gray-400 font-medium flex items-center gap-1 mr-1">
                  <Sparkles className="w-3 h-3 text-[#00BFFF]" />
                  Suggested:
                </span>
                {suggestions.map((suggestion, sIdx) => (
                  <button
                    key={sIdx}
                    onClick={() => handlePromptSelect(suggestion)}
                    className="text-xs px-3 py-1.5 rounded-full bg-[#161B22] border border-[#00BFFF]/30 hover:border-[#00BFFF] hover:bg-[#00BFFF]/10 text-gray-200 hover:text-white transition-all duration-150 shadow-sm"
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

      {/* Input Area */}
      <div className="p-4 sm:p-5 border-t border-white/10 bg-[#161B22] shadow-2xl">
        <div className="max-w-4xl mx-auto">
          <form onSubmit={handleSendMessage} className="relative">
            <div className="flex items-center space-x-2">
              <div className="flex-1 relative">
                <input
                  type="text"
                  value={inputValue}
                  onChange={(e) => setInputValue(e.target.value)}
                  placeholder="Ask Satya Sentinel about deepfakes, models, or ELA analysis…"
                  maxLength={4000}
                  className="w-full bg-[#0d1117] border border-white/15 rounded-xl py-3 pl-4 pr-12 text-sm text-white placeholder-gray-500 focus:outline-none focus:ring-2 focus:ring-[#00BFFF]/50 focus:border-[#00BFFF] transition-all duration-200"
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
                  className={`absolute right-2 top-1/2 -translate-y-1/2 p-2 rounded-lg flex items-center justify-center transition-all duration-200 ${
                    inputValue.trim() && !isSending
                      ? 'text-white bg-[#00BFFF] hover:bg-[#009ecc] shadow-md shadow-cyan-500/20'
                      : 'text-gray-500 bg-white/5 cursor-not-allowed'
                  }`}
                >
                  {isSending ? (
                    <Loader className="w-4 h-4 animate-spin" />
                  ) : (
                    <Send className="w-4 h-4" />
                  )}
                </button>
              </div>
            </div>
          </form>
          <div className="flex items-center justify-between mt-2 px-1">
            <p className="text-[11px] text-gray-400">
              Satya Sentinel provides probabilistic forensic assessments.
            </p>
            <p className="text-[11px] text-gray-400 font-mono">
              {inputValue.length}/4000
            </p>
          </div>
        </div>
      </div>
    </div>
  );
};

export default ChatInterface;

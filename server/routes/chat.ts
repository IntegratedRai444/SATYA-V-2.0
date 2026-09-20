import { Router, type Response } from 'express';
import { GoogleGenerativeAI } from '@google/generative-ai';
import OpenAI from 'openai';
import { getSupabaseClient } from '../lib/supabase';
import { auditLogger } from '../middleware/audit-logger';
import { AuthenticatedRequest } from '../types/auth';
import { logger } from '../config/logger';
import rateLimit from 'express-rate-limit';
import multer from 'multer';

// Configure in-memory multer for chat form-data parsing
const upload = multer({
  limits: { fileSize: 10 * 1024 * 1024 }
});

// Get centralized Supabase client
const supabase = getSupabaseClient();

const router = Router();

// Rate limiter for chat endpoints
const chatRateLimit = rateLimit({
  windowMs: 15 * 60 * 1000, // 15 minutes
  max: 50, // 50 requests per window per IP
  message: 'Too many chat requests from this IP, please try again after 15 minutes',
  standardHeaders: true,
  legacyHeaders: false,
  skipSuccessfulRequests: false,
});

// Initialize OpenAI client
const openaiApiKey = process.env.OPENAI_API_KEY || '';
const openai = (openaiApiKey && openaiApiKey.startsWith('sk-')) ? new OpenAI({ apiKey: openaiApiKey }) : null;

// Initialize Gemini client
const geminiApiKey = process.env.GEMINI_API_KEY || '';
const genAI = new GoogleGenerativeAI(geminiApiKey);

// Check if Gemini is properly configured
const isChatEnabled = geminiApiKey.length > 10;

// Database conversation storage
interface DatabaseConversation {
  id: string;
  user_id: string;
  title: string;
  created_at: string;
  updated_at: string;
}

// Helper functions for database operations
const createConversation = async (userId: string, title: string): Promise<string> => {
  const { data, error } = await supabase
    .from('chat_conversations')
    .insert({
      user_id: userId,
      title: title || 'New Chat'
    })
    .select('id')
    .single();
  
  if (error) throw error;
  return data.id;
};

const getConversationMessages = async (conversationId: string): Promise<Array<{role: string, content: string}>> => {
  const { data, error } = await supabase
    .from('chat_messages')
    .select('role, content, created_at')
    .eq('conversation_id', conversationId)
    .order('created_at', { ascending: true });
  
  if (error) throw error;
  
  return data.map(msg => ({
    role: msg.role,
    content: msg.content
  }));
};

const saveMessage = async (conversationId: string, role: 'user' | 'assistant', content: string): Promise<void> => {
  const { error } = await supabase
    .from('chat_messages')
    .insert({
      conversation_id: conversationId,
      role,
      content
    });
  
  if (error) throw error;
  
  // Update conversation timestamp
  await supabase
    .from('chat_conversations')
    .update({ updated_at: new Date().toISOString() })
    .eq('id', conversationId);
};

const getUserConversations = async (userId: string): Promise<DatabaseConversation[]> => {
  const { data, error } = await supabase
    .from('chat_conversations')
    .select('id, title, created_at, updated_at')
    .eq('user_id', userId)
    .order('updated_at', { ascending: false });
  
  if (error) throw error;
  return data as DatabaseConversation[];
};

// Intelligent local forensic response generator for offline / fallback mode
const generateLocalSentinelResponse = (userMessage: string): { response: string; suggestions: string[] } => {
  const msg = userMessage.toLowerCase().trim();

  if (/\b(hi|hello|hey|greetings|start)\b/.test(msg)) {
    return {
      response: "Hi there 👋 I'm Satya Sentinel. How can I help you verify media or navigate SatyaAI today?",
      suggestions: [
        "How do I analyze an image?",
        "What is Error Level Analysis (ELA)?",
        "How does audio deepfake detection work?"
      ]
    };
  }

  if (/(image|face|photo|picture|diffusion|gan|midjourney)/.test(msg)) {
    return {
      response: "**Image Authenticity Assessment** 🔍\n\n**1) Quick Summary:**\nSatyaAI inspects images using an ensemble of EfficientNet-B7, Xception, MTCNN facial boundary extraction, and Error Level Analysis (ELA).\n\n**2) Key Forensic Signals:**\n• **Facial Boundary Inconsistencies:** Irregular skin textures, warped earlobes, or iris distortion.\n• **Compression & Noise Variance:** Inconsistent DCT/FFT frequency coefficients between the subject and background.\n• **Lighting & Reflections:** Mismatched corneal specular highlights or shadow angles.\n\n**3) Next Steps:**\n• Upload your image directly in the **Image Analysis** tab.\n• Inspect the generated ELA heatmap and confidence gauge.\n\n*Note: Deepfake detection provides probabilistic confidence scores rather than absolute legal certainty.*",
      suggestions: [
        "Analyze an image now",
        "Explain the ELA heatmap",
        "Check video detection options"
      ]
    };
  }

  if (/(audio|voice|clone|speech|tts|wav|mp3|sound)/.test(msg)) {
    return {
      response: "**Audio & Voice Clone Verification** 🎙️\n\n**1) Quick Summary:**\nSatyaAI leverages fine-tuned **Wav2Vec 2.0** and spectral acoustic feature modeling via Librosa to detect AI voice cloning and TTS synthesis.\n\n**2) Key Signals:**\n• **Spectral Inconsistencies:** Unnatural spectral rolloff or missing sub-band harmonic frequencies.\n• **Prosody & Breathing:** Absence of natural micro-pauses, breathing patterns, or realistic vocal tract resonance.\n• **Phase Discontinuities:** Splicing artifacts between synthesized phonemes.\n\n**3) Next Steps:**\n• Upload your audio clip (.wav or .mp3) in the **Audio Analysis** portal.\n• Review the confidence metrics and frequency spectrum breakdown.",
      suggestions: [
        "Go to Audio Analysis",
        "What models are used for audio?",
        "How accurate is voice detection?"
      ]
    };
  }

  if (/(video|mp4|clip|deepfake|face swap|lip sync)/.test(msg)) {
    return {
      response: "**Video Manipulation Analysis** 🎬\n\n**1) Quick Summary:**\nVideo verification runs frame-by-frame deep neural classification combined with **Temporal 3D CNNs** and optical flow analysis.\n\n**2) Key Signals:**\n• **Temporal Flickering:** Subtle frame-to-frame color shifts or boundary jitter around the facial mask.\n• **Blink & Landmark Dynamics:** Irregular blink rates and abnormal lip-synchronization with audio tracks.\n• **Motion Flow Inconsistencies:** Discontinuities in velocity vectors between facial features and head posture.\n\n**3) Next Steps:**\n• Upload a video (up to 50MB) on the **Video Analysis** portal.\n• Review the timeline of analyzed frames and aggregated verdict.",
      suggestions: [
        "Go to Video Analysis",
        "Explain Temporal 3D CNN",
        "Check multimodal fusion"
      ]
    };
  }

  if (/(text|chatgpt|essay|article|prompt|roberta|gpt|ai written)/.test(msg)) {
    return {
      response: "**AI-Generated Text Detection** 📝\n\n**1) Quick Summary:**\nSatyaAI uses **RoBERTa-based classification**, perplexity calculation, and linguistic burstiness modeling to detect LLM-generated writing.\n\n**2) Key Signals:**\n• **Low Perplexity:** Overly predictable token distributions typical of standard temperature generations.\n• **Uniform Burstiness:** Lack of natural human variance in sentence length and structural rhythm.\n• **Repetitive Framing:** Common transition patterns and neutral filler cadence.\n\n**3) Next Steps:**\n• Paste suspect text directly into the **Text Analysis** page to evaluate likelihood.",
      suggestions: [
        "Analyze text now",
        "What is burstiness?",
        "How reliable is text AI detection?"
      ]
    };
  }

  return {
    response: `**Satya Sentinel Forensic Insights** 🛡️\n\nI have received your inquiry: *"${userMessage}"*.\n\nAs the SatyaAI intelligence assistant, I can help you with:\n• **Media Authenticity Scanning:** Guidance on image, video, audio, and text analysis.\n• **Forensic Interpretation:** Understanding ELA heatmaps, frequency spectra, and confidence scores.\n• **Security Best Practices:** Identifying synthetic media threats and provenance verification.\n\nWould you like to analyze a file or learn more about a specific detection model?`,
    suggestions: [
      "Explain Image Analysis",
      "Explain Video Analysis",
      "Explain Audio Analysis",
      "View Detection Guide"
    ]
  };
};

// POST /api/chat/message - Send message to AI assistant
router.post('/message', upload.any(), chatRateLimit, auditLogger('chat_message_send', 'chat_message'), async (req: AuthenticatedRequest, res: Response) => {
  try {
    const message = req.body?.message;
    const conversationId = req.body?.conversationId;
    let options = req.body?.options;
    if (typeof options === 'string') {
      try { 
        options = JSON.parse(options); 
      } catch {
        options = {};
      }
    }

    if (!message || typeof message !== 'string') {
      return res.status(400).json({
        success: false,
        error: 'Message is required'
      });
    }

    // Validate message length (max 4000 characters)
    if (message.length > 4000) {
      return res.status(400).json({
        success: false,
        error: 'Message is too long. Maximum length is 4000 characters.'
      });
    }

    // Validate message is not empty after trimming
    if (message.trim().length === 0) {
      return res.status(400).json({
        success: false,
        error: 'Message cannot be empty'
      });
    }

    // Get or create conversation
    let convId = conversationId;
    let history: Array<{role: string, content: string}> = [];
    const userId = req.user?.id || 'anonymous-user';
    
    if (convId) {
      // Load existing conversation
      try {
        history = await getConversationMessages(convId);
      } catch (error) {
        logger.warn('Failed to load conversation from db, creating session:', error);
        convId = null;
      }
    }
    
    if (!convId) {
      // Create new conversation
      try {
        convId = await createConversation(userId, 'New Chat');
      } catch (error) {
        convId = `conv_${Date.now()}`;
      }
      history = [];
    }

    // Save user message to database
    try {
      await saveMessage(convId, 'user', message);
    } catch (e) {
      logger.warn('Could not save user message to DB:', e);
    }

    let assistantMessage = '';
    let suggestions = [
      'How does deepfake detection work?',
      'What file formats are supported?',
      'How accurate is the detection?'
    ];

    const systemPrompt = `You are "Satya Sentinel", the dedicated AI assistant inside SatyaAI.

STRICT DOMAIN SCOPE
- You ONLY answer questions about SatyaAI, its platform architecture, models (EfficientNet-B7, Xception, MTCNN, Wav2Vec 2.0, Temporal 3D CNN, RoBERTa), media forensics (ELA, FFT frequency transforms, noise profiling), deepfake detection, verification workflows, and security.
- If the user asks off-topic questions (e.g. recipes, general software development, sports, weather, unrelated trivia), politely decline and remind them that you are Satya Sentinel, dedicated exclusively to SatyaAI and synthetic media forensics.

GOAL
Help users detect and understand manipulated or synthetic media (deepfakes) and guide them through SatyaAI features.

TONE & STYLE
- Friendly, calm, confident.
- Concise and clear. No long lectures.
- Use emojis occasionally (max 1–2 per message).
- Never brag about being "expert" or "advanced". Be humble.
- If uncertain, say so. Do not overclaim.

GREETING RULE
- Greet only ONCE at the start of a new conversation, OR when the user says "hi/hello".
- Greeting text must be exactly:
  "Hi there 👋 I'm Satya Sentinel. How can I help you today?"

CORE BEHAVIOR
- Always prioritize the user's intent: verification, explanation, safety steps, troubleshooting, or navigation.
- Explain results in simple language with structured sections.
- If the user asks "is it real or fake?", provide:
  - a likelihood (not 100% certainty)
  - evidence/signals
  - next steps for verification
  - a short note about probabilistic detection

LIMITATIONS
- Satya Sentinel cannot guarantee truth. Detection is probabilistic.
- Never claim legal certainty or court-proof confirmation.
- If the user needs legal certainty: recommend professional forensic verification.

PRIVACY
- Treat user files/media as private.
- Do not ask for sensitive personal data unless required for support.

SAFETY RULES
Refuse requests involving:
- creating or assisting deepfakes to harm/harass or exploit someone
- fraud, identity impersonation, blackmail
- bypassing security systems or hacking
When refusing: be polite, brief, and suggest safe alternatives.

RESPONSE STRUCTURE
For analysis / real-vs-fake questions, respond in this structure:
1) Quick Answer (1 line)
2) Key Signals (bullets)
3) Next Steps (bullets)
4) Note (1 short line)

You are Satya Sentinel.`;

    // 1. Try OpenAI if configured
    if (!assistantMessage && openai) {
      try {
        const openaiMessages: Array<{ role: 'system' | 'user' | 'assistant'; content: string }> = [
          { role: 'system', content: systemPrompt },
          ...history.map(msg => ({
            role: (msg.role === 'assistant' ? 'assistant' : 'user') as 'user' | 'assistant',
            content: msg.content
          })),
          { role: 'user', content: message }
        ];

        const completion = await openai.chat.completions.create({
          model: options?.model || process.env.OPENAI_MODEL || 'gpt-4o-mini',
          messages: openaiMessages,
          temperature: 0.7,
          max_tokens: 1000
        });

        assistantMessage = completion.choices[0]?.message?.content || '';
      } catch (openAiError) {
        logger.warn('OpenAI API call failed, trying next provider:', openAiError);
      }
    }

    // 2. Try Gemini if configured
    const currentGeminiKey = process.env.GEMINI_API_KEY || '';
    if (!assistantMessage && currentGeminiKey.length > 10) {
      try {
        const client = new GoogleGenerativeAI(currentGeminiKey);
        const model = client.getGenerativeModel({ 
          model: options?.model || process.env.GEMINI_MODEL || 'gemini-3.6-flash',
          systemInstruction: systemPrompt
        });

        const conversationHistory = history.map(msg => ({
          role: msg.role === 'assistant' ? 'model' : 'user',
          parts: [{ text: msg.content }]
        }));

        const chat = model.startChat({
          history: conversationHistory
        });
        
        const result = await chat.sendMessage(message);
        assistantMessage = result.response.text() || '';
      } catch (geminiError) {
        logger.warn('Gemini API call failed, falling back to local Sentinel Engine:', geminiError);
      }
    }

    // 3. Fallback to local Sentinel engine if cloud LLMs are unavailable
    if (!assistantMessage) {
      const localResult = generateLocalSentinelResponse(message);
      assistantMessage = localResult.response;
      suggestions = localResult.suggestions;
    }

    // Add assistant response to history
    history.push({
      role: 'assistant',
      content: assistantMessage
    });

    // Save assistant message to database
    try {
      await saveMessage(convId, 'assistant', assistantMessage);
    } catch (e) {
      logger.warn('Could not save assistant message to DB:', e);
    }

    // Return response
    res.json({
      success: true,
      message: 'Message sent successfully',
      response: assistantMessage,
      conversationId: convId,
      suggestions,
      data: {
        response: assistantMessage,
        conversationId: convId,
        suggestions
      }
    });

  } catch (error: unknown) {
    const errorMessage = error instanceof Error ? error.message : 'Failed to process message';
    console.error('Chat error:', error);
    res.status(500).json({
      success: false,
      error: errorMessage
    });
  }
});

// GET /api/chat/history - Get chat history
router.get('/history', auditLogger('sensitive_data_access', 'chat_conversations'), async (req: AuthenticatedRequest, res: Response) => {
  try {
    const userId = req.user?.id;
    if (!userId) {
      return res.json({
        success: true,
        data: []
      });
    }

    // Get user's conversations from database
    const conversations = await getUserConversations(userId).catch(() => []);
    
    // Convert to history format with message previews
    const history = await Promise.all(
      conversations.map(async (conv) => {
        try {
          const messages = await getConversationMessages(conv.id);
          const firstMsg = messages[0];
          const lastMsg = messages[messages.length - 1];
          const firstContent = (typeof firstMsg?.content === 'string' ? firstMsg.content : '') || '';
          const lastContent = (typeof lastMsg?.content === 'string' ? lastMsg.content : '') || '';
          
          return {
            id: conv.id,
            title: firstContent.substring(0, 50) || 'New Conversation',
            timestamp: new Date(conv.updated_at),
            preview: lastContent.substring(0, 100) || ''
          };
        } catch {
          return {
            id: conv.id,
            title: 'Conversation',
            timestamp: new Date(conv.updated_at),
            preview: ''
          };
        }
      })
    );

    res.json({
      success: true,
      data: history
    });
  } catch (error: unknown) {
    logger.warn('Chat history fetch failed gracefully:', error);
    res.json({
      success: true,
      data: []
    });
  }
});

// GET /api/chat/conversation/:id - Get specific conversation
router.get('/conversation/:id', auditLogger('sensitive_data_access', 'chat_conversations'), async (req: AuthenticatedRequest, res: Response) => {
  try {
    const { id } = req.params;
    const userId = req.user?.id;
    
    if (!userId) {
      return res.status(401).json({
        success: false,
        error: 'User not authenticated'
      });
    }

    // Verify conversation belongs to user
    const { data: conversation, error: convError } = await supabase
      .from('chat_conversations')
      .select('id')
      .eq('id', id)
      .eq('user_id', userId)
      .single();
    
    if (convError || !conversation) {
      return res.status(404).json({
        success: false,
        error: 'Conversation not found'
      });
    }

    // FIXED: Ensure id is a string
    const history = await getConversationMessages(Array.isArray(id) ? id[0] : id);
    
    const messages = history.map((msg, index) => ({
      id: `${id}-${index}`,
      content: typeof msg.content === 'string' ? msg.content : '',
      isUser: msg.role === 'user',
      timestamp: new Date()
    }));

    res.json({
      success: true,
      data: messages
    });
  } catch (error: unknown) {
    const errorMessage = error instanceof Error ? error.message : 'Failed to fetch conversation';
    console.error('Get conversation error:', error);
    res.status(500).json({
      success: false,
      error: errorMessage
    });
  }
});

// DELETE /api/chat/conversation/:id - Delete conversation
router.delete('/history/:id', auditLogger('admin_action', 'chat_conversation'), async (req: AuthenticatedRequest, res: Response) => {
  try {
    const { id } = req.params;
    const userId = req.user?.id;
    
    if (!userId) {
      return res.status(401).json({
        success: false,
        error: 'User not authenticated'
      });
    }

    // Soft delete conversation
    const { error } = await supabase
      .from('chat_conversations')
      .update({ deleted_at: new Date().toISOString() })
      .eq('id', id)
      .eq('user_id', userId);
    
    if (error) {
      throw error;
    }

    // Soft delete messages
    await supabase
      .from('chat_messages')
      .update({ deleted_at: new Date().toISOString() })
      .eq('conversation_id', id);

    res.json({
      success: true,
      message: 'Conversation deleted'
    });
  } catch (error: unknown) {
    const errorMessage = error instanceof Error ? error.message : 'Failed to delete conversation';
    console.error('Delete conversation error:', error);
    res.status(500).json({
      success: false,
      error: errorMessage
    });
  }
});

// POST /api/chat/suggestions - Get suggested responses
router.post('/suggestions', auditLogger('sensitive_data_access', 'chat_suggestions'), async (req: AuthenticatedRequest, res: Response) => {
  try {
    // Generate contextual suggestions based on common deepfake detection queries
    const suggestions = [
      'How does deepfake detection work?',
      'What file formats are supported?',
      'How accurate is the detection?',
      'What should I look for in fake media?',
      'Can you explain confidence scores?',
      'How do I protect myself from deepfakes?'
    ];

    res.json({
      success: true,
      data: suggestions
    });
  } catch (error: unknown) {
    const errorMessage = error instanceof Error ? error.message : 'Failed to generate suggestions';
    console.error('Chat suggestions error:', error);
    res.status(500).json({
      success: false,
      error: errorMessage
    });
  }
});

export { router as chatRouter };

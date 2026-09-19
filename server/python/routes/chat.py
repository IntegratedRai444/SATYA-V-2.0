"""
Chat Routes - Satya Sentinel AI Assistant
Dedicated strictly to SatyaAI platform guidance, system architecture, and deepfake forensics.
"""

import json
import logging
import re
import uuid
from datetime import datetime
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from pydantic import BaseModel

logger = logging.getLogger(__name__)

router = APIRouter()

# In-memory conversation storage
CONVERSATION_STORE: Dict[str, Dict[str, Any]] = {}

# Pydantic Models
class ChatMessage(BaseModel):
    id: str
    content: str
    isUser: bool = True
    timestamp: datetime


class ChatResponse(BaseModel):
    response: str
    conversationId: str
    sources: Optional[List[dict]] = None
    suggestions: Optional[List[str]] = None


class SuggestionRequest(BaseModel):
    message: str
    conversationContext: Optional[List[dict]] = []


def is_satya_domain_query(msg: str) -> bool:
    """Check if the user query pertains to SatyaAI, deepfakes, forensics, or media security."""
    satya_keywords = [
        "satya", "sentinel", "deepfake", "fake", "real", "manipulat", "authentic",
        "image", "photo", "picture", "video", "audio", "voice", "speech", "text", "nlp",
        "model", "efficientnet", "resnet", "xception", "wav2vec", "roberta", "cnn", "lstm",
        "ela", "error level", "fft", "frequency", "dct", "forensic", "heatmap", "confidence",
        "upload", "format", "system", "architecture", "node", "python", "fastapi", "api",
        "status", "security", "privacy", "detection", "verify", "verification", "guide",
        "dashboard", "analytics", "history", "settings", "help", "about", "hi", "hello", "hey",
        "who are you", "what can you do", "explain", "how does", "how to"
    ]
    return any(k in msg for k in satya_keywords)


def generate_sentinel_response(user_message: str, history: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Generate contextual responses strictly focused on SatyaAI, its architecture, and forensics.
    """
    msg = user_message.lower().strip()

    # 1. Greetings & Identity
    if re.search(r"\b(hi|hello|hey|greetings|start)\b", msg) and len(history) <= 1:
        return {
            "response": (
                "Hi there 👋 I'm **Satya Sentinel**, your AI assistant dedicated exclusively to **SatyaAI**.\n\n"
                "I can guide you through our deepfake detection pipelines, explain forensic metrics (ELA, spectral analysis, temporal flow), and help you analyze media across images, video, audio, and text.\n\n"
                "What would you like to verify today?"
            ),
            "suggestions": [
                "How does image deepfake detection work?",
                "What is Error Level Analysis (ELA)?",
                "Explain the SatyaAI architecture",
                "How do I analyze an audio recording?"
            ],
            "sources": [{"title": "SatyaAI Sentinel Core", "url": "/docs", "snippet": "Satya Sentinel Assistant Engine"}]
        }

    # 2. About SatyaAI / Who are you / System Architecture
    if any(k in msg for k in ["who are you", "what is satya", "about satya", "system", "architecture", "tech stack", "backend", "how it works"]):
        return {
            "response": (
                "**About SatyaAI & System Architecture** ⚙️\n\n"
                "**SatyaAI** is an advanced multi-modal forensic platform designed to detect synthetic and manipulated media.\n\n"
                "**Core Architecture:**\n"
                "• **Dual-Backend Pipeline:** Express Node.js API Gateway (port 5001) for authentication, task queues, and rate-limiting + Python FastAPI Service (port 8000) for deep learning inference.\n"
                "• **Computer Vision:** EfficientNet-B7, Xception, MTCNN face extraction, and 2D-FFT/ELA noise forensics.\n"
                "• **Audio Intelligence:** Fine-tuned Wav2Vec 2.0 with Librosa spectral acoustic modeling.\n"
                "• **Temporal Video Forensics:** 3D CNNs and optical flow anomaly tracking.\n"
                "• **NLP Text Detector:** RoBERTa transformer perplexity & burstiness classifier.\n"
                "• **Security & Data:** PostgreSQL with Supabase, Drizzle ORM, and full audit logging."
            ),
            "suggestions": [
                "Explain Image Forensics",
                "Explain Video Temporal 3D CNN",
                "How to upload files for scan"
            ],
            "sources": [{"title": "SatyaAI Architecture Overview", "url": "/about", "snippet": "Dual-backend ML orchestration"}]
        }

    # 3. Supported File Formats & Upload Limits
    if any(k in msg for k in ["format", "size limit", "supported", "file type", "maximum size", "upload limit"]):
        return {
            "response": (
                "**SatyaAI Supported Formats & Upload Limits** 📁\n\n"
                "• **Images:** JPEG, PNG, WebP (up to 100MB in Production, 10MB in Dev).\n"
                "• **Videos:** MP4, WebM, QuickTime MOV, AVI (up to 50MB, max 20 sampled keyframes).\n"
                "• **Audio:** MP3, WAV, OGG, WebM Audio (up to 100MB).\n"
                "• **Text:** Raw text input (up to 50,000 characters) or JSON/TXT file uploads.\n\n"
                "Files can be dropped directly into the dashboard dropzone or dedicated analysis pages."
            ),
            "suggestions": [
                "Go to Image Analysis",
                "Go to Video Analysis",
                "Go to Audio Analysis"
            ],
            "sources": [{"title": "File Ingestion Pipeline", "url": "/dashboard", "snippet": "Multi-modal file limits"}]
        }

    # 4. Image / Face Deepfake Analysis
    if any(k in msg for k in ["image", "face", "photo", "picture", "portrait", "diffusion", "gan", "midjourney", "ela", "error level"]):
        return {
            "response": (
                "**SatyaAI Image Forensics** 🔍\n\n"
                "**1) Detection Engine:**\n"
                "SatyaAI inspects images using an ensemble of **EfficientNet-B7**, **Xception**, **MTCNN** facial boundary extraction, and **Error Level Analysis (ELA)**.\n\n"
                "**2) Key Forensic Indicators:**\n"
                "• **Facial Boundary Inconsistencies:** Irregular skin boundary textures, warped earlobes, or iris distortion.\n"
                "• **ELA Heatmap:** Highlights re-compression discrepancies between spliced elements and original background.\n"
                "• **Frequency Domain (FFT/DCT):** Identifies synthetic grid patterns typical of GANs and diffusion generators.\n\n"
                "**3) Action:** Navigate to the **Image Analysis** page to scan any suspect image."
            ),
            "suggestions": [
                "How does ELA work?",
                "Analyze an image now",
                "Check video detection options"
            ],
            "sources": [{"title": "Image Forensics Pipeline", "url": "/analyze/image", "snippet": "EfficientNet-B7 + MTCNN + ELA"}]
        }

    # 5. Audio / Voice Cloning Questions
    if any(k in msg for k in ["audio", "voice", "clone", "speech", "tts", "wav", "mp3", "sound", "wav2vec"]):
        return {
            "response": (
                "**SatyaAI Audio & Voice Clone Verification** 🎙️\n\n"
                "**1) Detection Engine:**\n"
                "Leverages fine-tuned **Wav2Vec 2.0** and spectral acoustic feature modeling via Librosa.\n\n"
                "**2) Key Signals:**\n"
                "• **Spectral Rolloff & Harmonics:** Discontinuities in high-frequency formant structures.\n"
                "• **Prosody & Breathing:** Absence of natural micro-pauses and realistic vocal tract resonance.\n"
                "• **Phase Discontinuities:** Splicing artifacts between synthesized phonemes.\n\n"
                "**3) Action:** Navigate to the **Audio Analysis** page to test audio samples."
            ),
            "suggestions": [
                "Go to Audio Analysis",
                "What models are used for audio?",
                "How accurate is voice detection?"
            ],
            "sources": [{"title": "Audio Forensics Module", "url": "/analyze/audio", "snippet": "Wav2Vec 2.0 Acoustic Classifier"}]
        }

    # 6. Video Deepfake Questions
    if any(k in msg for k in ["video", "mp4", "clip", "face swap", "lip sync", "temporal", "3d cnn"]):
        return {
            "response": (
                "**SatyaAI Video Manipulation Analysis** 🎬\n\n"
                "**1) Detection Engine:**\n"
                "Combines frame-by-frame deep neural classification with **Temporal 3D CNNs** and optical flow analysis.\n\n"
                "**2) Key Signals:**\n"
                "• **Temporal Flickering:** Frame-to-frame color shifts or boundary jitter around the facial mask.\n"
                "• **Blink & Landmark Dynamics:** Irregular blink rates and abnormal lip-sync alignment.\n"
                "• **Motion Flow Inconsistencies:** Velocity vector breaks between facial features and head orientation.\n\n"
                "**3) Action:** Upload videos directly on the **Video Analysis** portal."
            ),
            "suggestions": [
                "Go to Video Analysis",
                "Explain Temporal 3D CNN",
                "Check multimodal fusion"
            ],
            "sources": [{"title": "Video Temporal Detector", "url": "/analyze/video", "snippet": "Temporal 3D CNN & Optical Flow"}]
        }

    # 7. Text / AI-Generated Content Questions
    if any(k in msg for k in ["text", "chatgpt", "essay", "article", "prompt", "roberta", "gpt", "ai written"]):
        return {
            "response": (
                "**SatyaAI AI-Generated Text Detection** 📝\n\n"
                "**1) Detection Engine:**\n"
                "Uses **RoBERTa sequence classification**, perplexity distribution measurement, and linguistic burstiness modeling.\n\n"
                "**2) Key Signals:**\n"
                "• **Low Perplexity:** Overly predictable token distributions typical of standard temperature generations.\n"
                "• **Uniform Burstiness:** Lack of human variance in sentence length and structural rhythm.\n\n"
                "**3) Action:** Paste text into the **Text Analysis** tab for instant probability scoring."
            ),
            "suggestions": [
                "Analyze text now",
                "What is burstiness?",
                "How reliable is text AI detection?"
            ],
            "sources": [{"title": "NLP Text Detector", "url": "/analyze/text", "snippet": "RoBERTa Sequence Classifier"}]
        }

    # 8. Real vs Fake generic queries
    if any(k in msg for k in ["real or fake", "is this fake", "how to tell", "authenticate", "verify"]):
        return {
            "response": (
                "**SatyaAI Media Verification Protocol** 🛡️\n\n"
                "**1) Multi-Modal Verification Strategy:**\n"
                "Cross-examine visual artifacts (ELA, facial boundaries), acoustic continuity (spectral rolloff), and cryptographic metadata.\n\n"
                "**2) Core Verification Checklist:**\n"
                "• **Visuals:** Look for blurred ears, asymmetrical glasses, unnatural teeth, and lighting anomalies.\n"
                "• **Audio:** Listen for robotic inflection, pitch flattening, or phase cuts.\n"
                "• **Metadata:** Check for missing EXIF records or software tags from generative tools.\n\n"
                "**3) Next Step:** Upload the file to your SatyaAI Dashboard for automated multi-model verification."
            ),
            "suggestions": [
                "Upload Image for Scan",
                "Upload Video for Scan",
                "Check System Health"
            ],
            "sources": [{"title": "Forensic Verification Guide", "url": "/detection-guide", "snippet": "Multi-Modal Forensic Protocol"}]
        }

    # 9. Strict Domain Guardrail: Polite Refusal for Off-Topic Questions
    if not is_satya_domain_query(msg):
        return {
            "response": (
                "I am **Satya Sentinel**, the AI assistant specialized exclusively in **SatyaAI** and **synthetic media forensics** 🛡️.\n\n"
                "I can only assist with:\n"
                "• **SatyaAI Platform Features:** Image, video, audio, and text analysis.\n"
                "• **Forensic Methods:** ELA heatmaps, 3D CNN temporal checks, Wav2Vec 2.0 acoustic scans, and RoBERTa text verification.\n"
                "• **Deepfake Detection Guidance:** Identifying synthetic media artifacts and interpreting confidence metrics.\n\n"
                "How can I assist you with media authentication or navigating SatyaAI today?"
            ),
            "suggestions": [
                "Explain Image Analysis",
                "Explain Video Analysis",
                "Explain Audio Analysis",
                "Explain System Architecture"
            ],
            "sources": [{"title": "SatyaAI Capabilities", "url": "/about", "snippet": "Domain-specific media forensics"}]
        }

    # 10. Default General SatyaAI Guidance
    return {
        "response": (
            f"**Satya Sentinel Forensic Support** 🛡️\n\n"
            f"Regarding your inquiry on *\"{user_message}\"*:\n\n"
            "Inside SatyaAI, you can perform deepfake forensics across images, video, audio, and text. "
            "Our models provide probabilistic confidence scores, forensic heatmaps, and consistency metrics.\n\n"
            "Would you like to learn about a specific detection model or verify a media file?"
        ),
        "suggestions": [
            "Explain Image Analysis",
            "Explain Video Analysis",
            "Explain Audio Analysis",
            "View Detection Guide"
        ],
        "sources": [{"title": "SatyaAI Documentation", "url": "/help", "snippet": "Platform Capabilities & Forensic Guide"}]
    }


@router.post("/message")
async def send_message(
    message: str = Form(...),
    conversationId: Optional[str] = Form(None),
    options: Optional[str] = Form(None),
    file0: Optional[UploadFile] = File(None),
):
    """
    Send a message to the Satya Sentinel AI assistant and receive domain-scoped forensic reasoning.
    """
    try:
        conv_id = conversationId or str(uuid.uuid4())

        if conv_id not in CONVERSATION_STORE:
            CONVERSATION_STORE[conv_id] = {
                "id": conv_id,
                "title": message[:32] + ("..." if len(message) > 32 else ""),
                "created_at": datetime.utcnow(),
                "updated_at": datetime.utcnow(),
                "messages": []
            }

        conv = CONVERSATION_STORE[conv_id]
        
        # Record user message
        user_msg_id = f"msg_{uuid.uuid4()}"
        conv["messages"].append({
            "id": user_msg_id,
            "content": message,
            "isUser": True,
            "timestamp": datetime.utcnow().isoformat()
        })

        # Generate strictly-scoped Satya Sentinel response
        result = generate_sentinel_response(message, conv["messages"])

        # Record assistant message
        bot_msg_id = f"msg_{uuid.uuid4()}"
        conv["messages"].append({
            "id": bot_msg_id,
            "content": result["response"],
            "isUser": False,
            "timestamp": datetime.utcnow().isoformat()
        })
        conv["updated_at"] = datetime.utcnow()

        return {
            "success": True,
            "data": {
                "response": result["response"],
                "conversationId": conv_id,
                "messageId": bot_msg_id,
                "sources": result.get("sources", []),
                "suggestions": result.get("suggestions", []),
            },
        }
    except Exception as e:
        logger.error(f"Chat message failed: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Chat failed: {str(e)}")


@router.get("/history")
async def get_chat_history():
    """
    Get all conversation histories
    """
    try:
        history_list = []
        for conv_id, conv in sorted(
            CONVERSATION_STORE.items(),
            key=lambda x: x[1].get("updated_at", datetime.min),
            reverse=True
        ):
            last_msg = conv["messages"][-1]["content"] if conv["messages"] else "New Session"
            history_list.append({
                "id": conv_id,
                "title": conv.get("title", "Analysis Session"),
                "timestamp": conv.get("updated_at", datetime.utcnow()).isoformat(),
                "preview": last_msg[:80] + ("..." if len(last_msg) > 80 else ""),
            })

        # Provide a welcoming default session if no history yet
        if not history_list:
            default_id = str(uuid.uuid4())
            history_list.append({
                "id": default_id,
                "title": "Welcome to Satya Sentinel",
                "timestamp": datetime.utcnow().isoformat(),
                "preview": "Satya Sentinel media verification & forensic assistant initialized.",
            })

        return {
            "success": True,
            "data": history_list,
        }
    except Exception as e:
        logger.error(f"Failed to get chat history: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Failed to get history: {str(e)}")


@router.get("/conversation/{conversation_id}")
async def get_conversation(conversation_id: str):
    """
    Get messages for a specific conversation
    """
    try:
        if conversation_id in CONVERSATION_STORE:
            return {
                "success": True,
                "data": CONVERSATION_STORE[conversation_id]["messages"],
            }
        
        # Return initial welcome message for new conversation
        welcome_id = f"msg_{uuid.uuid4()}"
        return {
            "success": True,
            "data": [
                {
                    "id": welcome_id,
                    "content": "Hi there 👋 I'm Satya Sentinel. How can I help you verify media or navigate SatyaAI today?",
                    "isUser": False,
                    "timestamp": datetime.utcnow().isoformat(),
                }
            ],
        }
    except Exception as e:
        logger.error(f"Failed to get conversation: {e}", exc_info=True)
        raise HTTPException(
            status_code=500, detail=f"Failed to get conversation: {str(e)}"
        )


@router.delete("/conversation/{conversation_id}")
async def delete_conversation(conversation_id: str):
    """
    Delete a conversation
    """
    if conversation_id in CONVERSATION_STORE:
        del CONVERSATION_STORE[conversation_id]
    return {"success": True, "message": "Conversation deleted"}


@router.post("/suggestions")
async def get_suggestions(request: SuggestionRequest):
    """
    Get context-aware suggested prompts
    """
    msg = request.message.lower() if request.message else ""
    if "image" in msg or "photo" in msg:
        suggestions = ["How does ELA detection work?", "Analyze an image", "Check face boundary artifacts"]
    elif "video" in msg:
        suggestions = ["Analyze video deepfakes", "How are temporal anomalies detected?", "Check lip-sync"]
    elif "audio" in msg or "voice" in msg:
        suggestions = ["Analyze audio recording", "Detect synthetic voice clone", "Speech spectral analysis"]
    else:
        suggestions = ["How to detect deepfake images?", "Explain SatyaAI architecture", "Check voice clone authenticity", "Platform security guide"]

    return {
        "success": True,
        "data": suggestions,
    }

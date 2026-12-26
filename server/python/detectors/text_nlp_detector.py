"""
Text NLP Deepfake Detector
Uses transformer-based NLP models for text analysis and transcript verification
Combines BERT, RoBERTa, and GPT-based detection for comprehensive text analysis
"""

import logging
import os
import warnings
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

warnings.filterwarnings("ignore")

logger = logging.getLogger(__name__)

# Safe Hugging Face Cache Setup
try:
    _user_cache = os.path.expanduser('~/.cache/huggingface')
    os.makedirs(_user_cache, exist_ok=True)
    os.environ['HF_HOME'] = _user_cache
    os.environ['TRANSFORMERS_CACHE'] = os.path.join(_user_cache, 'transformers')
    os.environ['HUGGINGFACE_HUB_CACHE'] = os.path.join(_user_cache, 'hub')
except Exception as _e:
    logger.warning(f"Could not initialize default HF cache: {_e}")

# Try to import NLP libraries
try:
    import torch
    from transformers import (AutoModelForSequenceClassification,
                              AutoTokenizer, pipeline)

    TRANSFORMERS_AVAILABLE = True
except ImportError:
    TRANSFORMERS_AVAILABLE = False
    logger.warning("transformers not installed. Run: pip install transformers torch")

try:
    import nltk
    from nltk.corpus import stopwords
    from nltk.tokenize import sent_tokenize, word_tokenize

    NLTK_AVAILABLE = True
except ImportError:
    NLTK_AVAILABLE = False
    logger.warning("nltk not installed. Run: pip install nltk")

try:
    from textblob import TextBlob

    TEXTBLOB_AVAILABLE = True
except ImportError:
    TEXTBLOB_AVAILABLE = False
    logger.warning("textblob not installed for sentiment analysis")

# Module-level model cache to prevent redundant reloading
_GLOBAL_AI_TOKENIZER = None
_GLOBAL_AI_TOKENIZER = None
_GLOBAL_AI_MODEL = None
_GLOBAL_SENTIMENT_ANALYZER = None
_GLOBAL_NER_PIPELINE = None
_GLOBAL_NLP_LOADED = False


class TextNLPDetector:
    """
    Comprehensive text NLP detector for:
    1. AI-generated text detection (GPT, ChatGPT detection)
    2. Transcript analysis and verification
    3. Sentiment and emotion analysis
    4. Linguistic pattern analysis
    5. Coherence and consistency checking
    6. Named entity recognition
    7. Fact-checking and claim verification
    """

    def __init__(self, device=None, config: Optional[Dict] = None):
        """Initialize NLP detector with transformer models"""
        # Auto-detect GPU if not specified
        if device is None:
            try:
                import torch
                # Force CPU for text models to prevent memory issues
                device = "cpu"
                logger.info("🔤 Forcing CPU for text models to prevent GPU memory overflow")
            except ImportError:
                device = "cpu"
        
        self.device = device
        self.config = config or self._default_config()

        logger.info(f"🔤 Initializing Text NLP Detector on {device}")

        # NLP models
        self.ai_text_detector = None
        self.sentiment_analyzer = None
        self.ner_pipeline = None
        self.tokenizer = None
        self.model = None
        self.models_loaded = False
        self.loaded = False  # PRODUCTION: Add explicit loaded flag
        self.initialized = False  # PRODUCTION: Track initialization state

        # Analysis weights
        self.analysis_weights = {
            "ai_text_detection": 0.35,
            "linguistic_analysis": 0.25,
            "sentiment_analysis": 0.15,
            "coherence_analysis": 0.15,
            "entity_analysis": 0.10,
        }

        # Lazy load models on demand to prevent blocking server startup
        global _GLOBAL_NLP_LOADED, _GLOBAL_AI_MODEL
        if _GLOBAL_NLP_LOADED and _GLOBAL_AI_MODEL is not None:
            self._load_nlp_models()
        else:
            self.initialized = True
            self.loaded = True
            self.models_loaded = False
            logger.info("ℹ️ Text NLP detector ready (transformer models lazy-loaded on demand)")

    def _default_config(self) -> Dict:
        """Default configuration with explicit model definitions"""
        return {
            "models": {
                "ai_text_detector": {
                    "enabled": True,
                    "model_name": "fakespot-ai/roberta-base-ai-text-detection-v1",
                    "fallback_model": "roberta-base-openai-detector",
                },
                "sentiment": {
                    "enabled": False,  # Disabled to save ~500MB RAM (unused in AI detection scoring)
                    "model_name": "cardiffnlp/twitter-roberta-base-sentiment-latest",
                },
                "ner": {
                    "enabled": False,  # Disabled to save ~450MB RAM (unused in AI detection scoring)
                    "model_name": "dslim/bert-base-NER",
                },
            },
            "analysis": {
                "enable_linguistic": True,
                "enable_sentiment": False,
                "enable_coherence": True,
                "enable_entities": False,
                "enable_fact_check": False,
            },
            "thresholds": {
                "human_written": 0.65,
                "ai_generated": 0.40,
                "suspicious": 0.50,
            },
        }

    def _load_nlp_models(self):
        """Load NLP transformer models with singleton caching"""
        global _GLOBAL_AI_TOKENIZER, _GLOBAL_AI_MODEL, _GLOBAL_SENTIMENT_ANALYZER, _GLOBAL_NER_PIPELINE, _GLOBAL_NLP_LOADED
        
        # If already loaded in memory, reuse cached instances instantly
        if _GLOBAL_NLP_LOADED and _GLOBAL_AI_MODEL is not None:
            self.tokenizer = _GLOBAL_AI_TOKENIZER
            self.model = _GLOBAL_AI_MODEL
            self.sentiment_analyzer = _GLOBAL_SENTIMENT_ANALYZER
            self.ner_pipeline = _GLOBAL_NER_PIPELINE
            self.models_loaded = True
            logger.info("✅ Text NLP detector reused cached transformer models")
            return True

        if not TRANSFORMERS_AVAILABLE:
            logger.error("❌ Transformers not available - NLP detection disabled")
            self.models_loaded = False
            return False

        try:
            logger.info("📦 Loading explicit NLP models...")

            # 1. AI-generated text detector - core model (with fallback)
            ai_cfg = self.config.get("models", {}).get("ai_text_detector", {})
            model_candidates = [
                ai_cfg.get("model_name", "fakespot-ai/roberta-base-ai-text-detection-v1"),
                ai_cfg.get("fallback_model", "roberta-base-openai-detector"),
            ]
            loaded_ok = False
            for candidate_name in dict.fromkeys(m for m in model_candidates if m):
                try:
                    self.tokenizer = AutoTokenizer.from_pretrained(candidate_name)
                    self.model = AutoModelForSequenceClassification.from_pretrained(candidate_name)
                    self.model.eval()
                    self.models_loaded = True
                    _GLOBAL_AI_TOKENIZER = self.tokenizer
                    _GLOBAL_AI_MODEL = self.model
                    logger.info(f"✅ AI text detector loaded: {candidate_name}")
                    loaded_ok = True
                    break
                except Exception as e:
                    logger.warning(f"⚠️ Failed to load AI text detector '{candidate_name}': {e}")
            if not loaded_ok:
                self.models_loaded = False
                return False

            # 2. Sentiment analysis - optional enhancement
            if self.config.get("models", {}).get("sentiment", {}).get("enabled", False):
                sent_model = self.config["models"]["sentiment"]["model_name"]
                try:
                    self.sentiment_analyzer = pipeline(
                        "sentiment-analysis", 
                        model=sent_model,
                        device=0 if self.device == "cuda" else -1
                    )
                    _GLOBAL_SENTIMENT_ANALYZER = self.sentiment_analyzer
                    logger.info(f"✅ Sentiment analyzer loaded: {sent_model}")
                except Exception as e:
                    logger.warning(f"⚠️ Sentiment analyzer not loaded: {e}")
                    self.sentiment_analyzer = None

            # 3. Named Entity Recognition - optional enhancement
            if self.config.get("models", {}).get("ner", {}).get("enabled", False):
                ner_model = self.config["models"]["ner"]["model_name"]
                try:
                    self.ner_pipeline = pipeline(
                        "ner",
                        model=ner_model,
                        device=-1,
                        aggregation_strategy="simple",
                    )
                    _GLOBAL_NER_PIPELINE = self.ner_pipeline
                    logger.info(f"✅ NER pipeline loaded: {ner_model}")
                except Exception as e:
                    logger.warning(f"⚠️ NER pipeline not loaded: {e}")
                    self.ner_pipeline = None

            _GLOBAL_NLP_LOADED = True
            return True

        except Exception as e:
            logger.error(f"❌ Failed to initialize NLP models: {e}")
            self.models_loaded = False
            return False
    
    def is_ready(self):
        """Check if detector is ready for inference"""
        return self.initialized and self.loaded

    def analyze(self, text: str, metadata: Optional[Dict] = None) -> Dict:
        """Alias for detect method"""
        return self.detect(text, metadata)

    def analyze_text(self, text: str, metadata: Optional[Dict] = None) -> Dict:
        """Alias for detect method"""
        return self.detect(text, metadata)

    def detect(self, text: str, metadata: Optional[Dict] = None) -> Dict:
        """
        Comprehensive text analysis with fail-fast behavior

        Args:
            text: Text to analyze
            metadata: Optional metadata (author, source, timestamp, etc.)

        Returns:
            Comprehensive detection results
        """
        try:
            logger.info(f"🔍 Analyzing text ({len(text)} characters)")
            
            # Lazy load models on first request
            if not self.models_loaded:
                self._load_nlp_models()
            
            # If models are not loaded, use linguistic & stylometric analysis fallback
            if not self.models_loaded or not self.model or not self.tokenizer:
                logger.info("ℹ️ Running heuristic & linguistic text analysis...")
                linguistic_result = self._analyze_linguistic_patterns(text)
                style_result = self._analyze_writing_style(text)
                coherence_result = self._analyze_coherence(text)
                
                scores = [linguistic_result.get('score', 0.5), style_result.get('score', 0.5), coherence_result.get('score', 0.5)]
                final_score = float(np.mean(scores))
                confidence = float(np.clip(abs(final_score - 0.5) * 2.0, 0.4, 0.85))
                label = "fake" if final_score > 0.6 else "real" if final_score < 0.4 else "uncertain"
                
                return {
                    "success": True,
                    "status": "success",
                    "prediction": label.upper(),
                    "authenticity_score": final_score,
                    "confidence": confidence,
                    "label": label,
                    "model_used": "Linguistic & Stylometric Analysis Engine",
                    "explanation": f"Linguistic and stylistic analysis ({confidence:.2f} confidence)",
                    "details": {
                        "linguistic_analysis": linguistic_result,
                        "stylometric_analysis": style_result,
                        "coherence_analysis": coherence_result
                    }
                }

            # Initialize results
            results = {
                "success": True,
                "authenticity_score": 0.0,
                "confidence": 0.0,
                "label": "unknown",
                "prediction": "UNKNOWN",
                "explanation": "",
                "details": {
                    "text_info": {
                        "length": len(text),
                        "word_count": len(text.split()),
                        "sentence_count": len(text.split(".")),
                    }
                },
                "warnings": [],
                "flags": [],
            }
            
            ai_result = self._detect_ai_generated_text(text)
            results["details"]["ai_text_detection"] = ai_result
            logger.info(f"AI Text Detection: {ai_result['score']:.3f}")

            # 2. Linguistic pattern analysis - always enabled
            if self.config["analysis"]["enable_linguistic"]:
                linguistic_result = self._analyze_linguistic_patterns(text)
                results["details"]["linguistic_analysis"] = linguistic_result
                logger.info(f"Linguistic Analysis: {linguistic_result['score']:.3f}")

            # 3. Sentiment analysis - optional if enabled
            if self.config.get("analysis", {}).get("enable_sentiment", False):
                if self.sentiment_analyzer or TEXTBLOB_AVAILABLE:
                    sentiment_result = self._analyze_sentiment(text)
                    results["details"]["sentiment_analysis"] = sentiment_result
                    logger.info(f"Sentiment Analysis: {sentiment_result.get('score', 0):.3f}")

            # 4. Coherence and consistency
            if self.config["analysis"]["enable_coherence"]:
                coherence_result = self._analyze_coherence(text)
                results["details"]["coherence_analysis"] = coherence_result
                logger.info(f"Coherence Analysis: {coherence_result['score']:.3f}")

            # 5. Named entity analysis
            if self.config["analysis"]["enable_entities"] and self.ner_pipeline:
                entity_result = self._analyze_entities(text)
                results["details"]["entity_analysis"] = entity_result
                logger.info(f"Entity Analysis: {entity_result['score']:.3f}")

            # 6. Stylometric analysis
            style_result = self._analyze_writing_style(text)
            results["details"]["stylometric_analysis"] = style_result

            # 7. Metadata analysis (if provided)
            if metadata:
                metadata_result = self._analyze_metadata(metadata)
                results["details"]["metadata_analysis"] = metadata_result

            # Combine all scores
            final_score, confidence, label = self._combine_all_nlp_scores(
                results["details"]
            )

            results["authenticity_score"] = final_score
            results["confidence"] = confidence
            results["label"] = label
            results["prediction"] = label.upper()
            results["model_used"] = getattr(self.model.config, 'name_or_path', 'transformer') if self.model else 'transformer'

            # Generate explanation
            results["explanation"] = self._generate_nlp_explanation(results)

            # Add recommendations
            results["recommendations"] = self._generate_nlp_recommendations(results)

            logger.info(
                f"✅ Text analysis complete: {label} ({final_score:.3f}, confidence: {confidence:.3f})"
            )

            return results

        except Exception as e:
            logger.error(f"❌ Text detection failed: {e}")
            return {
                "success": False,
                "error": str(e),
                "label": "error",
                "confidence": 0.0,
                "authenticity_score": 0.5,
            }

    def _scan_ai_boilerplate_phrases(self, text: str) -> Dict[str, Any]:
        """Scan for signature LLM conversational markers and boilerplate phrases"""
        boilerplate_patterns = [
            "in conclusion, it is important to",
            "in summary, it is essential to",
            "plays a crucial role",
            "plays a pivotal role",
            "delve into",
            "tapestry of",
            "testament to",
            "beacon of",
            "serves as a reminder",
            "navigating the complexities",
            "multifaceted",
            "it is worth noting that",
            "as an ai language model",
            "furthermore, it is crucial",
            "moreover, it is imperative"
        ]
        
        text_lower = text.lower()
        matched = [p for p in boilerplate_patterns if p in text_lower]
        
        # Risk score 0.0 (none) to 1.0 (heavy presence)
        penalty = min(1.0, len(matched) * 0.25)
        return {
            "matched_patterns": matched,
            "pattern_count": len(matched),
            "ai_signature_score": float(penalty)
        }

    def _extract_text_chunks(self, text: str, chunk_size_words: int = 150, overlap_words: int = 35) -> List[str]:
        """Split text into sliding overlapping chunks for full document coverage"""
        words = text.split()
        if len(words) <= chunk_size_words:
            return [text]
        
        chunks = []
        start = 0
        while start < len(words):
            end = min(len(words), start + chunk_size_words)
            chunk_str = " ".join(words[start:end])
            chunks.append(chunk_str)
            if end >= len(words):
                break
            start += (chunk_size_words - overlap_words)
        
        return chunks

    def _detect_ai_generated_text(self, text: str) -> Dict:
        """Detect AI-generated text using transformer model with sliding window chunking"""
        try:
            import torch

            words = text.split()
            word_count = len(words)
            device = next(self.model.parameters()).device if self.model else "cpu"
            
            # Extract sliding chunks to ensure 100% of document is evaluated
            chunks = self._extract_text_chunks(text, chunk_size_words=160, overlap_words=40)
            chunk_results = []
            
            id2label = getattr(self.model.config, 'id2label', {0: 'Human', 1: 'AI'})
            ai_idx = None
            for k, v in id2label.items():
                lbl = str(v).lower()
                if any(t in lbl for t in ('fake', 'ai', 'chatgpt', 'machine', 'generated', 'bot', 'synthetic')):
                    ai_idx = int(k)
                    break
            if ai_idx is None:
                ai_idx = 1 if len(id2label) > 1 else 0
            human_idx = 0 if ai_idx != 0 else (1 if len(id2label) > 1 else 0)

            for chunk in chunks:
                inputs = self.tokenizer(
                    chunk, return_tensors="pt", truncation=True, max_length=512, padding=True
                )
                inputs = {k: v.to(device) for k, v in inputs.items()}

                with torch.no_grad():
                    outputs = self.model(**inputs)
                    logits = outputs.logits
                    probabilities = torch.softmax(logits, dim=1)
                    ai_p = probabilities[0][ai_idx].item()
                    human_p = probabilities[0][human_idx].item()
                        
                chunk_results.append({
                    "ai_prob": float(ai_p),
                    "human_prob": float(human_p),
                    "word_count": len(chunk.split())
                })

            # Aggregate chunk scores
            all_ai_probs = [c["ai_prob"] for c in chunk_results]
            mean_ai_prob = float(np.mean(all_ai_probs))
            peak_ai_prob = float(np.max(all_ai_probs))
            mean_human_prob = float(1.0 - mean_ai_prob)

            # Check for AI boilerplate markers
            boilerplate_res = self._scan_ai_boilerplate_phrases(text)
            ai_marker_penalty = boilerplate_res["ai_signature_score"]

            # The roberta-base-openai-detector is heavily biased toward AI detection
            # Use perplexity and linguistic features as primary signals instead
            perplexity = self._calculate_perplexity(text)

            # Calculate linguistic score (higher = more human-like)
            linguistic_result = self._analyze_linguistic_patterns(text)
            linguistic_score = linguistic_result.get('score', 0.5)

            # Calculate coherence score
            coherence_result = self._analyze_coherence(text)
            coherence_score = coherence_result.get('score', 0.5)

            # Calculate stylometric score
            style_result = self._analyze_writing_style(text)
            style_score = style_result.get('score', 0.5)

            # Trust the fine-tuned transformer model as the primary signal (85%),
            # with linguistic heuristics as a light secondary regularizer (15%).
            model_ai_prob = mean_ai_prob
            linguistic_human_score = (linguistic_score + coherence_score + style_score) / 3.0

            effective_ai_prob = float(np.clip(
                (0.85 * model_ai_prob) + (0.15 * (1.0 - linguistic_human_score)),
                0.0, 1.0
            ))
            # Mild bump for explicit AI boilerplate phrases
            if ai_marker_penalty >= 0.5:
                effective_ai_prob = float(np.clip(effective_ai_prob + 0.15, 0.0, 1.0))
            effective_human_prob = float(1.0 - effective_ai_prob)

            # Balanced decision thresholds
            if effective_ai_prob >= 0.55:
                prediction = "FAKE"
            elif effective_human_prob >= 0.55:
                prediction = "REAL"
            else:
                prediction = "SUSPICIOUS"

            # Confidence attenuation for very short texts
            raw_confidence = max(effective_ai_prob, effective_human_prob)
            if word_count < 20:
                confidence = float(np.clip(raw_confidence * 0.75, 0.45, 0.70))
            else:
                confidence = float(raw_confidence)

            return {
                "human_probability": float(effective_human_prob),
                "ai_probability": float(effective_ai_prob),
                "model_ai_probability": float(model_ai_prob),
                "model_human_probability": float(mean_human_prob),
                "mean_ai_probability": float(mean_ai_prob),
                "peak_ai_probability": float(peak_ai_prob),
                "chunks_evaluated": len(chunks),
                "perplexity": float(perplexity),
                "score": float(effective_human_prob),
                "prediction": prediction,
                "confidence": float(confidence),
                "boilerplate_analysis": boilerplate_res,
                "method": "roberta_sliding_window_ensemble",
            }

        except Exception as e:
            logger.error(f"AI text detection failed: {e}")
            return {"score": 0.5, "confidence": 0.5, "prediction": "UNCERTAIN", "error": str(e)}

    def _calculate_perplexity(self, text: str) -> float:
        """Calculate text perplexity with sentence variance and lexical diversity"""
        try:
            words = text.split()
            if len(words) < 10:
                return 50.0

            unique_words = len(set(w.lower() for w in words))
            total_words = len(words)

            # Type-token ratio
            ttr = unique_words / total_words

            # Sentence length variance (humans vary sentence lengths; LLMs are uniform)
            sentences = [s.strip() for s in text.split(".") if s.strip()]
            if len(sentences) > 1:
                lens = [len(s.split()) for s in sentences]
                variance = float(np.var(lens))
                var_bonus = min(20.0, variance * 1.5)
            else:
                var_bonus = 5.0

            # Composite perplexity score (40-100 scale)
            perplexity = float(np.clip((ttr * 75.0) + var_bonus, 20.0, 98.0))
            return perplexity
        except:
            return 50.0

    def _analyze_linguistic_patterns(self, text: str) -> Dict:
        """Analyze linguistic patterns for AI detection"""
        try:
            scores = {}

            # 1. Burstiness (variation in sentence length/structure) - KEY AI DETECTOR
            scores["burstiness"] = self._analyze_burstiness(text)

            # 2. Perplexity - human text has higher perplexity
            scores["perplexity"] = self._analyze_perplexity(text)

            # 3. Sentence structure uniformity - AI is too uniform
            scores["uniformity"] = self._analyze_uniformity(text)

            # 4. Low-frequency word usage - humans use more unusual words
            scores["lowfreq_words"] = self._analyze_lowfreq_words(text)

            # 5. AI boilerplate patterns
            boilerplate = self._scan_ai_boilerplate_phrases(text)
            scores["ai_boilerplate"] = 1.0 - boilerplate["ai_signature_score"]  # higher = more human

            # 6. NEW: Formal/academic tone detection - AI uses overly formal language
            scores["formal_tone"] = self._analyze_formal_tone(text)

            # 7. NEW: Subjectivity/personal voice - AI lacks personal voice
            scores["subjectivity"] = self._analyze_subjectivity(text)

            # 8. NEW: Nominalization density - AI overuses abstract nouns
            scores["nominalization"] = self._analyze_nominalization(text)

            # 9. NEW: Contraction usage - humans use contractions, AI often doesn't
            scores["contractions"] = self._analyze_contractions(text)

            # 10. Vocabulary richness (secondary)
            scores["vocabulary_richness"] = self._analyze_vocabulary(text)

            # Weight the scores: AI-discriminative features get higher weight
            # formal_tone, subjectivity, nominalization, contractions are most discriminative for AI
            # perplexity and lowfreq_words are NOT discriminative (both human and AI score high) - MINIMAL weight
            weights = {
                "burstiness": 0.05,
                "perplexity": 0.01,  # Minimal - both human and AI have high perplexity
                "uniformity": 0.03,
                "lowfreq_words": 0.01,  # Minimal - both human and AI use uncommon words
                "ai_boilerplate": 0.05,
                "formal_tone": 0.40,
                "subjectivity": 0.25,
                "nominalization": 0.18,
                "contractions": 0.12,
                "vocabulary_richness": 0.05,
            }

            weighted_score = sum(scores[k] * weights[k] for k in scores if k in weights)

            return {
                "score": float(weighted_score),
                "component_scores": {k: float(v) for k, v in scores.items()},
                "method": "linguistic_pattern_analysis_v3",
            }

        except Exception as e:
            logger.error(f"Linguistic analysis failed: {e}")
            return {"score": 0.5, "error": str(e)}

    def _analyze_formal_tone(self, text: str) -> float:
        """Detect overly formal/academic tone typical of AI writing.
        Returns LOW score (0.2-0.3) for AI-like formal tone, HIGH score (0.8-0.9) for natural human tone."""
        try:
            words = text.lower().split()
            if len(words) < 10:
                return 0.5

            # 1. Explicit formal markers (transition words, academic verbs)
            formal_markers = {
                "furthermore", "moreover", "additionally", "consequently", "therefore",
                "thus", "hence", "accordingly", "subsequently", "nevertheless",
                "nonetheless", "conversely", "alternatively", "specifically",
                "particularly", "significantly", "substantially", "considerably",
                "demonstrates", "illustrates", "exemplifies", "indicates", "suggests",
                "implies", "necessitates", "facilitates", "enables", "optimizes",
                "comprehensive", "systematic", "rigorous", "robust", "sophisticated",
                "paradigm", "framework", "methodology", "implementation", "integration",
                "architecture", "infrastructure", "scalability", "interoperability",
                "utilize", "leverage", "mitigate", "enhance", "bolster", "underscore"
            }

            formal_phrases = [
                "in addition", "in conclusion", "for example", "for instance",
                "as a result", "in contrast", "on the other hand", "it is important",
                "it should be noted", "it is worth noting", "plays a crucial role",
                "plays a pivotal role", "delve into", "tapestry of", "testament to",
                "beacon of", "serves as a reminder", "navigating the complexities",
                "it is evident", "it is clear", "it is apparent", "notably",
                "above all", "first and foremost", "in essence", "in practice"
            ]

            formal_word_count = sum(1 for w in words if w in formal_markers)
            formal_phrase_count = sum(1 for p in formal_phrases if p in text.lower())

            # 2. Elevated vocabulary (longer, more complex words)
            # Words with 8+ chars that are not common
            common_words = {
                "the", "and", "for", "are", "but", "not", "you", "all", "can", "her",
                "was", "one", "our", "out", "day", "get", "has", "him", "his", "how",
                "its", "may", "new", "now", "old", "see", "two", "who", "boy", "did",
                "does", "done", "going", "here", "just", "know", "like", "look", "made",
                "make", "man", "men", "much", "must", "over", "said", "say", "she",
                "should", "take", "than", "that", "their", "them", "then", "there",
                "these", "they", "this", "time", "use", "very", "want", "way", "well",
                "were", "what", "when", "which", "will", "with", "would", "your"
            }
            elevated_count = sum(1 for w in words if len(w) >= 8 and w not in common_words and w.isalpha())
            elevated_ratio = elevated_count / len(words) if words else 0

            # 3. Passive voice detection
            passive_markers = {"was", "were", "been", "being", "is", "are", "be"}
            passive_count = sum(1 for w in words if w in passive_markers)
            passive_ratio = passive_count / len(words) if words else 0

            # 4. Impersonal constructions
            impersonal = {"it is", "it was", "there is", "there are", "there was", "there were",
                         "one can", "one may", "it should", "it would", "it could"}
            impersonal_count = sum(1 for p in impersonal if p in text.lower())

            # Combine signals
            total_formal = formal_word_count + formal_phrase_count * 2
            formal_ratio = total_formal / len(words) if words else 0

            # Weighted composite score
            composite = (
                formal_ratio * 0.3 +
                elevated_ratio * 0.3 +
                passive_ratio * 0.2 +
                (impersonal_count / max(1, len(text.split(".")))) * 0.2
            )

            # More sensitive thresholds
            if composite < 0.02:
                return 0.9  # Natural, informal = human
            elif composite < 0.04:
                return 0.7
            elif composite < 0.06:
                return 0.5
            elif composite < 0.08:
                return 0.4
            else:
                return 0.2  # Very formal = AI
        except:
            return 0.5

    def _analyze_subjectivity(self, text: str) -> float:
        """Detect personal voice/subjectivity - humans are more subjective"""
        try:
            words = text.lower().split()
            if len(words) < 10:
                return 0.5

            # First person and subjective markers
            subjective_markers = {
                "i", "me", "my", "mine", "myself",
                "we", "us", "our", "ours", "ourselves",
                "think", "feel", "believe", "guess", "suppose",
                "maybe", "perhaps", "probably", "seems", "appears",
                "favorite", "love", "hate", "like", "dislike",
                "honestly", "personally", "frankly", "surely"
            }

            # Emotional/intensifier words
            intensifiers = {
                "really", "very", "so", "such", "quite", "pretty",
                "extremely", "incredibly", "absolutely", "totally",
                "definitely", "certainly", "actually", "basically"
            }

            subjective_count = sum(1 for w in words if w in subjective_markers)
            intensifier_count = sum(1 for w in words if w in intensifiers)

            total_subjective = subjective_count + intensifier_count
            subjective_ratio = total_subjective / len(words) if words else 0

            # Humans typically use 3-8% subjective markers
            # AI often uses < 1%
            if subjective_ratio > 0.04:
                return 0.9  # High subjectivity = human
            elif subjective_ratio > 0.02:
                return 0.7
            elif subjective_ratio > 0.01:
                return 0.5
            else:
                return 0.3  # Very objective = AI
        except:
            return 0.5

    def _analyze_nominalization(self, text: str) -> float:
        """Detect nominalization density - AI overuses abstract nouns ending in -tion, -ment, -ness"""
        try:
            words = text.lower().split()
            if len(words) < 10:
                return 0.5

            # Common nominalization suffixes
            nominalization_count = sum(1 for w in words
                if w.endswith(("tion", "sion", "ment", "ness", "ity", "ance", "ence",
                               "ship", "hood", "dom", "ism", "ist", "or", "er"))
                and len(w) > 5)

            nominalization_ratio = nominalization_count / len(words)

            # Humans typically use 1-3% nominalizations
            # AI often uses > 5%
            if nominalization_ratio < 0.015:
                return 0.9  # Low nominalization = human
            elif nominalization_ratio < 0.03:
                return 0.7
            elif nominalization_ratio < 0.05:
                return 0.5
            else:
                return 0.2  # High nominalization = AI
        except:
            return 0.5

    def _analyze_contractions(self, text: str) -> float:
        """Detect contraction usage - humans use contractions, formal AI often doesn't"""
        try:
            contractions = {
                "don't", "won't", "can't", "n't", "'re", "'ve", "'ll", "'d", "'m", "'s",
                "isn't", "aren't", "wasn't", "weren't", "hasn't", "haven't", "hadn't",
                "doesn't", "didn't", "wouldn't", "couldn't", "shouldn't", "mustn't",
                "i'm", "you're", "he's", "she's", "it's", "we're", "they're",
                "i've", "you've", "we've", "they've", "i'll", "you'll", "he'll",
                "she'll", "we'll", "they'll", "i'd", "you'd", "he'd", "she'd",
                "we'd", "they'd", "let's", "that's", "there's", "here's", "what's",
                "who's", "where's", "when's", "why's", "how's"
            }

            words = text.lower().split()
            if len(words) < 10:
                return 0.5

            contraction_count = sum(1 for w in words if any(c in w for c in contractions))
            contraction_ratio = contraction_count / len(words)

            # Humans typically use 2-8% contractions in informal writing
            # AI often uses 0%
            if contraction_ratio > 0.02:
                return 0.9  # Uses contractions = human
            elif contraction_ratio > 0.005:
                return 0.6
            else:
                return 0.3  # No contractions = likely AI (in informal context)
        except:
            return 0.5

    def _analyze_burstiness(self, text: str) -> float:
        """Analyze burstiness - variation in sentence length and structure.
        Human writing has high burstiness (burst of short/long sentences).
        AI writing has low burstiness (uniform sentence lengths)."""
        try:
            sentences = [s.strip() for s in text.split(".") if s.strip()]
            if len(sentences) < 3:
                return 0.5

            lengths = [len(s.split()) for s in sentences]
            mean_len = np.mean(lengths)
            std_len = np.std(lengths)

            if mean_len == 0:
                return 0.5

            # Coefficient of variation (CV) = std/mean
            cv = std_len / mean_len

            # Humans typically have CV > 0.5 (high variation)
            # AI typically has CV < 0.3 (uniform)
            if cv > 0.6:
                return 0.95
            elif cv > 0.4:
                return 0.8
            elif cv > 0.3:
                return 0.6
            else:
                return 0.3  # Very uniform = likely AI
        except:
            return 0.5

    def _analyze_perplexity(self, text: str) -> float:
        """Analyze perplexity proxy - human text has higher perplexity.
        Uses type-token ratio and word rarity as proxy."""
        try:
            words = text.lower().split()
            if len(words) < 10:
                return 0.5

            unique_words = len(set(words))
            total_words = len(words)
            ttr = unique_words / total_words

            # Check for low-frequency words (proxy for perplexity)
            # Common words that appear frequently in AI text
            common_ai_words = {
                "the", "and", "to", "of", "a", "in", "is", "it", "that", "for",
                "on", "with", "as", "by", "this", "be", "are", "or", "from", "at"
            }

            # Calculate proportion of uncommon words
            word_freq = {}
            for w in words:
                word_freq[w] = word_freq.get(w, 0) + 1

            # Score based on TTR and word diversity
            if ttr > 0.6:
                return 0.9
            elif ttr > 0.45:
                return 0.7
            elif ttr > 0.35:
                return 0.5
            else:
                return 0.3
        except:
            return 0.5

    def _analyze_uniformity(self, text: str) -> float:
        """Analyze sentence structure uniformity.
        AI text has very uniform sentence structures (similar patterns).
        Human text has more varied structures."""
        try:
            sentences = [s.strip() for s in text.split(".") if s.strip()]
            if len(sentences) < 3:
                return 0.5

            # Check sentence starting patterns
            starts = []
            for s in sentences:
                words = s.split()
                if words:
                    # Get first 2 words as pattern
                    pattern = " ".join(words[:2]).lower()
                    starts.append(pattern)

            # Count unique starts
            unique_starts = len(set(starts))
            total_starts = len(starts)

            if total_starts == 0:
                return 0.5

            start_diversity = unique_starts / total_starts

            # Humans vary sentence starts more
            if start_diversity > 0.7:
                return 0.9
            elif start_diversity > 0.5:
                return 0.7
            elif start_diversity > 0.3:
                return 0.5
            else:
                return 0.3  # Very repetitive starts = AI
        except:
            return 0.5

    def _analyze_lowfreq_words(self, text: str) -> float:
        """Analyze usage of low-frequency/unusual words.
        Humans tend to use more specific, unusual vocabulary."""
        try:
            words = text.lower().split()
            if len(words) < 10:
                return 0.5

            # Common words (stopwords + very frequent)
            common_words = {
                "the", "a", "an", "and", "or", "but", "if", "then", "else",
                "is", "are", "was", "were", "be", "been", "being", "have", "has", "had",
                "do", "does", "did", "will", "would", "could", "should", "may", "might",
                "i", "you", "he", "she", "it", "we", "they", "them", "their", "this",
                "that", "these", "those", "here", "there", "where", "when", "why", "how",
                "to", "for", "of", "in", "on", "at", "by", "with", "from", "as",
                "my", "your", "his", "her", "its", "our", "me", "him", "us"
            }

            uncommon_count = sum(1 for w in words if w not in common_words and len(w) > 3)
            uncommon_ratio = uncommon_count / len(words)

            # Humans use more uncommon/specific words
            if uncommon_ratio > 0.25:
                return 0.9
            elif uncommon_ratio > 0.15:
                return 0.7
            elif uncommon_ratio > 0.10:
                return 0.5
            else:
                return 0.3
        except:
            return 0.5

    def _analyze_vocabulary(self, text: str) -> float:
        """Analyze vocabulary richness"""
        try:
            words = text.lower().split()
            if len(words) < 10:
                return 0.5

            unique_words = len(set(words))
            total_words = len(words)

            # Type-token ratio
            ttr = unique_words / total_words

            # Human writing typically has TTR between 0.4-0.7
            if 0.4 <= ttr <= 0.7:
                return 0.9
            else:
                return 0.6
        except:
            return 0.5

    def _analyze_sentiment(self, text: str) -> Dict:
        """Analyze sentiment and emotion"""
        try:
            if TEXTBLOB_AVAILABLE:
                blob = TextBlob(text)
                polarity = blob.sentiment.polarity
                subjectivity = blob.sentiment.subjectivity

                # Natural human text has varied sentiment
                score = 0.9 if abs(polarity) > 0.1 else 0.6

                return {
                    "score": float(score),
                    "polarity": float(polarity),
                    "subjectivity": float(subjectivity),
                    "method": "textblob_sentiment",
                }
            elif self.sentiment_analyzer:
                result = self.sentiment_analyzer(text[:512])[0]
                return {
                    "score": 0.7,
                    "label": result["label"],
                    "confidence": result["score"],
                    "method": "transformer_sentiment",
                }
            else:
                return {"score": 0.5, "method": "none"}

        except Exception as e:
            logger.error(f"Sentiment analysis failed: {e}")
            return {"score": 0.5, "error": str(e)}

    def _analyze_coherence(self, text: str) -> Dict:
        """Analyze text coherence and consistency"""
        try:
            sentences = text.split(".")
            sentences = [s.strip() for s in sentences if s.strip()]

            if len(sentences) < 2:
                return {"score": 0.5, "coherent": True}

            # Analyze topic consistency
            coherence_score = self._calculate_topic_coherence(sentences)

            return {
                "score": float(coherence_score),
                "coherent": coherence_score > 0.6,
                "sentence_count": len(sentences),
                "method": "topic_coherence",
            }

        except Exception as e:
            logger.error(f"Coherence analysis failed: {e}")
            return {"score": 0.5, "error": str(e)}

    def _calculate_topic_coherence(self, sentences: List[str]) -> float:
        """Calculate topic coherence across sentences"""
        try:
            if len(sentences) < 2:
                return 0.5

            # Better coherence: semantic similarity using word vectors or thematic overlap
            # For now, use a more lenient Jaccard + check for discourse markers
            coherence_scores = []

            for i in range(len(sentences) - 1):
                words1 = set(sentences[i].lower().split())
                words2 = set(sentences[i + 1].lower().split())

                if len(words1) == 0 or len(words2) == 0:
                    continue

                # Jaccard similarity
                overlap = len(words1 & words2)
                union = len(words1 | words2)
                jaccard = overlap / union if union > 0 else 0

                # Check for discourse connectives that indicate coherence
                connective_words = {"however", "therefore", "moreover", "furthermore", "nevertheless",
                                   "consequently", "thus", "hence", "additionally", "meanwhile",
                                   "similarly", "conversely", "because", "since", "so", "but",
                                   "and", "then", "also", "even", "still"}

                # Check if second sentence starts with a connective
                second_starts = sentences[i + 1].strip().lower().split()
                starts_with_connective = len(second_starts) > 0 and second_starts[0] in connective_words

                # Also check for pronoun references (this, that, it, they, etc.)
                pronouns = {"this", "that", "it", "they", "them", "he", "she", "we", "i", "you"}
                has_pronoun_ref = any(w in words2 for w in pronouns)

                # Boost coherence if there are explicit links
                boost = 0.0
                if starts_with_connective:
                    boost += 0.3
                if has_pronoun_ref:
                    boost += 0.2

                coherence = min(1.0, jaccard + boost)
                coherence_scores.append(coherence)

            if not coherence_scores:
                return 0.5

            # Average coherence
            avg_coherence = np.mean(coherence_scores)

            # Normalize to 0-1 score - more lenient
            score = min(1.0, avg_coherence * 2)

            return float(score)
        except:
            return 0.5

    def _analyze_entities(self, text: str) -> Dict:
        """Analyze named entities"""
        try:
            entities = self.ner_pipeline(text[:512])

            entity_types = {}
            for entity in entities:
                entity_type = entity["entity_group"]
                entity_types[entity_type] = entity_types.get(entity_type, 0) + 1

            # Diverse entities = more authentic
            diversity_score = min(1.0, len(entity_types) / 5)

            return {
                "score": float(0.7 + diversity_score * 0.3),
                "entity_count": len(entities),
                "entity_types": entity_types,
                "method": "transformer_ner",
            }

        except Exception as e:
            logger.error(f"Entity analysis failed: {e}")
            return {"score": 0.5, "error": str(e)}

    def _analyze_writing_style(self, text: str) -> Dict:
        """Analyze writing style (stylometry)"""
        try:
            scores = {}

            # Average word length
            words = text.split()
            avg_word_length = np.mean([len(w) for w in words]) if words else 0
            scores["word_length"] = 0.9 if 4 <= avg_word_length <= 6 else 0.6

            # Punctuation usage
            punct_count = sum(1 for c in text if c in ".,!?;:")
            punct_ratio = punct_count / len(text) if text else 0
            scores["punctuation"] = 0.9 if 0.05 <= punct_ratio <= 0.15 else 0.6

            # Capitalization patterns
            upper_count = sum(1 for c in text if c.isupper())
            upper_ratio = upper_count / len(text) if text else 0
            scores["capitalization"] = 0.9 if 0.02 <= upper_ratio <= 0.10 else 0.6

            overall_score = np.mean(list(scores.values()))

            return {
                "score": float(overall_score),
                "avg_word_length": float(avg_word_length),
                "punctuation_ratio": float(punct_ratio),
                "component_scores": {k: float(v) for k, v in scores.items()},
            }

        except Exception as e:
            logger.error(f"Style analysis failed: {e}")
            return {"score": 0.5, "error": str(e)}

    def _analyze_metadata(self, metadata: Dict) -> Dict:
        """Analyze metadata for inconsistencies"""
        try:
            flags = []

            # Check for suspicious patterns
            if "author" in metadata:
                if not metadata["author"] or metadata["author"] == "unknown":
                    flags.append("Missing or unknown author")

            if "timestamp" in metadata:
                # Check for timestamp anomalies
                pass

            if "source" in metadata:
                if not metadata["source"]:
                    flags.append("Missing source information")

            score = 1.0 - (len(flags) * 0.2)

            return {
                "score": float(max(0.0, score)),
                "flags": flags,
                "metadata_complete": len(flags) == 0,
            }

        except Exception as e:
            logger.error(f"Metadata analysis failed: {e}")
            return {"score": 0.5, "error": str(e)}

    def _combine_all_nlp_scores(self, details: Dict) -> Tuple[float, float, str]:
        """Combine all NLP analysis scores with blended approach (model + linguistic)"""
        # If transformer AI detector model evaluated the text, trust it as primary signal
        if "ai_text_detection" in details and "score" in details["ai_text_detection"]:
            ai_details = details["ai_text_detection"]
            # Use raw transformer probability so heuristics aren't double-counted
            model_ai_prob = ai_details.get("model_ai_probability")
            if model_ai_prob is None:
                human_prob = float(ai_details.get("human_probability", ai_details.get("score", 0.5)))
                model_ai_prob = float(ai_details.get("ai_probability", 1.0 - human_prob))
            else:
                model_ai_prob = float(model_ai_prob)

            linguistic_human_score = 0.5
            if "linguistic_analysis" in details:
                linguistic_human_score = float(details["linguistic_analysis"].get("score", 0.5))

            # 85% transformer model, 15% linguistic features
            effective_ai_prob = float(np.clip(
                (0.85 * model_ai_prob) + (0.15 * (1.0 - linguistic_human_score)),
                0.0, 1.0
            ))

            # Mild bump for explicit AI boilerplate phrases
            boilerplate_penalty = ai_details.get("boilerplate_analysis", {}).get("ai_signature_score", 0.0)
            if boilerplate_penalty >= 0.5:
                effective_ai_prob = float(np.clip(effective_ai_prob + 0.15, 0.0, 1.0))
            effective_human_prob = float(1.0 - effective_ai_prob)

            confidence = float(np.clip(max(effective_ai_prob, effective_human_prob), 0.5, 0.99))

            if effective_ai_prob >= 0.55:
                label = "ai_generated"
            elif effective_human_prob >= 0.55:
                label = "human_written"
            else:
                label = "suspicious"

            return float(effective_human_prob), float(confidence), label

        # Heuristic fallback if transformer model was unavailable
        scores = []
        if "linguistic_analysis" in details:
            scores.append(details["linguistic_analysis"]["score"])
        if "coherence_analysis" in details:
            scores.append(details["coherence_analysis"]["score"])
        if "stylometric_analysis" in details:
            scores.append(details["stylometric_analysis"]["score"])

        if not scores:
            return 0.5, 0.0, "unknown"

        final_score = float(np.mean(scores))
        confidence = float(np.clip(abs(final_score - 0.5) * 2.0, 0.4, 0.85))

        if final_score >= 0.60:
            label = "human_written"
        elif final_score <= 0.45:
            label = "ai_generated"
        else:
            label = "suspicious"

        return float(final_score), float(confidence), label

    def _generate_nlp_explanation(self, results: Dict) -> str:
        """Generate comprehensive explanation"""
        label = results.get("label", "unknown")
        score = results.get("authenticity_score", 0)
        confidence = results.get("confidence", 0)

        explanations = []

        # Main verdict
        if label == "human_written":
            explanations.append(
                f"Text appears to be human-written (score: {score:.2f}, confidence: {confidence:.2f})."
            )
        elif label == "ai_generated":
            explanations.append(
                f"Text shows strong signs of AI generation (score: {score:.2f}, confidence: {confidence:.2f})."
            )
        else:
            explanations.append(
                f"Text shows suspicious characteristics (score: {score:.2f}, confidence: {confidence:.2f})."
            )

        # AI detection
        if "ai_text_detection" in results.get("details", {}):
            ai = results["details"]["ai_text_detection"]
            if "ai_probability" in ai and ai["ai_probability"] > 0.6:
                explanations.append(f"AI probability: {ai['ai_probability']*100:.1f}%.")

        return " ".join(explanations)

    def _generate_nlp_recommendations(self, results: Dict) -> List[str]:
        """Generate recommendations"""
        recommendations = []

        label = results.get("label", "unknown")

        if label == "ai_generated":
            recommendations.append("Text likely generated by AI (GPT, ChatGPT, etc.)")
            recommendations.append("Verify with original author or alternative sources")
        elif label == "suspicious":
            recommendations.append("Text shows mixed characteristics")
            recommendations.append("Consider additional verification")
        else:
            recommendations.append("Text appears human-written")

        return recommendations


# Singleton instance
_text_nlp_detector_instance = None


def get_text_nlp_detector() -> TextNLPDetector:
    """Get or create text NLP detector instance"""
    global _text_nlp_detector_instance
    if _text_nlp_detector_instance is None:
        _text_nlp_detector_instance = TextNLPDetector()
    return _text_nlp_detector_instance

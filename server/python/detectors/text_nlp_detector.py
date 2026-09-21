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
                    "model_name": "roberta-base-openai-detector",
                    "fallback_model": "distilbert-base-uncased-finetuned-sst-2-english",
                },
                "sentiment": {
                    "enabled": True,
                    "model_name": "cardiffnlp/twitter-roberta-base-sentiment-latest",
                },
                "ner": {
                    "enabled": True,  # RE-ENABLED: NER pipeline
                    "model_name": "dslim/bert-base-NER",  # LIGHTER model
                },
                "classification": {
                    "enabled": True,
                    "model_name": "microsoft/DialoGPT-medium",
                },
            },
            "analysis": {
                "enable_linguistic": True,
                "enable_sentiment": True,
                "enable_coherence": True,
                "enable_entities": True,
                "enable_fact_check": False,  # Disabled for performance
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

            # 1. AI-generated text detector - core model
            model_name = self.config.get("models", {}).get("ai_text_detector", {}).get("model_name", "roberta-base-openai-detector")
            try:
                self.tokenizer = AutoTokenizer.from_pretrained(model_name)
                self.model = AutoModelForSequenceClassification.from_pretrained(model_name)
                self.model.eval()
                self.models_loaded = True
                _GLOBAL_AI_TOKENIZER = self.tokenizer
                _GLOBAL_AI_MODEL = self.model
                logger.info(f"✅ AI text detector loaded: {model_name}")
            except Exception as e:
                logger.error(f"❌ Failed to load AI text detector '{model_name}': {e}")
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
            
            id2label = getattr(self.model.config, 'id2label', {0: 'Fake', 1: 'Real'})
            is_zero_fake = 'fake' in str(id2label.get(0, '')).lower()

            for chunk in chunks:
                inputs = self.tokenizer(
                    chunk, return_tensors="pt", truncation=True, max_length=512, padding=True
                )
                inputs = {k: v.to(device) for k, v in inputs.items()}

                with torch.no_grad():
                    outputs = self.model(**inputs)
                    logits = outputs.logits
                    probabilities = torch.softmax(logits, dim=1)

                    if is_zero_fake:
                        ai_p = probabilities[0][0].item()
                        human_p = probabilities[0][1].item()
                    else:
                        human_p = probabilities[0][0].item()
                        ai_p = probabilities[0][1].item()
                        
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

            # Blended AI Probability (weights peak chunks and stylistic boilerplate)
            effective_ai_prob = float(np.clip(
                (0.60 * mean_ai_prob) + (0.25 * peak_ai_prob) + (0.15 * ai_marker_penalty),
                0.0, 1.0
            ))
            effective_human_prob = float(1.0 - effective_ai_prob)

            # Perplexity calculation
            perplexity = self._calculate_perplexity(text)

            # Decision thresholds calibrated for multi-chunk transformer inference
            if effective_ai_prob >= 0.12 or (boilerplate_res["pattern_count"] >= 2 and effective_ai_prob >= 0.08):
                prediction = "FAKE"
            elif effective_human_prob >= 0.90 and boilerplate_res["pattern_count"] == 0:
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
        """Analyze linguistic patterns"""
        try:
            scores = {}

            # 1. Vocabulary richness
            scores["vocabulary_richness"] = self._analyze_vocabulary(text)

            # 2. Sentence structure
            scores["sentence_structure"] = self._analyze_sentence_structure(text)

            # 3. Repetition patterns
            scores["repetition"] = self._analyze_repetition(text)

            # 4. Transition words usage
            scores["transitions"] = self._analyze_transitions(text)

            overall_score = np.mean(list(scores.values()))

            return {
                "score": float(overall_score),
                "component_scores": {k: float(v) for k, v in scores.items()},
                "method": "linguistic_pattern_analysis",
            }

        except Exception as e:
            logger.error(f"Linguistic analysis failed: {e}")
            return {"score": 0.5, "error": str(e)}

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

    def _analyze_sentence_structure(self, text: str) -> float:
        """Analyze sentence structure variety"""
        try:
            sentences = text.split(".")
            sentences = [s.strip() for s in sentences if s.strip()]

            if len(sentences) < 3:
                return 0.5

            # Calculate sentence length variance
            lengths = [len(s.split()) for s in sentences]
            variance = np.var(lengths)

            # Human writing has varied sentence lengths
            if variance > 10:
                return 0.9
            elif variance > 5:
                return 0.7
            else:
                return 0.5
        except:
            return 0.5

    def _analyze_repetition(self, text: str) -> float:
        """Analyze repetition patterns"""
        try:
            words = text.lower().split()
            if len(words) < 10:
                return 0.5

            # Count word frequencies
            word_freq = {}
            for word in words:
                word_freq[word] = word_freq.get(word, 0) + 1

            # Calculate repetition score
            max_freq = max(word_freq.values())
            repetition_ratio = max_freq / len(words)

            # Less repetition = more human-like
            score = 1.0 - min(1.0, repetition_ratio * 5)

            return float(score)
        except:
            return 0.5

    def _analyze_transitions(self, text: str) -> float:
        """Analyze transition word usage"""
        try:
            transition_words = {
                "however",
                "therefore",
                "moreover",
                "furthermore",
                "nevertheless",
                "consequently",
                "thus",
                "hence",
                "additionally",
                "meanwhile",
                "similarly",
                "conversely",
            }

            words = text.lower().split()
            transition_count = sum(1 for word in words if word in transition_words)

            # Appropriate transition usage
            transition_ratio = transition_count / len(words) if words else 0

            # Human writing: 1-3% transitions
            if 0.01 <= transition_ratio <= 0.03:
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
            # Simplified coherence: word overlap between consecutive sentences
            coherence_scores = []

            for i in range(len(sentences) - 1):
                words1 = set(sentences[i].lower().split())
                words2 = set(sentences[i + 1].lower().split())

                if len(words1) == 0 or len(words2) == 0:
                    continue

                # Jaccard similarity
                overlap = len(words1 & words2)
                union = len(words1 | words2)
                similarity = overlap / union if union > 0 else 0

                coherence_scores.append(similarity)

            if not coherence_scores:
                return 0.5

            # Average coherence
            avg_coherence = np.mean(coherence_scores)

            # Normalize to 0-1 score
            score = min(1.0, avg_coherence * 3)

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
        """Combine all NLP analysis scores with transformer model priority"""
        # If transformer AI detector model evaluated the text, use it as primary authority
        if "ai_text_detection" in details and "score" in details["ai_text_detection"]:
            ai_details = details["ai_text_detection"]
            human_prob = float(ai_details.get("human_probability", ai_details.get("score", 0.5)))
            ai_prob = float(ai_details.get("ai_probability", 1.0 - human_prob))
            final_score = human_prob
            confidence = max(human_prob, ai_prob)
            
            if ai_prob >= 0.10:
                label = "ai_generated"
            elif human_prob >= 0.92:
                label = "human_written"
            else:
                label = "suspicious"
                
            return float(final_score), float(confidence), label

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

        if final_score >= 0.65:
            label = "human_written"
        elif final_score <= 0.40:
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

"""
HuggingFace model manager singleton.
Lazy loading, CUDA auto-detect, 600s idle unload timer.
Models: wav2vec2-base, BGE-large-en-v1.5, BGE-reranker-large, BART-large-cnn, Whisper-base.
"""
from __future__ import annotations

import logging
import os
import threading
from typing import Any, Dict, List, Optional

import numpy as np

logger = logging.getLogger(__name__)

MODELS_DIR = os.environ.get("MODELS_DIR", "./models")
IDLE_TIMEOUT = 600  # seconds


class HFModelManager:
    _instance: Optional["HFModelManager"] = None
    _lock = threading.Lock()

    @classmethod
    def instance(cls) -> "HFModelManager":
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = cls()
        return cls._instance

    def __init__(self):
        self._device = self._detect_device()
        self._models: Dict[str, Any] = {}
        self._timers: Dict[str, threading.Timer] = {}
        os.makedirs(MODELS_DIR, exist_ok=True)

    def _detect_device(self) -> str:
        try:
            import torch
            return "cuda" if torch.cuda.is_available() else "cpu"
        except ImportError:
            return "cpu"

    def _reset_idle_timer(self, key: str) -> None:
        if key in self._timers:
            self._timers[key].cancel()
        timer = threading.Timer(IDLE_TIMEOUT, self._unload_model, args=[key])
        timer.daemon = True
        timer.start()
        self._timers[key] = timer

    def _unload_model(self, key: str) -> None:
        if key in self._models:
            logger.info("Unloading idle model: %s", key)
            del self._models[key]

    # ── wav2vec2 ─────────────────────────────────────────────────────────────

    def extract_wav2vec2(self, audio: np.ndarray, sr: int = 22050) -> np.ndarray:
        key = "wav2vec2"
        if key not in self._models:
            try:
                from transformers import Wav2Vec2Processor, Wav2Vec2Model
                import torch
                processor = Wav2Vec2Processor.from_pretrained(
                    "facebook/wav2vec2-base", cache_dir=MODELS_DIR
                )
                model = Wav2Vec2Model.from_pretrained(
                    "facebook/wav2vec2-base", cache_dir=MODELS_DIR
                ).to(self._device)
                model.eval()
                self._models[key] = (processor, model)
                logger.info("Loaded wav2vec2-base on %s", self._device)
            except Exception as e:
                logger.warning("wav2vec2 load failed: %s", e)
                return self._tfidf_fallback_encode("audio_features", dim=768)

        self._reset_idle_timer(key)
        processor, model = self._models[key]
        try:
            import torch
            import librosa as _librosa
            if sr != 16000:
                audio_16k = _librosa.resample(audio, orig_sr=sr, target_sr=16000)
            else:
                audio_16k = audio
            inputs = processor(audio_16k, sampling_rate=16000, return_tensors="pt", padding=True)
            inputs = {k: v.to(self._device) for k, v in inputs.items()}
            with torch.no_grad():
                outputs = model(**inputs)
            hidden = outputs.last_hidden_state[0]  # (T, 768)
            embedding = hidden.mean(dim=0).cpu().numpy().astype(np.float32)
            return embedding
        except Exception as e:
            logger.warning("wav2vec2 extract failed: %s", e)
            return self._tfidf_fallback_encode("audio_features", dim=768)

    # ── BGE-large embeddings ─────────────────────────────────────────────────

    def encode_batch(self, texts: List[str], normalize: bool = True) -> np.ndarray:
        key = "bge_large"
        if key not in self._models:
            try:
                from sentence_transformers import SentenceTransformer
                model = SentenceTransformer(
                    "BAAI/bge-large-en-v1.5", cache_folder=MODELS_DIR, device=self._device
                )
                self._models[key] = model
                logger.info("Loaded BGE-large-en-v1.5 on %s", self._device)
            except Exception as e:
                logger.warning("BGE-large load failed: %s", e)
                return np.array([self._tfidf_fallback_encode(t, dim=1024) for t in texts])

        self._reset_idle_timer(key)
        try:
            embeddings = self._models[key].encode(texts, normalize_embeddings=normalize, batch_size=32)
            return np.array(embeddings, dtype=np.float32)
        except Exception as e:
            logger.warning("BGE encode error: %s", e)
            return np.array([self._tfidf_fallback_encode(t, dim=1024) for t in texts])

    # ── BGE-reranker ─────────────────────────────────────────────────────────

    def rerank(self, query: str, passages: List[str], top_k: int = 3) -> List[int]:
        key = "bge_reranker"
        if key not in self._models:
            try:
                from sentence_transformers import CrossEncoder
                model = CrossEncoder(
                    "BAAI/bge-reranker-large", max_length=512,
                    device=self._device
                )
                self._models[key] = model
            except Exception as e:
                logger.warning("BGE-reranker load failed: %s", e)
                return self._heuristic_rerank(query, passages, top_k)

        self._reset_idle_timer(key)
        try:
            pairs = [(query, p) for p in passages]
            scores = self._models[key].predict(pairs)
            ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
            return ranked[:top_k]
        except Exception as e:
            logger.warning("rerank error: %s", e)
            return self._heuristic_rerank(query, passages, top_k)

    def _heuristic_rerank(self, query: str, passages: List[str], top_k: int) -> List[int]:
        q_words = set(query.lower().split())
        scores = []
        for i, p in enumerate(passages):
            p_words = set(p.lower().split())
            scores.append((i, len(q_words & p_words)))
        scores.sort(key=lambda x: x[1], reverse=True)
        return [i for i, _ in scores[:top_k]]

    # ── BART summarization ───────────────────────────────────────────────────

    def summarize(self, text: str, max_length: int = 150, min_length: int = 40) -> str:
        key = "bart_cnn"
        if key not in self._models:
            try:
                from transformers import pipeline
                pipe = pipeline(
                    "summarization",
                    model="facebook/bart-large-cnn",
                    device=0 if self._device == "cuda" else -1,
                    model_kwargs={"cache_dir": MODELS_DIR},
                )
                self._models[key] = pipe
            except Exception as e:
                logger.warning("BART load failed: %s", e)
                return self._extractive_summary_fallback(text, max_length)

        self._reset_idle_timer(key)
        try:
            if len(text) < min_length:
                return text
            result = self._models[key](
                text[:1024], max_length=max_length, min_length=min_length, do_sample=False
            )
            return result[0]["summary_text"]
        except Exception as e:
            logger.warning("BART summarize error: %s", e)
            return self._extractive_summary_fallback(text, max_length)

    def _extractive_summary_fallback(self, text: str, max_chars: int) -> str:
        sentences = [s.strip() for s in text.split(".") if len(s.strip()) > 20]
        summary = ". ".join(sentences[:3])
        return summary[:max_chars]

    # ── Whisper language/speech gate ────────────────────────────────────────

    def is_likely_speech(self, audio: np.ndarray, sr: int = 22050) -> bool:
        key = "whisper"
        if key not in self._models:
            try:
                from transformers import pipeline
                pipe = pipeline(
                    "automatic-speech-recognition",
                    model="openai/whisper-base",
                    device=0 if self._device == "cuda" else -1,
                    model_kwargs={"cache_dir": MODELS_DIR},
                )
                self._models[key] = pipe
            except Exception as e:
                logger.warning("Whisper load failed: %s", e)
                return False

        self._reset_idle_timer(key)
        try:
            import librosa as _librosa
            audio_16k = _librosa.resample(audio, orig_sr=sr, target_sr=16000) if sr != 16000 else audio
            result = self._models[key](audio_16k.astype(np.float32))
            text = result.get("text", "")
            return len(text.strip()) > 3
        except Exception:
            return False

    # ── Fallback TF-IDF encode ───────────────────────────────────────────────

    def _tfidf_fallback_encode(self, text: str, dim: int = 1024) -> np.ndarray:
        words = text.lower().split()
        vec = np.zeros(dim, dtype=np.float32)
        for word in words:
            h = hash(word) % dim
            vec[h] += 1.0
        norm = np.linalg.norm(vec)
        if norm > 0:
            vec /= norm
        return vec

    def preload(self, model_keys: Optional[List[str]] = None) -> None:
        targets = model_keys or ["bge_large"]
        for key in targets:
            if key == "bge_large":
                self.encode_batch(["warmup"])
            elif key == "wav2vec2":
                self.extract_wav2vec2(np.zeros(22050, dtype=np.float32))

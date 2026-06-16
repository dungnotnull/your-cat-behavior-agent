# CLAUDE.md — Cat Behavior Agent

**Agent Name:** cat-behavior-agent  
**Tagline:** Real-time feline vocalization analysis — decode your cat's intent with ML/DL and LLM reasoning  
**Build Phase:** Phase 1 (Core Modules Complete)  
**Cluster:** G — Multimodal Behavior & Emotion AI Agents

---

## Problem Statement

Cats communicate through a rich repertoire of vocalizations — meows, purrs, chirps, hisses, growls, chatters, trills, and yowls — each encoding distinct behavioral intents. Unlike dogs, cats have developed meowing primarily as a communication channel directed at humans, making the decode challenge uniquely nuanced. Most cat owners cannot reliably distinguish a hunger meow from an affectionate trill or a pain yowl from a territorial growl. This agent captures real-time feline audio, extracts acoustic features (MFCC, F0, formants, purr-frequency band analysis), classifies 8 behavioral intents using an ensemble ML model, optionally adds MediaPipe-based postural analysis, and delivers clear natural-language owner guidance through a Claude LLM reasoning layer. The longer the agent runs, the more accurate it becomes via a continuous research paper crawler that feeds `SECOND-KNOWLEDGE-BRAIN.md`.

---

## Agent Architecture Summary

```
Microphone / Audio File
         ↓
1. AudioAnalyzer       — MFCC(40) + delta + delta2 + chroma + spectral features + F0 + formants
                         + purr-band energy (20–150 Hz) + wav2vec2-base 768-dim embedding
         ↓
2. BehaviorClassifier  — HeuristicClassifier (acoustic rule-based, 8 classes)
                         + SVMClassifier (RBF + StandardScaler)
                         + RandomForestClassifier (100 trees)
                         → Ensemble voting → ClassificationResult
         ↓
3. InterpretationEngine — BGE-large FAISS paper retrieval → BART-CNN summarize
                          → Claude INTERPRETATION_PROMPT → NL guidance
         ↓ (optional)
4. VisualAnalyzer      — MediaPipe pose proxy: ear position, tail curvature, posture score
         ↓
5. MemoryManager       — SQLite WAL: sessions / cat_profiles / behavior_patterns /
                         llm_cost_log / knowledge_hashes
         ↓
Final Output           — InterpretationResult: behavior_label + confidence + NL guidance
                         + urgency_level + breed_context
```

---

## Module List (`agent/modules/`)

| File | Description |
|------|-------------|
| `audio_analyzer.py` | Real-time audio capture + MFCC/F0/formant/purr-band feature extraction; wav2vec2 optional embedding; quality validation (RMS, duration, spectral centroid); is_likely_cat_audio heuristic |
| `behavior_classifier.py` | 8-class ensemble classifier (Heuristic + SVM + RandomForest); train_from_directory; ClassificationResult dataclass |
| `interpretation_engine.py` | BGE-large paper retrieval + BART summarization + Claude LLM interpretation prompt; safety gates for pain/distress/territorial; InterpretationResult dataclass |
| `visual_analyzer.py` | MediaPipe-based cat posture proxy: ear position heuristic, tail curvature, body posture score; VisualFeatures dataclass; graceful no-op when MediaPipe unavailable |

---

## Tools (`agent/tools/` and `tools/`)

| File | Description |
|------|-------------|
| `tools/knowledge_updater.py` | ArXiv cs.SD + cs.CV + cs.LG XML API + Semantic Scholar graph API; recency×relevance scoring; SHA256 dedup; append to SECOND-KNOWLEDGE-BRAIN.md; APScheduler weekly Sunday 02:00 |
| `tools/llm_client.py` | Unified Claude/OpenAI/Ollama client; exponential backoff 1s/2s/4s; streaming generator; PRIVACY_MODE force Ollama; cost tracking |
| `tools/hf_model_manager.py` | Singleton; wav2vec2-base, BGE-large-en-v1.5, BGE-reranker-large, BART-large-cnn, Whisper-base lazy loading; CUDA auto-detect; 600s idle unload; fallback TF-IDF encode |

---

## HuggingFace Models

| Model ID | Task | Why chosen |
|----------|------|------------|
| `facebook/wav2vec2-base` | Audio feature extraction (768-dim) | State-of-the-art self-supervised audio representation; generalizes to non-speech audio including animal vocalizations |
| `BAAI/bge-large-en-v1.5` | Text embedding for paper retrieval | Top MTEB leaderboard general-purpose embedder; SentenceTransformer-compatible |
| `BAAI/bge-reranker-large` | Cross-encoder reranking of retrieved papers | Best open reranker on BEIR benchmark; improves retrieval precision |
| `facebook/bart-large-cnn` | Abstract summarization of research papers | Pretrained on news summarization; effective for dense scientific abstracts |
| `openai/whisper-base` | Speech/language detection gate | Detect if audio is human speech vs animal vocalization |

---

## LLM API Integration

**Provider priority:** Claude (claude-opus-4-8) → OpenAI (gpt-4o) → Ollama (llama3)

**Use cases within this agent:**
- `INTERPRETATION_PROMPT`: Synthesize classification + confidence + retrieved papers → structured JSON with narrative/breed_context/guidance_steps/urgency_level/confidence_explanation
- `RESEARCH_SYNTHESIS_PROMPT`: Synthesize retrieved papers into domain context for interpretation
- Fallback: `FALLBACK_INTERPRETATIONS` dict covers all 9 response keys (8 classes + uncertain) for zero-LLM mode

---

## Knowledge Crawl Sources

| Source | Categories / Queries | Frequency |
|--------|---------------------|-----------|
| ArXiv | cs.SD, cs.CV, cs.LG | Weekly Sunday 02:00 |
| Semantic Scholar | "cat vocalization classification", "feline behavior audio", "bioacoustics deep learning", "animal sound recognition", "purr analysis" | Weekly Sunday 02:00 |
| Applied Animal Behaviour Science | Cat communication, feline cognition | Weekly via Semantic Scholar |
| Bioacoustics journal | Animal vocalization features, frequency analysis | Weekly via Semantic Scholar |

---

## Supporting Tools (`tools/`)

- **`knowledge_updater.py`** — Research paper crawl pipeline; ArXiv XML API + Semantic Scholar Graph API; SHA256 dedup via MemoryManager; append to SECOND-KNOWLEDGE-BRAIN.md knowledge log; APScheduler weekly
- **`llm_client.py`** — Unified LLM client; Claude/OpenAI/Ollama; retry with exponential backoff; streaming support; PRIVACY_MODE; per-call cost logging
- **`hf_model_manager.py`** — HuggingFace model manager singleton; lazy loading; CUDA auto-detect; 600s idle timer unload; encode/rerank/summarize/wav2vec2 extract

---

## Active Development Tasks

- [x] AudioAnalyzer: MFCC + delta + delta2 + F0 + formant + purr-band + wav2vec2
- [x] BehaviorClassifier: 8-class ensemble (Heuristic + SVM + RandomForest)
- [x] InterpretationEngine: BGE-large retrieval + BART + Claude prompt
- [x] VisualAnalyzer: MediaPipe cat posture proxy
- [x] MemoryManager: SQLite WAL 5 tables
- [x] Orchestrator: lazy module init + 8-step pipeline
- [x] knowledge_updater.py: ArXiv + Semantic Scholar + APScheduler
- [x] llm_client.py: Claude/OpenAI/Ollama + backoff + streaming
- [x] hf_model_manager.py: wav2vec2 + BGE + BART + Whisper lazy loading
- [x] agent/main.py: Click CLI + FastAPI server
- [x] config/agent_config.yaml + .env.example
- [x] docker/docker-compose.yml + Dockerfile
- [x] tests/test-scenarios.md (8 scenarios)
- [x] tests/test_agent.py (44 tests)
- [x] SECOND-KNOWLEDGE-BRAIN.md: 15 seed papers + self-update protocol

# Your Cat Behavior Agent 🐱🔊

> **Real-time feline vocalization analysis — decode your cat’s intent with ML/DL + LLM reasoning.**

[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/downloads/)
[![Tests](https://img.shields.io/badge/tests-48%2F48%20passing-brightgreen.svg)]()
[![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Docker](https://img.shields.io/badge/docker-ready-blue.svg)](docker/docker-compose.yml)

A production-grade, open-source AI agent that listens to cat vocalizations (meows, purrs, chirps, hisses, growls, yowls, trills) and tells you what your cat is likely communicating. It combines handcrafted acoustic features, ensemble ML classification, optional deep-learning embeddings, and an LLM-powered interpretation layer grounded in peer-reviewed feline bioacoustics research.

---

## Table of Contents

- [Why this exists](#why-this-exists)
- [Key capabilities](#key-capabilities)
- [Architecture](#architecture)
- [Performance targets](#performance-targets)
- [Quick start](#quick-start)
- [Installation](#installation)
- [Configuration](#configuration)
- [CLI usage](#cli-usage)
- [REST API](#rest-api)
- [Docker](#docker)
- [Knowledge base](#knowledge-base)
- [Cross-agent wiring](#cross-agent-wiring)
- [Production hardening](#production-hardening)
- [Development](#development)
- [Testing](#testing)
- [Contributing](#contributing)
- [Roadmap](#roadmap)
- [License](#license)

---

## Why this exists

Cats communicate through a rich repertoire of vocalizations, each encoding distinct behavioral intents. Unlike dogs, cats developed meowing primarily as a human-directed communication channel, making interpretation uniquely nuanced. This agent captures feline audio, extracts acoustic features, classifies intent across **8 behavioral classes**, and produces plain-language guidance for cat owners — all grounded in published research and continuously updated by a paper crawler.

---

## Key capabilities

| Capability | Status |
|------------|--------|
| 8-class behavior classification | ✅ |
| Handcrafted 144-dim acoustic features (MFCC, F0, formants, purr-band, spectral stats) | ✅ |
| Optional wav2vec2 768-dim embedding | ✅ |
| Ensemble classifier (Heuristic + SVM + RandomForest) | ✅ |
| LLM-powered interpretation (Claude → OpenAI → Ollama fallback) | ✅ |
| Research-grounded retrieval from `SECOND-KNOWLEDGE-BRAIN.md` | ✅ |
| SQLite memory: sessions, profiles, behavior patterns, cost log | ✅ |
| Weekly ArXiv + Semantic Scholar paper crawler | ✅ |
| REST API + Click CLI | ✅ |
| Prometheus `/metrics` endpoint | ✅ |
| Cross-agent sharing with dog-behavior-agent | ✅ |
| Benchmark feed for ai-benchmark-agent | ✅ |
| Docker + Docker Compose (CPU/GPU/Ollama profiles) | ✅ |
| Rotating logs + webhook alerting | ✅ |
| GitHub Actions CI/CD | ✅ |

---

## Architecture

```
Microphone / Audio File
         ↓
1. AudioAnalyzer
   • validate_audio() 3-gate quality check
   • MFCC(40) + delta + delta2
   • Chroma(12) + spectral stats(5)
   • F0 mean/std/range via librosa.pyin
   • Formant approximation via LPC
   • Purr-band energy 20–150 Hz
   • Optional wav2vec2-base 768-dim embedding
         ↓
2. BehaviorClassifier
   • HeuristicClassifier (acoustic rules, 8 classes)
   • SVMClassifier (RBF, lazy-loaded)
   • RandomForestClassifier (100 trees, lazy-loaded)
   • Weighted ensemble vote (SVM×2.0, RF×1.5, Heuristic×1.0)
         ↓
3. InterpretationEngine
   • BGE-large FAISS paper retrieval
   • BART-Large-CNN summarization (optional)
   • Claude INTERPRETATION_PROMPT → JSON narrative + guidance
   • Safety gates for pain / territorial / distress
         ↓ (optional)
4. VisualAnalyzer
   • MediaPipe pose proxy: posture score, head/tail position
   • Graceful no-op when MediaPipe unavailable
         ↓
5. MemoryManager (SQLite WAL)
   • analysis_sessions
   • cat_profiles
   • behavior_patterns
   • llm_cost_log
   • knowledge_hashes
         ↓
Final Output
   • behavior_label, confidence, urgency_level
   • narrative + actionable guidance_steps
   • breed_context + confidence_explanation
```

---

## Performance targets

| Metric | Target | Measurement |
|--------|--------|-------------|
| 8-class accuracy (SVM) | ≥ 72% | CatMeows + ESC-50 cat subset |
| 8-class accuracy (ensemble) | ≥ 80% | Weighted F1 on held-out test |
| Expected Calibration Error | ≤ 0.10 | Temperature scaling on validation |
| P95 inference latency (GPU) | ≤ 800 ms | 100-sample benchmark |
| Research papers in brain | ≥ 100 in 6 months | Count via knowledge log |

---

## Quick start

### 1. Clone and configure

```bash
git clone https://github.com/dungnotnull/your-cat-behavior-agent.git
cd your-cat-behavior-agent
cp config/.env.example config/.env
# Edit config/.env with your keys (or enable PRIVACY_MODE=true for Ollama only)
```

### 2. Run with Python

```bash
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate
pip install -r requirements.txt

python -m agent.main analyze sample_meow.wav --cat-id luna
```

### 3. Run with Docker Compose

```bash
docker compose -f docker/docker-compose.yml up -d cat-behavior-agent
# Health check
curl http://localhost:8010/health
# Metrics
curl http://localhost:8010/metrics
```

---

## Installation

### System dependencies

- Python 3.12
- ffmpeg
- libsndfile1 / libsndfile (Linux)
- portaudio (for real-time microphone capture)

On Ubuntu/Debian:

```bash
sudo apt-get update
sudo apt-get install ffmpeg libsndfile1 portaudio19-dev
```

On macOS:

```bash
brew install ffmpeg portaudio libsndfile
```

### Python dependencies

```bash
pip install -r requirements.txt
```

For development:

```bash
pip install -r requirements-dev.txt
```

---

## Configuration

Copy `config/.env.example` to `config/.env` and set the values you need:

| Variable | Purpose | Default |
|----------|---------|---------|
| `ANTHROPIC_API_KEY` | Primary LLM provider | empty |
| `OPENAI_API_KEY` | Fallback LLM provider | empty |
| `PRIVACY_MODE` | Force Ollama only, no cloud API | `false` |
| `OLLAMA_BASE_URL` | Local Ollama endpoint | `http://localhost:11434` |
| `USE_WAV2VEC2` | Enable wav2vec2 embedding (~2 GB RAM) | `false` |
| `HF_TOKEN` | HuggingFace token for gated models | empty |
| `AI_BENCHMARK_AGENT_URL` | Feed sessions to ai-benchmark-agent | empty |
| `ALERT_WEBHOOK_URL` | Webhook for ERROR-level alerts | empty |
| `LOG_DIR` | Rotating log directory | `./logs` |
| `DISABLE_BART` | Skip BART summarization (offline/headless) | `false` |

YAML configuration lives in `config/agent_config.yaml`.

---

## CLI usage

```bash
# Analyze an audio file
python -m agent.main analyze audio.wav --cat-id luna

# Record from microphone
python -m agent.main listen --duration 3 --cat-id luna

# Create / update a cat profile
python -m agent.main profile luna --name Luna --breed "Siamese" --age 3 --sex female --neutered

# Show history for a cat
python -m agent.main history luna

# Trigger knowledge update
python -m agent.main update-knowledge

# Show LLM cost report
python -m agent.main cost-report

# Start REST API server
python -m agent.main serve --host 0.0.0.0 --port 8010 --start-scheduler
```

---

## REST API

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/` | GET | Agent info |
| `/health` | GET | Health check |
| `/docs` | GET | OpenAPI docs |
| `/api/v1/analyze/file` | POST | Analyze audio file path |
| `/api/v1/analyze/upload` | POST | Upload audio file (multipart) |
| `/api/v1/analyze/microphone` | POST | Record from mic and analyze |
| `/api/v1/cats/profile` | POST | Create/update cat profile |
| `/api/v1/cats/{cat_id}/profile` | GET | Get cat profile |
| `/api/v1/cats/{cat_id}/sessions` | GET | List analysis sessions |
| `/api/v1/knowledge/update` | POST | Run paper crawler |
| `/api/v1/shared/knowledge` | GET | Papers for sibling agents |
| `/api/v1/shared/knowledge/export` | POST | Export shared knowledge file |
| `/api/v1/stats` | GET | Database stats |
| `/api/v1/cost` | GET | LLM cost summary |
| `/metrics` | GET | Prometheus metrics |

### Example: analyze upload

```bash
curl -X POST "http://localhost:8010/api/v1/analyze/upload?cat_id=luna" \
  -F "file=@sample_meow.wav"
```

### Example response

```json
{
  "session_id": "...",
  "is_valid": true,
  "behavior_label": "hunger_food_request",
  "confidence": 0.76,
  "urgency_level": "low",
  "narrative": "Your cat is likely requesting food...",
  "guidance_steps": [...],
  "llm_provider": "claude"
}
```

---

## Docker

### CPU-only

```bash
docker compose -f docker/docker-compose.yml up -d cat-behavior-agent
```

### GPU profile (wav2vec2 enabled)

```bash
docker compose -f docker/docker-compose.yml --profile gpu up -d cat-behavior-agent-gpu
```

### With local Ollama

```bash
docker compose -f docker/docker-compose.yml --profile ollama up -d
```

The compose file sets resource limits, log rotation, and healthchecks out of the box.

---

## Knowledge base

`SECOND-KNOWLEDGE-BRAIN.md` is the living research brain. It starts with 15 foundational papers and is updated weekly by `tools/knowledge_updater.py` from:

- ArXiv `cs.SD`, `cs.CV`, `cs.LG` (5 domain queries)
- Semantic Scholar graph API (5 domain queries)

New papers are scored by **60% recency + 40% keyword relevance**, deduplicated via SHA256, and appended to the markdown table.

---

## Cross-agent wiring

This agent is part of **Cluster G — Multimodal Behavior & Emotion AI Agents**.

| Sibling | Folder | Integration |
|---------|--------|-------------|
| dog-behavior-agent | 9 | `GET /api/v1/shared/knowledge` + `POST /api/v1/shared/knowledge/export` |
| dockprom-enhanced | 14 | `/metrics` Prometheus endpoint |
| ai-benchmark-agent | 22 | `tools/benchmark_feed.py` with SQLite retry queue |

See:

- `docs/CROSS_AGENT_INTEGRATION.md`
- `docs/PRODUCTION_CHECKLIST.md`

---

## Production hardening

- ✅ Rotating 10 MB logs (`logs/cat_behavior_agent.log`, `logs/cat_behavior_agent.errors.log`)
- ✅ Webhook alerting for ERROR+ records
- ✅ Docker non-root user, healthcheck, resource limits
- ✅ Docker Compose log rotation (`max-size: 100m`, `max-file: 5`)
- ✅ SQLite WAL mode + checkpoint on shutdown
- ✅ Graceful degradation when models/APIs are unavailable
- ✅ CI/CD via `.github/workflows/ci.yml`: lint, format, test, Docker build & push to GHCR

---

## Development

```bash
# Install dev dependencies
pip install -r requirements-dev.txt

# Run tests
pytest tests/test_agent.py -q

# Lint
flake8 agent tools tests --count --max-line-length=120 --statistics
black --check agent tools tests
```

---

## Testing

- 48 automated unit/integration tests in `tests/test_agent.py`
- 8 scenario-based tests in `tests/test-scenarios.md`

Run the suite offline (no model downloads):

```bash
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export USE_WAV2VEC2=false
export PRIVACY_MODE=true
export DISABLE_BART=true
pytest tests/test_agent.py -q
```

---

## Contributing

1. Fork the repository.
2. Create a feature branch.
3. Add tests for new behavior.
4. Run `pytest` and `flake8`.
5. Submit a pull request.

Please keep the codebase dummy-code-free, add real production-grade implementations, and update `PROJECT-DEVELOPMENT-PHASE-TRACKING.md` when completing tasks.

---

## Roadmap

| Phase | Status |
|-------|--------|
| 0. Research & Architecture | ✅ |
| 1. Core Agent Modules | ✅ |
| 2. Orchestrator + Quality Gates | ✅ |
| 3. HuggingFace Model Integration | ✅ |
| 4. LLM API Integration | ✅ |
| 5. SECOND-KNOWLEDGE-BRAIN Pipeline | ✅ |
| 6. Docker + Testing | ✅ |
| 7. Cross-Agent Wiring & Deployment | ✅ |

---

## License

MIT License — see `LICENSE` for details.

---

## Acknowledgments

Built with:

- [librosa](https://librosa.org/) — audio feature extraction
- [scikit-learn](https://scikit-learn.org/) — SVM / RandomForest
- [HuggingFace Transformers](https://huggingface.co/docs/transformers) — wav2vec2, BART, Whisper
- [SentenceTransformers](https://www.sbert.net/) — BGE embeddings & reranker
- [Anthropic Claude](https://www.anthropic.com/) / [OpenAI](https://openai.com/) / [Ollama](https://ollama.com/) — LLM reasoning
- [FastAPI](https://fastapi.tiangolo.com/) — REST API

Research foundation drawn from CatMeows, ESC-50, McComb et al. 2009, Schötz 2016, and the broader feline bioacoustics literature captured in `SECOND-KNOWLEDGE-BRAIN.md`.

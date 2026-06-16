# PROJECT-detail.md — Cat Behavior Agent

## Executive Summary

The Cat Behavior Agent is a real-time multimodal AI system that decodes feline vocalizations into actionable behavioral insights for cat owners. It captures audio (or accepts audio files), extracts a rich acoustic feature vector including MFCC coefficients, F0 pitch, formant frequencies, spectral statistics, and a unique purr-band energy analysis (20–150 Hz), then classifies the input into one of 8 behavioral intent categories using an ensemble ML pipeline. A Claude LLM reasoning layer synthesizes classification outputs with retrieved research papers to produce natural-language guidance tailored to the specific cat's context. An optional visual analysis layer adds postural cues via MediaPipe.

**Problem Statement:** Cats produce distinct vocalization patterns encoding hunger, affection, fear, territorial aggression, mating signals, pain, play intent, and curiosity — yet most owners cannot reliably decode these signals. Misread cues lead to delayed veterinary care (pain/distress), inappropriate feeding, and missed bonding opportunities. This agent provides an always-available, evidence-grounded interpretation layer.

---

## Target Users & Use Cases

| User | Trigger | Agent Output |
|------|---------|-------------|
| Cat owner (home) | Cat meows persistently at 3 AM | "hunger/food_request — medium confidence. Likely requesting food. Check feeding schedule." |
| Cat owner (new kitten) | Kitten chirps at window | "curiosity/exploration — high confidence. Curious about outdoor movement. Safe to allow." |
| Veterinary technician | Cat hisses during exam | "distress/fear — high confidence. HIGH urgency: proceed slowly, reduce handling stress." |
| Multi-cat household | Deep yowl at night | "territorial_warning — high confidence. Possible inter-cat tension. Separate spaces advised." |
| Cat rescue volunteer | Recording from shelter cat | Batch analysis via audio file upload endpoint |

---

## Agent Architecture

```
Microphone Input / Audio File
          │
          ▼
┌─────────────────────────────────────────────────────┐
│  Step 1: Audio Capture & Quality Validation         │
│  AudioAnalyzer.validate_audio()                     │
│  Gates: RMS > 0.001, duration > 0.1s,               │
│         spectral_centroid 100–8000 Hz               │
└─────────────────────┬───────────────────────────────┘
                      │ pass
          ▼
┌─────────────────────────────────────────────────────┐
│  Step 2: is_likely_cat_audio() heuristic            │
│  F0 range 200–1500 Hz, purr-band energy check,      │
│  spectral centroid heuristic                        │
└─────────────────────┬───────────────────────────────┘
                      │ score > 0.2
          ▼
┌─────────────────────────────────────────────────────┐
│  Step 3: Feature Extraction                         │
│  MFCC(40) + Δ + ΔΔ (120 dims)                       │
│  + chroma (12) + spectral stats (5)                 │
│  + F0 mean/std/range (3)                            │
│  + formant F1/F2 approx (2)                         │
│  + purr_band_energy (1) + purr_detected (1)         │
│  = 144-dim handcrafted feature vector               │
│  + optional wav2vec2-base 768-dim                   │
│  = up to 912-dim full vector                        │
└─────────────────────┬───────────────────────────────┘
          ▼
┌─────────────────────────────────────────────────────┐
│  Step 4: BehaviorClassifier Ensemble                │
│  HeuristicClassifier (acoustic rule-based)          │
│  × 1.0 weight                                       │
│  SVMClassifier (RBF kernel, StandardScaler)         │
│  × 2.0 weight                                       │
│  RandomForestClassifier (100 trees)                 │
│  × 1.5 weight                                       │
│  → Weighted softmax → ClassificationResult          │
└─────────────────────┬───────────────────────────────┘
          ▼
┌─────────────────────────────────────────────────────┐
│  Step 5: Safety Gate                                │
│  pain confidence > 0.60 → urgency = HIGH            │
│  + vet warning appended                             │
│  territorial_warning confidence > 0.65 →            │
│  urgency = HIGH + safety note                       │
└─────────────────────┬───────────────────────────────┘
          ▼
┌─────────────────────────────────────────────────────┐
│  Step 6: InterpretationEngine                       │
│  _load_papers_from_brain() → BGE-large FAISS        │
│  → top-3 relevant papers → BART-CNN summarize       │
│  → Claude INTERPRETATION_PROMPT (JSON output)       │
│  → InterpretationResult                             │
└─────────────────────┬───────────────────────────────┘
          ▼ (optional)
┌─────────────────────────────────────────────────────┐
│  Step 7: VisualAnalyzer                             │
│  MediaPipe pose proxy: ear proxy, tail proxy,       │
│  body posture score, motion intensity               │
└─────────────────────┬───────────────────────────────┘
          ▼
┌─────────────────────────────────────────────────────┐
│  Step 8: MemoryManager.save_session()               │
│  SQLite: session_id / behavior_label / confidence   │
│  / feature_dims / llm_provider / urgency_level      │
└─────────────────────────────────────────────────────┘
          │
          ▼
     InterpretationResult
     (narrative / breed_context / guidance_steps /
      urgency_level / confidence_explanation)
```

---

## Full Module Catalog

### `agent/modules/audio_analyzer.py`
**Class:** `AudioAnalyzer`  
**Responsibility:** Full audio feature extraction pipeline for feline vocalization analysis  
**Inputs:** Audio file path (str) or numpy array (float32, sr=22050)  
**Outputs:** `AudioFeatures` dataclass (feature_vector, f0_mean, f0_std, purr_detected, purr_band_energy, is_valid, quality_score, heuristic_cat_score)  
**Key methods:**
- `analyze_file(path)` → AudioFeatures (loads via librosa, extracts all features)
- `analyze_microphone(duration, sr)` → AudioFeatures (sounddevice capture)
- `validate_audio(y, sr)` → tuple(bool, str) — 3 quality gates: RMS > 0.001, duration > 0.1s, spectral_centroid 100–8000 Hz
- `is_likely_cat_audio(y, sr)` → float 0.0–1.0 — heuristic score: F0 range 200–1500 Hz, purr-band energy, spectral centroid 800–3000 Hz
- `_extract_mfcc(y, sr)` → np.ndarray (120-dim: MFCC40 + Δ + ΔΔ)
- `_extract_f0(y, sr)` → tuple(mean, std, range) — librosa.yin() pitch tracking
- `_extract_formants_approx(y, sr)` → tuple(F1, F2) — LPC-based approximation
- `_analyze_purr_band(y, sr)` → tuple(energy, detected) — bandpass 20–150 Hz, detect periodic pattern
- `to_full_vector()` → np.ndarray — concatenate handcrafted (144-dim) + optional wav2vec2 (768-dim)

**Quality gate:** RMS > 0.001 AND duration > 0.1s AND spectral_centroid in [100, 8000] Hz  
**HF models used:** `facebook/wav2vec2-base` (optional 768-dim embedding via HFModelManager)

---

### `agent/modules/behavior_classifier.py`
**Class:** `BehaviorClassifier`  
**Responsibility:** 8-class feline behavioral intent classification via ensemble of 3 classifiers  
**Inputs:** `AudioFeatures` (handcrafted 144-dim vector)  
**Outputs:** `ClassificationResult` dataclass  
**Classes:**
1. `hunger_food_request` — persistent, rising-tone meow; mid-range F0 200–500 Hz
2. `affection_greeting` — short trill/chirp; high F0 > 600 Hz; low purr-band energy
3. `distress_fear` — rapid repetitive meow or wail; high spectral centroid; high RMS variance
4. `territorial_warning` — growl/yowl; very low F0 < 300 Hz; sustained duration; high low-freq energy
5. `mating_call` — long wailing yowl; cyclical F0 modulation; sustained > 2s
6. `pain` — unusual sharp cry or silent after vocalization; high RMS spike; atypical spectral profile
7. `play_solicitation` — chirp/chatter pattern; mid-high F0; short burst + pause rhythm
8. `curiosity_exploration` — trill/chirrup; rising F0 trajectory; moderate energy

**Key methods:**
- `classify(features)` → ClassificationResult
- `train_from_directory(audio_dir, labels_csv)` — batch AudioAnalyzer + pickle save
- `get_behavior_description(label)` → str (ethological one-liner)
- `_heuristic_classify(features)` → dict[class→probability]
- `_svm_classify(features)` → dict[class→probability] (lazy-loaded from disk)
- `_rf_classify(features)` → dict[class→probability] (lazy-loaded from disk)
- `_ensemble_vote(h, s, r)` → dict[class→probability] (weights: SVM×2.0, RF×1.5, heuristic×1.0)

---

### `agent/modules/interpretation_engine.py`
**Class:** `InterpretationEngine`  
**Responsibility:** Synthesize classification + research papers → natural language owner guidance via LLM  
**Inputs:** ClassificationResult + AudioFeatures + optional cat profile dict  
**Outputs:** `InterpretationResult` dataclass  
**Key methods:**
- `interpret(classification, features, cat_profile)` → InterpretationResult
- `_load_papers_from_brain()` → list[dict] — markdown table parser on SECOND-KNOWLEDGE-BRAIN.md
- `_retrieve_relevant_context(label, confidence)` → str — BGE-large cosine search top-3 papers + BART summarization
- `format_result(result)` → str — ASCII box display with probability bar chart
- `_parse_json_response(text)` → dict — regex fence strip + json.loads fallback

**INTERPRETATION_PROMPT output schema:** `{narrative, breed_context, guidance_steps, urgency_level, confidence_explanation}`  
**Safety gates:**
- pain confidence > 0.60 → urgency = "high" + append vet warning
- territorial_warning confidence > 0.65 → urgency = "high" + safety note
- distress_fear confidence > 0.70 → urgency = "medium" + environmental check

**FALLBACK_INTERPRETATIONS:** all 9 keys (8 classes + "uncertain") with templated guidance

---

### `agent/modules/visual_analyzer.py`
**Class:** `VisualAnalyzer`  
**Responsibility:** Optional cat body posture analysis from image/video frames  
**Inputs:** PIL Image or numpy array (BGR)  
**Outputs:** `VisualFeatures` dataclass  
**Key methods:**
- `analyze_image(image)` → VisualFeatures
- `analyze_video_frame(frame)` → VisualFeatures
- `analyze_video_file(video_path)` → list[VisualFeatures]
- `_analyze_frame(frame)` → dict — MediaPipe pose proxy: nose y-coord for head position, motion velocity, y-range for posture score
- `is_available()` → bool — graceful MediaPipe availability check
- `VisualFeatures` fields: posture_score, motion_intensity, estimated_head_position, estimated_tail_position, landmark_count, confidence

---

## HuggingFace Model Selection

| Model | Task | MTEB/Benchmark | Why over alternatives |
|-------|------|----------------|----------------------|
| facebook/wav2vec2-base | Audio feature extraction | SUPERB benchmark SOTA 2021 | Self-supervised; generalizes to non-speech; proven on animal vocalizations |
| BAAI/bge-large-en-v1.5 | Text embedding | MTEB #2 overall (1024-dim) | Best open dense retriever; outperforms OpenAI ada-002 on BEIR |
| BAAI/bge-reranker-large | Cross-encoder reranking | BEIR NDCG@10 0.637 with hybrid | Best open cross-encoder; improves P@1 by ~15pp over bi-encoder alone |
| facebook/bart-large-cnn | Summarization | ROUGE-2 21.28 on CNN/DM | Fast, accurate abstractive summarizer for dense scientific text |
| openai/whisper-base | Speech/language detection | WER 8.8% multilingual | Used only as vocalization type gate; base model sufficient |

---

## LLM API Integration Spec

**Provider chain:** `claude-opus-4-8` → `gpt-4o` → `llama3` (Ollama)  

**Prompt templates:**

```
INTERPRETATION_PROMPT (system):
You are a feline ethology expert trained in cat behavior science, 
bioacoustics, and companion animal welfare. Given a behavioral 
classification result and relevant research context, provide 
evidence-grounded interpretation and practical owner guidance.
Output JSON: {
  "narrative": "<2-3 sentence plain-language explanation>",
  "breed_context": "<breed-specific behavioral context if known>",
  "guidance_steps": ["<step 1>", "<step 2>", "<step 3>"],
  "urgency_level": "low|medium|high",
  "confidence_explanation": "<why this classification, what might be wrong>"
}
```

**Token budget estimates:**
- INTERPRETATION_PROMPT: ~800 tokens input / ~400 tokens output
- RESEARCH_SYNTHESIS_PROMPT: ~1200 tokens input / ~300 tokens output

---

## E2E Execution Flow

```
1. AudioAnalyzer.analyze_file(path) OR analyze_microphone(duration)
2. validate_audio() → if fail: return error with reason
3. is_likely_cat_audio() → if score < 0.20: warn user (not typical cat audio)
4. _extract_all_features() → 144-dim handcrafted vector + optional wav2vec2 768-dim
5. BehaviorClassifier.classify(features)
   5a. _heuristic_classify() — rule-based acoustic analysis
   5b. _svm_classify() — if model file exists; else skip
   5c. _rf_classify() — if model file exists; else skip
   5d. _ensemble_vote() → ClassificationResult
6. Safety gate check → adjust urgency_level if pain/territorial/distress
7. InterpretationEngine.interpret(classification, features)
   7a. _load_papers_from_brain() → paper list
   7b. _retrieve_relevant_context() → BGE-large top-3 + BART summary
   7c. LLM API INTERPRETATION_PROMPT → JSON response
   7d. _parse_json_response() → InterpretationResult
8. VisualAnalyzer.analyze_image() [optional, if image_path provided]
9. MemoryManager.save_session() → SQLite persist
10. Return InterpretationResult
```

**Error handling:**
- Audio file not found → AudioFeatures(is_valid=False, error="file_not_found")
- LLM API all fail → FALLBACK_INTERPRETATIONS[label]
- HuggingFace model unavailable → TF-IDF fallback for embeddings; skip wav2vec2

---

## SECOND-KNOWLEDGE-BRAIN.md Integration

- **Sources:** ArXiv cs.SD, cs.CV, cs.LG; Semantic Scholar "cat vocalization", "feline behavior audio", "bioacoustics"
- **Crawl config:** Weekly Sunday 02:00 (APScheduler)
- **Dedup strategy:** SHA256(title+DOI) via `MemoryManager.is_known_paper()`
- **Update log:** ISO date-stamped entries in knowledge log section

---

## Quality Gates

| Gate | Threshold | Action if fail |
|------|-----------|----------------|
| Audio RMS | > 0.001 | Return invalid; prompt user to re-record |
| Duration | > 0.1s | Return invalid; need longer sample |
| Spectral centroid | 100–8000 Hz | Warn: possibly not cat audio |
| Cat audio heuristic | score > 0.20 | Warn user: not confident this is cat audio |
| Classifier confidence | > 0.40 | Return "uncertain" label |
| LLM response JSON | valid JSON with all required keys | Use FALLBACK_INTERPRETATIONS |
| Safety gate (pain) | confidence > 0.60 | Force urgency=high + vet message |
| Safety gate (territorial) | confidence > 0.65 | Force urgency=high + safety note |

---

## Test Scenarios (Summary)

1. Golden path: hunger meow → hunger_food_request with high confidence
2. Pain distress safety gate: sharp cry → pain detected → urgency=high + vet warning
3. Silent audio quality gate: near-silent file → RMS fail → invalid result
4. All LLM providers down: fallback to FALLBACK_INTERPRETATIONS dict
5. Cat profile tracking: same cat over 30 days, pattern evolution tracked in SQLite
6. ArXiv dedup: second crawl call produces 0 new papers for already-seen DOIs
7. Visual analysis integration: image path → VisualFeatures → appended to output
8. REST API: POST /api/v1/analyze/upload → JSON InterpretationResult

---

## Key Design Decisions

1. **Purr-band analysis (20–150 Hz)** is cat-specific and not present in dog agent — added as distinct feature dimension since purring is a unique health/contentment indicator
2. **F0 extraction via librosa.yin()** for meow sub-classification: rising tone = food request, falling tone = distress
3. **Formant approximation via LPC** for meow typology — F1/F2 ratio distinguishes meow subtypes
4. **SVM × 2.0 ensemble weight** over Random Forest × 1.5 because SVM has better generalization on small audio datasets
5. **Separate `uncertain` fallback** for classifier confidence < 0.40 — avoids misleading the owner with a wrong confident label
6. **MediaPipe proxy posture** rather than custom cat skeleton model — MediaPipe human pose is available and provides useful approximate signals for body extension/posture
7. **Local SQLite over cloud DB** — cat behavior data is personal/sensitive; SQLite WAL provides concurrency without external dependencies

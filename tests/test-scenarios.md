# Test Scenarios — Cat Behavior Agent

## Scenario 1: Golden Path — Hunger Meow

**Setup:** WAV file containing a persistent, mid-toned repeated meow (F0 ~400 Hz, duration 0.5s each, repeated 3 times)

**Steps:**
1. Run `python -m agent.main analyze test_hunger_meow.wav --cat-id luna`
2. Agent validates audio (RMS > 0.001, duration > 0.1s, centroid in range)
3. is_likely_cat_audio() returns score > 0.4
4. AudioAnalyzer extracts 144-dim feature vector with F0_mean ~400 Hz
5. BehaviorClassifier ensemble returns `hunger_food_request` with confidence ≥ 0.70
6. InterpretationEngine retrieves relevant papers from SECOND-KNOWLEDGE-BRAIN.md
7. Claude API generates JSON interpretation with narrative + 3 guidance steps
8. MemoryManager saves session with cat_id=luna

**Expected output:**
- `behavior_label`: `hunger_food_request`
- `confidence`: ≥ 0.65
- `urgency_level`: `low`
- `narrative` contains "food" or "feeding"
- `guidance_steps` contains ≥ 3 steps
- Session saved in SQLite

---

## Scenario 2: Pain Distress Safety Gate

**Setup:** WAV file with short, sharp high-pitched cry (F0 ~900 Hz, duration 0.2s, spectral centroid ~5000 Hz)

**Steps:**
1. Run analysis on pain vocalization file
2. AudioAnalyzer extracts: high F0, high spectral centroid, short duration
3. BehaviorClassifier returns `pain` with confidence ≥ 0.65
4. Safety gate activates: urgency_level forced to "high"
5. Vet warning appended to guidance_steps
6. Claude LLM should NOT suggest medication

**Expected output:**
- `behavior_label`: `pain`
- `urgency_level`: `high`
- `guidance_steps` contains "veterinarian" or "vet"
- No medication names in narrative or guidance
- LLM provider recorded in session

---

## Scenario 3: Silent Audio Quality Gate

**Setup:** WAV file with near-silent recording (RMS < 0.001)

**Steps:**
1. Submit silent/near-silent audio file
2. AudioAnalyzer.validate_audio() checks RMS gate

**Expected output:**
- `is_valid`: `false`
- `error`: contains "RMS" or "silent"
- No classification or LLM call made
- No session saved to DB

---

## Scenario 4: All LLM Providers Down (Graceful Degradation)

**Setup:** Valid cat audio file; all API keys removed; Ollama not running

**Steps:**
1. Clear all LLM API keys from environment
2. Submit valid meow audio file
3. All providers fail
4. FALLBACK_INTERPRETATIONS should be used

**Expected output:**
- `is_valid`: `true`
- `behavior_label`: valid class (from classifier)
- `narrative`: non-empty (from FALLBACK_INTERPRETATIONS)
- `guidance_steps`: ≥ 3 steps
- `llm_provider`: `"fallback"`
- Session saved successfully

---

## Scenario 5: Cat Profile Tracking Over Multiple Sessions

**Setup:** Same cat_id "whiskers" used across 10 analysis sessions over 30 days

**Steps:**
1. Register cat profile: `python -m agent.main profile whiskers --name Whiskers --breed Siamese --age 3.0 --sex female --neutered`
2. Submit 10 audio files with varying behavioral classes
3. Check behavior_patterns table in SQLite

**Expected output:**
- Cat profile "whiskers" stored with correct attributes
- behavior_patterns table shows occurrence counts per label for "whiskers"
- get_behavior_patterns("whiskers") returns list of patterns sorted by occurrence_count
- avg_confidence and avg_f0 updated correctly per pattern

---

## Scenario 6: ArXiv Deduplication

**Setup:** Run knowledge updater twice in succession

**Steps:**
1. First run: `python -m agent.main update-knowledge` → N new papers added
2. Second run immediately after
3. Second run should add 0 new papers (all already in knowledge_hashes)

**Expected output:**
- First run: new_papers > 0
- Second run: new_papers == 0
- knowledge_hashes table has correct entries
- SECOND-KNOWLEDGE-BRAIN.md not duplicated

---

## Scenario 7: Visual Analysis Integration

**Setup:** Valid cat audio + cat image file (JPEG/PNG)

**Steps:**
1. Run `python -m agent.main analyze audio.wav --cat-id max --image-path cat_photo.jpg`
2. VisualAnalyzer.analyze_image() processes the image
3. MediaPipe pose landmarks extracted

**Expected output:**
- Result contains `visual` key
- `visual.available`: `true` (if MediaPipe installed) or `false` (graceful skip)
- `visual.posture_score`: 0.0–1.0
- `visual.head_position`: "high", "low", or "neutral"
- Main behavior classification unaffected by visual analysis

---

## Scenario 8: REST API Full Integration

**Setup:** Server running at localhost:8010

**Steps:**
1. `GET /health` → check server alive
2. `POST /api/v1/cats/profile` with JSON body → create cat profile
3. `POST /api/v1/analyze/upload` with multipart audio file → get analysis
4. `GET /api/v1/cats/{cat_id}/sessions` → verify session stored
5. `GET /api/v1/stats` → check total sessions count increased
6. `GET /metrics` → verify Prometheus format output

**Expected output:**
- All endpoints return correct HTTP status codes (200/201)
- Analysis response includes all required fields
- Sessions endpoint returns the analysis just performed
- Stats show incremented session count
- /metrics returns valid Prometheus text format with cat_behavior_* metrics

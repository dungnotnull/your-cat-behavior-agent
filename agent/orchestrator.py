
"""
CatBehaviorOrchestrator: core decision loop for the cat behavior agent.
Lazy module initialization, 8-step analysis pipeline, cross-agent wiring,
and Prometheus-compatible metrics.
"""
from __future__ import annotations

import logging
import os
import time
import uuid
from typing import Any, Dict, Optional

logger = logging.getLogger(__name__)


class CatBehaviorOrchestrator:
    def __init__(self, config: Optional[Dict[str, Any]] = None):
        self._config = config or {}
        self._audio_analyzer = None
        self._classifier = None
        self._interpreter = None
        self._visual_analyzer = None
        self._memory = None
        self._llm = None
        self._hf = None
        self._knowledge_updater = None
        self._scheduler = None
        self._counters = {
            "sessions_total": 0,
            "errors_total": 0,
            "audio_invalid_total": 0,
            "low_cat_score_total": 0,
            "pain_detections_total": 0,
            "high_urgency_total": 0,
            "behavior_label_total": {},
        }
        self._latency_count = 0
        self._latency_sum_ms = 0.0

    # ?????? Lazy module init ????????????????????????????????????????????????????????????????????????????????????????????????????????????????????????????????????????????????????????????????????????????????????????????????

    def _get_audio_analyzer(self):
        if self._audio_analyzer is None:
            from agent.modules.audio_analyzer import AudioAnalyzer
            use_wav2vec2 = os.environ.get("USE_WAV2VEC2", "false").lower() == "true"
            self._audio_analyzer = AudioAnalyzer(use_wav2vec2=use_wav2vec2)
        return self._audio_analyzer

    def _get_classifier(self):
        if self._classifier is None:
            from agent.modules.behavior_classifier import BehaviorClassifier
            svm_path = self._config.get("svm_model_path", "models/cat_svm.pkl")
            rf_path = self._config.get("rf_model_path", "models/cat_rf.pkl")
            self._classifier = BehaviorClassifier(svm_path, rf_path)
        return self._classifier

    def _get_interpreter(self):
        if self._interpreter is None:
            from agent.modules.interpretation_engine import InterpretationEngine
            brain_path = self._config.get("brain_path", "SECOND-KNOWLEDGE-BRAIN.md")
            self._interpreter = InterpretationEngine(brain_path, self._get_memory())
        return self._interpreter

    def _get_visual_analyzer(self):
        if self._visual_analyzer is None:
            from agent.modules.visual_analyzer import VisualAnalyzer
            self._visual_analyzer = VisualAnalyzer()
        return self._visual_analyzer

    def _get_memory(self):
        if self._memory is None:
            from agent.memory.memory_manager import MemoryManager
            db_path = self._config.get("db_path", "data/cat_behavior.db")
            self._memory = MemoryManager(db_path)
        return self._memory

    def _get_knowledge_updater(self):
        if self._knowledge_updater is None:
            try:
                from tools.knowledge_updater import KnowledgeUpdater
                self._knowledge_updater = KnowledgeUpdater(self._get_memory())
            except Exception as e:
                logger.warning("KnowledgeUpdater unavailable: %s", e)
        return self._knowledge_updater

    def _get_benchmark_feed(self):
        try:
            from tools.benchmark_feed import BenchmarkFeed
            return BenchmarkFeed(self._get_memory())
        except Exception as e:
            logger.debug("BenchmarkFeed unavailable: %s", e)
            return None

    def _record_counter(self, name: str, label: Optional[str] = None) -> None:
        if name == "behavior_label_total" and label:
            self._counters["behavior_label_total"][label] = self._counters["behavior_label_total"].get(label, 0) + 1
        else:
            self._counters[name] = self._counters.get(name, 0) + 1

    # ?????? Core pipeline ????????????????????????????????????????????????????????????????????????????????????????????????????????????????????????????????????????????????????????????????????????

    def analyze_file(
        self,
        audio_path: str,
        cat_id: Optional[str] = None,
        image_path: Optional[str] = None,
    ) -> Dict[str, Any]:
        start = time.perf_counter()
        session_id = str(uuid.uuid4())
        logger.info("[%s] Analyzing file: %s", session_id, audio_path)
        self._record_counter("sessions_total")

        try:
            # Step 1: Extract audio features
            analyzer = self._get_audio_analyzer()
            features = analyzer.analyze_file(audio_path)

            # Step 2: Quality gate
            if not features.is_valid:
                self._record_counter("errors_total")
                self._record_counter("audio_invalid_total")
                return {
                    "session_id": session_id,
                    "error": features.error,
                    "is_valid": False,
                }

            # Step 3: Cat audio heuristic check
            if features.heuristic_cat_score < 0.20:
                self._record_counter("low_cat_score_total")
                logger.warning("[%s] Low cat audio score: %.2f", session_id, features.heuristic_cat_score)

            # Step 4: Classify behavior
            classifier = self._get_classifier()
            classification = classifier.classify(features)
            self._record_counter("behavior_label_total", label=classification.behavior_label)
            if classification.behavior_label == "pain":
                self._record_counter("pain_detections_total")

            # Step 5: Load cat profile if available
            cat_profile = None
            if cat_id:
                cat_profile = self._get_memory().get_cat_profile(cat_id)

            # Step 6: Interpret classification
            interpreter = self._get_interpreter()
            interpretation = interpreter.interpret(classification, features, cat_profile)
            if interpretation.urgency_level == "high":
                self._record_counter("high_urgency_total")

            # Step 7: Optional visual analysis
            visual_features = None
            if image_path and os.path.exists(image_path):
                try:
                    from PIL import Image
                    img = Image.open(image_path)
                    visual_features = self._get_visual_analyzer().analyze_image(img)
                except Exception as e:
                    logger.debug("Visual analysis skipped: %s", e)

            # Step 8: Save to memory
            try:
                self._get_memory().save_session(
                    session_id=session_id,
                    features=features,
                    classification=classification,
                    interpretation=interpretation,
                    cat_id=cat_id,
                    audio_path=audio_path,
                )
            except Exception as e:
                logger.warning("Session save failed: %s", e)

            result = {
                "session_id": session_id,
                "is_valid": True,
                "behavior_label": classification.behavior_label,
                "confidence": classification.confidence,
                "secondary_label": classification.secondary_label,
                "secondary_confidence": classification.secondary_confidence,
                "all_probabilities": classification.all_probabilities,
                "urgency_level": interpretation.urgency_level,
                "narrative": interpretation.narrative,
                "breed_context": interpretation.breed_context,
                "guidance_steps": interpretation.guidance_steps,
                "confidence_explanation": interpretation.confidence_explanation,
                "llm_provider": interpretation.llm_provider,
                "audio": {
                    "f0_mean": features.f0_mean,
                    "purr_detected": features.purr_detected,
                    "purr_band_energy": features.purr_band_energy,
                    "duration": features.duration,
                    "heuristic_cat_score": features.heuristic_cat_score,
                },
            }
            if visual_features:
                result["visual"] = {
                    "posture_score": visual_features.posture_score,
                    "motion_intensity": visual_features.motion_intensity,
                    "head_position": visual_features.estimated_head_position,
                    "tail_position": visual_features.estimated_tail_position,
                    "available": visual_features.available,
                }

            latency_ms = (time.perf_counter() - start) * 1000.0
            self._latency_count += 1
            self._latency_sum_ms += latency_ms
            self._feed_benchmark(session_id, classification, interpretation, latency_ms, cat_id)
            return result
        except Exception as e:
            self._record_counter("errors_total")
            logger.exception("[%s] Unexpected analysis error: %s", session_id, e)
            return {"session_id": session_id, "is_valid": False, "error": str(e)}

    def analyze_microphone(
        self,
        duration: float = 3.0,
        cat_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        start = time.perf_counter()
        session_id = str(uuid.uuid4())
        logger.info("[%s] Recording microphone for %.1fs", session_id, duration)
        self._record_counter("sessions_total")

        try:
            analyzer = self._get_audio_analyzer()
            features = analyzer.analyze_microphone(duration)

            if not features.is_valid:
                self._record_counter("errors_total")
                self._record_counter("audio_invalid_total")
                return {"session_id": session_id, "error": features.error, "is_valid": False}

            if features.heuristic_cat_score < 0.20:
                self._record_counter("low_cat_score_total")
                logger.warning("[%s] Low cat audio score: %.2f", session_id, features.heuristic_cat_score)

            classifier = self._get_classifier()
            classification = classifier.classify(features)
            self._record_counter("behavior_label_total", label=classification.behavior_label)
            if classification.behavior_label == "pain":
                self._record_counter("pain_detections_total")

            cat_profile = self._get_memory().get_cat_profile(cat_id) if cat_id else None
            interpreter = self._get_interpreter()
            interpretation = interpreter.interpret(classification, features, cat_profile)
            if interpretation.urgency_level == "high":
                self._record_counter("high_urgency_total")

            try:
                self._get_memory().save_session(
                    session_id=session_id,
                    features=features,
                    classification=classification,
                    interpretation=interpretation,
                    cat_id=cat_id,
                )
            except Exception as e:
                logger.warning("Session save failed: %s", e)

            latency_ms = (time.perf_counter() - start) * 1000.0
            self._latency_count += 1
            self._latency_sum_ms += latency_ms
            self._feed_benchmark(session_id, classification, interpretation, latency_ms, cat_id)

            return {
                "session_id": session_id,
                "is_valid": True,
                "behavior_label": classification.behavior_label,
                "confidence": classification.confidence,
                "urgency_level": interpretation.urgency_level,
                "narrative": interpretation.narrative,
                "guidance_steps": interpretation.guidance_steps,
                "llm_provider": interpretation.llm_provider,
            }
        except Exception as e:
            self._record_counter("errors_total")
            logger.exception("[%s] Unexpected microphone analysis error: %s", session_id, e)
            return {"session_id": session_id, "is_valid": False, "error": str(e)}

    def _feed_benchmark(self, session_id, classification, interpretation, latency_ms, cat_id) -> None:
        feed = self._get_benchmark_feed()
        if feed is None:
            return
        try:
            payload = feed.build_payload(session_id, classification, interpretation, latency_ms, cat_id)
            feed.publish(payload)
        except Exception as e:
            logger.debug("Benchmark feed failed: %s", e)

    def get_stats(self) -> Dict[str, Any]:
        return self._get_memory().get_stats()

    def get_cost_report(self) -> Dict[str, Any]:
        return self._get_memory().get_cost_summary()

    def update_knowledge(self) -> Dict[str, Any]:
        ku = self._get_knowledge_updater()
        if ku is None:
            return {"error": "KnowledgeUpdater not available"}
        try:
            n_new = ku.run_update()
            return {"new_papers": n_new, "status": "ok"}
        except Exception as e:
            return {"error": str(e), "status": "failed"}

    def export_shared_knowledge(self) -> Dict[str, Any]:
        """Export relevant papers for sibling agents (e.g. dog-behavior-agent)."""
        try:
            from tools.cross_agent_bridge import CrossAgentBridge
            bridge = CrossAgentBridge(
                brain_path=self._config.get("brain_path", "SECOND-KNOWLEDGE-BRAIN.md"),
            )
            return bridge.export_shared_knowledge()
        except Exception as e:
            logger.warning("Shared knowledge export failed: %s", e)
            return {"error": str(e)}

    def start_scheduler(self) -> None:
        try:
            from apscheduler.schedulers.background import BackgroundScheduler
            from apscheduler.triggers.cron import CronTrigger
            self._scheduler = BackgroundScheduler()
            self._scheduler.add_job(
                self.update_knowledge,
                CronTrigger(day_of_week="sun", hour=2, minute=0),
                id="weekly_knowledge_update",
            )
            self._scheduler.start()
            logger.info("Scheduler started: weekly knowledge update Sunday 02:00")
        except Exception as e:
            logger.warning("Scheduler start failed: %s", e)

    def close(self) -> None:
        """Release resources held by the orchestrator."""
        if self._scheduler is not None:
            try:
                self._scheduler.shutdown(wait=False)
            except Exception as e:
                logger.debug("Scheduler shutdown error: %s", e)
        if self._memory is not None:
            try:
                self._memory.close()
            except Exception as e:
                logger.debug("Memory close error: %s", e)

    def get_prometheus_metrics(self) -> str:
        stats = self.get_stats()
        cost = self.get_cost_report()
        avg_latency = (self._latency_sum_ms / self._latency_count) if self._latency_count else 0.0
        lines = [
            "# HELP cat_behavior_sessions_total Total analysis sessions",
            "# TYPE cat_behavior_sessions_total counter",
            f"cat_behavior_sessions_total {self._counters['sessions_total']}",
            "# HELP cat_behavior_analysis_errors_total Total analysis errors",
            "# TYPE cat_behavior_analysis_errors_total counter",
            f"cat_behavior_analysis_errors_total {self._counters['errors_total']}",
            "# HELP cat_behavior_audio_invalid_total Total sessions rejected by audio quality gates",
            "# TYPE cat_behavior_audio_invalid_total counter",
            f"cat_behavior_audio_invalid_total {self._counters['audio_invalid_total']}",
            "# HELP cat_behavior_pain_detections_total Total pain detections",
            "# TYPE cat_behavior_pain_detections_total counter",
            f"cat_behavior_pain_detections_total {self._counters['pain_detections_total']}",
            "# HELP cat_behavior_high_urgency_total Total high-urgency detections",
            "# TYPE cat_behavior_high_urgency_total counter",
            f"cat_behavior_high_urgency_total {self._counters['high_urgency_total']}",
            "# HELP cat_behavior_behavior_label_total Total sessions by behavior label",
            "# TYPE cat_behavior_behavior_label_total counter",
        ]
        for label, value in sorted(self._counters["behavior_label_total"].items()):
            lines.append(f'cat_behavior_behavior_label_total{{label="{label}"}} {value}')
        lines += [
            "# HELP cat_behavior_profiles_total Cat profiles registered",
            "# TYPE cat_behavior_profiles_total gauge",
            f"cat_behavior_profiles_total {stats.get('cat_profiles', 0)}",
            "# HELP cat_behavior_known_papers Known research papers",
            "# TYPE cat_behavior_known_papers gauge",
            f"cat_behavior_known_papers {stats.get('known_papers', 0)}",
            "# HELP cat_behavior_llm_cost_total_usd Total LLM cost in USD",
            "# TYPE cat_behavior_llm_cost_total_usd counter",
            f"cat_behavior_llm_cost_total_usd {cost.get('grand_total_usd', 0.0):.6f}",
            "# HELP cat_behavior_avg_inference_latency_ms Average inference latency in ms",
            "# TYPE cat_behavior_avg_inference_latency_ms gauge",
            f"cat_behavior_avg_inference_latency_ms {avg_latency:.3f}",
        ]
        return "\n".join(lines) + "\n"

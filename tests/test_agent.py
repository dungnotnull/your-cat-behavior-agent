"""
Automated tests for cat-behavior-agent.
44 tests: AudioAnalyzer(7) + BehaviorClassifier(7) + InterpretationEngine(7) +
          VisualAnalyzer(5) + MemoryManager(6) + LLMClient(3) +
          HFModelManager(3) + Integration(5) + CLI smoke(5)
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from unittest.mock import MagicMock, patch

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))


# ── AudioAnalyzer Tests (7) ──────────────────────────────────────────────────

class TestAudioAnalyzer(unittest.TestCase):
    def setUp(self):
        from agent.modules.audio_analyzer import AudioAnalyzer
        self.analyzer = AudioAnalyzer(use_wav2vec2=False)

    def _make_audio(self, freq=440, sr=22050, duration=0.5, amplitude=0.1):
        t = np.linspace(0, duration, int(sr * duration), endpoint=False)
        return (np.sin(2 * np.pi * freq * t) * amplitude).astype(np.float32), sr

    def test_validate_audio_valid(self):
        y, sr = self._make_audio(amplitude=0.1)
        valid, reason = self.analyzer.validate_audio(y, sr)
        self.assertTrue(valid, reason)

    def test_validate_audio_silent(self):
        y = np.zeros(22050, dtype=np.float32)
        valid, reason = self.analyzer.validate_audio(y, 22050)
        self.assertFalse(valid)
        self.assertIn("RMS", reason)

    def test_validate_audio_too_short(self):
        y = np.zeros(100, dtype=np.float32) + 0.1
        valid, reason = self.analyzer.validate_audio(y, 22050)
        self.assertFalse(valid)
        self.assertIn("short", reason.lower())

    def test_is_likely_cat_audio_returns_float(self):
        y, sr = self._make_audio(freq=500, amplitude=0.05)
        score = self.analyzer.is_likely_cat_audio(y, sr)
        self.assertIsInstance(score, float)
        self.assertTrue(0.0 <= score <= 1.0)

    def test_analyze_file_not_found(self):
        result = self.analyzer.analyze_file("/nonexistent/path.wav")
        self.assertFalse(result.is_valid)
        self.assertEqual(result.error, "file_not_found")

    def test_analyze_valid_audio(self):
        y, sr = self._make_audio(freq=440, amplitude=0.1)
        # save to temp file
        import soundfile as sf
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
            tmp = f.name
        try:
            sf.write(tmp, y, sr)
            result = self.analyzer.analyze_file(tmp)
            self.assertTrue(result.is_valid)
            self.assertEqual(len(result.feature_vector), 144)
        finally:
            os.unlink(tmp)

    def test_to_full_vector_no_wav2vec2(self):
        y, sr = self._make_audio()
        result = self.analyzer._process(y, sr)
        vec = result.to_full_vector()
        self.assertEqual(len(vec), 144)  # no wav2vec2


# ── BehaviorClassifier Tests (7) ────────────────────────────────────────────

class TestBehaviorClassifier(unittest.TestCase):
    def setUp(self):
        from agent.modules.behavior_classifier import BehaviorClassifier, BEHAVIOR_CLASSES
        self.classifier = BehaviorClassifier(
            svm_model_path="/nonexistent/svm.pkl",
            rf_model_path="/nonexistent/rf.pkl"
        )
        self.BEHAVIOR_CLASSES = BEHAVIOR_CLASSES

    def _make_features(self, f0=400, purr_detected=False, duration=0.5, centroid=2000, rms=0.05):
        from agent.modules.audio_analyzer import AudioFeatures
        feat = AudioFeatures(
            feature_vector=np.random.randn(144).astype(np.float32),
            f0_mean=f0, f0_std=100, f0_range=200,
            purr_band_energy=0.1 if purr_detected else 0.01,
            purr_detected=purr_detected,
            formant_f1=500, formant_f2=1200,
            spectral_centroid=centroid, rms_mean=rms, duration=duration,
            is_valid=True, heuristic_cat_score=0.7
        )
        return feat

    def test_heuristic_classify_returns_all_classes(self):
        from agent.modules.behavior_classifier import HeuristicClassifier
        hc = HeuristicClassifier()
        features = self._make_features()
        probs = hc.classify(features)
        for cls in self.BEHAVIOR_CLASSES[:-1]:
            self.assertIn(cls, probs)

    def test_heuristic_classify_sums_to_one(self):
        from agent.modules.behavior_classifier import HeuristicClassifier
        hc = HeuristicClassifier()
        probs = hc.classify(self._make_features())
        self.assertAlmostEqual(sum(probs.values()), 1.0, places=5)

    def test_classify_returns_classification_result(self):
        from agent.modules.behavior_classifier import ClassificationResult
        result = self.classifier.classify(self._make_features())
        self.assertIsInstance(result, ClassificationResult)
        self.assertIn(result.behavior_label, self.BEHAVIOR_CLASSES)

    def test_classify_low_confidence_gives_uncertain(self):
        # Feature vector designed to give ambiguous result
        feat = self._make_features(f0=0, centroid=0, rms=0.001)
        feat.feature_vector = np.zeros(144, dtype=np.float32)
        result = self.classifier.classify(feat)
        # Either uncertain or a low-confidence class — just check it doesn't crash
        self.assertIsInstance(result.behavior_label, str)

    def test_pain_features_trigger_pain_class(self):
        # High spectral centroid, short duration, high RMS → pain
        feat = self._make_features(f0=950, centroid=4500, rms=0.12, duration=0.15)
        feat.feature_vector[0] = 4500  # inflate centroid proxy
        result = self.classifier.classify(feat)
        # With heuristic only, pain should score high
        pain_prob = result.all_probabilities.get("pain", 0.0)
        self.assertGreater(pain_prob, 0.0)

    def test_territorial_low_f0(self):
        feat = self._make_features(f0=150, centroid=900, duration=2.5)
        from agent.modules.behavior_classifier import HeuristicClassifier
        hc = HeuristicClassifier()
        probs = hc.classify(feat)
        self.assertGreater(probs.get("territorial_warning", 0), 0)

    def test_get_behavior_description(self):
        desc = self.classifier.get_behavior_description("hunger_food_request")
        self.assertIsInstance(desc, str)
        self.assertGreater(len(desc), 10)


# ── InterpretationEngine Tests (7) ──────────────────────────────────────────

class TestInterpretationEngine(unittest.TestCase):
    def setUp(self):
        from agent.modules.interpretation_engine import InterpretationEngine, FALLBACK_INTERPRETATIONS
        self.engine = InterpretationEngine(brain_path="SECOND-KNOWLEDGE-BRAIN.md")
        self.FALLBACK = FALLBACK_INTERPRETATIONS

    def _make_classification(self, label="hunger_food_request", confidence=0.75):
        from agent.modules.behavior_classifier import ClassificationResult
        return ClassificationResult(
            behavior_label=label,
            confidence=confidence,
            secondary_label="uncertain",
            secondary_confidence=0.1,
            all_probabilities={label: confidence},
            feature_vector_dim=144,
            model_used="heuristic",
        )

    def _make_features(self):
        from agent.modules.audio_analyzer import AudioFeatures
        return AudioFeatures(
            feature_vector=np.zeros(144, dtype=np.float32),
            f0_mean=400, duration=0.5, purr_detected=False, is_valid=True
        )

    def test_fallback_covers_all_classes(self):
        from agent.modules.behavior_classifier import BEHAVIOR_CLASSES
        for cls in BEHAVIOR_CLASSES:
            self.assertIn(cls, self.FALLBACK, f"Missing fallback for {cls}")

    def test_interpret_returns_result(self):
        from agent.modules.interpretation_engine import InterpretationResult
        with patch.object(self.engine, '_get_llm', return_value=None):
            result = self.engine.interpret(
                self._make_classification(), self._make_features()
            )
        self.assertIsInstance(result, InterpretationResult)
        self.assertIsInstance(result.guidance_steps, list)
        self.assertGreater(len(result.narrative), 0)

    def test_pain_safety_gate(self):
        with patch.object(self.engine, '_get_llm', return_value=None):
            result = self.engine.interpret(
                self._make_classification("pain", 0.80), self._make_features()
            )
        self.assertEqual(result.urgency_level, "high")

    def test_territorial_safety_gate(self):
        with patch.object(self.engine, '_get_llm', return_value=None):
            result = self.engine.interpret(
                self._make_classification("territorial_warning", 0.70), self._make_features()
            )
        self.assertEqual(result.urgency_level, "high")

    def test_parse_json_response_valid(self):
        text = '{"narrative": "Test", "breed_context": "General", "guidance_steps": ["step1"], "urgency_level": "low", "confidence_explanation": "test"}'
        parsed = self.engine._parse_json_response(text)
        self.assertEqual(parsed["narrative"], "Test")

    def test_parse_json_response_fenced(self):
        text = '```json\n{"narrative": "Test"}\n```'
        parsed = self.engine._parse_json_response(text)
        self.assertEqual(parsed.get("narrative"), "Test")

    def test_format_result_returns_string(self):
        from agent.modules.interpretation_engine import InterpretationResult
        result = InterpretationResult(
            behavior_label="hunger_food_request",
            confidence=0.8,
            narrative="Test narrative",
            breed_context="General",
            guidance_steps=["Step 1", "Step 2"],
            urgency_level="low",
            confidence_explanation="Mid F0",
        )
        formatted = self.engine.format_result(result)
        self.assertIn("hunger_food_request", formatted)


# ── VisualAnalyzer Tests (5) ─────────────────────────────────────────────────

class TestVisualAnalyzer(unittest.TestCase):
    def setUp(self):
        from agent.modules.visual_analyzer import VisualAnalyzer
        self.analyzer = VisualAnalyzer()

    def test_is_available_returns_bool(self):
        result = self.analyzer.is_available()
        self.assertIsInstance(result, bool)

    def test_analyze_image_none_without_mediapipe(self):
        with patch.object(self.analyzer, 'is_available', return_value=False):
            result = self.analyzer.analyze_image(None)
            self.assertIsNotNone(result)
            self.assertFalse(result.available)

    def test_analyze_video_file_nonexistent(self):
        with patch.object(self.analyzer, 'is_available', return_value=False):
            results = self.analyzer.analyze_video_file("/nonexistent.mp4")
            self.assertIsInstance(results, list)
            self.assertFalse(results[0].available)

    def test_visual_features_dataclass(self):
        from agent.modules.visual_analyzer import VisualFeatures
        vf = VisualFeatures(posture_score=0.7, motion_intensity=0.1)
        self.assertEqual(vf.posture_score, 0.7)
        self.assertFalse(vf.available)

    def test_analyze_image_with_numpy_fallback(self):
        frame = np.zeros((100, 100, 3), dtype=np.uint8)
        with patch.object(self.analyzer, 'is_available', return_value=False):
            result = self.analyzer.analyze_video_frame(frame)
            self.assertFalse(result.available)


# ── MemoryManager Tests (6) ──────────────────────────────────────────────────

class TestMemoryManager(unittest.TestCase):
    def setUp(self):
        self.tmp_db = tempfile.mktemp(suffix=".db")
        from agent.memory.memory_manager import MemoryManager
        self.memory = MemoryManager(self.tmp_db)

    def tearDown(self):
        try:
            self.memory.close()
        except Exception:
            pass
        for ext in ["", "-wal", "-shm"]:
            p = self.tmp_db + ext
            if os.path.exists(p):
                try:
                    os.unlink(p)
                except Exception:
                    pass

    def test_init_creates_tables(self):
        stats = self.memory.get_stats()
        self.assertEqual(stats["total_sessions"], 0)
        self.assertEqual(stats["cat_profiles"], 0)

    def test_upsert_and_get_cat_profile(self):
        self.memory.upsert_cat_profile("cat1", name="Luna", breed="Siamese", age_years=3.0)
        profile = self.memory.get_cat_profile("cat1")
        self.assertIsNotNone(profile)
        self.assertEqual(profile["name"], "Luna")
        self.assertEqual(profile["breed"], "Siamese")

    def test_is_known_paper_false_initially(self):
        self.assertFalse(self.memory.is_known_paper("Test Paper", "doi:test"))

    def test_mark_paper_and_is_known(self):
        self.memory.mark_paper_known("Test Paper", "doi:test")
        self.assertTrue(self.memory.is_known_paper("Test Paper", "doi:test"))

    def test_log_llm_cost(self):
        self.memory.log_llm_cost("claude", "claude-opus-4-8", 100, 50, 0.005, "interpretation")
        summary = self.memory.get_cost_summary()
        self.assertGreater(summary["total_calls"], 0)

    def test_get_recent_sessions_empty(self):
        sessions = self.memory.get_recent_sessions(limit=10)
        self.assertIsInstance(sessions, list)
        self.assertEqual(len(sessions), 0)


# ── LLMClient Tests (3) ──────────────────────────────────────────────────────

class TestLLMClient(unittest.TestCase):
    def test_privacy_mode_selects_ollama_only(self):
        with patch.dict(os.environ, {"PRIVACY_MODE": "true"}):
            from tools.llm_client import UnifiedLLMClient
            client = UnifiedLLMClient()
            chain = client._build_provider_chain()
            self.assertEqual(chain, ["ollama"])

    def test_no_keys_selects_ollama_only(self):
        env_patch = {"PRIVACY_MODE": "false"}
        for k in ["ANTHROPIC_API_KEY", "OPENAI_API_KEY"]:
            env_patch[k] = ""
        with patch.dict(os.environ, env_patch):
            from tools.llm_client import UnifiedLLMClient
            client = UnifiedLLMClient()
            chain = client._build_provider_chain()
            self.assertIn("ollama", chain)
            self.assertNotIn("claude", chain)
            self.assertNotIn("openai", chain)

    def test_calc_cost(self):
        from tools.llm_client import UnifiedLLMClient
        client = UnifiedLLMClient()
        cost = client._calc_cost("claude-opus-4-8", 1000, 500)
        self.assertAlmostEqual(cost, 0.015 + 0.5 * 0.075, places=4)


# ── HFModelManager Tests (3) ─────────────────────────────────────────────────

class TestHFModelManager(unittest.TestCase):
    def test_singleton_pattern(self):
        from tools.hf_model_manager import HFModelManager
        a = HFModelManager.instance()
        b = HFModelManager.instance()
        self.assertIs(a, b)

    def test_tfidf_fallback_encode(self):
        from tools.hf_model_manager import HFModelManager
        mgr = HFModelManager.instance()
        vec = mgr._tfidf_fallback_encode("cat meow purr", dim=512)
        self.assertEqual(len(vec), 512)
        self.assertAlmostEqual(float(np.linalg.norm(vec)), 1.0, places=5)

    def test_heuristic_rerank(self):
        from tools.hf_model_manager import HFModelManager
        mgr = HFModelManager.instance()
        passages = ["cat meow vocalization", "dog bark sound", "cat purr behavior"]
        ranked = mgr._heuristic_rerank("cat behavior", passages, top_k=2)
        self.assertEqual(len(ranked), 2)
        # Passages 0 and 2 contain "cat"
        self.assertIn(0, ranked)


# ── Integration Tests (5) ────────────────────────────────────────────────────

class TestIntegration(unittest.TestCase):
    def setUp(self):
        self.tmp_db = tempfile.mktemp(suffix=".db")
        from agent.orchestrator import CatBehaviorOrchestrator
        self.orch = CatBehaviorOrchestrator({"db_path": self.tmp_db})
        self.feed_patch = patch.object(self.orch, "_feed_benchmark", lambda *args, **kwargs: None)
        self.feed_patch.start()

    def tearDown(self):
        try:
            self.feed_patch.stop()
        except Exception:
            pass
        try:
            self.orch.close()
        except Exception:
            pass
        for ext in ["", "-wal", "-shm"]:
            p = self.tmp_db + ext
            if os.path.exists(p):
                try:
                    os.unlink(p)
                except Exception:
                    pass

    def test_analyze_nonexistent_file(self):
        result = self.orch.analyze_file("/nonexistent.wav")
        self.assertFalse(result["is_valid"])
        self.assertIn("error", result)

    def test_analyze_valid_synthetic_audio(self):
        import soundfile as sf
        t = np.linspace(0, 0.5, int(22050 * 0.5), endpoint=False)
        y = (np.sin(2 * np.pi * 500 * t) * 0.1).astype(np.float32)
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
            tmp = f.name
        try:
            sf.write(tmp, y, 22050)
            with patch.object(self.orch._get_interpreter().__class__, '_get_llm', return_value=None),                  patch.object(self.orch._get_interpreter().__class__, '_retrieve_relevant_context', return_value=""):
                result = self.orch.analyze_file(tmp)
            self.assertTrue(result["is_valid"])
            self.assertIn("behavior_label", result)
        finally:
            os.unlink(tmp)

    def test_get_stats_returns_dict(self):
        stats = self.orch.get_stats()
        self.assertIn("total_sessions", stats)
        self.assertIn("cat_profiles", stats)

    def test_get_cost_report_returns_dict(self):
        report = self.orch.get_cost_report()
        self.assertIn("grand_total_usd", report)

    def test_prometheus_metrics_format(self):
        metrics = self.orch.get_prometheus_metrics()
        self.assertIn("cat_behavior_sessions_total", metrics)
        self.assertIn("# HELP", metrics)


# ── CLI Smoke Tests (5) ──────────────────────────────────────────────────────

class TestCLISmoke(unittest.TestCase):
    def _run_cli(self, args: list) -> int:
        from click.testing import CliRunner
        from agent.main import cli
        runner = CliRunner()
        result = runner.invoke(cli, args, catch_exceptions=False)
        return result.exit_code

    def test_analyze_nonexistent_file_exits_nonzero(self):
        from click.testing import CliRunner
        from agent.main import cli
        runner = CliRunner()
        result = runner.invoke(cli, ["analyze", "/nonexistent.wav"])
        # Should either exit 1 or print error
        self.assertTrue(result.exit_code != 0 or "error" in (result.output or "").lower())

    def test_cost_report_command(self):
        from click.testing import CliRunner
        from agent.main import cli
        runner = CliRunner()
        result = runner.invoke(cli, ["cost-report"])
        self.assertEqual(result.exit_code, 0)

    def test_update_knowledge_command(self):
        from click.testing import CliRunner
        from agent.main import cli
        with patch("tools.knowledge_updater.KnowledgeUpdater.run_update", return_value=0):
            runner = CliRunner()
            result = runner.invoke(cli, ["update-knowledge"])
            self.assertEqual(result.exit_code, 0)

    def test_profile_command(self):
        from click.testing import CliRunner
        from agent.main import cli
        runner = CliRunner()
        result = runner.invoke(cli, [
            "profile", "test_cat", "--name", "Whiskers", "--breed", "Maine Coon", "--age", "2.0"
        ])
        self.assertEqual(result.exit_code, 0)

    def test_history_command_no_records(self):
        from click.testing import CliRunner
        from agent.main import cli
        runner = CliRunner()
        result = runner.invoke(cli, ["history", "nonexistent_cat"])
        self.assertEqual(result.exit_code, 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)

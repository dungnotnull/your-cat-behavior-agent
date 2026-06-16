"""
8-class feline behavioral intent classifier.
Ensemble: HeuristicClassifier + SVMClassifier + RandomForestClassifier.
"""
from __future__ import annotations

import logging
import os
import pickle
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np

logger = logging.getLogger(__name__)

BEHAVIOR_CLASSES = [
    "hunger_food_request",
    "affection_greeting",
    "distress_fear",
    "territorial_warning",
    "mating_call",
    "pain",
    "play_solicitation",
    "curiosity_exploration",
    "uncertain",
]

BEHAVIOR_DESCRIPTIONS = {
    "hunger_food_request": "Persistent meow requesting food; typically mid-tone, repetitive. Morton rule: motivational meow for resource access.",
    "affection_greeting": "Trill or short chirrup on approach; high-pitched, brief. Indicates social affiliation and positive emotional state.",
    "distress_fear": "Rapid repetitive vocalizations or wailing; elevated spectral energy, high RMS variance. Indicates negative emotional state.",
    "territorial_warning": "Growl or sustained yowl; very low F0 (<300 Hz); directed at perceived intruder or rival cat.",
    "mating_call": "Long wailing yowl with cyclical F0 modulation; sustained duration (>2s). Indicates sexual readiness.",
    "pain": "Sharp unexpected cry or abnormal vocalization pattern; high-frequency spike or sudden silence. Requires immediate attention.",
    "play_solicitation": "Chirping or chattering pattern; often directed at prey objects or moving targets; short burst + pause rhythm.",
    "curiosity_exploration": "Trill or chirrup with rising F0 trajectory; exploring environment or observing novel stimulus.",
    "uncertain": "Audio features do not clearly match any behavioral class; low classifier confidence.",
}

# F0 thresholds (Hz)
F0_VERY_LOW = 300.0    # territorial/mating
F0_LOW = 500.0         # territorial/distress
F0_MID = 800.0         # hunger/distress
F0_HIGH = 1000.0       # affection/play
F0_VERY_HIGH = 1500.0  # chirp/trill

# Duration thresholds (s)
DUR_SHORT = 0.3
DUR_MID = 1.0
DUR_LONG = 2.0


@dataclass
class ClassificationResult:
    behavior_label: str
    confidence: float
    secondary_label: str = ""
    secondary_confidence: float = 0.0
    all_probabilities: Dict[str, float] = field(default_factory=dict)
    feature_vector_dim: int = 0
    model_used: str = "ensemble"
    has_wav2vec2: bool = False


class HeuristicClassifier:
    """Rule-based classifier using acoustic feature thresholds."""

    def classify(self, features) -> Dict[str, float]:
        f0 = features.f0_mean
        dur = features.duration
        purr = features.purr_band_energy
        purr_det = features.purr_detected
        centroid = features.spectral_centroid
        rms = features.rms_mean
        f0_std = features.f0_std
        f1 = features.formant_f1

        probs = {c: 0.0 for c in BEHAVIOR_CLASSES[:-1]}  # exclude "uncertain"

        # hunger_food_request: mid F0, moderate duration, repetitive (high f0_std), no purr
        if F0_LOW <= f0 <= F0_MID and not purr_det:
            probs["hunger_food_request"] += 0.3
        if f0_std > 100 and DUR_SHORT <= dur <= DUR_MID:
            probs["hunger_food_request"] += 0.2

        # affection_greeting: high F0, trill/chirrup, often with purr, short
        if f0 > F0_HIGH and dur < DUR_SHORT:
            probs["affection_greeting"] += 0.35
        if purr_det or purr > 0.1:
            probs["affection_greeting"] += 0.2

        # distress_fear: mid-high F0, high RMS, high variance, medium duration
        if F0_LOW <= f0 <= F0_HIGH and rms > 0.05:
            probs["distress_fear"] += 0.25
        if f0_std > 200:
            probs["distress_fear"] += 0.15
        if centroid > 2500:
            probs["distress_fear"] += 0.1

        # territorial_warning: very low F0, long duration, low spectral centroid
        if f0 < F0_VERY_LOW and f0 > 50:
            probs["territorial_warning"] += 0.4
        if dur > DUR_MID and centroid < 1500:
            probs["territorial_warning"] += 0.2

        # mating_call: low-mid F0, very long duration, cyclical (moderate f0_std)
        if f0 < F0_MID and dur > DUR_LONG:
            probs["mating_call"] += 0.35
        if 80 < f0_std < 250 and dur > DUR_MID:
            probs["mating_call"] += 0.2

        # pain: very high spectral centroid, short burst, high rms spike
        if centroid > 4000 and dur < DUR_SHORT and rms > 0.08:
            probs["pain"] += 0.4
        if f0 > F0_VERY_HIGH:
            probs["pain"] += 0.2

        # play_solicitation: high F0, very short, chirp/chatter pattern
        if f0 > F0_HIGH and dur < DUR_SHORT:
            probs["play_solicitation"] += 0.3
        if centroid > 3000 and dur < DUR_SHORT:
            probs["play_solicitation"] += 0.15

        # curiosity_exploration: trill pattern, rising F0 (positive f0 slope ~ high std relative to mean)
        if f0 > F0_MID and f0_std > 150 and dur < DUR_MID:
            probs["curiosity_exploration"] += 0.3
        if purr_det and f0 > F0_MID:
            probs["curiosity_exploration"] += 0.15

        # Normalize (uniform fallback when no rule fires)
        total = sum(probs.values())
        if total < 1e-9:
            for k in probs:
                probs[k] = 1.0 / len(probs)
        else:
            for k in probs:
                probs[k] = probs[k] / total
        return probs


class SVMClassifier:
    """SVM RBF classifier. Lazy-loaded from disk."""

    def __init__(self, model_path: str = "models/cat_svm.pkl"):
        self.model_path = model_path
        self._model = None
        self._scaler = None

    def _load(self) -> bool:
        if self._model is not None:
            return True
        if not os.path.exists(self.model_path):
            return False
        try:
            with open(self.model_path, "rb") as f:
                data = pickle.load(f)
            self._model = data["model"]
            self._scaler = data["scaler"]
            self._classes = data["classes"]
            return True
        except Exception as e:
            logger.warning("SVM load failed: %s", e)
            return False

    def classify(self, features) -> Optional[Dict[str, float]]:
        if not self._load():
            return None
        try:
            vec = features.feature_vector.reshape(1, -1)
            vec_scaled = self._scaler.transform(vec)
            proba = self._model.predict_proba(vec_scaled)[0]
            return {cls: float(p) for cls, p in zip(self._classes, proba)}
        except Exception as e:
            logger.warning("SVM classify error: %s", e)
            return None

    def train(self, X: np.ndarray, y: np.ndarray, classes: List[str]) -> None:
        from sklearn.svm import SVC
        from sklearn.preprocessing import StandardScaler
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        model = SVC(kernel="rbf", C=10.0, gamma="scale", probability=True, random_state=42)
        model.fit(X_scaled, y)
        os.makedirs(os.path.dirname(self.model_path) or ".", exist_ok=True)
        with open(self.model_path, "wb") as f:
            pickle.dump({"model": model, "scaler": scaler, "classes": classes}, f)
        self._model = model
        self._scaler = scaler
        self._classes = classes
        logger.info("SVM trained and saved to %s", self.model_path)


class RandomForestClassifier:
    """Random Forest classifier. Lazy-loaded from disk."""

    def __init__(self, model_path: str = "models/cat_rf.pkl"):
        self.model_path = model_path
        self._model = None

    def _load(self) -> bool:
        if self._model is not None:
            return True
        if not os.path.exists(self.model_path):
            return False
        try:
            with open(self.model_path, "rb") as f:
                data = pickle.load(f)
            self._model = data["model"]
            self._classes = data["classes"]
            return True
        except Exception as e:
            logger.warning("RF load failed: %s", e)
            return False

    def classify(self, features) -> Optional[Dict[str, float]]:
        if not self._load():
            return None
        try:
            vec = features.feature_vector.reshape(1, -1)
            proba = self._model.predict_proba(vec)[0]
            return {cls: float(p) for cls, p in zip(self._classes, proba)}
        except Exception as e:
            logger.warning("RF classify error: %s", e)
            return None

    def train(self, X: np.ndarray, y: np.ndarray, classes: List[str]) -> None:
        from sklearn.ensemble import RandomForestClassifier as SKLearnRF
        model = SKLearnRF(n_estimators=100, random_state=42, n_jobs=-1)
        model.fit(X, y)
        os.makedirs(os.path.dirname(self.model_path) or ".", exist_ok=True)
        with open(self.model_path, "wb") as f:
            pickle.dump({"model": model, "classes": classes}, f)
        self._model = model
        self._classes = classes
        logger.info("RF trained and saved to %s", self.model_path)


class BehaviorClassifier:
    """Ensemble classifier combining Heuristic + SVM + RandomForest."""

    # Ensemble weights
    W_SVM = 2.0
    W_RF = 1.5
    W_HEURISTIC = 1.0

    def __init__(
        self,
        svm_model_path: str = "models/cat_svm.pkl",
        rf_model_path: str = "models/cat_rf.pkl",
    ):
        self.heuristic = HeuristicClassifier()
        self.svm = SVMClassifier(svm_model_path)
        self.rf = RandomForestClassifier(rf_model_path)

    def classify(self, features) -> ClassificationResult:
        h_probs = self.heuristic.classify(features)
        s_probs = self.svm.classify(features)
        r_probs = self.rf.classify(features)

        ensemble = self._ensemble_vote(h_probs, s_probs, r_probs)
        label, conf = max(ensemble.items(), key=lambda x: x[1])

        # Determine model used
        models_used = ["heuristic"]
        if s_probs:
            models_used.append("svm")
        if r_probs:
            models_used.append("rf")

        # Find secondary
        sorted_probs = sorted(ensemble.items(), key=lambda x: x[1], reverse=True)
        secondary_label = sorted_probs[1][0] if len(sorted_probs) > 1 else ""
        secondary_conf = sorted_probs[1][1] if len(sorted_probs) > 1 else 0.0

        # Reclassify as uncertain if confidence too low
        if conf < 0.35:
            label = "uncertain"
            conf = 1.0 - conf  # represent as certainty of uncertainty

        return ClassificationResult(
            behavior_label=label,
            confidence=conf,
            secondary_label=secondary_label,
            secondary_confidence=secondary_conf,
            all_probabilities=ensemble,
            feature_vector_dim=len(features.feature_vector),
            model_used="+".join(models_used),
            has_wav2vec2=features.wav2vec2_vector is not None,
        )

    def _ensemble_vote(
        self,
        h: Dict[str, float],
        s: Optional[Dict[str, float]],
        r: Optional[Dict[str, float]],
    ) -> Dict[str, float]:
        combined = {}
        for cls in BEHAVIOR_CLASSES[:-1]:  # exclude "uncertain"
            val = h.get(cls, 0.0) * self.W_HEURISTIC
            if s:
                val += s.get(cls, 0.0) * self.W_SVM
            if r:
                val += r.get(cls, 0.0) * self.W_RF
            combined[cls] = val
        total = sum(combined.values()) + 1e-10
        return {k: v / total for k, v in combined.items()}

    def train_from_directory(self, audio_dir: str, labels_csv: str) -> None:
        import csv
        from agent.modules.audio_analyzer import AudioAnalyzer
        analyzer = AudioAnalyzer(use_wav2vec2=False)
        X, y_labels = [], []
        with open(labels_csv) as f:
            reader = csv.DictReader(f)
            for row in reader:
                path = os.path.join(audio_dir, row["filename"])
                label = row["label"]
                if label not in BEHAVIOR_CLASSES:
                    continue
                features = analyzer.analyze_file(path)
                if features.is_valid:
                    X.append(features.feature_vector)
                    y_labels.append(label)
        if len(X) < 10:
            logger.warning("Not enough training samples (%d)", len(X))
            return
        X_arr = np.array(X)
        classes = sorted(set(y_labels))
        from sklearn.preprocessing import LabelEncoder
        le = LabelEncoder()
        y_enc = le.fit_transform(y_labels)
        self.svm.train(X_arr, y_enc, [le.inverse_transform([i])[0] for i in range(len(classes))])
        self.rf.train(X_arr, y_enc, [le.inverse_transform([i])[0] for i in range(len(classes))])
        logger.info("Training complete: %d samples, %d classes", len(X), len(classes))

    def get_behavior_description(self, label: str) -> str:
        return BEHAVIOR_DESCRIPTIONS.get(label, "Unknown behavior class.")

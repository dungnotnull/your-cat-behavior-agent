"""
Audio feature extraction for feline vocalization analysis.
Extracts MFCC, F0, formants, purr-band energy, and optional wav2vec2 embeddings.
"""
from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from typing import Optional, Tuple

import librosa
import numpy as np

logger = logging.getLogger(__name__)

# Feature dimension constants
N_MFCC = 40
N_CHROMA = 12
N_SPECTRAL = 5  # centroid, bandwidth, rolloff, zcr, rms
N_F0 = 3        # mean, std, range
N_FORMANTS = 2  # F1_approx, F2_approx
N_PURR = 2      # purr_band_energy, purr_detected
HANDCRAFTED_DIM = N_MFCC * 3 + N_CHROMA + N_SPECTRAL + N_F0 + N_FORMANTS + N_PURR  # 144
WAV2VEC2_DIM = 768
FULL_DIM = HANDCRAFTED_DIM + WAV2VEC2_DIM  # 912

# Cat audio heuristics
CAT_F0_MIN = 200.0   # Hz — minimum expected cat F0
CAT_F0_MAX = 1500.0  # Hz — maximum expected cat F0
PURR_BAND_LOW = 20.0
PURR_BAND_HIGH = 150.0
CAT_CENTROID_MIN = 800.0
CAT_CENTROID_MAX = 5000.0


@dataclass
class AudioFeatures:
    feature_vector: np.ndarray          # 144-dim handcrafted
    wav2vec2_vector: Optional[np.ndarray] = None  # 768-dim if computed
    feature_vector_dim: int = 0
    f0_mean: float = 0.0
    f0_std: float = 0.0
    f0_range: float = 0.0
    purr_band_energy: float = 0.0
    purr_detected: bool = False
    formant_f1: float = 0.0
    formant_f2: float = 0.0
    spectral_centroid: float = 0.0
    rms_mean: float = 0.0
    duration: float = 0.0
    sample_rate: int = 22050
    is_valid: bool = True
    quality_score: float = 1.0
    heuristic_cat_score: float = 0.0
    error: str = ""

    def __post_init__(self):
        self.feature_vector_dim = int(len(self.feature_vector))

    def to_full_vector(self) -> np.ndarray:
        if self.wav2vec2_vector is not None:
            return np.concatenate([self.feature_vector, self.wav2vec2_vector])
        return self.feature_vector


class AudioAnalyzer:
    def __init__(self, use_wav2vec2: bool = False):
        self.use_wav2vec2 = use_wav2vec2
        self._hf: Optional[object] = None

    def _get_hf(self):
        if self._hf is None and self.use_wav2vec2:
            try:
                from tools.hf_model_manager import HFModelManager
                self._hf = HFModelManager.instance()
            except Exception:
                logger.warning("HFModelManager unavailable; wav2vec2 disabled")
                self.use_wav2vec2 = False
        return self._hf

    def validate_audio(self, y: np.ndarray, sr: int) -> Tuple[bool, str]:
        rms = float(np.sqrt(np.mean(y ** 2)))
        if rms < 0.001:
            return False, f"RMS too low ({rms:.6f} < 0.001) — silent or near-silent audio"
        duration = len(y) / sr
        if duration < 0.1:
            return False, f"Duration too short ({duration:.3f}s < 0.1s)"
        centroid = float(np.mean(librosa.feature.spectral_centroid(y=y, sr=sr)))
        if centroid < 100 or centroid > 8000:
            return False, f"Spectral centroid out of range ({centroid:.0f} Hz)"
        return True, "ok"

    def is_likely_cat_audio(self, y: np.ndarray, sr: int) -> float:
        score = 0.0
        try:
            f0, _, _ = librosa.pyin(y, fmin=50, fmax=2000, sr=sr)
            f0_vals = f0[~np.isnan(f0)]
            if len(f0_vals) > 0:
                f0_mean = float(np.mean(f0_vals))
                if CAT_F0_MIN <= f0_mean <= CAT_F0_MAX:
                    score += 0.4
        except Exception as e:
            logger.debug("F0 cat-score error: %s", e)

        try:
            purr_energy, detected = self._analyze_purr_band(y, sr)
            if detected:
                score += 0.3
            elif purr_energy > 0.01:
                score += 0.1
        except Exception as e:
            logger.debug("Purr cat-score error: %s", e)

        try:
            centroid = float(np.mean(librosa.feature.spectral_centroid(y=y, sr=sr)))
            if CAT_CENTROID_MIN <= centroid <= CAT_CENTROID_MAX:
                score += 0.3
        except Exception as e:
            logger.debug("Centroid cat-score error: %s", e)

        return min(score, 1.0)

    def analyze_file(self, path: str) -> AudioFeatures:
        if not os.path.exists(path):
            return AudioFeatures(
                feature_vector=np.zeros(HANDCRAFTED_DIM, dtype=np.float32),
                is_valid=False,
                error="file_not_found"
            )
        try:
            y, sr = librosa.load(path, sr=22050, mono=True)
            return self._process(y, sr)
        except Exception as e:
            logger.error("analyze_file error: %s", e)
            return AudioFeatures(
                feature_vector=np.zeros(HANDCRAFTED_DIM, dtype=np.float32),
                is_valid=False,
                error=str(e)
            )

    def analyze_microphone(self, duration: float = 3.0, sr: int = 22050) -> AudioFeatures:
        try:
            import sounddevice as sd
            logger.info("Recording %.1fs at %dHz...", duration, sr)
            recording = sd.rec(int(duration * sr), samplerate=sr, channels=1, dtype="float32")
            sd.wait()
            y = recording.flatten()
            return self._process(y, sr)
        except ImportError:
            return AudioFeatures(
                feature_vector=np.zeros(HANDCRAFTED_DIM, dtype=np.float32),
                is_valid=False,
                error="sounddevice_not_installed"
            )
        except Exception as e:
            return AudioFeatures(
                feature_vector=np.zeros(HANDCRAFTED_DIM, dtype=np.float32),
                is_valid=False,
                error=str(e)
            )

    def _process(self, y: np.ndarray, sr: int) -> AudioFeatures:
        is_valid, reason = self.validate_audio(y, sr)
        if not is_valid:
            return AudioFeatures(
                feature_vector=np.zeros(HANDCRAFTED_DIM, dtype=np.float32),
                is_valid=False,
                error=reason,
                duration=len(y) / sr
            )

        cat_score = self.is_likely_cat_audio(y, sr)
        vec = self._extract_handcrafted(y, sr)
        f0_mean, f0_std, f0_range = self._extract_f0(y, sr)
        f1, f2 = self._extract_formants_approx(y, sr)
        purr_energy, purr_detected = self._analyze_purr_band(y, sr)
        centroid = float(np.mean(librosa.feature.spectral_centroid(y=y, sr=sr)))
        rms = float(np.sqrt(np.mean(y ** 2)))

        wav2vec2_vec = None
        if self.use_wav2vec2:
            hf = self._get_hf()
            if hf is not None:
                try:
                    wav2vec2_vec = hf.extract_wav2vec2(y, sr)
                except Exception as e:
                    logger.debug("wav2vec2 extraction skipped: %s", e)

        return AudioFeatures(
            feature_vector=vec.astype(np.float32),
            wav2vec2_vector=wav2vec2_vec,
            f0_mean=f0_mean,
            f0_std=f0_std,
            f0_range=f0_range,
            purr_band_energy=purr_energy,
            purr_detected=purr_detected,
            formant_f1=f1,
            formant_f2=f2,
            spectral_centroid=centroid,
            rms_mean=rms,
            duration=len(y) / sr,
            sample_rate=sr,
            is_valid=True,
            quality_score=min(rms * 100, 1.0),
            heuristic_cat_score=cat_score
        )

    def _extract_handcrafted(self, y: np.ndarray, sr: int) -> np.ndarray:
        parts = []

        # MFCC + delta + delta2 (120-dim)
        mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=N_MFCC)
        delta = librosa.feature.delta(mfcc)
        delta2 = librosa.feature.delta(mfcc, order=2)
        parts.append(np.mean(mfcc, axis=1))
        parts.append(np.mean(delta, axis=1))
        parts.append(np.mean(delta2, axis=1))

        # Chroma (12-dim)
        chroma = librosa.feature.chroma_stft(y=y, sr=sr, n_chroma=N_CHROMA)
        parts.append(np.mean(chroma, axis=1))

        # Spectral stats (5-dim)
        centroid = np.mean(librosa.feature.spectral_centroid(y=y, sr=sr))
        bandwidth = np.mean(librosa.feature.spectral_bandwidth(y=y, sr=sr))
        rolloff = np.mean(librosa.feature.spectral_rolloff(y=y, sr=sr))
        zcr = np.mean(librosa.feature.zero_crossing_rate(y))
        rms = np.mean(librosa.feature.rms(y=y))
        parts.append(np.array([centroid, bandwidth, rolloff, zcr, rms]))

        # F0 stats (3-dim)
        f0_mean, f0_std, f0_range = self._extract_f0(y, sr)
        parts.append(np.array([f0_mean, f0_std, f0_range]))

        # Formants (2-dim)
        f1, f2 = self._extract_formants_approx(y, sr)
        parts.append(np.array([f1, f2]))

        # Purr band (2-dim)
        purr_energy, purr_detected = self._analyze_purr_band(y, sr)
        parts.append(np.array([purr_energy, float(purr_detected)]))

        vec = np.concatenate(parts)
        assert len(vec) == HANDCRAFTED_DIM, f"Expected {HANDCRAFTED_DIM}, got {len(vec)}"
        return vec

    def _extract_f0(self, y: np.ndarray, sr: int) -> Tuple[float, float, float]:
        try:
            f0, _, _ = librosa.pyin(y, fmin=50.0, fmax=2000.0, sr=sr)
            vals = f0[~np.isnan(f0)]
            if len(vals) == 0:
                return 0.0, 0.0, 0.0
            return float(np.mean(vals)), float(np.std(vals)), float(np.ptp(vals))
        except Exception:
            return 0.0, 0.0, 0.0

    def _extract_formants_approx(self, y: np.ndarray, sr: int) -> Tuple[float, float]:
        try:
            from scipy.signal import lfilter
            pre_emph = lfilter([1, -0.97], [1], y)
            window = np.hamming(len(pre_emph[:2048]))
            pre_emph_w = pre_emph[:2048] * window
            from scipy.signal import freqz
            import scipy.signal as sig
            lpc_order = 10
            if len(pre_emph_w) < lpc_order + 1:
                return 0.0, 0.0
            autocorr = np.correlate(pre_emph_w, pre_emph_w, mode="full")
            autocorr = autocorr[len(autocorr)//2:]
            A = np.array([autocorr[i] for i in range(1, lpc_order + 1)])
            b_matrix = np.array([autocorr[abs(i-j)] for i in range(lpc_order) for j in range(lpc_order)]).reshape(lpc_order, lpc_order)
            try:
                lpc_coeffs = np.linalg.solve(b_matrix, A)
            except np.linalg.LinAlgError:
                return 0.0, 0.0
            roots = np.roots(np.concatenate(([1], -lpc_coeffs)))
            roots = roots[np.imag(roots) >= 0]
            angles = np.angle(roots)
            freqs = sorted(angles * sr / (2 * np.pi))
            freqs = [f for f in freqs if f > 100]
            f1 = float(freqs[0]) if len(freqs) > 0 else 0.0
            f2 = float(freqs[1]) if len(freqs) > 1 else 0.0
            return f1, f2
        except Exception:
            return 0.0, 0.0

    def _analyze_purr_band(self, y: np.ndarray, sr: int) -> Tuple[float, bool]:
        try:
            from scipy.signal import butter, filtfilt
            nyq = sr / 2.0
            low = PURR_BAND_LOW / nyq
            high = PURR_BAND_HIGH / nyq
            if low <= 0 or high >= 1:
                return 0.0, False
            b, a = butter(4, [low, high], btype="band")
            purr_filtered = filtfilt(b, a, y)
            energy = float(np.mean(purr_filtered ** 2))
            total_energy = float(np.mean(y ** 2)) + 1e-10
            relative_energy = energy / total_energy

            # Detect periodic pattern (purr has ~25Hz fundamental → ~40ms period)
            detected = False
            if relative_energy > 0.05:
                # Check for periodic energy modulation
                rms_frames = librosa.feature.rms(y=purr_filtered, frame_length=512, hop_length=256)[0]
                if len(rms_frames) > 4:
                    # Simple autocorrelation periodicity check
                    ac = np.correlate(rms_frames, rms_frames, mode="full")
                    ac = ac[len(ac)//2:]
                    ac_norm = ac / (ac[0] + 1e-10)
                    # Look for secondary peak between lag 5–30 (25–150 Hz)
                    peak = float(np.max(ac_norm[5:30])) if len(ac_norm) > 30 else 0.0
                    detected = peak > 0.4

            return relative_energy, detected
        except Exception:
            return 0.0, False

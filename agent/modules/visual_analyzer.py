"""
Optional visual analyzer for cat body posture using MediaPipe pose proxy.
Provides ear position, tail curvature, and body posture score.
Falls back gracefully when MediaPipe is not available.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import List, Optional

import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class VisualFeatures:
    posture_score: float = 0.5           # 0=crouched/tense, 1=relaxed/upright
    motion_intensity: float = 0.0        # movement proxy from landmark velocity
    estimated_head_position: str = "unknown"  # "high", "low", "neutral"
    estimated_tail_position: str = "unknown"  # "up", "down", "neutral"
    landmark_count: int = 0
    confidence: float = 0.0
    available: bool = False


class VisualAnalyzer:
    """MediaPipe pose-based cat body posture analyzer."""

    def __init__(self):
        self._mp = None
        self._mp_available = None
        self._prev_landmarks = None

    def is_available(self) -> bool:
        if self._mp_available is None:
            try:
                import mediapipe as mp  # noqa: F401
                self._mp_available = True
            except ImportError:
                self._mp_available = False
                logger.info("MediaPipe not available; visual analysis disabled")
        return self._mp_available

    def _get_mp(self):
        if self._mp is None and self.is_available():
            try:
                import mediapipe as mp
                self._mp = mp.solutions.pose.Pose(
                    static_image_mode=True,
                    min_detection_confidence=0.5,
                    model_complexity=0,
                )
            except Exception as e:
                logger.warning("MediaPipe init error: %s", e)
                self._mp_available = False
        return self._mp

    def analyze_image(self, image) -> Optional[VisualFeatures]:
        if not self.is_available():
            return VisualFeatures(available=False)
        try:
            import cv2
            if hasattr(image, "convert"):
                # PIL Image
                frame = np.array(image.convert("RGB"))
                frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
            else:
                frame_bgr = image
            return self._analyze_frame(frame_bgr)
        except Exception as e:
            logger.debug("analyze_image error: %s", e)
            return VisualFeatures(available=False)

    def analyze_video_frame(self, frame) -> Optional[VisualFeatures]:
        if not self.is_available():
            return VisualFeatures(available=False)
        return self._analyze_frame(frame)

    def analyze_video_file(self, video_path: str) -> List[VisualFeatures]:
        if not self.is_available():
            return [VisualFeatures(available=False)]
        results = []
        try:
            import cv2
            cap = cv2.VideoCapture(video_path)
            frame_count = 0
            while cap.isOpened() and frame_count < 30:
                ret, frame = cap.read()
                if not ret:
                    break
                if frame_count % 5 == 0:  # sample every 5th frame
                    features = self._analyze_frame(frame)
                    if features is not None:
                        results.append(features)
                frame_count += 1
            cap.release()
        except Exception as e:
            logger.debug("analyze_video_file error: %s", e)
        return results if results else [VisualFeatures(available=False)]

    def _analyze_frame(self, frame) -> Optional[VisualFeatures]:
        mp_pose = self._get_mp()
        if mp_pose is None:
            return VisualFeatures(available=False)
        try:
            import cv2
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            result = mp_pose.process(frame_rgb)

            if result.pose_landmarks is None:
                return VisualFeatures(available=True, confidence=0.0)

            landmarks = result.pose_landmarks.landmark
            n = len(landmarks)

            # Nose y-coordinate as head position proxy
            nose_y = landmarks[0].y if n > 0 else 0.5  # 0=top, 1=bottom
            if nose_y < 0.35:
                head_pos = "high"
            elif nose_y > 0.65:
                head_pos = "low"
            else:
                head_pos = "neutral"

            # Body height range as posture score
            ys = [lm.y for lm in landmarks]
            y_range = max(ys) - min(ys)
            posture_score = min(float(y_range) * 2.0, 1.0)  # larger range = more upright = more relaxed

            # Tail proxy: if body extends well below center → tail likely up
            y_mean = float(np.mean(ys))
            tail_pos = "up" if y_mean > 0.55 else "down" if y_mean < 0.45 else "neutral"

            # Motion intensity from previous frame
            motion = 0.0
            current_positions = np.array([[lm.x, lm.y] for lm in landmarks])
            if self._prev_landmarks is not None and len(self._prev_landmarks) == n:
                diffs = current_positions - self._prev_landmarks
                motion = float(np.mean(np.linalg.norm(diffs, axis=1)))
            self._prev_landmarks = current_positions

            mean_visibility = float(np.mean([lm.visibility for lm in landmarks]))

            return VisualFeatures(
                posture_score=posture_score,
                motion_intensity=motion,
                estimated_head_position=head_pos,
                estimated_tail_position=tail_pos,
                landmark_count=n,
                confidence=mean_visibility,
                available=True,
            )
        except Exception as e:
            logger.debug("_analyze_frame error: %s", e)
            return VisualFeatures(available=False)

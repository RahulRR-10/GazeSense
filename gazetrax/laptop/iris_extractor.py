"""Iris-only gaze feature extractor (35 features).

Uses the same MediaPipe FaceLandmarker as the original GazeEstimator,
but extracts **only** iris + minimal eyelid + head-pose features instead
of the full 486-dim face mesh.

Feature vector layout (per eye × 2 = 32, plus 3 head-pose = 35):
    Per eye (16 features):
        iris_cx, iris_cy    — iris center in eye-local coords       (2)
        iris_r_norm         — iris radius / inter-eye distance       (1)
        ear                 — eye aspect ratio (openness)            (1)
        upper_lid × 3 pts   — (x, y) in eye-local coords            (6)
        lower_lid × 3 pts   — (x, y) in eye-local coords            (6)
    Head pose:
        yaw, pitch, roll    — from face rotation matrix              (3)

Why this is better for Ridge on small calibration sets:
    - 35 features on ~30 samples  ≫  486 features on ~30 samples
    - Iris landmarks are MediaPipe's most temporally stable output
    - Jaw / forehead / nose landmarks (the jitter sources) are gone
"""

import os
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np

from eyetrax.gaze import _create_face_landmarker
from eyetrax.models import BaseModel, create_model

# ── MediaPipe landmark indices ────────────────────────
# Iris: center + 4 cardinal points (right, top, left, bottom)
_L_IRIS_CENTER = 468
_L_IRIS_CARD   = [469, 470, 471, 472]
_R_IRIS_CENTER = 473
_R_IRIS_CARD   = [474, 475, 476, 477]

# Eye corners
_L_OUTER = 33;  _L_INNER = 133
_R_OUTER = 263; _R_INNER = 362

# Eyelid contour (3 upper + 3 lower per eye)
_L_UPPER = [158, 159, 160]
_L_LOWER = [144, 145, 153]
_R_UPPER = [385, 386, 387]
_R_LOWER = [373, 374, 380]

# Head-pose anchors
_TOP_HEAD = 10


class IrisGazeEstimator:
    """35-feature iris-focused gaze estimator.

    Drop-in replacement for ``eyetrax.gaze.GazeEstimator`` — same API::

        features, blink = estimator.extract_features(frame)
        estimator.train(X, y)
        predictions = estimator.predict(X)
    """

    def __init__(
        self,
        model_name: str = "ridge",
        model_kwargs: dict | None = None,
        face_landmarker_model: str | os.PathLike[str] | None = None,
        ear_history_len: int = 50,
        blink_threshold_ratio: float = 0.8,
        min_history: int = 15,
    ):
        self._mp, self._face_landmarker = _create_face_landmarker(
            model_path=face_landmarker_model,
        )
        self.model: BaseModel = create_model(model_name, **(model_kwargs or {}))

        self._ear_history = deque(maxlen=ear_history_len)
        self._blink_ratio = blink_threshold_ratio
        self._min_history = min_history
        self._mp_last_ts_ms = 0

    # ── Feature extraction ─────────────────────────────
    def extract_features(self, image):
        """Return ``(features_35, blink_bool)`` or ``(None, False)``."""
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        image_rgb = np.ascontiguousarray(image_rgb)
        mp_image = self._mp.Image(
            image_format=self._mp.ImageFormat.SRGB,
            data=image_rgb,
        )

        ts_ms = int(time.time() * 1000)
        if ts_ms <= self._mp_last_ts_ms:
            ts_ms = self._mp_last_ts_ms + 1
        self._mp_last_ts_ms = ts_ms

        result = self._face_landmarker.detect_for_video(mp_image, ts_ms)
        if not result.face_landmarks:
            return None, False

        lm = result.face_landmarks[0]
        pts = np.array([(l.x, l.y, l.z) for l in lm], dtype=np.float32)

        # ── Head-pose rotation matrix ─────────────────
        left_corner  = pts[_L_OUTER]
        right_corner = pts[_R_OUTER]
        top_head     = pts[_TOP_HEAD]

        eye_center = (left_corner + right_corner) / 2.0

        x_axis = right_corner - left_corner
        x_axis /= (np.linalg.norm(x_axis) + 1e-9)

        y_approx = top_head - eye_center
        y_approx /= (np.linalg.norm(y_approx) + 1e-9)
        y_axis = y_approx - np.dot(y_approx, x_axis) * x_axis
        y_axis /= (np.linalg.norm(y_axis) + 1e-9)

        z_axis = np.cross(x_axis, y_axis)
        z_axis /= (np.linalg.norm(z_axis) + 1e-9)

        R = np.column_stack((x_axis, y_axis, z_axis))
        yaw   = np.arctan2(R[1, 0], R[0, 0])
        pitch = np.arctan2(-R[2, 0], np.sqrt(R[2, 1] ** 2 + R[2, 2] ** 2))
        roll  = np.arctan2(R[2, 1], R[2, 2])

        # ── Inter-eye distance (normalisation scale) ──
        l_out = pts[_L_OUTER, :2]
        r_out = pts[_R_OUTER, :2]
        inter_eye = float(np.linalg.norm(r_out - l_out)) + 1e-9

        # ── Per-eye features ──────────────────────────
        features = []
        ears = []

        eye_configs = [
            (_L_IRIS_CENTER, _L_IRIS_CARD, _L_OUTER, _L_INNER, _L_UPPER, _L_LOWER),
            (_R_IRIS_CENTER, _R_IRIS_CARD, _R_OUTER, _R_INNER, _R_UPPER, _R_LOWER),
        ]

        for iris_c, iris_card, outer, inner, upper, lower in eye_configs:
            corner_out = pts[outer, :2]
            corner_in  = pts[inner, :2]
            eye_w = float(np.linalg.norm(corner_in - corner_out)) + 1e-9

            # Eye-local coordinate frame
            ex = (corner_in - corner_out) / eye_w
            ey = np.array([-ex[1], ex[0]])  # perpendicular (upward)

            # Iris center in eye-local coords
            iris_center = pts[iris_c, :2]
            d = iris_center - corner_out
            iris_cx = float(np.dot(d, ex))  # 0→1 across eye
            iris_cy = float(np.dot(d, ey))  # vertical offset

            # Iris radius normalised by inter-eye distance
            card_pts = pts[iris_card, :2]
            iris_r = float(np.mean(np.linalg.norm(card_pts - iris_center, axis=1)))
            iris_r_norm = iris_r / inter_eye

            # Eye aspect ratio (openness)
            upper_pts = pts[upper, :2]
            lower_pts = pts[lower, :2]
            vert_dists = np.linalg.norm(upper_pts - lower_pts, axis=1)
            ear = float(np.mean(vert_dists)) / eye_w
            ears.append(ear)

            # Eyelid contour in eye-local coords
            lid_feats = []
            for lid_ids in [upper, lower]:
                for idx in lid_ids:
                    d = pts[idx, :2] - corner_out
                    lid_feats.append(float(np.dot(d, ex)))
                    lid_feats.append(float(np.dot(d, ey)))

            features.extend([iris_cx, iris_cy, iris_r_norm, ear])
            features.extend(lid_feats)

        # Head pose
        features.extend([float(yaw), float(pitch), float(roll)])

        features = np.array(features, dtype=np.float64)

        # ── Blink detection ───────────────────────────
        avg_ear = (ears[0] + ears[1]) / 2.0
        self._ear_history.append(avg_ear)
        if len(self._ear_history) >= self._min_history:
            thr = float(np.mean(self._ear_history)) * self._blink_ratio
        else:
            thr = 0.15
        blink = avg_ear < thr

        return features, blink

    # ── Model API (same as GazeEstimator) ──────────────
    def train(self, X, y, variable_scaling=None):
        """Train the regression model on calibration data."""
        self.model.train(X, y, variable_scaling)

    def predict(self, X):
        """Predict screen (x, y) from feature array."""
        return self.model.predict(X)

    def save_model(self, path: str | Path = "gaze_model.pkl"):
        """Pickle the trained model."""
        self.model.save(path)

    def load_model(self, path: str | Path = "gaze_model.pkl"):
        """Load a previously saved model."""
        self.model = BaseModel.load(path)

    def close(self) -> None:
        """Release MediaPipe resources."""
        if getattr(self, "_face_landmarker", None) is not None:
            self._face_landmarker.close()
            self._face_landmarker = None

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

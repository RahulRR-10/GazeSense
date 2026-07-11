"""Gaze pipeline — MediaPipe + Ridge + 1-Euro Filter.

Feature extraction : GazeEstimator (MediaPipe FaceLandmarker)
Gaze model        : Ridge regression
Smoothing         : 1-Euro Filter (speed-adaptive low-pass)

The ONLY change from the original pipeline is the smoother:
KalmanEMA → 1-Euro.  Everything else (calibration, features,
prediction) is exactly the same as the original.
"""

import numpy as np

from iris_extractor import IrisGazeEstimator
from eyetrax.filters import OneEuroSmoother


class GazePipeline:
    """End-to-end gaze estimation: extract → predict → 1-Euro smooth."""

    def __init__(self):
        self.estimator = IrisGazeEstimator(model_name="ridge")
        self.smoother  = OneEuroSmoother(
            min_cutoff=0.1,
            beta=0.01,
            d_cutoff=1.0,
        )
        self.trained = False

    # ── Feature extraction (MediaPipe) ─────────────────
    def extract(self, frame):
        """Return ``(features, blink)`` or ``(None, False)``."""
        return self.estimator.extract_features(frame)

    # ── Calibration ────────────────────────────────────
    def train(self, features_list, targets_list):
        """Train Ridge model from calibration data."""
        X = np.array(features_list)
        y = np.array(targets_list)
        self.estimator.train(X, y)
        self.trained = True
        self.smoother.reset()

    # ── Prediction ─────────────────────────────────────
    def predict(self, features):
        """Predict screen ``(x, y)`` — 1-Euro smoothed."""
        pred = self.estimator.predict(np.array([features]))[0]
        return self.smoother.step(float(pred[0]), float(pred[1]))

    def predict_raw(self, features):
        """Predict screen ``(x, y)`` *without* any smoothing."""
        pred = self.estimator.predict(np.array([features]))[0]
        return float(pred[0]), float(pred[1])

    def gaze_from_frame(self, frame):
        """Full pipeline: BGR frame → smooth ``(x, y)`` or ``None``."""
        features, blink = self.extract(frame)
        if features is not None and not blink and self.trained:
            return self.predict(features)
        return None

    # ── Live filter tuning ─────────────────────────────
    def tune_filter(self, raw_positions):
        """Auto-tune 1-Euro min_cutoff from live fixation data."""
        positions = np.array(raw_positions, dtype=np.float32)
        if positions.shape[0] < 5:
            return
        std_x = float(np.std(positions[:, 0]))
        std_y = float(np.std(positions[:, 1]))
        noise_std = (std_x + std_y) / 2.0
        new_cutoff = max(0.05, min(0.3, 3.0 / (noise_std + 1.0)))
        self.smoother.min_cutoff = new_cutoff
        self.smoother.reset()

    # ── Persistence ────────────────────────────────────
    def save_model(self, path="gaze_model.pkl"):
        self.estimator.save_model(path)

    def load_model(self, path="gaze_model.pkl"):
        self.estimator.load_model(path)
        self.trained = True

    def close(self):
        """Release MediaPipe resources."""
        self.estimator.close()

"""Monkey-patch EyeTrax to use RPi stream + IR glint PCR features.

**Import this module before any ``eyetrax`` imports** so that calibration,
Kalman tuning, and the main tracking loop all transparently:

1. Read frames from the RPi MJPEG stream (instead of a local webcam).
2. Use Pupil-Center–Corneal-Reflection features (instead of MediaPipe).

Usage::

    import eyetrax_patch          # ← must come first
    from eyetrax import GazeEstimator, run_9_point_calibration
"""

import eyetrax.utils.video as _vid
from eyetrax.gaze import GazeEstimator

from pcr_extractor import PCRExtractor
from rpi_receiver import RPiReceiver

RPI_URL = "http://10.247.216.135:5000/video"

# ── Patch 1: open_camera → RPi stream ─────────────────
def patched_open_camera(index=0):
    """Return an RPiReceiver regardless of the requested camera index."""
    return RPiReceiver(RPI_URL)

_vid.open_camera = patched_open_camera

# ── Patch 2: extract_features → PCR (IR glint) ────────
_pcr = PCRExtractor()

def patched_extract_features(self, image):
    """Replace MediaPipe landmarks with PCR pupil/glint features."""
    return _pcr.extract_features(image)

GazeEstimator.extract_features = patched_extract_features

"""Pupil Center – Corneal Reflection (PCR) feature extractor for IR frames.

Replaces MediaPipe-based ``extract_features`` with a pipeline that works
on IR-illuminated images:

1. **Face / eye detection** — Haar cascades (gradient-based, works in IR).
2. **Pupil detection** — ``cv2.HoughCircles`` on the eye ROI (dark circle),
   with an adaptive-threshold fallback.
3. **Glint detection** — brightness thresholding for the IR LED reflection.
4. **PCR vector** — ``pupil_center − glint_pos``, normalised by eye size.

The resulting feature vector (13-dim) is fed directly into EyeTrax's ridge
regression model via the standard ``estimator.train()`` / ``predict()``
pipeline.
"""

import cv2
import numpy as np


class PCRExtractor:
    """Extract PCR gaze features from an IR camera frame."""

    def __init__(self):
        # Haar cascades (ship with OpenCV, work on IR)
        self.face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        )
        self.eye_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_eye.xml"
        )

    # ── public API (drop-in for GazeEstimator.extract_features) ──
    def extract_features(self, image):
        """Return ``(features_ndarray, blink_bool)`` or ``(None, False)``.

        Parameters
        ----------
        image : np.ndarray
            BGR frame from the camera.

        Returns
        -------
        features : np.ndarray | None
            13-element float64 vector:
            [left_pcr_x, left_pcr_y, left_pup_nx, left_pup_ny, left_pup_r,
             right_pcr_x, right_pcr_y, right_pup_nx, right_pup_ny, right_pup_r,
             face_cx, face_cy, face_scale]
        blink : bool
            Always ``False`` (blink detection not available in PCR mode).
        """
        gray = (
            cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            if image.ndim == 3
            else image
        )
        h, w = gray.shape[:2]

        # ── face detection ─────────────────────────────
        faces = self.face_cascade.detectMultiScale(
            gray, scaleFactor=1.3, minNeighbors=5,
            minSize=(w // 5, h // 5),
        )
        if len(faces) == 0:
            return None, False

        fx, fy, fw, fh = max(faces, key=lambda f: f[2] * f[3])
        face_roi = gray[fy : fy + fh, fx : fx + fw]

        # ── eye detection (upper half of face only) ────
        upper_face = face_roi[: fh // 2, :]
        eyes = self.eye_cascade.detectMultiScale(
            upper_face,
            scaleFactor=1.1,
            minNeighbors=4,
            minSize=(fw // 8, fh // 16),
        )
        if len(eyes) < 2:
            return None, False

        # Keep the two most likely eyes (sorted left → right)
        eyes = sorted(eyes, key=lambda e: e[0])[:2]

        features: list[float] = []
        for ex, ey, ew, eh in eyes:
            eye_roi = upper_face[ey : ey + eh, ex : ex + ew]

            pupil = self._detect_pupil(eye_roi)
            glint = self._detect_glint(eye_roi)

            if pupil is None or glint is None:
                return None, False

            px, py, pr = pupil
            gx, gy = glint

            # Normalised PCR vector
            pcr_x = (px - gx) / ew
            pcr_y = (py - gy) / eh
            # Normalised pupil position inside the eye region
            pup_nx = px / ew
            pup_ny = py / eh
            # Normalised pupil radius
            pup_r = pr / ew

            features.extend([pcr_x, pcr_y, pup_nx, pup_ny, pup_r])

        # Head-pose proxies (normalised to full frame)
        face_cx = (fx + fw / 2) / w
        face_cy = (fy + fh / 2) / h
        face_scale = fw / w
        features.extend([face_cx, face_cy, face_scale])

        return np.array(features, dtype=np.float64), False

    # ── private helpers ────────────────────────────────
    def _detect_pupil(self, eye_roi):
        """Find the pupil as the largest dark circle.

        Returns ``(cx, cy, radius)`` or ``None``.
        """
        blurred = cv2.GaussianBlur(eye_roi, (7, 7), 0)
        eh, ew = eye_roi.shape[:2]
        min_r = max(2, ew // 10)
        max_r = max(min_r + 1, ew // 3)

        circles = cv2.HoughCircles(
            blurred,
            cv2.HOUGH_GRADIENT,
            dp=1,
            minDist=ew // 2,
            param1=50,
            param2=25,
            minRadius=min_r,
            maxRadius=max_r,
        )

        if circles is not None:
            circles = np.round(circles[0]).astype(int)
            # Pick the circle whose centre is darkest (= pupil)
            best = min(
                circles,
                key=lambda c: blurred[
                    np.clip(c[1], 0, eh - 1),
                    np.clip(c[0], 0, ew - 1),
                ],
            )
            return (float(best[0]), float(best[1]), float(best[2]))

        # Fallback: adaptive threshold → largest dark blob
        thresh = cv2.adaptiveThreshold(
            blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY_INV, 11, 3,
        )
        contours, _ = cv2.findContours(
            thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE,
        )
        if contours:
            largest = max(contours, key=cv2.contourArea)
            area = cv2.contourArea(largest)
            if area > 4:
                M = cv2.moments(largest)
                if M["m00"] > 0:
                    cx = M["m10"] / M["m00"]
                    cy = M["m01"] / M["m00"]
                    r = float(np.sqrt(area / np.pi))
                    return (cx, cy, r)
        return None

    def _detect_glint(self, eye_roi):
        """Find the IR glint as the brightest small blob.

        Returns ``(cx, cy)`` or ``None``.
        """
        _, max_val, _, max_loc = cv2.minMaxLoc(eye_roi)

        if max_val < 150:
            return None  # no convincing bright spot

        # Threshold just below the peak
        thresh_val = int(max(180, max_val - 30))
        _, binary = cv2.threshold(eye_roi, thresh_val, 255, cv2.THRESH_BINARY)

        contours, _ = cv2.findContours(
            binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE,
        )
        if contours:
            # Choose the contour closest to eye centre (most likely the
            # corneal reflection rather than a specular highlight on the lid)
            eye_cx, eye_cy = eye_roi.shape[1] / 2, eye_roi.shape[0] / 2
            best = min(contours, key=lambda c: self._contour_dist(c, eye_cx, eye_cy))
            M = cv2.moments(best)
            if M["m00"] > 0:
                return (M["m10"] / M["m00"], M["m01"] / M["m00"])

        # Absolute fallback: use the single brightest pixel
        return (float(max_loc[0]), float(max_loc[1]))

    @staticmethod
    def _contour_dist(contour, cx, cy):
        M = cv2.moments(contour)
        if M["m00"] == 0:
            return float("inf")
        return (M["m10"] / M["m00"] - cx) ** 2 + (M["m01"] / M["m00"] - cy) ** 2

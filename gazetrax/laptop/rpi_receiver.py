"""MJPEG stream receiver that mimics the cv2.VideoCapture interface.

EyeTrax internally calls ``cap.read()`` on whatever ``open_camera()``
returns, so this class must expose the same API.
"""

import urllib.request

import cv2
import numpy as np


class RPiReceiver:
    """Reads an MJPEG HTTP stream and decodes it frame-by-frame."""

    def __init__(self, url: str):
        self.stream = urllib.request.urlopen(url)
        self._buf = b""

    # ── cv2.VideoCapture compatible interface ──────────
    def read(self):
        """Return ``(True, bgr_frame)`` for the next decoded JPEG frame."""
        while True:
            self._buf += self.stream.read(4096)
            # JPEG SOI and EOI markers
            a = self._buf.find(b"\xff\xd8")
            b = self._buf.find(b"\xff\xd9")
            if a != -1 and b != -1 and b > a:
                jpg = self._buf[a : b + 2]
                self._buf = self._buf[b + 2 :]
                frame = cv2.imdecode(
                    np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR
                )
                if frame is not None:
                    return True, frame

    def isOpened(self):
        return True

    def release(self):
        self.stream.close()

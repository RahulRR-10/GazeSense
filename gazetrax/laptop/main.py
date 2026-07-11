"""GazeSense — main entry point.

Run from the ``gazetrax/laptop/`` directory::

    python main.py

Phases (all rendered in the same Pygame fullscreen window):
    1. FACE WAIT      — wait for MediaPipe to detect a face (2 s hold)
    2. CALIBRATION     — 9-point dot sequence, collect features → train Ridge
    3. FILTER TUNING   — 3-point fixation, measure gaze noise → tune 1-Euro
    4. KEYBOARD        — gaze-driven dwell keyboard (1-Euro filter active)

Press **ESC** to exit at any time.
"""

import argparse
import math
import os
import sys
import threading
import time

import cv2
import numpy as np

# ── Ensure sibling modules + eyetrax source are importable ──
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
sys.path.insert(0, os.path.join(_HERE, "..", "..", "src"))

import pygame  # noqa: E402

from gaze_loop import GazePipeline  # noqa: E402
from keyboard_ui import DwellKeyboard  # noqa: E402

# RPiReceiver is only needed when not using --lapcam
try:
    from rpi_receiver import RPiReceiver  # noqa: E402
except ImportError:
    RPiReceiver = None

RPI_URL = "http://10.247.216.135:5000/video"

# ── Colours ────────────────────────────────────────────
BG         = (12, 12, 28)
GREEN      = (0, 230, 120)
YELLOW     = (255, 230, 0)
WHITE      = (255, 255, 255)
RED_SOFT   = (255, 80, 80)
BLUE_GAZE  = (80, 140, 255)
TEXT_DIM   = (180, 180, 195)


# ── Calibration / tuning point generators ──────────────
def _cal_points(sw, sh, rows=3, cols=3, margin=0.08):
    """3×3 serpentine grid (9 points) for calibration."""
    mx, my = int(sw * margin), int(sh * margin)
    gw, gh = sw - 2 * mx, sh - 2 * my
    pts = []
    for r in range(rows):
        col_range = range(cols) if r % 2 == 0 else range(cols - 1, -1, -1)
        for c in col_range:
            x = mx + int(c * gw / max(cols - 1, 1))
            y = my + int(r * gh / max(rows - 1, 1))
            pts.append((x, y))
    return pts


def _tune_points(sw, sh):
    """3 fixation points for filter noise measurement."""
    return [
        (sw // 2,     sh // 2),         # centre
        (sw // 4,     3 * sh // 4),     # bottom-left
        (3 * sw // 4, sh // 4),         # top-right
    ]


# ══════════════════════════════════════════════════════
class App:
    """Phased Pygame app: face-wait → calibrate → filter tune → keyboard."""

    def __init__(self, lapcam: bool = False):
        pygame.init()
        self.screen = pygame.display.set_mode((0, 0), pygame.FULLSCREEN)
        pygame.display.set_caption("GazeSense")
        self.sw, self.sh = self.screen.get_size()
        self.clock = pygame.time.Clock()

        # Fonts
        self.font_lg  = pygame.font.SysFont("Segoe UI", int(self.sh * 0.038))
        self.font_md  = pygame.font.SysFont("Segoe UI", int(self.sh * 0.028))
        self.font_sm  = pygame.font.SysFont("Segoe UI", int(self.sh * 0.020))

        # Core objects
        self.pipeline = GazePipeline()
        if lapcam:
            self.receiver = cv2.VideoCapture(0)
        else:
            self.receiver = RPiReceiver(RPI_URL)
        self.kb       = DwellKeyboard(self.sw, self.sh)

        # State
        self.phase   = "waiting_for_face"
        self.running = True

        # ── face-wait ──────────────────────────────────
        self._face_t0 = None
        self._face_hold = 2.0

        # ── calibration (9 points: pulse → settle → capture)
        self._cal_pts      = _cal_points(self.sw, self.sh)
        self._cal_idx      = 0
        self._cal_sub      = "pulse"
        self._cal_t0       = 0.0
        self._cal_feats    = []
        self._cal_targs    = []
        self._pulse_dur    = 0.8   # pulsing animation
        self._settle_dur   = 0.5   # eyes + stream settle (NO capture)
        self._capture_dur  = 1.5   # feature collection

        # ── filter tune (3 sequential timed dots) ──────
        self._tune_dots = _tune_points(self.sw, self.sh)
        self._tune_idx  = 0
        self._tune_sub  = "fixate"
        self._tune_t0   = 0.0
        self._tune_raw  = []       # raw [x,y] for noise measurement
        self._t_ema_x   = None     # local EMA for tune cursor
        self._t_ema_y   = None

        # ── shared tracker state ──────────────────────
        self._feat  = None
        self._blink = True
        self._lock  = threading.Lock()

        threading.Thread(target=self._tracker, daemon=True).start()

    # ── background tracker ─────────────────────────────
    def _tracker(self):
        while self.running:
            try:
                ok, frame = self.receiver.read()
                if ok:
                    f, b = self.pipeline.extract(frame)
                    with self._lock:
                        self._feat  = f
                        self._blink = b
            except Exception:
                time.sleep(0.05)

    def _snap(self):
        """Return (features_copy | None, blink)."""
        with self._lock:
            f, b = self._feat, self._blink
        return (f.copy() if f is not None else None), b

    # ── main loop ──────────────────────────────────────
    def run(self):
        while self.running:
            self._events()
            {
                "waiting_for_face": self._ph_face,
                "calibrating":     self._ph_cal,
                "training":        self._ph_training,
                "filter_tune":     self._ph_tune,
                "keyboard":        self._ph_kb,
            }[self.phase]()
            pygame.display.flip()
            self.clock.tick(60)
        self.receiver.release()
        self.pipeline.close()
        pygame.quit()

    def _events(self):
        for ev in pygame.event.get():
            if ev.type == pygame.QUIT:
                self.running = False
            elif ev.type == pygame.KEYDOWN and ev.key == pygame.K_ESCAPE:
                self.running = False

    # ──────────────────────────────────────────────────
    #  PHASE 1 — wait for face
    # ──────────────────────────────────────────────────
    def _ph_face(self):
        self.screen.fill(BG)
        feat, blink = self._snap()
        ok = feat is not None and not blink

        now = time.time()
        if ok:
            if self._face_t0 is None:
                self._face_t0 = now
            elapsed = now - self._face_t0
            if elapsed >= self._face_hold:
                self._go_cal()
                return
            # countdown arc
            t = elapsed / self._face_hold
            e = t * t * (3 - 2 * t)
            cx, cy, r = self.sw // 2, self.sh // 2, 50
            rect = pygame.Rect(cx - r, cy - r, r * 2, r * 2)
            pygame.draw.arc(self.screen, GREEN, rect,
                            math.pi / 2 - e * 2 * math.pi,
                            math.pi / 2, 6)
            self._txt(self.font_md, "Face detected — hold still …",
                      GREEN, cy + 80)
        else:
            self._face_t0 = None
            self._txt(self.font_lg,
                      "Position your face in front of the camera",
                      RED_SOFT, self.sh // 2 - 20)
            self._txt(self.font_sm,
                      "Ensure adequate lighting alongside IR LEDs",
                      TEXT_DIM, self.sh // 2 + 40)

    def _go_cal(self):
        self.phase = "calibrating"
        self._cal_idx = 0
        self._cal_sub = "pulse"
        self._cal_t0  = time.time()
        self._cal_feats.clear()
        self._cal_targs.clear()

    # ──────────────────────────────────────────────────
    #  PHASE 2 — 9-point calibration
    #
    #  Three sub-phases per dot:
    #    pulse  (0.8 s) — pulsing animation, user moves eyes
    #    settle (0.5 s) — dot steady, eyes + stream settle
    #    capture(1.5 s) — features collected here only
    #
    #  The settle delay is critical: the WLAN MJPEG stream
    #  has 100–300 ms latency.  Without it, features from
    #  the first few frames still show the user looking at
    #  the PREVIOUS dot, corrupting the training data.
    # ──────────────────────────────────────────────────
    def _ph_cal(self):
        self.screen.fill(BG)

        # all points done?
        if self._cal_idx >= len(self._cal_pts):
            if len(self._cal_feats) >= 9:
                self.phase = "training"
                self._train_started = False
            else:
                print(f"[GazeSense] Only {len(self._cal_feats)} samples — "
                      f"restarting calibration.")
                self._go_cal()
            return

        px, py = self._cal_pts[self._cal_idx]
        now = time.time()
        dt = now - self._cal_t0

        if self._cal_sub == "pulse":
            # ── pulsing dot: user moves eyes toward it ──
            if dt >= self._pulse_dur:
                self._cal_sub = "settle"
                self._cal_t0 = time.time()
                return
            r = 15 + int(15 * abs(math.sin(2 * math.pi * dt)))
            pygame.draw.circle(self.screen, GREEN, (px, py), r)

        elif self._cal_sub == "settle":
            # ── steady dot: eyes + stream catch up (no capture) ──
            if dt >= self._settle_dur:
                self._cal_sub = "capture"
                self._cal_t0 = time.time()
                return
            pygame.draw.circle(self.screen, YELLOW, (px, py), 20)

        else:  # capture
            # ── steady dot: NOW we collect features ──
            if dt >= self._capture_dur:
                self._cal_idx += 1
                self._cal_sub = "pulse"
                self._cal_t0 = time.time()
                return

            pygame.draw.circle(self.screen, GREEN, (px, py), 20)
            # progress arc
            t = dt / self._capture_dur
            e = t * t * (3 - 2 * t)
            ar = pygame.Rect(px - 40, py - 40, 80, 80)
            pygame.draw.arc(self.screen, WHITE, ar,
                            math.pi / 2 - e * 2 * math.pi,
                            math.pi / 2, 4)
            # capture features
            feat, blink = self._snap()
            if feat is not None and not blink:
                self._cal_feats.append(feat)
                self._cal_targs.append([px, py])

        self._txt(self.font_sm,
                  f"Look at the dot   ({self._cal_idx + 1}"
                  f"/{len(self._cal_pts)})   "
                  f"[{len(self._cal_feats)} samples]",
                  TEXT_DIM, self.sh - 50)

    # ──────────────────────────────────────────────────
    #  PHASE 2b — Training
    # ──────────────────────────────────────────────────
    def _ph_training(self):
        self.screen.fill(BG)
        self._txt(self.font_lg, "Training gaze model …", GREEN,
                  self.sh // 2 - 40)
        self._txt(self.font_sm,
                  f"{len(self._cal_feats)} samples collected",
                  TEXT_DIM, self.sh // 2 + 20)
        pygame.display.flip()  # force render before blocking train()

        if not self._train_started:
            self._train_started = True
            self.pipeline.train(self._cal_feats, self._cal_targs)
            self.pipeline.save_model()
            print(f"[GazeSense] Model trained — "
                  f"{len(self._cal_feats)} samples.")
            self._go_tune()

    # ──────────────────────────────────────────────────
    #  PHASE 3 — Interactive 1-Euro filter tuning (3 dots)
    #
    #  This phase measures REAL test-time noise by collecting
    #  raw (unsmoothed) predictions while the user fixates on
    #  3 known points.  The noise level is used to auto-tune
    #  the 1-Euro filter's min_cutoff parameter.
    #  A local EMA cursor is shown for visual feedback.
    # ──────────────────────────────────────────────────
    _TUNE_FIXATE  = 0.8   # pulsing dot (seconds)
    _TUNE_SETTLE  = 0.5   # eyes + stream settle (seconds)
    _TUNE_COLLECT = 1.5   # data capture (seconds)
    _TUNE_EMA     = 0.15  # local cursor smoothing

    def _go_tune(self):
        self.phase       = "filter_tune"
        self._tune_idx   = 0
        self._tune_sub   = "fixate"
        self._tune_t0    = time.time()
        self._tune_raw.clear()
        self._t_ema_x    = None
        self._t_ema_y    = None

    def _ph_tune(self):
        self.screen.fill(BG)

        # all dots done? → tune 1-Euro filter from noise data
        if self._tune_idx >= len(self._tune_dots):
            self.pipeline.tune_filter(self._tune_raw)
            print(f"[GazeSense] 1-Euro filter tuned from live data — "
                  f"{len(self._tune_raw)} samples.")
            self.phase = "keyboard"
            return

        px, py = self._tune_dots[self._tune_idx]
        now = time.time()
        dt  = now - self._tune_t0

        # ── get RAW prediction + update local EMA cursor ──
        feat, blink = self._snap()
        raw = None
        if feat is not None and not blink and self.pipeline.trained:
            raw = self.pipeline.predict_raw(feat)
            rx = max(0, min(self.sw, raw[0]))
            ry = max(0, min(self.sh, raw[1]))
            if self._t_ema_x is None:
                self._t_ema_x, self._t_ema_y = float(rx), float(ry)
            else:
                self._t_ema_x += self._TUNE_EMA * (rx - self._t_ema_x)
                self._t_ema_y += self._TUNE_EMA * (ry - self._t_ema_y)

        # ── fixate: pulsing dot ────────────────────────
        if self._tune_sub == "fixate":
            if dt >= self._TUNE_FIXATE:
                self._tune_sub = "settle"
                self._tune_t0  = time.time()
                return
            r = 15 + int(10 * abs(math.sin(2 * math.pi * dt)))
            pygame.draw.circle(self.screen, GREEN, (px, py), r)

        # ── settle: eyes + stream catch up ─────────────
        elif self._tune_sub == "settle":
            if dt >= self._TUNE_SETTLE:
                self._tune_sub = "collect"
                self._tune_t0  = time.time()
                return
            pygame.draw.circle(self.screen, YELLOW, (px, py), 20)

        # ── collect: steady dot + arc + raw data ───────
        else:
            if dt >= self._TUNE_COLLECT:
                self._tune_idx += 1
                self._tune_sub = "fixate"
                self._tune_t0  = time.time()
                return

            pygame.draw.circle(self.screen, GREEN, (px, py), 20)

            # progress arc
            t = dt / self._TUNE_COLLECT
            e = t * t * (3 - 2 * t)
            ar = pygame.Rect(px - 40, py - 40, 80, 80)
            pygame.draw.arc(self.screen, WHITE, ar,
                            math.pi / 2 - e * 2 * math.pi,
                            math.pi / 2, 4)

            # store RAW prediction (clamped) for noise measurement
            if raw is not None:
                self._tune_raw.append([
                    max(0, min(self.sw, raw[0])),
                    max(0, min(self.sh, raw[1])),
                ])

        # ── draw local EMA cursor ─────────────────────
        if self._t_ema_x is not None:
            gx = max(0, min(self.sw, int(self._t_ema_x)))
            gy = max(0, min(self.sh, int(self._t_ema_y)))
            pygame.draw.circle(self.screen, BLUE_GAZE, (gx, gy), 10)

        self._txt(self.font_md, "Look at the green dot",
                  TEXT_DIM, self.sh - 50)
        self._txt(self.font_sm,
                  f"Fine-tuning gaze filter   "
                  f"({self._tune_idx + 1}/{len(self._tune_dots)})",
                  TEXT_DIM, self.sh - 20)

    # ──────────────────────────────────────────────────
    #  PHASE 4 — gaze keyboard (1-Euro filter active)
    # ──────────────────────────────────────────────────
    def _ph_kb(self):
        feat, blink = self._snap()
        if feat is not None and not blink and self.pipeline.trained:
            result = self.pipeline.predict(feat)  # 1-Euro smoothed
            if result is not None:
                self.kb.update_gaze(*result)
        self.kb.tick()
        self.kb.draw(self.screen)

    # ── helpers ────────────────────────────────────────
    def _txt(self, font, text, color, y):
        ts = font.render(text, True, color)
        self.screen.blit(ts, (self.sw // 2 - ts.get_width() // 2, y))


# ══════════════════════════════════════════════════════
def main():
    parser = argparse.ArgumentParser(description="GazeSense dwell keyboard")
    parser.add_argument(
        "--lapcam", action="store_true",
        help="Use laptop webcam instead of RPi MJPEG stream"
    )
    args = parser.parse_args()
    App(lapcam=args.lapcam).run()

if __name__ == "__main__":
    main()

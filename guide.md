

# GazeSense Implementation Plan (Repo-Verified)

## What I found in EyeTrax source

**Key facts the agent must know:**

| Question | Answer |
|---|---|
| How does `extract_features` work? | Takes a raw BGR numpy frame, converts to RGB internally, runs MediaPipe FaceLandmarker |
| Does calibration open its own camera? | **Yes** — `run_9_point_calibration` calls `open_camera(camera_index)` internally which calls `cv2.VideoCapture(index)` |
| How to inject RPi camera? | **Monkey-patch `eyetrax.utils.video.open_camera`** to return your custom receiver |
| Is `extract_features` frame-based? | Yes — stateless per frame, just pass the numpy array |
| Where is Kalman filter applied? | **After** `predict()`, in the `KalmanSmoother.step(x, y)` call |
| Does it need RGB or BGR? | Accepts BGR — it does `cv2.cvtColor(image, cv2.COLOR_BGR2RGB)` internally |
| IR/MediaPipe compatibility? | MediaPipe FaceLandmarker needs visible facial structure — **pure IR-only frames will likely fail** |

---

## Architecture

```
RPi                              Laptop
────────────────────             ────────────────────────────────
GPIO17 HIGH → LEDs ON
picamera2 → frames
Flask MJPEG on :5000  ──eth──▶  RPiReceiver.read() → BGR frame
                                        │
                                 monkey-patch open_camera()
                                        │
                                 GazeEstimator.extract_features(frame)
                                 [MediaPipe FaceLandmarker]
                                        │
                                 estimator.predict(features)
                                        │
                                 KalmanSmoother.step(x, y)
                                        │
                                 keyboard_ui ← gaze (x, y)
```

---

## File Structure

```
gazetrax/
├── rpi/
│   └── stream.py
└── laptop/
    ├── rpi_receiver.py      # MJPEG → BGR frame, mimics cv2.VideoCapture
    ├── eyetrax_patch.py     # monkey-patches open_camera + calibration fns
    ├── gaze_loop.py         # main tracking loop
    ├── keyboard_ui.py       # pygame dwell keyboard
    └── main.py
```

---

## `rpi/stream.py`

```python
import RPi.GPIO as GPIO
import time
from flask import Flask, Response
from picamera2 import Picamera2
from picamera2.encoders import MJPEGEncoder
from picamera2.outputs import FileOutput
import io, threading

GPIO.setmode(GPIO.BCM)
GPIO.setup(17, GPIO.OUT)
GPIO.output(17, GPIO.HIGH)  # IR LEDs ON

app = Flask(__name__)
picam2 = Picamera2()
picam2.configure(picam2.create_video_configuration(main={"size": (640, 480)}))

class StreamOutput(io.BufferedIOBase):
    def __init__(self):
        self.frame = None
        self.condition = threading.Condition()
    def write(self, buf):
        with self.condition:
            self.frame = buf
            self.condition.notify_all()

output = StreamOutput()
picam2.start_recording(MJPEGEncoder(), FileOutput(output))

def gen():
    while True:
        with output.condition:
            output.condition.wait()
            frame = output.frame
        yield (b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')

@app.route('/video')
def video():
    return Response(gen(), mimetype='multipart/x-mixed-replace; boundary=frame')

app.run(host='0.0.0.0', port=5000)
```

---

## `laptop/rpi_receiver.py`

Mimics `cv2.VideoCapture` interface exactly — because EyeTrax calls `.read()` on whatever `open_camera()` returns:

```python
import urllib.request
import numpy as np
import cv2

class RPiReceiver:
    def __init__(self, url):
        self.stream = urllib.request.urlopen(url)
        self._buf = b''

    def read(self):
        while True:
            self._buf += self.stream.read(4096)
            a = self._buf.find(b'\xff\xd8')
            b = self._buf.find(b'\xff\xd9')
            if a != -1 and b != -1:
                jpg = self._buf[a:b+2]
                self._buf = self._buf[b+2:]
                frame = cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR)
                if frame is not None:
                    return True, frame

    def isOpened(self):
        return True

    def release(self):
        self.stream.close()
```

---

## `laptop/eyetrax_patch.py`

**Critical** — EyeTrax's calibration and `open_camera` all call `cv2.VideoCapture` internally. Monkey-patch before importing anything from eyetrax:

```python
import eyetrax.utils.video as _vid
from rpi_receiver import RPiReceiver

RPI_URL = "http://192.168.0.2:5000/video"

# Patch open_camera so ALL eyetrax internals use RPi stream
def patched_open_camera(index=0):
    return RPiReceiver(RPI_URL)

_vid.open_camera = patched_open_camera
```

After this patch, `run_9_point_calibration`, `KalmanSmoother.tune()`, and the main loop all transparently use RPi frames.

---

## `laptop/gaze_loop.py`

```python
import numpy as np
import eyetrax_patch  # apply patch FIRST before any eyetrax imports
from eyetrax import GazeEstimator, run_9_point_calibration
from eyetrax.filters import KalmanSmoother, make_kalman

def build_gaze_pipeline():
    estimator = GazeEstimator()
    run_9_point_calibration(estimator, camera_index=0)
    estimator.save_model("gaze_model.pkl")

    kalman = make_kalman()
    smoother = KalmanSmoother(kalman)
    smoother.tune(estimator, camera_index=0)
    return estimator, smoother

def gaze_coords(estimator, smoother, frame):
    features, blink = estimator.extract_features(frame)
    if features is not None and not blink:
        x, y = map(int, estimator.predict([features])[0])
        return smoother.step(x, y)
    return None
```

---

## `laptop/keyboard_ui.py`

```python
import pygame, time, threading

KEYS = [
    list("QWERTYUIOP"),
    list("ASDFGHJKL"),
    list("ZXCVBNM") + ["SPACE", "DEL"],
]
DWELL_MS = 800

class DwellKeyboard:
    def __init__(self, screen_w, screen_h):
        self.screen_w = screen_w
        self.screen_h = screen_h
        self.text = ""
        self.dwell_key = None
        self.dwell_start = None
        self.gaze = (0, 0)

    def update_gaze(self, x, y):
        self.gaze = (x, y)

    def get_key_at(self, x, y):
        # Agent implements: map (x,y) → key based on keyboard layout rects
        pass

    def tick(self):
        key = self.get_key_at(*self.gaze)
        if key == self.dwell_key and key is not None:
            if time.time() - self.dwell_start > DWELL_MS / 1000:
                self._select(key)
                self.dwell_key = None
        else:
            self.dwell_key = key
            self.dwell_start = time.time()

    def _select(self, key):
        if key == "DEL":
            self.text = self.text[:-1]
        elif key == "SPACE":
            self.text += " "
        else:
            self.text += key

    def draw(self, surface):
        # Agent implements: draw QWERTY keys + progress arc during dwell
        pass
```

---

## `laptop/main.py`

```python
import pygame
import threading
from rpi_receiver import RPiReceiver
import eyetrax_patch
from eyetrax import GazeEstimator, run_9_point_calibration
from eyetrax.filters import KalmanSmoother, make_kalman
from gaze_loop import build_gaze_pipeline, gaze_coords
from keyboard_ui import DwellKeyboard
import numpy as np

RPI_URL = "http://192.168.0.2:5000/video"

pygame.init()
screen = pygame.display.set_mode((0, 0), pygame.FULLSCREEN)
sw, sh = screen.get_size()

estimator, smoother = build_gaze_pipeline()
kb = DwellKeyboard(sw, sh)
receiver = RPiReceiver(RPI_URL)

def tracking_thread():
    while True:
        ok, frame = receiver.read()
        if ok:
            result = gaze_coords(estimator, smoother, frame)
            if result:
                kb.update_gaze(*result)

t = threading.Thread(target=tracking_thread, daemon=True)
t.start()

clock = pygame.time.Clock()
while True:
    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            pygame.quit()
            exit()
    screen.fill((0, 0, 0))
    kb.tick()
    kb.draw(screen)
    pygame.display.flip()
    clock.tick(60)
```

---

## IR + MediaPipe Warning — Agent Must Handle This

EyeTrax uses `mediapipe.tasks.vision.FaceLandmarker` which is trained on **visible-light RGB images**. NoIR camera in IR-only lighting produces near-infrared grayscale images that look very different from training data.

**Agent must test:** In ambient light + IR LEDs together, does MediaPipe detect the face? If yes, proceed. If no (returns `None` from `extract_features`), two options:

1. **Add a small visible-light source** (desk lamp) alongside IR LEDs — MediaPipe can see the face, IR LEDs add the glint on top
2. **Replace `extract_features` entirely** with custom PCR detection using `cv2.HoughCircles` for pupil + blob detection for glint, then compute `pcr_vector = pupil_center - glint_pos` as the feature, and train EyeTrax's calibration model (`estimator.train()`) on those custom features instead

Option 2 is the full GazeSense paper approach and gives better accuracy. Option 1 is faster to get working.

---

## Dependencies

**RPi (`pip install`):**
```
flask picamera2 RPi.GPIO
```

**Laptop (`pip install`):**
```
eyetrax opencv-python pygame numpy
```

---

## Done Criteria

- [ ] IR LEDs fire on stream start
- [ ] Laptop receives frames over ethernet
- [ ] MediaPipe detects face in IR+ambient light (or PCR fallback implemented)
- [ ] 9-point calibration completes via RPi stream
- [ ] `gaze_coords` returns valid (x, y)
- [ ] Kalman smoothing active
- [ ] Dwell keyboard renders fullscreen
- [ ] 800ms dwell selects a key
- [ ] Text accumulates correctly
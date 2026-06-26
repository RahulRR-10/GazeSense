    """RPi MJPEG streaming server.

    Run on the Raspberry Pi:
        python stream.py

    Turns on IR LEDs via GPIO17, captures 640×480 video with Picamera2,
    and serves an MJPEG stream at http://0.0.0.0:5000/video.
    """

    import io
    import threading

    from gpiozero import LED
    from flask import Flask, Response
    from picamera2 import Picamera2
    from picamera2.encoders import MJPEGEncoder
    from picamera2.outputs import FileOutput

    # ── IR LED control ─────────────────────────────────────
    ir_led = LED(17)
    ir_led.on()  # IR LEDs ON

    # ── Camera setup ───────────────────────────────────────
    app = Flask(__name__)
    picam2 = Picamera2()
    picam2.configure(
        picam2.create_video_configuration(main={"size": (640, 480)})
    )


    class StreamOutput(io.BufferedIOBase):
        """Thread-safe buffer that holds the latest MJPEG frame."""

        def __init__(self):
            self.frame = None
            self.condition = threading.Condition()

        def write(self, buf):
            with self.condition:
                self.frame = buf
                self.condition.notify_all()


    output = StreamOutput()
    picam2.start_recording(MJPEGEncoder(), FileOutput(output))


    # ── MJPEG generator ───────────────────────────────────
    def gen():
        while True:
            with output.condition:
                output.condition.wait()
                frame = output.frame
            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n\r\n" + frame + b"\r\n"
            )


    @app.route("/video")
    def video():
        return Response(
            gen(), mimetype="multipart/x-mixed-replace; boundary=frame"
        )


    if __name__ == "__main__":
        try:
            app.run(host="0.0.0.0", port=5000)
        finally:
            ir_led.close()

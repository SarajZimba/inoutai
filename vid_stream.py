from gevent import monkey
monkey.patch_all()

from flask import Flask, Response
from flask_socketio import SocketIO
import subprocess
import base64
import socketio
import cv2
import time
import numpy as np
from gevent.queue import Queue, Empty
from gevent.lock import Semaphore

# =========================================================
# CONFIG
# =========================================================
CAMERA_URL = "rtsp://admin:WFJYYA@192.168.101.2:554/streaming/channels/101/"
FRAME_RATE = 10
BUFFER_SIZE = 30

DETECTION_SERVER = "http://103.250.132.116:8017"
OUTLET_NAME = "Outlet1"
CAMERA_ID = "Cam1"

DETECTION_WIDTH = 640
DETECTION_HEIGHT = 360
JPEG_QUALITY = 75
DETECTION_EVERY_N_FRAMES = 2

# =========================================================
# APP
# =========================================================
app = Flask(__name__)
socketio_app = SocketIO(app, async_mode="gevent", cors_allowed_origins="*")

frame_queue = Queue(maxsize=BUFFER_SIZE)

_started = False
_lock = Semaphore()

# =========================================================
# DETECTION SOCKET
# =========================================================
sio = socketio.Client(reconnection=True)

@sio.event
def connect():
    print("✅ Connected to detection backend")

@sio.on("detection")
def on_detection(data):
    socketio_app.emit("detection", data)

# =========================================================
# SEND FRAME TO DETECTION (SAFE)
# =========================================================
def send_frame_to_detection(frame):
    if not sio.connected:
        return

    small = cv2.resize(frame, (DETECTION_WIDTH, DETECTION_HEIGHT))
    ok, buf = cv2.imencode(
        ".jpg",
        small,
        [int(cv2.IMWRITE_JPEG_QUALITY), JPEG_QUALITY]
    )
    if ok:
        sio.emit("frame", {
            "image": base64.b64encode(buf).decode()
        })

# =========================================================
# FFMPEG COMMAND (STABLE)
# =========================================================
def ffmpeg_cmd():
    return [
        "/usr/bin/ffmpeg",
        "-loglevel", "error",
        "-rtsp_transport", "tcp",
        "-i", CAMERA_URL,
        "-an",
        "-vf", f"fps={FRAME_RATE},scale=1280:-1",
        "-f", "image2pipe",
        "-vcodec", "mjpeg",
        "-"
    ]

# =========================================================
# CAPTURE LOOP (BULLETPROOF)
# =========================================================
def capture_frames():
    frame_id = 0
    buffer = b""

    while True:
        print("📸 Starting FFmpeg")
        process = subprocess.Popen(
            ffmpeg_cmd(),
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            bufsize=0
        )

        try:
            while True:
                chunk = process.stdout.read(4096)
                if not chunk:
                    raise RuntimeError("FFmpeg stream ended")

                buffer += chunk

                while True:
                    start = buffer.find(b"\xff\xd8")
                    end = buffer.find(b"\xff\xd9")

                    if start == -1 or end == -1 or end < start:
                        break

                    jpeg_bytes = buffer[start:end + 2]
                    buffer = buffer[end + 2:]

                    # ✅ bytes → numpy → frame
                    arr = np.frombuffer(jpeg_bytes, dtype=np.uint8)
                    frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)

                    if frame is None:
                        continue

                    # Browser queue
                    if frame_queue.full():
                        frame_queue.get_nowait()
                    frame_queue.put(jpeg_bytes)

                    # Detection
                    frame_id += 1
                    if frame_id % DETECTION_EVERY_N_FRAMES == 0:
                        send_frame_to_detection(frame)

        except Exception as e:
            print("⚠️ Capture restart:", e)

        finally:
            process.kill()
            socketio_app.sleep(2)

# =========================================================
# STREAM TO BROWSER (NON-BLOCKING)
# =========================================================
def generate_frames():
    last = None
    while True:
        try:
            last = frame_queue.get(timeout=2)
            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n\r\n" +
                last +
                b"\r\n"
            )
        except Empty:
            if last:
                yield (
                    b"--frame\r\n"
                    b"Content-Type: image/jpeg\r\n\r\n" +
                    last +
                    b"\r\n"
                )

# =========================================================
# ROUTES
# =========================================================
@app.route("/")
def index():
    return '<img src="/video_feed" style="width:100%">'

@app.route("/video_feed")
def video_feed():
    return Response(
        generate_frames(),
        mimetype="multipart/x-mixed-replace; boundary=frame",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "Access-Control-Allow-Origin": "*"
        }
    )

# =========================================================
# START SERVICES (GUNICORN SAFE)
# =========================================================
def start_services():
    global _started
    with _lock:
        if _started:
            return
        _started = True

        print("🚀 Initializing services")
        sio.connect(
            DETECTION_SERVER,
            transports=["websocket"],
            auth={
                "outlet_name": OUTLET_NAME,
                "camera_id": CAMERA_ID
            }
        )
        socketio_app.start_background_task(capture_frames)

start_services()
import base64
import threading
import time
from typing import Dict, Any

import cv2
import numpy as np
from flask_socketio import SocketIO, emit
from ultralytics import YOLO

# =========================================================
# DEVICE
# =========================================================
try:
    import torch
    DEVICE = 0 if torch.cuda.is_available() else "cpu"
except Exception:
    DEVICE = "cpu"

# =========================================================
# CONFIG
# =========================================================
MODEL_PATH = "yolov8n.pt"
TRACKER_CFG = "bytetrack.yaml"

INFER_IMGSZ = 640
CONF_THRES = 0.35
IOU_THRES = 0.45
TARGET_FPS = 12

PERSON_CLASS = 0
MIN_DET_AREA_PX = 300
LINE_DEADZONE_PX = 8
TRACK_TTL_SEC = 2.0
CONFIG_REFRESH_SEC = 3

OUTLET_NAME = "Outlet1"
CAMERA_ID = "Cam1"

# =========================================================
# DATABASE
# =========================================================
from mydb import load_camera_config, update_camera_config_db

# =========================================================
# GLOBAL STATE
# =========================================================
data_lock = threading.Lock()

camera_config = {
    "line_mode": "vertical",
    "in_direction": "left_to_right",
    "line_x_ratio": 0.5,
    "line_y_ratio": 0.5,
    "rotate_frame": True
}

_last_cfg_reload = 0.0
_last_ts = 0.0

in_count = 0
out_count = 0
track_state: Dict[int, Dict[str, Any]] = {}

# =========================================================
# MODEL
# =========================================================
model = YOLO(MODEL_PATH)
dummy = np.zeros((INFER_IMGSZ, INFER_IMGSZ, 3), dtype=np.uint8)
model.predict(dummy, imgsz=INFER_IMGSZ, device=DEVICE, verbose=False)

# =========================================================
# UTILS
# =========================================================
def _now():
    return time.time()

def _throttle():
    global _last_ts
    dt = _now() - _last_ts
    min_dt = 1.0 / TARGET_FPS
    if dt < min_dt:
        time.sleep(min_dt - dt)
    _last_ts = _now()

def refresh_camera_config():
    global _last_cfg_reload, in_count, out_count

    now = time.time()
    if now - _last_cfg_reload < CONFIG_REFRESH_SEC:
        return

    try:
        new_cfg = load_camera_config(OUTLET_NAME, CAMERA_ID)
        with data_lock:
            if new_cfg != camera_config:
                if new_cfg.get("rotate_frame") != camera_config.get("rotate_frame"):
                    track_state.clear()
                camera_config.update(new_cfg)
                in_count = 0
                out_count = 0
                print("Camera config hot-reloaded:", camera_config)
        _last_cfg_reload = now
    except Exception as e:
        print("Config reload failed:", e)

def decode_base64(b64):
    arr = np.frombuffer(base64.b64decode(b64), np.uint8)
    return cv2.imdecode(arr, cv2.IMREAD_COLOR)

def bbox_center(b):
    return (0.5 * (b[0] + b[2]), 0.5 * (b[1] + b[3]))

def bbox_area(b):
    return max(0, b[2] - b[0]) * max(0, b[3] - b[1])

def side_of_line(val, line_val):
    if val < line_val - LINE_DEADZONE_PX:
        return -1
    if val > line_val + LINE_DEADZONE_PX:
        return 1
    return 0

def cleanup_tracks(ts):
    stale = [k for k, v in track_state.items() if ts - v["last_ts"] > TRACK_TTL_SEC]
    for k in stale:
        track_state.pop(k, None)

# =========================================================
# ROTATION LOGIC
# =========================================================
def rotate_frame(frame):
    return cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)

def rotated_camera_config(cfg):
    cfg = cfg.copy()
    if cfg["line_mode"] == "vertical":
        cfg["line_mode"] = "horizontal"
        cfg["line_y_ratio"] = 1.0 - cfg["line_x_ratio"]
    else:
        cfg["line_mode"] = "vertical"
        cfg["line_x_ratio"] = cfg["line_y_ratio"]

    cfg["in_direction"] = {
        "left_to_right": "top_to_bottom",
        "right_to_left": "bottom_to_top",
        "top_to_bottom": "right_to_left",
        "bottom_to_top": "left_to_right"
    }[cfg["in_direction"]]

    return cfg

# =========================================================
# COUNTING LOGIC
# =========================================================
def update_counts(detections, w, h, cfg):
    global in_count, out_count
    ts = _now()
    line_x = int(w * cfg["line_x_ratio"])
    line_y = int(h * cfg["line_y_ratio"])

    with data_lock:
        for det in detections:
            if det["class_id"] != PERSON_CLASS:
                continue

            tid = det.get("track_id")
            if tid is None:
                continue

            cx, cy = bbox_center(det["bbox"])
            curr_side = side_of_line(cx if cfg["line_mode"] == "vertical" else cy,
                                     line_x if cfg["line_mode"] == "vertical" else line_y)

            if tid not in track_state:
                track_state[tid] = {"first_side": curr_side, "counted": False, "last_ts": ts}
                continue

            st = track_state[tid]
            if not st["counted"]:
                fd, cd = st["first_side"], curr_side
                d = cfg["in_direction"]

                is_in = ((d in ("left_to_right", "top_to_bottom") and fd == -1 and cd == 1) or
                         (d in ("right_to_left", "bottom_to_top") and fd == 1 and cd == -1))

                is_out = ((d in ("left_to_right", "top_to_bottom") and fd == 1 and cd == -1) or
                          (d in ("right_to_left", "bottom_to_top") and fd == -1 and cd == 1))

                if is_in:
                    in_count += 1
                    st["counted"] = True
                elif is_out:
                    out_count += 1
                    st["counted"] = True

            st["last_ts"] = ts

        cleanup_tracks(ts)

        return line_x, line_y, in_count, out_count

# =========================================================
# INFERENCE
# =========================================================
def run_inference(frame):
    h, w = frame.shape[:2]
    detections = []

    results = model.track(frame,
                          persist=True,
                          imgsz=INFER_IMGSZ,
                          conf=CONF_THRES,
                          iou=IOU_THRES,
                          device=DEVICE,
                          tracker=TRACKER_CFG,
                          verbose=False)

    for r in results:
        if r.boxes is None:
            continue

        ids = getattr(r.boxes, "id", None)
        for i in range(len(r.boxes)):
            x1, y1, x2, y2 = map(int, r.boxes.xyxy[i])
            bbox = [x1, y1, x2, y2]

            if bbox_area(bbox) < MIN_DET_AREA_PX:
                continue

            cls_id = int(r.boxes.cls[i])
            det = {
                "bbox": bbox,
                "class_id": cls_id,
                "label": model.names.get(cls_id, str(cls_id)),
                "confidence": float(r.boxes.conf[i])
            }
            if ids is not None:
                det["track_id"] = int(ids[i])

            detections.append(det)

    return detections, w, h

# =========================================================
# SOCKET.IO
# =========================================================
def register_inout_sockets(socketio: SocketIO):

    @socketio.on("frame")
    def on_frame(data):
        refresh_camera_config()
        _throttle()

        frame = decode_base64(data["image"])
        cfg = camera_config.copy()

        if cfg.get("rotate_frame"):
            frame = rotate_frame(frame)
            cfg = rotated_camera_config(cfg)

        detections, w, h = run_inference(frame)
        line_x, line_y, cin, cout = update_counts(detections, w, h, cfg)

        emit("detection", {
            "detections": detections,
            "width": w,
            "height": h,
            "line_x": line_x,
            "line_y": line_y,
            "line_mode": camera_config["line_mode"],
            "in_direction": camera_config["in_direction"],
            "rotate_frame": camera_config["rotate_frame"],
            "in_count": cin,
            "out_count": cout
        })

    @socketio.on("reset_counters")
    def reset():
        global in_count, out_count
        with data_lock:
            in_count = 0
            out_count = 0
            track_state.clear()

        emit("counters_reset", {"in_count": 0, "out_count": 0})

    @socketio.on("update_camera_config")
    def update_camera_config_socket(data):
        required = {"line_mode", "in_direction", "line_x_ratio", "line_y_ratio", "rotate_frame"}

        if not required.issubset(data):
            emit("config_error", {"error": "Missing fields"})
            return

        try:
            new_cfg = {
                "line_mode": data["line_mode"],
                "in_direction": data["in_direction"],
                "line_x_ratio": float(data["line_x_ratio"]),
                "line_y_ratio": float(data["line_y_ratio"]),
                "rotate_frame": bool(data["rotate_frame"])
            }

            update_camera_config_db(OUTLET_NAME, CAMERA_ID, new_cfg)

            with data_lock:
                camera_config.update(new_cfg)
                track_state.clear()
                global in_count, out_count
                in_count = 0
                out_count = 0

            emit("config_updated", {
                "status": "ok",
                "camera_config": camera_config
            })

            print("Camera config updated from frontend:", camera_config)

        except Exception as e:
            emit("config_error", {"error": str(e)})
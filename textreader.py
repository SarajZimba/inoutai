import base64
from typing import Dict, Any, Optional
import cv2
import numpy as np
from flask_socketio import SocketIO, emit
from flask import request
import easyocr

# ---------------------------
# Config
# ---------------------------
FRAME_WIDTH = 640
FRAME_HEIGHT = 480
CONF_THRESHOLD = 0.4  # EasyOCR confidence is 0-1

# Initialize EasyOCR reader once (English only for example)
reader = easyocr.Reader(['en'], gpu=False)  # set gpu=True if you have CUDA

# ---------------------------
# Helpers
# ---------------------------
def _decode_base64_to_bgr(b64_str: str) -> Optional[np.ndarray]:
    if not b64_str:
        return None
    try:
        img_bytes = base64.b64decode(b64_str)
        np_arr = np.frombuffer(img_bytes, np.uint8)
        frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
        if frame is not None:
            frame = cv2.resize(frame, (FRAME_WIDTH, FRAME_HEIGHT))
        return frame
    except Exception:
        return None

def _detect_text(frame: np.ndarray):
    """Detect text using EasyOCR and return bounding boxes and text."""
    results = reader.readtext(frame)
    detections = []

    for bbox, text, conf in results:
        if conf >= CONF_THRESHOLD and text.strip():
            x_coords = [int(pt[0]) for pt in bbox]  # convert to int
            y_coords = [int(pt[1]) for pt in bbox]  # convert to int
            x1, y1 = min(x_coords), min(y_coords)
            x2, y2 = max(x_coords), max(y_coords)

            detections.append({
                "bbox": [x1, y1, x2, y2],
                "text": text,
                "confidence": float(conf * 100)
            })
    return detections


# ---------------------------
# Socket Registration
# ---------------------------
def register_image_text_sockets(socketio: SocketIO):
    """Register socket events for one-time image OCR."""

    @socketio.on("image_text")
    def on_image_text(data: Dict[str, Any]):
        print(f"Received image_text request from client: {request.sid}")

        if "image" not in data:
            print("No image found in data")
            emit("text_result", {"error": "no_image"})
            return

        frame = _decode_base64_to_bgr(data["image"])
        if frame is None:
            print("Failed to decode image")
            emit("text_result", {"error": "decode_failed"})
            return

        try:
            detections = _detect_text(frame)
            print("Detections:", detections)
            emit("text_result", {
                "detections": detections,
                "width": frame.shape[1],
                "height": frame.shape[0]
            })
        except Exception as e:
            print("Error during OCR:", e)
            emit("text_result", {"error": str(e)}, to=request.sid)
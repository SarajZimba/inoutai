import base64
import threading
import time
from typing import Dict, Any, Optional, List, Tuple
from collections import defaultdict
import cv2
import numpy as np
from flask_socketio import SocketIO, emit
from ultralytics import YOLO

# ---------------------------
# Config
# ---------------------------
POSE_MODEL_PATH = "yolov8n-pose.pt"
TRACKER_CONFIG = "bytetrack.yaml"
INFER_IMGSZ = 640
CONF_THRES = 0.35
TARGET_FPS = 12  # limit sending frames
MAX_HISTORY_FRAMES = 30  # for movement detection

# -------- Walking/gait thresholds (normalized by body scale) --------
# distance per frame divided by leg length
WALK_SPEED_THR_HI = 0.025   # definitive walking if speed above this
WALK_SPEED_THR_LO = 0.015   # allow walking if gait cue is present and speed above this
STILLNESS_THR = 0.010       # considered still if below this (helps sitting)
STATE_HYSTERESIS_FRAMES = 3 # frames required to switch primary state

TORCH_HAS_CUDA = False
try:
    import torch
    TORCH_HAS_CUDA = torch.cuda.is_available()
except Exception:
    pass

device = 0 if TORCH_HAS_CUDA else "cpu"

# ---------------------------
# Globals
# ---------------------------
data_lock = threading.Lock()
_last_ts = 0.0
frame_count = 0

# Person tracking
person_id_map = {}  # track_id → persistent person_id
next_person_id = 1
person_history = defaultdict(lambda: {
    'positions': [],          # [(hip_x, hip_y)]
    'scales': [],             # [leg_length]
    'speeds': [],             # [normalized speed]
    'last_seen': 0,
    'labels_history': [],
    'keypoints_history': [],
    'state': 'standing',      # NEW: primary state
    'state_streak': 0         # NEW: frames persisted in current candidate state
})

# ---------------------------
# Load Model with Tracking
# ---------------------------
pose_model = YOLO(POSE_MODEL_PATH)
# warm-up
try:
    dummy = np.zeros((INFER_IMGSZ, INFER_IMGSZ, 3), dtype=np.uint8)
    _ = pose_model.track(dummy, imgsz=INFER_IMGSZ, conf=CONF_THRES,
                         device=device, verbose=False, tracker=TRACKER_CONFIG)
except Exception as e:
    print(f"Warning: Warm-up failed: {e}")

# ---------------------------
# Helpers
# ---------------------------
def _now() -> float:
    return time.time()

def _maybe_throttle() -> None:
    """Throttle to maintain TARGET_FPS."""
    global _last_ts
    min_dt = 1.0 / float(TARGET_FPS)
    t = _now()
    dt = t - _last_ts
    if dt < min_dt:
        time.sleep(min_dt - dt)
    _last_ts = _now()

def _decode_base64_to_bgr(b64_str: str) -> Optional[np.ndarray]:
    if not b64_str:
        return None
    try:
        img_bytes = base64.b64decode(b64_str)
        np_arr = np.frombuffer(img_bytes, np.uint8)
        return cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
    except Exception:
        return None

def angle_between_points(a, b, c) -> float:
    """Angle at b given points a-b-c."""
    ba = a - b
    bc = c - b
    denom = (np.linalg.norm(ba) * np.linalg.norm(bc) + 1e-6)
    cos_angle = np.dot(ba, bc) / denom
    return np.degrees(np.arccos(np.clip(cos_angle, -1.0, 1.0)))

def get_persistent_person_id(track_id: int) -> Tuple[int, str]:
    """Map temporary track_id to persistent person_id"""
    global next_person_id, person_id_map
    with data_lock:
        if track_id not in person_id_map:
            person_id_map[track_id] = next_person_id
            next_person_id += 1
        person_id = person_id_map[track_id]
        person_label = f"person_{person_id}"
        return person_id, person_label

def reset_person_ids() -> None:
    """Reset all person tracking maps"""
    global person_id_map, next_person_id, person_history
    with data_lock:
        person_id_map = {}
        next_person_id = 1
        person_history = defaultdict(lambda: {
            'positions': [],
            'scales': [],
            'speeds': [],
            'last_seen': 0,
            'labels_history': [],
            'keypoints_history': [],
            'state': 'standing',
            'state_streak': 0
        })

# ---------------------------
# Geometric helpers (NEW)
# ---------------------------
def _leg_length_from_keypoints(kp: np.ndarray) -> float:
    """Use average hip→ankle distance as body scale (leg length)."""
    try:
        left_hip, right_hip = kp[11], kp[12]
        left_ankle, right_ankle = kp[15], kp[16]
        l = np.linalg.norm(left_ankle - left_hip)
        r = np.linalg.norm(right_ankle - right_hip)
        leg_len = float((l + r) / 2.0)
        return max(leg_len, 1.0)  # avoid div by zero
    except Exception:
        return 1.0

def _stride_gait_cue(kp: np.ndarray) -> bool:
    """
    Simple gait cue: feet reasonably apart and at least one knee bent.
    This helps confirm 'walking' when speed is modest.
    """
    try:
        # keypoints
        left_knee, right_knee = kp[13], kp[14]
        left_ankle, right_ankle = kp[15], kp[16]
        left_hip, right_hip = kp[11], kp[12]

        # knee bend angles
        left_knee_angle = angle_between_points(left_hip, left_knee, left_ankle)
        right_knee_angle = angle_between_points(right_hip, right_knee, right_ankle)
        knee_bent = (left_knee_angle < 165.0) or (right_knee_angle < 165.0)

        # stride width normalized by leg length
        leg_len = _leg_length_from_keypoints(kp)
        feet_dist = np.linalg.norm(left_ankle - right_ankle) / leg_len

        return knee_bent and (feet_dist > 0.25)
    except Exception:
        return False

# ---------------------------
# Enhanced Pose Classification
# ---------------------------
def is_sitting(keypoints: np.ndarray) -> bool:
    """Check if person is sitting using knee angles and torso/leg ratio"""
    if keypoints is None or len(keypoints) < 17:
        return False

    kp = {i: keypoints[i] for i in range(17)}
    left_shoulder, right_shoulder = kp[5], kp[6]
    left_hip, right_hip = kp[11], kp[12]
    left_knee, right_knee = kp[13], kp[14]
    left_ankle, right_ankle = kp[15], kp[16]

    # Knee angles
    left_knee_angle = angle_between_points(left_hip, left_knee, left_ankle)
    right_knee_angle = angle_between_points(right_hip, right_knee, right_ankle)
    avg_knee_angle = (left_knee_angle + right_knee_angle) / 2.0

    # Torso/leg ratio (vertical geometry)
    hip_y = (left_hip[1] + right_hip[1]) / 2
    shoulder_y = (left_shoulder[1] + right_shoulder[1]) / 2
    ankle_y = (left_ankle[1] + right_ankle[1]) / 2

    torso_length = abs(shoulder_y - hip_y)
    leg_length = abs(hip_y - ankle_y)

    # Sitting if knees are bent or legs compressed
    # Slightly stricter on compression to reduce false positives when stepping
    return (avg_knee_angle < 140.0) or (leg_length < torso_length * 1.1)

def is_hands_up(keypoints: np.ndarray) -> bool:
    if keypoints is None or len(keypoints) < 17:
        return False
    kp = {i: keypoints[i] for i in range(17)}
    left_shoulder, right_shoulder = kp[5], kp[6]
    left_elbow, right_elbow = kp[7], kp[8]
    left_wrist, right_wrist = kp[9], kp[10]
    left_hand_up = (left_wrist[1] < left_shoulder[1] and left_elbow[1] < left_shoulder[1])
    right_hand_up = (right_wrist[1] < right_shoulder[1] and right_elbow[1] < right_shoulder[1])
    return left_hand_up and right_hand_up

def is_left_hand_up(keypoints: np.ndarray) -> bool:
    if keypoints is None or len(keypoints) < 17:
        return False
    kp = {i: keypoints[i] for i in range(17)}
    left_shoulder, left_elbow, left_wrist = kp[5], kp[7], kp[9]
    return (left_wrist[1] < left_shoulder[1] and left_elbow[1] < left_shoulder[1])

def is_right_hand_up(keypoints: np.ndarray) -> bool:
    if keypoints is None or len(keypoints) < 17:
        return False
    kp = {i: keypoints[i] for i in range(17)}
    right_shoulder, right_elbow, right_wrist = kp[6], kp[8], kp[10]
    return (right_wrist[1] < right_shoulder[1] and right_elbow[1] < right_shoulder[1])

def is_waving(keypoints: np.ndarray) -> bool:
    if keypoints is None or len(keypoints) < 17:
        return False
    kp = {i: keypoints[i] for i in range(17)}
    left_elbow, right_elbow = kp[7], kp[8]
    left_wrist, right_wrist = kp[9], kp[10]
    waving_left = (left_elbow[0] - left_wrist[0] > 50)
    waving_right = (right_wrist[0] - right_elbow[0] > 50)
    return waving_left or waving_right

# ---------------------------
# Motion helpers (NEW)
# ---------------------------
def _update_motion_history(track_id: int, hip_xy: Tuple[float, float], leg_len: float):
    """Append position/scale/speed (normalized) with trimming."""
    h = person_history[track_id]
    # push position and scale
    h['positions'].append(hip_xy)
    h['scales'].append(leg_len)
    # compute speed normalized by body scale
    if len(h['positions']) >= 2:
        (x2, y2) = h['positions'][-1]
        (x1, y1) = h['positions'][-2]
        pix_dist = float(np.hypot(x2 - x1, y2 - y1))
        scale = max(h['scales'][-2], 1.0)
        norm_speed = pix_dist / scale
        h['speeds'].append(norm_speed)
    else:
        h['speeds'].append(0.0)

    # trim histories
    for key in ('positions', 'scales', 'speeds', 'keypoints_history', 'labels_history'):
        if len(h[key]) > MAX_HISTORY_FRAMES:
            h[key].pop(0)

def _recent_speed_stats(track_id: int, window: int = 5) -> float:
    """Average normalized speed over recent frames."""
    h = person_history[track_id]
    recent = h['speeds'][-window:] if h['speeds'] else []
    if not recent:
        return 0.0
    return float(np.mean(recent))

def _decide_primary_state(track_id: int, keypoints: np.ndarray) -> str:
    """
    Mutually exclusive primary state with hysteresis.
    walking > sitting > standing
    """
    h = person_history[track_id]
    avg_speed = _recent_speed_stats(track_id, window=5)
    gait = _stride_gait_cue(keypoints)
    sitting_pose = is_sitting(keypoints)

    # Candidate state decision
    if avg_speed > WALK_SPEED_THR_HI:
        candidate = 'moving'
    elif avg_speed > WALK_SPEED_THR_LO and gait:
        candidate = 'moving'
    elif avg_speed < STILLNESS_THR and sitting_pose:
        candidate = 'sitting'
    elif avg_speed < STILLNESS_THR:
        candidate = 'standing'
    else:
        # moving a bit but not enough + no gait cue -> prefer standing
        candidate = 'standing'

    # Hysteresis: require N consecutive frames of candidate to switch
    current = h.get('state', 'standing')
    if candidate == current:
        h['state_streak'] = min(h.get('state_streak', 0) + 1, 1000)
        return current
    else:
        # increment streak towards candidate; switch when threshold met
        streak = h.get('state_streak', 0) + 1
        if streak >= STATE_HYSTERESIS_FRAMES:
            h['state'] = candidate
            h['state_streak'] = 0
            return candidate
        else:
            h['state_streak'] = streak
            return current

def classify_pose_labels(keypoints: np.ndarray, track_id: int, current_frame: int) -> List[str]:
    """Generate pose labels with exclusivity and robustness."""
    labels = []

    # Primary state (mutually exclusive)
    primary = _decide_primary_state(track_id, keypoints)
    labels.append(primary)

    # Hand/gesture labels (non-exclusive)
    if is_hands_up(keypoints):
        labels.append("hands_up")
    else:
        if is_left_hand_up(keypoints):
            labels.append("left_hand_up")
        if is_right_hand_up(keypoints):
            labels.append("right_hand_up")

    if is_waving(keypoints):
        labels.append("waving")

    return labels

# ---------------------------
# Socket Registration
# ---------------------------
def register_pose_sockets(socketio: SocketIO):
    """Register socket events with throttling for pose detection."""
    global frame_count

    @socketio.on("pose_frame")
    def on_pose_frame(data: Dict[str, Any]):
        global frame_count

        if not data or "image" not in data:
            emit("pose_detection", {"error": "no_image"})
            return

        _maybe_throttle()

        frame = _decode_base64_to_bgr(data.get("image", ""))
        if frame is None:
            emit("pose_detection", {"error": "decode_failed"})
            return

        try:
            # Get frame dimensions
            height, width = frame.shape[:2]

            # Run inference with tracking
            results = pose_model.track(
                source=frame,
                conf=CONF_THRES,
                imgsz=INFER_IMGSZ,
                device=device,
                verbose=False,
                tracker=TRACKER_CONFIG,
                persist=True
            )

            detections = []
            frame_count += 1

            for r in results:
                if r.boxes is None or r.keypoints is None:
                    continue

                boxes = r.boxes.xyxy.cpu().numpy()
                confidences = r.boxes.conf.cpu().numpy()
                track_ids = r.boxes.id.cpu().numpy().astype(int) if r.boxes.id is not None else []
                kps = r.keypoints.xy.cpu().numpy()  # (N, 17, 2)

                for i, (box, confidence, person_kps) in enumerate(zip(boxes, confidences, kps)):
                    track_id = track_ids[i] if i < len(track_ids) else -1

                    # Get persistent person ID
                    if track_id != -1:
                        person_id, person_label = get_persistent_person_id(track_id)

                        # --- Motion/scale update (NEW) ---
                        # Hip center as motion point
                        hip_x = float((person_kps[11][0] + person_kps[12][0]) / 2.0)
                        hip_y = float((person_kps[11][1] + person_kps[12][1]) / 2.0)
                        # Body scale from leg length
                        leg_len = _leg_length_from_keypoints(person_kps)

                        with data_lock:
                            _update_motion_history(track_id, (hip_x, hip_y), leg_len)
                            person_history[track_id]['last_seen'] = frame_count
                            person_history[track_id]['keypoints_history'].append(person_kps.tolist())
                    else:
                        person_id = -1
                        person_label = "unknown"

                    # Classify pose
                    if track_id != -1:
                        pose_labels = classify_pose_labels(person_kps, track_id, frame_count)
                        with data_lock:
                            person_history[track_id]['labels_history'].append(pose_labels)
                            if len(person_history[track_id]['labels_history']) > MAX_HISTORY_FRAMES:
                                person_history[track_id]['labels_history'].pop(0)
                    else:
                        pose_labels = ["unknown"]

                    detections.append({
                        "person_id": person_id,
                        "person_label": person_label,
                    # ensure ints are json-serializable
                        "track_id": int(track_id),
                        "bbox": box.tolist(),
                        "confidence": float(confidence),
                        "keypoints": person_kps.tolist(),
                        "pose_labels": pose_labels
                    })

            emit("pose_detection", {
                "detections": detections,
                "width": width,
                "height": height,
                "frame_count": frame_count
            })

        except Exception as e:
            emit("pose_detection", {"error": str(e)})

    @socketio.on("reset_person_ids")
    def on_reset_ids():
        """Reset all person tracking IDs and history"""
        reset_person_ids()
        emit("person_ids_reset", {"success": True, "message": "Person IDs reset successfully"})

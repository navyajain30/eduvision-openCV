"""
EduVision Detector Module — MediaPipe Tasks API (0.10.30+)
Provides ExamDetector (malpractice detection) and EngagementDetector (class engagement).
"""

import cv2
import numpy as np
import time
import collections
import os
import urllib.request

# ---------------------------------------------------------------------------
# MediaPipe Tasks API imports (works with mediapipe 0.10.30+)
# ---------------------------------------------------------------------------
from mediapipe.tasks import python as mp_tasks
from mediapipe.tasks.python import vision as mp_vision
from mediapipe.tasks.python.vision import RunningMode

# ---------------------------------------------------------------------------
# Auto-download task model files if missing
# ---------------------------------------------------------------------------
_MODELS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")
os.makedirs(_MODELS_DIR, exist_ok=True)

_TASK_MODELS = {
    "face_landmarker.task": (
        "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
        "face_landmarker/float16/1/face_landmarker.task"
    ),
    "hand_landmarker.task": (
        "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
        "hand_landmarker/float16/1/hand_landmarker.task"
    ),
}


def _ensure_task_model(filename: str) -> str:
    path = os.path.join(_MODELS_DIR, filename)
    if not os.path.exists(path):
        url = _TASK_MODELS[filename]
        print(f"INFO: Downloading {filename} from MediaPipe model hub…")
        urllib.request.urlretrieve(url, path)
        print(f"INFO: Saved {filename} → {path}")
    return path


# ---------------------------------------------------------------------------
# YOLO model loading helper
# ---------------------------------------------------------------------------
def _load_yolo():
    try:
        from ultralytics import YOLO
        model_path = os.path.join(_MODELS_DIR, "best.pt")
        if os.path.exists(model_path):
            model = YOLO(model_path)
            print("INFO: Loaded custom model models/best.pt")
        else:
            raise FileNotFoundError("best.pt not found")
    except FileNotFoundError:
        from ultralytics import YOLO
        model = YOLO("yolov8n.pt")
        print("WARNING: using pretrained yolov8n.pt (place models/best.pt for custom detection)")
    return model


# ---------------------------------------------------------------------------
# 3-D face model points for solvePnP (6 canonical landmarks)
# MediaPipe FaceLandmarker returns 478 landmarks; we use the same 6 indices.
# ---------------------------------------------------------------------------
_FACE_3D = np.array([
    [0.0,    0.0,    0.0   ],   # Nose tip          (1)
    [0.0,   -330.0, -65.0  ],   # Chin              (152)
    [-225.0,  170.0, -135.0],   # Left eye corner   (33)
    [225.0,   170.0, -135.0],   # Right eye corner  (263)
    [-150.0, -150.0, -125.0],   # Left mouth corner (61)
    [150.0,  -150.0, -125.0],   # Right mouth corner(291)
], dtype=np.float64)

_LANDMARK_IDS = [1, 152, 33, 263, 61, 291]

# EAR landmark indices (from FaceLandmarker 478-point model)
_LEFT_EYE  = [33, 160, 158, 133, 153, 144]
_RIGHT_EYE = [362, 385, 387, 263, 373, 380]


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------
def _get_head_yaw(landmarks, frame_shape: tuple) -> float:
    """Return head yaw angle in degrees using solvePnP."""
    h, w = frame_shape[:2]
    face_2d = []
    for idx in _LANDMARK_IDS:
        lm = landmarks[idx]
        face_2d.append([lm.x * w, lm.y * h])
    face_2d = np.array(face_2d, dtype=np.float64)

    focal = w
    cam_matrix = np.array(
        [[focal, 0, w / 2], [0, focal, h / 2], [0, 0, 1]], dtype=np.float64
    )
    dist = np.zeros((4, 1), dtype=np.float64)

    try:
        _, rot_vec, _ = cv2.solvePnP(
            _FACE_3D, face_2d, cam_matrix, dist, flags=cv2.SOLVEPNP_ITERATIVE
        )
        rot_mat, _ = cv2.Rodrigues(rot_vec)
        angles, _, _, _, _, _ = cv2.RQDecomp3x3(rot_mat)
        return float(angles[1])
    except Exception:
        return 0.0


def _compute_ear(eye_lms) -> float:
    """Eye Aspect Ratio: (|p2-p6| + |p3-p5|) / (2 * |p1-p4|)."""
    p1, p2, p3, p4, p5, p6 = [np.array([lm.x, lm.y]) for lm in eye_lms]
    ear = (np.linalg.norm(p2 - p6) + np.linalg.norm(p3 - p5)) / (
        2.0 * np.linalg.norm(p1 - p4) + 1e-6
    )
    return float(ear)


def _gaze_ratio(landmarks, frame_shape) -> float:
    """Compute iris horizontal offset ratio (0 = centre). Needs refine=True."""
    h, w = frame_shape[:2]
    # landmark 468 = left iris centre (only available with refine_landmarks=True)
    try:
        if len(landmarks) < 478:
            return 0.0
        outer = landmarks[33]
        inner = landmarks[133]
        iris  = landmarks[468]
        eye_width = abs(inner.x - outer.x) * w
        if eye_width < 1:
            return 0.0
        offset = (iris.x - (outer.x + inner.x) / 2) * w
        return abs(offset) / eye_width
    except Exception:
        return 0.0


# ---------------------------------------------------------------------------
# ExamDetector
# ---------------------------------------------------------------------------
class ExamDetector:
    """Detects phone, chit, head-turn and gaze deviation during exams."""

    def __init__(self):
        self.yolo = _load_yolo()

        face_model_path = _ensure_task_model("face_landmarker.task")
        hand_model_path = _ensure_task_model("hand_landmarker.task")

        face_opts = mp_vision.FaceLandmarkerOptions(
            base_options=mp_tasks.BaseOptions(model_asset_path=face_model_path),
            running_mode=RunningMode.IMAGE,
            num_faces=10,
            min_face_detection_confidence=0.5,
            min_face_presence_confidence=0.5,
            min_tracking_confidence=0.5,
            output_face_blendshapes=False,
            output_facial_transformation_matrixes=False,
        )
        self.face_landmarker = mp_vision.FaceLandmarker.create_from_options(face_opts)

        hand_opts = mp_vision.HandLandmarkerOptions(
            base_options=mp_tasks.BaseOptions(model_asset_path=hand_model_path),
            running_mode=RunningMode.IMAGE,
            num_hands=4,
            min_hand_detection_confidence=0.5,
            min_hand_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        self.hand_landmarker = mp_vision.HandLandmarker.create_from_options(hand_opts)

        self.gaze_timer: dict = {}
        self.head_timer: dict = {}

    # ------------------------------------------------------------------
    def process_frame(self, frame: np.ndarray, yolo_conf: float = 0.4):
        """Run detection on a single BGR frame. Returns (annotated_frame, events)."""
        if frame is None:
            return frame, []

        events = []
        h, w = frame.shape[:2]
        annotated = frame.copy()

        # ---- YOLO: phone / chit detection --------------------------------
        try:
            results = self.yolo(frame, verbose=False, conf=yolo_conf)[0]
            for box in results.boxes:
                cls_id   = int(box.cls[0])
                cls_name = results.names[cls_id].lower()
                conf     = float(box.conf[0])
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                cx = (x1 + x2) / 2 / w   # normalised frame position
                cy = (y1 + y2) / 2 / h

                if any(k in cls_name for k in ["phone", "cell", "mobile", "book", "chit", "paper"]):
                    is_phone = any(k in cls_name for k in ["phone", "cell", "mobile"])
                    color   = (0, 0, 255)
                    label   = f"Phone {conf:.0%}" if is_phone else f"Chit {conf:.0%}"
                    ev_type = "phone" if is_phone else "chit"
                    cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
                    cv2.putText(annotated, label, (x1, y1 - 8),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                    events.append({"type": ev_type, "confidence": conf,
                                   "seat": "unknown", "x": cx, "y": cy})
        except Exception:
            pass

        # ---- MediaPipe face landmarks ------------------------------------
        try:
            mp_img = mp_vision.Image(
                image_format=mp_vision.ImageFormat.SRGB,
                data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB),
            )
            fm_result = self.face_landmarker.detect(mp_img)

            now = time.time()
            for face_idx, face_lms in enumerate(fm_result.face_landmarks):
                seat_id = f"face_{face_idx}"

                # Head yaw
                try:
                    yaw = _get_head_yaw(face_lms, frame.shape)
                except Exception:
                    yaw = 0.0

                head_turned = abs(yaw) > 25

                if head_turned:
                    if seat_id not in self.head_timer:
                        self.head_timer[seat_id] = now
                    elif now - self.head_timer[seat_id] > 1.5:
                        events.append({
                            "type": "head_turn",
                            "confidence": min(abs(yaw) / 90, 1.0),
                            "seat": seat_id,
                            "x": face_lms[1].x,
                            "y": face_lms[1].y,
                        })
                        self.head_timer[seat_id] = now + 5
                else:
                    self.head_timer.pop(seat_id, None)

                # Gaze
                try:
                    ratio = _gaze_ratio(face_lms, frame.shape)
                except Exception:
                    ratio = 0.0

                if ratio > 0.15:
                    if seat_id not in self.gaze_timer:
                        self.gaze_timer[seat_id] = now
                    elif now - self.gaze_timer[seat_id] > 2.0:
                        events.append({
                            "type": "gaze_deviation",
                            "confidence": min(ratio / 0.4, 1.0),
                            "seat": seat_id,
                            "x": face_lms[1].x,
                            "y": face_lms[1].y,
                        })
                        self.gaze_timer[seat_id] = now + 5
                else:
                    self.gaze_timer.pop(seat_id, None)

                # Draw annotation dot
                nose = face_lms[1]
                nx, ny = int(nose.x * w), int(nose.y * h)
                color = (0, 0, 255) if head_turned else (0, 165, 255) if ratio > 0.15 else (0, 200, 0)
                cv2.circle(annotated, (nx, ny), 5, color, -1)
                if abs(yaw) > 25:
                    cv2.putText(annotated, f"Yaw:{yaw:.0f}deg", (nx + 10, ny),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 165, 255), 1)
        except Exception:
            pass

        # ---- MediaPipe hands: suspicious gestures ------------------------
        try:
            mp_img = mp_vision.Image(
                image_format=mp_vision.ImageFormat.SRGB,
                data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB),
            )
            hand_result = self.hand_landmarker.detect(mp_img)

            for hand_lms in hand_result.hand_landmarks:
                wrist = hand_lms[0]
                hx, hy = int(wrist.x * w), int(wrist.y * h)
                cv2.circle(annotated, (hx, hy), 8, (0, 255, 255), 2)
                if wrist.y > 0.6:
                    events.append({"type": "hand_gesture", "confidence": 0.65,
                                   "seat": "unknown", "x": wrist.x, "y": wrist.y})
        except Exception:
            pass

        return annotated, events


# ---------------------------------------------------------------------------
# EngagementDetector
# ---------------------------------------------------------------------------
class EngagementDetector:
    """Estimates per-student engagement state during class."""

    def __init__(self):
        self.yolo = _load_yolo()

        face_model_path = _ensure_task_model("face_landmarker.task")

        face_opts = mp_vision.FaceLandmarkerOptions(
            base_options=mp_tasks.BaseOptions(model_asset_path=face_model_path),
            running_mode=RunningMode.IMAGE,
            num_faces=10,
            min_face_detection_confidence=0.5,
            min_face_presence_confidence=0.5,
            min_tracking_confidence=0.5,
            output_face_blendshapes=False,
            output_facial_transformation_matrixes=False,
        )
        self.face_landmarker = mp_vision.FaceLandmarker.create_from_options(face_opts)

        self.ear_buffer: collections.deque = collections.deque(maxlen=10)
        self.attention_history: list = []

    # ------------------------------------------------------------------
    def get_attention_state(self, frame: np.ndarray):
        """Returns (annotated_frame, dominant_state, avg_score, student_states)."""
        if frame is None:
            return frame, "unknown", 50, []

        h, w = frame.shape[:2]
        annotated = frame.copy()
        student_states = []

        # ---- YOLO phone check -------------------------------------------
        phone_found = False
        try:
            results = self.yolo(frame, verbose=False, conf=0.4)[0]
            for box in results.boxes:
                cls_id   = int(box.cls[0])
                cls_name = results.names[cls_id].lower()
                if any(k in cls_name for k in ["phone", "cell", "mobile"]):
                    phone_found = True
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 0, 255), 2)
                    cv2.putText(annotated, "Phone", (x1, y1 - 8),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        except Exception:
            pass

        # ---- Face landmarks ---------------------------------------------
        try:
            mp_img = mp_vision.Image(
                image_format=mp_vision.ImageFormat.SRGB,
                data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB),
            )
            fm_result = self.face_landmarker.detect(mp_img)
        except Exception:
            return annotated, "unknown", 50, []

        overall_scores = []

        for face_idx, face_lms in enumerate(fm_result.face_landmarks):
            seat_label = f"R{face_idx + 1}"

            # EAR
            try:
                left_eye  = [face_lms[i] for i in _LEFT_EYE]
                right_eye = [face_lms[i] for i in _RIGHT_EYE]
                ear_l = _compute_ear(left_eye)
                ear_r = _compute_ear(right_eye)
                ear   = (ear_l + ear_r) / 2.0
                self.ear_buffer.append(ear)
                avg_ear = float(np.mean(self.ear_buffer))
            except Exception:
                avg_ear = 0.3

            # Head yaw
            try:
                yaw = _get_head_yaw(face_lms, frame.shape)
            except Exception:
                yaw = 0.0

            # State classification
            if phone_found:
                state = "on_phone"
                score = 10
                color = (0, 0, 255)
            elif avg_ear < 0.20:
                state = "drowsy"
                score = 20
                color = (0, 0, 255)
            elif abs(yaw) > 30:
                state = "distracted"
                score = 35
                color = (0, 165, 255)
            elif avg_ear < 0.25:
                state = "drifting"
                score = 50
                color = (0, 165, 255)
            else:
                state = "focused"
                score = int(70 + min(avg_ear * 100, 30))
                color = (0, 200, 0)

            overall_scores.append(score)

            # Draw face bounding box
            nose  = face_lms[1]
            chin  = face_lms[152]
            lc    = face_lms[234]
            rc    = face_lms[454]
            fx1 = max(0, int(lc.x * w) - 20)
            fy1 = max(0, int(nose.y * h) - 60)
            fx2 = min(w, int(rc.x * w) + 20)
            fy2 = min(h, int(chin.y * h) + 20)
            cv2.rectangle(annotated, (fx1, fy1), (fx2, fy2), color, 2)
            cv2.putText(annotated, f"{seat_label}:{state}", (fx1, fy1 - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

            student_states.append({
                "seat":  seat_label,
                "state": state,
                "score": score,
                "ear":   round(avg_ear, 3),
                "yaw":   round(yaw, 1),
            })

        avg_score = int(np.mean(overall_scores)) if overall_scores else 50
        dominant_state = "focused"
        if student_states:
            state_counts = collections.Counter(s["state"] for s in student_states)
            dominant_state = state_counts.most_common(1)[0][0]

        self.attention_history.append({"time": time.time(), "score": avg_score})
        if len(self.attention_history) > 200:
            self.attention_history = self.attention_history[-200:]

        return annotated, dominant_state, avg_score, student_states

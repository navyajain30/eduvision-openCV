"""
EduVision — Flask + Socket.IO application entry point.
Run with: python app.py

Architecture (3 threads):
  camera_thread     — owns VideoCapture, reads at 30fps, writes _frame_buffer (raw)
  detection_thread  — reads _frame_buffer, runs AI every 5th frame, writes _annotated_buffer
  _generate_stream  — reads _annotated_buffer (falls back to _frame_buffer), yields MJPEG
"""

import os
import time
import threading
import cv2
import numpy as np

from flask import Flask, render_template, Response, request, jsonify, send_from_directory
from flask_socketio import SocketIO, emit

from detector import ExamDetector, EngagementDetector
from alert_engine import AlertEngine
from report_generator import generate_report

# ---------------------------------------------------------------------------
# App setup
# ---------------------------------------------------------------------------
app = Flask(__name__)
app.config["SECRET_KEY"] = os.environ.get("SECRET_KEY", "eduvision-secret-2024")

socketio = SocketIO(app, cors_allowed_origins="*", async_mode="threading")

REPORTS_DIR = os.path.join(os.path.dirname(__file__), "reports")
os.makedirs(REPORTS_DIR, exist_ok=True)

# ---------------------------------------------------------------------------
# Global state
# ---------------------------------------------------------------------------
_lock = threading.Lock()

state = {
    "mode":       "exam",
    "running":    True,
    "alerts":     [],
    "engagement": [],
    "last_stats": {},
}

_exam_detector:  ExamDetector       = None
_class_detector: EngagementDetector = None
_alert_engine:   AlertEngine        = AlertEngine()

# ---------------------------------------------------------------------------
# Shared frame buffers (written by threads, read by stream generator)
# ---------------------------------------------------------------------------
_buf_lock         = threading.Lock()
_frame_buffer     = None   # latest RAW frame from camera_thread
_annotated_buffer = None   # latest ANNOTATED frame from detection_thread

# camera_thread waits for this before opening VideoCapture.
# MediaPipe/XNNPACK COM init conflicts with DSHOW if they run simultaneously.
_detectors_ready  = threading.Event()

_yolo_confidence  = 0.4          # controlled by the confidence slider
_seat_violations: dict = {}      # seat_id -> violation count  (e.g. {"B3": 2})
_seat_lock = threading.Lock()    # protects _seat_violations

# Seat grid: 5 rows (A-E) × 6 columns (1-6)
_ROWS, _COLS = 5, 6


def _pos_to_seat(x: float, y: float) -> str:
    """Map normalised (x, y) in [0,1] to seat label A1…E6."""
    col = min(int(x * _COLS), _COLS - 1)
    row = min(int(y * _ROWS), _ROWS - 1)
    return f"{chr(65 + row)}{col + 1}"


def _get_seat_map() -> list:
    """Return all 30 seats with their current violation counts."""
    with _seat_lock:
        return [
            {"id": f"{chr(65+r)}{c+1}",
             "violations": _seat_violations.get(f"{chr(65+r)}{c+1}", 0)}
            for r in range(_ROWS) for c in range(_COLS)
        ]


# ---------------------------------------------------------------------------
# Placeholder frame
# ---------------------------------------------------------------------------
def _make_placeholder() -> np.ndarray:
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    frame[:] = (26, 29, 39)
    cv2.putText(frame, "Camera not available",
                (130, 230), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (200, 200, 200), 2)
    cv2.putText(frame, "Connect a webcam and restart",
                (90, 270), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (120, 120, 120), 1)
    return frame


_PLACEHOLDER = None   # initialised lazily


# ---------------------------------------------------------------------------
# Thread 1 — Camera thread
# Owns VideoCapture exclusively. Reads frames at 30 fps.
# Never shares the cap object with any other thread.
# ---------------------------------------------------------------------------
def camera_thread():
    global _frame_buffer, _PLACEHOLDER

    _PLACEHOLDER = _make_placeholder()

    # Wait until MediaPipe/YOLO finish loading — their COM/DirectX init
    # conflicts with DSHOW if both run at the same time.
    print("INFO: Camera thread waiting for detectors to load...")
    _detectors_ready.wait()   # blocks until detection_thread sets this event
    print("INFO: Detectors ready signal received — opening camera...")

    # Open camera — try DSHOW index 0, then 1
    cap = None
    for idx in (0, 1):
        c = cv2.VideoCapture(idx, cv2.CAP_DSHOW)
        if c.isOpened():
            c.set(cv2.CAP_PROP_FRAME_WIDTH,  640)
            c.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            c.set(cv2.CAP_PROP_FPS,          30)
            cap = c
            print(f"INFO: Camera opened — index={idx}, backend=DSHOW")
            break
        c.release()

    if cap is None:
        print("WARNING: No camera found — will stream placeholder frames.")

    fail_streak = 0

    while True:
        if cap and cap.isOpened():
            ret, frame = cap.read()
            if ret and frame is not None:
                fail_streak = 0
                with _buf_lock:
                    _frame_buffer = frame   # write raw frame
            else:
                fail_streak += 1
                if fail_streak > 60:        # ~2 s at 30fps
                    print("WARNING: Too many read failures — reopening camera...")
                    cap.release()
                    cap = None
                    fail_streak = 0
                    for idx in (0, 1):
                        c = cv2.VideoCapture(idx, cv2.CAP_DSHOW)
                        if c.isOpened():
                            c.set(cv2.CAP_PROP_FRAME_WIDTH,  640)
                            c.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
                            c.set(cv2.CAP_PROP_FPS,          30)
                            cap = c
                            print(f"INFO: Camera reopened — index={idx}")
                            break
                        c.release()

        time.sleep(0.033)   # ~30 fps


# ---------------------------------------------------------------------------
# Thread 2 — Detection thread
# Reads raw frames, runs AI, writes annotated frames.
# ---------------------------------------------------------------------------
def detection_thread():
    global _annotated_buffer, _exam_detector, _class_detector

    print("INFO: Loading detectors…")
    try:
        _exam_detector  = ExamDetector()
        _class_detector = EngagementDetector()
        print("INFO: Detectors ready.")
    except Exception as exc:
        print(f"ERROR: Could not load detectors: {exc}")
    finally:
        # Always signal camera_thread to proceed, even if detectors failed
        _detectors_ready.set()
        print("INFO: Camera thread unblocked.")

    if _exam_detector is None and _class_detector is None:
        return  # nothing to detect, exit thread

    frame_count  = 0
    DETECT_EVERY = 5   # run heavy AI every 5th frame

    while True:
        with _lock:
            if not state["running"]:
                break
            current_mode = state["mode"]

        # Get latest raw frame
        with _buf_lock:
            raw = _frame_buffer

        if raw is None:
            time.sleep(0.05)
            continue

        frame_count += 1
        if frame_count % DETECT_EVERY != 0:
            # Still push raw frame so stream stays fresh
            with _buf_lock:
                _annotated_buffer = raw
            time.sleep(0.01)
            continue

        frame          = raw.copy()
        events         = []
        student_states = []
        attention_score = 50

        try:
            if current_mode == "exam" and _exam_detector:
                frame, events = _exam_detector.process_frame(frame, yolo_conf=_yolo_confidence)
            elif current_mode == "class" and _class_detector:
                frame, dom_state, attention_score, student_states = \
                    _class_detector.get_attention_state(frame)
        except Exception:
            pass   # non-fatal

        # Write annotated frame
        with _buf_lock:
            _annotated_buffer = frame

        # Log alerts
        for ev in events:
            try:
                # Map position to nearest seat on the 5×6 grid
                ex = ev.get("x", 0.5)
                ey = ev.get("y", 0.5)
                seat_id = _pos_to_seat(ex, ey)

                logged = _alert_engine.log_event(
                    seat_id, ev["type"], ev.get("confidence", 0.5)
                )
                # Increment seat violation counter
                with _seat_lock:
                    _seat_violations[seat_id] = _seat_violations.get(seat_id, 0) + 1
                    viol_count = _seat_violations[seat_id]

                with _lock:
                    state["alerts"].insert(0, logged)
                    state["alerts"] = state["alerts"][:100]
                socketio.emit("alert", logged)
                socketio.emit("seat_update", {"seat_id": seat_id, "violations": viol_count})
            except Exception:
                pass

        # Update engagement
        if current_mode == "class":
            elapsed_min = int((time.time() - _alert_engine._start_time) / 60)
            with _lock:
                state["engagement"].append({"minute": elapsed_min, "score": attention_score})
                state["engagement"] = state["engagement"][-200:]
                state["last_stats"]["student_states"]  = student_states
                state["last_stats"]["attention_score"] = attention_score


# ---------------------------------------------------------------------------
# MJPEG stream generator
# Reads ONLY from shared buffers — never touches the camera.
# ---------------------------------------------------------------------------
def _generate_stream():
    global _PLACEHOLDER
    while True:
        # Use annotated buffer if available, fall back to raw, then placeholder
        with _buf_lock:
            frame = _annotated_buffer if _annotated_buffer is not None else _frame_buffer

        if frame is None:
            if _PLACEHOLDER is None:
                _PLACEHOLDER = _make_placeholder()
            frame = _PLACEHOLDER

        ret, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
        if ret:
            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n\r\n" + buf.tobytes() + b"\r\n"
            )
        time.sleep(0.033)


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------
@app.route("/")
def index():
    return render_template("index.html")


@app.route("/video_feed")
def video_feed():
    return Response(
        _generate_stream(),
        mimetype="multipart/x-mixed-replace; boundary=frame",
    )


@app.route("/debug")
def debug():
    """Diagnostic endpoint — check if camera_thread is delivering frames."""
    import sys
    with _buf_lock:
        fb = _frame_buffer
        ab = _annotated_buffer
    return jsonify({
        "frame_buffer":     None if fb is None else list(fb.shape),
        "annotated_buffer": None if ab is None else list(ab.shape),
        "exam_detector":    _exam_detector is not None,
        "class_detector":   _class_detector is not None,
        "python":           sys.version,
    })


@app.route("/snapshot", methods=["POST"])
def snapshot():
    """Save the current annotated frame as PNG to sample_inputs/."""
    with _buf_lock:
        frame = _annotated_buffer if _annotated_buffer is not None else _frame_buffer
    if frame is None:
        return jsonify({"status": "error", "error": "No frame available"}), 400
    ts       = time.strftime("%Y%m%d_%H%M%S")
    filename = f"snapshot_{ts}.png"
    filepath = os.path.join(os.path.dirname(__file__), "sample_inputs", filename)
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    cv2.imwrite(filepath, frame)
    return jsonify({"status": "ok", "filename": filename})


@app.route("/set_confidence", methods=["POST"])
def set_confidence():
    """Update the YOLO confidence threshold in real time."""
    global _yolo_confidence
    data = request.get_json(silent=True) or {}
    conf = float(data.get("confidence", 0.4))
    conf = round(max(0.3, min(0.9, conf)), 2)
    _yolo_confidence = conf
    return jsonify({"status": "ok", "confidence": conf})


@app.route("/set_mode", methods=["POST"])
def set_mode():
    data = request.get_json(silent=True) or {}
    mode = data.get("mode", "exam")
    if mode not in ("exam", "class"):
        return jsonify({"error": "invalid mode"}), 400
    with _lock:
        state["mode"] = mode
    return jsonify({"status": "ok", "mode": mode})


@app.route("/log_event", methods=["POST"])
def log_event():
    data       = request.get_json(silent=True) or {}
    seat_id    = data.get("seat_id", "unknown")
    event_type = data.get("event_type", "unknown")
    confidence = float(data.get("confidence", 0.5))
    logged = _alert_engine.log_event(seat_id, event_type, confidence)
    with _lock:
        state["alerts"].insert(0, logged)
        state["alerts"] = state["alerts"][:100]
    socketio.emit("alert", logged)
    return jsonify({"status": "ok"})


@app.route("/generate_report", methods=["POST"])
def api_generate_report():
    with _lock:
        mode       = state["mode"]
        engagement = list(state["engagement"])
    try:
        filename = generate_report(mode, _alert_engine, engagement_data=engagement)
        return jsonify({"status": "ok", "path": filename})
    except Exception as exc:
        return jsonify({"status": "error", "error": str(exc)}), 500


@app.route("/download/<path:filename>")
def download_report(filename):
    return send_from_directory(REPORTS_DIR, filename, as_attachment=True)


@app.route("/get_stats")
def get_stats():
    summary = _alert_engine.get_summary()
    with _lock:
        mode      = state["mode"]
        alerts    = list(state["alerts"][:20])
        eng_hist  = list(state["engagement"][-50:])
        s_states  = state["last_stats"].get("student_states", [])
        att_score = state["last_stats"].get("attention_score", None)
    return jsonify({
        "mode":           mode,
        "summary":        summary,
        "alerts":         alerts,
        "engagement":     eng_hist,
        "student_states": s_states,
        "attention_score": att_score,
        "seat_map":       _get_seat_map(),
        "session_start":  _alert_engine._start_time,
        "yolo_confidence": _yolo_confidence,
    })


# ---------------------------------------------------------------------------
# Socket.IO events
# ---------------------------------------------------------------------------
@socketio.on("connect")
def on_connect():
    print(f"Client connected: {request.sid}")
    emit("connected", {"status": "ok"})


@socketio.on("disconnect")
def on_disconnect():
    print(f"Client disconnected: {request.sid}")


def stats_broadcast_loop():
    while True:
        socketio.sleep(2)
        try:
            summary = _alert_engine.get_summary()
            with _lock:
                mode      = state["mode"]
                alerts    = list(state["alerts"][:20])
                eng_hist  = list(state["engagement"][-50:])
                s_states  = state["last_stats"].get("student_states", [])
                att_score = state["last_stats"].get("attention_score", None)
            socketio.emit("stats", {
                "mode":           mode,
                "summary":        summary,
                "alerts":         alerts,
                "engagement":     eng_hist,
                "student_states": s_states,
                "attention_score": att_score,
                "seat_map":       _get_seat_map(),
                "session_start":  _alert_engine._start_time,
                "yolo_confidence": _yolo_confidence,
                "timestamp":      time.strftime("%H:%M:%S"),
            })
        except Exception:
            pass


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    # Thread 1: camera (opens and owns VideoCapture)
    t_cam = threading.Thread(target=camera_thread, daemon=True)
    t_cam.start()

    # Thread 2: detection (AI pipeline, reads from camera buffer)
    t_det = threading.Thread(target=detection_thread, daemon=True)
    t_det.start()

    # Socket.IO stats broadcast
    socketio.start_background_task(stats_broadcast_loop)

    print("=" * 60)
    print("  EduVision is running at http://127.0.0.1:5000")
    print("=" * 60)

    socketio.run(app, host="0.0.0.0", port=5000, debug=False,
                 use_reloader=False, allow_unsafe_werkzeug=True)

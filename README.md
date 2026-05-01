# EduVision — AI Classroom Monitoring System

**EduVision** is a dual-mode, real-time AI classroom monitoring application built with Python (Flask + Socket.IO) and OpenCV / MediaPipe / Ultralytics YOLO.

---

## Features

| Mode | What it does |
|---|---|
| **Exam Mode** | Detects phone use, chit possession, head turns, gaze deviation, and suspicious hand gestures. Logs violations and flags high-risk students. |
| **Class Mode** | Estimates per-student engagement via Eye Aspect Ratio (drowsiness), head-pose (distraction), and phone detection. Plots real-time attention graph. |

---

## Folder Structure

```
eduvision/
├── app.py                  ← Flask + Socket.IO server
├── detector.py             ← ExamDetector & EngagementDetector
├── alert_engine.py         ← Event logging & suspicion scoring
├── report_generator.py     ← PDF report generation (fpdf2)
├── requirements.txt
├── models/                 ← Drop your custom best.pt here
├── datasets/               ← Drop your dataset here
├── reports/                ← Auto-generated PDFs saved here
├── sample_inputs/          ← Sample images/videos (optional)
├── static/
│   ├── css/style.css
│   └── js/dashboard.js
└── templates/
    └── index.html
```

---

## Quick Start

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. (Optional) Add your custom YOLO model

Place `best.pt` inside the `models/` folder.  
If absent, EduVision automatically downloads and uses `yolov8n.pt`.

### 3. Run the server

```bash
python app.py
```

### 4. Open the dashboard

Navigate to **http://127.0.0.1:5000** in your browser.

---

## Usage

- **Toggle modes** using the EXAM MODE / CLASS MODE buttons at the top.
- **Live video** streams from your webcam with bounding-box overlays.
- **Alerts** appear in real time in the Alert log panel (exam mode).
- **Attention chart** updates every 2 seconds (class mode).
- Click **Generate Report** to create a timestamped PDF saved to `reports/`.

---

## What to Expect

| Scenario | Behaviour |
|---|---|
| Webcam connected | Live MJPEG stream with AI overlays |
| No webcam | Black placeholder frame — app does **not** crash |
| `models/best.pt` present | Custom YOLO model used for detection |
| `models/best.pt` absent | Pretrained `yolov8n.pt` downloaded automatically |

---

## Technology Stack

- **Backend**: Python 3.10+, Flask, Flask-SocketIO, eventlet
- **Vision**: OpenCV, MediaPipe (face mesh, hands), Ultralytics YOLO v8
- **Frontend**: Vanilla HTML/CSS/JS, Chart.js, Socket.IO client
- **Reports**: fpdf2

---

## Notes

- Detection runs on CPU by default. For GPU acceleration, install `torch` with CUDA and set `device='cuda'` in detector.py.
- The app is designed for local/LAN use; add authentication before deploying publicly.

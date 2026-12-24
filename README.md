# FallGuard AI — Real-Time Human Fall Detection & Emergency Alert System

A real-time, multi-person fall detection system combining **Tiny-YOLOv3** person detection, **AlphaPose (SPPE FastPose)** skeleton estimation, **Kalman-filter tracking**, and a **Two-Stream Spatial-Temporal Graph Convolutional Network (TSSTG / ST-GCN)** for action recognition — paired with GPU acceleration, a live **FastAPI web dashboard**, **mobile alerts**, and **ESP32 hardware alarms**.

<p align="center">
  <img src="Human-Falling-Detect-Tracks-master/sample1.gif" alt="Fall Detection Demo" width="480" />
</p>

---

## Key Features

- **Multi-Person Real-Time Tracking:** Supports live webcams, IP/RTSP streams, and uploaded video files with persistent track IDs.
- **7-Class Action Recognition:** Classifies *Standing*, *Walking*, *Sitting*, *Lying Down*, *Stand Up*, *Sit Down*, and *Fall Down*, plus a composite fall-risk score (`P(Fall Down) + 0.5 × P(Lying Down)`).
- **Temporal Fall Verification:** Reduces false alarms using a configurable confirmation window (`2.5 s` default), confidence threshold (`0.50` default), cooldown (`6.0 s`), and 4-frame recovery hysteresis.
- **GPU Acceleration:** Fused Conv+BatchNorm layers, FP16 inference, `channels_last` memory format, persistent GPU buffers, and CUDA Graphs (with automatic FP32/CPU fallback).
- **Live Web Dashboard:** FastAPI + WebSocket telemetry dashboard with skeleton/bounding-box overlays, live threshold tuning, auto-saved fall snapshots, and incident status management.
- **ESP32 Hardware Alarm:** Triggers a buzzer and LED via Wi-Fi HTTP (with local subnet auto-discovery and mDNS `esp32-alarm.local`) or USB serial, with PC-beep fallback.
- **Mobile Alerts:** Built-in QR-code-paired mobile alert page (`/phone`) and optional push notifications via `ntfy.sh`.

---

## System Architecture

```text
Video / Webcam / RTSP Stream
            │
            ▼
  1. Tiny-YOLOv3 (One-Class)       ──► Person bounding boxes (416×416, rotation-augmented)
            │
            ▼
  2. AlphaPose / SPPE FastPose     ──► 2D body keypoints via heatmaps + Pose NMS → 14 graph nodes
            │
            ▼
  3. Kalman Filter + IoU Tracker   ──► Persistent IDs + 30-frame rolling keypoint buffer per person
            │
            ▼
  4. Two-Stream ST-GCN (TSSTG)     ──► Positions (3×30×14) + Motion deltas (2×29×14) → 7 actions
            │
            ▼
  Fall Verification (2.5 s window) ──► Dashboard UI + Snapshot Log + ESP32 Alarm + Phone Alert
```

### Fall Detection Logic
1. When a confirmed track's predicted action is `Fall Down` with confidence ≥ `0.50`, a verification timer starts.
2. If the person remains in `Fall Down` or `Lying Down` for ≥ `2.5 s`, the fall is **confirmed**.
3. The track resets only after **4 consecutive frames** of non-fall/non-lying activity to avoid flickering alerts.
4. On confirmation (respecting the `6.0 s` cooldown), the system logs an incident, saves a snapshot, activates the ESP32 buzzer/LED, and pushes a mobile notification.

---

## Project Structure

```text
Human-Falling-Detect-Tracks-master/
├── Setup_GPU.bat                    # Automated venv + PyTorch CUDA setup (Windows)
├── Run_Dashboard.bat                # Launches the FastAPI web dashboard
├── Run_Webcam_CLI.bat               # Launches live webcam CLI mode
├── requirements.txt                 # Python dependencies
└── Human-Falling-Detect-Tracks-master/
    ├── dashboard_server.py          # FastAPI backend, WebSockets, fall logic & alerts
    ├── gpu_pipeline.py              # FP16 + Conv/BN-fused + CUDA Graph pipeline
    ├── DetectorLoader.py            # Tiny-YOLOv3 person detector wrapper
    ├── PoseEstimateLoader.py        # SPPE FastPose wrapper
    ├── ActionsEstLoader.py          # TSSTG action recognition wrapper
    ├── esp32_controller.py          # ESP32 Wi-Fi HTTP & USB serial controller
    ├── phone_alerts.py              # Pure-Python SVG QR generator & ntfy.sh notifier
    ├── main.py / App.py             # Standalone CLI / GUI runners
    ├── Detection/                   # Darknet Tiny-YOLOv3 model & NMS utilities
    ├── SPPE/                        # AlphaPose / FastPose backbone & pose utilities
    ├── Track/                       # Kalman filter, IoU matching & track buffer
    ├── Actionsrecognition/          # Two-Stream ST-GCN model, graph & training script
    ├── Data/                        # Dataset preparation scripts
    ├── Models/                      # Folder structure for pre-trained weights (.pth)
    ├── dashboard/                   # Web UI (desktop dashboard & mobile alert page)
    ├── ESP32_WiFi_Alarm/            # Arduino firmware (ESP32_WiFi_Alarm.ino)
    ├── snapshots/                   # Auto-saved fall snapshots (gitignored)
    └── uploads/                     # Uploaded dashboard videos (gitignored)
```

---

## Pre-Trained Models Setup

Model weight files (`.pth`) are excluded from this repository due to GitHub file size limits. Download them and place each file in the path shown below:

| Model | File Path | Download |
| :--- | :--- | :--- |
| **Tiny-YOLOv3 (one-class)** | `Human-Falling-Detect-Tracks-master/Models/yolo-tiny-onecls/best-model.pth` | [Download](https://drive.google.com/file/d/1obEbWBSm9bXeg10FriJ7R2cGLRsg-AfP/view?usp=sharing) |
| **Tiny-YOLOv3 config** | `Human-Falling-Detect-Tracks-master/Models/yolo-tiny-onecls/yolov3-tiny-onecls.cfg` | Included in repo ([mirror](https://drive.google.com/file/d/19sPzBZjAjuJQ3emRteHybm2SG25w9Wn5/view?usp=sharing)) |
| **SPPE FastPose (ResNet-50)** | `Human-Falling-Detect-Tracks-master/Models/sppe/fast_res50_256x192.pth` | [Download](https://drive.google.com/file/d/1IPfCDRwCmQDnQy94nT1V-_NVtTEi4VmU/view?usp=sharing) |
| **SPPE FastPose (ResNet-101)** | `Human-Falling-Detect-Tracks-master/Models/sppe/fast_res101_320x256.pth` | [Download](https://drive.google.com/file/d/1N2MgE1Esq6CKYA6FyZVKpPwHRyOCrzA0/view?usp=sharing) |
| **TSSTG Action Recognition** | `Human-Falling-Detect-Tracks-master/Models/TSSTG/tsstg-model.pth` | [Download](https://drive.google.com/file/d/1mQQ4JHe58ylKbBqTjuKzpwN2nwKOWJ9u/view?usp=sharing) |

---

## Quick Start (Windows)

### Prerequisites
- Python 3.10+ (with *Add Python to PATH* enabled)
- NVIDIA GPU + updated CUDA drivers (recommended; CPU fallback is supported)

### 1. Environment Setup
Run the automated setup script (creates `.venv`, installs PyTorch with CUDA 12.4, and installs dependencies):

```bat
Setup_GPU.bat
```

### 2. Run the Web Dashboard
```bat
Run_Dashboard.bat
```
Or run the standalone webcam CLI mode:
```bat
Run_Webcam_CLI.bat
```

You can also pass a custom video file or camera source directly:
```bat
cd Human-Falling-Detect-Tracks-master
..\.venv\Scripts\python.exe main.py <video_file_or_camera_source>
```

---

## ESP32 Hardware Alarm Setup (Optional)

**Wiring:**
- Passive Buzzer `(+)` → `GPIO 18 (D18)`, `(-)` → `GND`
- Red LED `(+)` → `220 Ω` resistor → `GPIO 19 (D19)`, `(-)` → `GND`

**Flashing Firmware:**
1. Open `Human-Falling-Detect-Tracks-master/ESP32_WiFi_Alarm/ESP32_WiFi_Alarm.ino` in Arduino IDE.
2. Replace `YOUR_WIFI_SSID` and `YOUR_WIFI_PASSWORD` with your local Wi-Fi credentials.
3. Upload to an **ESP32 Dev Module** and open the Serial Monitor (`115200` baud) to note the IP address (or use auto-scan / `esp32-alarm.local` from the dashboard).

---

## Datasets & Acknowledgements

- **Person Detection:** Rotation-augmented [COCO](https://cocodataset.org/) person dataset
- **Action Recognition:** [Le2i Fall Detection Dataset](http://le2i.cnrs.fr/Fall-detection-Dataset?lang=fr) (Coffee Room & Home)
- **Foundations:** Built upon [Human-Falling-Detect-Tracks](https://github.com/GajuuzZ/Human-Falling-Detect-Tracks), [AlphaPose](https://github.com/MVIG-SJTU/AlphaPose), and [ST-GCN](https://github.com/yysijie/st-gcn)

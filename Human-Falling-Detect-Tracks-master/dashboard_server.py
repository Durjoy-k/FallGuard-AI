import argparse
import asyncio
from collections import deque
import json
import os
import shutil
import subprocess
import sys
import threading
import time
import webbrowser
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if os.getcwd() != BASE_DIR:
    os.chdir(BASE_DIR)
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

# Prevent PyTorch OpenMP / Intel libiomp5md threads from busy-spinning all CPU cores
os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")
os.environ.setdefault("KMP_BLOCKTIME", "0")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import cv2
import numpy as np
import psutil
import torch

torch.set_num_threads(1)
try:
    torch.set_num_interop_threads(1)
except RuntimeError:
    pass
cv2.setNumThreads(2)
import uvicorn
from fastapi import FastAPI, File, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from CameraLoader import CamLoader, CamLoader_Q
from Track.Tracker import Detection, Tracker
from esp32_controller import ESP32Controller
from fn import COCO_PAIR
from gpu_pipeline import AcceleratedFallPipeline, deduplicate_tracker_boxes
from phone_alerts import PhoneNotifier, generate_qr_svg, get_lan_ips

DASHBOARD_DIR = os.path.join(BASE_DIR, "dashboard")
SNAPSHOT_DIR = os.path.join(BASE_DIR, "snapshots")
UPLOAD_DIR = os.path.join(BASE_DIR, "uploads")
os.makedirs(DASHBOARD_DIR, exist_ok=True)
os.makedirs(SNAPSHOT_DIR, exist_ok=True)
os.makedirs(UPLOAD_DIR, exist_ok=True)

# Semantic BGR colors matching the light-theme design system
COLOR_DETECTED_BGR = (83, 61, 36)     # #243D53 Muted slate blue
COLOR_NORMAL_BGR = (109, 133, 35)     # #23856D Active/Normal green
COLOR_WARNING_BGR = (31, 121, 183)    # #B7791F Warning amber
COLOR_EMERGENCY_BGR = (50, 50, 200)   # #C83232 Emergency red
COLOR_NEUTRAL_BGR = (133, 112, 102)   # #667085 Neutral gray
COLOR_YOLO_BGR = (165, 132, 95)       # Restrained slate outline for raw YOLO boxes


def kpt2bbox(kpt: np.ndarray, ex: int = 20) -> np.ndarray:
    return np.array((
        kpt[:, 0].min() - ex,
        kpt[:, 1].min() - ex,
        kpt[:, 0].max() + ex,
        kpt[:, 1].max() + ex,
    ))


def map_point_to_orig(
    x: float, y: float, ratio: float, left: int, top: int, orig_w: int, orig_h: int
) -> Tuple[int, int]:
    ox = int(round((x - left) / ratio))
    oy = int(round((y - top) / ratio))
    return max(0, min(orig_w - 1, ox)), max(0, min(orig_h - 1, oy))


def map_bbox_to_orig(
    bbox: np.ndarray, ratio: float, left: int, top: int, orig_w: int, orig_h: int
) -> Tuple[int, int, int, int]:
    x1, y1 = map_point_to_orig(float(bbox[0]), float(bbox[1]), ratio, left, top, orig_w, orig_h)
    x2, y2 = map_point_to_orig(float(bbox[2]), float(bbox[3]), ratio, left, top, orig_w, orig_h)
    return x1, y1, x2, y2


def draw_clean_bbox(
    frame: np.ndarray,
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    label: str,
    color: Tuple[int, int, int],
    thickness: int = 2,
) -> None:
    """Draw thin crisp bounding box and compact label without obstructing the feed."""
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness, cv2.LINE_AA)
    if not label:
        return
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = max(0.45, min(0.62, frame.shape[0] / 950.0))
    thick = 1
    (tw, th), _ = cv2.getTextSize(label, font, scale, thick)
    pad_x, pad_y = 7, 5
    box_h = th + pad_y * 2
    top = y1 - box_h if y1 - box_h >= 0 else y1
    bottom = top + box_h
    left = max(0, min(frame.shape[1] - tw - pad_x * 2 - 1, x1))
    right = min(frame.shape[1] - 1, left + tw + pad_x * 2)
    cv2.rectangle(frame, (left, top), (right, bottom), color, -1)
    cv2.putText(frame, label, (left + pad_x, bottom - pad_y), font, scale, (255, 255, 255), thick, cv2.LINE_AA)


def draw_clean_skeleton(
    frame: np.ndarray,
    pts_416: np.ndarray,
    ratio: float,
    left: int,
    top: int,
    accent_color: Tuple[int, int, int],
) -> None:
    """Draw skeleton joints and limbs mapped back to original frame dimensions."""
    orig_h, orig_w = frame.shape[:2]
    pts = np.concatenate((pts_416, np.expand_dims((pts_416[1, :] + pts_416[2, :]) / 2, 0)), axis=0)
    mapped: Dict[int, Tuple[int, int]] = {}

    joint_r = max(3, min(5, int(round(orig_h / 140.0))))
    line_w = max(2, min(4, int(round(orig_h / 180.0))))

    for idx in range(pts.shape[0]):
        if pts[idx, 2] <= 0.05:
            continue
        px, py = map_point_to_orig(float(pts[idx, 0]), float(pts[idx, 1]), ratio, left, top, orig_w, orig_h)
        mapped[idx] = (px, py)

    for sp, ep in COCO_PAIR:
        if sp in mapped and ep in mapped:
            cv2.line(frame, mapped[sp], mapped[ep], accent_color, line_w, cv2.LINE_AA)

    for pt in mapped.values():
        cv2.circle(frame, pt, joint_r, (255, 255, 255), -1, cv2.LINE_AA)
        cv2.circle(frame, pt, joint_r, accent_color, 1, cv2.LINE_AA)


class FallDashboardEngine:
    """Manages accelerated AI models, async capture/inference/encode pipeline, and ESP32 alerts."""

    def __init__(self) -> None:
        self.lock = threading.RLock()
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        self.models_ready = False
        self.models_loading = True
        self.models_error: Optional[str] = None
        self.pipeline: Optional[AcceleratedFallPipeline] = None
        self.tracker = Tracker(30, n_init=3)

        # Settings (tunable live from UI)
        self.settings: Dict[str, Any] = {
            "fall_confirm_seconds": 2.5,
            "fall_conf_thres": 0.50,
            "det_conf_thres": 0.55,
            "alert_hold_seconds": 4.0,
            "alarm_cooldown": 6.0,
            "show_bbox": True,
            "show_detected": False,
            "show_skeleton": True,
            "allow_pc_beep": True,
            "auto_snapshot": True,
            "loop": True,
            "speed": 1.0,
        }

        # Camera / playback state
        self.cam = None
        self.cam_is_file = False
        self.cam_fps = 25.0
        self.total_frames = 0
        self.source_type = "none"
        self.source_name = ""
        self.source_error: Optional[str] = None
        self.paused = False
        self.detection_enabled = False
        self.frame_width = 0
        self.frame_height = 0
        self.negotiated_camera: Dict[str, Any] = {}

        # Fall state & telemetry
        self.fall_alert_until = 0.0
        self.fall_status = "normal"
        self.verify_elapsed = 0.0
        self.confirmed_at: Optional[str] = None
        self.last_alarm_delivered: Optional[bool] = None
        self.manual_test_until = 0.0
        self.frame_count = 0
        self.fps = 0.0
        self.display_fps = 0.0
        self.camera_fps = 0.0
        self.latency_ms = 0.0
        self.tracks_telemetry: List[Dict[str, Any]] = []
        self.fall_risk_score: Optional[float] = None
        self.raw_detected_count = 0

        # Session analytics
        self.session_started_at = datetime.now().strftime("%H:%M:%S")
        self.session_falls = 0
        self.session_peak_tracks = 0

        # Async single-slot JPEG encoder handoff + MJPEG stream condition
        self._encode_cond = threading.Condition()
        self._pending_encode_frame: Optional[np.ndarray] = None
        self._pending_encode_seq = 0
        self.frame_cond = threading.Condition()
        self.latest_jpeg: Optional[bytes] = None
        self.latest_bgr: Optional[np.ndarray] = None
        self.frame_seq = 0

        # Incident snapshots
        self.incidents: List[Dict[str, Any]] = []
        self._last_snapshot_time = 0.0
        self._load_existing_snapshots()

        # ESP32 hardware controller (strictly unchanged)
        self.esp32 = ESP32Controller(preferred_port="COM6")
        self.esp32.connect()
        self.esp32.auto_discover_wifi()

        # Phone Link & Mobile Alert state
        self.server_port = 8000
        self.phone_notifier = PhoneNotifier()
        self._phone_ws_count = 0
        self._phone_poll_seen: Dict[str, float] = {}
        self._cached_lan_ips: List[str] = get_lan_ips()
        self._cached_lan_ips_ts = time.time()
        self._last_phone_alert_time = 0.0
        self.phone_alert: Dict[str, Any] = self._empty_phone_alert()

        self._stop_worker = False
        self._worker_thread = threading.Thread(target=self._processing_loop, daemon=True)
        self._encode_thread = threading.Thread(target=self._encode_loop, daemon=True)
        self._worker_thread.start()
        self._encode_thread.start()
        threading.Thread(target=self._load_models_async, daemon=True).start()

    def _load_existing_snapshots(self) -> None:
        try:
            files = sorted(
                [f for f in os.listdir(SNAPSHOT_DIR) if f.lower().endswith((".jpg", ".jpeg", ".png"))],
                reverse=True,
            )[:30]
            for idx, fname in enumerate(files):
                fpath = os.path.join(SNAPSHOT_DIR, fname)
                ts = datetime.fromtimestamp(os.path.getmtime(fpath)).strftime("%Y-%m-%d %H:%M:%S")
                is_manual = fname.startswith("manual_")
                self.incidents.append({
                    "id": f"hist-{idx}-{fname}",
                    "timestamp": ts,
                    "incident_type": "Manual Snapshot" if is_manual else "Fall Detected",
                    "track_id": None,
                    "confidence": None,
                    "alarm_delivered": None,
                    "image_url": f"/snapshots/{fname}",
                    "filename": fname,
                    "status": "acknowledged",
                })
        except Exception:
            pass

    def _load_models_async(self) -> None:
        try:
            pipe = AcceleratedFallPipeline(
                device=self.device,
                det_conf_thres=float(self.settings["det_conf_thres"]),
                use_accelerated=True,
            )
            with self.lock:
                self.pipeline = pipe
                self.models_ready = True
                self.models_loading = False
                self.models_error = None
        except Exception as exc:
            with self.lock:
                self.models_loading = False
                self.models_error = str(exc)

    def _empty_phone_alert(self) -> Dict[str, Any]:
        return {
            "id": "",
            "active": False,
            "is_test": False,
            "title": "Someone has fallen!",
            "message": "Someone has fallen! Immediate attention required.",
            "timestamp": None,
            "time_short": None,
            "track_id": None,
            "confidence": None,
            "snapshot_url": None,
        }

    def get_lan_urls(self, force_refresh: bool = False) -> Tuple[str, List[str]]:
        now = time.time()
        with self.lock:
            if force_refresh or (now - self._cached_lan_ips_ts > 5.0):
                self._cached_lan_ips = get_lan_ips()
                self._cached_lan_ips_ts = now
            ips = list(self._cached_lan_ips)
            port = self.server_port
        urls = [f"http://{ip}:{port}/phone" for ip in ips]
        return urls[0], urls

    def register_phone_ws(self) -> None:
        with self.lock:
            self._phone_ws_count += 1

    def unregister_phone_ws(self) -> None:
        with self.lock:
            self._phone_ws_count = max(0, self._phone_ws_count - 1)

    def touch_phone_poll(self, client_id: str) -> None:
        if not client_id:
            return
        with self.lock:
            self._phone_poll_seen[client_id] = time.time()

    def get_connected_phone_count(self) -> int:
        now = time.time()
        with self.lock:
            stale = [cid for cid, ts in self._phone_poll_seen.items() if now - ts > 4.0]
            for cid in stale:
                del self._phone_poll_seen[cid]
            return self._phone_ws_count + len(self._phone_poll_seen)

    def trigger_phone_alert(
        self,
        track_id: Optional[int] = None,
        confidence: Optional[float] = None,
        snapshot_url: Optional[str] = None,
        is_test: bool = False,
        cooldown: float = 6.0,
    ) -> Dict[str, Any]:
        now_dt = datetime.now()
        conf_pct = round(confidence * 100.0, 1) if confidence is not None else None
        msg = (
            "Test alert: Someone has fallen! Immediate attention required."
            if is_test
            else "Someone has fallen! Immediate attention required."
        )
        alert = {
            "id": f"alert-{int(time.time() * 1000)}",
            "active": True,
            "is_test": is_test,
            "title": "Someone has fallen!",
            "message": msg,
            "timestamp": now_dt.strftime("%Y-%m-%d %H:%M:%S"),
            "time_short": now_dt.strftime("%H:%M:%S"),
            "track_id": track_id,
            "confidence": conf_pct,
            "snapshot_url": snapshot_url,
        }
        with self.lock:
            self.phone_alert = alert
            self._last_phone_alert_time = time.time()

        push_msg = msg
        if conf_pct is not None:
            push_msg += f" (Confidence: {conf_pct:.0f}%)"
        self.phone_notifier.send_push_async(
            "FallGuard AI — Someone has fallen!",
            push_msg,
            cooldown=0.0 if is_test else cooldown,
        )
        return alert

    def reset_fall_state(self) -> None:
        with self.lock:
            self.fall_alert_until = 0.0
            self.fall_status = "normal"
            self.verify_elapsed = 0.0
            self.confirmed_at = None
            self.last_alarm_delivered = None
            self.manual_test_until = 0.0
            self.fall_risk_score = None
            self.raw_detected_count = 0
            self.phone_alert["active"] = False
            for track in self.tracker.tracks:
                track.fall_start_time = None
                track.alarm_triggered = False
                track.recovery_frames = 0

    def start_source(self, source: Any, label: Optional[str] = None, source_type: str = "webcam") -> None:
        self.stop_source(reset_error=True)
        time.sleep(0.08)

        is_file = isinstance(source, str) and os.path.isfile(source)
        src_name = label or (f"Webcam {source}" if isinstance(source, int) else os.path.basename(str(source)))

        try:
            if is_file:
                cam = CamLoader_Q(
                    source,
                    queue_size=64,
                    preprocess=None,
                    loop=bool(self.settings["loop"]),
                ).start()
                total_frames = int(cam.stream.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            else:
                cam_arg = int(source) if str(source).isdigit() else source
                cam = CamLoader(cam_arg, preprocess=None, target_fps=60).start()
                total_frames = 0

            raw_fps = float(getattr(cam, "fps", 25.0) or 25.0)
            if raw_fps <= 1.0 or raw_fps > 120.0:
                raw_fps = 25.0

            frame_size = getattr(cam, "frame_size", (0, 0))
            with self.lock:
                self.cam = cam
                self.cam_is_file = is_file
                self.cam_fps = raw_fps
                self.total_frames = max(0, total_frames)
                self.source_type = source_type
                self.source_name = src_name
                self.source_error = None
                self.paused = False
                self.frame_count = 0
                self.fps = 0.0
                self.display_fps = 0.0
                self.frame_width = int(frame_size[0] or 0)
                self.frame_height = int(frame_size[1] or 0)
                self.negotiated_camera = {
                    "width": self.frame_width,
                    "height": self.frame_height,
                    "fps": round(raw_fps, 1),
                    "fourcc": getattr(cam, "fourcc", ""),
                    "backend": getattr(cam, "backend_name", ""),
                }
                self.tracker = Tracker(30, n_init=3)
                self.tracks_telemetry = []
                self.reset_fall_state()
            self.esp32.reset_alarm()
        except Exception as exc:
            with self.lock:
                self.cam = None
                self.source_type = "none"
                self.source_name = ""
                self.source_error = str(exc)
            raise

    def stop_source(self, reset_error: bool = True) -> None:
        with self.lock:
            cam = self.cam
            self.cam = None
            self.cam_is_file = False
            self.total_frames = 0
            self.source_type = "none"
            self.source_name = ""
            self.paused = False
            self.frame_width = 0
            self.frame_height = 0
            self.negotiated_camera = {}
            self.camera_fps = 0.0
            self.display_fps = 0.0
            self.fps = 0.0
            self.tracks_telemetry = []
            if reset_error:
                self.source_error = None
            self.tracker = Tracker(30, n_init=3)
            self.reset_fall_state()
        if cam is not None:
            try:
                cam.stop()
            except Exception:
                pass
        if torch.cuda.is_available():
            try:
                torch.cuda.empty_cache()
            except Exception:
                pass
        self.esp32.reset_alarm()

    def update_settings(self, patch: Dict[str, Any]) -> Dict[str, Any]:
        with self.lock:
            for k, v in patch.items():
                if k in self.settings and v is not None:
                    self.settings[k] = v
            if self.pipeline is not None and "det_conf_thres" in patch:
                self.pipeline.set_det_conf_thres(float(self.settings["det_conf_thres"]))
            if self.cam is not None and hasattr(self.cam, "loop") and "loop" in patch:
                self.cam.loop = bool(self.settings["loop"])
            return dict(self.settings)

    def toggle_detection(self, enabled: Optional[bool] = None) -> bool:
        with self.lock:
            new_val = (not self.detection_enabled) if enabled is None else bool(enabled)
            self.detection_enabled = new_val
            self.tracker = Tracker(30, n_init=3)
            self.tracks_telemetry = []
            self.reset_fall_state()
        self.esp32.reset_alarm()
        return new_val

    def save_snapshot(
        self,
        track_id: Optional[int] = None,
        confidence: Optional[float] = None,
        manual: bool = False,
        alarm_delivered: Optional[bool] = None,
    ) -> Optional[Dict[str, Any]]:
        with self.lock:
            frame = None if self.latest_bgr is None else self.latest_bgr.copy()
        if frame is None:
            return None

        now = datetime.now()
        prefix = "manual" if manual else "fall"
        tid_part = f"_id{track_id}" if track_id is not None else ""
        fname = f"{prefix}_{now.strftime('%Y%m%d_%H%M%S_%f')[:19]}{tid_part}.jpg"
        fpath = os.path.join(SNAPSHOT_DIR, fname)
        cv2.imwrite(fpath, frame)

        entry = {
            "id": f"inc-{int(time.time() * 1000)}",
            "timestamp": now.strftime("%Y-%m-%d %H:%M:%S"),
            "incident_type": "Manual Snapshot" if manual else "Fall Detected",
            "track_id": track_id,
            "confidence": round(confidence * 100, 1) if confidence is not None else None,
            "alarm_delivered": alarm_delivered,
            "image_url": f"/snapshots/{fname}",
            "filename": fname,
            "status": "acknowledged" if manual else "new",
        }
        with self.lock:
            self.incidents.insert(0, entry)
            self.incidents = self.incidents[:50]
        return entry

    def _process_ai_frame(
        self,
        frame: np.ndarray,
        frame_ts: float,
        settings_snap: Dict[str, Any],
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Execute full AI pipeline OUTSIDE self.lock to eliminate lock contention."""
        t0 = time.perf_counter()
        assert self.pipeline is not None

        confirm_sec = float(settings_snap["fall_confirm_seconds"])
        fall_conf_thres = float(settings_snap["fall_conf_thres"])
        alert_hold = float(settings_snap["alert_hold_seconds"])
        cooldown = float(settings_snap["alarm_cooldown"])
        show_bbox = bool(settings_snap["show_bbox"])
        show_det = bool(settings_snap["show_detected"])
        show_skel = bool(settings_snap["show_skeleton"])
        allow_beep = bool(settings_snap["allow_pc_beep"])
        auto_snap = bool(settings_snap["auto_snapshot"])

        orig_h, orig_w = frame.shape[:2]

        # 1. GPU Upload + Letterbox + TinyYOLOv3
        raw_boxes_np, (ratio, pad_left, pad_top), cpu_rgb = self.pipeline.prepare_and_detect(frame)

        if show_det and raw_boxes_np is not None:
            for bb in raw_boxes_np[:, 0:4]:
                x1, y1, x2, y2 = map_bbox_to_orig(bb, ratio, pad_left, pad_top, orig_w, orig_h)
                cv2.rectangle(frame, (x1, y1), (x2, y2), COLOR_YOLO_BGR, 1, cv2.LINE_AA)

        # 2. Kalman predict + Safe Tracker Box Deduplication (eliminates 2x FastPose runs!)
        self.tracker.predict()
        merged_boxes_np = deduplicate_tracker_boxes(
            raw_boxes_np, self.tracker.tracks, iou_thres=0.50, inp_size=self.pipeline.inp_dets
        )

        # 3. GPU Pose Crop + FastPose + Pose NMS
        poses = self.pipeline.estimate_poses(merged_boxes_np, cpu_rgb)
        detections = [
            Detection(
                kpt2bbox(ps["keypoints"].numpy()),
                np.concatenate((ps["keypoints"].numpy(), ps["kp_score"].numpy()), axis=1),
                ps["kp_score"].mean().numpy(),
            )
            for ps in poses
            if ps["kp_score"].mean().item() > 0.35
        ]
        raw_det_cnt = len(detections) if detections else (0 if raw_boxes_np is None else len(raw_boxes_np))

        # 4. Tracker Update
        self.tracker.update(detections)

        # 5. Preserve TSSTG 30-frame (~25-30 Hz -> 1.0-1.2s) temporal sampling rate
        ready_tracks: List[Any] = []
        ready_seqs: List[np.ndarray] = []
        for track in self.tracker.tracks:
            if not track.is_confirmed():
                continue
            if not hasattr(track, "fall_start_time"):
                track.fall_start_time = None
                track.alarm_triggered = False
                track.recovery_frames = 0
            if not hasattr(track, "ts_keypoints_list"):
                track.ts_keypoints_list = deque(maxlen=30)
                track.last_action_ts = None

            if track.time_since_update == 0 and len(track.keypoints_list) > 0:
                if track.last_action_ts is None or (frame_ts - track.last_action_ts) >= 0.030:
                    track.ts_keypoints_list.append(track.keypoints_list[-1])
                    track.last_action_ts = frame_ts

            if len(track.ts_keypoints_list) == 30:
                ready_tracks.append(track)
                ready_seqs.append(np.array(track.ts_keypoints_list, dtype=np.float32))

        # 6. Batched / CUDA-Graphed TSSTG Action Recognition
        action_outputs = self.pipeline.predict_actions_batch(ready_seqs)
        action_by_tid = {int(tr.track_id): out for tr, out in zip(ready_tracks, action_outputs)}

        now = time.time()
        any_confirmed = False
        any_verifying = False
        max_verify_elapsed = 0.0
        confirmed_track_info = None
        new_tracks_info: List[Dict[str, Any]] = []
        max_fall_risk: Optional[float] = None
        has_recognized_activity = False

        for track in self.tracker.tracks:
            if not track.is_confirmed():
                continue

            track_id = int(track.track_id)
            bbox_416 = track.to_tlbr()
            kpt_len = len(track.ts_keypoints_list)
            action_name: Optional[str] = None
            conf: Optional[float] = None
            probs_dict: Optional[Dict[str, float]] = None

            if track_id in action_by_tid:
                has_recognized_activity = True
                out = action_by_tid[track_id]
                probs = out[0]
                conf = float(probs.max())
                action_name = self.pipeline.class_names[int(probs.argmax())]
                probs_dict = {
                    name: round(float(val) * 100.0, 1)
                    for name, val in zip(self.pipeline.class_names, probs)
                }

                risk = float(probs_dict.get("Fall Down", 0.0)) + 0.5 * float(probs_dict.get("Lying Down", 0.0))
                risk = min(100.0, risk)
                max_fall_risk = risk if max_fall_risk is None else max(max_fall_risk, risk)
                track.actions = out

                if action_name == "Fall Down" and conf >= fall_conf_thres:
                    track.recovery_frames = 0
                    if track.fall_start_time is None:
                        track.fall_start_time = now

                if track.fall_start_time is not None:
                    if action_name in ("Fall Down", "Lying Down"):
                        track.recovery_frames = 0
                        elapsed = now - track.fall_start_time
                        if elapsed >= confirm_sec:
                            track.alarm_triggered = True
                            any_confirmed = True
                            confirmed_track_info = (track_id, conf)
                        else:
                            any_verifying = True
                            max_verify_elapsed = max(max_verify_elapsed, elapsed)
                    else:
                        track.recovery_frames += 1
                        if track.recovery_frames >= 4:
                            track.fall_start_time = None
                            track.alarm_triggered = False
                            track.recovery_frames = 0
                        elif track.alarm_triggered:
                            any_confirmed = True
                            confirmed_track_info = (track_id, conf)
                        else:
                            any_verifying = True
                            max_verify_elapsed = max(max_verify_elapsed, now - track.fall_start_time)

            fall_elapsed = (now - track.fall_start_time) if track.fall_start_time is not None else 0.0
            new_tracks_info.append({
                "id": track_id,
                "action": action_name,
                "confidence": round(conf * 100.0, 1) if conf is not None else None,
                "probs": probs_dict,
                "buffer_frames": kpt_len,
                "buffer_total": 30,
                "fall_elapsed": round(fall_elapsed, 2),
                "alarm_triggered": bool(track.alarm_triggered),
            })

            if track.time_since_update == 0:
                if track.alarm_triggered:
                    sem_clr = COLOR_EMERGENCY_BGR
                    label_text = f"#{track_id} Fall Detected ({conf * 100:.0f}%)" if conf is not None else f"#{track_id} Fall Detected"
                elif track.fall_start_time is not None:
                    sem_clr = COLOR_WARNING_BGR
                    label_text = f"#{track_id} Possible Fall ({fall_elapsed:.1f}s)"
                elif action_name is not None and conf is not None:
                    sem_clr = COLOR_NORMAL_BGR
                    label_text = f"#{track_id} {action_name} ({conf * 100:.0f}%)"
                else:
                    sem_clr = COLOR_DETECTED_BGR
                    label_text = f"#{track_id} Awaiting Tracking ({kpt_len}/30)"

                if show_skel and len(track.keypoints_list) > 0:
                    draw_clean_skeleton(frame, track.keypoints_list[-1], ratio, pad_left, pad_top, sem_clr)

                if show_bbox:
                    x1, y1, x2, y2 = map_bbox_to_orig(bbox_416, ratio, pad_left, pad_top, orig_w, orig_h)
                    draw_clean_bbox(frame, x1, y1, x2, y2, label_text, sem_clr, thickness=2)

        if not new_tracks_info and detections:
            for det in detections:
                if show_skel:
                    draw_clean_skeleton(frame, det.keypoints, ratio, pad_left, pad_top, COLOR_DETECTED_BGR)
                if show_bbox:
                    x1, y1, x2, y2 = map_bbox_to_orig(det.tlbr, ratio, pad_left, pad_top, orig_w, orig_h)
                    draw_clean_bbox(frame, x1, y1, x2, y2, "Person Detected", COLOR_DETECTED_BGR, thickness=2)

        # Alarm state update
        should_trigger = False
        should_reset = False
        newly_confirmed = False
        with self.lock:
            if any_confirmed:
                if self.fall_status != "confirmed":
                    self.confirmed_at = datetime.now().strftime("%H:%M:%S")
                    self.session_falls += 1
                    newly_confirmed = True
                self.fall_alert_until = now + alert_hold
                self.fall_status = "confirmed"
                should_trigger = True
            elif now < self.fall_alert_until:
                self.fall_status = "confirmed"
            elif any_verifying:
                self.fall_status = "verifying"
                self.verify_elapsed = max_verify_elapsed
            else:
                if self.fall_status == "confirmed":
                    should_reset = True
                self.fall_status = "normal"
                self.verify_elapsed = 0.0
                self.confirmed_at = None

        if should_trigger:
            delivered = self.esp32.trigger_alarm(cooldown=cooldown, allow_pc_beep=allow_beep)
            with self.lock:
                if delivered or self.last_alarm_delivered is None:
                    self.last_alarm_delivered = bool(self.esp32.is_connected())
                alarm_flag = self.last_alarm_delivered
            snap_entry = None
            tid, tconf = confirmed_track_info if confirmed_track_info else (None, None)
            if auto_snap and (now - self._last_snapshot_time >= max(cooldown, 6.0)):
                self._last_snapshot_time = now
                with self.lock:
                    self.latest_bgr = frame.copy()
                snap_entry = self.save_snapshot(
                    track_id=tid,
                    confidence=tconf,
                    manual=False,
                    alarm_delivered=alarm_flag,
                )
            if newly_confirmed or (now - self._last_phone_alert_time >= max(cooldown, 6.0)):
                self.trigger_phone_alert(
                    track_id=tid,
                    confidence=tconf,
                    snapshot_url=snap_entry["image_url"] if snap_entry else None,
                    is_test=False,
                    cooldown=cooldown,
                )
        elif should_reset:
            with self.lock:
                self.last_alarm_delivered = None
                self.phone_alert["active"] = False
            self.esp32.reset_alarm()

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        return frame, {
            "tracks": new_tracks_info,
            "raw_detected_count": raw_det_cnt,
            "fall_risk_score": round(max_fall_risk, 1) if (has_recognized_activity and max_fall_risk is not None) else None,
            "latency_ms": latency_ms,
        }

    def _encode_loop(self) -> None:
        """Dedicated JPEG encoder thread overlapping encoding with next frame's GPU inference."""
        last_seq = -1
        last_enc_time = time.perf_counter()
        while not self._stop_worker:
            with self._encode_cond:
                while self._pending_encode_frame is None or self._pending_encode_seq == last_seq:
                    if self._stop_worker:
                        return
                    self._encode_cond.wait(timeout=0.2)
                frame = self._pending_encode_frame
                seq = self._pending_encode_seq
                last_seq = seq

            ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
            if ok:
                now = time.perf_counter()
                inst_disp_fps = 1.0 / max(0.001, now - last_enc_time)
                last_enc_time = now
                with self.frame_cond:
                    self.latest_jpeg = buf.tobytes()
                    self.frame_seq += 1
                    self.display_fps = inst_disp_fps if self.display_fps == 0.0 else (0.85 * self.display_fps + 0.15 * inst_disp_fps)
                    self.frame_cond.notify_all()

    def _processing_loop(self) -> None:
        last_frame_time = time.perf_counter()
        last_cam_seq = -1
        encode_seq = 0
        while not self._stop_worker:
            with self.lock:
                cam = self.cam
                paused = self.paused
                det_on = self.detection_enabled
                models_ok = self.models_ready
                is_file = self.cam_is_file
                cam_fps = self.cam_fps
                settings_snap = dict(self.settings)

            if cam is None or paused:
                time.sleep(0.02)
                continue

            if not cam.grabbed():
                if not cam.stopped:
                    time.sleep(0.005)
                    continue
                self.stop_source(reset_error=False)
                continue

            t_start = time.perf_counter()
            if hasattr(cam, "getitem_with_meta"):
                frame, frame_ts, cam_seq = cam.getitem_with_meta()
                if not is_file and cam_seq == last_cam_seq:
                    # Wait briefly for a genuinely new camera frame rather than duplicating
                    time.sleep(0.002)
                    continue
                last_cam_seq = cam_seq
            else:
                frame = cam.getitem()
                frame_ts = t_start

            if frame is None:
                time.sleep(0.005)
                continue

            orig_h, orig_w = frame.shape[:2]
            if max(orig_h, orig_w) > 1280:
                scale = 1280.0 / float(max(orig_h, orig_w))
                frame = cv2.resize(
                    frame,
                    (int(round(orig_w * scale)), int(round(orig_h * scale))),
                    interpolation=cv2.INTER_AREA,
                )
            elif not is_file:
                # CamLoader.getitem_with_meta already returns a safe copy
                pass
            else:
                frame = frame.copy()

            ai_res = None
            ai_err = None
            if det_on and models_ok:
                try:
                    frame, ai_res = self._process_ai_frame(frame, frame_ts, settings_snap)
                except Exception as exc:
                    ai_err = f"AI inference error: {exc}"
                    if torch.cuda.is_available():
                        try:
                            torch.cuda.empty_cache()
                        except Exception:
                            pass

            now = time.perf_counter()
            inst_fps = 1.0 / max(0.001, now - last_frame_time)
            last_frame_time = now
            cam_cap_fps = float(getattr(cam, "capture_fps", 0.0) or 0.0)

            with self.lock:
                self.frame_count += 1
                self.frame_height, self.frame_width = frame.shape[:2]
                self.latest_bgr = frame
                self.camera_fps = cam_cap_fps
                self.fps = inst_fps if self.fps == 0.0 else (0.85 * self.fps + 0.15 * inst_fps)
                if ai_res is not None:
                    self.tracks_telemetry = ai_res["tracks"]
                    self.raw_detected_count = ai_res["raw_detected_count"]
                    self.fall_risk_score = ai_res["fall_risk_score"]
                    self.latency_ms = ai_res["latency_ms"]
                    self.session_peak_tracks = max(self.session_peak_tracks, len(ai_res["tracks"]))
                else:
                    self.latency_ms = 0.0
                if ai_err is not None:
                    self.source_error = ai_err

            # Hand off to async JPEG encoder thread without blocking next inference frame
            encode_seq += 1
            with self._encode_cond:
                self._pending_encode_frame = frame
                self._pending_encode_seq = encode_seq
                self._encode_cond.notify()

            if is_file:
                speed = max(0.25, float(settings_snap["speed"]))
                target_dt = (1.0 / max(1.0, cam_fps)) / speed
                elapsed = time.perf_counter() - t_start
                if elapsed < target_dt:
                    time.sleep(target_dt - elapsed)

    def _compute_detection_phase(self, active_fall_status: str) -> str:
        if self.cam is None or not self.detection_enabled:
            return "monitoring_stopped"
        if active_fall_status == "confirmed":
            return "confirmed"
        if active_fall_status == "verifying":
            return "verifying"
        if self.tracks_telemetry:
            if any(t.get("action") is not None for t in self.tracks_telemetry):
                return "normal"
            return "awaiting_tracking"
        if self.raw_detected_count > 0:
            return "awaiting_tracking"
        return "no_tracks"

    def get_telemetry(self) -> Dict[str, Any]:
        cpu_pct = psutil.cpu_percent(interval=None)
        mem = psutil.virtual_memory()
        if torch.cuda.is_available() and self.device == "cuda":
            props = torch.cuda.get_device_properties(0)
            sys_info = {
                "device": "GPU",
                "gpu_name": torch.cuda.get_device_name(0),
                "vram_used_mb": round(torch.cuda.memory_allocated(0) / (1024 ** 2)),
                "vram_total_mb": round(props.total_memory / (1024 ** 2)),
                "cpu_pct": round(cpu_pct, 1),
                "ram_pct": round(mem.percent, 1),
                "ram_used_gb": round(mem.used / (1024 ** 3), 1),
            }
        else:
            sys_info = {
                "device": "CPU",
                "gpu_name": "CPU",
                "vram_used_mb": 0,
                "vram_total_mb": 0,
                "cpu_pct": round(cpu_pct, 1),
                "ram_pct": round(mem.percent, 1),
                "ram_used_gb": round(mem.used / (1024 ** 3), 1),
            }

        with self.lock:
            now = time.time()
            fall_status = self.fall_status if (self.detection_enabled and self.cam is not None) else "normal"
            if now < self.manual_test_until:
                fall_status = "confirmed"

            phase = self._compute_detection_phase(fall_status)

            esp_mode = "offline"
            if self.esp32.wifi_connected:
                esp_mode = "wifi"
            elif self.esp32.is_usb_connected():
                esp_mode = "usb"

            video_progress = None
            if self.cam_is_file and self.total_frames > 0:
                if self.settings.get("loop"):
                    cur = ((self.frame_count - 1) % self.total_frames) + 1 if self.frame_count > 0 else 0
                else:
                    cur = min(self.frame_count, self.total_frames)
                video_progress = {
                    "current_frame": cur,
                    "total_frames": self.total_frames,
                    "pct": round((cur / self.total_frames) * 100.0, 1),
                }

            return {
                "models_ready": self.models_ready,
                "models_loading": self.models_loading,
                "models_error": self.models_error,
                "pipeline_mode": self.pipeline.acceleration_label if self.pipeline else "Initializing",
                "stage_stats": dict(self.pipeline.stage_stats) if self.pipeline else {},
                "cam_active": self.cam is not None,
                "cam_is_file": self.cam_is_file,
                "source_type": self.source_type,
                "source_name": self.source_name,
                "source_error": self.source_error,
                "negotiated_camera": dict(self.negotiated_camera),
                "frame_width": self.frame_width,
                "frame_height": self.frame_height,
                "paused": self.paused,
                "detection_enabled": self.detection_enabled,
                "fps": round(self.fps, 1),
                "camera_fps": round(self.camera_fps, 1),
                "display_fps": round(self.display_fps, 1),
                "latency_ms": self.latency_ms if (self.detection_enabled and self.cam is not None) else None,
                "frame_count": self.frame_count,
                "video_progress": video_progress,
                "detection_phase": phase,
                "fall_status": fall_status,
                "verify_elapsed": round(self.verify_elapsed, 2),
                "verify_total": float(self.settings["fall_confirm_seconds"]),
                "confirmed_at": self.confirmed_at or (datetime.now().strftime("%H:%M:%S") if now < self.manual_test_until else None),
                "alarm_delivered": self.last_alarm_delivered,
                "fall_risk_score": self.fall_risk_score if (self.detection_enabled and self.cam is not None) else None,
                "raw_detected_count": self.raw_detected_count,
                "tracks": list(self.tracks_telemetry),
                "session": {
                    "started_at": self.session_started_at,
                    "falls_count": self.session_falls,
                    "peak_tracks": self.session_peak_tracks,
                },
                "system": sys_info,
                "esp32": {
                    "connected": self.esp32.is_connected(),
                    "mode": esp_mode,
                    "wifi_ip": self.esp32.wifi_ip,
                    "port_name": self.esp32.port_name,
                    "status_msg": self.esp32.status_msg,
                    "scanning": self.esp32.scanning,
                    "label": self.esp32.connection_label(),
                },
                "phone": {
                    "connected_count": self.get_connected_phone_count(),
                    "primary_url": self.get_lan_urls()[0],
                    "urls": self.get_lan_urls()[1],
                    "ntfy_topic": self.phone_notifier.ntfy_topic,
                    "alert": dict(self.phone_alert),
                },
                "settings": dict(self.settings),
                "incidents": list(self.incidents[:30]),
            }

    def shutdown(self) -> None:
        self._stop_worker = True
        with self._encode_cond:
            self._encode_cond.notify_all()
        self.stop_source()
        self.esp32.disconnect()


app = FastAPI(title="FallGuard AI — Emergency Monitoring System")
engine = FallDashboardEngine()

app.mount("/static", StaticFiles(directory=DASHBOARD_DIR), name="static")
app.mount("/snapshots", StaticFiles(directory=SNAPSHOT_DIR), name="snapshots")


class SourceRequest(BaseModel):
    source: Any = 0


class PlaybackRequest(BaseModel):
    paused: Optional[bool] = None
    speed: Optional[float] = None
    loop: Optional[bool] = None


class EspConnectRequest(BaseModel):
    ip: str = ""


class IncidentStatusRequest(BaseModel):
    status: str


class PhoneNtfyRequest(BaseModel):
    topic: str = ""


@app.get("/")
def serve_index():
    return FileResponse(os.path.join(DASHBOARD_DIR, "index.html"))


@app.get("/phone")
def serve_phone():
    return FileResponse(os.path.join(DASHBOARD_DIR, "phone.html"))


@app.get("/api/telemetry")
def api_telemetry(client: str = "desktop", cid: str = ""):
    if client == "phone" and cid:
        engine.touch_phone_poll(cid)
    return engine.get_telemetry()


@app.get("/video_feed")
def video_feed():
    def _mjpeg_gen():
        last_seq = -1
        while True:
            with engine.frame_cond:
                while engine.latest_jpeg is None or engine.frame_seq == last_seq:
                    if engine.cam is None:
                        break
                    engine.frame_cond.wait(timeout=0.5)
                    if engine.cam is None:
                        break
                jpeg = engine.latest_jpeg
                last_seq = engine.frame_seq

            if engine.cam is None or jpeg is None:
                time.sleep(0.05)
                continue

            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n\r\n" + jpeg + b"\r\n"
            )

    return StreamingResponse(
        _mjpeg_gen(),
        media_type="multipart/x-mixed-replace; boundary=frame",
    )


@app.websocket("/ws/telemetry")
async def telemetry_ws(ws: WebSocket):
    is_phone = ws.query_params.get("client") == "phone"
    await ws.accept()
    if is_phone:
        engine.register_phone_ws()
    try:
        while True:
            await ws.send_text(json.dumps(engine.get_telemetry()))
            await asyncio.sleep(0.12)
    except WebSocketDisconnect:
        pass
    except Exception:
        pass
    finally:
        if is_phone:
            engine.unregister_phone_ws()


@app.post("/api/camera/webcam")
def api_start_webcam(req: SourceRequest):
    try:
        idx = int(req.source)
        engine.start_source(idx, label=f"Webcam {idx}", source_type="webcam")
        return {"ok": True}
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/api/camera/sample")
def api_start_sample():
    sample_path = os.path.join(BASE_DIR, "sample1.gif")
    if not os.path.isfile(sample_path):
        raise HTTPException(status_code=404, detail="sample1.gif not found")
    try:
        engine.start_source(sample_path, label="Sample Demo (sample1.gif)", source_type="sample")
        return {"ok": True}
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/api/camera/url")
def api_start_url(req: SourceRequest):
    src = str(req.source).strip()
    if not src:
        raise HTTPException(status_code=400, detail="Source path or URL cannot be empty")
    try:
        is_file = os.path.isfile(src)
        stype = "file" if is_file else ("webcam" if src.isdigit() else "url")
        label = os.path.basename(src) if is_file else (f"Webcam {src}" if src.isdigit() else src)
        engine.start_source(src, label=label, source_type=stype)
        return {"ok": True}
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/api/camera/browse")
def api_browse_video():
    """Open native Windows file dialog so local user can select a video without uploading."""
    script = (
        "import tkinter as tk, tkinter.filedialog as fd; "
        "r = tk.Tk(); r.withdraw(); r.attributes('-topmost', True); "
        "p = fd.askopenfilename(title='Select Video File', "
        "filetypes=[('Video files', '*.mp4 *.avi *.mov *.mkv *.gif'), ('All files', '*.*')]); "
        "print(p or '')"
    )
    try:
        res = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, timeout=120)
        selected = res.stdout.strip()
        if not selected:
            return {"ok": False, "canceled": True}
        engine.start_source(selected, label=os.path.basename(selected), source_type="file")
        return {"ok": True, "path": selected}
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/api/camera/upload")
async def api_upload_video(file: UploadFile = File(...)):
    safe_name = os.path.basename(file.filename or "uploaded_video.mp4")
    dest = os.path.join(UPLOAD_DIR, safe_name)
    with open(dest, "wb") as out:
        shutil.copyfileobj(file.file, out)
    try:
        engine.start_source(dest, label=safe_name, source_type="file")
        return {"ok": True, "filename": safe_name}
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/api/camera/stop")
def api_stop_camera():
    engine.stop_source()
    return {"ok": True}


@app.post("/api/playback")
def api_playback(req: PlaybackRequest):
    with engine.lock:
        if req.paused is not None:
            engine.paused = bool(req.paused)
    patch: Dict[str, Any] = {}
    if req.speed is not None:
        patch["speed"] = float(req.speed)
    if req.loop is not None:
        patch["loop"] = bool(req.loop)
    if patch:
        engine.update_settings(patch)
    return {"ok": True}


@app.post("/api/detection/toggle")
def api_toggle_detection():
    enabled = engine.toggle_detection()
    return {"ok": True, "detection_enabled": enabled}


@app.post("/api/settings")
def api_update_settings(patch: Dict[str, Any]):
    updated = engine.update_settings(patch)
    return {"ok": True, "settings": updated}


@app.post("/api/snapshot")
def api_manual_snapshot():
    entry = engine.save_snapshot(manual=True)
    if not entry:
        raise HTTPException(status_code=400, detail="No active video frame to capture")
    return {"ok": True, "incident": entry}


@app.post("/api/incidents/{inc_id}/status")
def api_incident_status(inc_id: str, req: IncidentStatusRequest):
    with engine.lock:
        for inc in engine.incidents:
            if inc["id"] == inc_id:
                inc["status"] = req.status
                return {"ok": True}
    raise HTTPException(status_code=404, detail="Incident not found")


@app.delete("/api/incidents")
def api_clear_incidents():
    with engine.lock:
        engine.incidents = []
    return {"ok": True}


@app.post("/api/esp32/connect")
def api_esp32_connect(req: EspConnectRequest):
    ip = req.ip.strip()
    if ip:
        engine.esp32.connect_wifi(ip)
    else:
        if not engine.esp32.connect_usb():
            engine.esp32.auto_discover_wifi()
    return {"ok": True, "usb_connected": engine.esp32.is_usb_connected()}


@app.post("/api/esp32/scan")
def api_esp32_scan():
    if not engine.esp32.connect_usb():
        engine.esp32.auto_discover_wifi()
    return {"ok": True, "usb_connected": engine.esp32.is_usb_connected()}


@app.post("/api/esp32/test")
def api_esp32_test():
    if not engine.esp32.is_connected():
        raise HTTPException(status_code=400, detail="ESP32 hardware alarm is offline")
    with engine.lock:
        engine.manual_test_until = time.time() + 4.0
    sent = engine.esp32.trigger_alarm(cooldown=0.0, allow_pc_beep=False)
    return {"ok": True, "sent_to_esp32": sent}


@app.post("/api/esp32/reset")
def api_esp32_reset():
    engine.reset_fall_state()
    engine.esp32.reset_alarm()
    return {"ok": True}


@app.get("/api/phone/info")
def api_phone_info(url: Optional[str] = None):
    primary_url, urls = engine.get_lan_urls(force_refresh=True)
    target = (url or primary_url).strip()
    qr_svg = ""
    try:
        qr_svg = generate_qr_svg(target)
    except Exception:
        qr_svg = ""
    return {
        "primary_url": primary_url,
        "urls": urls,
        "port": engine.server_port,
        "connected_count": engine.get_connected_phone_count(),
        "ntfy_topic": engine.phone_notifier.ntfy_topic,
        "qr_svg": qr_svg,
    }


@app.get("/api/phone/qr")
def api_phone_qr(url: Optional[str] = None):
    primary_url, _ = engine.get_lan_urls()
    target = (url or primary_url).strip()
    try:
        svg = generate_qr_svg(target)
        return Response(content=svg, media_type="image/svg+xml")
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/api/phone/test")
def api_phone_test():
    with engine.lock:
        engine.manual_test_until = time.time() + 4.0
    alert = engine.trigger_phone_alert(is_test=True, cooldown=0.0)
    return {"ok": True, "alert": alert, "connected_count": engine.get_connected_phone_count()}


@app.post("/api/phone/acknowledge")
def api_phone_acknowledge():
    engine.reset_fall_state()
    engine.esp32.reset_alarm()
    return {"ok": True}


@app.post("/api/phone/ntfy")
def api_phone_ntfy(req: PhoneNtfyRequest):
    topic = engine.phone_notifier.set_topic(req.topic)
    return {"ok": True, "ntfy_topic": topic}


def open_dashboard_window(url: str) -> None:
    """Wait until server listens, then open Edge/Chrome in standalone app mode or fallback browser."""
    import urllib.request

    for _ in range(40):
        try:
            with urllib.request.urlopen(url, timeout=0.5):
                break
        except Exception:
            time.sleep(0.25)

    browser_candidates = [
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
    ]
    for exe in browser_candidates:
        if os.path.isfile(exe):
            try:
                subprocess.Popen([exe, f"--app={url}"])
                return
            except Exception:
                pass
    webbrowser.open(url)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="FallGuard AI Monitoring Server")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--open", action="store_true", help="Open dashboard window automatically")
    args = parser.parse_args()
    engine.server_port = args.port

    if args.open:
        threading.Thread(
            target=open_dashboard_window,
            args=(f"http://127.0.0.1:{args.port}",),
            daemon=True,
        ).start()

    primary_phone_url, _ = engine.get_lan_urls(force_refresh=True)
    print(f"FallGuard AI running at http://127.0.0.1:{args.port}", flush=True)
    print(f"Link Phone URL: {primary_phone_url}", flush=True)
    try:
        uvicorn.run(app, host=args.host, port=args.port, log_level="warning")
    except OSError as exc:
        import urllib.request
        already_up = False
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{args.port}/api/telemetry", timeout=1.0) as resp:
                if resp.status == 200:
                    already_up = True
        except Exception:
            pass
        if already_up:
            print(
                f"\n[INFO] FallGuard AI is already running on port {args.port}. "
                "Close the older Run_Dashboard window if you want to restart with updated code/config.",
                flush=True,
            )
            if args.open:
                open_dashboard_window(f"http://127.0.0.1:{args.port}")
        else:
            print(
                f"\n[ERROR] Port {args.port} is already in use ({exc}). "
                "Close the application using that port and try again.",
                flush=True,
            )
            raise SystemExit(1)
    finally:
        engine.shutdown()

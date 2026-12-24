import os
import sys

# Ensure working directory and sys.path always point to the project folder
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if os.getcwd() != BASE_DIR:
    os.chdir(BASE_DIR)
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

import cv2
import time
import torch
import psutil
import screeninfo
import numpy as np
import tkinter as tk
from tkinter import filedialog
import matplotlib.pyplot as plt
from PIL import Image, ImageTk

from esp32_controller import ESP32Controller

from Detection.Utils import ResizePadding
from CameraLoader import CamLoader, CamLoader_Q
from DetectorLoader import TinyYOLOv3_onecls

from PoseEstimateLoader import SPPE_FastPose
from fn import draw_single

from Track.Tracker import Detection, Tracker
from ActionsEstLoader import TSSTG

import matplotlib
matplotlib.use('TkAgg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk


def get_monitor_from_coord(x, y):  # multiple monitor dealing.
    monitors = screeninfo.get_monitors()
    for m in reversed(monitors):
        if m.x <= x <= m.width + m.x and m.y <= y <= m.height + m.y:
            return m
    return monitors[0]


class Models:
    def __init__(self):
        self.inp_dets = 416
        self.inp_pose = (256, 192)
        self.pose_backbone = 'resnet50'
        self.show_detected = True
        self.show_skeleton = True
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'

        # 2-stage fall confirmation settings
        self.fall_confirm_seconds = 2.5   # Must remain Fall Down / Lying Down for 2.5s
        self.fall_conf_thres = 0.50       # Minimum confidence to start fall timer
        self.alert_hold_seconds = 4.0     # Keep red UI banner visible at least 4s
        self.reset_fall_state()

        self.load_models()

    def reset_fall_state(self):
        self.fall_alert_until = 0.0
        self.fall_status = 'normal'       # 'normal' | 'verifying' | 'confirmed'
        self.verify_progress = (0.0, self.fall_confirm_seconds)
        self.should_trigger_alarm = False
        self.should_reset_alarm = False
        if hasattr(self, 'tracker') and self.tracker is not None:
            for track in self.tracker.tracks:
                track.fall_start_time = None
                track.alarm_triggered = False
                track.recovery_frames = 0

    def load_models(self):
        self.detect_model = TinyYOLOv3_onecls(self.inp_dets, device=self.device,
                                              conf_thres=0.55)  # Raised from 0.45 to cut false detections
        self.pose_model = SPPE_FastPose(self.pose_backbone, self.inp_pose[0], self.inp_pose[1],
                                        device=self.device)
        self.tracker = Tracker(30, n_init=3)
        self.action_model = TSSTG(device=self.device)

    def kpt2bbox(self, kpt, ex=20):
        return np.array((kpt[:, 0].min() - ex, kpt[:, 1].min() - ex,
                         kpt[:, 0].max() + ex, kpt[:, 1].max() + ex))

    def process_frame(self, frame):
        detected = self.detect_model.detect(frame, need_resize=False, expand_bb=10)

        self.tracker.predict()
        for track in self.tracker.tracks:
            det = torch.tensor([track.to_tlbr().tolist() + [1.0, 1.0, 0.0]], dtype=torch.float32)
            detected = torch.cat([detected, det], dim=0) if detected is not None else det

        detections = []
        if detected is not None:
            poses = self.pose_model.predict(frame, detected[:, 0:4], detected[:, 4])
            # Filter out low-confidence pose detections (non-person / object noise)
            # Only keep detections where average keypoint score > 0.35
            detections = [Detection(self.kpt2bbox(ps['keypoints'].numpy()),
                                    np.concatenate((ps['keypoints'].numpy(),
                                                    ps['kp_score'].numpy()), axis=1),
                                    ps['kp_score'].mean().numpy()) for ps in poses
                          if ps['kp_score'].mean().item() > 0.35]
            if self.show_detected:
                for bb in detected[:, 0:5]:
                    frame = cv2.rectangle(frame, (int(bb[0]), int(bb[1])), (int(bb[2]), int(bb[3])), (0, 0, 255), 1)

        self.tracker.update(detections)

        now = time.time()
        any_confirmed = False
        any_verifying = False
        max_verify_elapsed = 0.0

        for i, track in enumerate(self.tracker.tracks):
            if not track.is_confirmed():
                continue
            if not hasattr(track, 'fall_start_time'):
                track.fall_start_time = None
                track.alarm_triggered = False
                track.recovery_frames = 0

            track_id = track.track_id
            bbox = track.to_tlbr().astype(int)
            center = track.get_center().astype(int)

            action = 'pending..'
            clr = (0, 255, 0)
            if len(track.keypoints_list) == 30:
                pts = np.array(track.keypoints_list, dtype=np.float32)
                out = self.action_model.predict(pts, frame.shape[:2])
                conf = float(out[0].max())
                action_name = self.action_model.class_names[out[0].argmax()]
                action = '{}: {:.2f}%'.format(action_name, conf * 100)
                if action_name == 'Fall Down':
                    clr = (0, 0, 255)      # Red in BGR
                elif action_name == 'Lying Down':
                    clr = (0, 165, 255)    # Orange in BGR

                track.actions = out

                # 2-Stage Fall Confirmation:
                # Stage 1: Fall Down detected -> start verification timer
                # Stage 2: Remains Fall Down or Lying Down for fall_confirm_seconds -> Alert!
                if action_name == 'Fall Down' and conf >= self.fall_conf_thres:
                    track.recovery_frames = 0
                    if track.fall_start_time is None:
                        track.fall_start_time = now

                if track.fall_start_time is not None:
                    if action_name in ('Fall Down', 'Lying Down'):
                        track.recovery_frames = 0
                        elapsed = now - track.fall_start_time
                        if elapsed >= self.fall_confirm_seconds:
                            track.alarm_triggered = True
                            any_confirmed = True
                        else:
                            any_verifying = True
                            max_verify_elapsed = max(max_verify_elapsed, elapsed)
                    else:
                        track.recovery_frames += 1
                        if track.recovery_frames >= 4:
                            # Person recovered (Standing / Walking / Sitting upright) -> cancel
                            track.fall_start_time = None
                            track.alarm_triggered = False
                            track.recovery_frames = 0
                        elif track.alarm_triggered:
                            any_confirmed = True
                        else:
                            any_verifying = True
                            max_verify_elapsed = max(max_verify_elapsed, now - track.fall_start_time)

            if track.time_since_update == 0:
                if self.show_skeleton:
                    frame = draw_single(frame, track.keypoints_list[-1])

                if track.alarm_triggered:
                    box_clr = (0, 0, 255)
                    box_thick = 3
                    label_text = f"FALL DETECTED! ({action})"
                    clr = (0, 0, 255)
                elif track.fall_start_time is not None:
                    box_clr = (0, 165, 255)
                    box_thick = 2
                    elapsed = now - track.fall_start_time
                    label_text = f"FALL? {elapsed:.1f}s ({action})"
                    clr = (0, 165, 255)
                else:
                    box_clr = (0, 255, 0)
                    box_thick = 1
                    label_text = action

                frame = cv2.rectangle(frame, (bbox[0], bbox[1]), (bbox[2], bbox[3]), box_clr, box_thick)
                frame = cv2.putText(frame, str(track_id), (center[0], center[1]), cv2.FONT_HERSHEY_DUPLEX,
                                    0.4, (255, 0, 0), 2)
                frame = cv2.putText(frame, label_text, (bbox[0] + 5, bbox[1] + 15), cv2.FONT_HERSHEY_COMPLEX,
                                    0.42, clr, 1)

        self.should_reset_alarm = False
        if any_confirmed:
            self.fall_alert_until = now + self.alert_hold_seconds
            self.fall_status = 'confirmed'
            self.should_trigger_alarm = True
        elif now < self.fall_alert_until:
            self.fall_status = 'confirmed'
            self.should_trigger_alarm = False
        elif any_verifying:
            self.fall_status = 'verifying'
            self.verify_progress = (max_verify_elapsed, self.fall_confirm_seconds)
            self.should_trigger_alarm = False
        else:
            if self.fall_status == 'confirmed':
                self.should_reset_alarm = True
            self.fall_status = 'normal'
            self.should_trigger_alarm = False

        return frame


class main:
    def __init__(self, master: tk.Tk):
        self.master = master
        self.master.title('Human Falling Detection - Control Dashboard')
        self.master.protocol('WM_DELETE_WINDOW', self._on_closing)
        self.main_screen = get_monitor_from_coord(master.winfo_x(), master.winfo_y())

        self.width = max(900, int(self.main_screen.width * 0.85))
        self.height = max(600, int(self.main_screen.height * 0.82))
        self.master.geometry(f'{self.width}x{self.height}')

        # State flags (init before UI widgets that reference them)
        self.video_loop = True   # Loop video files by default

        # Top Control Panel
        self.ctrl_frame = tk.Frame(master, padx=10, pady=8, bg='#e8ecef', relief=tk.RAISED, bd=1)
        self.ctrl_frame.grid(row=0, column=0, columnspan=2, sticky=tk.EW)

        # 1. Camera Control Group (Side-by-Side as requested)
        self.btn_cam = tk.Button(self.ctrl_frame, text="📹 Start Camera", command=self.select_webcam,
                                 font=('Segoe UI', 9, 'bold'), bg='#28a745', fg='white', padx=8, pady=3)
        self.btn_cam.pack(side=tk.LEFT, padx=3)

        self.btn_stop = tk.Button(self.ctrl_frame, text="⏹️ Turn Off Camera", command=self.stop_cam,
                                  font=('Segoe UI', 9, 'bold'), bg='#dc3545', fg='white', padx=8, pady=3)
        self.btn_stop.pack(side=tk.LEFT, padx=3)

        # Visual separator
        tk.Label(self.ctrl_frame, text="|", font=('Segoe UI', 11), fg='#adb5bd', bg='#e8ecef').pack(side=tk.LEFT, padx=5)

        # 2. File & Sample Controls
        self.btn_open = tk.Button(self.ctrl_frame, text="📁 Open Video", command=self.select_video_file,
                                  font=('Segoe UI', 9), bg='#007acc', fg='white', padx=7, pady=3)
        self.btn_open.pack(side=tk.LEFT, padx=3)

        self.btn_sample = tk.Button(self.ctrl_frame, text="🔄 Sample GIF", command=self.load_sample,
                                    font=('Segoe UI', 9), bg='#6c757d', fg='white', padx=6, pady=3)
        self.btn_sample.pack(side=tk.LEFT, padx=3)

        # Loop toggle — only meaningful for video files
        self.video_loop = True  # Default: loop ON
        self.btn_loop = tk.Button(self.ctrl_frame, text="🔁 Loop: ON", command=self.toggle_loop,
                                  font=('Segoe UI', 9), bg='#20c997', fg='white', padx=6, pady=3)
        self.btn_loop.pack(side=tk.LEFT, padx=3)

        # Visual separator
        tk.Label(self.ctrl_frame, text="|", font=('Segoe UI', 11), fg='#adb5bd', bg='#e8ecef').pack(side=tk.LEFT, padx=5)

        # 3. AI Detection & Chart Toggle
        self.btn_detect = tk.Button(self.ctrl_frame, text="⚡ Enable Fall Detection", command=self.toggle_detection,
                                    font=('Segoe UI', 9, 'bold'), bg='#fd7e14', fg='white', padx=8, pady=3)
        self.btn_detect.pack(side=tk.LEFT, padx=3)

        self.btn_chart = tk.Button(self.ctrl_frame, text="📊 Toggle Chart", command=self.toggle_chart,
                                   font=('Segoe UI', 9), bg='#495057', fg='white', padx=6, pady=3)
        self.btn_chart.pack(side=tk.LEFT, padx=3)

        # Top Status Indicator
        self.status_lbl = tk.Label(self.ctrl_frame, text="Camera Off | Click 'Start Camera' to view feed",
                                   font=('Segoe UI', 10, 'bold'), bg='#e8ecef', fg='#212529')
        self.status_lbl.pack(side=tk.RIGHT, padx=12)

        # Video Canvas (Full width by default for clean camera feed only)
        self.show_chart = False
        canvas_w = self.width
        canvas_h = self.height - 75
        self.canvas = tk.Canvas(master, width=canvas_w, height=canvas_h, bg='#1e1e1e')
        self.canvas.grid(row=1, column=0, columnspan=2, padx=5, pady=5, sticky=tk.NSEW)

        # Actions Chart Panel (hidden by default)
        self.fig = plt.Figure(figsize=(4.5, 6), dpi=90)
        self.ax = self.fig.add_subplot(111)
        self.fig_canvas = FigureCanvasTkAgg(self.fig, self.master)

        # Bottom Hardware, ESP32 & Pressure Monitor Bar
        self.bottom_bar = tk.Frame(master, bg='#1a1d20', padx=12, pady=5)
        self.bottom_bar.grid(row=2, column=0, columnspan=2, sticky=tk.EW)

        self.fps_lbl = tk.Label(self.bottom_bar, text="FPS: 0.0 | Frame: 0",
                                font=('Consolas', 9), bg='#1a1d20', fg='#17a2b8')
        self.fps_lbl.pack(side=tk.LEFT, padx=5)

        # ESP32 Hardware Controls in Bottom Bar (Wi-Fi IP + USB Fallback)
        self.esp_frame = tk.Frame(self.bottom_bar, bg='#1a1d20')
        self.esp_frame.pack(side=tk.LEFT, padx=12)

        tk.Label(self.esp_frame, text="ESP32 IP:", font=('Consolas', 8),
                 bg='#1a1d20', fg='#adb5bd').pack(side=tk.LEFT, padx=(0, 3))

        self.esp_ip_var = tk.StringVar()
        self.esp_ip_entry = tk.Entry(self.esp_frame, textvariable=self.esp_ip_var, width=15,
                                     font=('Consolas', 9), bg='#2b3035', fg='white',
                                     insertbackground='white', relief=tk.FLAT)
        self.esp_ip_entry.pack(side=tk.LEFT, padx=2, ipady=1)
        self.esp_ip_entry.bind('<Return>', lambda e: self.reconnect_esp32())

        self.btn_esp = tk.Button(self.esp_frame, text="📡 Connect Wi-Fi", command=self.reconnect_esp32,
                                 font=('Segoe UI', 8, 'bold'), bg='#495057', fg='white', padx=6, pady=1)
        self.btn_esp.pack(side=tk.LEFT, padx=3)

        self.btn_scan_esp = tk.Button(self.esp_frame, text="🔍 Auto Find", command=self.auto_find_esp32,
                                      font=('Segoe UI', 8), bg='#007acc', fg='white', padx=6, pady=1)
        self.btn_scan_esp.pack(side=tk.LEFT, padx=2)

        self.btn_test_alarm = tk.Button(self.esp_frame, text="🔔 Test Alarm", command=self.test_alarm,
                                        font=('Segoe UI', 8), bg='#fd7e14', fg='white', padx=6, pady=1)
        self.btn_test_alarm.pack(side=tk.LEFT, padx=3)

        self.btn_reset_alarm = tk.Button(self.esp_frame, text="🔇 Reset Alert", command=self.reset_alarm,
                                         font=('Segoe UI', 8), bg='#6c757d', fg='white', padx=6, pady=1)
        self.btn_reset_alarm.pack(side=tk.LEFT, padx=3)

        self.hw_lbl = tk.Label(self.bottom_bar, text="ENGINE: Initializing | CPU Load: --% | RAM: --%",
                               font=('Consolas', 9), bg='#1a1d20', fg='#adb5bd')
        self.hw_lbl.pack(side=tk.RIGHT, padx=5)

        master.grid_rowconfigure(1, weight=1)
        master.grid_columnconfigure(0, weight=1)
        master.grid_columnconfigure(1, weight=0)

        # Draw responsive UI immediately before loading heavy weights
        self.fps_time = time.time()
        self.frame_count = 0
        self.cam = None
        self.detection_enabled = False
        self.models = None
        self.manual_test_until = 0.0
        self.esp32 = ESP32Controller(preferred_port='COM6')
        if self.esp32.wifi_ip:
            self.esp_ip_var.set(self.esp32.wifi_ip)
        self.esp32.connect()
        # Also auto-discover ESP32 in background if not connected on startup
        self.auto_find_esp32()
        self.update_esp_button()

        self.master.update_idletasks()
        self.draw_standby_screen("Loading AI Models (TinyYOLO, AlphaPose, TSSTG)...\nPlease wait a moment")
        self.master.update()

        # Load Models safely
        try:
            self.resize_fn = ResizePadding(416, 416)
            self.models = Models()
            self.status_lbl.config(text=f"Device: {self.models.device.upper()} | Ready")
            self.draw_standby_screen("Dashboard Ready\n\nClick 'Start Camera' or 'Open Video' to view feed")
        except Exception as e:
            self.status_lbl.config(text=f"Error loading models: {e}")
            self.draw_standby_screen(f"Error loading models:\n\n{e}")

        self.delay = 15
        self.update()

    def toggle_chart(self):
        self.show_chart = not self.show_chart
        if self.show_chart:
            self.canvas.grid(row=1, column=0, columnspan=1, padx=5, pady=5, sticky=tk.NSEW)
            self.fig_canvas.get_tk_widget().grid(row=1, column=1, padx=5, pady=5, sticky=tk.NSEW)
            self.master.grid_columnconfigure(0, weight=3)
            self.master.grid_columnconfigure(1, weight=2)
            self.actions_graph()
        else:
            self.fig_canvas.get_tk_widget().grid_remove()
            self.canvas.grid(row=1, column=0, columnspan=2, padx=5, pady=5, sticky=tk.NSEW)
            self.master.grid_columnconfigure(0, weight=1)
            self.master.grid_columnconfigure(1, weight=0)

    def toggle_loop(self):
        self.video_loop = not self.video_loop
        if self.video_loop:
            self.btn_loop.config(text="🔁 Loop: ON", bg='#20c997')
        else:
            self.btn_loop.config(text="➡️ Loop: OFF", bg='#6c757d')
        # Apply immediately if a video is currently playing
        if self.cam and hasattr(self.cam, 'loop'):
            self.cam.loop = self.video_loop

    def update_esp_button(self):
        if self.esp32.wifi_connected:
            self.btn_esp.config(text=f"🟢 Wi-Fi: {self.esp32.wifi_ip}", bg='#28a745', fg='white')
        elif self.esp32.is_usb_connected():
            self.btn_esp.config(text=f"🟢 USB: {self.esp32.port_name}", bg='#28a745', fg='white')
        else:
            self.btn_esp.config(text=f"📡 {self.esp32.status_msg}", bg='#495057', fg='white')

    def reconnect_esp32(self):
        ip = self.esp_ip_var.get().strip()
        if ip:
            self.esp32.connect_wifi(ip, on_done=lambda ok: self.master.after(0, self.update_esp_button))
        else:
            self.auto_find_esp32()
        self.update_esp_button()

    def auto_find_esp32(self):
        def _on_found(ip):
            def _ui_update():
                if ip:
                    self.esp_ip_var.set(ip)
                self.update_esp_button()
            self.master.after(0, _ui_update)

        self.esp32.auto_discover_wifi(on_done=_on_found)
        self.update_esp_button()

    def test_alarm(self):
        ip = self.esp_ip_var.get().strip()
        if ip and not self.esp32.wifi_connected:
            self.esp32.wifi_ip = ip
            self.esp32.wifi_connected = True  # Attempt Wi-Fi send immediately
        sent = self.esp32.trigger_alarm(cooldown=0.0, allow_pc_beep=True)
        self.manual_test_until = time.time() + 4.0
        self.update_esp_button()
        if sent:
            self.status_lbl.config(text=f"🚨 TEST ALARM SENT TO ESP32 ({self.esp32.connection_label()})",
                                   bg='#dc3545', fg='white')
        else:
            self.status_lbl.config(text="🚨 TEST ALARM (PC Sim - ESP32 Offline)",
                                   bg='#dc3545', fg='white')

    def reset_alarm(self):
        self.manual_test_until = 0.0
        if self.models:
            self.models.reset_fall_state()
        self.esp32.reset_alarm()
        self.update_esp_button()
        self.status_lbl.config(bg='#e8ecef', fg='#212529')
        if self.cam:
            mode = "🟢 AI Detection: RUNNING" if self.detection_enabled else "🟡 Camera Preview Only (AI OFF)"
            self.status_lbl.config(text=mode)
        else:
            self.status_lbl.config(text="Alert Reset | Standby")

    def toggle_detection(self):
        self.detection_enabled = not self.detection_enabled
        if self.models:
            self.models.reset_fall_state()
        self.esp32.reset_alarm()
        self.status_lbl.config(bg='#e8ecef', fg='#212529')
        if self.detection_enabled:
            self.btn_detect.config(text="⏸️ Pause Detection", bg='#17a2b8', fg='white')
            if self.cam:
                self.models.tracker = Tracker(30, n_init=3)
                self.status_lbl.config(text="Feed: Active | AI Fall Detection: RUNNING")
        else:
            self.btn_detect.config(text="⚡ Enable Fall Detection", bg='#fd7e14', fg='white')
            if self.cam:
                self.status_lbl.config(text="Feed: Active | Showing Camera Feed Only (AI Paused)")
                if self.show_chart:
                    self.actions_graph()

    def draw_standby_screen(self, msg="Standby"):
        self.canvas.delete("all")
        w = max(100, self.canvas.winfo_width())
        h = max(100, self.canvas.winfo_height())
        if w <= 100:
            w = self.width
            h = self.height - 60
        self.canvas.create_rectangle(0, 0, w, h, fill="#1e1e1e")
        self.canvas.create_text(w // 2, h // 2, text=msg, fill="#cccccc",
                                font=('Segoe UI', 13, 'bold'), justify=tk.CENTER)

    def select_video_file(self):
        file_path = filedialog.askopenfilename(
            title="Select Video File",
            filetypes=[("Video files", "*.mp4 *.avi *.mov *.mkv *.gif"), ("All files", "*.*")]
        )
        if file_path:
            self.load_cam(file_path)

    def select_webcam(self):
        self.load_cam(0)

    def load_sample(self):
        if os.path.exists('sample1.gif'):
            self.load_cam('sample1.gif')

    def stop_cam(self):
        if self.cam:
            self.cam.stop()
            self.cam = None
        self.models.tracker = Tracker(30, n_init=3)
        self.models.reset_fall_state()
        self.esp32.reset_alarm()
        self.draw_standby_screen("Camera Off\n\nClick 'Start Camera' or 'Open Video' to display feed")
        self.status_lbl.config(text="Camera Off | Standby", bg='#e8ecef', fg='#212529')
        if self.show_chart:
            self.actions_graph()

    def preproc(self, image):
        # Downscale and pad to 416x416 for lightweight CPU performance
        image = self.resize_fn(image)
        return image

    def _letterbox_display(self, frame, target_w, target_h):
        """Resize frame to fit canvas while preserving aspect ratio (letterbox with black bars)."""
        h, w = frame.shape[:2]
        scale = min(target_w / w, target_h / h)
        new_w = int(w * scale)
        new_h = int(h * scale)
        resized = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        # Create black canvas and paste centered
        canvas = np.zeros((target_h, target_w, 3), dtype=np.uint8)
        x_off = (target_w - new_w) // 2
        y_off = (target_h - new_h) // 2
        canvas[y_off:y_off + new_h, x_off:x_off + new_w] = resized
        return canvas

    def load_cam(self, source):
        if self.cam:
            self.cam.stop()
            time.sleep(0.1)

        self.models.tracker = Tracker(30, n_init=3)
        self.models.reset_fall_state()
        self.esp32.reset_alarm()
        source_name = f"Webcam ({source})" if isinstance(source, int) else os.path.basename(str(source))
        detect_status = "AI Detection: RUNNING" if self.detection_enabled else "Camera Feed Only (AI OFF)"
        self.status_lbl.config(text=f"{source_name} | {detect_status}", bg='#e8ecef', fg='#212529')

        try:
            if type(source) is str and os.path.isfile(source):
                self.cam = CamLoader_Q(source, queue_size=128,
                                       preprocess=self.preproc,
                                       loop=self.video_loop).start()
            else:
                self.cam = CamLoader(int(source) if str(source).isdigit() else source,
                                     preprocess=self.preproc).start()
        except Exception as e:
            self.status_lbl.config(text=f"Error connecting camera: {e}")
            self.cam = None

    def actions_graph(self):
        if not self.show_chart:
            return
        self.ax.clear()
        y_labels = self.models.action_model.class_names
        y_pos = np.arange(len(y_labels))

        actions = np.zeros(len(y_labels))
        if self.detection_enabled and len(self.models.tracker.tracks) > 0 and hasattr(self.models.tracker.tracks[0], 'actions'):
            actions = self.models.tracker.tracks[0].actions[0]

        colors = ['#28a745'] * len(y_labels)
        if 'Fall Down' in y_labels:
            colors[y_labels.index('Fall Down')] = '#dc3545'
        if 'Lying Down' in y_labels:
            colors[y_labels.index('Lying Down')] = '#fd7e14'

        self.ax.barh(y_pos, actions * 100, color=colors, height=0.6)
        self.ax.set_xlim(0, 100)
        self.ax.set_yticks(y_pos)
        self.ax.set_yticklabels(y_labels, fontsize=9)
        self.ax.set_xlabel('Confidence (%)', fontsize=9)
        self.ax.set_title('Action Probabilities', fontsize=11, fontweight='bold')
        self.fig.tight_layout()
        self.fig_canvas.draw()

    def get_system_load_str(self):
        try:
            cpu_pct = psutil.cpu_percent(interval=None)
            mem = psutil.virtual_memory()
            ram_pct = mem.percent
            ram_used_gb = mem.used / (1024 ** 3)

            if torch.cuda.is_available() and self.models and self.models.device == 'cuda':
                gpu_name = torch.cuda.get_device_name(0)
                vram_alloc = torch.cuda.memory_allocated(0) / (1024 ** 2)
                vram_total = torch.cuda.get_device_properties(0).total_memory / (1024 ** 2)
                return f"ENGINE: GPU ({gpu_name}) | VRAM: {vram_alloc:.0f}MB / {vram_total:.0f}MB | CPU: {cpu_pct:.0f}% | RAM: {ram_pct:.0f}%"
            else:
                return f"ENGINE: CPU | CPU Load: {cpu_pct:.1f}% | RAM: {ram_used_gb:.1f}GB ({ram_pct:.0f}%)"
        except Exception:
            return "ENGINE: CPU | Monitoring..."

    def update(self):
        if self.cam is not None and self.cam.grabbed():
            self.frame_count += 1
            frame = self.cam.getitem()

            # Run AI detection only if enabled by user (frame is BGR at this point)
            if self.detection_enabled:
                frame = self.models.process_frame(frame)
            else:
                # Add small non-intrusive status tag on feed
                cv2.putText(frame, "PREVIEW ONLY (Click 'Enable Fall Detection' to start AI)",
                            (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 200, 0), 1, cv2.LINE_AA)

            # Convert BGR -> RGB for Tkinter display
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            w = max(10, self.canvas.winfo_width())
            h = max(10, self.canvas.winfo_height())
            # Letterbox: preserve aspect ratio, pad with black bars instead of stretching
            frame = self._letterbox_display(frame, w, h)

            # Handle 2-Stage Fall Alert Trigger & Crisp UI Overlay (RGB space)
            now = time.time()
            fall_status = self.models.fall_status if (self.detection_enabled and self.models) else 'normal'
            if now < self.manual_test_until:
                fall_status = 'confirmed'

            if self.detection_enabled and self.models:
                if self.models.should_trigger_alarm:
                    self.esp32.trigger_alarm(cooldown=6.0, allow_pc_beep=True)
                    self.update_esp_button()
                elif self.models.should_reset_alarm:
                    self.esp32.reset_alarm()

            if fall_status == 'confirmed':
                # Bold red border + prominent top red alert banner on canvas
                cv2.rectangle(frame, (0, 0), (w - 1, h - 1), (220, 38, 38), 8)
                cv2.rectangle(frame, (0, 0), (w, 48), (200, 20, 20), -1)
                esp_tag = f"ESP32 {self.esp32.connection_label()} BUZZING!" if self.esp32.is_connected() else "PC ALERT (ESP32 OFFLINE)"
                banner_txt = f"FALL DETECTED! ALERT TRIGGERED  |  {esp_tag}"
                cv2.putText(frame, banner_txt, (18, 32), cv2.FONT_HERSHEY_SIMPLEX,
                            0.72, (255, 255, 255), 2, cv2.LINE_AA)
            elif fall_status == 'verifying':
                elapsed, total = self.models.verify_progress
                cv2.rectangle(frame, (0, 0), (w - 1, h - 1), (245, 158, 11), 4)
                cv2.rectangle(frame, (0, 0), (w, 40), (217, 119, 6), -1)
                banner_txt = f"WARNING: POSSIBLE FALL - VERIFYING ({elapsed:.1f}s / {total:.1f}s)"
                cv2.putText(frame, banner_txt, (18, 27), cv2.FONT_HERSHEY_SIMPLEX,
                            0.65, (255, 255, 255), 2, cv2.LINE_AA)

            self.photo = ImageTk.PhotoImage(image=Image.fromarray(frame))
            self.canvas.create_image(0, 0, image=self.photo, anchor=tk.NW)

            # Update FPS, Alert Status Banner, and Chart
            fps = 1.0 / max(0.001, (now - self.fps_time))
            self.fps_time = now

            if fall_status == 'confirmed':
                self.status_lbl.config(text="🚨 FALL DETECTED! ALERT SENT", bg='#dc3545', fg='white')
            elif fall_status == 'verifying':
                elapsed, total = self.models.verify_progress
                self.status_lbl.config(text=f"⚠️ FALL SUSPECTED ({elapsed:.1f}s / {total:.1f}s)",
                                       bg='#fd7e14', fg='white')
            elif self.frame_count % 3 == 0:
                mode = "🟢 AI Detection: RUNNING" if self.detection_enabled else "🟡 Camera Preview Only (AI OFF)"
                self.status_lbl.config(text=mode, bg='#e8ecef', fg='#212529')

            if self.frame_count % 3 == 0:
                if self.show_chart:
                    self.actions_graph()
                self.fps_lbl.config(text=f"FPS: {fps:.1f} | Frame: {self.frame_count}")
                self.hw_lbl.config(text=self.get_system_load_str())
                self.update_esp_button()
        elif self.cam is not None and not self.cam.grabbed():
            # Video ended and loop is OFF — clean up and show standby
            self.cam = None
            if self.models:
                self.models.reset_fall_state()
            self.esp32.reset_alarm()
            self.draw_standby_screen("▶️ Video finished.\n\nOpen another video or start camera.")
            self.status_lbl.config(text="Video ended | Standby", bg='#e8ecef', fg='#212529')
        else:
            if not hasattr(self, '_last_hw_check') or time.time() - self._last_hw_check > 1.0:
                self._last_hw_check = time.time()
                self.hw_lbl.config(text=self.get_system_load_str())
                self.update_esp_button()

        next_delay = self.delay if self.cam is not None else 60
        self._cam = self.master.after(next_delay, self.update)

    def _on_closing(self):
        if hasattr(self, '_cam'):
            self.master.after_cancel(self._cam)
        if self.cam:
            self.cam.stop()
        if hasattr(self, 'esp32'):
            self.esp32.reset_alarm()
            self.esp32.disconnect()
        self.master.destroy()


if __name__ == '__main__':
    root = tk.Tk()
    app = main(root)
    root.mainloop()

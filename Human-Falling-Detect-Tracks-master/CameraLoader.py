import os
import cv2
import time
import numpy as np

from queue import Queue
from threading import Thread, Lock


def _decode_fourcc(val):
    try:
        iv = int(val)
        return ''.join(chr((iv >> (8 * i)) & 0xFF) for i in range(4)).strip()
    except Exception:
        return ''


class CamLoader:
    """Use threading to capture frames from webcam/stream with low latency and native resolution.

    Args:
        camera: (int, str) Source of camera or video.
        preprocess: (Callable function) Optional frame preprocessing.
    """

    def __init__(self, camera, preprocess=None, ori_return=False, target_fps=60):
        self.backend_name = 'default'
        self.stream = None
        initial_frame = None

        if isinstance(camera, int) and os.name == 'nt':
            # Prefer CAP_MSMF when it delivers frames, but fall back to CAP_DSHOW if MSMF cannot read()
            candidates = [
                (cv2.CAP_MSMF, 'CAP_MSMF'),
                (cv2.CAP_DSHOW, 'CAP_DSHOW'),
                (cv2.CAP_ANY, 'CAP_ANY'),
            ]
            for backend_id, label in candidates:
                cap = cv2.VideoCapture(camera, backend_id)
                if not cap.isOpened():
                    cap.release()
                    continue
                ret, frame = cap.read()
                if ret and frame is not None:
                    self.stream = cap
                    self.backend_name = label
                    initial_frame = frame
                    break
                cap.release()
        else:
            self.stream = cv2.VideoCapture(camera)

        if self.stream is None or not self.stream.isOpened():
            raise RuntimeError(f"Cannot read camera source: {camera}")

        # Keep capture buffer minimal to reduce frame latency
        try:
            self.stream.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        except Exception:
            pass

        # Request MJPG + maximum stable FPS (60 -> fallback 30) without reducing native resolution
        if isinstance(camera, int):
            try:
                self.stream.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
            except Exception:
                pass
            try:
                self.stream.set(cv2.CAP_PROP_FPS, float(target_fps))
                negotiated = float(self.stream.get(cv2.CAP_PROP_FPS) or 0.0)
                if negotiated < 20.0 or negotiated > 240.0:
                    self.stream.set(cv2.CAP_PROP_FPS, 30.0)
            except Exception:
                pass

        self.fps = float(self.stream.get(cv2.CAP_PROP_FPS) or 0.0)
        self.frame_size = (
            int(self.stream.get(cv2.CAP_PROP_FRAME_WIDTH)),
            int(self.stream.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        )
        self.fourcc = _decode_fourcc(self.stream.get(cv2.CAP_PROP_FOURCC))

        self.stopped = False
        self.ret = False
        self.frame = None
        self.ori_frame = None
        self.frame_ts = 0.0
        self.frame_seq = 0
        self.capture_fps = 0.0
        self.read_lock = Lock()
        self.ori = ori_return
        self.preprocess_fn = preprocess

    def start(self):
        self.t = Thread(target=self.update, args=(), daemon=True)
        self.t.start()
        c = 0
        while not self.ret and not self.stopped:
            time.sleep(0.05)
            c += 1
            if c > 80:
                self.stop()
                raise TimeoutError('Camera timeout: unable to capture frame.')
        return self

    def update(self):
        last_ts = time.perf_counter()
        while not self.stopped:
            ret, frame = self.stream.read()
            now = time.perf_counter()
            if not ret or frame is None:
                time.sleep(0.005)
                continue

            if self.preprocess_fn is not None:
                proc = self.preprocess_fn(frame)
            else:
                proc = frame

            inst_fps = 1.0 / max(0.001, now - last_ts)
            last_ts = now

            with self.read_lock:
                if self.ori:
                    self.ori_frame = frame.copy()
                self.frame = proc
                self.ret = True
                self.frame_ts = now
                self.frame_seq += 1
                self.capture_fps = inst_fps if self.capture_fps == 0.0 else (0.85 * self.capture_fps + 0.15 * inst_fps)

    def grabbed(self):
        """Return `True` if a frame has been captured."""
        return self.ret

    def getitem(self):
        with self.read_lock:
            frame = self.frame.copy()
            ori_frame = self.ori_frame.copy() if (self.ori and self.ori_frame is not None) else None
        if self.ori:
            return frame, ori_frame
        return frame

    def getitem_with_meta(self):
        """Return (frame, timestamp, seq) safely."""
        with self.read_lock:
            frame = self.frame.copy()
            ts = self.frame_ts
            seq = self.frame_seq
        return frame, ts, seq

    def stop(self):
        if self.stopped:
            return
        self.stopped = True
        if hasattr(self, 't') and self.t.is_alive():
            self.t.join(timeout=1.0)
        if self.stream.isOpened():
            self.stream.release()

    def __del__(self):
        if hasattr(self, 'stream') and self.stream.isOpened():
            self.stream.release()

    def __exit__(self, exc_type, exc_val, exc_tb):
        if self.stream.isOpened():
            self.stream.release()


class CamLoader_Q:
    """Use threading and bounded queue to read recorded video frames sequentially.

    Args:
        camera: (str) Path to video file.
        batch_size: (int) Batch size (default 1).
        queue_size: (int) Max queue size (kept bounded for low memory & responsiveness).
        preprocess: (Callable function) Optional frame preprocessing.
        loop: (bool) Restart video from beginning on EOF.
    """

    def __init__(self, camera, batch_size=1, queue_size=64, preprocess=None, loop=True):
        self.stream = cv2.VideoCapture(camera)
        if not self.stream.isOpened():
            raise RuntimeError(f"Cannot read video file: {camera}")
        self.fps = float(self.stream.get(cv2.CAP_PROP_FPS) or 25.0)
        self.frame_size = (
            int(self.stream.get(cv2.CAP_PROP_FRAME_WIDTH)),
            int(self.stream.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        )
        self.fourcc = _decode_fourcc(self.stream.get(cv2.CAP_PROP_FOURCC))
        self.backend_name = 'VIDEO_FILE'

        self.stopped = False
        self.batch_size = batch_size
        self.Q = Queue(maxsize=queue_size)
        self.loop = loop
        self.preprocess_fn = preprocess
        self.capture_fps = self.fps if 1.0 <= self.fps <= 120.0 else 25.0
        self._frame_idx = 0

    def start(self):
        self.t = Thread(target=self.update, args=(), daemon=True)
        self.t.start()
        c = 0
        while not self.grabbed():
            time.sleep(0.05)
            c += 1
            if c > 40:
                self.stop()
                raise TimeoutError('Can not get a frame from camera!!!')
        return self

    def update(self):
        eff_fps = self.fps if 1.0 <= self.fps <= 120.0 else 25.0
        while not self.stopped:
            if not self.Q.full():
                if self.batch_size == 1:
                    ret, frame = self.stream.read()
                    if not ret:
                        if self.loop:
                            self.stream.set(cv2.CAP_PROP_POS_FRAMES, 0)
                            ret, frame = self.stream.read()
                            if not ret:
                                self.stop()
                                return
                        else:
                            self.stop()
                            return
                    if self.preprocess_fn is not None:
                        frame = self.preprocess_fn(frame)
                    self._frame_idx += 1
                    ts = float(self._frame_idx) / eff_fps
                    self.Q.put((frame, ts))
                else:
                    frames = []
                    for _ in range(self.batch_size):
                        ret, frame = self.stream.read()
                        if not ret:
                            if self.loop:
                                self.stream.set(cv2.CAP_PROP_POS_FRAMES, 0)
                                ret, frame = self.stream.read()
                                if not ret:
                                    self.stop()
                                    return
                            else:
                                self.stop()
                                return
                        if self.preprocess_fn is not None:
                            frame = self.preprocess_fn(frame)
                        frames.append(frame)
                    self._frame_idx += self.batch_size
                    ts = float(self._frame_idx) / eff_fps
                    self.Q.put((np.stack(frames), ts))
            else:
                time.sleep(0.005)

    def grabbed(self):
        return self.Q.qsize() > 0

    def getitem(self):
        item, _ = self.Q.get()
        if self.batch_size > 1:
            return item.squeeze()
        return item

    def getitem_with_meta(self):
        item, ts = self.Q.get()
        if self.batch_size > 1:
            item = item.squeeze()
        return item, ts, self._frame_idx

    def stop(self):
        if self.stopped:
            return
        self.stopped = True
        if self.stream.isOpened():
            self.stream.release()

    def __len__(self):
        return self.Q.qsize()

    def __del__(self):
        if hasattr(self, 'stream') and self.stream.isOpened():
            self.stream.release()

    def __exit__(self, exc_type, exc_val, exc_tb):
        if self.stream.isOpened():
            self.stream.release()

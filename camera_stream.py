# -*- coding: utf-8 -*-
"""
camera_stream.py —— [成员①] 树莓派 5 CSI 摄像头多线程异步采集框架
说明：
  - 在树莓派 5 上自动使用新版 Picamera2（RGB888 零拷贝输出 OpenCV BGR 格式）。
  - 在普通 Windows/Mac 电脑上自动回退为 cv2.VideoCapture(0)，方便组员本地调试。
  - 独立后台线程持续取帧，解耦图像采集与 AI 推理。
"""
import threading
import time
from pathlib import Path
import cv2

from config import FRAME_WIDTH, FRAME_HEIGHT, TARGET_FPS

try:
    from picamera2 import Picamera2
    HAS_PICAMERA2 = True
except ImportError:
    HAS_PICAMERA2 = False


def read_pi_cpu_temp() -> float:
    """读取树莓派 CPU 温度（℃），非 Linux 环境返回 0.0。"""
    temp_path = Path("/sys/class/thermal/thermal_zone0/temp")
    try:
        if temp_path.exists():
            return round(int(temp_path.read_text().strip()) / 1000.0, 1)
    except Exception:
        pass
    return 0.0


class AsyncCameraStream:
    def __init__(self, width: int = FRAME_WIDTH, height: int = FRAME_HEIGHT, flip_h: bool = True):
        self.width = width
        self.height = height
        self.flip_h = flip_h

        self._lock = threading.Lock()
        self._frame = None
        self._frame_id = 0
        self._running = False
        self._thread = None
        self._backend = "unknown"
        self._picam2 = None
        self._cap = None
        self._capture_fps = 0.0

    @property
    def backend(self) -> str:
        return self._backend

    @property
    def capture_fps(self) -> float:
        return self._capture_fps

    def start(self):
        if self._running:
            return self

        if HAS_PICAMERA2:
            try:
                self._picam2 = Picamera2()
                try:
                    cam_cfg = self._picam2.create_preview_configuration(
                        main={"size": (self.width, self.height), "format": "RGB888"},
                        controls={"FrameRate": TARGET_FPS},
                    )
                except Exception:
                    cam_cfg = self._picam2.create_preview_configuration(
                        main={"size": (self.width, self.height), "format": "RGB888"}
                    )
                self._picam2.configure(cam_cfg)
                self._picam2.start()
                time.sleep(0.5)
                self._backend = "Picamera2 (IMX219 CSI)"
            except Exception as exc:
                print(f"[Camera] Picamera2 启动失败，尝试 OpenCV 回退: {exc}")
                if self._picam2 is not None:
                    try:
                        self._picam2.close()
                    except Exception:
                        pass
                self._picam2 = None

        if self._picam2 is None:
            self._cap = cv2.VideoCapture(0)
            self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
            self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
            self._cap.set(cv2.CAP_PROP_FPS, TARGET_FPS)
            if not self._cap.isOpened():
                self._cap.release()
                self._cap = None
                raise RuntimeError("无法打开摄像头！请检查 CSI 排线或 config.txt 配置。")
            self._backend = "OpenCV VideoCapture(0)"

        self._running = True
        self._thread = threading.Thread(target=self._capture_loop, daemon=True)
        self._thread.start()
        print(f"[Camera] 异步采集已启动，后端: {self._backend} ({self.width}x{self.height})")
        return self

    def _capture_loop(self):
        cnt = 0
        t0 = time.perf_counter()
        while self._running:
            frame = None
            try:
                if self._picam2 is not None:
                    frame = self._picam2.capture_array()
                elif self._cap is not None:
                    ok, img = self._cap.read()
                    if ok:
                        frame = img
            except Exception as exc:
                print(f"[Camera] 取帧异常: {exc}")
                time.sleep(0.05)
                continue

            if frame is not None:
                if self.flip_h:
                    frame = cv2.flip(frame, 1)
                with self._lock:
                    self._frame = frame
                    self._frame_id += 1
                cnt += 1
                dt = time.perf_counter() - t0
                if dt >= 1.0:
                    self._capture_fps = round(cnt / dt, 1)
                    cnt = 0
                    t0 = time.perf_counter()
            else:
                time.sleep(0.01)

    def read(self):
        """返回 (frame_id, frame_bgr_copy)。"""
        with self._lock:
            if self._frame is None:
                return 0, None
            return self._frame_id, self._frame.copy()

    def stop(self):
        self._running = False
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        if self._picam2 is not None:
            try:
                self._picam2.stop()
            except Exception:
                pass
            try:
                self._picam2.close()
            except Exception:
                pass
            self._picam2 = None
        if self._cap is not None:
            try:
                self._cap.release()
            except Exception:
                pass
            self._cap = None
        print("[Camera] 摄像头采集已安全释放。")

# -*- coding: utf-8 -*-
"""
liveness.py —— [成员④] 双因子活体防照片作弊检测（扩展 AI 加分模块）
"""
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Dict, Optional
import cv2
import numpy as np

from config import (
    LIVENESS_EYE_DROP_RATIO,
    LIVENESS_PASS_HOLD_SEC,
    LIVENESS_SPOOF_TIMEOUT,
    LIVENESS_YAW_DELTA,
)

# 有效眨眼闭合时长上限（秒），与摄像头实际 FPS 解耦
_BLINK_MAX_DURATION_SEC = 0.85


@dataclass
class _TrackState:
    first_seen: float
    last_seen: float
    yaw_history: deque = field(default_factory=lambda: deque(maxlen=25))
    eye_score_history: deque = field(default_factory=lambda: deque(maxlen=18))
    eye_closed_frames: int = 0
    eye_closed_since: float = 0.0
    blink_count: int = 0
    passed_until: float = 0.0
    was_passed: bool = False
    reason: str = ""

    def reset_window(self, now: float):
        """保护期结束后重置统计窗口，避免旧历史导致静态照片永久通过或瞬间误报。"""
        self.first_seen = now
        self.yaw_history.clear()
        self.eye_score_history.clear()
        self.eye_closed_frames = 0
        self.eye_closed_since = 0.0
        self.passed_until = 0.0
        self.was_passed = False
        self.reason = ""


class LivenessDetector:
    def __init__(self):
        self._lock = threading.Lock()
        self._tracks: Dict[str, _TrackState] = {}

    def reset(self):
        with self._lock:
            self._tracks.clear()

    def _compute_eye_openness(self, frame_bgr: np.ndarray, bbox, landmarks: Optional[np.ndarray]) -> Optional[float]:
        fh, fw = frame_bgr.shape[:2]
        x, y, w, h = bbox

        patches = []
        if landmarks is not None and len(landmarks) >= 2:
            eye_w = max(12, int(w * 0.24))
            eye_h = max(8, int(h * 0.14))
            for idx in (0, 1):
                cx, cy = int(landmarks[idx][0]), int(landmarks[idx][1])
                x1, y1 = max(0, cx - eye_w // 2), max(0, cy - eye_h // 2)
                x2, y2 = min(fw, cx + eye_w // 2), min(fh, cy + eye_h // 2)
                if x2 > x1 + 4 and y2 > y1 + 4:
                    # 仅对眼部小区域转灰度，避免每帧整图转换
                    patches.append(cv2.cvtColor(frame_bgr[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY))
        else:
            y1 = max(0, y + int(h * 0.22))
            y2 = min(fh, y + int(h * 0.45))
            x1 = max(0, x + int(w * 0.15))
            x2 = min(fw, x + int(w * 0.85))
            if x2 > x1 + 8 and y2 > y1 + 6:
                patches.append(cv2.cvtColor(frame_bgr[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY))

        if not patches:
            return None

        scores = []
        for p in patches:
            sobel_y = cv2.Sobel(p, cv2.CV_32F, 0, 1, ksize=3)
            scores.append(float(np.mean(np.abs(sobel_y))))
        return float(np.mean(scores))

    @staticmethod
    def _compute_yaw_ratio(landmarks: np.ndarray) -> Optional[float]:
        """将鼻尖向量投影到双眼连线单位向量，消除 2D 平面歪头(Roll)伪造。"""
        p0 = np.asarray(landmarks[0], dtype=np.float64)
        p1 = np.asarray(landmarks[1], dtype=np.float64)
        nose = np.asarray(landmarks[2], dtype=np.float64)
        eye_vec = p1 - p0
        eye_dist = float(np.linalg.norm(eye_vec))
        if eye_dist <= 15.0:
            return None
        unit_eye = eye_vec / eye_dist
        proj = float(np.dot(nose - p0, unit_eye))
        return proj / eye_dist

    def update(self, key: str, frame_bgr: np.ndarray, bbox, landmarks: Optional[np.ndarray] = None) -> dict:
        with self._lock:
            now = time.time()
            expired = [k for k, st in self._tracks.items() if now - st.last_seen > 5.0]
            for k in expired:
                del self._tracks[k]

            st = self._tracks.get(key)
            if st is None:
                st = _TrackState(first_seen=now, last_seen=now)
                self._tracks[key] = st
            st.last_seen = now

            if now < st.passed_until:
                st.was_passed = True
                return {
                    "status": "PASSED",
                    "label": f"活体通过({st.reason})",
                    "blinks": st.blink_count,
                    "yaw_delta": round(max(st.yaw_history) - min(st.yaw_history), 3) if len(st.yaw_history) >= 2 else 0.0,
                }

            # 保护期刚结束：彻底重置观测窗口，要求重新活体校验
            if st.was_passed:
                st.reset_window(now)

            # 因子一：旋转不变的 3D 鼻眼透视偏转比（需 5 点关键点）
            yaw_delta = 0.0
            has_landmarks = landmarks is not None and len(landmarks) >= 3
            if has_landmarks:
                yaw_ratio = self._compute_yaw_ratio(landmarks)
                if yaw_ratio is not None:
                    st.yaw_history.append(yaw_ratio)
                    if len(st.yaw_history) >= 4:
                        yaw_delta = float(max(st.yaw_history) - min(st.yaw_history))
                        if yaw_delta >= LIVENESS_YAW_DELTA:
                            st.passed_until = now + LIVENESS_PASS_HOLD_SEC
                            st.was_passed = True
                            st.reason = "3D微动"
                            return {
                                "status": "PASSED",
                                "label": f"活体通过(3D微动 Δ={yaw_delta:.2f})",
                                "blinks": st.blink_count,
                                "yaw_delta": round(yaw_delta, 3),
                            }

            # 因子二：眼部微区垂直梯度眨眼检测（基于闭合时长，与帧率解耦）
            eye_score = self._compute_eye_openness(frame_bgr, bbox, landmarks)
            if eye_score is not None:
                is_closed = False
                if len(st.eye_score_history) >= 5:
                    baseline = float(np.median(st.eye_score_history))
                    if baseline > 4.0 and eye_score < baseline * (1.0 - LIVENESS_EYE_DROP_RATIO):
                        is_closed = True
                        if st.eye_closed_frames == 0:
                            st.eye_closed_since = now
                        st.eye_closed_frames += 1
                    else:
                        if st.eye_closed_frames >= 1:
                            closed_dur = now - st.eye_closed_since
                            if closed_dur <= _BLINK_MAX_DURATION_SEC:
                                st.blink_count += 1
                                st.passed_until = now + LIVENESS_PASS_HOLD_SEC
                                st.was_passed = True
                                st.reason = "眨眼检测"
                                st.eye_closed_frames = 0
                                st.eye_closed_since = 0.0
                                return {
                                    "status": "PASSED",
                                    "label": "活体通过(眨眼)",
                                    "blinks": st.blink_count,
                                    "yaw_delta": round(yaw_delta, 3),
                                }
                        st.eye_closed_frames = 0
                        st.eye_closed_since = 0.0
                # 仅在睁眼状态更新基线历史，防止闭眼低值拉低中位数
                if not is_closed:
                    st.eye_score_history.append(eye_score)

            elapsed = now - st.first_seen
            hint = "请眨眼或轻摇头" if has_landmarks else "请眨眼验证"
            if elapsed >= LIVENESS_SPOOF_TIMEOUT:
                return {
                    "status": "SPOOF",
                    "label": f"疑似照片攻击!{hint}",
                    "blinks": st.blink_count,
                    "yaw_delta": round(yaw_delta, 3),
                }

            remain = max(0.0, LIVENESS_SPOOF_TIMEOUT - elapsed)
            return {
                "status": "PENDING",
                "label": f"{hint}({remain:.1f}s)",
                "blinks": st.blink_count,
                "yaw_delta": round(yaw_delta, 3),
            }

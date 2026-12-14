# -*- coding: utf-8 -*-
"""
liveness.py —— [成员④] 双因子活体防照片作弊检测（扩展 AI 加分模块）
"""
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


@dataclass
class _TrackState:
    first_seen: float
    last_seen: float
    yaw_history: deque = field(default_factory=lambda: deque(maxlen=25))
    eye_score_history: deque = field(default_factory=lambda: deque(maxlen=18))
    eye_closed_frames: int = 0
    blink_count: int = 0
    passed_until: float = 0.0
    reason: str = ""


class LivenessDetector:
    def __init__(self):
        self._tracks: Dict[str, _TrackState] = {}

    def reset(self):
        self._tracks.clear()

    def _compute_eye_openness(self, frame_bgr: np.ndarray, bbox, landmarks: Optional[np.ndarray]) -> Optional[float]:
        fh, fw = frame_bgr.shape[:2]
        x, y, w, h = bbox
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)

        patches = []
        if landmarks is not None and len(landmarks) >= 2:
            eye_w = max(12, int(w * 0.24))
            eye_h = max(8, int(h * 0.14))
            for idx in (0, 1):
                cx, cy = int(landmarks[idx][0]), int(landmarks[idx][1])
                x1, y1 = max(0, cx - eye_w // 2), max(0, cy - eye_h // 2)
                x2, y2 = min(fw, cx + eye_w // 2), min(fh, cy + eye_h // 2)
                if x2 > x1 + 4 and y2 > y1 + 4:
                    patches.append(gray[y1:y2, x1:x2])
        else:
            y1 = max(0, y + int(h * 0.22))
            y2 = min(fh, y + int(h * 0.45))
            x1 = max(0, x + int(w * 0.15))
            x2 = min(fw, x + int(w * 0.85))
            if x2 > x1 + 8 and y2 > y1 + 6:
                patches.append(gray[y1:y2, x1:x2])

        if not patches:
            return None

        scores = []
        for p in patches:
            sobel_y = cv2.Sobel(p, cv2.CV_32F, 0, 1, ksize=3)
            scores.append(float(np.mean(np.abs(sobel_y))))
        return float(np.mean(scores))

    def update(self, key: str, frame_bgr: np.ndarray, bbox, landmarks: Optional[np.ndarray] = None) -> dict:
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
            return {
                "status": "PASSED",
                "label": f"活体通过({st.reason})",
                "blinks": st.blink_count,
                "yaw_delta": round(max(st.yaw_history) - min(st.yaw_history), 3) if len(st.yaw_history) >= 2 else 0.0,
            }

        # 因子一：3D 鼻眼透视偏转比
        yaw_delta = 0.0
        if landmarks is not None and len(landmarks) >= 3:
            re_x, le_x, nose_x = float(landmarks[0][0]), float(landmarks[1][0]), float(landmarks[2][0])
            eye_dist = abs(le_x - re_x)
            if eye_dist > 15.0:
                yaw_ratio = (nose_x - min(re_x, le_x)) / eye_dist
                st.yaw_history.append(yaw_ratio)
                if len(st.yaw_history) >= 4:
                    yaw_delta = float(max(st.yaw_history) - min(st.yaw_history))
                    if yaw_delta >= LIVENESS_YAW_DELTA:
                        st.passed_until = now + LIVENESS_PASS_HOLD_SEC
                        st.reason = "3D微动"
                        return {
                            "status": "PASSED",
                            "label": f"活体通过(3D微动 Δ={yaw_delta:.2f})",
                            "blinks": st.blink_count,
                            "yaw_delta": round(yaw_delta, 3),
                        }

        # 因子二：眼部微区垂直梯度眨眼检测
        eye_score = self._compute_eye_openness(frame_bgr, bbox, landmarks)
        if eye_score is not None:
            if len(st.eye_score_history) >= 5:
                baseline = float(np.median(st.eye_score_history))
                if baseline > 4.0 and eye_score < baseline * (1.0 - LIVENESS_EYE_DROP_RATIO):
                    st.eye_closed_frames += 1
                else:
                    if 1 <= st.eye_closed_frames <= 6:
                        st.blink_count += 1
                        st.passed_until = now + LIVENESS_PASS_HOLD_SEC
                        st.reason = "眨眼检测"
                        st.eye_closed_frames = 0
                        return {
                            "status": "PASSED",
                            "label": "活体通过(眨眼)",
                            "blinks": st.blink_count,
                            "yaw_delta": round(yaw_delta, 3),
                        }
                    st.eye_closed_frames = 0
            st.eye_score_history.append(eye_score)

        elapsed = now - st.first_seen
        if elapsed >= LIVENESS_SPOOF_TIMEOUT:
            return {
                "status": "SPOOF",
                "label": "疑似照片攻击!请眨眼/摇头",
                "blinks": st.blink_count,
                "yaw_delta": round(yaw_delta, 3),
            }

        remain = max(0.0, LIVENESS_SPOOF_TIMEOUT - elapsed)
        return {
            "status": "PENDING",
            "label": f"请眨眼或轻摇头({remain:.1f}s)",
            "blinks": st.blink_count,
            "yaw_delta": round(yaw_delta, 3),
        }

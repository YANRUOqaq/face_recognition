# -*- coding: utf-8 -*-
"""
attendance.py —— [成员⑤] 考勤打卡记录管理（CSV 持久化 + 防重复冷却 + 陌生人自动抓拍）
"""
import csv
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List
import numpy as np

from config import (
    ATTENDANCE_COOLDOWN_SEC,
    ATTENDANCE_CSV,
    STRANGERS_DIR,
    STRANGER_CAPTURE_COOLDOWN_SEC,
)
from preprocess import save_image_unicode


def _safe_csv_cell(val: str) -> str:
    """防止 Excel 打开 CSV 时将特殊前缀解析为公式。"""
    if val and val[0] in ("=", "+", "-", "@"):
        return "'" + val
    return val


class AttendanceManager:
    HEADERS = ["时间", "姓名", "算法模式", "识别分数", "活体状态"]

    def __init__(self, csv_path: Path = ATTENDANCE_CSV):
        self.csv_path = csv_path
        self._lock = threading.Lock()
        self._last_checkin: Dict[str, float] = {}
        self._last_stranger_capture: float = 0.0
        self._ensure_csv()

    def _ensure_csv(self):
        self.csv_path.parent.mkdir(parents=True, exist_ok=True)
        if not self.csv_path.exists():
            with self.csv_path.open("w", newline="", encoding="utf-8-sig") as f:
                csv.writer(f).writerow(self.HEADERS)

    def try_checkin(self, name: str, algo: str, score_text: str, liveness_label: str) -> bool:
        with self._lock:
            now = time.time()
            last = self._last_checkin.get(name, 0.0)
            if now - last < ATTENDANCE_COOLDOWN_SEC:
                return False

            self._last_checkin[name] = now
            ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            self._ensure_csv()
            with self.csv_path.open("a", newline="", encoding="utf-8-sig") as f:
                csv.writer(f).writerow([ts, _safe_csv_cell(name), algo, score_text, liveness_label])
            return True

    def try_capture_stranger(self, frame_bgr: np.ndarray) -> str:
        with self._lock:
            now = time.time()
            if now - self._last_stranger_capture < STRANGER_CAPTURE_COOLDOWN_SEC:
                return ""
            self._last_stranger_capture = now
            fname = f"stranger_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jpg"
        save_image_unicode(STRANGERS_DIR / fname, frame_bgr)
        return fname

    def get_recent_records(self, limit: int = 30) -> List[dict]:
        with self._lock:
            self._ensure_csv()
            rows = []
            with self.csv_path.open("r", newline="", encoding="utf-8-sig") as f:
                for r in csv.DictReader(f):
                    rows.append(r)
            return list(reversed(rows[-limit:]))

    def list_strangers(self, limit: int = 8) -> List[str]:
        STRANGERS_DIR.mkdir(parents=True, exist_ok=True)
        files = sorted(STRANGERS_DIR.glob("*.jpg"), reverse=True)
        return [p.name for p in files[:limit]]

    def clear_records(self):
        with self._lock:
            with self.csv_path.open("w", newline="", encoding="utf-8-sig") as f:
                csv.writer(f).writerow(self.HEADERS)
            self._last_checkin.clear()

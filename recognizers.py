# -*- coding: utf-8 -*-
"""
recognizers.py —— [公共调度层] 统一数据结构 FaceResult、用户注册表与双算法热切换调度器
说明：
  - 将传统引擎（engine_haar.py，成员②）与深度学习引擎（engine_yunet.py，成员③）彻底解耦，
    保证 6 人 Git 协作开发零冲突！
"""
import json
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np

from config import FACES_DIR, USERS_JSON
from engine_haar import HaarLBPHRecognizer
from engine_yunet import YuNetSFaceRecognizer
from preprocess import read_image_unicode, save_image_unicode


@dataclass
class FaceResult:
    bbox: Tuple[int, int, int, int]          # (x, y, w, h)
    name: str = "陌生人"
    user_id: Optional[int] = None
    score: float = 0.0                       # LBPH: 距离(越小越像)；SFace: 余弦相似度(越大越像)
    score_text: str = ""
    recognized: bool = False
    landmarks: Optional[np.ndarray] = None   # YuNet 5 点关键点 shape=(5, 2)
    raw_face: Optional[np.ndarray] = None    # YuNet 原始行向量
    extra: dict = field(default_factory=dict)


class UserRegistry:
    """管理 user_id <-> 中文姓名映射。"""

    def __init__(self, json_path: Path = USERS_JSON):
        self.json_path = json_path
        self.id_to_name: Dict[int, str] = {}
        self.load()

    def load(self):
        if self.json_path.exists():
            try:
                raw = json.loads(self.json_path.read_text(encoding="utf-8"))
                if isinstance(raw, dict):
                    self.id_to_name = {int(k): str(v) for k, v in raw.items()}
                else:
                    self.id_to_name = {}
            except Exception as exc:
                print(f"[UserRegistry] 读取 users.json 失败，已重置为空列表: {exc}")
                self.id_to_name = {}
        else:
            self.id_to_name = {}

    def save(self):
        self.json_path.parent.mkdir(parents=True, exist_ok=True)
        self.json_path.write_text(
            json.dumps({str(k): v for k, v in self.id_to_name.items()}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    def get_or_create_id(self, name: str) -> Tuple[int, bool]:
        """返回 (user_id, is_new)。"""
        clean = name.strip()
        for uid, uname in self.id_to_name.items():
            if uname == clean:
                return uid, False
        new_id = max(self.id_to_name.keys(), default=0) + 1
        self.id_to_name[new_id] = clean
        self.save()
        return new_id, True

    def delete_user(self, uid: int):
        if uid in self.id_to_name:
            del self.id_to_name[uid]
            self.save()
        user_dir = FACES_DIR / f"u{uid:03d}"
        if user_dir.exists():
            shutil.rmtree(user_dir, ignore_errors=True)

    def list_users(self) -> List[dict]:
        res = []
        for uid, name in sorted(self.id_to_name.items()):
            user_dir = FACES_DIR / f"u{uid:03d}"
            cnt = len(list(user_dir.glob("*.jpg"))) if user_dir.exists() else 0
            res.append({"id": uid, "name": name, "samples": cnt})
        return res


class DualFaceEngine:
    """统一调度成员②（Haar+LBPH）与成员③（YuNet+SFace）两套识别引擎。"""

    def __init__(self, registry: UserRegistry):
        self.registry = registry
        self.haar_engine = HaarLBPHRecognizer()
        self.yunet_engine = YuNetSFaceRecognizer()

    @property
    def dnn_available(self) -> bool:
        return self.yunet_engine.available

    @property
    def lbph_ready(self) -> bool:
        return self.haar_engine.ready

    @property
    def sface_ready(self) -> bool:
        return self.yunet_engine.ready

    def detect_largest_face_for_enroll(self, frame_bgr: np.ndarray) -> Optional[Tuple[int, int, int, int]]:
        if self.yunet_engine.available:
            return self.yunet_engine.detect_largest(frame_bgr)
        return self.haar_engine.detect_largest(frame_bgr)

    def save_enroll_sample(self, user_id: int, frame_bgr: np.ndarray, sample_idx: int) -> Path:
        user_dir = FACES_DIR / f"u{user_id:03d}"
        user_dir.mkdir(parents=True, exist_ok=True)
        path = user_dir / f"sample_{sample_idx:03d}.jpg"
        save_image_unicode(path, frame_bgr)
        return path

    def train_from_samples(
        self,
        samples: List[Tuple[int, np.ndarray]],
        persist: bool = True,
        use_clahe_haar: bool = True,
        use_clahe_yunet: bool = False,
    ) -> dict:
        lbph_cnt = self.haar_engine.train_from_samples(samples, persist=persist, use_clahe=use_clahe_haar)
        sface_users = self.yunet_engine.train_from_samples(samples, persist=persist, use_clahe=use_clahe_yunet)
        return {
            "lbph_samples": lbph_cnt,
            "sface_users": sface_users,
            "lbph_ready": self.haar_engine.ready,
            "sface_ready": self.yunet_engine.ready,
        }

    def train_all(self) -> dict:
        samples: List[Tuple[int, np.ndarray]] = []
        for uid in sorted(self.registry.id_to_name.keys()):
            user_dir = FACES_DIR / f"u{uid:03d}"
            if not user_dir.exists():
                continue
            for img_path in sorted(user_dir.glob("*.jpg")):
                img_bgr = read_image_unicode(img_path)
                if img_bgr is not None:
                    samples.append((uid, img_bgr))
        return self.train_from_samples(samples, persist=True)

    def recognize(self, frame_bgr: np.ndarray, algo: str = "yunet_sface", use_clahe: bool = True) -> List[FaceResult]:
        if algo == "yunet_sface" and self.yunet_engine.available:
            return self.yunet_engine.recognize(frame_bgr, self.registry.id_to_name, use_clahe, FaceResult)
        return self.haar_engine.recognize(frame_bgr, self.registry.id_to_name, use_clahe, FaceResult)

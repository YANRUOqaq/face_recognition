# -*- coding: utf-8 -*-
"""
engine_haar.py —— [成员②] 传统人脸检测与识别引擎（Haar 级联 + LBPH）
说明：
  - 作为与老师旧案例直接对标的传统算法基线；
  - 支持开启/关闭 CLAHE 光照均衡化，便于定量验证预处理改进效果。
"""
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import cv2
import numpy as np

from config import LBPH_CONFIDENCE_THRESHOLD, LBPH_MODEL_PATH
from preprocess import apply_clahe_gray


def _find_haar_xml(filename: str) -> str:
    candidates = [
        Path("/usr/share/opencv4/haarcascades") / filename,
        Path("/usr/share/opencv/haarcascades") / filename,
        Path("/usr/local/share/opencv4/haarcascades") / filename,
    ]
    data_mod = getattr(cv2, "data", None)
    if data_mod is not None and hasattr(data_mod, "haarcascades"):
        candidates.insert(0, Path(data_mod.haarcascades) / filename)

    for p in candidates:
        if p.exists():
            return str(p)
    raise FileNotFoundError(f"未找到 Haar 级联文件 {filename}，请确认已安装 python3-opencv。")


class HaarLBPHRecognizer:
    def __init__(self):
        if not hasattr(cv2, "face"):
            raise RuntimeError(
                "当前 OpenCV 缺少 cv2.face 扩展模块，请安装 opencv-contrib-python（树莓派运行 sudo apt install -y python3-opencv）。"
            )
        self.haar_face = cv2.CascadeClassifier(_find_haar_xml("haarcascade_frontalface_default.xml"))
        self.lbph = self._create_lbph()
        self.ready = False
        self.load_model()

    @staticmethod
    def _create_lbph():
        return cv2.face.LBPHFaceRecognizer_create(radius=1, neighbors=8, grid_x=8, grid_y=8)

    def load_model(self):
        if LBPH_MODEL_PATH.exists():
            try:
                self.lbph.read(str(LBPH_MODEL_PATH))
                self.ready = True
            except Exception as exc:
                print(f"[Haar+LBPH] 加载模型失败: {exc}")
                self.ready = False

    def detect_largest(self, frame_bgr: np.ndarray) -> Optional[Tuple[int, int, int, int]]:
        gray = apply_clahe_gray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY))
        rects = self.haar_face.detectMultiScale(gray, scaleFactor=1.15, minNeighbors=5, minSize=(80, 80))
        if len(rects) == 0:
            return None
        best = max(rects, key=lambda r: r[2] * r[3])
        return int(best[0]), int(best[1]), int(best[2]), int(best[3])

    def train_from_samples(
        self,
        samples: List[Tuple[int, np.ndarray]],
        persist: bool = True,
        use_clahe: bool = True,
    ) -> int:
        """从 (user_id, img_bgr) 列表训练 LBPH 模型，返回有效样本张数。"""
        lbph_imgs, lbph_labels = [], []
        for uid, img_bgr in samples:
            gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
            if use_clahe:
                gray = apply_clahe_gray(gray)
            rects = self.haar_face.detectMultiScale(gray, 1.15, 4, minSize=(60, 60))
            if len(rects) > 0:
                x, y, w, h = max(rects, key=lambda r: r[2] * r[3])
                fh, fw = gray.shape[:2]
                x1, y1 = max(0, int(x)), max(0, int(y))
                x2, y2 = min(fw, x1 + int(w)), min(fh, y1 + int(h))
                roi_crop = gray[y1:y2, x1:x2]
                if roi_crop.size > 0:
                    lbph_imgs.append(cv2.resize(roi_crop, (160, 160)))
                    lbph_labels.append(uid)

        if lbph_imgs:
            new_lbph = self._create_lbph()
            new_lbph.train(lbph_imgs, np.array(lbph_labels, dtype=np.int32))
            if persist:
                LBPH_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
                new_lbph.write(str(LBPH_MODEL_PATH))
            self.lbph = new_lbph
            self.ready = True
        else:
            self.ready = False
            if persist:
                LBPH_MODEL_PATH.unlink(missing_ok=True)
        return len(lbph_imgs)

    def recognize(self, frame_bgr: np.ndarray, id_to_name: Dict[int, str], use_clahe: bool, face_cls) -> list:
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        if use_clahe:
            gray = apply_clahe_gray(gray)

        fh, fw = gray.shape[:2]
        rects = self.haar_face.detectMultiScale(gray, scaleFactor=1.18, minNeighbors=5, minSize=(70, 70))
        results = []
        for (x, y, w, h) in rects:
            x1, y1 = max(0, int(x)), max(0, int(y))
            x2, y2 = min(fw, x1 + int(w)), min(fh, y1 + int(h))
            if x2 <= x1 or y2 <= y1:
                continue
            res = face_cls(bbox=(x1, y1, x2 - x1, y2 - y1))
            if self.ready and len(id_to_name) > 0:
                roi = cv2.resize(gray[y1:y2, x1:x2], (160, 160))
                uid, dist = self.lbph.predict(roi)
                res.score = float(dist)
                if dist < LBPH_CONFIDENCE_THRESHOLD and uid in id_to_name:
                    res.user_id = int(uid)
                    res.name = id_to_name[uid]
                    res.recognized = True
                    res.score_text = f"dist={dist:.1f}"
                else:
                    res.name = "陌生人"
                    res.score_text = f"dist={dist:.1f}"
            else:
                res.name = "未建库"
                res.score_text = "请先录入"
            results.append(res)
        return results

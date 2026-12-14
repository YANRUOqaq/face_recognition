# -*- coding: utf-8 -*-
"""
engine_yunet.py —— [成员③] 深度学习人脸检测与识别引擎（YuNet + SFace）
说明：
  - 使用 OpenCV 4.10 原生 DNN 接口加载轻量 ONNX 模型，无需重型深度学习框架；
  - YuNet 一次推理输出人脸框 + 5 点关键点（同时供给 SFace 仿射对齐与模块④活体检测）；
  - SFace 提取 128 维深度特征，以 L2 归一化均值模板进行余弦相似度匹配。
  - CLAHE 只用于 YuNet 检测，SFace 对齐与提特征始终用原图：这样录入建库和识别看到的特征口径一致，
    不受网页 CLAHE 开关影响。LFW 标定（calibrate_sface.py，50 人库，5 个种子）显示：按网页实际流程，
    修改后暗光下 0.363 阈值的陌生人误识率从 6.02% 降到 3.32%；检测和对齐都用 CLAHE 会把陌生人相似度
    整体抬高（误识率高 6~9 个百分点）。详见 docs/m3-yunet-sface.md。
"""
from typing import Dict, List, Optional, Tuple
import cv2
import numpy as np

from config import (
    SFACE_COSINE_THRESHOLD,
    SFACE_DB_PATH,
    SFACE_MODEL_PATH,
    YUNET_MODEL_PATH,
    YUNET_SCORE_THRESHOLD,
)
from preprocess import apply_clahe_bgr


class YuNetSFaceRecognizer:
    def __init__(self, detect_width: int = 480):
        # detect_width > 0 时，宽于它的画面先等比缩小再交给 YuNet 检测，坐标再换算回原图；
        # SFace 对齐与提特征仍用原图。0 表示按原分辨率检测。
        # 默认 480 的依据（exp_detect_width.py + calibrate_sface.py，LFW 贴入 640x480 画面，5 个种子）：
        #   人脸小到 43 px（约 2 m）检出率仍 99.9%；85 px 时识别率、等错误率与原分辨率无可测差异；
        #   本机 OpenCV 4.10 检测耗时 13.1 → 7.5 ms。320 更快（3.1 ms）但 2 m 处检出率降到 96.4%。
        self.detect_width = detect_width
        self.yunet = None
        self.sface = None
        self.yunet_input_size = (0, 0)
        self.embeddings: Dict[int, np.ndarray] = {}
        self.ready = False
        self.init_models()
        self.load_db()

    def init_models(self):
        if YUNET_MODEL_PATH.exists():
            try:
                self.yunet = cv2.FaceDetectorYN.create(
                    str(YUNET_MODEL_PATH), "", (320, 240), YUNET_SCORE_THRESHOLD, 0.3, 5000
                )
                print("[YuNet] 深度学习人脸检测模型加载成功。")
            except Exception as exc:
                print(f"[YuNet] 加载失败: {exc}")
        else:
            print(f"[YuNet] 尚未下载模型文件: {YUNET_MODEL_PATH}")

        if SFACE_MODEL_PATH.exists():
            try:
                self.sface = cv2.FaceRecognizerSF.create(str(SFACE_MODEL_PATH), "")
                print("[SFace] 深度学习人脸识别模型加载成功。")
            except Exception as exc:
                print(f"[SFace] 加载失败: {exc}")
        else:
            print(f"[SFace] 尚未下载模型文件: {SFACE_MODEL_PATH}")

    def reload_if_needed(self):
        if self.yunet is None or self.sface is None:
            self.init_models()

    @property
    def available(self) -> bool:
        return self.yunet is not None and self.sface is not None

    def load_db(self):
        new_embeddings: Dict[int, np.ndarray] = {}
        if SFACE_DB_PATH.exists():
            try:
                with np.load(str(SFACE_DB_PATH)) as data:
                    for key in data.files:
                        uid = int(key.lstrip("u"))
                        new_embeddings[uid] = np.array(data[key], dtype=np.float32, copy=True)
                self.embeddings = new_embeddings
                self.ready = len(self.embeddings) > 0
            except Exception as exc:
                print(f"[SFace DB] 加载失败: {exc}")
                self.embeddings = {}
                self.ready = False
        else:
            self.embeddings = {}
            self.ready = False

    def detect_raw(self, img_bgr: np.ndarray) -> np.ndarray:
        """返回 YuNet 原始结果 (N, 15)：x, y, w, h, 5 个关键点 (x, y)，置信度；坐标均为原图坐标。"""
        if self.yunet is None:
            return np.empty((0, 15), dtype=np.float32)
        h, w = img_bgr.shape[:2]
        det_img = img_bgr
        if 0 < self.detect_width < w:
            dw = self.detect_width
            dh = max(1, round(h * dw / w))
            det_img = cv2.resize(img_bgr, (dw, dh), interpolation=cv2.INTER_AREA)
        dh, dw = det_img.shape[:2]
        if self.yunet_input_size != (dw, dh):
            self.yunet.setInputSize((dw, dh))
            self.yunet_input_size = (dw, dh)
        _, faces = self.yunet.detect(det_img)
        if faces is None:
            return np.empty((0, 15), dtype=np.float32)
        if (dw, dh) != (w, h):
            faces = faces.copy()
            faces[:, 0:14:2] *= w / dw   # 所有 x 坐标与宽度
            faces[:, 1:14:2] *= h / dh   # 所有 y 坐标与高度
        return faces

    @staticmethod
    def _clamp_bbox(face_row: np.ndarray, fw: int, fh: int) -> Tuple[int, int, int, int]:
        x1 = max(0, min(fw - 1, int(face_row[0])))
        y1 = max(0, min(fh - 1, int(face_row[1])))
        x2 = max(x1 + 1, min(fw, int(face_row[0] + face_row[2])))
        y2 = max(y1 + 1, min(fh, int(face_row[1] + face_row[3])))
        return x1, y1, x2 - x1, y2 - y1

    def detect_largest(self, frame_bgr: np.ndarray) -> Optional[Tuple[int, int, int, int]]:
        faces = self.detect_raw(frame_bgr)
        if len(faces) == 0:
            return None
        fh, fw = frame_bgr.shape[:2]
        best = faces[int(np.argmax(faces[:, 2] * faces[:, 3]))]
        return self._clamp_bbox(best, fw, fh)

    def train_from_samples(
        self,
        samples: List[Tuple[int, np.ndarray]],
        persist: bool = True,
        use_clahe: bool = False,
    ) -> int:
        """从 (user_id, img_bgr) 列表提取并构建 SFace 归一化均值特征库，返回入库用户数。"""
        self.reload_if_needed()
        if not self.available:
            self.embeddings = {}
            self.ready = False
            return 0

        bank: Dict[int, List[np.ndarray]] = {}
        for uid, img_bgr in samples:
            faces = self.detect_raw(apply_clahe_bgr(img_bgr) if use_clahe else img_bgr)
            if len(faces) > 0:
                best = faces[int(np.argmax(faces[:, 2] * faces[:, 3]))]
                aligned = self.sface.alignCrop(img_bgr, best)
                feat = np.asarray(self.sface.feature(aligned), dtype=np.float32).flatten().copy()
                norm = float(np.linalg.norm(feat))
                if norm > 1e-6:
                    feat /= norm
                    bank.setdefault(uid, []).append(feat)

        new_embeddings: Dict[int, np.ndarray] = {}
        if bank:
            save_dict = {}
            for uid, feats in bank.items():
                mean_vec = np.mean(np.vstack(feats), axis=0, keepdims=True).astype(np.float32)
                norm = float(np.linalg.norm(mean_vec))
                if norm > 1e-6:
                    mean_vec /= norm
                new_embeddings[uid] = mean_vec
                save_dict[f"u{uid}"] = mean_vec
            if persist:
                SFACE_DB_PATH.parent.mkdir(parents=True, exist_ok=True)
                np.savez(str(SFACE_DB_PATH), **save_dict)
            self.embeddings = new_embeddings
            self.ready = True
        else:
            self.embeddings = {}
            self.ready = False
            if persist:
                SFACE_DB_PATH.unlink(missing_ok=True)
        return len(self.embeddings)

    def recognize(self, frame_bgr: np.ndarray, id_to_name: Dict[int, str], use_clahe: bool, face_cls) -> list:
        faces = self.detect_raw(apply_clahe_bgr(frame_bgr) if use_clahe else frame_bgr)
        results = []
        fh, fw = frame_bgr.shape[:2]
        cosine_flag = getattr(cv2, "FaceRecognizerSF_FR_COSINE", 0)
        embeddings_snapshot = dict(self.embeddings)

        for f in faces:
            x, y, w, h = self._clamp_bbox(f, fw, fh)
            landmarks = f[4:14].reshape(5, 2).astype(np.float32)

            res = face_cls(bbox=(x, y, w, h), landmarks=landmarks, raw_face=f)
            if self.ready and len(embeddings_snapshot) > 0 and len(id_to_name) > 0:
                aligned = self.sface.alignCrop(frame_bgr, f)
                feat = self.sface.feature(aligned)
                best_uid, best_sim = None, -1.0
                for uid, ref_vec in embeddings_snapshot.items():
                    sim = float(self.sface.match(feat, ref_vec, cosine_flag))
                    if sim > best_sim:
                        best_sim = sim
                        best_uid = uid
                res.score = best_sim
                if best_uid is not None and best_sim >= SFACE_COSINE_THRESHOLD and best_uid in id_to_name:
                    res.user_id = int(best_uid)
                    res.name = id_to_name[best_uid]
                    res.recognized = True
                    res.score_text = f"sim={best_sim:.2f}"
                else:
                    res.name = "陌生人"
                    res.score_text = f"sim={best_sim:.2f}"
            else:
                res.name = "未建库"
                res.score_text = "请先录入"
            results.append(res)
        return results

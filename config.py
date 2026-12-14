# -*- coding: utf-8 -*-
"""
config.py —— [成员①] 全局配置参数（树莓派 5 智能人脸考勤与多算法对比系统）
"""
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
FACES_DIR = DATA_DIR / "faces"            # 按 user_id 存放原始人脸样本图
MODELS_DIR = BASE_DIR / "models"          # 存放 YuNet/SFace ONNX 及 LBPH 训练模型
STRANGERS_DIR = DATA_DIR / "strangers"    # 陌生人自动抓拍目录
BENCHMARK_DIR = DATA_DIR / "benchmark"    # 算法对比评测输出目录

ATTENDANCE_CSV = DATA_DIR / "attendance.csv"
USERS_JSON = DATA_DIR / "users.json"
LBPH_MODEL_PATH = MODELS_DIR / "lbph_model.yml"
SFACE_DB_PATH = MODELS_DIR / "sface_db.npz"

YUNET_MODEL_PATH = MODELS_DIR / "face_detection_yunet_2023mar.onnx"
SFACE_MODEL_PATH = MODELS_DIR / "face_recognition_sface_2021dec.onnx"

# 摄像头采集参数（640x480 兼顾 IMX219 清晰度与树莓派 5 实时高帧率）
FRAME_WIDTH = 640
FRAME_HEIGHT = 480
TARGET_FPS = 30

# 算法识别阈值
LBPH_CONFIDENCE_THRESHOLD = 75.0    # LBPH 距离越小越相似，低于此值判为已注册用户
SFACE_COSINE_THRESHOLD = 0.363      # OpenCV SFace 官方推荐余弦相似度阈值（越高越相似）
YUNET_SCORE_THRESHOLD = 0.80        # YuNet 人脸检测置信度阈值

# 活体检测参数（防静态照片作弊）
LIVENESS_YAW_DELTA = 0.12           # 鼻眼水平偏转比波动阈值（轻微转头/点头触发）
LIVENESS_EYE_DROP_RATIO = 0.14      # 眼部亮度/边缘波动比例（眨眼触发）
LIVENESS_SPOOF_TIMEOUT = 4.0        # 超过该秒数无任何活体微动则判为疑似静态照片
LIVENESS_PASS_HOLD_SEC = 8.0        # 活体通过后保持有效时长（秒）

# 考勤与采集参数
ATTENDANCE_COOLDOWN_SEC = 30        # 同一人防重复打卡冷却时间（秒）
STRANGER_CAPTURE_COOLDOWN_SEC = 10  # 陌生人抓拍冷却时间（秒）
ENROLL_TARGET_SAMPLES = 20          # 每人自动采集样本张数
ENROLL_INTERVAL_SEC = 0.25          # 采样间隔（秒），方便采集不同微角度

# Web 服务端口
WEB_HOST = "0.0.0.0"
WEB_PORT = 5000


def ensure_dirs():
    for d in (DATA_DIR, FACES_DIR, MODELS_DIR, STRANGERS_DIR, BENCHMARK_DIR):
        d.mkdir(parents=True, exist_ok=True)

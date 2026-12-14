# -*- coding: utf-8 -*-
"""
preprocess.py —— [成员②] CLAHE 自适应光照均衡化预处理 & 中文 HUD 渲染工具
"""
from pathlib import Path
import cv2
import numpy as np

try:
    from PIL import Image, ImageDraw, ImageFont
    HAS_PIL = True
except ImportError:
    HAS_PIL = False


_CLAHE = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
_FONT_CACHE = {}

_FONT_CANDIDATES = [
    # Linux 中文字体（树莓派 / Debian / Ubuntu）
    "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
    "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf",
    # macOS 中文字体
    "/System/Library/Fonts/PingFang.ttc",
    "/System/Library/Fonts/STHeiti Medium.ttc",
    "/System/Library/Fonts/Hiragino Sans GB.ttc",
    # Windows 中文字体
    "C:/Windows/Fonts/msyh.ttc",
    "C:/Windows/Fonts/simhei.ttf",
    # 兜底英文字体
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
]


def apply_clahe_bgr(frame_bgr: np.ndarray) -> np.ndarray:
    """在 LAB 色彩空间仅对亮度通道 L 做 CLAHE 增强，保留自然肤色不偏色。"""
    lab = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2LAB)
    l_chan, a_chan, b_chan = cv2.split(lab)
    l_enh = _CLAHE.apply(l_chan)
    merged = cv2.merge((l_enh, a_chan, b_chan))
    return cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)


def apply_clahe_gray(gray: np.ndarray) -> np.ndarray:
    """对灰度人脸 ROI 做 CLAHE 光照均衡化，提升 LBPH 鲁棒性。"""
    return _CLAHE.apply(gray)


def _get_font(size: int):
    if not HAS_PIL:
        return None
    if size in _FONT_CACHE:
        return _FONT_CACHE[size]
    for path_str in _FONT_CANDIDATES:
        if Path(path_str).exists():
            try:
                font = ImageFont.truetype(path_str, size)
                _FONT_CACHE[size] = font
                return font
            except Exception:
                continue
    font = ImageFont.load_default()
    _FONT_CACHE[size] = font
    return font


def draw_cn_texts(frame_bgr: np.ndarray, items: list) -> np.ndarray:
    """批量绘制中文文本，减少 BGR<->PIL 转换开销。"""
    if not items:
        return frame_bgr

    if not HAS_PIL:
        for text, (x, y), color_bgr, font_size, bg in items:
            safe_txt = text.encode("ascii", errors="ignore").decode("ascii") or "?"
            cv2.putText(
                frame_bgr, safe_txt, (int(x), int(y) + font_size),
                cv2.FONT_HERSHEY_SIMPLEX, max(0.45, font_size / 32.0), color_bgr, 1, cv2.LINE_AA
            )
        return frame_bgr

    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(rgb)
    draw = ImageDraw.Draw(pil_img)

    for text, (x, y), color_bgr, font_size, bg_bgr in items:
        font = _get_font(font_size)
        color_rgb = (int(color_bgr[2]), int(color_bgr[1]), int(color_bgr[0]))
        if bg_bgr is not None:
            bbox = draw.textbbox((x, y), text, font=font)
            pad = 4
            bg_rgb = (int(bg_bgr[2]), int(bg_bgr[1]), int(bg_bgr[0]))
            draw.rectangle(
                [bbox[0] - pad, bbox[1] - 2, bbox[2] + pad, bbox[3] + 2],
                fill=bg_rgb,
            )
        draw.text((x, y), text, font=font, fill=color_rgb)

    return cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)


def save_image_unicode(path: Path, img_bgr: np.ndarray) -> bool:
    """兼容中文路径的安全图像保存。"""
    ext = path.suffix or ".jpg"
    ok, buf = cv2.imencode(ext, img_bgr)
    if not ok:
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(buf.tobytes())
    return True


def read_image_unicode(path: Path):
    """兼容中文路径的安全图像读取，空文件或损坏文件返回 None。"""
    if not path.exists():
        return None
    try:
        raw = path.read_bytes()
    except OSError:
        return None
    if not raw:
        return None
    data = np.frombuffer(raw, dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR)

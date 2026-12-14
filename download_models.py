# -*- coding: utf-8 -*-
"""
download_models.py —— [成员③] 下载 OpenCV 官方深度学习模型（YuNet 人脸检测 + SFace 人脸识别）
"""
import sys
import urllib.request
from pathlib import Path

from config import MODELS_DIR, SFACE_MODEL_PATH, YUNET_MODEL_PATH, ensure_dirs

MODELS = [
    {
        "name": "YuNet 人脸检测模型 (face_detection_yunet_2023mar.onnx)",
        "dest": YUNET_MODEL_PATH,
        "min_bytes": 150_000,
        "urls": [
            "https://ghfast.top/https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx",
            "https://gh-proxy.com/https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx",
            "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx",
        ],
    },
    {
        "name": "SFace 人脸识别模型 (face_recognition_sface_2021dec.onnx)",
        "dest": SFACE_MODEL_PATH,
        "min_bytes": 20_000_000,
        "urls": [
            "https://ghfast.top/https://github.com/opencv/opencv_zoo/raw/main/models/face_recognition_sface/face_recognition_sface_2021dec.onnx",
            "https://gh-proxy.com/https://github.com/opencv/opencv_zoo/raw/main/models/face_recognition_sface/face_recognition_sface_2021dec.onnx",
            "https://github.com/opencv/opencv_zoo/raw/main/models/face_recognition_sface/face_recognition_sface_2021dec.onnx",
        ],
    },
]


def download_file(url: str, dest: Path, min_bytes: int) -> bool:
    tmp = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            ctype = (resp.headers.get("Content-Type") or "").lower()
            if "text/html" in ctype or "application/json" in ctype:
                print(f"    [警告] 响应类型为 {ctype}，疑似代理错误页，切换下一个源...")
                return False
            total = int(resp.headers.get("Content-Length", "0") or "0")
            downloaded = 0
            first_bytes = b""
            with tmp.open("wb") as f:
                while True:
                    chunk = resp.read(65536)
                    if not chunk:
                        break
                    if not first_bytes:
                        first_bytes = chunk[:64]
                    f.write(chunk)
                    downloaded += len(chunk)
                    if total > 0:
                        pct = downloaded * 100.0 / total
                        sys.stdout.write(f"\r    下载进度: {pct:5.1f}% ({downloaded / 1024 / 1024:.1f} / {total / 1024 / 1024:.1f} MB)")
                        sys.stdout.flush()
            print()
        if first_bytes.lstrip().startswith((b"<", b"{")):
            print("    [警告] 文件内容疑似 HTML/JSON 而非 ONNX 二进制，切换下一个源...")
            tmp.unlink(missing_ok=True)
            return False
        if tmp.stat().st_size < min_bytes:
            print(f"    [警告] 文件过小 ({tmp.stat().st_size} bytes)，疑似无效响应，切换下一个源...")
            tmp.unlink(missing_ok=True)
            return False
        tmp.replace(dest)
        return True
    except Exception as exc:
        print(f"\n    [失败] {exc}")
        tmp.unlink(missing_ok=True)
        return False


def main():
    ensure_dirs()
    all_ok = True
    for item in MODELS:
        dest: Path = item["dest"]
        if dest.exists() and dest.stat().st_size >= item["min_bytes"]:
            print(f"[已存在] {item['name']} ({dest.stat().st_size / 1024 / 1024:.2f} MB)")
            continue
        print(f"[准备下载] {item['name']}")
        ok = False
        for url in item["urls"]:
            print(f"  尝试地址: {url}")
            if download_file(url, dest, item["min_bytes"]):
                print(f"  [成功] 已保存至 {dest}")
                ok = True
                break
        if not ok:
            all_ok = False
            print(f"[错误] {item['name']} 所有镜像均下载失败，可手动下载后放至 {MODELS_DIR}")

    if all_ok:
        print("\n✅ 全部深度学习模型已就绪！现在可以启动 python3 app.py")
    else:
        print("\n⚠️ 部分模型未下载成功，系统仍可先使用传统 Haar+LBPH 模式运行。")


if __name__ == "__main__":
    main()

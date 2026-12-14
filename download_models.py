# -*- coding: utf-8 -*-
"""
download_models.py —— [成员③] 下载 OpenCV 官方深度学习模型（YuNet 人脸检测 + SFace 人脸识别）
说明：
  - 前两个下载地址是第三方 GitHub 代理镜像，内容可能被截断、替换成错误页或被篡改，
    因此每个文件都用 SHA256 与 opencv_zoo 仓库 Git LFS 记录的官方指纹核对，不一致就换下一个源。
  - 已存在的模型同样按 SHA256 核对，损坏或版本不对会自动重新下载。
"""
import hashlib
import sys
import urllib.request
from pathlib import Path

from config import MODELS_DIR, SFACE_MODEL_PATH, YUNET_MODEL_PATH, ensure_dirs

ZOO = "github.com/opencv/opencv_zoo/raw/main/models"

# sha256 取自 opencv_zoo 仓库中对应文件的 Git LFS 指针（oid sha256:...）
MODELS = [
    {
        "name": "YuNet 人脸检测模型 (face_detection_yunet_2023mar.onnx)",
        "dest": YUNET_MODEL_PATH,
        "sha256": "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4",
        "path": "face_detection_yunet/face_detection_yunet_2023mar.onnx",
    },
    {
        "name": "SFace 人脸识别模型 (face_recognition_sface_2021dec.onnx)",
        "dest": SFACE_MODEL_PATH,
        "sha256": "0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79",
        "path": "face_recognition_sface/face_recognition_sface_2021dec.onnx",
    },
]

MIRRORS = ["https://ghfast.top/https://", "https://gh-proxy.com/https://", "https://"]


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download_file(url: str, dest: Path, expected_sha256: str) -> bool:
    """下载到 .part 临时文件，边下边算 SHA256，一致才改名为正式文件。"""
    tmp = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    h = hashlib.sha256()
    try:
        with urllib.request.urlopen(req, timeout=30) as resp, tmp.open("wb") as f:
            total = int(resp.headers.get("Content-Length", "0") or "0")
            downloaded = 0
            while True:
                chunk = resp.read(65536)
                if not chunk:
                    break
                f.write(chunk)
                h.update(chunk)
                downloaded += len(chunk)
                if total > 0:
                    pct = downloaded * 100.0 / total
                    sys.stdout.write(f"\r    下载进度: {pct:5.1f}% ({downloaded / 1024 / 1024:.1f} / {total / 1024 / 1024:.1f} MB)")
                    sys.stdout.flush()
        print()
    except Exception as exc:
        print(f"\n    [失败] {exc}")
        tmp.unlink(missing_ok=True)
        return False

    actual = h.hexdigest()
    if actual != expected_sha256:
        print(f"    [警告] SHA256 不一致（得到 {actual[:16]}…，应为 {expected_sha256[:16]}…），丢弃并切换下一个源...")
        tmp.unlink(missing_ok=True)
        return False
    try:
        tmp.replace(dest)
    except OSError as exc:
        print(f"    [失败] 无法写入 {dest}：{exc}")
        tmp.unlink(missing_ok=True)
        return False
    return True


def main():
    ensure_dirs()
    all_ok = True
    for item in MODELS:
        dest: Path = item["dest"]
        if dest.exists():
            if sha256_of(dest) == item["sha256"]:
                print(f"[已存在，校验通过] {item['name']} ({dest.stat().st_size / 1024 / 1024:.2f} MB)")
                continue
            print(f"[校验失败] {item['name']} 本地文件与官方 SHA256 不一致，重新下载")
        print(f"[准备下载] {item['name']}")
        ok = False
        for prefix in MIRRORS:
            url = f"{prefix}{ZOO}/{item['path']}"
            print(f"  尝试地址: {url}")
            if download_file(url, dest, item["sha256"]):
                print(f"  [成功] SHA256 校验通过，已保存至 {dest}")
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

# -*- coding: utf-8 -*-
"""
bench_engine.py —— [成员③] YuNet + SFace 引擎真机测速（给树莓派 5 一键运行）

用法（先停掉 app.py，摄像头同一时间只能被一个程序占用）：
    python3 bench_engine.py                       # 用摄像头连拍 30 帧作为测试图（人坐在镜头前约 1 m）
    python3 bench_engine.py --images data/faces/u001   # 改用已有图片目录

对每种组合（检测分辨率 × 是否 CLAHE）分别计时：
    detect_ms   : YuNet 检测一帧（含 CLAHE 与缩放）——画面里没人时每帧只花这一项
    feature_ms  : 检出人脸的帧上，对最大人脸做 SFace 对齐 + 提 128 维特征的耗时
    total_ms    : 每帧实际总耗时（检测 + 有人脸时的特征），按全部帧统计
每项先预热 5 次，再统计均值和 P95；结果写入 data/benchmark_m3/，并打印汇总表。
"""
import argparse
import csv
import json
import platform
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from camera_stream import AsyncCameraStream, read_pi_cpu_temp
from config import DATA_DIR, FRAME_HEIGHT, FRAME_WIDTH
from engine_yunet import YuNetSFaceRecognizer
from preprocess import apply_clahe_bgr, read_image_unicode

WARMUP = 5


def capture_frames(n: int, timeout_sec: float = 3.0) -> list:
    cam = AsyncCameraStream().start()
    frames, last_id = [], 0
    try:
        time.sleep(1.0)  # 等自动曝光稳定
        last_new = time.perf_counter()
        while len(frames) < n:
            fid, frame = cam.read()
            if frame is not None and fid != last_id:
                frames.append(frame)
                last_id = fid
                last_new = time.perf_counter()
            elif time.perf_counter() - last_new > timeout_sec:
                # 采集线程取帧失败时会一直重试、read() 只返回旧帧，这里不设上限会永远等下去
                raise RuntimeError(f"摄像头 {timeout_sec} 秒没有新帧，请检查排线或是否有其他程序占用摄像头")
            time.sleep(0.05)
    finally:
        cam.stop()
    return frames


def load_images(folder: Path) -> list:
    imgs = []
    for p in sorted(folder.glob("*.jpg")) + sorted(folder.glob("*.png")):
        img = read_image_unicode(p)
        if img is not None:
            imgs.append(cv2.resize(img, (FRAME_WIDTH, FRAME_HEIGHT)) if img.shape[:2] != (FRAME_HEIGHT, FRAME_WIDTH) else img)
    return imgs


def time_config(frames: list, detect_width: int, use_clahe: bool, rounds: int) -> dict:
    eng = YuNetSFaceRecognizer(detect_width=detect_width)
    if not eng.available:
        raise RuntimeError("YuNet/SFace 模型未加载，请先运行 python3 download_models.py")
    det_ms, feat_ms, total_ms, found = [], [], [], 0
    for i in range(WARMUP + rounds * len(frames)):
        frame = frames[i % len(frames)]
        t0 = time.perf_counter()
        img = apply_clahe_bgr(frame) if use_clahe else frame
        faces = eng.detect_raw(img)
        t1 = time.perf_counter()
        if len(faces) > 0:
            best = faces[int(np.argmax(faces[:, 2] * faces[:, 3]))]
            eng.sface.feature(eng.sface.alignCrop(frame, best))  # 与引擎一致：CLAHE 只用于检测，对齐用原图
        t2 = time.perf_counter()
        if i < WARMUP:
            continue
        det_ms.append((t1 - t0) * 1000.0)
        total_ms.append((t2 - t0) * 1000.0)
        if len(faces) > 0:
            found += 1
            feat_ms.append((t2 - t1) * 1000.0)

    def stat(xs):
        return (round(float(np.mean(xs)), 2), round(float(np.percentile(xs, 95)), 2)) if xs else (None, None)

    det_mean, det_p95 = stat(det_ms)
    feat_mean, feat_p95 = stat(feat_ms)
    total_mean, total_p95 = stat(total_ms)
    return {
        "detect_width": detect_width or FRAME_WIDTH,
        "clahe": use_clahe,
        "frames_timed": len(det_ms),
        "face_found_rate": round(found / len(det_ms), 3),
        "detect_ms": det_mean,
        "detect_p95": det_p95,
        "feature_ms": feat_mean,
        "feature_p95": feat_p95,
        "total_ms": total_mean,
        "total_p95": total_p95,
    }


def main():
    ap = argparse.ArgumentParser(description="YuNet + SFace 引擎真机测速")
    ap.add_argument("--images", type=Path, help="改用图片目录（默认用摄像头连拍）")
    ap.add_argument("--frames", type=int, default=30, help="摄像头连拍帧数")
    ap.add_argument("--rounds", type=int, default=3, help="每种组合把全部帧跑几遍")
    ap.add_argument("--widths", default="640,480,320", help="检测分辨率宽度，逗号分隔")
    args = ap.parse_args()

    frames = load_images(args.images) if args.images else capture_frames(args.frames)
    if not frames:
        print("❌ 没有可用的测试帧。")
        return
    print(f"测试帧 {len(frames)} 张，{frames[0].shape[1]}x{frames[0].shape[0]}")

    temp_start = read_pi_cpu_temp()
    rows = []
    for w in [int(x) for x in args.widths.split(",")]:
        for clahe in (False, True):
            r = time_config(frames, 0 if w >= FRAME_WIDTH else w, clahe, args.rounds)
            rows.append(r)
            print(
                f"检测宽 {r['detect_width']:4d} | CLAHE {'开' if clahe else '关'} | 检出率 {r['face_found_rate']:.0%} | "
                f"检测 {r['detect_ms']:6.1f} ms (P95 {r['detect_p95']:6.1f}) | "
                f"特征 {r['feature_ms'] if r['feature_ms'] is not None else '-':>6} ms | 合计 {r['total_ms']:6.1f} ms"
            )
    temp_end = read_pi_cpu_temp()

    out_dir = DATA_DIR / "benchmark_m3"
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    with (out_dir / f"engine_speed_{stamp}.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    env = {
        "time": stamp,
        "machine": platform.machine(),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "opencv": cv2.__version__,
        "cv_threads": cv2.getNumThreads(),
        "source": str(args.images) if args.images else "camera",
        "frames": len(frames),
        "rounds": args.rounds,
        "cpu_temp_start": temp_start,
        "cpu_temp_end": temp_end,
    }
    (out_dir / f"engine_speed_{stamp}.json").write_text(json.dumps(env, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nCPU 温度 {temp_start} → {temp_end} ℃；结果已保存到 {out_dir}")


if __name__ == "__main__":
    main()

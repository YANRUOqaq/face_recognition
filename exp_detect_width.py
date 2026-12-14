# -*- coding: utf-8 -*-
"""
exp_detect_width.py —— [成员③] 检测分辨率实验：先缩小再检测，远处小脸会不会漏检、特征会不会变

做法：把公开数据集（如 LFW，结构 DIR/<人名>/*.jpg）的人脸缩放到指定像素宽度，
随机贴进 640x480 灰色画面，模拟不同距离；分别用原分辨率和缩小后的分辨率检测，统计：
  - det_rate   : 检出率
  - feat_cos   : 检出时，用该分辨率的关键点对齐提取的 SFace 特征，与原分辨率特征的余弦相似度
                 （越接近 1 说明缩小检测对识别几乎无影响）

人脸像素宽度按 IMX219（水平视场约 62°）在 640 宽画面下估算：0.5 m≈170 px，1.0 m≈85 px，1.5 m≈57 px，2 m≈43 px。
用法：python exp_detect_width.py --dataset ../datasets/lfw --out ../m3-results/detect_width
导出模拟距离的数据集（供 calibrate_sface.py --detect-widths 比较识别率）：
     python exp_detect_width.py --dataset ../datasets/lfw --export-dir ../datasets/lfw_canvas85 --export-px 85
"""
import argparse
import csv
import json
import random
from pathlib import Path

import cv2
import numpy as np

from engine_yunet import YuNetSFaceRecognizer
from preprocess import read_image_unicode

CANVAS_W, CANVAS_H = 640, 480


def paste(face_img: np.ndarray, face_px: int, face_fraction: float, rng: random.Random) -> np.ndarray:
    """face_fraction：数据集原图里人脸宽度占图宽的比例（main 中实测）。"""
    scale = face_px / (face_img.shape[1] * face_fraction)
    small = cv2.resize(face_img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    canvas = np.full((CANVAS_H, CANVAS_W, 3), 128, np.uint8)
    h, w = small.shape[:2]
    x = rng.randint(0, CANVAS_W - w)
    y = rng.randint(0, CANVAS_H - h)
    canvas[y:y + h, x:x + w] = small
    return canvas


def largest_feature(eng: YuNetSFaceRecognizer, img: np.ndarray):
    faces = eng.detect_raw(img)
    if len(faces) == 0:
        return None
    best = faces[int(np.argmax(faces[:, 2] * faces[:, 3]))]
    feat = np.asarray(eng.sface.feature(eng.sface.alignCrop(img, best)), np.float32).ravel()
    return feat / np.linalg.norm(feat)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", type=Path, required=True)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--export-dir", type=Path, help="把整个数据集按 --export-px 贴进 640x480 画面后导出，然后退出")
    ap.add_argument("--export-px", type=int, default=85)
    ap.add_argument("--n-images", type=int, default=300)
    ap.add_argument("--face-px", default="170,85,57,43")
    ap.add_argument("--widths", default="480,320")
    ap.add_argument("--seeds", default="0,1,2,3,4")
    args = ap.parse_args()

    face_px_list = [int(x) for x in args.face_px.split(",")]
    widths = [int(x) for x in args.widths.split(",")]
    engines = {0: YuNetSFaceRecognizer(detect_width=0)}
    engines.update({w: YuNetSFaceRecognizer(detect_width=w) for w in widths})
    all_files = sorted(args.dataset.glob("*/*.jpg"))

    # 实测数据集原图里人脸宽度占图宽的比例，用于把人脸缩放到目标像素宽度
    probe = [read_image_unicode(p) for p in all_files[:200]]
    fr = [f[0, 2] / img.shape[1] for img in probe if img is not None and len(f := engines[0].detect_raw(img)) > 0]
    face_fraction = float(np.median(fr))
    print(f"数据集原图人脸宽度占比：中位数 {face_fraction:.3f}")

    if args.export_dir:
        src, dst = args.dataset.resolve(), args.export_dir.resolve()
        if dst == src or src in dst.parents or dst in src.parents:
            ap.error("--export-dir 不能与 --dataset 相同或互相包含，否则会覆盖原始照片")
        if dst.exists() and any(dst.iterdir()):
            ap.error(f"导出目录 {dst} 已存在且非空，请换一个新目录")
        rng = random.Random(0)
        for path in all_files:
            dest = args.export_dir / path.parent.name / path.name
            dest.parent.mkdir(parents=True, exist_ok=True)
            ok, buf = cv2.imencode(".jpg", paste(read_image_unicode(path), args.export_px, face_fraction, rng),
                                   [cv2.IMWRITE_JPEG_QUALITY, 95])
            dest.write_bytes(buf.tobytes())
        print(f"已导出 {len(all_files)} 张到 {args.export_dir}（人脸约 {args.export_px}px，seed=0）")
        return
    if args.out is None:
        ap.error("实验模式需要 --out")

    rows = []
    for seed in [int(s) for s in args.seeds.split(",")]:
        rng = random.Random(seed)
        files = rng.sample(all_files, args.n_images)
        for face_px in face_px_list:
            stats = {w: {"det": 0, "cos": []} for w in [0] + widths}
            for path in files:
                img = read_image_unicode(path)
                canvas = paste(img, face_px, face_fraction, rng)
                ref = largest_feature(engines[0], canvas)
                if ref is not None:
                    stats[0]["det"] += 1
                for w in widths:
                    feat = largest_feature(engines[w], canvas)
                    if feat is not None:
                        stats[w]["det"] += 1
                        if ref is not None:
                            stats[w]["cos"].append(float(feat @ ref))
            for w, s in stats.items():
                rows.append({
                    "seed": seed, "face_px": face_px, "detect_width": w or CANVAS_W,
                    "det_rate": s["det"] / len(files),
                    "feat_cos_mean": float(np.mean(s["cos"])) if s["cos"] else "",
                    "feat_cos_min": float(np.min(s["cos"])) if s["cos"] else "",
                })
            print(f"seed {seed} 人脸 {face_px}px: " + " | ".join(
                f"宽{w or CANVAS_W} 检出 {s['det'] / len(files):.1%}" for w, s in stats.items()))

    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "detect_width_by_seed.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print(f"\n汇总（{len(args.seeds.split(','))} 个种子的均值 ± 标准差）")
    agg = []
    for face_px in face_px_list:
        for w in [CANVAS_W] + widths:
            sub = [r for r in rows if r["face_px"] == face_px and r["detect_width"] == w]
            det = np.array([r["det_rate"] for r in sub])
            cos = np.array([r["feat_cos_mean"] for r in sub if r["feat_cos_mean"] != ""])
            item = {"face_px": face_px, "detect_width": w,
                    "det_mean": det.mean(), "det_std": det.std(ddof=1) if len(det) > 1 else "",
                    "cos_mean": cos.mean() if len(cos) else "", "cos_std": cos.std(ddof=1) if len(cos) > 1 else ""}
            agg.append(item)
            det_txt = f"{item['det_mean']:.1%}" + (f"±{item['det_std']:.1%}" if len(det) > 1 else "")
            if w == CANVAS_W:
                cos_txt = "（基准）"
            elif len(cos):
                cos_txt = f"{item['cos_mean']:.4f}" + (f"±{item['cos_std']:.4f}" if len(cos) > 1 else "")
            else:
                cos_txt = "-"
            print(f"人脸 {face_px:3d}px  检测宽 {w}: 检出 {det_txt}  特征一致性 {cos_txt}")
    with (args.out / "detect_width_agg.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(agg[0].keys()))
        writer.writeheader()
        writer.writerows(agg)
    (args.out / "run_config.json").write_text(json.dumps({**vars(args), "dataset": str(args.dataset), "out": str(args.out),
                                                          "opencv": cv2.__version__, "face_fraction": face_fraction}, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

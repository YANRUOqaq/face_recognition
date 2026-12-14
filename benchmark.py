# -*- coding: utf-8 -*-
"""
benchmark.py —— [成员⑥] 多算法量化对比评测脚本（7:3 划分自动评测 + 对比 CSV & 柱状图 PNG）
"""
import csv
import time
from pathlib import Path
from typing import List, Tuple

import numpy as np

from config import BENCHMARK_DIR, FACES_DIR, ensure_dirs
from preprocess import read_image_unicode
from recognizers import DualFaceEngine, UserRegistry


def simulate_low_light(img_bgr: np.ndarray, gamma: float = 2.4, brightness_scale: float = 0.45) -> np.ndarray:
    """Gamma 暗光仿真，用于测试算法在低照度/逆光场景下的鲁棒性。"""
    inv = np.clip((img_bgr.astype(np.float32) / 255.0) ** gamma * brightness_scale, 0.0, 1.0)
    return (inv * 255.0).astype(np.uint8)


def load_dataset(
    registry: UserRegistry, seed: int = 42
) -> Tuple[List[Tuple[int, np.ndarray]], List[Tuple[int, np.ndarray]], int]:
    """按固定随机种子分层 7:3 拆分训练集与独立测试集，避免时序姿态偏移与数据泄漏。"""
    rng = np.random.default_rng(seed)
    train_set, test_set = [], []
    valid_users = 0
    for uid in sorted(registry.id_to_name.keys()):
        udir = FACES_DIR / f"u{uid:03d}"
        if not udir.exists():
            continue
        paths = sorted(udir.glob("*.jpg"))
        imgs = []
        for p in paths:
            img = read_image_unicode(p)
            if img is not None:
                imgs.append(img)
        if len(imgs) < 4:
            continue
        valid_users += 1
        perm = rng.permutation(len(imgs))
        split = max(1, int(len(imgs) * 0.7))
        for idx in perm[:split]:
            train_set.append((uid, imgs[int(idx)]))
        for idx in perm[split:]:
            test_set.append((uid, imgs[int(idx)]))
    return train_set, test_set, valid_users


def evaluate_config(
    engine: DualFaceEngine,
    samples: List[Tuple[int, np.ndarray]],
    algo: str,
    use_clahe: bool,
    low_light: bool = False,
) -> dict:
    total = len(samples)
    detected = 0
    correct = 0
    latencies = []

    for true_uid, raw_img in samples:
        img = simulate_low_light(raw_img) if low_light else raw_img
        t0 = time.perf_counter()
        faces = engine.recognize(img, algo=algo, use_clahe=use_clahe)
        latencies.append((time.perf_counter() - t0) * 1000.0)
        if faces:
            detected += 1
            main_face = max(faces, key=lambda f: f.bbox[2] * f.bbox[3])
            if main_face.recognized and main_face.user_id == true_uid:
                correct += 1

    avg_ms = float(np.mean(latencies)) if latencies else 0.0
    fps = 1000.0 / avg_ms if avg_ms > 0 else 0.0
    return {
        "samples": total,
        "det_rate": round(detected * 100.0 / total, 1) if total else 0.0,
        "acc_rate": round(correct * 100.0 / total, 1) if total else 0.0,
        "avg_ms": round(avg_ms, 2),
        "fps": round(fps, 1),
    }


def plot_chart(rows: List[dict], out_png: Path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("[提示] 未安装 matplotlib，跳过出图（树莓派运行 sudo apt install -y python3-matplotlib）。")
        return

    labels = [r["method"] for r in rows]
    acc_norm = [r["norm_acc"] for r in rows]
    acc_dark = [r["dark_acc"] for r in rows]
    avg_ms = [r["norm_ms"] for r in rows]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5), dpi=150)
    x = np.arange(len(labels))
    w = 0.34

    b1 = ax1.bar(x - w / 2, acc_norm, w, label="Normal Light", color="#3b82f6")
    b2 = ax1.bar(x + w / 2, acc_dark, w, label="Low Light (Sim)", color="#f59e0b")
    ax1.set_title("Recognition Accuracy Comparison (%)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=9)
    ax1.set_ylim(0, 115)
    ax1.legend()
    ax1.grid(axis="y", linestyle="--", alpha=0.4)
    for bar in list(b1) + list(b2):
        h = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width() / 2, h + 1.5, f"{h:.1f}%", ha="center", va="bottom", fontsize=8)

    palette = ["#64748b", "#0ea5e9", "#8b5cf6", "#10b981"]
    bar_colors = [palette[i % len(palette)] for i in range(len(labels))]
    b3 = ax2.bar(x, avg_ms, 0.45, color=bar_colors)
    ax2.set_title("Average Inference Latency per Frame (ms)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=9)
    max_ms = max(avg_ms) if avg_ms else 10.0
    ax2.set_ylim(0, max(10.0, max_ms * 1.22))
    ax2.grid(axis="y", linestyle="--", alpha=0.4)
    for bar in b3:
        h = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2, h + max_ms * 0.02, f"{h:.1f}ms", ha="center", va="bottom", fontsize=9)

    plt.tight_layout()
    plt.savefig(str(out_png))
    plt.close()
    print(f"📊 对比柱状图已生成: {out_png}")


def main():
    ensure_dirs()
    registry = UserRegistry()
    engine = DualFaceEngine(registry)
    train_set, test_set, valid_users = load_dataset(registry)

    if len(test_set) == 0:
        print("❌ 样本不足！请先运行 app.py，在网页端至少录入 1~2 位同学的人脸样本后再运行本评测。")
        return

    if valid_users < 2:
        print("⚠️ 当前有效用户数不足 2 人，识别准确率仅反映单人阈值通过率，建议至少录入 2 位以上同学以评测区分能力。")

    print(f"已加载数据: 训练集 {len(train_set)} 张, 独立测试集 {len(test_set)} 张 (有效用户 {valid_users} 人)")

    configs = [
        ("Haar+LBPH\n(Baseline)", "haar_lbph", False),
        ("Haar+LBPH\n(+CLAHE)", "haar_lbph", True),
    ]
    if engine.dnn_available:
        configs.append(("YuNet+SFace\n(Raw)", "yunet_sface", False))
        configs.append(("YuNet+SFace\n(+CLAHE)", "yunet_sface", True))
    else:
        print("⚠️ 未检测到 YuNet/SFace ONNX 模型，本次仅评测前两种传统配置。")

    rows = []
    print("\n================ 多算法量化对比评测结果 ================")
    for label, algo, use_clahe in configs:
        # 严格保证每种配置训练与测试预处理一致，避免分布错配
        if algo == "haar_lbph":
            engine.haar_engine.train_from_samples(train_set, persist=False, use_clahe=use_clahe)
        else:
            engine.yunet_engine.train_from_samples(train_set, persist=False, use_clahe=use_clahe)
        norm = evaluate_config(engine, test_set, algo=algo, use_clahe=use_clahe, low_light=False)
        dark = evaluate_config(engine, test_set, algo=algo, use_clahe=use_clahe, low_light=True)
        row = {
            "method": label,
            "norm_det": norm["det_rate"],
            "norm_acc": norm["acc_rate"],
            "norm_ms": norm["avg_ms"],
            "norm_fps": norm["fps"],
            "dark_det": dark["det_rate"],
            "dark_acc": dark["acc_rate"],
        }
        rows.append(row)
        flat_name = label.replace("\n", " ")
        print(
            f"[{flat_name:28s}] 正常光: 检测={norm['det_rate']:5.1f}% 准确={norm['acc_rate']:5.1f}% "
            f"耗时={norm['avg_ms']:5.1f}ms ({norm['fps']:4.1f} FPS) | "
            f"暗光: 检测={dark['det_rate']:5.1f}% 准确={dark['acc_rate']:5.1f}%"
        )

    csv_path = BENCHMARK_DIR / "comparison_report.csv"
    with csv_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["算法配置", "正常光检测率(%)", "正常光准确率(%)", "平均耗时(ms)", "等效FPS", "暗光检测率(%)", "暗光准确率(%)"])
        for r in rows:
            writer.writerow([
                r["method"].replace("\n", " "),
                r["norm_det"], r["norm_acc"], r["norm_ms"], r["norm_fps"], r["dark_det"], r["dark_acc"]
            ])
    print(f"\n📄 对比数据表已保存: {csv_path}")
    plot_chart(rows, BENCHMARK_DIR / "comparison_chart.png")


if __name__ == "__main__":
    main()

"""[成员③] 按每人一个均值模板标定 SFace 阈值。

公开集按人抽样后分开模板图和测试图。真实数据必须分时段采集，
不能拆分同一批连拍。脚本只能检查文件重复，无法判断拍摄时段。
app_before / app_after 复现网页的实际流程：录入建库固定不用 CLAHE（recognizers.py 传 use_clahe_yunet=False），
识别时默认开 CLAHE；before 为修改前引擎（测试图检测和对齐都用 CLAHE 图），after 为修改后（只在检测用）。
模板图在正常光下取最大脸，跳过漏检图，无有效模板的人退出注册集。
每个测试图取最大脸，用 L2 归一化特征与各归一化均值模板点积，
记录前两名（不足两人时第二名留空）。暗光只施加于测试图。
最高分 >= t 才接受。本人被正确接受计 TAR，被接受为他人计 misID，
其余含漏检计 FRR，均除以全部本人图数，三者和为 1。
陌生人被接受计 FAR，分母含漏检，漏检算正确拒绝。真实模式合并
外部陌生人和移除本人模板后重测的留一人分数。
在 0 到 1 每隔 0.001 取点，取首个 FAR 达标点。EER 取 FAR 和 FRR
差值绝对值最小处的两率均值，并列取较小阈值。无定义的统计量留空。
选阈值和报性能分开：每个 seed 按测试照片随机对半分（同一张照片的本人行和留一人
陌生人行落在同一半；同一 seed 下各流程分法相同），t* 只在标定半选出，test_* 列是
t* 用到另一半上的结果。
固定阈值 0.363 不涉及选择，其 TAR/FRR/misID/FAR 用全部数据计算。
"""
import argparse
import csv
import hashlib
import json
import random
import subprocess
from datetime import datetime
from functools import lru_cache
from itertools import product
from pathlib import Path

import cv2
import matplotlib
import numpy as np

matplotlib.use("Agg")
from matplotlib import pyplot as plt

from benchmark import simulate_low_light
from config import SFACE_COSINE_THRESHOLD as BASE
from engine_yunet import YuNetSFaceRecognizer
from preprocess import apply_clahe_bgr, read_image_unicode

GRID = np.arange(1001) / 1000
KEYS = ("pipeline", "condition", "detect_width")
SCORE_FIELDS = "seed pipeline condition detect_width kind true_person image detected top1_person top1_sim top2_sim own_sim".split()
GALLERY_FIELDS = "seed pipeline detect_width person image detected det_score face_w face_h sim_to_template".split()


def parse_args(argv):
    parser = argparse.ArgumentParser(description="标定 SFace 人脸识别阈值")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--dataset", type=Path)
    source.add_argument("--gallery", type=Path)
    parser.add_argument("--probes", type=Path)
    parser.add_argument("--strangers", type=Path)
    parser.add_argument("--out", type=Path, default=Path("data/calibration"))
    for name, default in [("n-enrolled", 20), ("gallery-k", 5), ("max-probes", 10), ("n-strangers", 300)]:
        parser.add_argument("--" + name, type=int, default=default)

    def values(convert):
        return lambda s: list(dict.fromkeys(convert(x.strip()) for x in s.split(",")))

    parser.add_argument("--pipelines", type=values(str), default="raw,clahe_detect,clahe_both")
    parser.add_argument("--conditions", type=values(str), default="normal,dark")
    parser.add_argument("--detect-widths", type=values(int), default="480")  # 与引擎默认一致
    parser.add_argument("--seeds", type=values(int), default="0,1,2,3,4")
    parser.add_argument("--far-targets", type=values(float), default="0.01,0.001")
    args = parser.parse_args(argv)
    if args.dataset and (args.probes or args.strangers) or args.gallery and not args.probes:
        parser.error("请指定公开数据集，或同时指定模板目录和测试目录，可另加陌生人目录")
    if set(args.pipelines) - {"raw", "clahe_detect", "clahe_both", "app_before", "app_after"} or set(args.conditions) - {"normal", "dark"}:
        parser.error("预处理流程或光照条件无效")
    if min(args.detect_widths) < 0 or not all(0 <= t <= 1 for t in args.far_targets):
        parser.error("检测宽度不能为负，误识率目标须在 0 到 1 之间")
    if min(args.gallery_k, args.n_enrolled, args.max_probes) < 1 or args.n_strangers < 0:
        parser.error("注册人数、模板数和测试上限须为正，陌生人数不能为负")
    return args


def images(root):
    return sorted(p for p in root.iterdir() if p.suffix.lower() in (".jpg", ".jpeg") and p.is_file())


def people(root):
    return {d.name: files for d in sorted(root.iterdir()) if d.is_dir() and (files := images(d))}


def splits(args):
    if args.dataset:
        pool = people(args.dataset)
        eligible = [p for p in pool if len(pool[p]) >= args.gallery_k + 2]
        if len(eligible) < args.n_enrolled or len(pool) < args.n_enrolled + args.n_strangers:
            raise ValueError("符合抽样条件的注册人或陌生人不足")
        for seed in args.seeds:
            rng = random.Random(seed)
            gallery, probes = {}, {}
            for person in rng.sample(eligible, args.n_enrolled):
                files = pool[person]
                chosen = rng.sample(files, min(len(files), args.gallery_k + args.max_probes))
                gallery[person] = chosen[:args.gallery_k]
                probes[person] = chosen[args.gallery_k:]
            others = rng.sample([p for p in pool if p not in gallery], args.n_strangers)
            yield seed, gallery, probes, [(p, rng.choice(pool[p])) for p in others]
        return

    print("真实数据已划分，忽略 --seeds，只运行一次。")
    gallery, probes = people(args.gallery), people(args.probes)
    if not gallery or not probes or probes.keys() - gallery.keys():
        raise ValueError("模板和测试目录不能为空，测试人的子目录须对应注册人")
    external = []
    if args.strangers:
        external = [("", f) for f in images(args.strangers)]
        external.extend((p, f) for p, files in people(args.strangers).items() for f in files)

    def digest(path):
        return hashlib.sha256(path.read_bytes()).digest()

    enrolled = {digest(f) for files in gallery.values() for f in files}
    tests = [f for files in probes.values() for f in files] + [f for _, f in external]
    if any(digest(f) in enrolled for f in tests):
        raise ValueError("模板和测试目录含相同文件，请使用跨时段采集的数据")
    yield 0, gallery, probes, external


def normalize(vec):
    norm = float(np.linalg.norm(vec))
    return vec / norm if norm > 1e-6 else None


def extract_feature(engine, img, pipeline):
    """返回单位向量和最大脸检测行，检测专用增强不改变对齐图。"""
    enhanced = img if pipeline == "raw" else apply_clahe_bgr(img)
    faces = engine.detect_raw(enhanced)
    if not len(faces):
        return None, None
    face = faces[np.argmax(faces[:, 2] * faces[:, 3])]
    aligned = engine.sface.alignCrop(enhanced if pipeline == "clahe_both" else img, face)
    return normalize(engine.sface.feature(aligned).flatten()), face.copy()


def feature_reader(engine, pipeline):
    @lru_cache(maxsize=None)
    def read(path, condition):
        img = read_image_unicode(path)
        if img is None:
            raise ValueError("无法读取输入图片")
        if condition == "dark":
            img = simulate_low_light(img)
        return extract_feature(engine, img, pipeline)
    return read


def build_templates(gallery, read, root, meta, rows):
    templates = {}
    for person, files in gallery.items():
        samples = [read(f, "normal") for f in files]
        valid = [v for v, _ in samples if v is not None]
        template = normalize(np.mean(valid, axis=0)) if valid else None
        if template is None:
            print(f"警告：{person} 的模板图全部未检出人脸，已移出注册集。")
        else:
            templates[person] = template
        for path, (vec, face) in zip(files, samples):
            row = dict(meta, person=person, image=path.relative_to(root).as_posix(), detected=face is not None)
            if face is not None:
                row.update(det_score=face[14], face_w=face[2], face_h=face[3])
            if vec is not None and template is not None:
                row["sim_to_template"] = float(vec @ template)
            rows.append(row)
    return templates


def score_probe(templates, sample, person, kind, image, meta):
    vec, face = sample
    row = dict(meta, kind=kind, true_person=person, image=image, detected=face is not None)
    if vec is None:
        return row
    scores = {p: float(vec @ v) for p, v in templates.items()
              if kind != "stranger_lopo" or p != person}
    ranked = sorted(scores, key=scores.get, reverse=True)
    if ranked:
        row.update(top1_person=ranked[0], top1_sim=scores[ranked[0]])
    if len(ranked) > 1:
        row["top2_sim"] = scores[ranked[1]]
    if kind == "genuine":
        row["own_sim"] = scores[person]
    return row


def evaluate(args, templates, probes, external, read, meta):
    rows = []
    for person, files in probes.items():
        if person not in templates:
            continue
        for path in files:
            sample = read(path, meta["condition"])
            image = path.relative_to(args.dataset or args.probes).as_posix()
            rows.append(score_probe(templates, sample, person, "genuine", image, meta))
            if args.gallery and len(templates) > 1:
                rows.append(score_probe(templates, sample, person, "stranger_lopo", image, meta))
    for person, path in external:
        image = path.relative_to(args.dataset or args.strangers).as_posix()
        kind = "stranger" if args.dataset else "stranger_ext"
        rows.append(score_probe(templates, read(path, meta["condition"]), person, kind, image, meta))
    return rows


def metrics(genuine, correct, strangers, thresholds):
    """输入本人最高分、首名是否本人、陌生人最高分和阈值，缺失分数用 NaN。"""
    genuine = np.asarray(genuine, dtype=float)
    correct = np.asarray(correct, dtype=bool)
    strangers = np.asarray(strangers, dtype=float)

    def accepted(scores, total):
        if not total:
            return np.full_like(thresholds, np.nan, dtype=float)
        valid = np.sort(scores[np.isfinite(scores)])
        return (len(valid) - np.searchsorted(valid, thresholds)) / total

    tar = accepted(genuine[correct], len(genuine))
    mis = accepted(genuine[~correct], len(genuine))
    frr = 1 - accepted(genuine, len(genuine))
    return tar, frr, mis, accepted(strangers, len(strangers))


def operating_points(curves, targets):
    tar, frr, _, far = curves
    result = {}
    for target in targets:
        indices = np.flatnonzero(far <= target)
        result[f"t_at_far_{target}"] = GRID[indices[0]] if indices.size else np.nan
        result[f"tar_at_far_{target}"] = tar[indices[0]] if indices.size else np.nan
    i = np.argmin(abs(far - frr))
    result["eer"] = (far[i] + frr[i]) / 2
    result["eer_threshold"] = GRID[i] if np.isfinite(result["eer"]) else np.nan
    return result


def groups(rows):
    return ([r for r in rows if r["kind"] == "genuine"],
            [r for r in rows if r["kind"] != "genuine"])


def curves_for(genuine, strangers):
    return metrics([r.get("top1_sim", np.nan) for r in genuine],
                   [r.get("top1_person") == r["true_person"] for r in genuine],
                   [r.get("top1_sim", np.nan) for r in strangers], GRID)


def calibration_images(rows, seed):
    """按照片对半分：返回标定半的照片集合。同一张照片的所有行（本人与留一人陌生人）在同一半。"""
    images = sorted({r["image"] for r in rows})
    random.Random(seed).shuffle(images)
    return set(images[:len(images) // 2])


def halves(rows, cal_images):
    """返回 (标定半, 测试半)。"""
    return [r for r in rows if r["image"] in cal_images], [r for r in rows if r["image"] not in cal_images]


def summarize(rows, meta, targets):
    g, s = groups(rows)
    curves = curves_for(g, s)
    summary = dict(meta, n_genuine=len(g), n_strangers=len(s))
    for name, group in [("genuine", g), ("stranger", s)]:
        summary[name + "_detection_rate"] = np.mean([r["detected"] for r in group]) if group else np.nan
    for name, curve in zip(("TAR", "FRR", "misID", "FAR"), curves):
        summary[name] = curve[round(BASE * 1000)]
    eer = operating_points(curves, [])
    summary["eer"], summary["eer_threshold"] = eer["eer"], eer["eer_threshold"]
    cal_images = calibration_images(rows, meta["seed"])
    (g_cal, g_test), (s_cal, s_test) = halves(g, cal_images), halves(s, cal_images)
    cal_points = operating_points(curves_for(g_cal, s_cal), targets)
    test_tar, _, test_mis, test_far = curves_for(g_test, s_test)
    for target in targets:
        t = cal_points[f"t_at_far_{target}"]
        summary[f"t_at_far_{target}"] = t
        i = round(t * 1000) if np.isfinite(t) else None
        for name, curve in (("TAR", test_tar), ("misID", test_mis), ("FAR", test_far)):
            summary[f"test_{name}_at_far_{target}"] = curve[i] if i is not None else np.nan
    return summary


def aggregate(summaries):
    result = {}
    for row in summaries:
        key = tuple(row[k] for k in KEYS)
        result.setdefault(key, []).append(row)
    for key, rows in result.items():
        agg = dict(zip(KEYS, key))
        for name in rows[0]:
            if name in KEYS or name == "seed":
                continue
            values = np.array([r[name] for r in rows])
            values = values[np.isfinite(values)]
            agg[name + "_mean"] = values.mean() if values.size else np.nan
            agg[name + "_std"] = values.std(ddof=1) if values.size > 1 else np.nan
        result[key] = agg
    return result


def write_csv(path, rows, fields):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: "" if isinstance(v, float) and np.isnan(v) else v for k, v in row.items()})


def plot(args, pooled, aggregates):
    target = args.far_targets[0]
    for condition, width in product(args.conditions, args.detect_widths):
        fig, ax = plt.subplots()
        for pipeline in args.pipelines:
            key = pipeline, condition, width
            g, s = groups(pooled[key])
            _, frr, _, far = curves_for(g, s)
            line, = ax.plot(GRID, far, label=pipeline + " FAR")
            ax.plot(GRID, frr, "--", color=line.get_color(), label=pipeline + " FRR")
            hist, panel = plt.subplots()
            for group, field, label in [(g, "own_sim", "Genuine"), (s, "top1_sim", "Stranger")]:
                panel.hist([r[field] for r in group if field in r], bins=np.linspace(-1, 1, 81),
                           alpha=0.6, label=label)
            panel.axvline(BASE, color="black", linestyle="--", label=f"Baseline {BASE}")
            t = aggregates[key][f"t_at_far_{target}_mean"]
            if np.isfinite(t):
                panel.axvline(t, color="red", label=f"Mean t* (FAR <= {target}): {t:.3f}")
            panel.set(xlabel="Cosine similarity", ylabel="Count", title=f"{pipeline} / {condition} / w={width}")
            panel.legend()
            hist.savefig(args.out / f"hist_{pipeline}_{condition}_w{width}.png")
            plt.close(hist)
        ax.set(xlim=(0, 1), xlabel="Threshold", ylabel="Rate", title=f"{condition} / w={width}")
        ax.legend()
        fig.savefig(args.out / f"far_frr_{condition}_w{width}.png")
        plt.close(fig)


def git_commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=Path(__file__).parent,
                                       stderr=subprocess.DEVNULL, text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        return ""


def main(argv=None):
    args = parse_args(argv)
    config = dict(args=vars(args), opencv=cv2.__version__, numpy=np.__version__,
                  git_commit=git_commit(), start_time=datetime.now().astimezone().isoformat())
    args.out.mkdir(parents=True, exist_ok=True)
    plans = list(splits(args))
    gallery_rows, scores, summaries, pooled = [], [], [], {}
    for width in args.detect_widths:
        engine = YuNetSFaceRecognizer(detect_width=width)
        if not engine.available:
            raise RuntimeError("人脸模型未就绪")
        for pipeline in args.pipelines:
            # app_before / app_after：模板按网页录入方式（不用 CLAHE），测试图按识别方式（开 CLAHE）
            probe_pipeline = {"app_before": "clahe_both", "app_after": "clahe_detect"}.get(pipeline, pipeline)
            read = feature_reader(engine, probe_pipeline)
            gallery_read = feature_reader(engine, "raw") if pipeline in ("app_before", "app_after") else read
            for seed, gallery, probes, external in plans:
                meta = dict(seed=seed, pipeline=pipeline, detect_width=width)
                templates = build_templates(gallery, gallery_read, args.dataset or args.gallery, meta, gallery_rows)
                for condition in args.conditions:
                    print(f"标定中：宽度 {width}，{pipeline}，种子 {seed}，{condition}，模板 {len(templates)}", flush=True)
                    info = dict(meta, condition=condition)
                    rows = evaluate(args, templates, probes, external, read, info)
                    scores.extend(rows)
                    pooled.setdefault((pipeline, condition, width), []).extend(rows)
                    summaries.append(summarize(rows, info, args.far_targets))
    agg = aggregate(summaries)
    write_csv(args.out / "scores.csv", scores, SCORE_FIELDS)
    write_csv(args.out / "gallery_samples.csv", gallery_rows, GALLERY_FIELDS)
    write_csv(args.out / "summary.csv", summaries, list(summaries[0]))
    write_csv(args.out / "summary_agg.csv", agg.values(), list(next(iter(agg.values()))))
    plot(args, pooled, agg)
    config["end_time"] = datetime.now().astimezone().isoformat()
    (args.out / "run_config.json").write_text(json.dumps(config, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    print(f"流程 光照 宽度 | 0.363 下 TAR FRR misID FAR | 标定半选出的 t*(FAR<={args.far_targets[0]}) | 测试半在 t* 下 TAR FAR | EER（均值±样本标准差）")
    for key, row in agg.items():
        cells = []
        for name in ("TAR", "FRR", "misID", "FAR", f"t_at_far_{args.far_targets[0]}",
                     f"test_TAR_at_far_{args.far_targets[0]}", f"test_FAR_at_far_{args.far_targets[0]}", "eer"):
            mean, std = row[name + "_mean"], row[name + "_std"]
            value = f"{mean:.4f}" if np.isfinite(mean) else "-"
            cells.append(value + (f"±{std:.4f}" if np.isfinite(std) else ""))
        print(*key, *cells)


if __name__ == "__main__":
    main()

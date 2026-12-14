"""[成员③] 标定指标、模板一致性及两种数据来源的端到端测试。"""
import csv
import json

import cv2
import numpy as np
import pytest

import calibrate_sface as cal


def test_metrics():
    curves = cal.metrics([0.9, 0.6, 0.4, np.nan], [True, False, True, False],
                         [0.7, 0.3, 0.2, np.nan], cal.GRID)
    np.testing.assert_allclose([c[400] for c in curves], [0.5, 0.25, 0.25, 0.25])
    points = cal.operating_points(curves, [0.25, 0.01])
    assert points == pytest.approx({"t_at_far_0.25": 0.301, "tar_at_far_0.25": 0.5,
                                    "t_at_far_0.01": 0.701, "tar_at_far_0.01": 0.25,
                                    "eer": 0.25, "eer_threshold": 0.301})


def test_unattainable_target():
    curves = cal.metrics([0.8], [True], [1.0], cal.GRID)
    assert np.isnan(cal.operating_points(curves, [0.01])["t_at_far_0.01"])


def test_repeated_gallery(tmp_path):
    for folder in ("录入", "打卡"):
        path = tmp_path / folder / "u001"
        path.mkdir(parents=True)
        (path / "1.jpg").write_bytes(b"same")
    args = cal.parse_args(["--gallery", str(tmp_path / "录入"), "--probes", str(tmp_path / "打卡")])
    with pytest.raises(ValueError, match="相同文件"):
        list(cal.splits(args))


@pytest.mark.parametrize("pipeline,clahe", [("raw", False), ("clahe_detect", True)])
def test_template(engine, face_img, tmp_path, pipeline, clahe):
    imgs = [face_img, cv2.flip(face_img, 1), cv2.convertScaleAbs(face_img, alpha=0.8)]
    samples = [(1, img) for img in imgs]
    assert engine.train_from_samples(samples, persist=False, use_clahe=clahe) == 1
    gallery = {tmp_path / str(i): img for i, img in enumerate(imgs)}

    def read(path, condition):
        assert condition == "normal"
        return cal.extract_feature(engine, gallery[path], pipeline)

    template = cal.build_templates({"u001": list(gallery)}, read, tmp_path, {}, [])["u001"]
    assert template @ engine.embeddings[1].ravel() > 0.9999


def read_rows(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


@pytest.mark.parametrize("public", [True, False])
def test_end_to_end(models, face_img, tmp_path, public):
    out = tmp_path / "结果"

    def save(folder, index):
        path = tmp_path / folder / f"{index}.jpg"
        path.parent.mkdir(parents=True, exist_ok=True)
        img = cv2.convertScaleAbs(face_img, alpha=1 - index * 0.03)
        ok, data = cv2.imencode(".jpg", img)
        assert ok
        path.write_bytes(data.tobytes())

    if public:
        for person in ("u001", "u002", "u003"):
            for i in range(3):
                save("公开/" + person, i)
        args = ["--dataset", str(tmp_path / "公开"), "--n-enrolled", "2", "--gallery-k", "1",
                "--n-strangers", "1"]
    else:
        for person in ("u001", "u002"):
            save("录入/" + person, 0)
            save("打卡/" + person, 1)
        save("陌生", 2)
        save("陌生/组", 3)
        args = ["--gallery", str(tmp_path / "录入"), "--probes", str(tmp_path / "打卡"),
                "--strangers", str(tmp_path / "陌生")]
    cal.main(args + ["--seeds", "0,1", "--out", str(out)])
    config = json.loads((out / "run_config.json").read_text(encoding="utf-8"))
    assert config["start_time"] <= config["end_time"]
    for condition in ("normal", "dark"):
        assert (out / f"far_frr_{condition}_w480.png").stat().st_size
        for pipeline in ("raw", "clahe_detect", "clahe_both"):
            assert (out / f"hist_{pipeline}_{condition}_w480.png").stat().st_size
    summaries = read_rows(out / "summary.csv")
    assert len(summaries) == (12 if public else 6)
    for row in summaries:
        assert sum(float(row[k]) for k in ("TAR", "FRR", "misID")) == pytest.approx(1)
        assert int(row["n_strangers"]) == (1 if public else 4)
    agg = read_rows(out / "summary_agg.csv")
    assert len(agg) == 6
    assert all(bool(r["TAR_std"]) == public for r in agg)
    gallery = read_rows(out / "gallery_samples.csv")
    assert len(gallery) == (12 if public else 6)
    scores = read_rows(out / "scores.csv")
    if public:
        used = {(r["seed"], r["image"]) for r in gallery}
        assert all((r["seed"], r["image"]) not in used for r in scores)
    else:
        assert {r["kind"] for r in scores} == {"genuine", "stranger_lopo", "stranger_ext"}
        for r in scores:
            if r["kind"] == "stranger_lopo":
                assert r["true_person"] != r["top1_person"]
                assert not r["own_sim"] and not r["top2_sim"]


def test_threshold_chosen_on_calibration_half():
    """t* 只由标定半决定；测试半的指标是把 t* 用到另一半上的结果。"""
    rng = np.random.default_rng(0)
    rows = [dict(kind="genuine", true_person="a", image=f"g{i}", detected=True, top1_person="a", top1_sim=float(x))
            for i, x in enumerate(rng.uniform(0.4, 0.9, 40))]
    # 同一张照片的留一人陌生人行（与本人行同名）必须与本人行落在同一半
    rows += [dict(kind="stranger_lopo", true_person="a", image=f"g{i}", detected=True, top1_person="b",
                  top1_sim=float(x)) for i, x in enumerate(rng.uniform(0.0, 0.5, 40))]
    rows += [dict(kind="stranger_ext", true_person="", image=f"s{i}", detected=True, top1_person="a",
                  top1_sim=float(x)) for i, x in enumerate(rng.uniform(0.0, 0.5, 200))]
    meta = dict(seed=3, pipeline="raw", condition="normal", detect_width=0)
    summary = cal.summarize(rows, meta, [0.01])

    g, s = cal.groups(rows)
    cal_images = cal.calibration_images(rows, 3)
    (g_cal, g_test), (s_cal, s_test) = cal.halves(g, cal_images), cal.halves(s, cal_images)
    cal_side = {r["image"] for r in g_cal + s_cal}
    test_side = {r["image"] for r in g_test + s_test}
    assert cal_side.isdisjoint(test_side)
    expected_t = cal.operating_points(cal.curves_for(g_cal, s_cal), [0.01])["t_at_far_0.01"]
    assert summary["t_at_far_0.01"] == pytest.approx(expected_t)
    tar, _, _, far = cal.curves_for(g_test, s_test)
    i = round(expected_t * 1000)
    assert summary["test_TAR_at_far_0.01"] == pytest.approx(tar[i])
    assert summary["test_FAR_at_far_0.01"] == pytest.approx(far[i])

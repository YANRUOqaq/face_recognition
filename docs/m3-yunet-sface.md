# 岗位③ YuNet + SFace 深度学习引擎：改动、工具与实验记录

## 改了什么

| 文件 | 改动 |
|---|---|
| `engine_yunet.py` | ① CLAHE 只用于 YuNet 检测，SFace 对齐与提特征始终用原图（录入建库与识别口径一致，不受网页 CLAHE 开关影响）；② 新增 `detect_width`（默认 480）：宽于它的画面先缩小再检测，坐标换算回原图 |
| `download_models.py` | 用 opencv_zoo 仓库 Git LFS 记录的 SHA256 校验下载文件和已存在文件，不一致就换下一个镜像源（前两个源是第三方代理） |
| `calibrate_sface.py`（新） | 阈值标定：按"每人一个均值模板 vs 一帧"的系统真实匹配方式，统计本人/陌生人相似度分布、各阈值下的错误率 |
| `exp_detect_width.py`（新） | 检测分辨率实验：把人脸缩到不同像素宽度贴进 640x480 画面，比较检出率与特征一致性 |
| `bench_engine.py`（新） | 树莓派真机测速：不同检测分辨率 × CLAHE 开关下的检测、提特征、每帧总耗时 |
| `tests/`（新） | pytest 单元测试（19 项） |

## 怎么运行

```bash
python3 download_models.py                 # 下载并校验模型
python3 -m pytest -q                       # 单元测试；设置 M3_FACE_IMG=<一张单人正脸图> 时跑全部 19 项
python3 bench_engine.py                    # 树莓派测速（先停掉 app.py），结果在 data/benchmark_m3/
python3 calibrate_sface.py --gallery data/faces --probes <跨时段补拍目录> --out data/calibration
```

小组真实数据标定时，`--probes` 必须是**另一时间、另一光线**补拍的照片（目录结构与 `data/faces` 相同：`u001/`、`u002/`…），不能拿录入时同一次连拍的 20 张拆开用：相邻帧几乎相同，结果会虚高。脚本会做留一人法：轮流把一个人移出模板库，当作陌生人测试。

## 实验结果（公开数据集 LFW，本机 OpenCV 4.10）

统一口径：每人取 5 张图建均值模板，其余作测试；从未注册的人中抽 1000 人各 1 张作陌生人。阈值只在一半数据上选，另一半报告该阈值下的指标。表中为多个随机种子的均值 ± 标准差。

### 1. 阈值要随注册人数调整

| 注册人数 | 0.363 下陌生人误识率 | 0.363 下正确识别率 | 误识率 ≤1% 所需阈值 | 该阈值下另一半数据的正确识别率 |
|---|---|---|---|---|
| 6 人（10 个种子） | 0.94% ± 0.35% | 100% | 0.366 ± 0.018 | 100% |
| 50 人（5 个种子） | 7.90% ± 0.45% | 99.23% ± 0.41% | 0.419 ± 0.010 | 99.27% ± 0.64% |

（正常光照、不做 CLAHE。结果文件在作者本机 `m3-results/lfw_n50_v2`、`lfw_n6_v2`，未提交，可用下方命令复现。）注册的人越多，陌生人"碰巧最像某个人"的最高分越高。小组 6 人演示用官方阈值 0.363 合适；推广到 50 人左右的班级，阈值应提到约 0.42。

### 2. CLAHE 只用于检测（本次修改）

网页的实际流程是：录入建库时不用 CLAHE（`recognizers.py` 固定传 `use_clahe_yunet=False`），识别时默认开 CLAHE。标定脚本用 `app_before`（修改前引擎）和 `app_after`（修改后引擎）复现这一流程。50 人库，5 个种子，同一种子下配对比较：

- 修改后 vs 修改前：暗光（gamma 2.4 仿真）下，0.363 处陌生人误识率从 6.02% 降到 3.32%（差 −2.70 ± 0.63 个百分点，5 个种子都下降），正确识别率差 −0.19 ± 0.17 个百分点；正常光下无可测差别；各自重新标定阈值后识别率持平。
- 修改后 vs 完全不用 CLAHE：暗光下 0.363 处正确识别率高 0.57 ± 0.32 个百分点（5 个种子都更高），等错误率低 0.59 ± 0.46 个百分点；正常光无可测差别。
- 只在检测用 CLAHE vs 检测和对齐都用 CLAHE（建库与识别同一流程）：0.363 下陌生人误识率正常光低 8.96 ± 1.69 个百分点、暗光低 6.20 ± 1.50 个百分点（5 个种子同方向）。对齐用增强图会把陌生人的相似度整体抬高。

### 3. 检测分辨率（默认 480 的依据）

LFW 人脸缩放后贴入 640x480 画面，5 个种子 × 300 张：

| 人脸宽度（约对应距离） | 640 检出率 | 480 检出率 | 320 检出率 |
|---|---|---|---|
| 170 px（0.5 m） | 100% | 100% | 100% |
| 85 px（1 m） | 100% | 100% | 100% |
| 57 px（1.5 m） | 100% | 99.9% | 99.9% |
| 43 px（2 m） | 100% | 99.9% | 96.4% |

人脸 85 px 时，缩小检测与原分辨率的识别率、等错误率差异都在种子波动以内（480：正确识别率差 −0.13 ± 0.17 个百分点；320：0.00 ± 0.23 个百分点）。本机（x86 虚拟机，OpenCV 4.10，85 px 人脸的 640x480 画面，CLAHE 关）检测耗时：640 宽 13.1 ms，480 宽 7.5 ms，320 宽 3.1 ms；每帧总耗时（检测 + 提特征）23.8 / 17.9 / 12.7 ms。树莓派上的真实耗时待 `bench_engine.py` 实测。

复现命令（LFW 需先整理成 `lfw/<人名>/*.jpg`）：

```bash
python3 calibrate_sface.py --dataset lfw --n-enrolled 50 --n-strangers 1000 --seeds 0,1,2,3,4 \
    --pipelines raw,clahe_detect,clahe_both,app_before,app_after --out data/calibration/n50
python3 calibrate_sface.py --dataset lfw --n-enrolled 6 --n-strangers 1000 --seeds 0,1,2,3,4,5,6,7,8,9 \
    --pipelines raw,clahe_detect,clahe_both,app_before,app_after --out data/calibration/n6
python3 exp_detect_width.py --dataset lfw --out data/detect_width
python3 exp_detect_width.py --dataset lfw --export-dir lfw_canvas85 --export-px 85
python3 calibrate_sface.py --dataset lfw_canvas85 --n-enrolled 50 --n-strangers 1000 --seeds 0,1,2,3,4 \
    --pipelines raw --conditions normal --detect-widths 0,480,320 --out data/calibration/canvas85
```

## 局限与待做

- LFW 是网络新闻照片，与 IMX219 实拍有差异；以上阈值结论需要用小组真实数据（`--gallery/--probes` 模式）复核。
- 暗光是 gamma 仿真（与岗位⑥ `benchmark.py` 同一函数），不是真实暗光照片。
- 录入质量筛选（模糊、小脸）和"第一名与第二名分差"判断暂不加：要先看真实录入数据里 `gallery_samples.csv` 的每张样本与模板的相似度，确有坏帧再加。
- 树莓派测速、真实数据标定需要在组长的树莓派上运行。

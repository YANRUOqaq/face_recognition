# 基于树莓派 5 的智能人脸考勤与多算法对比 Web 终端 —— 6 人小组项目方案与 Git 协作开发指南

> **课程任务**：《嵌入式系统》实验三（小组共同完成部分，6 人协作）  
> **硬件平台**：Raspberry Pi 5（4 GB / Debian 13 Trixie 64-bit）+ Sony IMX219 8MP CSI 摄像头（77° FOV，15Pin 转 22Pin，已实测点亮并跑通 OpenCV 4.10）  
> **技术栈**：Python 3 + Picamera2 + OpenCV 4.10（含 contrib & DNN）+ Flask + Pillow + Matplotlib  
> **协作方式**：Git 仓库按模块分分支并行开发 + 共享文档每人填写对应模块报告  
> **重要说明**：**不需要 6 个人抢 1 个树莓派！** 除真机最终联调外，所有算法、Web 与评测模块均支持在个人 Windows/Mac 笔记本摄像头上独立开发和运行。

---

## 一、我们要做什么？（项目整体思路与最终成品效果）

本项目不是简单的“打开摄像头画个人脸框”，而是一个完整、可直接演示的**嵌入式边缘智能视觉考勤与算法对比终端**。

树莓派 5 接上 CSI 摄像头启动后，同局域网下任意电脑或手机浏览器打开 `http://verapi:5000`，即可实时操作整个系统：

1. **实时高清视频流与状态 HUD（左侧主屏）**
   - 树莓派 5 使用 `Picamera2` 多线程异步采集 IMX219 画面，在浏览器端低延迟流畅显示；
   - 实时框选人脸，标注**中文姓名 / 陌生人警告**、**置信度/相似度分数**、**活体校验状态**；
   - 画面顶部实时叠加系统状态条：**当前算法模式、实时 FPS、单帧推理耗时（ms）、树莓派 CPU 温度**。
2. **传统算法 vs 深度学习算法一键热切换（核心对比亮点）**
   - **传统基线算法**：`Haar 级联检测 + LBPH 识别`（对标老师旧案例，额外支持一键开关 **CLAHE 自适应光照均衡化**，现场对比暗光增强前后的差异）；
   - **深度学习升级算法**：OpenCV 4.10 原生 DNN 模型 **`YuNet`（人脸检测 + 5 点关键点）+ `SFace`（关键点仿射对齐 + 128 维深度特征余弦匹配）**；
   - 网页点一下按钮即可实时切换算法，直观对比两种路线的速度、侧脸鲁棒性和抗暗光能力。
3. **双因子活体防照片作弊检测（扩展 AI 加分项）**
   - 识别到白名单人员后，要求真人完成 **眨眼** 或 **轻微摇头（3D 鼻眼偏转比变化）** 才放行打卡；
   - 若拿手机照片对着镜头持续超过 4 秒无任何活体微动，立刻红框拦截并提示 **`疑似照片攻击`**。
4. **在线录入、考勤导出与陌生人安防留档（右侧控制台）**
   - 网页输入姓名点击「开始自动采集」，自动连拍 20 张多角度样本并**同步训练 LBPH 和 SFace 两套模型**；
   - 考勤记录带 30 秒防重复打卡冷却，自动写入 `CSV`（支持一键导出 Excel 可直接打开的中文表格）；
   - 陌生人自动抓拍留档至 `data/strangers/`；网页自带 **「📸 保存报告截图」** 按钮，一键留存高清实验图。
5. **一键多算法量化对比评测（直接给报告出表格与柱状图）**
   - 独立评测脚本按严格 **7:3 拆分训练/测试集**，自动对比 3 组配置（`Haar+LBPH基线` / `Haar+LBPH+CLAHE` / `YuNet+SFace`）在 **正常光照** 与 **模拟低照度暗光** 下的检测率、识别准确率、平均耗时（ms）与等效 FPS，直接导出 CSV 表格与 Matplotlib 对比柱状图。

---

## 二、为什么这套方案稳拿高分？（精准对应老师全部评分要求）

| 老师实验要求 | 本项目的对应实现 | 得分亮点 |
| :--- | :--- | :--- |
| **A. 必须完成的基本实验**：CSI 摄像头 + OpenCV 人脸识别 | IMX219 CSI 摄像头 + `Haar+LBPH` 与 `YuNet+SFace` 双识别引擎 | 完整覆盖必做项，一次录入同步支持双引擎 |
| **B. 扩展部分（加分项）**：其他算法实现视频图像 AI 识别 | ① 深度学习模型 `YuNet+SFace`；② **双因子活体防照片作弊检测**；③ 多算法多光照量化对比评测 | 既有深度神经网络又有真实防伪演示，技术含量足 |
| **标黄必查 ①**：说明与案例程序的差异 | ① 摒弃 2020 老教程 3 小时源码编译和已废弃的 `raspistill`，重构为树莓派 5 `Picamera2 + OpenCV 4.10`；② 多线程异步采集；③ CLAHE 暗光增强；④ 传统 vs 深度学习双引擎热切换与量化评测；⑤ 活体防作弊 + Web 实时监控终端 | 差异点清晰硬核，有实测数据与对比图支撑 |
| **标黄必查 ②**：标注 6 人小组成员分工 | **6 人每人独占独立代码文件与 Git 分支**，提交记录可查，报告每人写对应章节 | 分工完全均衡、零划水、零合并冲突 |

---

## 三、系统总体架构与统一代码结构（零冲突设计）

### 3.1 系统数据流架构图

```mermaid
flowchart LR
    M1["成员① 硬件与采集<br/>config.py<br/>camera_stream.py"] --> M2A["成员② 图像增强<br/>preprocess.py"]
    M2A --> M2B["成员② 传统引擎<br/>engine_haar.py<br/>Haar + LBPH"]
    M2A --> M3["成员③ 深度学习引擎<br/>engine_yunet.py<br/>YuNet + SFace"]
    M2B & M3 -->|"统一返回 FaceResult"| M4["成员④ 扩展AI活体防伪<br/>liveness.py<br/>3D偏转比 + 眨眼检测"]
    M4 --> M5["成员⑤ 考勤与Web控制台<br/>attendance.py / app.py<br/>templates/index.html"]
    M2B & M3 --> M6["成员⑥ 量化对比评测与联调<br/>benchmark.py<br/>多场景测试 + 图表 + 统稿"]
```

### 3.2 仓库文件与 6 人所有权映射（每人改不同文件，不冲突！）

```text
face_attendance_pi5/
├── config.py              # [成员①] 全局参数配置（分辨率、阈值、冷却时间、路径）
├── camera_stream.py       # [成员①] Picamera2 多线程异步采集 + PC 摄像头兼容 + CPU 温度监控
├── preprocess.py          # [成员②] LAB-CLAHE 光照增强 + Pillow 中文绘制 + 安全文件读写
├── engine_haar.py         # [成员②] 传统算法引擎：Haar 级联检测 + LBPH 训练与识别
├── download_models.py     # [成员③] 自动下载 YuNet / SFace 官方 ONNX 模型（含国内镜像）
├── engine_yunet.py        # [成员③] 深度学习引擎：YuNet 检测(含5点关键点) + SFace 特征匹配
├── recognizers.py         # [公共调度层] UserRegistry + DualFaceEngine（统一调度成员②与③）
├── liveness.py            # [成员④] 扩展 AI：双因子活体防照片作弊检测（3D 偏转 + 眨眼 FSM）
├── attendance.py          # [成员⑤] 考勤记录 CSV 持久化 + 30s 防重冷却 + 陌生人自动抓拍
├── app.py                 # [成员⑤] 主控推理线程 + Flask REST API + MJPEG 实时推流
├── templates/
│   └── index.html         # [成员⑤] Web 实时监控控制台页面（纯原生 HTML/CSS/JS，离线可用）
├── benchmark.py           # [成员⑥] 7:3 划分自动评测脚本（生成 CSV 对比表与柱状图 PNG）
├── requirements.txt       # PC 端本地调试 Python 依赖清单
├── .gitignore             # 忽略大体积 ONNX 模型与个人隐私照片，防止误推送
└── 项目方案与6人Git协作指南.md
```

### 3.3 全组统一的数据接口契约（合并代码的“粘合剂”）

所有检测与识别模块（成员②的 `engine_haar.py`、成员③的 `engine_yunet.py`）统一输出以下 `FaceResult` 对象，供成员④（活体）、成员⑤（Web/考勤）和成员⑥（评测）直接消费：

```python
@dataclass
class FaceResult:
    bbox: Tuple[int, int, int, int]          # 人脸框 (x, y, w, h)
    name: str = "陌生人"                      # 识别姓名 / "陌生人" / "未建库"
    user_id: Optional[int] = None            # 注册用户整数 ID
    score: float = 0.0                       # LBPH: 距离(越小越像)；SFace: 余弦相似度(越大越像)
    score_text: str = ""                     # 画面显示文本，如 "sim=0.61" / "dist=45.2"
    recognized: bool = False                 # 是否匹配为已注册用户
    landmarks: Optional[np.ndarray] = None   # YuNet 5 点关键点 shape=(5, 2): 右眼/左眼/鼻尖/右嘴/左嘴
    raw_face: Optional[np.ndarray] = None    # YuNet 原始行向量（供 SFace alignCrop 对齐使用）
```

---

## 四、6 人详细认领板块与具体实现思路

> 请大家仔细阅读以下 6 个岗位，在群里接龙认领最适合自己的板块（**1 人 1 岗**，每个岗位都对应明确的 **代码文件 + Git 分支 + 共享文档报告章节**）。

---

### 岗位 ①：硬件底层适配与异步采集框架工程师
* **负责文件**：`config.py`、`camera_stream.py`
* **Git 分支**：`feat/m1-camera`
* **难度与技能**：⭐⭐⭐（熟悉树莓派 Linux / Python 多线程）
* **为什么需要这个板块**：
  - 树莓派 5 新系统已废弃旧教程的 `raspistill`，且第三方 IMX219 模块需手动在 `config.txt` 配置设备树覆盖；同时，单线程串行取帧与推理会导致视频严重卡顿。
* **详细实现步骤**：
  1. **CSI 硬件与驱动配置**：在树莓派 5 上通过 `/boot/firmware/config.txt` 设置 `camera_auto_detect=0` 与 `dtoverlay=imx219`，用 `rpicam-hello --list-cameras` 与 `rpicam-still` 完成 IMX219 8MP 硬件联调并保留验证截图。
  2. **Picamera2 零拷贝取帧**：配置 `main={"size": (640, 480), "format": "RGB888"}`（官方手册规范：`RGB888` 内存序直接为 OpenCV `BGR`，免去通道转换耗时）。
  3. **多平台兼容封装**：自动检测是否有 `picamera2`；在组员的 Windows/Mac 电脑上自动回退为 `cv2.VideoCapture(0)`，保证全组零障碍本地开发。
  4. **异步采集线程与硬件监控**：实现 `AsyncCameraStream` 后台守护线程持续抓取最新帧，用 `threading.Lock` 保障线程安全；统计真实采集帧率 `capture_fps`，并通过 `/sys/class/thermal/thermal_zone0/temp` 实时读取树莓派 5 CPU 温度。
* **对应共享报告章节**：(1) 实验器材参数（树莓派 5 + IMX219 传感器详细参数）+ 硬件接线与驱动排错过程 + 异步采集架构与老教程差异说明。

---

### 岗位 ②：图像增强预处理与传统人脸识别引擎工程师
* **负责文件**：`preprocess.py`、`engine_haar.py`
* **Git 分支**：`feat/m2-haar-lbph`
* **难度与技能**：⭐⭐⭐（图像处理基础 + 经典 OpenCV API，完全可在自己电脑开发）
* **为什么需要这个板块**：
  - 实现老师必做要求中的**传统基线方案（Haar + LBPH）**，并通过 **CLAHE 自适应光照均衡化** 针对性解决暗光/背光识别率骤降的痛点，同时解决 OpenCV 中文乱码与中文路径报错问题。
* **详细实现步骤**：
  1. **LAB 色彩空间 CLAHE 增强（`apply_clahe_bgr` / `apply_clahe_gray`）**：将彩色图转至 LAB 空间，仅对亮度通道 `L` 做 `cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))`，提升暗部细节且不偏色；为 Haar/LBPH 提供灰度 CLAHE 开关用于对比实验。
  2. **Pillow 批量中文 HUD 渲染（`draw_cn_texts`）**：自动检索中文字体（`wqy-zenhei.ttc` / `msyh.ttc`），单帧批量绘制中文姓名、状态标签与半透明背景底框，避免频繁格式转换拖慢帧率。
  3. **Unicode 安全图像读写**：使用 `cv2.imencode` + `Path.write_bytes` 封装读写函数，彻底避免中文路径异常。
  4. **传统 Haar + LBPH 引擎（`engine_haar.py`）**：
     - 自动定位系统 `haarcascade_frontalface_default.xml`，使用 `detectMultiScale` 检测人脸；
     - 使用 `cv2.face.LBPHFaceRecognizer_create(radius=1, neighbors=8, grid_x=8, grid_y=8)` 训练并保存 `models/lbph_model.yml`；
     - 预测时输出 `(uid, dist)`，按阈值 `dist < 75.0` 判定注册身份或陌生人，封装返回统一 `FaceResult`。
* **对应共享报告章节**：CLAHE 光照增强原理（配前后对比图）+ 传统 Haar 级联与 LBPH 识别算法原理、代码实现与调优记录。

---

### 岗位 ③：深度学习人脸识别引擎工程师（核心升级）
* **负责文件**：`download_models.py`、`engine_yunet.py`
* **Git 分支**：`feat/m3-yunet-sface`
* **难度与技能**：⭐⭐⭐⭐（深度学习推理流程与特征匹配，完全可在自己电脑开发）
* **为什么需要这个板块**：
  - 将传统人脸识别升级为现代轻量级深度神经网络（`YuNet + SFace`），彻底克服传统 Haar 侧脸漏检、LBPH 受表情/光照影响大的缺点，同时为板块④免费提供 5 点关键点！
* **详细实现步骤**：
  1. **ONNX 模型自动下载与校验（`download_models.py`）**：自动拉取 OpenCV 官方 Zoo 的 `face_detection_yunet_2023mar.onnx`（~230 KB）与 `face_recognition_sface_2021dec.onnx`（~38 MB），支持国内镜像回退与文件大小校验。
  2. **YuNet 人脸检测与 5 点关键点提取**：调用 `cv2.FaceDetectorYN.create(...)`，动态适配输入分辨率，单次前向推理同时输出人脸框、检测置信度及 5 个面部关键点坐标（右眼、左眼、鼻尖、右嘴角、左嘴角）。
  3. **SFace 仿射对齐与 128 维深度特征建库**：
     - 调用 `sface.alignCrop(img, face)` 按 5 点关键点将歪斜人脸自动旋转校正为标准 `112×112` 对齐图；
     - 调用 `sface.feature(aligned)` 提取 128 维深度特征向量，对同一用户的多张样本求 L2 归一化均值向量并保存至 `models/sface_db.npz`。
  4. **余弦相似度匹配**：推理时使用 `sface.match(feat, ref_vec, cv2.FaceRecognizerSF_FR_COSINE)` 计算余弦相似度，高于官方阈值 `0.363` 判定为已注册身份，输出含 `landmarks` 的标准 `FaceResult`。
* **对应共享报告章节**：YuNet 轻量化网络与 SFace 深度特征对齐原理 + 相比传统 Haar+LBPH 的架构优势分析 + 余弦相似度阈值调优记录。

---

### 岗位 ④：扩展 AI 活体防照片作弊工程师（核心加分项）
* **负责文件**：`liveness.py`
* **Git 分支**：`feat/m4-liveness`
* **难度与技能**：⭐⭐⭐⭐（计算机视觉几何建模 + 有限状态机，完全可在自己电脑开发）
* **为什么需要这个板块**：
  - 直接对应老师要求中的 **“B 扩展部分（加分部分）”**！普通人脸识别一拿手机照片就穿帮，本模块在不依赖难编译的 `dlib`/`MediaPipe` 的前提下，纯 OpenCV 实现高帧率双因子活体防伪。
* **详细实现步骤**：
  1. **因子一：3D 鼻眼透视偏转比（Head Yaw Ratio）**
     - 基于 `YuNet` 提供的右眼 $x_R$、左眼 $x_L$、鼻尖 $x_N$ 坐标计算归一化水平偏转比：
       $$\text{yaw\_ratio} = \frac{x_N - \min(x_R, x_L)}{|x_L - x_R|}$$
     - 维护 25 帧滑动窗口 `yaw_history`：真人轻微转头时，3D 立体鼻尖投影比例变化显著（$\Delta\text{yaw} = \max - \min \ge 0.12$）；静止平面照片平移无法产生 3D 透视比例波动。
  2. **因子二：眼部微区垂直梯度能量眨眼检测（Blink Energy Drop）**
     - 以双眼关键点为中心裁取眼部 ROI（Haar 模式自动回退人脸 `22%~45%` 高度条带），计算垂直方向 Sobel 梯度均值 $E_{\text{eye}} = \text{mean}(|\nabla_y I|)$；
     - 睁眼时瞳孔/眼白/睫毛明暗跳变强、梯度高，眨眼闭合瞬间跌落超过滑动中位数基线的 `14%`；
     - 约束闭眼低谷必须持续 `1 ~ 6` 帧（约 100~350 ms）并重新睁开，才判定为有效眨眼，排除“一直闭眼的照片”干扰。
  3. **三态有限状态机（FSM）**：
     - `PENDING`（黄框）：识别到注册人员后启动 4 秒倒计时，提示 `请眨眼或轻摇头`；
     - `PASSED`（绿框）：4 秒内触发任一因子即放行打卡，并保持 8 秒有效；
     - `SPOOF`（红框）：超 4 秒无任何活体变化，拦截打卡并告警 `疑似照片攻击!`。
  4. **可选进阶亮点**：支持升级“随机动作方向挑战”（随机提示向左/向右转头并核对 `yaw_ratio` 增减方向）。
* **对应共享报告章节**：扩展 AI 活体防伪数学原理 + 三态 FSM 状态转换图 + 真人眨眼/摇头通过 vs 手机照片攻击红框拦截实测截图。

---

### 岗位 ⑤：考勤业务逻辑与 Flask Web 监控控制台工程师
* **负责文件**：`attendance.py`、`app.py`、`templates/index.html`
* **Git 分支**：`feat/m5-web-attendance`
* **难度与技能**：⭐⭐⭐（Python 后端 + 基础 HTML/CSS/JS，完全可在自己电脑开发）
* **为什么需要这个板块**：
  - 将底层算法封装成直观、稳定、易演示的真实业务应用，支持无外接显示器（SSH 场景）下直接通过手机/电脑浏览器实时操控和展示。
* **详细实现步骤**：
  1. **考勤业务模块（`attendance.py`）**：
     - 实现 30 秒同人防重复打卡冷却机制，避免每秒重复刷写日志；
     - 使用 `utf-8-sig` 编码写入 `data/attendance.csv`（Excel 直接双击打开中文不乱码）；
     - 检测到陌生人时按 10 秒冷却自动抓拍存至 `data/strangers/`。
  2. **单推理线程主控 + Flask 服务（`app.py`）**：
     - 独立后台线程完成“取帧 → 录入/识别 → 活体校验 → 考勤记录 → HUD 标注 → JPEG 编码”，多浏览器同时查看也不重复占用 CPU；
     - 提供 `/video_feed` MJPEG 实时流与 REST API（`/api/status`、`/api/settings` 热切换算法与开关、`/api/enroll/start` 自动连拍 20 张样本并触发双算法重训、`/api/records/download` 导出 CSV、`/api/snapshot` 一键保存报告截图）；
     - 捕获 `SIGINT`/`SIGTERM` 信号实现 `Ctrl+C` 优雅退出释放摄像头。
  3. **零外网依赖前端面板（`templates/index.html`）**：
     - 纯原生 HTML/CSS/JS 编写暗色系监控面板（校园局域网无外网也能正常加载），展示视频流、FPS/耗时/温度徽章、算法切换按钮、在线录入进度条、考勤记录表与陌生人抓拍缩略图。
* **对应共享报告章节**：系统软件架构（多线程并发 + B/S 交互设计）+ Web 控制台各功能演示截图 + 考勤导出 CSV 与陌生人抓拍结果。

---

### 岗位 ⑥：多算法量化对比评测与系统联调工程师
* **负责文件**：`benchmark.py`（及多场景实测记录表、对比图、报告总稿汇总）
* **Git 分支**：`feat/m6-benchmark`
* **难度与技能**：⭐⭐⭐（数据分析 + Matplotlib 绘图 + 实验设计，对最终报告分数贡献极大！）
* **为什么需要这个板块**：
  - 老师重点考核 **(3) 实验步骤及数据记录** 与 **(4) 实验数据分析及总结**。本岗位用严谨的定量对比实验与可视化图表，把全组所有模块的改进价值用硬数据证明出来！
* **详细实现步骤**：
  1. **自动化离线对比脚本（`benchmark.py`）**：
     - 读取全组 6 人采集的样本集，严格按 **7:3 划分训练集与独立测试集**（杜绝数据泄漏）；
     - 横向评测 3 组配置：`Haar+LBPH(无预处理基线)` vs `Haar+LBPH(+CLAHE)` vs `YuNet+SFace(深度学习)`；
     - 同时评测 **正常光照** 与 **Gamma 暗光仿真（$\gamma=2.4$）** 下的检测率（%）、识别准确率（%）、平均单帧耗时（ms）与等效 FPS；
     - 自动输出 `data/benchmark/comparison_report.csv` 与双子图对比柱状图 `data/benchmark/comparison_chart.png`。
  2. **树莓派 5 真机多工况实测**：
     - 组织组员在树莓派 5 上完成真实场景对比记录并整理成表：
       - **距离测试**：`0.5m` / `1.0m` / `1.5m` 识别成功率对比；
       - **姿态与遮挡测试**：`正脸` / `侧脸 30°` / `戴眼镜` 识别对比；
       - **活体防伪压力测试**：拿手机静态照片刷脸 10 次的拦截率 vs 真人眨眼/轻摇头 10 次的通过率；
       - **资源开销监控**：对比两种算法下的树莓派 5 实时 FPS 与 CPU 温度变化。
  3. **联调验收与报告终稿整合**：协助收集 6 位成员在共享文档中完成的各自章节，补齐首页《6 人小组任务分工表》与《与原案例差异总表》，导出标准 **Word 97-2003（`.doc`）** 文件。
* **对应共享报告章节**：多算法量化对比实验数据表 + Matplotlib 对比柱状图 + 多工况实测分析 + 综合总结与改进展望。

---

## 五、6 人分工认领汇总表（定好后直接填姓名，未来直接贴进实验报告首页！）

| 岗位 | 负责模块 | 独占核心文件 | Git 开发分支 | 认领成员（群里接龙填写） | 共享报告对应负责章节 |
| :---: | :--- | :--- | :--- | :---: | :--- |
| **①** | 硬件驱动与多线程异步采集 | `config.py`, `camera_stream.py` | `feat/m1-camera` | *(待认领)* | 器材参数 + 硬件驱动适配 + 异步采集原理 |
| **②** | CLAHE 增强与传统识别引擎 | `preprocess.py`, `engine_haar.py` | `feat/m2-haar-lbph` | *(待认领)* | CLAHE 预处理 + Haar/LBPH 原理与代码 |
| **③** | 深度学习人脸识别引擎 | `download_models.py`, `engine_yunet.py` | `feat/m3-yunet-sface` | *(待认领)* | YuNet+SFace 深度原理 + 特征对齐与阈值调优 |
| **④** | 扩展 AI 双因子活体防作弊 | `liveness.py` | `feat/m4-liveness` | *(待认领)* | 活体防伪公式/FSM 原理 + 防照片攻击实测 |
| **⑤** | 考勤业务与 Flask Web 控制台 | `attendance.py`, `app.py`, `index.html` | `feat/m5-web-attendance` | *(待认领)* | B/S 多线程架构 + Web 演示与考勤记录 |
| **⑥** | 多算法量化评测与联调统稿 | `benchmark.py` + 实测数据与图表 | `feat/m6-benchmark` | *(待认领)* | 多算法/多工况对比表 + 柱状图 + 总结统稿 |

---

## 六、Git 协作开发极简操作指南（全员照抄即可）

### 6.1 仓库与分支规则
* `main` 分支始终保持可运行状态，由组长负责审核合并 Pull Request（PR），**禁止直接强制推送未测试代码到 `main`**。
* 每人只在自己的 `feat/mX-xxx` 分支开发对应文件，提交时注明模块前缀，例如：
  - `feat(haar): 实现 LAB 空间 CLAHE 光照增强与 LBPH 识别`
  - `feat(liveness): 完成 3D 鼻眼偏转比与眨眼能量跌落检测`

### 6.2 新成员上手 5 步命令
```bash
# 1. 克隆小组仓库
git clone <仓库URL>
cd face_attendance_pi5

# 2. 创建并切换到自己的专属开发分支（例：成员③）
git checkout -b feat/m3-yunet-sface

# 3. 在自己电脑安装依赖并下载深度学习模型（无需树莓派即可直接跑！）
pip install -r requirements.txt
python download_models.py
python app.py
# 浏览器打开 http://127.0.0.1:5000 即可用笔记本摄像头调试

# 4. 完成本模块开发与本地测试后提交代码
git add .
git commit -m "feat(yunet): 完成 YuNet+SFace 深度学习人脸识别模块"
git push -u origin feat/m3-yunet-sface

# 5. 在 Gitee / GitHub 网页发起 Pull Request 合并至 main；下次开工前先同步最新代码：
git checkout main && git pull origin main
```

### 6.3 树莓派 5 真机运行环境（组长/联调机已验证通过）
```bash
sudo apt install -y python3-opencv python3-flask python3-pil python3-matplotlib fonts-wqy-zenhei
python3 download_models.py
python3 app.py
# 同局域网电脑/手机浏览器打开：http://verapi:5000
```

### 6.4 ⚠️ Git 协作 3 条避坑红线
1. **不要提交大文件和隐私照片**：`.gitignore` 已自动屏蔽 `models/*.onnx`（38MB）和 `data/faces/`、`data/strangers/` 下的同学照片，请勿强行 `git add -f`。
2. **不要擅自修改公共接口 `FaceResult`**：如需新增传递字段，请先放进 `FaceResult.extra` 字典或在群里同步全员。
3. **每次联调前先 `git pull`**：确保拿的是组里最新合并的 `main` 代码。

---

## 七、共享文档实验报告写作规范（一人只写自己那一块）

老师要求最终提交 **Word 97-2003（`.doc`）格式**，命名按 `第XXX小组序号.doc`。在共享文档中，每位成员针对自己认领的板块按统一 4 小点填写即可，最后直接无痛拼接成高分终稿：

1. **本模块功能与核心原理**（写清算法思路、公式或流程图）；
2. **核心代码与实现细节**（精选最关键的 20~40 行核心函数并附简短注释，不要整文件复制）；
3. **⭐ 与原案例程序的修改和不同之处**（老师标黄必查！每人必须针对自己模块写出 2~3 条具体改进）；
4. **实测截图与数据记录**（运行界面直接点网页的 **「📸 保存报告截图」** 按钮保存高清图插入文档）。

# -*- coding: utf-8 -*-
"""
app.py —— [成员⑤] 主控状态机 + Flask Web 实时监控与考勤控制台
启动方式：
  python3 app.py
浏览器访问：
  树莓派：http://<主机名>:5000  |  本地电脑调试：http://127.0.0.1:5000
"""
import signal
import socket
import sys
import threading
import time
from datetime import datetime

import cv2
from flask import Flask, Response, jsonify, render_template, request, send_file, send_from_directory

from attendance import AttendanceManager
from camera_stream import AsyncCameraStream, read_pi_cpu_temp
from config import (
    ATTENDANCE_CSV,
    DATA_DIR,
    ENROLL_INTERVAL_SEC,
    ENROLL_TARGET_SAMPLES,
    STRANGERS_DIR,
    WEB_HOST,
    WEB_PORT,
    ensure_dirs,
)
from liveness import LivenessDetector
from preprocess import draw_cn_texts, save_image_unicode
from recognizers import DualFaceEngine, UserRegistry


ensure_dirs()
app = Flask(__name__)


class AttendanceSystemController:
    def __init__(self):
        self.registry = UserRegistry()
        self.engine = DualFaceEngine(self.registry)
        self.liveness = LivenessDetector()
        self.attendance = AttendanceManager()
        self.camera = AsyncCameraStream().start()

        self._state_lock = threading.Lock()
        self._engine_lock = threading.RLock()
        self._frame_cond = threading.Condition()
        self._running = True

        self.algo = "yunet_sface" if self.engine.dnn_available else "haar_lbph"
        self.use_clahe = True
        self.use_liveness = True
        self._training = False

        self.proc_fps = 0.0
        self.infer_ms = 0.0
        self.cpu_temp = 0.0
        self.toast_msg = "系统已就绪，可先在右侧录入人脸样本。"

        self.enroll_active = False
        self.enroll_uid = None
        self.enroll_is_new = False
        self.enroll_name = ""
        self.enroll_count = 0
        self.enroll_last_ts = 0.0

        self._latest_jpeg = None
        self._latest_annotated = None
        self._jpeg_seq = 0
        self._worker = threading.Thread(target=self._process_loop, daemon=True)
        self._worker.start()

    def set_toast(self, msg: str):
        with self._state_lock:
            self.toast_msg = f"[{datetime.now().strftime('%H:%M:%S')}] {msg}"

    def start_enroll(self, name: str) -> dict:
        clean = name.strip()
        if not clean:
            return {"ok": False, "msg": "姓名不能为空"}
        if len(clean) > 32:
            return {"ok": False, "msg": "姓名长度不能超过 32 个字符"}

        with self._state_lock:
            if self._training:
                return {"ok": False, "msg": "模型正在训练中，请稍候再录入。"}
            if self.enroll_active:
                return {"ok": False, "msg": f"正在采集【{self.enroll_name}】，请先完成或取消当前采集。"}

        with self._engine_lock:
            uid, is_new = self.registry.get_or_create_id(clean)

        with self._state_lock:
            self.enroll_uid = uid
            self.enroll_is_new = is_new
            self.enroll_name = clean
            self.enroll_count = 0
            self.enroll_last_ts = 0.0
            self.enroll_active = True
            self.toast_msg = f"[{datetime.now().strftime('%H:%M:%S')}] 开始为【{clean}】自动采集 {ENROLL_TARGET_SAMPLES} 张样本，请正对镜头微微转动头部..."
        return {"ok": True, "user_id": uid, "name": clean}

    def cancel_enroll(self):
        cleanup_uid = None
        with self._state_lock:
            if self.enroll_active and self.enroll_count == 0 and self.enroll_is_new:
                cleanup_uid = self.enroll_uid
            self.enroll_active = False
            self.enroll_uid = None
            self.enroll_is_new = False
            self.toast_msg = f"[{datetime.now().strftime('%H:%M:%S')}] 已取消当前人脸采集。"
        if cleanup_uid is not None:
            with self._engine_lock:
                self.registry.delete_user(cleanup_uid)

    def _run_retrain(self, prefix_msg: str = ""):
        try:
            with self._engine_lock:
                summary = self.engine.train_all()
            self.liveness.reset()
            self.set_toast(
                f"{prefix_msg}模型同步更新完成！LBPH样本: {summary['lbph_samples']} 张 | "
                f"SFace用户库: {summary['sface_users']} 人"
            )
        except Exception as exc:
            print(f"[Train] 模型训练失败: {exc}")
            self.set_toast(f"模型训练失败: {exc}")
        finally:
            with self._state_lock:
                self._training = False

    def trigger_retrain(self, prefix_msg: str = "") -> dict:
        with self._state_lock:
            if self._training:
                return {"ok": False, "msg": "模型正在训练中，请稍候..."}
            if self.enroll_active:
                return {"ok": False, "msg": "正在采集人脸样本，请先完成或取消采集。"}
            self._training = True
            self.toast_msg = f"[{datetime.now().strftime('%H:%M:%S')}] {prefix_msg}正在后台同步训练双算法模型，请稍候..."
        threading.Thread(target=self._run_retrain, args=(prefix_msg,), daemon=True).start()
        return {"ok": True, "training": True}

    def delete_user(self, uid: int) -> dict:
        with self._state_lock:
            if self._training:
                return {"ok": False, "msg": "模型正在训练中，请稍候再删除用户。"}
            if self.enroll_active and self.enroll_uid == uid:
                return {"ok": False, "msg": "该用户正在采集中，请先取消采集。"}
        with self._engine_lock:
            self.registry.delete_user(uid)
        res = self.trigger_retrain(prefix_msg=f"已删除用户 ID={uid}，")
        if not res.get("ok"):
            self.set_toast(f"已删除用户 ID={uid}。")
        return {"ok": True}

    def update_settings(self, algo=None, use_clahe=None, use_liveness=None) -> dict:
        if algo == "yunet_sface" and not self.engine.dnn_available:
            with self._engine_lock:
                self.engine.yunet_engine.reload_if_needed()
            if not self.engine.dnn_available:
                return {"ok": False, "msg": "请先运行 python3 download_models.py 下载 YuNet/SFace 模型！"}

        reset_lv = False
        with self._state_lock:
            if algo in ("haar_lbph", "yunet_sface"):
                self.algo = algo
                reset_lv = True
            if isinstance(use_clahe, bool):
                self.use_clahe = use_clahe
            if isinstance(use_liveness, bool):
                self.use_liveness = use_liveness
                reset_lv = True
            self.toast_msg = (
                f"[{datetime.now().strftime('%H:%M:%S')}] 已切换参数: "
                f"算法={'YuNet+SFace' if self.algo == 'yunet_sface' else 'Haar+LBPH'}, "
                f"CLAHE={'开' if self.use_clahe else '关'}, 活体防作弊={'开' if self.use_liveness else '关'}"
            )
        if reset_lv:
            self.liveness.reset()
        return {"ok": True}

    def take_report_snapshot(self) -> str:
        with self._frame_cond:
            img = None if self._latest_annotated is None else self._latest_annotated.copy()
        if img is None:
            return ""
        fname = f"report_shot_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jpg"
        save_image_unicode(DATA_DIR / fname, img)
        self.set_toast(f"已保存报告截图: data/{fname}")
        return fname

    def _process_loop(self):
        last_fid = -1
        fps_cnt = 0
        fps_t0 = time.perf_counter()

        while self._running:
            try:
                fid, frame = self.camera.read()
                if frame is None or fid == last_fid:
                    time.sleep(0.005)
                    continue
                last_fid = fid

                t_start = time.perf_counter()
                raw_frame = frame.copy()
                text_items = []

                with self._state_lock:
                    enrolling = self.enroll_active
                    training = self._training
                    algo = self.algo
                    use_clahe = self.use_clahe
                    use_liveness = self.use_liveness

                if training:
                    text_items.append(
                        ("正在后台同步训练 LBPH & SFace 模型，请稍候...", (20, 60), (255, 220, 80), 20, (20, 24, 36))
                    )
                elif enrolling:
                    with self._engine_lock:
                        bbox = self.engine.detect_largest_face_for_enroll(raw_frame)
                    if bbox is not None:
                        x, y, w, h = bbox
                        now = time.time()
                        finished = False
                        save_args = None
                        with self._state_lock:
                            if self.enroll_active and now - self.enroll_last_ts >= ENROLL_INTERVAL_SEC:
                                self.enroll_count += 1
                                self.enroll_last_ts = now
                                save_args = (self.enroll_uid, self.enroll_count)
                                if self.enroll_count >= ENROLL_TARGET_SAMPLES:
                                    self.enroll_active = False
                                    finished = True
                            cur_cnt = self.enroll_count
                            cur_name = self.enroll_name

                        # 保存未画框的原始干净帧，避免污染训练与评测样本
                        if save_args is not None:
                            self.engine.save_enroll_sample(save_args[0], raw_frame, save_args[1])

                        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 215, 255), 2)
                        text_items.append(
                            (f"正在录入【{cur_name}】: {cur_cnt}/{ENROLL_TARGET_SAMPLES}", (x, max(6, y - 30)), (0, 230, 255), 18, (20, 20, 20))
                        )
                        if finished:
                            self.trigger_retrain(prefix_msg=f"【{cur_name}】采集完成，")
                    else:
                        text_items.append(("未检测到清晰人脸，请正对摄像头", (20, 60), (0, 165, 255), 20, (20, 20, 20)))
                else:
                    with self._engine_lock:
                        faces = self.engine.recognize(raw_frame, algo=algo, use_clahe=use_clahe)
                        dnn_ok = self.engine.dnn_available
                    algo_name = "YuNet+SFace" if (algo == "yunet_sface" and dnn_ok) else "Haar+LBPH"
                    seen_uid_counts = {}

                    for f in faces:
                        x, y, w, h = f.bbox
                        if f.landmarks is not None:
                            for (lx, ly) in f.landmarks:
                                cv2.circle(frame, (int(lx), int(ly)), 2, (255, 220, 0), -1)

                        if f.recognized:
                            if use_liveness:
                                dup_idx = seen_uid_counts.get(f.user_id, 0)
                                seen_uid_counts[f.user_id] = dup_idx + 1
                                track_key = f"u{f.user_id}" if dup_idx == 0 else f"u{f.user_id}_dup{dup_idx}"
                                lv = self.liveness.update(track_key, raw_frame, f.bbox, f.landmarks)
                                if lv["status"] == "PASSED":
                                    box_color = (60, 220, 80)
                                    checked = self.attendance.try_checkin(f.name, algo_name, f.score_text, lv["label"])
                                    if checked:
                                        self.set_toast(f"✅ 【{f.name}】活体校验通过，考勤打卡成功！")
                                elif lv["status"] == "SPOOF":
                                    box_color = (40, 60, 245)
                                else:
                                    box_color = (0, 200, 255)
                                label_top = f"{f.name} ({f.score_text})"
                                label_sub = lv["label"]
                            else:
                                box_color = (60, 220, 80)
                                checked = self.attendance.try_checkin(f.name, algo_name, f.score_text, "未启用活体")
                                if checked:
                                    self.set_toast(f"✅ 【{f.name}】识别成功，考勤已记录！")
                                label_top = f"{f.name} ({f.score_text})"
                                label_sub = "已验证(无活体模式)"
                        else:
                            box_color = (50, 70, 240)
                            label_top = f"{f.name} ({f.score_text})"
                            label_sub = "未注册人员"
                            if f.name == "陌生人":
                                shot = self.attendance.try_capture_stranger(raw_frame)
                                if shot:
                                    self.set_toast(f"⚠️ 检测到陌生人，已自动抓拍保存: {shot}")

                        cv2.rectangle(frame, (x, y), (x + w, y + h), box_color, 2)
                        text_items.append((label_top, (x, max(4, y - 28)), (255, 255, 255), 17, box_color))
                        text_items.append((label_sub, (x, min(frame.shape[0] - 24, y + h + 4)), (255, 255, 255), 15, (30, 30, 30)))

                infer_ms = round((time.perf_counter() - t_start) * 1000.0, 1)
                fps_cnt += 1
                dt = time.perf_counter() - fps_t0
                new_fps = None
                new_temp = None
                if dt >= 1.0:
                    new_fps = round(fps_cnt / dt, 1)
                    new_temp = read_pi_cpu_temp()
                    fps_cnt = 0
                    fps_t0 = time.perf_counter()

                with self._state_lock:
                    self.infer_ms = infer_ms
                    if new_fps is not None:
                        self.proc_fps = new_fps
                        self.cpu_temp = new_temp
                    cur_fps = self.proc_fps
                    cur_temp = self.cpu_temp

                mode_str = "YuNet+SFace(DL)" if (algo == "yunet_sface" and self.engine.dnn_available) else "Haar+LBPH(传统)"
                hud = (
                    f"算法: {mode_str} | CLAHE:{'开' if use_clahe else '关'} | "
                    f"FPS:{cur_fps:.1f} | 推理:{infer_ms:.1f}ms | CPU:{cur_temp:.1f}℃"
                )
                text_items.append((hud, (8, 8), (245, 245, 245), 14, (20, 24, 32)))
                annotated = draw_cn_texts(frame, text_items)

                ok, jpg = cv2.imencode(".jpg", annotated, [int(cv2.IMWRITE_JPEG_QUALITY), 82])
                if ok:
                    jpg_bytes = jpg.tobytes()
                    with self._frame_cond:
                        self._latest_annotated = annotated
                        self._latest_jpeg = jpg_bytes
                        self._jpeg_seq += 1
                        self._frame_cond.notify_all()
            except Exception as exc:
                print(f"[Worker] 视频处理循环异常: {exc}")
                time.sleep(0.05)

    def wait_next_jpeg(self, last_seq: int, timeout: float = 1.0):
        """等待新帧编码完成，避免向客户端重复推送相同 JPEG。"""
        with self._frame_cond:
            self._frame_cond.wait_for(
                lambda: (not self._running) or (self._jpeg_seq != last_seq and self._latest_jpeg is not None),
                timeout=timeout,
            )
            return self._jpeg_seq, self._latest_jpeg

    def get_status(self) -> dict:
        with self._state_lock:
            state = {
                "algo": self.algo,
                "use_clahe": self.use_clahe,
                "use_liveness": self.use_liveness,
                "training": self._training,
                "fps": self.proc_fps,
                "capture_fps": self.camera.capture_fps,
                "infer_ms": self.infer_ms,
                "cpu_temp": self.cpu_temp,
                "camera_backend": self.camera.backend,
                "toast": self.toast_msg,
                "enroll": {
                    "active": self.enroll_active,
                    "name": self.enroll_name,
                    "count": self.enroll_count,
                    "target": ENROLL_TARGET_SAMPLES,
                },
            }
        with self._engine_lock:
            state["dnn_available"] = self.engine.dnn_available
            state["lbph_ready"] = self.engine.lbph_ready
            state["sface_ready"] = self.engine.sface_ready
            state["users"] = self.registry.list_users()
        state["records"] = self.attendance.get_recent_records(25)
        state["strangers"] = self.attendance.list_strangers(6)
        return state

    def stop(self):
        self._running = False
        with self._frame_cond:
            self._frame_cond.notify_all()
        self._worker.join(timeout=2.0)
        self.camera.stop()


controller = None
_controller_init_lock = threading.Lock()


def get_controller() -> AttendanceSystemController:
    global controller
    if controller is None:
        with _controller_init_lock:
            if controller is None:
                controller = AttendanceSystemController()
    return controller


def mjpeg_generator():
    ctrl = get_controller()
    last_seq = 0
    while ctrl._running:
        seq, jpg = ctrl.wait_next_jpeg(last_seq, timeout=1.0)
        if jpg is None or seq == last_seq:
            continue
        last_seq = seq
        yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpg + b"\r\n"


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/video_feed")
def video_feed():
    return Response(mjpeg_generator(), mimetype="multipart/x-mixed-replace; boundary=frame")


@app.route("/api/status")
def api_status():
    return jsonify(get_controller().get_status())


@app.route("/api/settings", methods=["POST"])
def api_settings():
    data = request.get_json(silent=True) or {}
    return jsonify(get_controller().update_settings(
        algo=data.get("algo"),
        use_clahe=data.get("use_clahe"),
        use_liveness=data.get("use_liveness"),
    ))


@app.route("/api/enroll/start", methods=["POST"])
def api_enroll_start():
    data = request.get_json(silent=True) or {}
    return jsonify(get_controller().start_enroll(data.get("name", "")))


@app.route("/api/enroll/cancel", methods=["POST"])
def api_enroll_cancel():
    get_controller().cancel_enroll()
    return jsonify({"ok": True})


@app.route("/api/train", methods=["POST"])
def api_train():
    return jsonify(get_controller().trigger_retrain())


@app.route("/api/users/<int:uid>", methods=["DELETE"])
def api_delete_user(uid: int):
    return jsonify(get_controller().delete_user(uid))


@app.route("/api/records/clear", methods=["POST"])
def api_clear_records():
    ctrl = get_controller()
    ctrl.attendance.clear_records()
    ctrl.set_toast("已清空考勤记录。")
    return jsonify({"ok": True})


@app.route("/api/records/download")
def api_download_records():
    if not ATTENDANCE_CSV.exists():
        return "暂无考勤记录", 404
    return send_file(str(ATTENDANCE_CSV), as_attachment=True, download_name="attendance_records.csv")


@app.route("/api/snapshot", methods=["POST"])
def api_snapshot():
    fname = get_controller().take_report_snapshot()
    return jsonify({"ok": bool(fname), "filename": fname})


@app.route("/strangers/<path:filename>")
def serve_stranger(filename):
    return send_from_directory(str(STRANGERS_DIR), filename)


def _handle_exit(signum, frame):
    print("\n[Main] 收到退出信号，正在安全释放摄像头...")
    if controller is not None:
        controller.stop()
    sys.exit(0)


if __name__ == "__main__":
    signal.signal(signal.SIGINT, _handle_exit)
    signal.signal(signal.SIGTERM, _handle_exit)
    get_controller()
    host_name = socket.gethostname()
    print(f"\n🚀 Web 控制台已启动！请在浏览器打开: http://{host_name}:{WEB_PORT} （本地电脑打开 http://127.0.0.1:{WEB_PORT}）")
    app.run(host=WEB_HOST, port=WEB_PORT, debug=False, threaded=True, use_reloader=False)

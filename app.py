# -*- coding: utf-8 -*-
"""
app.py —— [成员⑤] 主控状态机 + Flask Web 实时监控与考勤控制台
启动方式：
  python3 app.py
浏览器访问：
  树莓派：http://verapi:5000  |  本地电脑调试：http://127.0.0.1:5000
"""
import signal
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

        self._lock = threading.Lock()
        self._running = True

        self.algo = "yunet_sface" if self.engine.dnn_available else "haar_lbph"
        self.use_clahe = True
        self.use_liveness = True

        self.proc_fps = 0.0
        self.infer_ms = 0.0
        self.cpu_temp = 0.0
        self.toast_msg = "系统已就绪，可先在右侧录入人脸样本。"

        self.enroll_active = False
        self.enroll_uid = None
        self.enroll_name = ""
        self.enroll_count = 0
        self.enroll_last_ts = 0.0

        self._latest_jpeg = None
        self._latest_annotated = None
        self._worker = threading.Thread(target=self._process_loop, daemon=True)
        self._worker.start()

    def set_toast(self, msg: str):
        with self._lock:
            self.toast_msg = f"[{datetime.now().strftime('%H:%M:%S')}] {msg}"

    def start_enroll(self, name: str) -> dict:
        clean = name.strip()
        if not clean:
            return {"ok": False, "msg": "姓名不能为空"}
        with self._lock:
            uid = self.registry.get_or_create_id(clean)
            self.enroll_uid = uid
            self.enroll_name = clean
            self.enroll_count = 0
            self.enroll_last_ts = 0.0
            self.enroll_active = True
            self.toast_msg = f"开始为【{clean}】自动采集 {ENROLL_TARGET_SAMPLES} 张样本，请正对镜头微微转动头部..."
        return {"ok": True, "user_id": uid, "name": clean}

    def cancel_enroll(self):
        with self._lock:
            self.enroll_active = False
            self.toast_msg = "已取消当前人脸采集。"

    def retrain_models(self) -> dict:
        with self._lock:
            summary = self.engine.train_all()
            self.liveness.reset()
            self.toast_msg = (
                f"模型同步更新完成！LBPH样本: {summary['lbph_samples']} 张 | "
                f"SFace用户库: {summary['sface_users']} 人"
            )
            return summary

    def delete_user(self, uid: int) -> dict:
        with self._lock:
            self.registry.delete_user(uid)
            summary = self.engine.train_all()
            self.liveness.reset()
            self.toast_msg = f"已删除用户 ID={uid} 并刷新模型库。"
            return summary

    def update_settings(self, algo=None, use_clahe=None, use_liveness=None) -> dict:
        with self._lock:
            if algo in ("haar_lbph", "yunet_sface"):
                if algo == "yunet_sface" and not self.engine.dnn_available:
                    return {"ok": False, "msg": "请先运行 python3 download_models.py 下载 YuNet/SFace 模型！"}
                self.algo = algo
                self.liveness.reset()
            if isinstance(use_clahe, bool):
                self.use_clahe = use_clahe
            if isinstance(use_liveness, bool):
                self.use_liveness = use_liveness
                self.liveness.reset()
            self.toast_msg = (
                f"已切换参数: 算法={'YuNet+SFace' if self.algo == 'yunet_sface' else 'Haar+LBPH'}, "
                f"CLAHE={'开' if self.use_clahe else '关'}, 活体防作弊={'开' if self.use_liveness else '关'}"
            )
            return {"ok": True}

    def take_report_snapshot(self) -> str:
        with self._lock:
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
            fid, frame = self.camera.read()
            if frame is None or fid == last_fid:
                time.sleep(0.005)
                continue
            last_fid = fid

            t_start = time.perf_counter()
            text_items = []

            with self._lock:
                enrolling = self.enroll_active
                algo = self.algo
                use_clahe = self.use_clahe
                use_liveness = self.use_liveness

            if enrolling:
                bbox = self.engine.detect_largest_face_for_enroll(frame)
                if bbox is not None:
                    x, y, w, h = bbox
                    cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 215, 255), 2)
                    now = time.time()
                    finished = False
                    with self._lock:
                        if now - self.enroll_last_ts >= ENROLL_INTERVAL_SEC:
                            self.enroll_count += 1
                            self.enroll_last_ts = now
                            self.engine.save_enroll_sample(self.enroll_uid, frame, self.enroll_count)
                            if self.enroll_count >= ENROLL_TARGET_SAMPLES:
                                self.enroll_active = False
                                finished = True
                        cur_cnt = self.enroll_count
                        cur_name = self.enroll_name
                    text_items.append(
                        (f"正在录入【{cur_name}】: {cur_cnt}/{ENROLL_TARGET_SAMPLES}", (x, max(6, y - 30)), (0, 230, 255), 18, (20, 20, 20))
                    )
                    if finished:
                        self.retrain_models()
                else:
                    text_items.append(("未检测到清晰人脸，请正对摄像头", (20, 60), (0, 165, 255), 20, (20, 20, 20)))
            else:
                faces = self.engine.recognize(frame, algo=algo, use_clahe=use_clahe)
                algo_name = "YuNet+SFace" if (algo == "yunet_sface" and self.engine.dnn_available) else "Haar+LBPH"

                for f in faces:
                    x, y, w, h = f.bbox
                    if f.landmarks is not None:
                        for (lx, ly) in f.landmarks:
                            cv2.circle(frame, (int(lx), int(ly)), 2, (255, 220, 0), -1)

                    if f.recognized:
                        if use_liveness:
                            lv = self.liveness.update(f"u{f.user_id}", frame, f.bbox, f.landmarks)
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
                            shot = self.attendance.try_capture_stranger(frame)
                            if shot:
                                self.set_toast(f"⚠️ 检测到陌生人，已自动抓拍保存: {shot}")

                    cv2.rectangle(frame, (x, y), (x + w, y + h), box_color, 2)
                    text_items.append((label_top, (x, max(4, y - 28)), (255, 255, 255), 17, box_color))
                    text_items.append((label_sub, (x, min(frame.shape[0] - 24, y + h + 4)), (255, 255, 255), 15, (30, 30, 30)))

            infer_ms = (time.perf_counter() - t_start) * 1000.0
            fps_cnt += 1
            dt = time.perf_counter() - fps_t0
            if dt >= 1.0:
                self.proc_fps = round(fps_cnt / dt, 1)
                self.cpu_temp = read_pi_cpu_temp()
                fps_cnt = 0
                fps_t0 = time.perf_counter()
            self.infer_ms = round(infer_ms, 1)

            mode_str = "YuNet+SFace(DL)" if (algo == "yunet_sface" and self.engine.dnn_available) else "Haar+LBPH(传统)"
            hud = (
                f"算法: {mode_str} | CLAHE:{'开' if use_clahe else '关'} | "
                f"FPS:{self.proc_fps:.1f} | 推理:{self.infer_ms:.1f}ms | CPU:{self.cpu_temp:.1f}℃"
            )
            text_items.append((hud, (8, 8), (245, 245, 245), 14, (20, 24, 32)))
            annotated = draw_cn_texts(frame, text_items)

            ok, jpg = cv2.imencode(".jpg", annotated, [int(cv2.IMWRITE_JPEG_QUALITY), 82])
            if ok:
                with self._lock:
                    self._latest_annotated = annotated
                    self._latest_jpeg = jpg.tobytes()

    def get_jpeg(self):
        with self._lock:
            return self._latest_jpeg

    def get_status(self) -> dict:
        with self._lock:
            return {
                "algo": self.algo,
                "use_clahe": self.use_clahe,
                "use_liveness": self.use_liveness,
                "fps": self.proc_fps,
                "capture_fps": self.camera.capture_fps,
                "infer_ms": self.infer_ms,
                "cpu_temp": self.cpu_temp,
                "camera_backend": self.camera.backend,
                "dnn_available": self.engine.dnn_available,
                "lbph_ready": self.engine.lbph_ready,
                "sface_ready": self.engine.sface_ready,
                "toast": self.toast_msg,
                "enroll": {
                    "active": self.enroll_active,
                    "name": self.enroll_name,
                    "count": self.enroll_count,
                    "target": ENROLL_TARGET_SAMPLES,
                },
                "users": self.registry.list_users(),
                "records": self.attendance.get_recent_records(25),
                "strangers": self.attendance.list_strangers(6),
            }

    def stop(self):
        self._running = False
        self._worker.join(timeout=2.0)
        self.camera.stop()


controller = None


def mjpeg_generator():
    while controller is not None and controller._running:
        jpg = controller.get_jpeg()
        if jpg is None:
            time.sleep(0.03)
            continue
        yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpg + b"\r\n"
        time.sleep(0.03)


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/video_feed")
def video_feed():
    return Response(mjpeg_generator(), mimetype="multipart/x-mixed-replace; boundary=frame")


@app.route("/api/status")
def api_status():
    return jsonify(controller.get_status())


@app.route("/api/settings", methods=["POST"])
def api_settings():
    data = request.get_json(silent=True) or {}
    return jsonify(controller.update_settings(
        algo=data.get("algo"),
        use_clahe=data.get("use_clahe"),
        use_liveness=data.get("use_liveness"),
    ))


@app.route("/api/enroll/start", methods=["POST"])
def api_enroll_start():
    data = request.get_json(silent=True) or {}
    return jsonify(controller.start_enroll(data.get("name", "")))


@app.route("/api/enroll/cancel", methods=["POST"])
def api_enroll_cancel():
    controller.cancel_enroll()
    return jsonify({"ok": True})


@app.route("/api/train", methods=["POST"])
def api_train():
    return jsonify({"ok": True, "summary": controller.retrain_models()})


@app.route("/api/users/<int:uid>", methods=["DELETE"])
def api_delete_user(uid: int):
    return jsonify({"ok": True, "summary": controller.delete_user(uid)})


@app.route("/api/records/clear", methods=["POST"])
def api_clear_records():
    controller.attendance.clear_records()
    controller.set_toast("已清空考勤记录。")
    return jsonify({"ok": True})


@app.route("/api/records/download")
def api_download_records():
    if not ATTENDANCE_CSV.exists():
        return "暂无考勤记录", 404
    return send_file(str(ATTENDANCE_CSV), as_attachment=True, download_name="attendance_records.csv")


@app.route("/api/snapshot", methods=["POST"])
def api_snapshot():
    fname = controller.take_report_snapshot()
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
    controller = AttendanceSystemController()
    print(f"\n🚀 Web 控制台已启动！请在浏览器打开: http://verapi:{WEB_PORT} （本地电脑打开 http://127.0.0.1:{WEB_PORT}）")
    app.run(host=WEB_HOST, port=WEB_PORT, debug=False, threaded=True, use_reloader=False)

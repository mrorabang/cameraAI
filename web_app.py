"""Web Dashboard quản lý nhiều Camera AI (Imou / Ezviz / Tapo / RTSP) + Hot-Reload."""

import os
import time
import uuid
import base64
import hmac
import hashlib
import socket
import subprocess
import concurrent.futures
from datetime import timedelta
from functools import wraps
from urllib.parse import quote, urlparse

import cv2
from flask import Flask, Response, jsonify, redirect, render_template, request, send_from_directory, session, stream_with_context, url_for

from automation_hub import SAFE_TL_FILE_RE
from nvr_recorder import SAFE_ID_RE, SAFE_SEGMENT_NAME_RE, _get_ffmpeg_executable, build_mp4_codec_args

from imou_edge_ai import (
    CameraManager,
    CONF_THRESHOLD,
    GEMINI_MODEL,
    MOTION_MIN_AREA,
    NVR_USE_MAIN_STREAM,
    VIDEO_DURATION,
    VIDEO_USE_MAIN_STREAM,
    gemini_ready,
    get_recent_alerts,
    is_send_telegram_enabled,
    live_log_handler,
    load_raw_cameras,
    logger,
    save_raw_cameras,
    set_send_telegram_enabled,
    telegram_enabled,
    to_main_stream_url,
)

WEB_HOST = os.getenv("WEB_HOST", "0.0.0.0").strip()
WEB_PORT = int(os.getenv("WEB_PORT", "5000"))
WEB_PASSWORD = os.getenv("WEB_PASSWORD", "").strip()

app = Flask(__name__)
app.secret_key = hashlib.sha256(
    (os.getenv("WEB_SECRET_KEY") or f"cam-ai-{WEB_PASSWORD}-{os.getenv('BOT_TOKEN', '')}").encode("utf-8")
).hexdigest()
app.config["SESSION_COOKIE_HTTPONLY"] = True
app.config["SESSION_COOKIE_SAMESITE"] = "Lax"
app.config["PERMANENT_SESSION_LIFETIME"] = timedelta(days=30)

manager: CameraManager | None = None


def require_auth(fn):
    @wraps(fn)
    def _wrapped(*args, **kwargs):
        if not WEB_PASSWORD:
            return fn(*args, **kwargs)
        if session.get("logged_in"):
            return fn(*args, **kwargs)
        # Vẫn hỗ trợ Basic Auth nếu gọi API tự động bằng curl/script
        auth = request.authorization
        if auth and hmac.compare_digest(auth.password or "", WEB_PASSWORD):
            return fn(*args, **kwargs)
        if request.path.startswith("/api/"):
            return jsonify({"ok": False, "message": "Chưa đăng nhập."}), 401
        return redirect(url_for("login_page"))

    return _wrapped


@app.route("/login", methods=["GET", "POST"])
def login_page():
    if not WEB_PASSWORD or session.get("logged_in"):
        return redirect(url_for("index"))

    error = None
    if request.method == "POST":
        pw = request.form.get("password", "")
        if hmac.compare_digest(pw, WEB_PASSWORD):
            session.permanent = True
            session["logged_in"] = True
            return redirect(url_for("index"))
        error = "Sai mật khẩu quản trị, vui lòng thử lại."

    return render_template("login.html", error=error)


@app.route("/logout", methods=["GET", "POST"])
def logout_page():
    session.clear()
    return redirect(url_for("login_page"))


def mask_rtsp_url(url: str) -> str:
    """Ẩn mật khẩu trong RTSP URL khi hiển thị ra giao diện web."""
    try:
        parsed = urlparse(url)
        if parsed.password:
            user = parsed.username or ""
            host = parsed.hostname or ""
            port = f":{parsed.port}" if parsed.port else ""
            path = parsed.path or ""
            query = f"?{parsed.query}" if parsed.query else ""
            return f"{parsed.scheme}://{user}:****@{host}{port}{path}{query}"
    except Exception:
        pass
    return url


def build_rtsp_url(data: dict) -> str:
    brand = str(data.get("brand", "custom")).strip().lower()
    if brand in ("custom", "xiaomi") or data.get("rtsp_url"):
        direct = str(data.get("rtsp_url", "")).strip()
        if direct:
            return direct

    host = str(data.get("host", "")).strip()
    port = str(data.get("port", "554")).strip() or "554"
    raw_user = str(data.get("username", "admin")).strip()
    user = quote(raw_user or "admin", safe="")
    password = quote(str(data.get("password", "")).strip(), safe="")
    stream = str(data.get("stream", "sub")).strip().lower()

    if not host:
        return ""

    if brand == "xiaomi":
        auth = f"{user}:{password}@" if password else (f"{user}@" if raw_user else "")
        st = "mi360_hd" if stream == "main" else "mi360_sd"
        return f"rtsp://{auth}{host}:{port}/{st}"

    auth = f"{user}:{password}@" if password else f"{user}@"
    if brand == "imou":
        subtype = "0" if stream == "main" else "1"
        return f"rtsp://{auth}{host}:{port}/cam/realmonitor?channel=1&subtype={subtype}"
    if brand == "ezviz":
        ch = "main" if stream == "main" else "sub"
        return f"rtsp://{auth}{host}:{port}/h264/ch1/{ch}/av_stream"
    if brand == "tapo":
        st = "stream1" if stream == "main" else "stream2"
        return f"rtsp://{auth}{host}:{port}/{st}"
    return f"rtsp://{auth}{host}:{port}/"


@app.route("/favicon.ico")
def favicon():
    return send_from_directory(
        os.path.join(app.root_path, "static"),
        "favicon.png",
        mimetype="image/png",
    )


@app.route("/")
@require_auth
def index():
    return render_template(
        "index.html",
        telegram_ok=telegram_enabled(),
        send_telegram=is_send_telegram_enabled(),
        gemini_ok=gemini_ready(),
        gemini_model=GEMINI_MODEL,
        video_duration=VIDEO_DURATION,
        auth_enabled=bool(WEB_PASSWORD),
    )


@app.route("/api/settings", methods=["GET", "POST"])
@require_auth
def api_settings():
    if request.method == "POST":
        data = request.get_json(silent=True) or {}
        if "send_telegram" in data:
            set_send_telegram_enabled(bool(data["send_telegram"]))
    return jsonify(
        {
            "ok": True,
            "telegram_configured": telegram_enabled(),
            "send_telegram": is_send_telegram_enabled(),
        }
    )


@app.route("/api/cameras", methods=["GET"])
@require_auth
def api_list_cameras():
    raw_items = load_raw_cameras()
    status_map = manager.get_status_map() if manager else {}
    out = []
    for item in raw_items:
        cid = item["id"]
        st = status_map.get(cid, {"running": False, "connected": False, "healthy": False, "last_frame_age": None})
        out.append(
            {
                "id": cid,
                "name": item.get("name", "Camera"),
                "rtsp_masked": mask_rtsp_url(item.get("rtsp_url", "")),
                "enabled": bool(item.get("enabled", True)),
                "motion_min_area": int(item.get("motion_min_area", MOTION_MIN_AREA)),
                "conf_threshold": float(item.get("conf_threshold", CONF_THRESHOLD)),
                "video_use_main_stream": bool(item.get("video_use_main_stream", VIDEO_USE_MAIN_STREAM)),
                "nvr_use_main_stream": bool(item.get("nvr_use_main_stream", NVR_USE_MAIN_STREAM)),
                "status": st,
            }
        )
    return jsonify({"cameras": out, "alerts": get_recent_alerts()})


@app.route("/api/cameras/scan", methods=["POST"])
@require_auth
def api_scan_cameras():
    """Quét mạng LAN tìm thiết bị mở cổng RTSP (554) và lọc bỏ các camera đã thêm sẵn."""
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        local_ip = s.getsockname()[0]
        s.close()
    except Exception:
        return jsonify({"ok": False, "message": "Không xác định được dải mạng LAN của máy tính."}), 500

    parts = local_ip.split(".")
    if len(parts) != 4:
        return jsonify({"ok": False, "message": f"IP nội bộ không hợp lệ: {local_ip}"}), 500
    prefix = ".".join(parts[:3])

    existing_hosts = set()
    for item in load_raw_cameras():
        url = str(item.get("rtsp_url", ""))
        if not url or "MA_SAFETY_CODE" in url:
            continue
        parsed = urlparse(url)
        if parsed.hostname:
            existing_hosts.add(parsed.hostname)

    def _probe(ip: str):
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.settimeout(0.35)
        try:
            if sock.connect_ex((ip, 554)) != 0:
                return None
        except Exception:
            return None
        finally:
            sock.close()

        # Đoán nhanh hãng camera theo cổng đặc trưng
        brand_hint = "imou"
        for port, guess in ((37777, "imou"), (8000, "ezviz"), (2020, "tapo")):
            ps = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            ps.settimeout(0.25)
            try:
                if ps.connect_ex((ip, port)) == 0:
                    brand_hint = guess
                    break
            except Exception:
                pass
            finally:
                ps.close()
        return {"ip": ip, "port": 554, "brand_hint": brand_hint}

    ips = [f"{prefix}.{i}" for i in range(1, 255)]
    new_cams = []
    skipped_ips = []

    with concurrent.futures.ThreadPoolExecutor(max_workers=100) as ex:
        for result in ex.map(_probe, ips):
            if not result:
                continue
            if result["ip"] in existing_hosts:
                skipped_ips.append(result["ip"])
            else:
                new_cams.append(result)

    return jsonify(
        {
            "ok": True,
            "subnet": f"{prefix}.0/24",
            "new_cameras": new_cams,
            "skipped_ips": skipped_ips,
        }
    )


@app.route("/api/cameras/test", methods=["POST"])
@require_auth
def api_test_camera():
    data = request.get_json(silent=True) or {}
    rtsp_url = build_rtsp_url(data)
    if not rtsp_url:
        return jsonify({"ok": False, "message": "Vui lòng nhập IP/Host hoặc RTSP URL."}), 400

    cap = cv2.VideoCapture(rtsp_url, cv2.CAP_FFMPEG)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    if hasattr(cv2, "CAP_PROP_OPEN_TIMEOUT_MSEC"):
        cap.set(cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 6000)
    if hasattr(cv2, "CAP_PROP_READ_TIMEOUT_MSEC"):
        cap.set(cv2.CAP_PROP_READ_TIMEOUT_MSEC, 6000)

    if not cap.isOpened():
        cap.release()
        return jsonify(
            {
                "ok": False,
                "message": "Không kết nối được tới RTSP. Kiểm tra lại IP, cổng 554, tên đăng nhập và Safety Code/Mật khẩu.",
            }
        )

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)

    frame = None
    for _ in range(8):
        ret, f = cap.read()
        if ret and f is not None:
            frame = f
            break
    cap.release()

    if frame is None:
        return jsonify({"ok": False, "message": "Đã mở cổng RTSP nhưng không đọc được hình ảnh."})

    ok, encoded = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
    preview = base64.b64encode(encoded.tobytes()).decode("ascii") if ok else None
    return jsonify(
        {
            "ok": True,
            "message": f"Kết nối thành công! ({width}×{height}, {fps:.0f} FPS)",
            "rtsp_masked": mask_rtsp_url(rtsp_url),
            "preview_b64": preview,
        }
    )


@app.route("/api/cameras", methods=["POST"])
@require_auth
def api_add_camera():
    data = request.get_json(silent=True) or {}
    name = str(data.get("name", "")).strip()
    rtsp_url = build_rtsp_url(data)

    if not name:
        return jsonify({"ok": False, "message": "Vui lòng nhập tên camera."}), 400
    if not rtsp_url:
        return jsonify({"ok": False, "message": "Vui lòng nhập đầy đủ IP hoặc RTSP URL."}), 400

    items = load_raw_cameras()
    new_cam = {
        "id": f"cam_{uuid.uuid4().hex[:8]}",
        "name": name,
        "rtsp_url": rtsp_url,
        "enabled": bool(data.get("enabled", True)),
        "motion_min_area": int(data.get("motion_min_area", MOTION_MIN_AREA)),
        "conf_threshold": float(data.get("conf_threshold", CONF_THRESHOLD)),
        "video_use_main_stream": bool(data.get("video_use_main_stream", VIDEO_USE_MAIN_STREAM)),
        "nvr_use_main_stream": bool(data.get("nvr_use_main_stream", NVR_USE_MAIN_STREAM)),
    }
    items.append(new_cam)
    save_raw_cameras(items)
    if manager:
        manager.reload_cameras()
    return jsonify({"ok": True, "id": new_cam["id"], "message": f"Đã thêm camera '{name}' và kích hoạt ngay!"})


@app.route("/api/cameras/<cam_id>", methods=["PUT"])
@require_auth
def api_update_camera(cam_id: str):
    data = request.get_json(silent=True) or {}
    items = load_raw_cameras()
    target = next((c for c in items if c["id"] == cam_id), None)
    if not target:
        return jsonify({"ok": False, "message": "Không tìm thấy camera."}), 404

    if "name" in data and str(data["name"]).strip():
        target["name"] = str(data["name"]).strip()
    if "enabled" in data:
        target["enabled"] = bool(data["enabled"])
    if "motion_min_area" in data:
        target["motion_min_area"] = int(data["motion_min_area"])
    if "conf_threshold" in data:
        target["conf_threshold"] = float(data["conf_threshold"])
    if "video_use_main_stream" in data:
        target["video_use_main_stream"] = bool(data["video_use_main_stream"])
    if "nvr_use_main_stream" in data:
        target["nvr_use_main_stream"] = bool(data["nvr_use_main_stream"])

    # Chỉ cập nhật RTSP URL nếu người dùng thực sự gửi thông tin mới
    if data.get("rtsp_url") or data.get("host"):
        new_url = build_rtsp_url(data)
        if new_url:
            target["rtsp_url"] = new_url

    save_raw_cameras(items)
    if manager:
        manager.reload_cameras()
    return jsonify({"ok": True, "message": f"Đã cập nhật camera '{target['name']}'."})


@app.route("/api/cameras/<cam_id>", methods=["DELETE"])
@require_auth
def api_delete_camera(cam_id: str):
    items = load_raw_cameras()
    new_items = [c for c in items if c["id"] != cam_id]
    if len(new_items) == len(items):
        return jsonify({"ok": False, "message": "Không tìm thấy camera."}), 404
    save_raw_cameras(new_items)
    if manager:
        manager.reload_cameras()
    return jsonify({"ok": True, "message": "Đã xóa camera."})


@app.route("/api/cameras/<cam_id>/snapshot", methods=["GET"])
@require_auth
def api_camera_snapshot(cam_id: str):
    if not manager:
        return Response(status=503)
    jpg = manager.get_snapshot_jpeg(cam_id)
    if not jpg:
        return Response(status=404)
    return Response(jpg, mimetype="image/jpeg", headers={"Cache-Control": "no-store"})


@app.route("/api/cameras/<cam_id>/live.mp4", methods=["GET"])
@require_auth
def api_camera_live_mp4(cam_id: str):
    """Stream video trực tiếp 15 FPS + âm thanh (fMP4) qua FFmpeg -c:v copy, tự tắt khi đóng trình duyệt."""
    if not manager:
        return Response(status=503)
    items = load_raw_cameras()
    cam = next((c for c in items if c.get("id") == cam_id and c.get("enabled", True)), None)
    if not cam:
        return Response(status=404)

    ffmpeg_bin = _get_ffmpeg_executable()
    if not ffmpeg_bin:
        return Response("FFmpeg not found", status=500)

    quality = request.args.get("quality", "sub").strip().lower()
    rtsp_url = cam["rtsp_url"]
    if quality == "main":
        rtsp_url = to_main_stream_url(rtsp_url)

    codec_args = build_mp4_codec_args(ffmpeg_bin, rtsp_url, record_audio=True)
    cmd = [
        ffmpeg_bin,
        "-hide_banner",
        "-loglevel", "error",
        "-fflags", "nobuffer+genpts",
        "-flags", "low_delay",
        "-rtsp_transport", "tcp",
        "-timeout", "15000000",
        "-i", rtsp_url,
        *codec_args,
        "-f", "mp4",
        "-movflags", "frag_keyframe+empty_moov+default_base_moof+omit_tfhd_offset",
        "pipe:1",
    ]

    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
    )

    def _generate():
        try:
            while True:
                chunk = proc.stdout.read(65536)
                if not chunk:
                    break
                yield chunk
        finally:
            try:
                proc.terminate()
                proc.wait(timeout=2)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass

    return Response(
        stream_with_context(_generate()),
        mimetype="video/mp4",
        headers={"Cache-Control": "no-store, no-cache", "X-Accel-Buffering": "no"},
    )


@app.route("/api/cameras/<cam_id>/send-test", methods=["POST"])
@require_auth
def api_camera_send_test(cam_id: str):
    if not manager:
        return jsonify({"ok": False, "message": "AI Engine chưa chạy."}), 503
    ok, msg = manager.trigger_manual_snapshot(cam_id)
    return jsonify({"ok": ok, "message": msg}), (200 if ok else 400)


@app.route("/api/recordings", methods=["GET"])
@require_auth
def api_list_recordings():
    if not manager:
        return jsonify({"ok": False, "stats": {}, "items": []})
    cam_filter = request.args.get("camera_id", "").strip() or None
    date_filter = request.args.get("date", "").strip() or None
    raw_items = load_raw_cameras()
    name_map = {c["id"]: c.get("name", c["id"]) for c in raw_items}
    items = manager.nvr.list_recordings(camera_id=cam_filter, name_map=name_map)
    if date_filter:
        items = [it for it in items if it.get("date") == date_filter]
    return jsonify(
        {
            "ok": True,
            "stats": manager.nvr.get_storage_stats(),
            "items": items[:200],
        }
    )


@app.route("/api/recordings/play/<cam_id>/<filename>", methods=["GET"])
@require_auth
def api_play_recording(cam_id: str, filename: str):
    if not manager or not SAFE_ID_RE.match(cam_id) or not SAFE_SEGMENT_NAME_RE.match(filename):
        return Response(status=400)
    cam_dir = manager.nvr.base_dir / cam_id
    file_path = cam_dir / filename
    if not file_path.is_file():
        return Response(status=404)
    as_download = request.args.get("download") == "1"
    is_finalized = (time.time() - file_path.stat().st_mtime) >= 15
    resp = send_from_directory(
        cam_dir,
        filename,
        mimetype="video/mp4",
        as_attachment=as_download,
        conditional=True,
        max_age=86400 if is_finalized else 0,
    )
    if is_finalized:
        resp.headers["Cache-Control"] = "public, max-age=86400, immutable"
    else:
        resp.headers["Cache-Control"] = "no-store"
    return resp


@app.route("/api/recordings/<cam_id>/<filename>", methods=["DELETE"])
@require_auth
def api_delete_recording(cam_id: str, filename: str):
    if not manager or not SAFE_ID_RE.match(cam_id) or not SAFE_SEGMENT_NAME_RE.match(filename):
        return jsonify({"ok": False, "message": "Tên file không hợp lệ."}), 400
    target = manager.nvr.base_dir / cam_id / filename
    if not target.is_file():
        return jsonify({"ok": False, "message": "Không tìm thấy video."}), 404
    try:
        target.unlink()
        return jsonify({"ok": True, "message": "Đã xóa video."})
    except OSError as exc:
        return jsonify({"ok": False, "message": f"Không xóa được: {exc}"}), 500


@app.route("/api/automation", methods=["GET"])
@require_auth
def api_automation_state():
    if not manager:
        return jsonify({"ok": False}), 503
    raw_items = load_raw_cameras()
    name_map = {c["id"]: c.get("name", c["id"]) for c in raw_items}
    return jsonify(
        {
            "ok": True,
            "send_telegram": is_send_telegram_enabled(),
            "smart_arm": manager.smart_arm.get_state(),
            "timelapse": manager.timelapse.get_status(name_map),
        }
    )


@app.route("/api/smart-arm", methods=["POST"])
@require_auth
def api_smart_arm_update():
    if not manager:
        return jsonify({"ok": False, "message": "Engine chưa chạy."}), 503
    data = request.get_json(silent=True) or {}
    if "manual_arm" in data:
        state = manager.smart_arm.set_manual_arm(bool(data["manual_arm"]))
    else:
        state = manager.smart_arm.update_config(data)
    return jsonify({"ok": True, "smart_arm": state, "send_telegram": is_send_telegram_enabled()})


@app.route("/api/timelapse", methods=["POST"])
@require_auth
def api_timelapse_update():
    if not manager:
        return jsonify({"ok": False, "message": "Engine chưa chạy."}), 503
    data = request.get_json(silent=True) or {}
    raw_items = load_raw_cameras()
    name_map = {c["id"]: c.get("name", c["id"]) for c in raw_items}
    status = manager.timelapse.update_config(data)
    status["videos"] = manager.timelapse.list_videos(name_map)
    return jsonify({"ok": True, "timelapse": status})


@app.route("/api/timelapse/build", methods=["POST"])
@require_auth
def api_timelapse_build_now():
    if not manager:
        return jsonify({"ok": False, "message": "Engine chưa chạy."}), 503
    data = request.get_json(silent=True) or {}
    only_cam = str(data.get("camera_id", "")).strip()
    raw_items = load_raw_cameras()
    name_map = {c["id"]: c.get("name", c["id"]) for c in raw_items}
    ok, msg = manager.timelapse.trigger_build_async(
        cam_name_map=name_map, only_cam_id=only_cam, cleanup_frames=False
    )
    return jsonify({"ok": ok, "message": msg}), (200 if ok else 409)


@app.route("/api/timelapse/play/<filename>", methods=["GET"])
@require_auth
def api_play_timelapse(filename: str):
    if not manager or not SAFE_TL_FILE_RE.match(filename):
        return Response(status=400)
    target = manager.timelapse.output_dir / filename
    if not target.is_file():
        return Response(status=404)
    as_download = request.args.get("download") == "1"
    resp = send_from_directory(
        manager.timelapse.output_dir,
        filename,
        mimetype="video/mp4",
        as_attachment=as_download,
        conditional=True,
        max_age=86400,
    )
    resp.headers["Cache-Control"] = "public, max-age=86400"
    return resp


@app.route("/api/timelapse/<filename>", methods=["DELETE"])
@require_auth
def api_delete_timelapse(filename: str):
    if not manager or not SAFE_TL_FILE_RE.match(filename):
        return jsonify({"ok": False, "message": "Tên file không hợp lệ."}), 400
    target = manager.timelapse.output_dir / filename
    if not target.is_file():
        return jsonify({"ok": False, "message": "Không tìm thấy video Timelapse."}), 404
    target.unlink(missing_ok=True)
    return jsonify({"ok": True, "message": "Đã xóa video Timelapse."})


@app.route("/api/logs", methods=["GET"])
@require_auth
def api_live_logs():
    try:
        after_seq = max(0, int(request.args.get("after", "0")))
    except ValueError:
        after_seq = 0
    level = request.args.get("level", "ALL")
    keyword = request.args.get("q", "")
    result = live_log_handler.query(after_seq=after_seq, level=level, keyword=keyword)
    return jsonify({"ok": True, **result})


def run_server():
    global manager
    logger.info("[Web] Đang khởi động Camera AI Manager + Web UI tại http://%s:%d", WEB_HOST, WEB_PORT)
    manager = CameraManager(notify_startup=True)
    manager.start()
    try:
        try:
            from waitress import serve
            logger.info("[Web] Đang chạy Waitress WSGI Server (HTTP/1.1 Keep-Alive, 8 threads)...")
            serve(
                app,
                host=WEB_HOST,
                port=WEB_PORT,
                threads=8,
                channel_timeout=120,
                send_bytes=65536,
            )
        except ImportError:
            logger.warning("[Web] Chưa cài waitress, chạy dự phòng Flask dev server.")
            app.run(host=WEB_HOST, port=WEB_PORT, debug=False, use_reloader=False, threaded=True)
    finally:
        manager.stop()


if __name__ == "__main__":
    run_server()

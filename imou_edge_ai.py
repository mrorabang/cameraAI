import os
import sys
import json
import time
import uuid
import base64
import shutil
import signal
import logging
import subprocess
import threading
from collections import deque
from logging.handlers import RotatingFileHandler
from pathlib import Path

from dotenv import load_dotenv
from nvr_recorder import NVRRecorderManager, build_mp4_codec_args
from automation_hub import LiveLogRingHandler, SmartArmController, TimelapseManager

# Tải cấu hình từ .env trước khi import cv2 để áp dụng tùy chọn FFmpeg
BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

# Ép FFmpeg dùng RTSP over TCP để chống vỡ hình / nhòe xám
os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "rtsp_transport;tcp")

import cv2
import numpy as np
import requests
import onnxruntime as ort


# ================= CẤU HÌNH HỆ THỐNG =================
RTSP_URL = os.getenv("RTSP_URL", "").strip()
BOT_TOKEN = os.getenv("BOT_TOKEN", "").strip()
CHAT_ID = os.getenv("CHAT_ID", "").strip()

MODEL_PATH = os.getenv("MODEL_PATH", "yolo11s.onnx").strip()
if not os.path.isabs(MODEL_PATH):
    MODEL_PATH = str(BASE_DIR / MODEL_PATH)
if not os.path.exists(MODEL_PATH) and os.path.basename(MODEL_PATH) == "yolov8n.onnx":
    _fallback_11s = BASE_DIR / "yolo11s.onnx"
    if _fallback_11s.exists():
        MODEL_PATH = str(_fallback_11s)

INPUT_SIZE = int(os.getenv("INPUT_SIZE", "640"))
CHECK_INTERVAL = float(os.getenv("CHECK_INTERVAL", "0.5"))
MOTION_MIN_AREA = int(os.getenv("MOTION_MIN_AREA", "800"))
AI_MIN_INTERVAL = float(os.getenv("AI_MIN_INTERVAL", "2.0"))
CONF_THRESHOLD = float(os.getenv("CONF_THRESHOLD", "0.45"))
NMS_THRESHOLD = float(os.getenv("NMS_THRESHOLD", "0.45"))
COOLDOWN_SECONDS = float(os.getenv("COOLDOWN_SECONDS", "20"))
HEARTBEAT_HOURS = float(os.getenv("HEARTBEAT_HOURS", "6"))
CPU_THREADS = int(os.getenv("CPU_THREADS", "2"))

RECORD_VIDEO = os.getenv("RECORD_VIDEO", "true").strip().lower() in ("1", "true", "yes", "on")
VIDEO_DURATION = int(os.getenv("VIDEO_DURATION", "10"))
VIDEO_USE_MAIN_STREAM = os.getenv("VIDEO_USE_MAIN_STREAM", "false").strip().lower() in ("1", "true", "yes", "on")
VIDEO_RECORD_AUDIO = os.getenv("VIDEO_RECORD_AUDIO", "true").strip().lower() in ("1", "true", "yes", "on")

GEMINI_ENABLED = os.getenv("GEMINI_ENABLED", "true").strip().lower() in ("1", "true", "yes", "on")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
GEMINI_API_KEYS = [
    k.strip() for k in GEMINI_API_KEY.split(",") if k.strip() and k.strip() != "YOUR_GEMINI_API_KEY"
]
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-flash-lite-latest").strip()
GEMINI_FALLBACK_MODELS = [
    m.strip() for m in os.getenv("GEMINI_FALLBACK_MODELS", "gemini-3.5-flash-lite,gemini-3.1-flash-lite").split(",")
    if m.strip()
]
GEMINI_COOLDOWN_SECONDS = float(os.getenv("GEMINI_COOLDOWN_SECONDS", "180"))
GEMINI_NIGHT_COOLDOWN_SECONDS = float(os.getenv("GEMINI_NIGHT_COOLDOWN_SECONDS", "30"))
GEMINI_NIGHT_START_HOUR = int(os.getenv("GEMINI_NIGHT_START_HOUR", "22"))
GEMINI_NIGHT_END_HOUR = int(os.getenv("GEMINI_NIGHT_END_HOUR", "6"))
GEMINI_429_BACKOFF_SECONDS = float(os.getenv("GEMINI_429_BACKOFF_SECONDS", "600"))
GEMINI_FILTER_FALSE_POSITIVE = os.getenv("GEMINI_FILTER_FALSE_POSITIVE", "true").strip().lower() in (
    "1", "true", "yes", "on"
)
GEMINI_MIN_RISK = os.getenv("GEMINI_MIN_RISK", "low").strip().lower()

RTSP_TIMEOUT_MS = max(2000, int(os.getenv("RTSP_STIMEOUT_US", "5000000")) // 1000)
STALE_FRAME_SECONDS = float(os.getenv("STALE_FRAME_SECONDS", "20"))
READER_DECODE_INTERVAL = float(os.getenv("READER_DECODE_INTERVAL", "0.4"))

LOG_FILE = os.getenv("LOG_FILE", "logs/imou_ai.log").strip()
if not os.path.isabs(LOG_FILE):
    LOG_FILE = str(BASE_DIR / LOG_FILE)

CAMERAS_FILE = os.getenv("CAMERAS_FILE", "cameras.json").strip()
if not os.path.isabs(CAMERAS_FILE):
    CAMERAS_FILE = str(BASE_DIR / CAMERAS_FILE)

SETTINGS_FILE = os.getenv("SETTINGS_FILE", "settings.json").strip()
if not os.path.isabs(SETTINGS_FILE):
    SETTINGS_FILE = str(BASE_DIR / SETTINGS_FILE)

NVR_ENABLED = os.getenv("NVR_ENABLED", "true").strip().lower() in ("1", "true", "yes", "on")
NVR_DIR = os.getenv("NVR_DIR", "recordings").strip()
if not os.path.isabs(NVR_DIR):
    NVR_DIR = str(BASE_DIR / NVR_DIR)
NVR_SEGMENT_SECONDS = int(os.getenv("NVR_SEGMENT_SECONDS", "300"))
NVR_RETENTION_HOURS = float(os.getenv("NVR_RETENTION_HOURS", "48"))
NVR_MAX_STORAGE_GB = float(os.getenv("NVR_MAX_STORAGE_GB", "20"))
NVR_RECORD_AUDIO = os.getenv("NVR_RECORD_AUDIO", "true").strip().lower() in ("1", "true", "yes", "on")
NVR_USE_MAIN_STREAM = os.getenv("NVR_USE_MAIN_STREAM", "false").strip().lower() in ("1", "true", "yes", "on")
# =====================================================


live_log_handler = LiveLogRingHandler(max_lines=400)


def setup_logging() -> logging.Logger:
    Path(LOG_FILE).parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("imou_ai")
    logger.setLevel(logging.INFO)

    formatter = logging.Formatter(
        "[%(asctime)s] [%(levelname)s] %(message)s", datefmt="%Y-%m-%d %H:%M:%S"
    )

    file_handler = RotatingFileHandler(
        LOG_FILE, maxBytes=2 * 1024 * 1024, backupCount=3, encoding="utf-8"
    )
    file_handler.setFormatter(formatter)

    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setFormatter(formatter)

    live_log_handler.setFormatter(formatter)
    live_log_handler.preload_from_file(LOG_FILE, tail_lines=150)

    logger.addHandler(file_handler)
    logger.addHandler(stream_handler)
    logger.addHandler(live_log_handler)
    logging.getLogger("waitress").addHandler(live_log_handler)
    return logger


logger = setup_logging()


_settings_lock = threading.Lock()
_send_telegram_enabled: bool | None = None


def _load_send_telegram_setting() -> bool:
    default_val = os.getenv("SEND_TELEGRAM", "true").strip().lower() in ("1", "true", "yes", "on")
    if os.path.exists(SETTINGS_FILE):
        try:
            with open(SETTINGS_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, dict) and "send_telegram" in data:
                return bool(data["send_telegram"])
        except Exception as exc:
            logger.warning("[Config] Lỗi đọc %s: %s", SETTINGS_FILE, exc)
    return default_val


def is_send_telegram_enabled() -> bool:
    global _send_telegram_enabled
    with _settings_lock:
        if _send_telegram_enabled is None:
            _send_telegram_enabled = _load_send_telegram_setting()
        return _send_telegram_enabled


def set_send_telegram_enabled(enabled: bool) -> bool:
    global _send_telegram_enabled
    val = bool(enabled)
    with _settings_lock:
        _send_telegram_enabled = val
        data = {}
        if os.path.exists(SETTINGS_FILE):
            try:
                with open(SETTINGS_FILE, "r", encoding="utf-8") as f:
                    loaded = json.load(f)
                if isinstance(loaded, dict):
                    data = loaded
            except Exception:
                pass
        data["send_telegram"] = val
        Path(SETTINGS_FILE).parent.mkdir(parents=True, exist_ok=True)
        tmp_path = Path(SETTINGS_FILE).with_suffix(".json.tmp")
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        tmp_path.replace(SETTINGS_FILE)
    logger.info("[Settings] Đã %s tính năng Send Telegram.", "BẬT" if val else "TẮT")
    return val


def telegram_enabled() -> bool:
    return (
        bool(BOT_TOKEN)
        and bool(CHAT_ID)
        and BOT_TOKEN != "YOUR_BOT_TOKEN"
        and CHAT_ID != "YOUR_CHAT_ID"
    )


class RTSPStreamReader:
    """Tầng 1: Luồng riêng xả buffer RTSP nhẹ CPU bằng grab(), tự reconnect khi treo/mất mạng."""

    def __init__(self, url: str, timeout_ms: int = 5000, decode_interval: float = 0.4, name: str = "Camera"):
        self.url = url
        self.name = name
        self.timeout_ms = timeout_ms
        self.decode_interval = decode_interval
        self.frame = None
        self.last_frame_time = 0.0
        self.connected = False
        self.running = True
        self.lock = threading.Lock()
        self.thread = threading.Thread(target=self._update, name=f"rtsp-{name}", daemon=True)
        self.thread.start()

    def _open_capture(self):
        cap = cv2.VideoCapture(self.url, cv2.CAP_FFMPEG)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        if hasattr(cv2, "CAP_PROP_OPEN_TIMEOUT_MSEC"):
            cap.set(cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, self.timeout_ms)
        if hasattr(cv2, "CAP_PROP_READ_TIMEOUT_MSEC"):
            cap.set(cv2.CAP_PROP_READ_TIMEOUT_MSEC, self.timeout_ms)
        return cap

    def _update(self):
        cap = None
        last_decode = 0.0
        consecutive_failures = 0

        while self.running:
            if cap is None or not cap.isOpened():
                self.connected = False
                logger.info("[RTSP][%s] Đang kết nối tới camera...", self.name)
                cap = self._open_capture()
                if not cap.isOpened():
                    logger.warning("[RTSP][%s] Kết nối thất bại, thử lại sau 5s...", self.name)
                    cap.release()
                    cap = None
                    time.sleep(5)
                    continue
                self.connected = True
                consecutive_failures = 0
                logger.info("[RTSP][%s] Đã kết nối camera thành công!", self.name)

            # grab() xả buffer mà không phải giải mã H.264 toàn bộ frame -> tiết kiệm CPU
            ok = cap.grab()
            if not ok:
                consecutive_failures += 1
                if consecutive_failures >= 3:
                    logger.warning("[RTSP][%s] Mất tín hiệu hoặc timeout, đang kết nối lại...", self.name)
                    self.connected = False
                    cap.release()
                    cap = None
                    time.sleep(3)
                continue

            consecutive_failures = 0
            now = time.time()
            if now - last_decode >= self.decode_interval:
                ret, frame = cap.retrieve()
                if ret and frame is not None:
                    with self.lock:
                        self.frame = frame
                        self.last_frame_time = now
                    last_decode = now

        if cap is not None:
            cap.release()

    def is_healthy(self, stale_seconds: float = 20.0) -> bool:
        with self.lock:
            return self.connected and (time.time() - self.last_frame_time) <= stale_seconds

    def get_frame(self, stale_seconds: float = 20.0):
        with self.lock:
            if self.frame is None:
                return None
            if (time.time() - self.last_frame_time) > stale_seconds:
                return None
            return self.frame.copy()

    def stop(self):
        self.running = False
        self.thread.join(timeout=3)


def letterbox(image: np.ndarray, new_size: int = 320, color=(114, 114, 114)):
    """Resize giữ nguyên tỷ lệ khung hình (4:3 hoặc 16:9) + thêm viền đệm để tránh méo hình người."""
    h, w = image.shape[:2]
    scale = min(new_size / h, new_size / w)
    new_w, new_h = int(round(w * scale)), int(round(h * scale))

    resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    pad_w = (new_size - new_w) / 2.0
    pad_h = (new_size - new_h) / 2.0

    top = int(round(pad_h - 0.1))
    bottom = int(round(pad_h + 0.1))
    left = int(round(pad_w - 0.1))
    right = int(round(pad_w + 0.1))

    padded = cv2.copyMakeBorder(
        resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color
    )
    return padded, scale, left, top


class PersonDetectorONNX:
    """Tầng 3: Suy luận YOLOv8n bằng ONNX Runtime siêu nhẹ."""

    def __init__(self, model_path: str, input_size: int = 320, threads: int = 2):
        if not os.path.exists(model_path):
            raise FileNotFoundError(
                f"Không tìm thấy file model ONNX: {model_path}. Hãy chạy export_model.py trước."
            )

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        opts.inter_op_num_threads = 1
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        self.session = ort.InferenceSession(
            model_path, sess_options=opts, providers=["CPUExecutionProvider"]
        )
        self.input_name = self.session.get_inputs()[0].name
        self.input_size = input_size

    def detect_persons(self, frame: np.ndarray, conf_thresh: float = 0.45, nms_thresh: float = 0.45):
        orig_h, orig_w = frame.shape[:2]

        img, scale, pad_x, pad_y = letterbox(frame, self.input_size)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        blob = np.transpose(img, (2, 0, 1))[np.newaxis, ...]

        outputs = self.session.run(None, {self.input_name: blob})[0]
        preds = np.squeeze(outputs, axis=0).T  # Shape: (N, 84)

        class_scores = preds[:, 4:]
        class_ids = np.argmax(class_scores, axis=1)
        person_scores = preds[:, 4]

        # Chỉ giữ đối tượng có class cao nhất là 0 (Person) và vượt ngưỡng tin cậy
        mask = (class_ids == 0) & (person_scores >= conf_thresh)
        filtered_preds = preds[mask]
        filtered_scores = person_scores[mask]

        if len(filtered_scores) == 0:
            return []

        boxes = []
        for row in filtered_preds:
            cx, cy, w, h = row[0], row[1], row[2], row[3]
            x1 = int(round((cx - w / 2.0 - pad_x) / scale))
            y1 = int(round((cy - h / 2.0 - pad_y) / scale))
            x2 = int(round((cx + w / 2.0 - pad_x) / scale))
            y2 = int(round((cy + h / 2.0 - pad_y) / scale))

            x1 = max(0, min(orig_w - 1, x1))
            y1 = max(0, min(orig_h - 1, y1))
            x2 = max(0, min(orig_w - 1, x2))
            y2 = max(0, min(orig_h - 1, y2))

            bw = x2 - x1
            bh = y2 - y1
            if bw > 2 and bh > 2:
                boxes.append([x1, y1, bw, bh])

        if not boxes:
            return []

        indices = cv2.dnn.NMSBoxes(boxes, filtered_scores[: len(boxes)].tolist(), conf_thresh, nms_thresh)
        results = []
        if len(indices) > 0:
            for i in np.array(indices).flatten():
                x, y, bw, bh = boxes[i]
                results.append((x, y, x + bw, y + bh, float(filtered_scores[i])))
        return results


def send_telegram_async(text: str, frame: np.ndarray = None, force: bool = False):
    """Tầng 4: Gửi ảnh và tin nhắn Telegram bất đồng bộ để không chặn vòng lặp AI."""
    if not telegram_enabled():
        logger.warning("[Telegram] Chưa cấu hình BOT_TOKEN / CHAT_ID trong .env -> Bỏ qua gửi tin.")
        return
    if not force and not is_send_telegram_enabled():
        return

    frame_copy = None if frame is None else frame.copy()

    def _worker():
        try:
            if frame_copy is not None:
                url = f"https://api.telegram.org/bot{BOT_TOKEN}/sendPhoto"
                ok, encoded = cv2.imencode(".jpg", frame_copy, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
                if not ok:
                    return
                files = {"photo": ("alert.jpg", encoded.tobytes(), "image/jpeg")}
                data = {"chat_id": CHAT_ID, "caption": text}
                resp = requests.post(url, data=data, files=files, timeout=15)
            else:
                url = f"https://api.telegram.org/bot{BOT_TOKEN}/sendMessage"
                resp = requests.post(url, data={"chat_id": CHAT_ID, "text": text}, timeout=10)

            if resp.status_code != 200:
                logger.error("[Telegram] API trả lỗi %s: %s", resp.status_code, resp.text[:200])
        except Exception as exc:
            logger.error("[Telegram] Lỗi gửi tin: %s", exc)

    threading.Thread(target=_worker, name="telegram-sender", daemon=True).start()


_video_record_locks: dict[str, threading.Lock] = {}
_video_locks_guard = threading.Lock()


def _get_camera_video_lock(cam_name: str) -> threading.Lock:
    with _video_locks_guard:
        if cam_name not in _video_record_locks:
            _video_record_locks[cam_name] = threading.Lock()
        return _video_record_locks[cam_name]


def get_ffmpeg_executable() -> str | None:
    """Ưu tiên ffmpeg hệ thống (EC2/Docker), dự phòng dùng ffmpeg đi kèm imageio-ffmpeg (Windows)."""
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None


def to_main_stream_url(base_rtsp_url: str) -> str:
    """Chuyển đường dẫn RTSP luồng phụ sang luồng chính (4MP/HD) cho Imou, Ezviz, Tapo, Xiaomi go2rtc."""
    if "subtype=1" in base_rtsp_url:
        return base_rtsp_url.replace("subtype=1", "subtype=0")
    if "subtype=sd" in base_rtsp_url:
        return base_rtsp_url.replace("subtype=sd", "subtype=hd")
    if "/sub/" in base_rtsp_url:
        return base_rtsp_url.replace("/sub/", "/main/")
    stripped = base_rtsp_url.rstrip("/")
    if stripped.endswith("/stream2"):
        return stripped[:-8] + "/stream1"
    if stripped.endswith("_sd"):
        return stripped[:-3] + "_hd"
    return base_rtsp_url


def get_video_rtsp_url(base_rtsp_url: str, use_main_stream: bool = VIDEO_USE_MAIN_STREAM) -> str:
    return to_main_stream_url(base_rtsp_url) if use_main_stream else base_rtsp_url


def record_and_send_video_async(
    caption: str,
    duration: int = VIDEO_DURATION,
    rtsp_url: str = "",
    cam_name: str = "Camera",
    use_main_stream: bool = VIDEO_USE_MAIN_STREAM,
):
    """Quay clip RTSP bất đồng bộ bằng FFmpeg (-c:v copy siêu nhẹ CPU) rồi gửi về Telegram."""
    if not RECORD_VIDEO or not telegram_enabled() or not is_send_telegram_enabled():
        return

    src_base = rtsp_url or RTSP_URL
    lock = _get_camera_video_lock(cam_name)
    if not lock.acquire(blocking=False):
        logger.info("[Video][%s] Đang có luồng quay clip khác chạy -> Bỏ qua đợt này.", cam_name)
        return

    def _worker():
        tmp_dir = Path(LOG_FILE).parent
        tmp_dir.mkdir(parents=True, exist_ok=True)
        safe_tag = "".join(ch if ch.isalnum() else "_" for ch in cam_name)[:20]
        clip_path = tmp_dir / f"clip_{safe_tag}_{int(time.time())}.mp4"
        try:
            ffmpeg_bin = get_ffmpeg_executable()
            if not ffmpeg_bin:
                logger.error("[Video][%s] Không tìm thấy FFmpeg (cài ffmpeg hoặc pip install imageio-ffmpeg).", cam_name)
                return

            rtsp_src = get_video_rtsp_url(src_base, use_main_stream)
            codec_args = build_mp4_codec_args(
                ffmpeg_bin, rtsp_src, record_audio=VIDEO_RECORD_AUDIO, force_aac=True
            )
            cmd = [
                ffmpeg_bin,
                "-y",
                "-loglevel", "error",
                "-rtsp_transport", "tcp",
                "-i", rtsp_src,
                "-t", str(duration),
                *codec_args,
                "-movflags", "+faststart",
                str(clip_path),
            ]

            logger.info("[Video][%s] Bắt đầu quay clip %ds...", cam_name, duration)
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=duration + 25)
            if proc.returncode != 0 or not clip_path.exists() or clip_path.stat().st_size < 1024:
                logger.error(
                    "[Video][%s] Quay clip thất bại (code=%s): %s",
                    cam_name,
                    proc.returncode,
                    (proc.stderr or "").strip()[:300],
                )
                return

            size_mb = clip_path.stat().st_size / (1024 * 1024)
            logger.info("[Video][%s] Quay xong (%.2f MB), đang gửi lên Telegram...", cam_name, size_mb)

            url = f"https://api.telegram.org/bot{BOT_TOKEN}/sendVideo"
            with open(clip_path, "rb") as f:
                resp = requests.post(
                    url,
                    data={
                        "chat_id": CHAT_ID,
                        "caption": caption,
                        "duration": duration,
                        "supports_streaming": "true",
                    },
                    files={"video": (clip_path.name, f, "video/mp4")},
                    timeout=60,
                )
            if resp.status_code == 200:
                logger.info("[Video][%s] Đã gửi clip cảnh báo về Telegram thành công!", cam_name)
            else:
                logger.error("[Video][%s] Telegram sendVideo lỗi %s: %s", cam_name, resp.status_code, resp.text[:200])
        except subprocess.TimeoutExpired:
            logger.error("[Video][%s] FFmpeg bị timeout khi quay clip RTSP.", cam_name)
        except Exception as exc:
            logger.error("[Video][%s] Lỗi quay/gửi clip: %s", cam_name, exc)
        finally:
            try:
                if clip_path.exists():
                    clip_path.unlink()
            except OSError:
                pass
            lock.release()

    threading.Thread(target=_worker, name=f"video-{cam_name}", daemon=True).start()


RISK_RANK = {"low": 0, "medium": 1, "high": 2}
RISK_BADGE = {
    "low": "🟢 Mức độ: Thấp",
    "medium": "🟡 Mức độ: Cần chú ý",
    "high": "🔴 Mức độ: ĐÁNG NGỜ / CẢNH BÁO CAO",
}


_gemini_state_lock = threading.Lock()
_gemini_last_call_by_cam: dict[str, float] = {}
_gemini_backoff_until: float = 0.0
_gemini_key_idx: int = 0


def gemini_ready() -> bool:
    return GEMINI_ENABLED and len(GEMINI_API_KEYS) > 0


def _is_night_hour(hour: int | None = None) -> bool:
    h = time.localtime().tm_hour if hour is None else hour
    start = GEMINI_NIGHT_START_HOUR
    end = GEMINI_NIGHT_END_HOUR
    if start == end:
        return False
    if start < end:
        return start <= h < end
    return h >= start or h < end


def should_call_gemini(cam_name: str, now: float | None = None) -> tuple[bool, str]:
    """Kiểm tra có nên gọi Gemini không nhằm tiết kiệm quota tối đa."""
    if not gemini_ready():
        return False, "disabled"

    cur = time.time() if now is None else now
    with _gemini_state_lock:
        if cur < _gemini_backoff_until:
            remain = int(_gemini_backoff_until - cur)
            return False, f"backoff_429 ({remain}s)"

        last_call = _gemini_last_call_by_cam.get(cam_name, 0.0)
        cooldown = GEMINI_NIGHT_COOLDOWN_SECONDS if _is_night_hour() else GEMINI_COOLDOWN_SECONDS
        if cur - last_call < cooldown:
            return False, f"cooldown ({int(cooldown - (cur - last_call))}s)"

        _gemini_last_call_by_cam[cam_name] = cur
        return True, "ok"


def _encode_gemini_image(frame: np.ndarray) -> str | None:
    h, w = frame.shape[:2]
    if w > 640:
        nh = max(1, int(round(h * (640.0 / w))))
        frame = cv2.resize(frame, (640, nh))
    ok, encoded = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 75])
    if not ok:
        return None
    return base64.b64encode(encoded.tobytes()).decode("ascii")


def analyze_frame_with_gemini(frame: np.ndarray, ts: str, cam_name: str = "Camera") -> dict | None:
    """Tầng 4B (Cấp 3): Dùng Gemini Flash phân tích ngữ cảnh, hành vi và lọc báo động giả."""
    global _gemini_backoff_until, _gemini_key_idx
    if not gemini_ready():
        return None

    img_b64 = _encode_gemini_image(frame)
    if not img_b64:
        return None

    prompt = (
        f"Bạn là trợ lý camera an ninh gia đình. Ảnh này chụp từ camera '{cam_name}' lúc {ts}.\n"
        "Hãy phân tích ảnh và trả về DUY NHẤT một JSON hợp lệ với đúng 3 trường:\n"
        '{\n'
        '  "has_person": true hoặc false (có thật sự có con người trong ảnh không, tránh nhầm quần áo/đồ vật/thú cưng),\n'
        '  "risk_level": "low" | "medium" | "high" '
        '(low: sinh hoạt bình thường/đi ngang; medium: đứng trước cửa/giao hàng/người lạ quan sát; '
        'high: hành vi đáng ngờ như leo rào, che mặt, rình mò, đột nhập, xuất hiện ban đêm bất thường),\n'
        '  "summary": "Mô tả ngắn gọn 1-2 câu tiếng Việt về người trong ảnh (trang phục, vị trí, đang làm gì)."\n'
        '}'
    )
    payload = {
        "contents": [
            {
                "parts": [
                    {"text": prompt},
                    {"inline_data": {"mime_type": "image/jpeg", "data": img_b64}},
                ]
            }
        ],
        "generationConfig": {
            "temperature": 0.2,
            "maxOutputTokens": 256,
            "responseMimeType": "application/json",
        },
    }

    models_to_try = [GEMINI_MODEL] + [m for m in GEMINI_FALLBACK_MODELS if m != GEMINI_MODEL]
    num_keys = len(GEMINI_API_KEYS)

    with _gemini_state_lock:
        start_key_idx = _gemini_key_idx % num_keys

    saw_429 = False
    for k_offset in range(num_keys):
        key_idx = (start_key_idx + k_offset) % num_keys
        api_key = GEMINI_API_KEYS[key_idx]
        for model_name in models_to_try:
            url = (
                f"https://generativelanguage.googleapis.com/v1beta/models/"
                f"{model_name}:generateContent?key={api_key}"
            )
            try:
                resp = requests.post(url, json=payload, timeout=20)
                if resp.status_code == 429:
                    saw_429 = True
                    logger.warning("[Gemini] Model %s (key #%d) hết quota 429, thử dự phòng...", model_name, key_idx + 1)
                    continue
                if resp.status_code != 200:
                    logger.warning("[Gemini] API lỗi %s (%s): %s", resp.status_code, model_name, resp.text[:160])
                    continue

                data = resp.json()
                raw_text = (
                    data.get("candidates", [{}])[0]
                    .get("content", {})
                    .get("parts", [{}])[0]
                    .get("text", "")
                    .strip()
                )
                if raw_text.startswith("```"):
                    raw_text = raw_text.strip("`").removeprefix("json").strip()

                parsed = json.loads(raw_text)
                has_person = bool(parsed.get("has_person", True))
                risk = str(parsed.get("risk_level", "low")).strip().lower()
                if risk not in RISK_RANK:
                    risk = "low"
                summary = str(parsed.get("summary", "")).strip()

                with _gemini_state_lock:
                    _gemini_key_idx = key_idx
                return {"has_person": has_person, "risk_level": risk, "summary": summary}
            except Exception as exc:
                logger.warning("[Gemini] Lỗi gọi %s: %s", model_name, exc)

    if saw_429:
        with _gemini_state_lock:
            _gemini_backoff_until = time.time() + GEMINI_429_BACKOFF_SECONDS
        logger.warning(
            "[Gemini] Tất cả key/model đều chạm giới hạn 429 -> tạm nghỉ Gemini %ds (chỉ gửi cảnh báo YOLO).",
            int(GEMINI_429_BACKOFF_SECONDS),
        )
    return None


_recent_alerts = deque(maxlen=30)
_alerts_lock = threading.Lock()


def _record_alert_event(cam_name: str, ts: str, person_count: int, risk: str, summary: str, filtered: bool = False):
    with _alerts_lock:
        _recent_alerts.appendleft(
            {
                "camera": cam_name,
                "time": ts,
                "persons": person_count,
                "risk": risk,
                "summary": summary,
                "filtered": filtered,
            }
        )


def get_recent_alerts() -> list[dict]:
    with _alerts_lock:
        return list(_recent_alerts)


def handle_person_alert_async(
    raw_frame: np.ndarray,
    annotated_frame: np.ndarray,
    person_count: int,
    ts: str,
    cam_name: str = "Camera",
    rtsp_url: str = "",
    use_main_stream: bool = VIDEO_USE_MAIN_STREAM,
):
    """Phân tích ngữ cảnh bằng Gemini (nếu bật) rồi gửi ảnh + quay clip về Telegram."""
    raw_copy = raw_frame.copy()
    ann_copy = annotated_frame.copy()

    def _worker():
        if not is_send_telegram_enabled():
            _record_alert_event(
                cam_name,
                ts,
                person_count,
                "low",
                f"Phát hiện {person_count} người (đang tắt Send Telegram).",
                filtered=False,
            )
            return

        analysis = None
        allowed, reason = should_call_gemini(cam_name)
        if allowed:
            analysis = analyze_frame_with_gemini(raw_copy, ts, cam_name=cam_name)
        elif reason != "disabled":
            logger.info("[Gemini][%s] Bỏ qua để tiết kiệm quota (%s) -> Gửi cảnh báo thường.", cam_name, reason)

        if analysis is not None:
            if GEMINI_FILTER_FALSE_POSITIVE and not analysis["has_person"]:
                logger.info(
                    "[Gemini][%s] Xác nhận báo động giả (không có người) -> Bỏ qua: %s",
                    cam_name,
                    analysis["summary"],
                )
                _record_alert_event(cam_name, ts, 0, "low", f"[Bỏ qua báo giả] {analysis['summary']}", filtered=True)
                return

            risk = analysis["risk_level"]
            min_rank = RISK_RANK.get(GEMINI_MIN_RISK, 0)
            if RISK_RANK.get(risk, 0) < min_rank:
                logger.info(
                    "[Gemini][%s] Bỏ qua vì rủi ro (%s) < ngưỡng (%s): %s",
                    cam_name,
                    risk,
                    GEMINI_MIN_RISK,
                    analysis["summary"],
                )
                _record_alert_event(cam_name, ts, person_count, risk, f"[Dưới ngưỡng] {analysis['summary']}", filtered=True)
                return

            badge = RISK_BADGE.get(risk, RISK_BADGE["low"])
            summary = analysis["summary"] or f"Phát hiện {person_count} người."
            photo_caption = f"🚨 [{cam_name}] Phát hiện {person_count} người lúc {ts}\n{badge}\n🧠 AI: {summary}"
            video_caption = f"🎬 [{cam_name}] Clip {VIDEO_DURATION}s lúc {ts}\n🧠 {summary}"
            _record_alert_event(cam_name, ts, person_count, risk, summary, filtered=False)
        else:
            photo_caption = f"🚨 [{cam_name}] Phát hiện {person_count} người lúc {ts}"
            video_caption = f"🎬 [{cam_name}] Clip {VIDEO_DURATION}s phát hiện {person_count} người lúc {ts}"
            _record_alert_event(cam_name, ts, person_count, "low", f"Phát hiện {person_count} người.", filtered=False)

        send_telegram_async(photo_caption, ann_copy)
        record_and_send_video_async(
            video_caption,
            duration=VIDEO_DURATION,
            rtsp_url=rtsp_url,
            cam_name=cam_name,
            use_main_stream=use_main_stream,
        )

    threading.Thread(target=_worker, name=f"alert-{cam_name}", daemon=True).start()


def to_motion_gray(frame: np.ndarray, target_width: int = 320) -> np.ndarray:
    """Thu nhỏ giữ nguyên tỷ lệ ảnh (tự thích ứng 4:3 hoặc 16:9 của Imou A42P)."""
    h, w = frame.shape[:2]
    target_height = max(1, int(round(h * (target_width / float(w)))))
    small = cv2.resize(frame, (target_width, target_height))
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    return cv2.GaussianBlur(gray, (11, 11), 0)


def has_motion(prev_gray: np.ndarray, curr_gray: np.ndarray, min_area: int) -> bool:
    """Tầng 2: Lọc chuyển động cơ bản, chỉ đánh thức AI khi có vật thể di chuyển."""
    if prev_gray.shape != curr_gray.shape:
        return False
    diff = cv2.absdiff(prev_gray, curr_gray)
    _, thresh = cv2.threshold(diff, 18, 255, cv2.THRESH_BINARY)
    thresh = cv2.dilate(thresh, None, iterations=2)
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for contour in contours:
        if cv2.contourArea(contour) >= min_area:
            return True
    return False


def load_raw_cameras() -> list[dict]:
    """Đọc toàn bộ danh sách camera trong cameras.json (kể cả camera đang tắt), tự gán id nếu thiếu."""
    changed = False
    items: list[dict] = []
    if os.path.exists(CAMERAS_FILE):
        try:
            with open(CAMERAS_FILE, "r", encoding="utf-8") as f:
                raw_list = json.load(f)
            if isinstance(raw_list, list):
                for idx, item in enumerate(raw_list, start=1):
                    if not isinstance(item, dict):
                        continue
                    if not item.get("id"):
                        item["id"] = f"cam_{uuid.uuid4().hex[:8]}"
                        changed = True
                    item.setdefault("name", f"Camera {idx}")
                    item.setdefault("rtsp_url", "")
                    item.setdefault("enabled", True)
                    item.setdefault("motion_min_area", MOTION_MIN_AREA)
                    item.setdefault("conf_threshold", CONF_THRESHOLD)
                    item.setdefault("video_use_main_stream", VIDEO_USE_MAIN_STREAM)
                    item.setdefault("nvr_use_main_stream", NVR_USE_MAIN_STREAM)
                    items.append(item)
        except Exception as exc:
            logger.error("[Config] Lỗi đọc %s: %s", CAMERAS_FILE, exc)
    elif RTSP_URL and "MA_SAFETY_CODE" not in RTSP_URL:
        items.append(
            {
                "id": "cam_default",
                "name": "Camera 1",
                "rtsp_url": RTSP_URL,
                "enabled": True,
                "motion_min_area": MOTION_MIN_AREA,
                "conf_threshold": CONF_THRESHOLD,
                "video_use_main_stream": VIDEO_USE_MAIN_STREAM,
                "nvr_use_main_stream": NVR_USE_MAIN_STREAM,
            }
        )
        changed = True

    if changed and items:
        save_raw_cameras(items)
    return items


def save_raw_cameras(items: list[dict]):
    Path(CAMERAS_FILE).parent.mkdir(parents=True, exist_ok=True)
    tmp_path = Path(CAMERAS_FILE).with_suffix(".json.tmp")
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(items, f, ensure_ascii=False, indent=2)
    tmp_path.replace(CAMERAS_FILE)


def load_camera_configs() -> list[dict]:
    """Trả về danh sách các camera đang bật (enabled=True) và có RTSP_URL hợp lệ."""
    cameras = []
    for item in load_raw_cameras():
        if not item.get("enabled", True):
            continue
        url = str(item.get("rtsp_url", "")).strip()
        name = str(item.get("name", "Camera")).strip() or "Camera"
        if not url or "MA_SAFETY_CODE" in url:
            logger.warning("[Config] Bỏ qua camera '%s' vì chưa điền RTSP_URL hợp lệ.", name)
            continue
        nvr_main = bool(item.get("nvr_use_main_stream", NVR_USE_MAIN_STREAM))
        cameras.append(
            {
                "id": item["id"],
                "name": name,
                "rtsp_url": url,
                "nvr_rtsp_url": to_main_stream_url(url) if nvr_main else url,
                "motion_min_area": int(item.get("motion_min_area", MOTION_MIN_AREA)),
                "conf_threshold": float(item.get("conf_threshold", CONF_THRESHOLD)),
                "video_use_main_stream": bool(
                    item.get("video_use_main_stream", VIDEO_USE_MAIN_STREAM)
                ),
                "nvr_use_main_stream": nvr_main,
            }
        )
    return cameras


class CameraManager:
    """Quản lý chạy nền nhiều camera + dùng chung 1 model ONNX + hỗ trợ hot-reload từ Web UI."""

    def __init__(self, notify_startup: bool = True):
        self.notify_startup = notify_startup
        logger.info("[System] Đang nạp mô hình ONNX: %s (imgsz=%d, threads=%d)", MODEL_PATH, INPUT_SIZE, CPU_THREADS)
        self.detector = PersonDetectorONNX(MODEL_PATH, INPUT_SIZE, CPU_THREADS)
        self.nvr = NVRRecorderManager(
            base_dir=Path(NVR_DIR),
            enabled=NVR_ENABLED,
            segment_seconds=NVR_SEGMENT_SECONDS,
            retention_hours=NVR_RETENTION_HOURS,
            max_storage_gb=NVR_MAX_STORAGE_GB,
            record_audio=NVR_RECORD_AUDIO,
        )
        self.smart_arm = SmartArmController(
            settings_file=SETTINGS_FILE,
            settings_lock=_settings_lock,
            set_telegram_fn=set_send_telegram_enabled,
            notify_telegram_fn=lambda msg: send_telegram_async(msg, force=True),
        )
        self.timelapse = TimelapseManager(
            base_dir=BASE_DIR,
            settings_file=SETTINGS_FILE,
            settings_lock=_settings_lock,
            bot_token=BOT_TOKEN,
            chat_id=CHAT_ID,
        )
        self._lock = threading.Lock()
        self._cam_states: dict[str, dict] = {}
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

    def reload_cameras(self):
        """Đồng bộ các luồng RTSP đang chạy với file cameras.json mà không cần khởi động lại app."""
        active_list = load_camera_configs()
        active_configs = {c["id"]: c for c in active_list}
        with self._lock:
            # Dừng các camera đã bị xóa, tắt, hoặc đổi RTSP URL
            for cid in list(self._cam_states.keys()):
                st = self._cam_states[cid]
                new_cfg = active_configs.get(cid)
                if new_cfg is None or new_cfg["rtsp_url"] != st["cfg"]["rtsp_url"]:
                    logger.info("[Manager] Dừng luồng camera: %s", st["cfg"]["name"])
                    st["stream"].stop()
                    del self._cam_states[cid]
                else:
                    # Cập nhật tên / ngưỡng mà không cần cắt kết nối RTSP
                    st["cfg"] = new_cfg
                    st["stream"].name = new_cfg["name"]

            # Khởi chạy các camera mới thêm hoặc vừa bật lại
            for cid, cfg in active_configs.items():
                if cid not in self._cam_states:
                    logger.info("[Manager] Khởi chạy luồng camera: %s", cfg["name"])
                    reader = RTSPStreamReader(
                        cfg["rtsp_url"], RTSP_TIMEOUT_MS, READER_DECODE_INTERVAL, name=cfg["name"]
                    )
                    self._cam_states[cid] = {
                        "cfg": cfg,
                        "stream": reader,
                        "prev_gray": None,
                        "last_alert_time": 0.0,
                        "last_ai_time": 0.0,
                    }

        self.nvr.sync_cameras(active_list)

    def start(self):
        if self._thread and self._thread.is_alive():
            return
        self._stop_event.clear()
        self.nvr.start()
        self.reload_cameras()
        if self.notify_startup:
            with self._lock:
                names = [st["cfg"]["name"] for st in self._cam_states.values()]
            if names:
                send_telegram_async(
                    f"🟢 Hệ thống Camera AI đã khởi động ({len(names)} camera): {', '.join(names)}"
                )
        self._thread = threading.Thread(target=self._run_loop, name="camera-ai-loop", daemon=True)
        self._thread.start()

    def stop(self):
        self._stop_event.set()
        self.nvr.stop()
        if self._thread:
            self._thread.join(timeout=5)
        with self._lock:
            for st in self._cam_states.values():
                st["stream"].stop()
            self._cam_states.clear()
        logger.info("[System] Đã dừng hệ thống an toàn.")

    def get_status_map(self) -> dict[str, dict]:
        result = {}
        with self._lock:
            for cid, st in self._cam_states.items():
                healthy = st["stream"].is_healthy(STALE_FRAME_SECONDS)
                result[cid] = {
                    "running": True,
                    "connected": st["stream"].connected,
                    "healthy": healthy,
                    "last_frame_age": round(time.time() - st["stream"].last_frame_time, 1)
                    if st["stream"].last_frame_time > 0
                    else None,
                }
        return result

    def get_snapshot_jpeg(self, cam_id: str) -> bytes | None:
        with self._lock:
            st = self._cam_states.get(cam_id)
            if not st:
                return None
            frame = st["stream"].get_frame(STALE_FRAME_SECONDS)
        if frame is None:
            return None
        ok, encoded = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
        return encoded.tobytes() if ok else None

    def trigger_manual_snapshot(self, cam_id: str) -> tuple[bool, str]:
        with self._lock:
            st = self._cam_states.get(cam_id)
            if not st:
                return False, "Camera đang tắt hoặc chưa chạy."
            cname = st["cfg"]["name"]
            frame = st["stream"].get_frame(STALE_FRAME_SECONDS)
        if frame is None:
            return False, "Chưa nhận được khung hình từ camera."
        ts = time.strftime("%H:%M:%S %d/%m/%Y")
        send_telegram_async(f"📸 [{cname}] Ảnh chụp thủ công lúc {ts}", frame, force=True)
        return True, f"Đã gửi ảnh chụp từ '{cname}' về Telegram!"

    def _run_loop(self):
        last_heartbeat = time.time()
        last_aux_check = 0.0
        while not self._stop_event.is_set():
            loop_start = time.time()

            with self._lock:
                states_snapshot = list(self._cam_states.values())

            cam_cfgs = [st["cfg"] for st in states_snapshot]
            cam_name_map = {c["id"]: c["name"] for c in cam_cfgs}
            indoor_cid = self.smart_arm.resolve_indoor_cam_id(cam_cfgs)

            if loop_start - last_aux_check >= 5.0:
                last_aux_check = loop_start
                self.smart_arm.evaluate()
                self.timelapse.check_daily_schedule(cam_name_map)

            if time.time() - last_heartbeat >= HEARTBEAT_HOURS * 3600:
                if states_snapshot:
                    lines = ["💓 Heartbeat: Hệ thống Camera AI vẫn đang chạy ổn định."]
                    for st in states_snapshot:
                        cname = st["cfg"]["name"]
                        ok = st["stream"].is_healthy(STALE_FRAME_SECONDS)
                        lines.append(f"• {cname}: {'✅ Online' if ok else '⚠️ Mất tín hiệu RTSP'}")
                    send_telegram_async("\n".join(lines))
                last_heartbeat = time.time()

            for st in states_snapshot:
                cfg = st["cfg"]
                cname = cfg["name"]
                frame = st["stream"].get_frame(STALE_FRAME_SECONDS)
                if frame is None:
                    continue

                self.timelapse.maybe_capture_frame(cfg["id"], cname, frame)

                curr_gray = to_motion_gray(frame, target_width=320)
                if st["prev_gray"] is None:
                    st["prev_gray"] = curr_gray
                    continue

                eff_motion, eff_conf = self.smart_arm.get_effective_thresholds(
                    cfg["motion_min_area"], cfg["conf_threshold"]
                )
                moved = has_motion(st["prev_gray"], curr_gray, eff_motion)

                if cfg["id"] == indoor_cid:
                    self.smart_arm.record_indoor_observation(moved, curr_gray)

                if moved:
                    now = time.time()
                    if (now - st["last_alert_time"] >= COOLDOWN_SECONDS) and (
                        now - st["last_ai_time"] >= AI_MIN_INTERVAL
                    ):
                        st["last_ai_time"] = now
                        persons = self.detector.detect_persons(frame, eff_conf, NMS_THRESHOLD)
                        if persons:
                            st["last_alert_time"] = now
                            annotated = frame.copy()
                            for (x1, y1, x2, y2, conf) in persons:
                                cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 255, 0), 2)
                                cv2.putText(
                                    annotated,
                                    f"Person {conf:.0%}",
                                    (x1, max(20, y1 - 8)),
                                    cv2.FONT_HERSHEY_SIMPLEX,
                                    0.6,
                                    (0, 255, 0),
                                    2,
                                )
                            ts = time.strftime("%H:%M:%S %d/%m/%Y")
                            logger.info("[ALERT][%s] Phát hiện %d người lúc %s", cname, len(persons), ts)
                            handle_person_alert_async(
                                frame,
                                annotated,
                                len(persons),
                                ts,
                                cam_name=cname,
                                rtsp_url=cfg["rtsp_url"],
                                use_main_stream=cfg["video_use_main_stream"],
                            )

                st["prev_gray"] = curr_gray

            elapsed = time.time() - loop_start
            sleep_time = CHECK_INTERVAL - elapsed
            if sleep_time > 0:
                self._stop_event.wait(sleep_time)


def main():
    manager = CameraManager(notify_startup=True)
    stop_event = threading.Event()

    def _handle_signal(signum, _frame):
        logger.info("[System] Nhận tín hiệu dừng (%s), đang tắt gọn...", signum)
        stop_event.set()

    signal.signal(signal.SIGINT, _handle_signal)
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, _handle_signal)

    manager.start()
    try:
        while not stop_event.is_set():
            stop_event.wait(1.0)
    finally:
        manager.stop()


if __name__ == "__main__":
    main()

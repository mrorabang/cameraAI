"""Bộ điều phối tự động hóa:
1. LiveLogRingHandler: Đệm log thời gian thực (EC2 Realtime Log) xem trực tiếp trên Admin Panel.
2. SmartArmController (Chế độ 7): Tự động Bật/Tắt Cảnh giới theo giờ ngủ & chuyển động trong nhà.
3. TimelapseManager (Chế độ 8): Chụp khung hình định kỳ & ghép video Timelapse cuối ngày gửi Telegram.
"""

import json
import logging
import os
import re
import shutil
import subprocess
import threading
import time
from collections import deque
from datetime import datetime
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

from nvr_recorder import SAFE_ID_RE, _get_ffmpeg_executable

logger = logging.getLogger("imou_ai")

SAFE_TL_FILE_RE = re.compile(r"^[A-Za-z0-9_.-]{1,96}\.mp4$")
TIME_HHMM_RE = re.compile(r"^([01]\d|2[0-3]):([0-5]\d)$")


# ================= 1. REALTIME LOG RING BUFFER =================
class LiveLogRingHandler(logging.Handler):
    """Lưu vòng 400 dòng log gần nhất trong RAM với số thứ tự tăng dần để poll siêu nhẹ."""

    def __init__(self, max_lines: int = 400):
        super().__init__()
        self._lock = threading.Lock()
        self._buffer: deque[dict] = deque(maxlen=max_lines)
        self._seq = 0

    def preload_from_file(self, log_path: str, tail_lines: int = 150):
        if not log_path or not os.path.exists(log_path):
            return
        try:
            with open(log_path, "r", encoding="utf-8", errors="replace") as f:
                lines = deque(f, maxlen=tail_lines)
            with self._lock:
                for raw in lines:
                    text = raw.rstrip("\r\n")
                    if not text:
                        continue
                    self._seq += 1
                    lvl = "INFO"
                    if "[ERROR]" in text or "ERROR:" in text:
                        lvl = "ERROR"
                    elif "[WARNING]" in text or "WARNING:" in text:
                        lvl = "WARNING"
                    self._buffer.append({"seq": self._seq, "level": lvl, "text": text})
        except Exception:
            pass

    def emit(self, record: logging.LogRecord):
        try:
            msg = self.format(record)
            with self._lock:
                self._seq += 1
                self._buffer.append(
                    {
                        "seq": self._seq,
                        "level": record.levelname,
                        "text": msg,
                    }
                )
        except Exception:
            pass

    def query(self, after_seq: int = 0, level: str = "", keyword: str = "") -> dict:
        lvl_upper = level.strip().upper()
        kw_lower = keyword.strip().lower()
        with self._lock:
            latest = self._seq
            items = []
            for entry in self._buffer:
                if entry["seq"] <= after_seq:
                    continue
                if lvl_upper == "WARN_ERR" and entry["level"] not in ("WARNING", "ERROR"):
                    continue
                elif lvl_upper and lvl_upper != "ALL" and lvl_upper != "WARN_ERR" and entry["level"] != lvl_upper:
                    continue
                if kw_lower and kw_lower not in entry["text"].lower():
                    continue
                items.append(entry)
        return {"latest_seq": latest, "lines": items}


# ================= SETTINGS HELPER =================
def read_settings_dict(settings_file: str, lock: threading.Lock) -> dict:
    with lock:
        if os.path.exists(settings_file):
            try:
                with open(settings_file, "r", encoding="utf-8") as f:
                    data = json.load(f)
                if isinstance(data, dict):
                    return data
            except Exception:
                pass
    return {}


def update_settings_dict(settings_file: str, lock: threading.Lock, patch: dict) -> dict:
    with lock:
        data = {}
        if os.path.exists(settings_file):
            try:
                with open(settings_file, "r", encoding="utf-8") as f:
                    loaded = json.load(f)
                if isinstance(loaded, dict):
                    data = loaded
            except Exception:
                pass
        data.update(patch)
        Path(settings_file).parent.mkdir(parents=True, exist_ok=True)
        tmp_path = Path(settings_file).with_suffix(".json.tmp")
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        tmp_path.replace(settings_file)
        return data


def _parse_hhmm(val: str, default: str) -> tuple[int, int, str]:
    s = str(val or "").strip()
    m = TIME_HHMM_RE.match(s)
    if not m:
        m = TIME_HHMM_RE.match(default)
        s = default
    return int(m.group(1)), int(m.group(2)), s


def _is_time_in_window(now_dt: datetime, start_hhmm: str, end_hhmm: str) -> bool:
    sh, sm, _ = _parse_hhmm(start_hhmm, "23:00")
    eh, em, _ = _parse_hhmm(end_hhmm, "06:00")
    cur_min = now_dt.hour * 60 + now_dt.minute
    start_min = sh * 60 + sm
    end_min = eh * 60 + em
    if start_min == end_min:
        return False
    if start_min < end_min:
        return start_min <= cur_min < end_min
    return cur_min >= start_min or cur_min < end_min


# ================= 2. SMART ARM / DISARM (CHẾ ĐỘ 7) =================
class SmartArmController:
    """Tự động bật Cảnh giới gắt khi cả nhà đi ngủ và trả về chế độ sinh hoạt vào buổi sáng."""

    DEFAULT_CONFIG = {
        "enabled": False,
        "night_start": "23:00",
        "morning_end": "06:00",
        "quiet_minutes": 20,
        "indoor_cam_id": "auto",
        "disarm_mute_telegram": False,
    }

    def __init__(
        self,
        settings_file: str,
        settings_lock: threading.Lock,
        set_telegram_fn: Callable[[bool], bool],
        notify_telegram_fn: Callable[[str], None],
    ):
        self._settings_file = settings_file
        self._settings_lock = settings_lock
        self._set_telegram_fn = set_telegram_fn
        self._notify_telegram_fn = notify_telegram_fn
        self._lock = threading.Lock()

        self.config = dict(self.DEFAULT_CONFIG)
        self._load_config()

        self.armed_night = False
        self.last_indoor_motion_ts = time.time()
        self.last_indoor_brightness: float | None = None
        self.last_transition_text = "Chưa có chuyển trạng thái tự động"
        self._armed_date_tag = ""
        self._disarmed_date_tag = ""

    def _load_config(self):
        raw = read_settings_dict(self._settings_file, self._settings_lock).get("smart_arm")
        if isinstance(raw, dict):
            self._apply_dict(raw)

    def _apply_dict(self, raw: dict):
        if "enabled" in raw:
            self.config["enabled"] = bool(raw["enabled"])
        if "night_start" in raw:
            _, _, self.config["night_start"] = _parse_hhmm(raw["night_start"], "23:00")
        if "morning_end" in raw:
            _, _, self.config["morning_end"] = _parse_hhmm(raw["morning_end"], "06:00")
        if "quiet_minutes" in raw:
            self.config["quiet_minutes"] = max(1, min(180, int(raw["quiet_minutes"])))
        if "indoor_cam_id" in raw:
            self.config["indoor_cam_id"] = str(raw["indoor_cam_id"]).strip() or "auto"
        if "disarm_mute_telegram" in raw:
            self.config["disarm_mute_telegram"] = bool(raw["disarm_mute_telegram"])

    def update_config(self, patch: dict) -> dict:
        with self._lock:
            self._apply_dict(patch)
            cfg_copy = dict(self.config)
        update_settings_dict(self._settings_file, self._settings_lock, {"smart_arm": cfg_copy})
        logger.info(
            "[SmartArm] Cập nhật cấu hình: enabled=%s, đêm=%s->%s, yên tĩnh=%dp",
            cfg_copy["enabled"],
            cfg_copy["night_start"],
            cfg_copy["morning_end"],
            cfg_copy["quiet_minutes"],
        )
        return self.get_state()

    def set_manual_arm(self, armed: bool) -> dict:
        ts = time.strftime("%H:%M:%S %d/%m/%Y")
        with self._lock:
            self.armed_night = bool(armed)
            self.last_transition_text = (
                f"Bật Cảnh giới đêm thủ công lúc {ts}"
                if self.armed_night
                else f"Chuyển về Sinh hoạt ngày thủ công lúc {ts}"
            )
            disarm_mute = self.config["disarm_mute_telegram"]

        if armed:
            self._set_telegram_fn(True)
            logger.info("[SmartArm] Đã BẬT Cảnh giới đêm (thủ công).")
        else:
            if disarm_mute:
                self._set_telegram_fn(False)
            logger.info("[SmartArm] Đã TẮT Cảnh giới đêm (thủ công).")
        return self.get_state()

    def resolve_indoor_cam_id(self, cam_configs: list[dict]) -> str | None:
        if not cam_configs:
            return None
        pref = self.config.get("indoor_cam_id", "auto")
        if pref and pref != "auto":
            for c in cam_configs:
                if c["id"] == pref:
                    return c["id"]
        keywords = ("trong", "nha", "nhà", "phong", "phòng", "inside", "indoor", "living")
        for c in cam_configs:
            low = c["name"].lower()
            if any(k in low for k in keywords):
                return c["id"]
        return cam_configs[0]["id"]

    def record_indoor_observation(self, moved: bool, gray_frame: np.ndarray, now: float | None = None):
        cur = time.time() if now is None else now
        mean_val = float(np.mean(gray_frame))
        with self._lock:
            self.last_indoor_brightness = round(mean_val, 1)
            if moved:
                self.last_indoor_motion_ts = cur

    def evaluate(self, now_dt: datetime | None = None, now_ts: float | None = None):
        dt = datetime.now() if now_dt is None else now_dt
        cur = time.time() if now_ts is None else now_ts

        transition_action = None
        with self._lock:
            if not self.config["enabled"]:
                return
            in_night = _is_time_in_window(dt, self.config["night_start"], self.config["morning_end"])
            quiet_sec = (cur - self.last_indoor_motion_ts)
            quiet_target = self.config["quiet_minutes"] * 60.0
            day_tag = dt.strftime("%Y-%m-%d")

            if in_night and not self.armed_night:
                if quiet_sec >= quiet_target and self._armed_date_tag != f"{day_tag}_{dt.hour >= 12}":
                    self.armed_night = True
                    self._armed_date_tag = f"{day_tag}_{dt.hour >= 12}"
                    ts_str = dt.strftime("%H:%M %d/%m")
                    self.last_transition_text = (
                        f"Tự bật Cảnh giới đêm lúc {ts_str} ({int(quiet_sec // 60)}p yên tĩnh)"
                    )
                    transition_action = ("arm", ts_str, int(quiet_sec // 60), False)
            elif (not in_night) and self.armed_night:
                # Ban ngày: hễ có người dậy đi lại (quiet_sec < 15s) hoặc đã qua giờ sáng 30 phút thì tự hạ cảnh giới
                eh, em, _ = _parse_hhmm(self.config["morning_end"], "06:00")
                mins_since_morning = (dt.hour * 60 + dt.minute) - (eh * 60 + em)
                if quiet_sec < 15 or mins_since_morning >= 30:
                    self.armed_night = False
                    self._disarmed_date_tag = day_tag
                    ts_str = dt.strftime("%H:%M %d/%m")
                    self.last_transition_text = f"Tự chuyển về Sinh hoạt ngày lúc {ts_str}"
                    transition_action = ("disarm", ts_str, 0, self.config["disarm_mute_telegram"])

        if transition_action:
            kind, ts_str, q_min, mute_tele = transition_action
            if kind == "arm":
                self._set_telegram_fn(True)
                logger.info(
                    "[SmartArm] Cả nhà đã nghỉ (%dp yên tĩnh) -> Tự động BẬT Cảnh giới đêm + bật Send Telegram.",
                    q_min,
                )
                self._notify_telegram_fn(
                    f"🌙 [Smart Arm] Nhà đã yên tĩnh {q_min} phút ({ts_str}) — Đã tự động BẬT Cảnh giới đêm (độ nhạy tối đa)."
                )
            else:
                if mute_tele:
                    self._set_telegram_fn(False)
                logger.info("[SmartArm] Bước sang buổi sáng (%s) -> Tự động TẮT Cảnh giới đêm.", ts_str)

    def get_effective_thresholds(self, motion_min_area: int, conf_threshold: float) -> tuple[int, float]:
        with self._lock:
            armed = self.armed_night
        if not armed:
            return motion_min_area, conf_threshold
        eff_motion = max(120, int(round(motion_min_area * 0.55)))
        eff_conf = max(0.25, round(conf_threshold - 0.10, 2))
        return eff_motion, eff_conf

    def get_state(self) -> dict:
        with self._lock:
            quiet_min = max(0, int((time.time() - self.last_indoor_motion_ts) // 60))
            return {
                "config": dict(self.config),
                "armed_night": self.armed_night,
                "quiet_minutes_elapsed": quiet_min,
                "indoor_brightness": self.last_indoor_brightness,
                "last_transition": self.last_transition_text,
            }


# ================= 3. TIMELAPSE CUỐI NGÀY (CHẾ ĐỘ 8) =================
class TimelapseManager:
    """Chụp khung hình định kỳ siêu nhẹ và ghép clip Timelapse MP4 cuối ngày bằng FFmpeg."""

    DEFAULT_CONFIG = {
        "enabled": True,
        "interval_seconds": 120,
        "daily_time": "21:30",
        "fps": 25,
        "camera_id": "all",
        "send_telegram": True,
    }

    def __init__(
        self,
        base_dir: Path,
        settings_file: str,
        settings_lock: threading.Lock,
        bot_token: str,
        chat_id: str,
    ):
        self.frames_root = base_dir / "logs" / "timelapse_frames"
        self.output_dir = base_dir / "recordings_timelapse"
        self._settings_file = settings_file
        self._settings_lock = settings_lock
        self._bot_token = bot_token
        self._chat_id = chat_id

        self._lock = threading.Lock()
        self._render_lock = threading.Lock()
        self.config = dict(self.DEFAULT_CONFIG)
        self._load_config()

        self._last_capture_by_cam: dict[str, float] = {}
        self._last_daily_run_date: str = ""
        self.rendering = False
        self.last_status_msg = "Sẵn sàng chụp khung hình Timelapse"

    def _load_config(self):
        raw = read_settings_dict(self._settings_file, self._settings_lock).get("timelapse")
        if isinstance(raw, dict):
            self._apply_dict(raw)

    def _apply_dict(self, raw: dict):
        if "enabled" in raw:
            self.config["enabled"] = bool(raw["enabled"])
        if "interval_seconds" in raw:
            self.config["interval_seconds"] = max(15, min(3600, int(raw["interval_seconds"])))
        if "daily_time" in raw:
            _, _, self.config["daily_time"] = _parse_hhmm(raw["daily_time"], "21:30")
        if "fps" in raw:
            self.config["fps"] = max(10, min(60, int(raw["fps"])))
        if "camera_id" in raw:
            self.config["camera_id"] = str(raw["camera_id"]).strip() or "all"
        if "send_telegram" in raw:
            self.config["send_telegram"] = bool(raw["send_telegram"])

    def update_config(self, patch: dict) -> dict:
        with self._lock:
            self._apply_dict(patch)
            cfg_copy = dict(self.config)
        update_settings_dict(self._settings_file, self._settings_lock, {"timelapse": cfg_copy})
        logger.info(
            "[Timelapse] Cập nhật cấu hình: enabled=%s, chu kỳ=%ds, giờ ghép=%s, cam=%s",
            cfg_copy["enabled"],
            cfg_copy["interval_seconds"],
            cfg_copy["daily_time"],
            cfg_copy["camera_id"],
        )
        return self.get_status()

    def maybe_capture_frame(self, cam_id: str, cam_name: str, frame: np.ndarray, now: float | None = None):
        cur = time.time() if now is None else now
        with self._lock:
            if not self.config["enabled"]:
                return
            target_cam = self.config["camera_id"]
            if target_cam != "all" and target_cam != cam_id:
                return
            interval = self.config["interval_seconds"]
            last_ts = self._last_capture_by_cam.get(cam_id, 0.0)
            if cur - last_ts < interval:
                return
            self._last_capture_by_cam[cam_id] = cur

        if not SAFE_ID_RE.match(cam_id):
            return

        dt = datetime.fromtimestamp(cur)
        day_str = dt.strftime("%Y-%m-%d")
        day_dir = self.frames_root / day_str / cam_id
        day_dir.mkdir(parents=True, exist_ok=True)

        h, w = frame.shape[:2]
        target_w = 640
        target_h = max(2, int(round(h * (target_w / float(w)))))
        if target_h % 2 != 0:
            target_h += 1
        small = cv2.resize(frame, (target_w, target_h), interpolation=cv2.INTER_AREA)

        # Đóng dấu giờ nhỏ gọn góc dưới phải để xem tua nhanh biết đúng mốc giờ trong ngày
        stamp = dt.strftime("%H:%M  %d/%m")
        cv2.putText(small, stamp, (target_w - 152, target_h - 11), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(small, stamp, (target_w - 152, target_h - 11), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 1, cv2.LINE_AA)

        jpg_path = day_dir / f"f_{int(cur * 1000)}.jpg"
        ok, encoded = cv2.imencode(".jpg", small, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
        if ok:
            try:
                jpg_path.write_bytes(encoded.tobytes())
            except OSError as exc:
                logger.warning("[Timelapse][%s] Không lưu được ảnh nháp: %s", cam_name, exc)

    def check_daily_schedule(self, cam_name_map: dict[str, str], now_dt: datetime | None = None):
        dt = datetime.now() if now_dt is None else now_dt
        with self._lock:
            if not self.config["enabled"]:
                return
            th, tm, _ = _parse_hhmm(self.config["daily_time"], "21:30")
            day_str = dt.strftime("%Y-%m-%d")
            if self._last_daily_run_date == day_str:
                return
            if (dt.hour, dt.minute) != (th, tm):
                return
            self._last_daily_run_date = day_str

        logger.info("[Timelapse] Đến giờ hẹn %s -> Bắt đầu ghép Timelapse cuối ngày...", self.config["daily_time"])
        self.trigger_build_async(cam_name_map=cam_name_map, cleanup_frames=True)

    def trigger_build_async(
        self,
        cam_name_map: dict[str, str],
        only_cam_id: str = "",
        cleanup_frames: bool = False,
    ) -> tuple[bool, str]:
        if not self._render_lock.acquire(blocking=False):
            return False, "Đang có tiến trình ghép Timelapse khác chạy, vui lòng đợi ít giây."

        def _worker():
            with self._lock:
                self.rendering = True
                fps = self.config["fps"]
                send_tele = self.config["send_telegram"]
                cfg_cam = self.config["camera_id"]
            try:
                day_str = datetime.now().strftime("%Y-%m-%d")
                today_root = self.frames_root / day_str
                if not today_root.exists():
                    with self._lock:
                        self.last_status_msg = "Chưa có khung hình nháp nào trong hôm nay để ghép."
                    return

                cam_dirs = [d for d in today_root.iterdir() if d.is_dir() and SAFE_ID_RE.match(d.name)]
                if only_cam_id and only_cam_id != "all":
                    cam_dirs = [d for d in cam_dirs if d.name == only_cam_id]
                elif cfg_cam != "all":
                    cam_dirs = [d for d in cam_dirs if d.name == cfg_cam]

                built_count = 0
                for cdir in cam_dirs:
                    cid = cdir.name
                    cname = cam_name_map.get(cid, cid)
                    out_file = self._build_single_cam_timelapse(cdir, cid, cname, day_str, fps)
                    if out_file is not None:
                        built_count += 1
                        if send_tele:
                            self._send_timelapse_telegram(out_file, cname, day_str)
                        if cleanup_frames:
                            shutil.rmtree(cdir, ignore_errors=True)

                self._cleanup_old_Global(cleanup_frames)
                with self._lock:
                    if built_count > 0:
                        self.last_status_msg = f"Đã ghép xong {built_count} video Timelapse lúc {time.strftime('%H:%M:%S')}."
                    else:
                        self.last_status_msg = "Số ảnh chụp hôm nay còn quá ít (cần tối thiểu 3 ảnh) để ghép video."
            except Exception as exc:
                logger.error("[Timelapse] Lỗi ghép video: %s", exc)
                with self._lock:
                    self.last_status_msg = f"Lỗi ghép video: {exc}"
            finally:
                with self._lock:
                    self.rendering = False
                self._render_lock.release()

        threading.Thread(target=_worker, name="timelapse-builder", daemon=True).start()
        return True, "Đã bắt đầu ghép video Timelapse chạy ngầm!"

    def _build_single_cam_timelapse(
        self, frame_dir: Path, cam_id: str, cam_name: str, day_str: str, fps: int
    ) -> Path | None:
        frames = sorted(frame_dir.glob("f_*.jpg"))
        if len(frames) < 3:
            logger.info("[Timelapse][%s] Bỏ qua vì mới có %d ảnh (<3).", cam_name, len(frames))
            return None

        ffmpeg_bin = _get_ffmpeg_executable()
        if not ffmpeg_bin:
            logger.error("[Timelapse] Không tìm thấy FFmpeg.")
            return None

        self.output_dir.mkdir(parents=True, exist_ok=True)
        stamp_hms = time.strftime("%H%M%S")
        out_path = self.output_dir / f"{day_str}_{stamp_hms}_{cam_id}.mp4"
        list_file = frame_dir / "concat_list.txt"

        frame_dur = round(1.0 / float(max(1, fps)), 4)
        lines = []
        for p in frames:
            safe_p = str(p.resolve()).replace("\\", "/").replace("'", "'\\''")
            lines.append(f"file '{safe_p}'")
            lines.append(f"duration {frame_dur}")
        # FFmpeg concat demuxer yêu cầu lặp lại dòng file cuối
        last_safe = str(frames[-1].resolve()).replace("\\", "/").replace("'", "'\\''")
        lines.append(f"file '{last_safe}'")
        list_file.write_text("\n".join(lines) + "\n", encoding="utf-8")

        cmd = [
            ffmpeg_bin,
            "-y",
            "-hide_banner",
            "-loglevel", "error",
            "-f", "concat",
            "-safe", "0",
            "-i", str(list_file),
            "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2",
            "-r", str(fps),
            "-c:v", "libx264",
            "-preset", "veryfast",
            "-crf", "26",
            "-pix_fmt", "yuv420p",
            "-movflags", "+faststart",
            str(out_path),
        ]

        logger.info("[Timelapse][%s] Đang ghép %d khung hình -> %s ...", cam_name, len(frames), out_path.name)
        try:
            proc = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, timeout=180)
            if proc.returncode != 0 or not out_path.exists() or out_path.stat().st_size < 1024:
                err = proc.stderr.decode("utf-8", errors="ignore").strip()[:240]
                logger.error("[Timelapse][%s] FFmpeg lỗi (%s): %s", cam_name, proc.returncode, err)
                if out_path.exists():
                    out_path.unlink(missing_ok=True)
                return None
            size_mb = out_path.stat().st_size / (1024 * 1024)
            logger.info("[Timelapse][%s] Hoàn tất %s (%.2f MB, %d ảnh).", cam_name, out_path.name, size_mb, len(frames))
            return out_path
        finally:
            list_file.unlink(missing_ok=True)

    def _send_timelapse_telegram(self, video_path: Path, cam_name: str, day_str: str):
        if not self._bot_token or not self._chat_id or self._bot_token == "YOUR_BOT_TOKEN":
            return
        import requests

        url = f"https://api.telegram.org/bot{self._bot_token}/sendVideo"
        caption = f"🌅 Nhật ký Timelapse [{cam_name}] — Ngày {day_str}"
        try:
            with open(video_path, "rb") as f:
                resp = requests.post(
                    url,
                    data={"chat_id": self._chat_id, "caption": caption, "supports_streaming": "true"},
                    files={"video": (video_path.name, f, "video/mp4")},
                    timeout=90,
                )
            if resp.status_code == 200:
                logger.info("[Timelapse][%s] Đã gửi video Timelapse về Telegram!", cam_name)
            else:
                logger.warning("[Timelapse][%s] Gửi Telegram lỗi %s: %s", cam_name, resp.status_code, resp.text[:160])
        except Exception as exc:
            logger.warning("[Timelapse][%s] Lỗi gửi Telegram: %s", cam_name, exc)

    def _cleanup_old_Global(self, cleanup_old_frame_days: bool):
        # Xóa thư mục ảnh nháp của những ngày cũ (> 2 ngày)
        if self.frames_root.exists():
            today_str = datetime.now().strftime("%Y-%m-%d")
            for d in self.frames_root.iterdir():
                if d.is_dir() and d.name != today_str:
                    shutil.rmtree(d, ignore_errors=True)

        # Giữ tối đa 15 video Timelapse gần nhất trên đĩa
        if self.output_dir.exists():
            vids = sorted(self.output_dir.glob("*.mp4"), key=lambda p: p.stat().st_mtime, reverse=True)
            for old_v in vids[15:]:
                old_v.unlink(missing_ok=True)

    def count_today_frames(self) -> dict[str, int]:
        day_str = datetime.now().strftime("%Y-%m-%d")
        today_root = self.frames_root / day_str
        counts: dict[str, int] = {}
        if today_root.exists():
            for d in today_root.iterdir():
                if d.is_dir():
                    counts[d.name] = sum(1 for _ in d.glob("f_*.jpg"))
        return counts

    def list_videos(self, name_map: dict[str, str] | None = None) -> list[dict]:
        if not self.output_dir.exists():
            return []
        files = sorted(self.output_dir.glob("*.mp4"), key=lambda p: p.stat().st_mtime, reverse=True)
        out = []
        for p in files[:20]:
            if not SAFE_TL_FILE_RE.match(p.name):
                continue
            st = p.stat()
            parts = p.stem.split("_", 2)
            date_label = parts[0] if len(parts) >= 1 else ""
            cid = parts[2] if len(parts) >= 3 else ""
            cname = (name_map or {}).get(cid, cid or "Camera")
            out.append(
                {
                    "filename": p.name,
                    "camera_id": cid,
                    "camera_name": cname,
                    "date": date_label,
                    "time_label": datetime.fromtimestamp(st.st_mtime).strftime("%H:%M %d/%m/%Y"),
                    "size_mb": round(st.st_size / (1024 * 1024), 2),
                }
            )
        return out

    def get_status(self, name_map: dict[str, str] | None = None) -> dict:
        counts = self.count_today_frames()
        with self._lock:
            return {
                "config": dict(self.config),
                "rendering": self.rendering,
                "last_status": self.last_status_msg,
                "today_frames_total": sum(counts.values()),
                "today_frames_by_cam": counts,
                "videos": self.list_videos(name_map),
            }

"""Bộ ghi hình 24/24 xoay vòng (NVR) siêu nhẹ bằng FFmpeg (-c:v copy) + tự dọn ổ đĩa."""

import logging
import os
import re
import shutil
import subprocess
import threading
import time
from datetime import datetime
from pathlib import Path

logger = logging.getLogger("imou_ai")

SAFE_SEGMENT_NAME_RE = re.compile(r"^\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2}\.mp4$")
SAFE_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
_VIDEO_CODEC_RE = re.compile(r"Stream #\d+:\d+.*?Video:\s*([A-Za-z0-9_]+)")
_AUDIO_CODEC_RE = re.compile(r"Stream #\d+:\d+.*?Audio:\s*([A-Za-z0-9_]+)")
_CODEC_CACHE: dict[str, tuple[str, str]] = {}
_CODEC_CACHE_LOCK = threading.Lock()


def probe_rtsp_codecs(ffmpeg_bin: str, rtsp_url: str, timeout_s: float = 8.0) -> tuple[str, str]:
    """Dò nhanh codec Video/Audio của luồng RTSP (ví dụ h264/aac hoặc hevc/pcm_alaw) và cache lại."""
    with _CODEC_CACHE_LOCK:
        cached = _CODEC_CACHE.get(rtsp_url)
    if cached is not None:
        return cached

    vcodec, acodec = "unknown", "unknown"
    try:
        proc = subprocess.run(
            [
                ffmpeg_bin,
                "-hide_banner",
                "-rtsp_transport", "tcp",
                "-timeout", "8000000",
                "-i", rtsp_url,
            ],
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
        stderr = proc.stderr or ""
        vm = _VIDEO_CODEC_RE.search(stderr)
        am = _AUDIO_CODEC_RE.search(stderr)
        if vm:
            vcodec = vm.group(1).lower()
        if am:
            acodec = am.group(1).lower()
        elif "Stream #" in stderr:
            acodec = "none"
    except Exception as exc:
        logger.debug("[CodecProbe] Không dò được codec RTSP (%s): %s", rtsp_url.split("@")[-1], exc)

    if vcodec != "unknown":
        with _CODEC_CACHE_LOCK:
            _CODEC_CACHE[rtsp_url] = (vcodec, acodec)
    return vcodec, acodec


def build_mp4_codec_args(
    ffmpeg_bin: str,
    rtsp_url: str,
    record_audio: bool = True,
    force_aac: bool = False,
) -> list[str]:
    """Sinh tham số FFmpeg đóng gói MP4 tương thích mọi trình duyệt (HEVC -> hvc1, PCMA/PCMU -> AAC)."""
    vcodec, acodec = probe_rtsp_codecs(ffmpeg_bin, rtsp_url)
    args = ["-c:v", "copy"]
    if vcodec in ("hevc", "h265"):
        args += ["-tag:v", "hvc1"]

    if not record_audio or acodec == "none":
        args += ["-an"]
    elif not force_aac and acodec == "aac":
        args += ["-c:a", "copy"]
    else:
        args += ["-c:a", "aac", "-b:a", "64k", "-ac", "1"]
    return args


def _get_ffmpeg_executable() -> str | None:
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None


class CameraSegmentRecorder:
    """Chạy 1 tiến trình FFmpeg ghi liên tục RTSP -> các đoạn MP4 10 phút cho 1 camera."""

    def __init__(
        self,
        cam_id: str,
        cam_name: str,
        rtsp_url: str,
        output_dir: Path,
        segment_seconds: int = 300,
        record_audio: bool = True,
    ):
        self.cam_id = cam_id
        self.cam_name = cam_name
        self.rtsp_url = rtsp_url
        self.output_dir = output_dir / cam_id
        self.segment_seconds = max(30, int(segment_seconds))
        self.record_audio = record_audio

        self._stop_event = threading.Event()
        self._proc: subprocess.Popen | None = None
        self._proc_lock = threading.Lock()
        self._thread = threading.Thread(
            target=self._run, name=f"nvr-{cam_id}", daemon=True
        )
        self._thread.start()

    def _terminate_proc(self):
        with self._proc_lock:
            proc = self._proc
        if proc is None or proc.poll() is not None:
            return
        try:
            if proc.stdin:
                proc.stdin.write(b"q\n")
                proc.stdin.flush()
            proc.wait(timeout=5)
        except Exception:
            try:
                proc.terminate()
                proc.wait(timeout=3)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass

    def stop(self):
        self._stop_event.set()
        self._terminate_proc()
        self._thread.join(timeout=6)

    def _run(self):
        ffmpeg_bin = _get_ffmpeg_executable()
        if not ffmpeg_bin:
            logger.error("[NVR][%s] Không tìm thấy FFmpeg để ghi hình 24/24.", self.cam_name)
            return

        self.output_dir.mkdir(parents=True, exist_ok=True)
        out_pattern = str(self.output_dir / "%Y-%m-%d_%H-%M-%S.mp4")

        while not self._stop_event.is_set():
            codec_args = build_mp4_codec_args(
                ffmpeg_bin, self.rtsp_url, record_audio=self.record_audio
            )
            cmd = [
                ffmpeg_bin,
                "-hide_banner",
                "-loglevel", "error",
                "-fflags", "+genpts",
                "-rtsp_transport", "tcp",
                "-timeout", "15000000",
                "-i", self.rtsp_url,
                *codec_args,
            ]

            cmd += [
                "-f", "segment",
                "-segment_time", str(self.segment_seconds),
                "-segment_format", "mp4",
                "-segment_format_options", "movflags=+faststart",
                "-reset_timestamps", "1",
                "-strftime", "1",
                out_pattern,
            ]

            logger.info("[NVR][%s] Bắt đầu ghi hình 24/24 (mỗi đoạn %ds)...", self.cam_name, self.segment_seconds)
            proc = None
            try:
                # Không dùng stderr=PIPE để tránh đầy buffer 64KB gây deadlock FFmpeg
                proc = subprocess.Popen(
                    cmd,
                    stdin=subprocess.PIPE,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
                with self._proc_lock:
                    self._proc = proc

                while not self._stop_event.is_set():
                    if proc.poll() is not None:
                        break
                    self._stop_event.wait(1.0)

                if self._stop_event.is_set():
                    self._terminate_proc()
                    break

                logger.warning(
                    "[NVR][%s] Luồng ghi dừng (code=%s). Thử lại sau 5s...",
                    self.cam_name,
                    proc.returncode,
                )
            except Exception as exc:
                logger.error("[NVR][%s] Lỗi chạy FFmpeg NVR: %s", self.cam_name, exc)
            finally:
                with self._proc_lock:
                    self._proc = None

            self._stop_event.wait(5.0)


class NVRRecorderManager:
    """Quản lý ghi hình 24/24 cho nhiều camera + tự động xoay vòng 48h / giới hạn GB."""

    def __init__(
        self,
        base_dir: Path,
        enabled: bool = True,
        segment_seconds: int = 300,
        retention_hours: float = 48.0,
        max_storage_gb: float = 20.0,
        min_free_gb: float = 2.5,
        record_audio: bool = True,
    ):
        self.base_dir = Path(base_dir)
        self.enabled = enabled
        self.segment_seconds = segment_seconds
        self.retention_hours = retention_hours
        self.max_storage_bytes = int(max_storage_gb * 1024 * 1024 * 1024)
        self.min_free_bytes = int(min_free_gb * 1024 * 1024 * 1024)
        self.record_audio = record_audio

        self._lock = threading.Lock()
        self._recorders: dict[str, CameraSegmentRecorder] = {}
        self._stop_event = threading.Event()
        self._cleanup_thread: threading.Thread | None = None

    def start(self):
        if not self.enabled:
            logger.info("[NVR] Ghi hình 24/24 đang tắt (NVR_ENABLED=false).")
            return
        self.base_dir.mkdir(parents=True, exist_ok=True)
        self._stop_event.clear()
        if self._cleanup_thread is None or not self._cleanup_thread.is_alive():
            self._cleanup_thread = threading.Thread(
                target=self._cleanup_loop, name="nvr-cleanup", daemon=True
            )
            self._cleanup_thread.start()

    def stop(self):
        self._stop_event.set()
        with self._lock:
            recs = list(self._recorders.values())
            self._recorders.clear()
        for rec in recs:
            rec.stop()
        if self._cleanup_thread:
            self._cleanup_thread.join(timeout=3)

    def sync_cameras(self, active_configs: list[dict]):
        """Đồng bộ luồng ghi hình 24/24 với danh sách camera đang bật."""
        if not self.enabled:
            return
        self.base_dir.mkdir(parents=True, exist_ok=True)
        cfg_map = {c["id"]: c for c in active_configs if SAFE_ID_RE.match(str(c.get("id", "")))}

        with self._lock:
            for cid in list(self._recorders.keys()):
                rec = self._recorders[cid]
                new_cfg = cfg_map.get(cid)
                target_url = new_cfg.get("nvr_rtsp_url", new_cfg["rtsp_url"]) if new_cfg else None
                if new_cfg is None or target_url != rec.rtsp_url:
                    logger.info("[NVR] Dừng ghi hình camera: %s", rec.cam_name)
                    rec.stop()
                    del self._recorders[cid]
                else:
                    rec.cam_name = new_cfg["name"]

            for cid, cfg in cfg_map.items():
                if cid not in self._recorders:
                    self._recorders[cid] = CameraSegmentRecorder(
                        cam_id=cid,
                        cam_name=cfg["name"],
                        rtsp_url=cfg.get("nvr_rtsp_url", cfg["rtsp_url"]),
                        output_dir=self.base_dir,
                        segment_seconds=self.segment_seconds,
                        record_audio=self.record_audio,
                    )

    def _iter_video_files(self) -> list[tuple[Path, os.stat_result]]:
        files = []
        if not self.base_dir.exists():
            return files
        for p in self.base_dir.glob("*/*.mp4"):
            try:
                st = p.stat()
                files.append((p, st))
            except OSError:
                continue
        files.sort(key=lambda item: item[1].st_mtime)
        return files

    def cleanup_once(self):
        """Xóa video quá hạn hoặc vượt ngưỡng dung lượng để bảo vệ ổ cứng EC2."""
        files = self._iter_video_files()
        if not files:
            return

        now = time.time()
        cutoff = now - self.retention_hours * 3600.0
        kept: list[tuple[Path, os.stat_result]] = []
        total_bytes = 0

        for path, st in files:
            # Không động vào file đang được FFmpeg ghi trong ~45s gần nhất
            is_active = (now - st.st_mtime) < 45
            if not is_active and st.st_mtime < cutoff:
                try:
                    path.unlink()
                    logger.info("[NVR][Cleanup] Xóa video hết hạn (>%.0fh): %s", self.retention_hours, path.name)
                    continue
                except OSError:
                    pass
            kept.append((path, st))
            total_bytes += st.st_size

        # Kiểm tra giới hạn tổng dung lượng NVR và dung lượng trống thực tế của đĩa
        try:
            disk_free = shutil.disk_usage(self.base_dir).free
        except OSError:
            disk_free = self.min_free_bytes + 1

        for path, st in kept:
            need_trim_quota = total_bytes > self.max_storage_bytes
            need_trim_disk = disk_free < self.min_free_bytes
            if not need_trim_quota and not need_trim_disk:
                break
            if (now - st.st_mtime) < 45:
                continue
            try:
                path.unlink()
                total_bytes -= st.st_size
                disk_free += st.st_size
                logger.info("[NVR][Cleanup] Xóa video cũ để giữ dung lượng an toàn: %s", path.name)
            except OSError:
                pass

    def _cleanup_loop(self):
        while not self._stop_event.is_set():
            try:
                self.cleanup_once()
            except Exception as exc:
                logger.warning("[NVR][Cleanup] Lỗi dọn dẹp: %s", exc)
            self._stop_event.wait(60.0)

    def get_storage_stats(self) -> dict:
        files = self._iter_video_files()
        total_bytes = sum(st.st_size for _, st in files)
        try:
            disk_free = shutil.disk_usage(self.base_dir).free
        except OSError:
            disk_free = 0
        return {
            "enabled": self.enabled,
            "used_gb": round(total_bytes / (1024 ** 3), 2),
            "max_gb": round(self.max_storage_bytes / (1024 ** 3), 1),
            "disk_free_gb": round(disk_free / (1024 ** 3), 2),
            "retention_hours": self.retention_hours,
            "segment_minutes": round(self.segment_seconds / 60, 1),
            "total_files": len(files),
        }

    def list_recordings(
        self, camera_id: str | None = None, name_map: dict[str, str] | None = None
    ) -> list[dict]:
        files = self._iter_video_files()
        now = time.time()
        items = []
        for path, st in reversed(files):
            cid = path.parent.name
            if camera_id and cid != camera_id:
                continue
            if not SAFE_SEGMENT_NAME_RE.match(path.name):
                continue
            if st.st_size < 4096:
                continue

            is_recording = (now - st.st_mtime) < 15
            try:
                dt = datetime.strptime(path.stem, "%Y-%m-%d_%H-%M-%S")
                date_str = dt.strftime("%Y-%m-%d")
                time_label = dt.strftime("%H:%M:%S %d/%m/%Y")
            except ValueError:
                date_str = ""
                time_label = path.stem

            items.append(
                {
                    "camera_id": cid,
                    "camera_name": (name_map or {}).get(cid, cid),
                    "filename": path.name,
                    "date": date_str,
                    "time_label": time_label,
                    "size_mb": round(st.st_size / (1024 * 1024), 2),
                    "is_recording": is_recording,
                }
            )
        return items

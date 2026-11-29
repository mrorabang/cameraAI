"""Kiểm tra nhanh kết nối RTSP tới camera Imou IPC-A42P và thử nhận diện người bằng ONNX."""

import os
import sys
import time
from pathlib import Path
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")
os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "rtsp_transport;tcp")

import cv2
from imou_edge_ai import (
    PersonDetectorONNX,
    MODEL_PATH,
    INPUT_SIZE,
    CONF_THRESHOLD,
    NMS_THRESHOLD,
    gemini_ready,
    analyze_frame_with_gemini,
)


def main():
    rtsp_url = os.getenv("RTSP_URL", "").strip()
    if not rtsp_url or "MA_SAFETY_CODE" in rtsp_url:
        print("[LỖI] Hãy mở file .env và điền đúng Safety Code vào RTSP_URL trước khi test!")
        sys.exit(1)

    masked_url = rtsp_url.split("@")[-1]
    print(f"[1/3] Đang kết nối RTSP tới {masked_url} ...")

    cap = cv2.VideoCapture(rtsp_url, cv2.CAP_FFMPEG)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    if hasattr(cv2, "CAP_PROP_OPEN_TIMEOUT_MSEC"):
        cap.set(cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 8000)

    if not cap.isOpened():
        print("[THẤT BẠI] Không mở được luồng RTSP.")
        print("  -> Kiểm tra lại Safety Code (8 ký tự VIẾT HOA) hoặc mật khẩu thiết bị trong Imou Life.")
        print("  -> Kiểm tra lại IP camera (hiện tại .env đang để 192.168.1.104).")
        sys.exit(1)

    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"[OK] Kết nối thành công! Độ phân giải: {width}x{height} | FPS báo về: {fps:.1f}")

    # Bỏ qua vài frame đầu để ổn định keyframe H.264/H.265
    frame = None
    for _ in range(10):
        ret, f = cap.read()
        if ret and f is not None:
            frame = f
            break
        time.sleep(0.1)
    cap.release()

    if frame is None:
        print("[THẤT BẠI] Kết nối được nhưng không đọc được khung hình.")
        sys.exit(1)

    raw_path = BASE_DIR / "test_frame.jpg"
    cv2.imwrite(str(raw_path), frame)
    print(f"[2/3] Đã lưu ảnh chụp thử tại: {raw_path}")

    if os.path.exists(MODEL_PATH):
        print(f"[3/3] Đang chạy thử AI nhận diện người ({MODEL_PATH})...")
        t0 = time.time()
        detector = PersonDetectorONNX(MODEL_PATH, INPUT_SIZE, threads=2)
        persons = detector.detect_persons(frame, CONF_THRESHOLD, NMS_THRESHOLD)
        dt = (time.time() - t0) * 1000
        print(f"[OK] Thời gian suy luận: {dt:.1f} ms | Số người phát hiện: {len(persons)}")
        if persons:
            for (x1, y1, x2, y2, conf) in persons:
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(
                    frame, f"Person {conf:.0%}", (x1, max(20, y1 - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2
                )
            det_path = BASE_DIR / "test_detected.jpg"
            cv2.imwrite(str(det_path), frame)
            print(f"[OK] Đã lưu ảnh có khung nhận diện tại: {det_path}")

        if gemini_ready():
            print("[4/4] Đang gọi Gemini Vision AI phân tích ngữ cảnh ảnh...")
            raw_img = cv2.imread(str(raw_path))
            ts = time.strftime("%H:%M:%S %d/%m/%Y")
            res = analyze_frame_with_gemini(raw_img, ts)
            print(f"[OK] Kết quả Gemini: {res}")
        else:
            print("[INFO] Chưa điền GEMINI_API_KEY trong .env, bỏ qua bước test Gemini Vision.")
    else:
        print(f"[INFO] Chưa có file {MODEL_PATH}, bỏ qua bước test AI.")


if __name__ == "__main__":
    main()

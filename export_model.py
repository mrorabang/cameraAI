"""Xuất mô hình YOLO11s sang ONNX (imgsz=640, simplify=True) cho nhận diện người ở xa trên CPU."""

from pathlib import Path
from ultralytics import YOLO

BASE_DIR = Path(__file__).resolve().parent


def main():
    model = YOLO("yolo11s.pt")
    exported_path = model.export(format="onnx", imgsz=640, simplify=True)
    target = BASE_DIR / "yolo11s.onnx"
    src = Path(exported_path).resolve()
    if src != target:
        src.replace(target)
    print(f"[OK] Đã xuất mô hình ONNX thành công tại: {target}")


if __name__ == "__main__":
    main()

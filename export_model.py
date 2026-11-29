"""Xuất mô hình YOLOv8n sang ONNX (imgsz=320, simplify=True) để chạy siêu nhẹ trên CPU."""

from pathlib import Path
from ultralytics import YOLO

BASE_DIR = Path(__file__).resolve().parent


def main():
    model = YOLO("yolov8n.pt")
    exported_path = model.export(format="onnx", imgsz=640, simplify=True)
    target = BASE_DIR / "yolov8n.onnx"
    src = Path(exported_path).resolve()
    if src != target:
        src.replace(target)
    print(f"[OK] Đã xuất mô hình ONNX thành công tại: {target}")


if __name__ == "__main__":
    main()

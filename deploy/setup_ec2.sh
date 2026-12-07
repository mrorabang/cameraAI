#!/usr/bin/env bash
set -euo pipefail

APP_DIR="${1:-/home/ubuntu/CameraAI}"

echo "[1/4] Cài đặt gói hệ thống trên Ubuntu EC2..."
sudo apt-get update
sudo apt-get install -y python3 python3-venv python3-pip libgl1 libglib2.0-0 ffmpeg

echo "[2/4] Tạo môi trường ảo và cài thư viện Python..."
cd "$APP_DIR"
python3 -m venv venv
source venv/bin/activate
pip install --no-cache-dir -r requirements.txt

echo "[3/4] Kiểm tra file .env và yolo11s.onnx..."
if [ ! -f "$APP_DIR/.env" ]; then
    cp "$APP_DIR/.env.example" "$APP_DIR/.env"
    echo "[LƯU Ý] Đã tạo $APP_DIR/.env từ mẫu. Hãy sửa .env trước khi khởi chạy!"
fi

if [ ! -f "$APP_DIR/yolo11s.onnx" ]; then
    echo "[CẢNH BÁO] Chưa thấy $APP_DIR/yolo11s.onnx — hãy chép từ máy tính lên!"
fi

echo "[4/4] Cài đặt dịch vụ systemd imou-ai..."
sudo cp "$APP_DIR/deploy/imou-ai.service" /etc/systemd/system/imou-ai.service
sudo sed -i "s|/home/ubuntu/CameraAI|$APP_DIR|g" /etc/systemd/system/imou-ai.service
sudo sed -i "s|User=ubuntu|User=$(whoami)|g" /etc/systemd/system/imou-ai.service
sudo systemctl daemon-reload
sudo systemctl enable imou-ai

echo "[HOÀN TẤT] Sửa file .env rồi chạy: sudo systemctl start imou-ai"
echo "Xem log trực tiếp: journalctl -u imou-ai -f"

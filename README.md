# Hệ Thống Camera AI — Imou IPC-A42P (ONNX YOLOv8n + Telegram)

Hệ thống nhận diện người siêu nhẹ sử dụng kiến trúc 4 tầng:
1. **RTSPStreamReader**: Xả buffer RTSP/TCP bằng `cap.grab()` (tiết kiệm CPU / AWS CPU Credits), có timeout chống treo mạng và tự phát hiện luồng đứng hình (`STALE_FRAME_SECONDS`).
2. **Motion Gate (OpenCV)**: Tự động giữ tỷ lệ khung hình (hỗ trợ cả `640×480` 4:3 và `640×360` 16:9 của Imou IPC-A42P), chỉ đánh thức AI khi có chuyển động.
3. **PersonDetectorONNX (YOLOv8n-320)**: Dùng **Letterbox padding** tránh méo hình người, lọc chặt class `Person`, có `AI_MIN_INTERVAL` chống quá tải CPU khi mưa gió.
4. **Telegram Alert & Rotating Logs**: Gửi ảnh bất đồng bộ, gửi Heartbeat định kỳ và tự xoay vòng file log (tối đa 2MB × 3 file).

---

## 1. Cấu hình và chạy thử ngay trên máy tính Windows (LAN)

Camera Imou IPC-A42P đã được quét thấy trong mạng LAN tại địa chỉ **`192.168.1.104`** (mở sẵn port `554`, `37777`, `80`).

1. Mở file `.env` và điền 3 thông tin:
   * `MA_SAFETY_CODE` trong `RTSP_URL` -> thay bằng **Safety Code 8 ký tự VIẾT HOA** dưới đáy camera (hoặc mật khẩu thiết bị nếu bạn đã đổi).
   * `BOT_TOKEN` -> lấy từ `@BotFather`.
   * `CHAT_ID` -> lấy từ `@userinfobot`.
2. Kiểm tra kết nối camera & chụp ảnh thử:
   ```powershell
   .\venv\Scripts\python.exe test_camera.py
   ```
   Nếu thành công, ảnh chụp sẽ lưu ở `test_frame.jpg` (và `test_detected.jpg` nếu có người).
3. Chạy hệ thống AI trực tiếp trên máy tính để kiểm thử:
   ```powershell
   .\venv\Scripts\python.exe imou_edge_ai.py
   ```

---

## 2. Triển khai chạy 24/24 trên AWS EC2

### Bước A: Kết nối camera từ mạng nhà lên EC2
Chọn 1 trong 2 cách:
* **Cách 1 (Khuyên dùng — An toàn, bất chấp CG-NAT):** Cài **Tailscale** hoặc **WireGuard** trên EC2 và Router/thiết bị mạng ở nhà để EC2 truy cập thẳng `192.168.1.104:554` qua đường hầm mã hóa.
* **Cách 2 (Mở Port + DDNS):** Mở port trên Router (ví dụ port ngoài `55443 -> 192.168.1.104:554`), đặt Firewall Router chỉ cho phép duy nhất **Elastic IP của EC2** truy cập, rồi cập nhật `RTSP_URL` trong `.env`.

### Bước B: Đẩy mã nguồn lên EC2 và chạy
```bash
# Từ máy tính Windows, chép toàn bộ thư mục lên EC2 (bao gồm yolov8n.onnx)
scp -i your-key.pem -r d:\CameraAI ubuntu@<EC2_IP>:/home/ubuntu/CameraAI
```

**Chạy bằng `systemd` (nhẹ nhất cho `t2.micro` / `t3.micro`):**
```bash
cd /home/ubuntu/CameraAI
chmod +x deploy/setup_ec2.sh
./deploy/setup_ec2.sh
nano .env   # Cập nhật RTSP_URL, BOT_TOKEN, CHAT_ID
sudo systemctl start imou-ai
journalctl -u imou-ai -f
```

**Hoặc chạy bằng Docker Compose:**
```bash
cd /home/ubuntu/CameraAI
docker compose up -d --build
docker compose logs -f
```

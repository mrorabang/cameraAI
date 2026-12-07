#!/usr/bin/env bash
set -euo pipefail

# Cài đặt go2rtc (Linux amd64) chạy nền systemd trên AWS EC2 cho Camera Xiaomi Mi Home (CS2/MISS).
# Mặc định chỉ lắng nghe nội bộ 127.0.0.1:1984 (API) và 127.0.0.1:8554 (RTSP) để bảo mật tuyệt đối.
#
# Cách chạy trên EC2:
#   sudo XIAOMI_UID="6632872040" \
#        XIAOMI_REGION="sg" \
#        XIAOMI_TOKEN="V1:..." \
#        XIAOMI_HOST="jollyrocket334.ddns.net:32108" \
#        XIAOMI_DID="1036294867" \
#        XIAOMI_MODEL="chuangmi.camera.046a01" \
#        bash deploy/setup_go2rtc_ec2.sh

GO2RTC_VERSION="${GO2RTC_VERSION:-v1.10.0}"
XIAOMI_UID="${XIAOMI_UID:-}"
XIAOMI_REGION="${XIAOMI_REGION:-sg}"
XIAOMI_TOKEN="${XIAOMI_TOKEN:-}"
XIAOMI_HOST="${XIAOMI_HOST:-}"
XIAOMI_DID="${XIAOMI_DID:-}"
XIAOMI_MODEL="${XIAOMI_MODEL:-chuangmi.camera.046a01}"

if [[ -z "$XIAOMI_UID" || -z "$XIAOMI_TOKEN" || -z "$XIAOMI_HOST" || -z "$XIAOMI_DID" ]]; then
  echo "[ERROR] Thiếu biến môi trường bắt buộc: XIAOMI_UID, XIAOMI_TOKEN, XIAOMI_HOST, XIAOMI_DID" >&2
  exit 1
fi

ARCH="$(uname -m)"
case "$ARCH" in
  x86_64|amd64) BIN_NAME="go2rtc_linux_amd64" ;;
  aarch64|arm64) BIN_NAME="go2rtc_linux_arm64" ;;
  *) echo "[ERROR] Kiến trúc CPU chưa hỗ trợ tự động: $ARCH" >&2; exit 1 ;;
esac

echo "[1/4] Tải ${BIN_NAME} (${GO2RTC_VERSION})..."
curl -fsSL "https://github.com/AlexxIT/go2rtc/releases/download/${GO2RTC_VERSION}/${BIN_NAME}" -o /usr/local/bin/go2rtc
chmod +x /usr/local/bin/go2rtc

echo "[2/4] Tạo cấu hình bảo mật /etc/go2rtc/go2rtc.yaml..."
mkdir -p /etc/go2rtc
umask 077
cat >/etc/go2rtc/go2rtc.yaml <<EOF
api:
  listen: "127.0.0.1:1984"

rtsp:
  listen: "127.0.0.1:8554"

xiaomi:
  "${XIAOMI_UID}": "${XIAOMI_TOKEN}"

streams:
  mi360_sd:
    - "xiaomi://${XIAOMI_UID}:${XIAOMI_REGION}@${XIAOMI_HOST}?did=${XIAOMI_DID}&model=${XIAOMI_MODEL}&subtype=sd&transport=udp"
  mi360_hd:
    - "xiaomi://${XIAOMI_UID}:${XIAOMI_REGION}@${XIAOMI_HOST}?did=${XIAOMI_DID}&model=${XIAOMI_MODEL}&subtype=hd&transport=udp"
EOF

echo "[3/4] Đăng ký systemd unit go2rtc.service..."
cat >/etc/systemd/system/go2rtc.service <<'EOF'
[Unit]
Description=go2rtc Xiaomi CS2 to Local RTSP Gateway
After=network-online.target
Wants=network-online.target

[Service]
Type=simple
ExecStart=/usr/local/bin/go2rtc -config /etc/go2rtc/go2rtc.yaml
Restart=always
RestartSec=3
MemoryMax=96M

[Install]
WantedBy=multi-user.target
EOF

echo "[4/4] Khởi động dịch vụ go2rtc..."
systemctl daemon-reload
systemctl enable --now go2rtc.service
sleep 2
systemctl status go2rtc.service --no-pager -n 8
echo ""
echo "[OK] go2rtc đang chạy tại rtsp://127.0.0.1:8554/mi360_sd (Sub) và rtsp://127.0.0.1:8554/mi360_hd (Main)."

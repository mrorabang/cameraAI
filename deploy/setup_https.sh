#!/usr/bin/env bash
set -euo pipefail

DOMAIN="${1:-}"
if [ -z "$DOMAIN" ]; then
    echo "Cách dùng: sudo ./deploy/setup_https.sh <ten_mien_cua_ban>.duckdns.org"
    exit 1
fi

echo "[1/3] Cài đặt Caddy Web Server (tự cấp SSL HTTPS miễn phí)..."
apt-get update
apt-get install -y debian-keyring debian-archive-keyring apt-transport-https curl
if [ ! -f /usr/share/keyrings/caddy-stable-archive-keyring.gpg ]; then
    curl -1sLf 'https://dl.cloudsmith.io/public/caddy/stable/gpg.key' | gpg --dearmor -o /usr/share/keyrings/caddy-stable-archive-keyring.gpg
fi
curl -1sLf 'https://dl.cloudsmith.io/public/caddy/stable/debian.deb.txt' > /etc/apt/sources.list.d/caddy-stable.list
apt-get update
apt-get install -y caddy

echo "[2/3] Cấu hình Reverse Proxy HTTPS cho $DOMAIN -> 127.0.0.1:5000..."
cat << EOF > /etc/caddy/Caddyfile
$DOMAIN {
    reverse_proxy 127.0.0.1:5000
}
EOF

echo "[3/3] Khởi động Caddy và tự cấp chứng chỉ Let's Encrypt..."
systemctl enable caddy
systemctl restart caddy
systemctl status caddy --no-pager || true

echo ""
echo "[HOÀN TẤT] Mở trình duyệt vào: https://$DOMAIN"
echo "(Đảm bảo EC2 Security Group đã mở cổng 80 và 443; có thể đóng cổng 5000 để bảo mật hơn.)"

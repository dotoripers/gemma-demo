#!/bin/bash
set -euo pipefail
if [[ $EUID -ne 0 ]]; then echo '실행: sudo bash setup.sh'; exit 1; fi
command -v tailscale >/dev/null 2>&1 || { echo 'Tailscale 설치 및 로그인을 먼저 완료하세요.'; exit 1; }
REAL_USER="${SUDO_USER:-}"
[[ -n "$REAL_USER" && "$REAL_USER" != root ]] || { echo '일반 사용자에서 sudo bash setup.sh 로 실행하세요.'; exit 1; }
REAL_GROUP="$(id -gn "$REAL_USER")"
D=/opt/pi-status-monitor
mkdir -p "$D"
install -m 0644 pi_status_monitor.py "$D/pi_status_monitor.py"
install -m 0644 requirements.txt "$D/requirements.txt"
install -m 0755 run.sh "$D/run.sh"
python3 -m venv "$D/.venv"
"$D/.venv/bin/pip" install --upgrade pip
"$D/.venv/bin/pip" install -r "$D/requirements.txt"
chown -R "$REAL_USER:$REAL_GROUP" "$D"
cat > /etc/systemd/system/pi-status-monitor.service <<EOF
[Unit]
Description=Raspberry Pi Tailscale-only Status Dashboard
After=network-online.target tailscaled.service
Wants=network-online.target tailscaled.service

[Service]
Type=simple
User=$REAL_USER
Group=$REAL_GROUP
WorkingDirectory=$D
ExecStart=$D/run.sh
Restart=on-failure
RestartSec=5
NoNewPrivileges=true
PrivateTmp=true
ProtectSystem=strict
ProtectHome=read-only

[Install]
WantedBy=multi-user.target
EOF
systemctl daemon-reload
systemctl enable --now pi-status-monitor.service
echo
printf '설치 완료. Tailscale 주소: '
tailscale ip -4 | head -n 1 | xargs -I{} echo "http://{}:8765"
echo '상태: sudo systemctl status pi-status-monitor'
echo '로그: sudo journalctl -u pi-status-monitor -f'

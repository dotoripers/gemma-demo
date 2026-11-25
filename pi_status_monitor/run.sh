#!/bin/bash
set -eu
# Wait for Tailscale to have an IPv4 address, then bind ONLY to that address.
for attempt in $(seq 1 60); do
  if command -v tailscale >/dev/null 2>&1; then
    HOST="$(tailscale ip -4 2>/dev/null | head -n 1 || true)"
    if [[ "$HOST" =~ ^100\. ]]; then
      export HOST
      exec /opt/pi-status-monitor/.venv/bin/python /opt/pi-status-monitor/pi_status_monitor.py
    fi
  fi
  sleep 2
done
echo 'Tailscale IPv4 address unavailable after 120 seconds.' >&2
exit 1

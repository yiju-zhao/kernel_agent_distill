#!/usr/bin/env bash
# Deploy the cross-site HTTPS queue relay to the relay VPS.
# Run from GB10 (which has `ssh vps` configured). Idempotent.
#
#   bash drkernel-lab/cluster/queue-relay/deploy.sh
#
# Prints the relay TOKEN at the end — copy it into RELAY_TOKEN on both ends.
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VPS="${VPS_HOST:-vps}"

echo "[1/3] copy shim.py -> $VPS:/tmp/"
scp "$HERE/shim.py" "$VPS:/tmp/shim.py" || { echo "scp FAILED"; exit 1; }

echo "[2/3] setup on VPS (root, single script):"
ssh "$VPS" 'sudo bash -s' <<'REMOTE'
pkill -f https_probe.py 2>/dev/null || true
mkdir -p /opt/queue-relay && echo "  dir: ok"
mv -f /tmp/shim.py /opt/queue-relay/shim.py && echo "  shim: ok"
[ -f /opt/queue-relay/cert.pem ] || openssl req -x509 -newkey rsa:2048 \
    -keyout /opt/queue-relay/key.pem -out /opt/queue-relay/cert.pem \
    -days 3650 -nodes -subj "/CN=relay" 2>/dev/null
echo "  cert: $([ -f /opt/queue-relay/cert.pem ] && echo ok || echo MISSING)"
[ -f /opt/queue-relay/token.txt ] || { umask 077; openssl rand -hex 32 > /opt/queue-relay/token.txt; }
echo "  token: $([ -f /opt/queue-relay/token.txt ] && echo ok || echo MISSING)"
chmod 600 /opt/queue-relay/token.txt /opt/queue-relay/key.pem 2>/dev/null
PY="$(command -v python3 || echo /usr/bin/python3)"
echo "  python3: $PY"
cat > /etc/systemd/system/queue-relay.service <<UNIT
[Unit]
Description=Cross-site HTTPS queue relay
After=network.target
[Service]
ExecStart=$PY /opt/queue-relay/shim.py
WorkingDirectory=/opt/queue-relay
Restart=always
RestartSec=2
User=root
[Install]
WantedBy=multi-user.target
UNIT
systemctl daemon-reload
systemctl enable queue-relay >/dev/null 2>&1 || true
systemctl restart queue-relay
echo "  service: $(systemctl is-active queue-relay)"
REMOTE

echo "[3/3] health + token"
ssh "$VPS" 'echo -n "  is-active="; systemctl is-active queue-relay; echo -n "  health="; curl -ks https://127.0.0.1/health; echo; echo -n "TOKEN="; sudo cat /opt/queue-relay/token.txt 2>/dev/null; echo'
echo
echo "If service != active, run:  ssh $VPS 'sudo journalctl -u queue-relay --no-pager -n 20'"

#!/usr/bin/env bash
# Apply the persistent dual-rail netplan on the PEER, with an auto-revert safety net.
# Run ON the peer as root: sudo bash /tmp/persist-peer-netplan.sh
set -e
NEW=/tmp/netplan-peer.yaml
CFG=/etc/netplan/01-bond0-cfg.yaml

cp "$CFG" "$CFG.bak"
install -m 600 "$NEW" "$CFG"

if ! netplan generate; then
  echo "GENERATE FAILED — restoring original, nothing applied"
  cp "$CFG.bak" "$CFG"; netplan generate; exit 1
fi

# Schedule an auto-revert in 90s. If connectivity is fine, the caller cancels it
# (kill the pid in /tmp/netplan_revert.pid). If we lose the peer, it self-heals.
nohup bash -c "sleep 90; cp '$CFG.bak' '$CFG'; netplan apply; date > /tmp/netplan_reverted" \
  >/tmp/netplan_revert.log 2>&1 &
echo $! > /tmp/netplan_revert.pid
echo "auto-revert armed (pid $(cat /tmp/netplan_revert.pid)), applying now..."

netplan apply
echo "PEER_APPLIED_OK"

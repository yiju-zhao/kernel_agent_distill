#!/usr/bin/env bash
# 2-node NCCL all-reduce across the two DGX Sparks over the RoCE fabric.
#   rank 0 = this node (gx10-090e, 192.168.1.101)
#   rank 1 = peer       (gx10-cb3e, 192.168.1.100, ssh alias "spark2")
#
# Build the image first on BOTH nodes:
#   docker build -t ncclbench ~/e84381970/drkernel-lab/cluster
#   ssh spark2 'docker build -t ncclbench /tmp/ncclbench'   # after scp'ing the dir
#
# Usage: ./run_allreduce.sh [payload_bytes]   (default 256 MiB)
set -uo pipefail

RANK0_IP=192.168.1.101
PEER=spark2
BYTES=${1:-268435456}

# Working RoCE config discovered on this cluster:
#  - NCCL_IB_GID_INDEX=3  -> RoCE v2 GID bound to the IPv4 cluster address (idx 0/1 are link-local RoCE v1 and HANG)
#  - NCCL_IB_HCA=rocep1s0f0,roceP2p1s0f0 -> DUAL RAIL (both ConnectX-7 cards).
#       Requires the two ports to be UNBONDED on separate subnets first (rail-1 = bond0 192.168.1.x,
#       rail-2 = enP2p1s0f0np0 192.168.2.x). They are on separate PCI controllers, so RoCE-LAG is N/A.
#       NOTE: the rail-2 split is currently a LIVE `ip` change only (see README) -> reverts on reboot.
#       If rail-2 isn't configured, drop roceP2p1s0f0 to run single-rail.
#  - --device=/dev/infiniband + --cap-add=IPC_LOCK -> give the container RDMA verbs access.
RUNFLAGS="--rm --network host --ipc host --gpus all --cap-add=IPC_LOCK --device=/dev/infiniband --ulimit memlock=-1 \
  -e NCCL_DEBUG=WARN -e NCCL_SOCKET_IFNAME=bond0 -e NCCL_IB_GID_INDEX=3 -e NCCL_IB_HCA=rocep1s0f0,roceP2p1s0f0"

# Use `sg docker -c` locally if this shell isn't yet in the docker group (pre-relogin); plain docker otherwise.
DOCKER_LOCAL="docker"
docker info >/dev/null 2>&1 || DOCKER_LOCAL="sg docker -c"

echo ">> rank0 (local) + rank1 ($PEER), payload $((BYTES/1024/1024)) MiB"
if [ "$DOCKER_LOCAL" = "docker" ]; then
  docker run $RUNFLAGS ncclbench 0 "$RANK0_IP" "$BYTES" &
else
  sg docker -c "docker run $RUNFLAGS ncclbench 0 $RANK0_IP $BYTES" &
fi
R0=$!
sleep 3
ssh "$PEER" "docker run $RUNFLAGS ncclbench 1 $RANK0_IP $BYTES"
wait $R0

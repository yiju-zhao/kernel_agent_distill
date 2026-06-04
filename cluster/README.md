# 2-node DGX Spark cluster — verification & NCCL benchmark

Two NVIDIA DGX Spark (GB10) units verified working as a cluster.

## Topology
| | This node | Peer |
|---|---|---|
| hostname | gx10-090e | gx10-cb3e |
| user | yubaifeng | deqiyao |
| bond0 IP | 192.168.1.101 | 192.168.1.100 |
| ssh alias | — | `spark2` (key: `~/.ssh/id_ed25519_spark`) |

- Interconnect: 2× ConnectX-7 200 GbE ports bonded (`bond0`, **balance-xor**) = 400 Gbps aggregate, MTU 9000.
- RoCE v2 active on both ports; both GB10 GPUs accessible; passwordless SSH this→peer.

## Files
- `nccl_allreduce_2node.c` — minimal 2-rank NCCL all-reduce (TCP handshake exchanges the ncclUniqueId).
- `Dockerfile` — CUDA 13.0.1 devel + bundled NCCL 2.28.3 + RDMA verbs libs (libibverbs/mlx5) + compiled bench.
- `run_allreduce.sh` — launches rank0 here + rank1 on the peer.

## Build & run
```bash
docker build -t ncclbench ~/e84381970/drkernel-lab/cluster
scp -r ~/e84381970/drkernel-lab/cluster spark2:/tmp/ncclbench && ssh spark2 'docker build -t ncclbench /tmp/ncclbench'
./run_allreduce.sh                # 256 MiB all-reduce
```

## Results

### Raw RDMA wire bandwidth (ib_write_bw, perftest)
| path | bandwidth |
|---|---|
| single rail (1 MB, 4 QP) | 99.6 Gb/s (~12.5 GB/s) |
| both rails simultaneously | 91 + 91 = **182 Gb/s (~22.8 GB/s)** |

Each "200 G" QSFP port effectively delivers **~100 Gb/s** (host-side PCIe/memory bottleneck on GB10, not config — even 4 QPs / 1 MB msgs don't exceed it). So usable aggregate ≈ 200 Gb/s, not 400.

### NCCL all-reduce busbw (GPU collective)
| transport | busbw | notes |
|---|---|---|
| TCP socket (fallback) | 1.91 GB/s | NCCL without RDMA libs in container |
| RoCE v2, single rail | 11.8 GB/s | saturates one link (~94 Gb/s) |
| **RoCE v2, dual rail** | **~17–19 GB/s** | peak ~19 @ 8 MB; ~18 @ 1 GB. ~83% of raw aggregate |
| dual rail over bond | hangs | balance-xor bond shares one GID — must unbond (below) |

## Dual-rail (rail-2) setup — LIVE only, reverts on reboot
The two ports are on separate ConnectX-7 controllers (`0000:01:00.0`, `0002:01:00.0`) → RoCE-LAG N/A.
Used as two independent NCCL rails by pulling port 2 out of the bond onto its own subnet:
```bash
# on each node (X=101 here, 100 on peer):
sudo ip link set enP2p1s0f0np0 nomaster
sudo ip addr add 192.168.2.X/24 dev enP2p1s0f0np0
sudo ip link set enP2p1s0f0np0 mtu 9000 up
# revert: sudo ip addr flush dev enP2p1s0f0np0 && sudo ip link set enP2p1s0f0np0 master bond0
```
bond0 keeps 192.168.1.x on port 1 (management/SSH untouched). To persist across reboot, move this into netplan
(`01-bond0-cfg.yaml`): bond0 with only `enp1s0f0np0`, plus a standalone `enP2p1s0f0np0` on 192.168.2.x.

## Working NCCL config (the key findings)
- `NCCL_IB_GID_INDEX=3` — RoCE **v2** GID bound to the IPv4 cluster addr. GID idx 0/1 are link-local RoCE v1 and **hang**.
- `NCCL_IB_HCA=rocep1s0f0` — single ConnectX port. Using both rails over the balance-xor bond deadlocks.
- `NCCL_SOCKET_IFNAME=bond0` — bootstrap/OOB interface.
- container: `--network host --gpus all --cap-add=IPC_LOCK --device=/dev/infiniband --ulimit memlock=-1`.

## Further tuning (not yet done)
1. **Use both 200G ports (→ ~2×):** convert the bond to 802.3ad (LACP) + enable RoCE-LAG (mlx5), or unbond and give each port its own /30 subnet so NCCL sees two real rails.
2. **GPUDirect RDMA:** current runs show `GDR 0` (staged through host). Enabling `nvidia-peermem`/gdrcopy may raise bandwidth.
3. **Persist MTU 9000:** currently a live `ip link` change; add to netplan to survive reboot.

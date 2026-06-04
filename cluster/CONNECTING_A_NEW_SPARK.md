# Connecting a new DGX Spark over the 200G ConnectX-7 link

Runbook + hard-won gotchas for adding a DGX Spark (GB10) to the cluster.
Based on NVIDIA's *Connect Two / Three Sparks* playbooks plus debugging on this
cluster (2026-06). Read the "Gotchas" section before touching anything.

---

## ⚠️ The #1 thing that bites you: phantom "shadow" interfaces

A DGX Spark has **only 2 physical QSFP ports**, but each one appears **twice** in
Linux — the GB10 reaches the one ConnectX-7 over two PCIe paths, so every port has
a primary `enp1…` name and a shadow `enP2p…` name **on the same wire**:

| Physical port | ✅ USE this | ❌ IGNORE this (shadow) |
|---|---|---|
| QSFP0 | `enp1s0f0np0` | `enP2p1s0f0np0` |
| QSFP1 | `enp1s0f1np1` | `enP2p1s0f1np1` |

> NVIDIA's rule: *"each physical QSFP port is represented by two sets of interface
> names; disregard `enP2p…`, only configure `enp1…`."*

Confirm the mapping + which port is cabled with **`ibdev2netdev`** (use the one marked
`(Up)`):
```
rocep1s0f1 port 1 ==> enp1s0f1np1 (Up)      <- the cabled port, configure THIS
roceP2p1s0f1 port 1 ==> enP2p1s0f1np1 (Up)  <- its shadow, leave alone / bring down
```

Leaving both twins active = two duplicate IPv6 link-locals answering on one cable
→ intermittent `Network is unreachable` during bootstrap, and ARP ambiguity later.
**Fix: only ever put an IP on `enp1…`, and bring the matching shadow down**
(`sudo ip link set enP2p1s0f1np1 down`).

NOTE: this also means the old "dual-rail 192.168.2.x" idea (in earlier notes) was
**bogus** — `enP2p1s0f0np0` is the *same wire* as `enp1s0f0np0`, not a second rail.
There is no second physical port behind it.

---

## Topology rules (for N nodes)

- **2 nodes** → one direct cable, back-to-back. No switch.
- **3 nodes** → **ring / triangle**, direct cables (NVIDIA "Connect Three Sparks in a
  Ring Topology"). For 3 nodes ring == full mesh; each node uses **both** QSFP ports.
- **4+ nodes** → a **QSFP switch is required** (only 2 ports/node, you run out).
- Each direct cable is its **own L2 segment → its own /24**. Do **not** try to route
  node↔node traffic through a third node (no IP-forwarding hub for NCCL).

Subnet plan on this cluster:
| Edge | Subnet |
|---|---|
| yubaifeng ↔ yaodeqi | `192.168.1.0/24` |
| yubaifeng ↔ spark3 | `192.168.3.0/24` |
| yaodeqi ↔ spark3 (future, for triangle) | `192.168.5.0/24` |

---

## Cabling

- **Use the same QSFP port number on BOTH ends** or the link won't come up
  (e.g. QSFP1↔QSFP1).
- Pull-tab (ring tab) faces the **top** of the unit; it slides in without force.
- A 0.5 m QSFP56 passive DAC is the standard cable. Direct attach, no transceiver.

---

## Procedure — the RIGHT way (netplan from the start)

Doing it with live `ip addr` **does not persist** — NetworkManager reverts it (see
Gotchas). Use netplan and you avoid the whole mess.

### 1. Physical + identify the port
Cable QSFPx↔QSFPx, then on each node:
```bash
ibdev2netdev            # find the enp1…(Up) interface = the cabled port
```

### 2. First contact with the new node (before it has an IP)
The new node has no IP on the cable yet. Two ways in:
- **WiFi (preferred if not client-isolated):** both nodes are usually on the same
  WiFi LAN; just `ssh user@<wifi-ip>`. Stable, no link-local pain.
- **IPv6 link-local over the cable:** discover the peer with
  `ping6 -c2 ff02::1%enp1s0f1np1`, then ssh to one of the responders. **Flaky** —
  prime with a `ping6` immediately before, and retry in a loop.

### 3. Install the SSH key (one time, one password)
```bash
ssh-copy-id -i ~/.ssh/id_ed25519_spark.pub <user>@<addr>
```
After this every step below is passwordless (only `sudo` will prompt).

### 4. Persist the link IP via netplan (NOT `ip addr`)
On **each** node create `/etc/netplan/40-cx7.yaml` (perms `600`):
```yaml
network:
  version: 2
  ethernets:
    enp1s0f1np1:               # the cabled enp1 port from step 1
      addresses: [192.168.3.101/24]   # .101 on yubaifeng, .103 on the new node
      dhcp4: no
      mtu: 9000                # jumbo, both ends MUST match
```
```bash
sudo chmod 600 /etc/netplan/40-cx7.yaml
sudo netplan apply
# if link-local/ARP was flaky, also silence the shadow on both ends:
sudo ip link set enP2p1s0f1np1 down
```

### 5. Verify
```bash
ping -c3 192.168.3.103
ssh spark3 hostname          # via the ~/.ssh/config alias
```

### 6. Convenience
- `/etc/hosts`: `192.168.3.103 spark3`
- `~/.ssh/config` alias (see below).

---

## Gotchas we actually hit (read these)

1. **Shadow interfaces** — see the top section. Root cause of most weirdness.
2. **Live `ip addr` does NOT stick.** On a NetworkManager-managed interface the
   manually-added IP silently disappears.
   - **Symptom:** `ip route get <peer-ip>` on the node shows the peer going out
     **`dev wlP9s9` (WiFi)** instead of the cable; the peer's `enp1…` has lost its
     `192.168.x` address; `ip neigh` on the other side is empty / `FAILED`.
   - **Fix:** configure via **netplan**, not `ip addr`. (yubaifeng's side happened to
     stick; spark3's got reverted — don't rely on either, use netplan on both.)
3. **MTU must match** on both ends (we use 9000). A mismatch lets small pings/ARP
   through but breaks real traffic.
4. **Link-local bootstrap is flaky** because of the shadow duplicates — prime with
   `ping6` and retry; or just use the WiFi path for first contact.
5. **Claude Code's tool shell can't reliably hold the cable link** (sandbox + the
   link-local flakiness). Run these commands in a **real terminal**; `sudo` and the
   raw NIC behave there.
6. **WiFi client-isolation** may or may not be on. If `ssh <peer-wifi-ip>` times out,
   the AP is isolating clients → you must use the cable. Worth testing — a working
   WiFi path is a great out-of-band safety net when reconfiguring the fabric.

---

## SSH setup (this cluster)

- One shared cluster key: `~/.ssh/id_ed25519_spark` (+ `.pub`).
- Passwordless **yubaifeng → peers** (push the `.pub` to each peer's
  `~/.ssh/authorized_keys` via `ssh-copy-id`). Reverse direction not set up.
- `~/.ssh/config` aliases (HostName = the cable IP, so no `/etc/hosts` needed):
  ```
  Host spark2          # = yaodeqi
    HostName 192.168.1.100
    User deqiyao
    IdentityFile ~/.ssh/id_ed25519_spark
  Host spark3          # = the new node
    HostName 192.168.3.103
    User bruce
    IdentityFile ~/.ssh/id_ed25519_spark
  ```
- Security: if a peer password was shared in plaintext to bootstrap the key, rotate it
  afterwards — key auth is all that's needed once installed.

---

## Sources
- DGX Spark User Guide — Spark Stacking: https://docs.nvidia.com/dgx/dgx-spark/spark-clustering.html
- Connect Two Sparks (playbook): https://github.com/NVIDIA/dgx-spark-playbooks/blob/main/nvidia/connect-two-sparks/README.md
- Connect Three Sparks (ring): https://build.nvidia.com/spark/connect-three-sparks
- Network Configuration (DeepWiki): https://deepwiki.com/NVIDIA/dgx-spark-playbooks/9.3-network-configuration
- Multi-Node Setups (DeepWiki): https://deepwiki.com/NVIDIA/dgx-spark-playbooks/7-multi-node-setups

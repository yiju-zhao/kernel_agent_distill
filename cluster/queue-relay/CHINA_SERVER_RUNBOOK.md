# 中国服务器 ↔ 跨站队列中继 · 连接操作手册

本机(NPU 验证端)通过**香港中继 VPS** 与 GB10(生成端)通信:从 `code_queue` 取 kernel 任务 →
本地 NPU 验证 → 把结果写回 `result_queue`。全程**纯 HTTPS**。

> 为什么不是 frp / 直连:本机出口的华为网关会解密+按目的地过滤,**裸 IP 会被 302 拦、frp/隧道会被 reset**,
> 只有"经代理 + 主机名 + HTTPS"能过。原理与排查见 GB10 上 `docs/distributed-inference-verification.md`。

---

## 0. 一次性设置

所有跨站文件都放在 `$HOME/eason/` 下(不放 home 根目录)。确认 `$HOME/eason/relay_client.py` 在(跨站客户端,纯标准库),再把端点和 token 存到 `$HOME/eason/.relay_env`:

```bash
mkdir -p "$HOME/eason"
# relay_client.py 应在 $HOME/eason/ 下;没有就先把它放进来
cat > "$HOME/eason/.relay_env" <<'EOF'
export RELAY_URL='https://47.76.103.20.nip.io'      # 必须用主机名,不能用裸 IP
export RELAY_TOKEN='<向中继 owner 索取:VPS /opt/queue-relay/token.txt>'
EOF
chmod 600 "$HOME/eason/.relay_env"
```

## 1. 每次连接前(两条 source,缺一不可)

```bash
source "$HOME/w84449419/npu_login_env.sh"   # 设 https_proxy —— 不 source 就连不出去
source "$HOME/eason/.relay_env"              # RELAY_URL + RELAY_TOKEN
```

> **多验证服务器(共享同一中继)时,** 在 `.relay.env` 里设 `export RELAY_SERVER_ID='S1'`(本机验证端的唯一标识,
> 匹配 `[A-Za-z0-9_-]{1,64}`)。设了之后本机只排空发给它的批次(`code_ctrl:{RELAY_SERVER_ID}:*`),
> 不会动别的服务器的任务。留空 = 旧的单服务器模式。

## 2. 冒烟测试(确认链路通)

```bash
# 健康检查(无需 token)—— 期望 {"ok": true}
curl -sk --proxy "$https_proxy" "$RELAY_URL/health" ; echo

# 看队列深度 —— 期望 {"code_queue": N, "result_queue": M}
PYTHONPATH="$HOME/eason" /home/anaconda3/bin/python3 -c 'import os,relay_client as rc; \
r=rc.Relay(os.environ["RELAY_URL"],os.environ["RELAY_TOKEN"],proxy=os.environ["https_proxy"]); \
print(r.stats())'
```

## 3. 验证循环(把沙箱调用塞进去)

```python
#!/home/anaconda3/bin/python3
import os, time, relay_client as rc

r = rc.Relay(os.environ["RELAY_URL"], os.environ["RELAY_TOKEN"],
             proxy=os.environ["https_proxy"])

def run_npu_verification(task: dict) -> dict:
    """把 task["code"] 丢进 NPU 沙箱,返回 loop 需要的反馈字段:
       compiled / correct / error_message / diff / speedup / (NPU 纯度) 。"""
    ...  # TODO: 接你的 NPU 沙箱

while True:
    task = r.dequeue("code_queue")          # 取一个任务(空则返回 None)
    if task is None:
        time.sleep(2); continue
    verdict = run_npu_verification(task)
    r.enqueue("result_queue", {"task_id": task["task_id"], **verdict})
```

把这个脚本存成 `$HOME/eason/verify_loop.py`(与 `relay_client.py` 同目录)。运行前先 `source` 那两条,并从 `$HOME/eason` 运行(或设 `PYTHONPATH=$HOME/eason`);建议 `cd "$HOME/eason" && setsid nohup ./verify_loop.py >loop.log 2>&1 &` 后台常驻。

## 4. 规则与排错

**铁律**
- **永远用主机名** `https://47.76.103.20.nip.io`,**绝不用裸 IP** `47.76.103.20`(裸 IP → 网关 302 警告页)。
- **永远先 `source npu_login_env.sh`**(否则 `https_proxy` 为空 → 连不出去)。
- **不要再跑 frp / 任何隧道** —— 过不了网关,且在风控看来像开代理。

**症状 → 原因**
| 现象 | 原因 / 处理 |
|---|---|
| `curl` 返回 `302` + `proxycontrolwarn/httpwarning` | 用了裸 IP,或没 source 代理 → 改用主机名、先 source |
| `{"error":"unauthorized"}` / HTTP 401 | `RELAY_TOKEN` 没设或不对 → 重设 `$HOME/eason/.relay_env` 里的 token |
| `{"item": null}` | 队列空,正常(GB10 还没投任务)|
| `Could not resolve host: …nip.io` | 只 source 了 `.relay_env`、漏了 `npu_login_env.sh` → `https_proxy` 为空 → curl 直连、本地解析 nip.io 失败 → 补 `source npu_login_env.sh` |
| `Connection refused` 到代理端口(如 `:6688`) | 企业代理节点挂了/登录会话过期(代理地址会随会话变)→ 重 `source npu_login_env.sh` 或重登录 NPU 环境;先用 `curl -sI --proxy "$https_proxy" https://www.baidu.com` 验证代理本身是否可用 |
| 连接超时(代理已通) | 中继 VPS 上 `queue-relay` 没跑(找 owner 查 `systemctl is-active queue-relay`)|
| `ModuleNotFoundError: relay_client` | 没设 `PYTHONPATH=$HOME/eason`、或不在 `$HOME/eason` 下跑,或 `$HOME/eason/relay_client.py` 没了 → `cd "$HOME/eason"` 再跑(或设 PYTHONPATH),或重建 |

**端点速查**
- 端点:`https://47.76.103.20.nip.io`(经 `$https_proxy`)
- 队列:`code_queue`(取任务)、`result_queue`(回结果)
- 任务形状:`{task_id, code, metadata}`;结果建议:`{task_id, compiled, correct, error_message, diff, speedup, ...}`

## 5. 批量排空模式(round-based batch / 推荐,链路不稳时)

每次排空(`once`)做一次 `GET /stats`:若 `code_ctrl==0` 立即退出(几乎不占连接);
若有整批在等,就把整批取空、逐个 NPU 验证、把结果 + `result_ctrl` 清单(最后写)推回,
然后退出。`start` 把 `once` 放进一个**后台循环**里定时跑(**不用 crontab**——绿区账号一般
没有 crontab 权限),`setsid` 脱离终端、退出登录也不死。

所有操作都收敛到一个脚本 `npu_drainer.sh`(先确认 `.relay.env` 与 `npu_login_env.sh` 路径):

```bash
cd /home/.../drkernel-lab/cluster/queue-relay
bash npu_drainer.sh start 60    # 启动后台循环,每 60s 排空一次(pid 写到 $HOME/eason/npu_drainer.pid)
bash npu_drainer.sh status      # 循环在不在跑 + 最近一次排空 + relay /stats
bash npu_drainer.sh monitor     # tail -f 排空日志($HOME/eason/drainer.log)
bash npu_drainer.sh once        # 手动跑一次
bash npu_drainer.sh stop        # 停掉后台循环 + 释放在跑的排空
```

`flock -n` 保证同一时刻只有一个排空在跑;循环每一轮都重新 source 代理 + `.relay.env`
(代理 session 轮换也能跟上);崩溃/重启后下一轮会从 inflight 文件续跑(已取出的任务不会丢)。

> 旧的逐任务常驻 worker 脚本(`run_npu_worker.sh` / `*_npu_worker_monitor.sh`)已删除
> ——它们说的是旧的 per-task 协议,不认 `code_ctrl`/`result_ctrl`,会把批任务取走却不写
> 回 manifest,导致 GB10 侧 collect 超时。批量模式只用 `npu_drainer.sh`。

## 6. 诊断 responder(按需,给 GB10 远程排错用)

当 GB10 侧要远程排查 batch 链路时,会请你**临时**起一个诊断 responder。它只读、白名单、
绑定时长后自动退出,不碰任务、不验证、不动队列里的批次。

```bash
cd /home/a00652497/bruce/rl4kernel/kernel_agent_distill
source "$HOME/w84449419/npu_login_env.sh"          # 代理(包装脚本也会 source,双保险)
bash cluster/queue-relay/run_debug_responder.sh     # 默认 20 分钟后自动退出
# 想跑久一点:
DEBUG_RESPONDER_TTL=3600 bash cluster/queue-relay/run_debug_responder.sh
```

- 它从 `cluster/queue-relay/.relay.env` 读 `RELAY_URL`/`RELAY_TOKEN`/`RELAY_SERVER_ID`
  (跟 drainer 同一份),所以 `RELAY_SERVER_ID` 要和你这台验证端一致。
- `flock` 保证同一时刻只有一个 responder;跑完会打印 `served N request(s)` 然后退出。
- 白名单诊断(只读):`config / stats / gitrev / sandbox / proxy / drainer-log / cron /
  inflight / drain-dryrun`。可在 `sandbox/npu-kernelgym/relay_debug_responder.py` 的
  `DIAGNOSTICS` 表里逐项审计。

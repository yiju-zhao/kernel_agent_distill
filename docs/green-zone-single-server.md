# Green-zone single-server bring-up (GLM + Claude Code)

**Branch:** `glm_green_zone`. Goal: run the *entire* Opus+CC pipeline on one
server inside the China green zone — GLM (via Zhipu's domestic
`open.bigmodel.cn`) as the teacher, and the **local** NPU KernelGYM as the
verifier. No GB10, no relay, no drainer.

> **This doc's first job is Phase 0: prove `claude -p` + GLM actually runs on
> the green-zone box.** Do not wire anything into the pipeline until Phase 0
> passes. Pipeline wiring is Phase 1 (end of this doc).

Why the domestic endpoint: `z.ai` is Zhipu's *international* site and won't
work from a Chinese server. The domestic endpoint is `open.bigmodel.cn`
(source: https://docs.bigmodel.cn/cn/coding-plan/tool/claude).

---

## Phase 0 — verify GLM + Claude Code in-zone

### 0.0 Prereqs
- A **Zhipu coding-plan API key** (bigmodel.cn/coding-plan → 套餐概览, personal;
  or the team dashboard — team keys differ from platform keys).
- Shell access to the green-zone Linux server, with permission to install Node.
- Know your egress path: is there an `http(s)_proxy`? Can you reach
  `open.bigmodel.cn:443` and a domestic npm mirror?

Quick reachability check (do this first — if this fails, nothing else matters):
```bash
curl -sS -o /dev/null -w '%{http_code}\n' https://open.bigmodel.cn/api/anthropic
# any HTTP response (e.g. 404/401) = reachable. Connection timeout = egress blocked.
```

### 0.1 Install Node.js (>= 18)
Anthropic's `claude.ai/install.sh` native installer is Anthropic-hosted and is
**geo-blocked from China** — do not use it. Install Node from a domestic source.

Two traps that make the naive `nvm install 20` fail in-zone: nvm's *own* repo is
on GitHub (blocked), and `nvm install` does not reliably honor
`NVM_NODEJS_ORG_MIRROR` for the download. The fix is to (a) clone nvm from the
**Gitee** mirror and (b) **manually seed** nvm's cache with a `curl`'d tarball so
nvm never reaches out. Verified procedure (ARM64 box — swap `arm64`→`x64` on
Intel hosts, and pick a version present under the mirror). **Naming gotcha:**
`uname -m` reports `aarch64`, but Node's tarballs are named **`arm64`** for the
same CPU — keep `arm64` in the URL, `…linux-aarch64.tar.gz` will 404:
```bash
# (a) install nvm itself from a domestic mirror (GitHub is blocked)
git clone https://gitee.com/mirrors/nvm.git ~/.nvm
cd ~/.nvm && git checkout v0.40.1
export NVM_DIR="$HOME/.nvm"
[ -s "$NVM_DIR/nvm.sh" ] && \. "$NVM_DIR/nvm.sh"

# (b) point nvm at the CN node mirror, then hand-seed the version it can't fetch
export NVM_NODEJS_ORG_MIRROR=https://npmmirror.com/mirrors/node/
ARCH=arm64   # Node's name for ARM64 (`uname -m` says aarch64); use x64 on Intel/AMD
VER=v20.18.0

mkdir -p ~/.nvm/.cache/bin/node-$VER-linux-$ARCH
curl -L -o ~/.nvm/.cache/bin/node-$VER-linux-$ARCH/node-$VER-linux-$ARCH.tar.gz \
  https://npmmirror.com/mirrors/node/$VER/node-$VER-linux-$ARCH.tar.gz
tar -xzf ~/.nvm/.cache/bin/node-$VER-linux-$ARCH/node-$VER-linux-$ARCH.tar.gz \
  -C ~/.nvm/.cache/bin/node-$VER-linux-$ARCH --strip-components=1

mkdir -p ~/.nvm/versions/node/
mv ~/.nvm/.cache/bin/node-$VER-linux-$ARCH ~/.nvm/versions/node/$VER

nvm use $VER
nvm alias default $VER
node -v && npm -v   # expect v20.18.0 and its npm
```
If even the Gitee/npmmirror hosts are blocked, side-load: download the same
tarball on an internet machine from `https://npmmirror.com/mirrors/node/`,
`scp` it in, extract, and put `bin/` on `PATH`.

### 0.2 Install the Claude Code CLI
It's an npm package (`@anthropic-ai/claude-code`), not a static binary.

**Option A — domestic npm mirror (try first):**
```bash
npm config set registry https://registry.npmmirror.com
npm install -g @anthropic-ai/claude-code
claude --version    # binary runs
```

**Option B — offline side-load (if the mirror is blocked):**
```bash
# On an internet-connected machine (same OS/arch ideally):
npm install -g @anthropic-ai/claude-code
# then tar the global install so bundled deps come along:
npm root -g            # find the global node_modules path
tar czf claude-code.tgz -C "$(npm root -g)" @anthropic-ai
# also grab the `claude` bin symlink target. scp claude-code.tgz into the zone,
# extract into the in-zone global node_modules, and re-link the bin:
#   tar xzf claude-code.tgz -C "$(npm root -g)"
#   ln -sf "$(npm root -g)/@anthropic-ai/claude-code/cli.js" "$(npm bin -g)/claude"
claude --version
```
(`npm pack` alone only fetches the one package, not its deps — tar the installed
global dir as above to be safe.)

### 0.3 Configure Claude Code for bigmodel (domestic)
Write `~/.claude/settings.json`. The three tier models matter: Claude Code uses a
**haiku-tier background model** internally; if it's not mapped to a GLM, those
calls fall back to Anthropic's Haiku, which **is** geo-blocked and will hang/error.
```json
{
  "env": {
    "ANTHROPIC_BASE_URL": "https://open.bigmodel.cn/api/anthropic",
    "ANTHROPIC_AUTH_TOKEN": "<YOUR_ZHIPU_CODING_PLAN_KEY>",
    "ANTHROPIC_DEFAULT_OPUS_MODEL": "glm-5.2[1m]",
    "ANTHROPIC_DEFAULT_SONNET_MODEL": "glm-5.2[1m]",
    "ANTHROPIC_DEFAULT_HAIKU_MODEL": "glm-4.7",
    "API_TIMEOUT_MS": "3000000",
    "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": 1
  },
  "hasCompletedOnboarding": true
}
```
- `CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1` suppresses telemetry/update pings
  to Anthropic (which would be geo-blocked) — Zhipu's own docs set this.
- `hasCompletedOnboarding: true` skips the interactive login/onboarding (which
  would try to reach Anthropic).
- Also make sure no stray Anthropic creds shadow the token:
  ```bash
  unset ANTHROPIC_API_KEY
  ```

### 0.4 Smoke tests (run in order; stop at the first failure)

**T0 — binary runs:**
```bash
claude --version
```

**T1 — endpoint + auth + model routing (the core proof):**
```bash
claude -p --model glm-5.2 "Reply with exactly one word: PONG"
```
Expect `PONG`. Getting *any* valid completion from a Chinese IP is itself proof
it routed to bigmodel — Anthropic's endpoint would be geo-blocked, so a success
here cannot be Anthropic. (Cross-check the token spend on your bigmodel
dashboard.)

**T2 — a real kernel-shaped generation (no tools yet):**
```bash
claude -p --model glm-5.2 "Write a Triton kernel for elementwise ReLU as a single ```python code block. No prose."
```
Expect a fenced Python block. Confirms long-form generation + the timeout are OK.

**T3 — headless TOOL execution (the make-or-break for this pipeline):**
The teacher must run Bash unattended (execute-and-measure). By default `-p` will
*prompt* for tool permission and stall. Enable auto-approval:
```bash
claude -p --dangerously-skip-permissions --model glm-5.2 \
  "Run the bash command: echo hello-from-tool ; then reply with only that command's output."
```
Expect `hello-from-tool`, produced by an actual Bash tool call (not just echoed
text). If this hangs or refuses, the agentic pipeline won't work headlessly —
see troubleshooting. (Confirm the exact flag with `claude --help`; version-dependent.)

**Phase 0 is GREEN when T0–T3 all pass.** Then, and only then, proceed to Phase 1.

### 0.5 Troubleshooting
| Symptom | Likely cause / fix |
|---|---|
| `curl` to `open.bigmodel.cn` times out | Egress blocked / need `https_proxy`. Fix the network path first. |
| Hangs with no output, then timeout | Egress to bigmodel blocked, or proxy not exported to the `claude` process. |
| 401 / "invalid api key" | Wrong key (platform key vs coding-plan key), or key not passed. Re-check `ANTHROPIC_AUTH_TOKEN`. |
| Interactive login / onboarding prompt appears | `hasCompletedOnboarding:true` missing in settings.json; or `ANTHROPIC_API_KEY` set — `unset` it. |
| Errors mentioning `anthropic.com` / region / 403-geo | Some call still hitting Anthropic. Verify base URL, `CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1`, and that **HAIKU** is mapped to `glm-4.7` (background calls). |
| Tool call never executes / asks permission | Add `--dangerously-skip-permissions` (or configure a permissions allowlist in settings.json). |
| `npm install` fails to resolve | Use `--registry=https://registry.npmmirror.com`, or the offline side-load (0.2 Option B). |

---

## Phase 1 — wire into the single-server pipeline (after Phase 0 is green)

Not needed to *verify* GLM+CC; this is the actual pipeline hookup. Everything is
config — no relay, no drainer.

### 1.1 Teacher proxy (Claude Code + GLM, domestic)
```bash
cp serving/bigmodel.env.example serving/bigmodel.env   # gitignored (*.env)
$EDITOR serving/bigmodel.env                            # set ANTHROPIC_AUTH_TOKEN

# NOT as root — --dangerously-skip-permissions is refused under root.
ENV_FILE=serving/bigmodel.env bash serving/serve_glm.sh
# -> proxy on 127.0.0.1:8001, claude --model glm-5.2 @ open.bigmodel.cn
```
`serving/bigmodel.env` carries the domestic endpoint, all three tier models
(incl. `HAIKU=glm-4.7`), `CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1`, and
`CLAUDE_DANGEROUSLY_SKIP_PERMISSIONS=1` (which makes `claude-code-server.py` add
`--dangerously-skip-permissions` so the teacher runs Bash unattended — the
Phase-0 T3 behavior). Keep the Phase-0 `~/.claude/settings.json` too.

### 1.2 Eval → local NPU KernelGYM (no relay)
```bash
bash sandbox/npu-kernelgym/start_all_with_monitor.sh   # API on :10907 + workers
curl -s http://127.0.0.1:10907/health
```
The harness talks to it via the existing `geak/eval_client.evaluate` (same
`/evaluate` API as the GPU sandbox). `EVAL_BACKEND=local_npu` keeps run_set on
that default local client (only `npu_remote` selects the relay) and labels the
report meta correctly. **`KERNELGYM_URL=http://127.0.0.1:10907`.**
Note: `eval_client.evaluate` uses a 600 s per-call timeout — if NPU evals of big
convs exceed that, raise it there.

### 1.3 One-problem end-to-end probe
```bash
source serving/bigmodel.env    # exports OPUS_URL/OPUS_MODEL/EVAL_BACKEND/KERNELGYM_URL
cd distill && python -m geak.run_eval_passk \
  --problems problems/problems_npu_conv.jsonl \
  --limit 1 --num-samples 1 --max-rounds 3 --out-dir results/greenzone_probe
# then scale up --limit / --num-samples once the single-problem path is clean.
```

### 1.4 Dead weight in this topology
Everything the relay was for — `remote_eval_client`, `relay_batch`,
`round_driver`, the drainer, BSP, multi-host/server namespacing — is **unused**
here and can be left dormant or removed on this branch later.

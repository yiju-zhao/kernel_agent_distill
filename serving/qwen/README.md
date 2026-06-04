# Qwen3.6-27B served across two DGX Spark (GB10) nodes

Two **independent vLLM replicas** (data-parallel), one per GB10 node. A 27B dense model fits on
one node, so this gives ~2× throughput with zero inter-node dependency (the slow RoCE fabric is
not used for inference). Pivoted here from DeepSeek-V4-Flash, whose FP4-MoE kernels are unreliable
on `sm_121`; Qwen3.6-27B is dense + FP8 and runs cleanly on GB10.

## Endpoints (OpenAI-compatible)
| Node | Host | URL |
|---|---|---|
| A (`gx10-090e`, local) | 192.168.1.101 | http://192.168.1.101:8000/v1 |
| B (`gx10-cb3e`, peer)  | 192.168.1.100 | http://192.168.1.100:8000/v1 |

Served model id: `qwen3.6-27b`.

## What's deployed
- Model: `Qwen/Qwen3.6-27B-FP8` (~28.5 GiB), `--max-model-len 32768`, KV cache ~837K tokens (~25× concurrency).
- Image: `vllm/vllm-openai:latest` (arm64, vLLM **0.22.0**, CUDA 13). Runs on GB10 `sm_121` with no patches.
- Weights staged locally on each node at `~/models/qwen3.6-27b-fp8` (no shared FS).

## Launch / manage
Per node (`serve_node.sh` self-elevates the docker group locally; runs directly on the peer):
```bash
# node A
bash ~/e84381970/drkernel-lab/serving/qwen/serve_node.sh 8000
# node B
scp ~/e84381970/drkernel-lab/serving/qwen/serve_node.sh spark2:/tmp/ && ssh spark2 'bash /tmp/serve_node.sh 8000'
```
Manage: `docker logs -f qwen` · `docker restart qwen` · `docker rm -f qwen`.

Two settings that were load-bearing (baked into `serve_node.sh`):
- `VLLM_HOST_IP=127.0.0.1` + `GLOO_SOCKET_IFNAME=lo` — without this, single-node c10d init binds the
  WiFi IP while the hostname resolves to 127.0.0.1, and startup **hangs** on a socket timeout.
- `--gpu-memory-utilization 0.78` — node A runs a desktop (~21 GiB used); 0.85 overshoots free memory and
  the engine aborts. 0.78 fits with margin and still leaves ~56 GiB for KV.

## Measured throughput (max_tokens=256)
| | single stream | concurrency ×8 |
|---|---|---|
| per node | ~8.3 tok/s | ~62 tok/s |
| **both nodes (16 concurrent)** | — | **~125 tok/s aggregate** |

~8 tok/s/stream is the memory-bandwidth limit (dense 27B FP8 @ ~273 GB/s). Benchmark: `python bench.py <url> [conc] [maxtok] [--nothink]`.

## Reasoning ("thinking") toggle
Qwen3.6 is a reasoning model and **thinks by default**, adding ~200 latency tokens per reply. Control per request:
```bash
# fast / no thinking:
curl -s http://192.168.1.101:8000/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model":"qwen3.6-27b","messages":[{"role":"user","content":"Capital of France?"}],
  "max_tokens":64,"chat_template_kwargs":{"enable_thinking":false}}'
```
`enable_thinking:false` → direct answers (verified: "Paris" in 2 tokens). Omit it for full reasoning.

## Optional: one load-balanced URL
Front both replicas with LiteLLM for a single OpenAI endpoint:
```yaml
# litellm.config.yaml
model_list:
  - model_name: qwen3.6-27b
    litellm_params: {model: openai/qwen3.6-27b, api_base: http://192.168.1.101:8000/v1, api_key: x}
  - model_name: qwen3.6-27b
    litellm_params: {model: openai/qwen3.6-27b, api_base: http://192.168.1.100:8000/v1, api_key: x}
```
`litellm --config litellm.config.yaml --port 4000` → round-robins across both nodes on :4000.

## Files
- `serve_node.sh` — per-node launcher (docker run vLLM).
- `bench.py` — throughput probe.

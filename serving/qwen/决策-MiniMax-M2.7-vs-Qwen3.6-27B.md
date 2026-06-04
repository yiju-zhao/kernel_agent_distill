# 模型选型决策：MiniMax-M2.7 (4bit) vs Qwen3.6-27B

**日期**：2026-05-29
**决策**：**保留现有的 Qwen3.6-27B-FP8 双 Spark 部署，不切换到 MiniMax-M2.7。**

---

## 背景
两台 DGX Spark（GB10，各 128 GB 统一内存，节点间为 ~18 GB/s RoCE、无 NVLink）。
当前以「数据并行双副本」方式部署 `Qwen/Qwen3.6-27B-FP8`（每节点一个独立 vLLM 实例）。
用户提出：是否停掉 Qwen，改部署 **MiniMax-M2.7 的 4bit 量化** 到两台 Spark。要求**先做评测对比再决定**。

「MiniMax 2.7」确认为 **MiniMax-M2.7**（2026-03 发布）：稀疏 MoE，**约 230B 总参 / 10B 激活**，上下文 ~205K。
相关 4bit 量化为 **NVFP4 ~99–130 GB**（含 GB10 专用版 `saricles/MiniMax-M2.7-NVFP4-GB10`，以及剪枝版 REAP-172B ~99 GB）。

---

## 一、质量评测对比（核心依据）

| 评测项 | MiniMax-M2.7 | Qwen3.6-27B | 胜出 |
|---|---|---|---|
| MMLU | 89.4 | 86.2 | M2.7 |
| MMLU-Pro | 80.4 | **86.2** | Qwen |
| GPQA Diamond | 86.6 | 87.8 | 约平 |
| AIME（数学） | 91.0 | **94.1** | Qwen |
| SWE-bench Verified | 73.8 | **77.2** | Qwen |
| SWE-bench Pro | **56.2** | 53.5 | M2.7 |
| 代码生成 / 智能体 | 偏强 | — | M2.7 |

**结论：质量基本打平。** 综合排行榜两者相差约 1 分。
- **Qwen3.6-27B** 在 数学、进阶知识（MMLU-Pro）、仓库级工程（SWE-Verified）略强；
- **MiniMax-M2.7** 在 智能体 / 复杂多文件编码（SWE-Pro）略强。

> 注：基准数据来自训练截止之后的多个来源（含部分二手博客），单项数值有 ±2 分噪声，但「基本持平」这一结论是稳健的。

---

## 二、部署成本与风险对比

| 维度 | Qwen3.6-27B（当前） | MiniMax-M2.7（拟换） |
|---|---|---|
| 架构 / 规模 | 27B **稠密** | 230B **MoE**（10B 激活） |
| 4bit/量化体积 | FP8 ~28.5 GB（**单节点可放**） | NVFP4 ~99–130 GB（**需两节点**） |
| 并行方式 | **双独立副本**（数据并行） | **单实例跨双节点** TP + EP |
| 跨节点依赖 | **无**（推理不走互联） | **强依赖** ~18 GB/s RoCE（无 NVLink） |
| 容错 | 关一台，另一台照常服务 ✅ | **必须两台都在**，否则不可用 |
| 速度 | 单流 ~8 tok/s，双节点聚合 **~125 tok/s** | 预计明显更慢（跨节点 MoE 通信） |
| sm_121 内核风险 | **低**（dense FP8 已实测跑通） | **中**（FP4-MoE，与 DeepSeek-V4 同类风险；但有 GB10 专用 NVFP4 + NVIDIA NIM，概率较好） |
| 前置工作 | 无（已就绪） | 需先**恢复双轨 RoCE 网络**（当前已回退） |
| 下载量 | 已完成 | 额外 ~99–130 GB |

---

## 三、决策理由
1. **质量基本持平**——换模型换不来明显的质量提升。
2. **MiniMax 部署明显更复杂、更慢、风险更高**，且会**牺牲当前"双独立副本"的容错与吞吐优势**（即刚刚验证并认可的「关掉一台、另一台照常服务」特性会消失，变成"两台合一、缺一不可"）。
3. 现有 **Qwen 部署已稳定、已验证、即开即用**。

> 综合：不值得为「持平的质量」付出大幅的工程量与稳定性/容错代价。

---

## 四、何时应重新考虑 MiniMax-M2.7
- 明确需要其强项：**智能体 / 工具调用 / 复杂多文件工程编码**（SWE-Pro），或
- 想体验在双 Spark 上运行 **230B 级 MoE**。

届时建议走「**可行性门控**」路径：先恢复网络 → 用一个小的 NVFP4-MoE 模型在 GB10 上**跑通 sm_121 内核**验证 → 通过后再投入 ~130 GB 下载与双节点 TP+EP 搭建（避免重蹈 DeepSeek-V4 FP4 内核失败的覆辙）。

---

## 五、当前部署状态（保持不变）
- **node B**（`gx10-cb3e`，`192.168.1.100:8000`）：正在服务 `qwen3.6-27b`，OpenAI 兼容接口 ✅
- **node A**（`gx10-090e`）：副本已被手动停止（`Exited 137`）。需要恢复 ~2× 吞吐时执行：
  ```bash
  sg docker -c "docker start qwen"     # 约 3–4 分钟重新加载/编译后 .101:8000 恢复
  ```
- 使用方法 / 启动脚本 / 压测：见同目录 `README.md`、`serve_node.sh`、`bench.py`。

---

## 关键来源
- MiniMax-M2.7 模型卡：https://huggingface.co/MiniMaxAI/MiniMax-M2.7
- MiniMax-M2.7 NVFP4（NVIDIA）：https://huggingface.co/nvidia/MiniMax-M2.7-NVFP4
- GB10 专用 NVFP4：https://huggingface.co/saricles/MiniMax-M2.7-NVFP4-GB10
- Qwen3.6-27B 模型卡：https://huggingface.co/Qwen/Qwen3.6-27B
- 中文前沿模型对比评测：https://www.maniac.ai/blog/chinese-frontier-models-compared-glm5-minimax-kimi-qwen
- vLLM MiniMax-M2 部署 recipe：https://docs.vllm.ai/projects/recipes/en/latest/MiniMax/MiniMax-M2.html
- NVIDIA MiniMax-M2.7 博客：https://developer.nvidia.com/blog/minimax-m2-7-advances-scalable-agentic-workflows-on-nvidia-platforms-for-complex-ai-applications/

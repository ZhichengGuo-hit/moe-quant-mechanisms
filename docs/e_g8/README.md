# E-G8 · Inkling-2-Mini 任务条件量化（TCMOE）前瞻验证 · 补丁包

本包是 E-G8 实验的可复现材料：文档、全部结果、实验脚本、代码补丁、大工件校验清单。
模型本体与中间 GGUF 不打包（体积原因），见 `artifacts/ARTIFACTS.json`。

## 结论摘要

三臂贪心评测（GSM8K-200 / HumanEval-164 / GPQA-100，cap 1024→2048→4096）：

| 任务 | Q2（2.58 bpw） | Q4（5.17 bpw） | TCQ-C（≈4.38 bpw） |
|---|---|---|---|
| GSM8K | 191 | 193 | **197** |
| HumanEval | 147 | 149 | 148 |
| GPQA | 46 | 54 | 47 |
| 合计 | 384 (82.8%) | 396 (85.3%) | 392 (84.5%) |

配对检验（9 格 McNemar + BH）：无显著格，最小 q_BH = 0.2812。

机制探针：
- 域切换（100 段文本、6,724 token）：ΔNLL = −0.1106 nats/token（参考臂 = 无补丁基座，Δ = 比较 − 参考），100 次切换与单域纯跑逐位相同。
- 专家敏感度（E-G8f，GPQA 32 题、5,933 token）：敏感 top-16 的 74.2% 已在补丁内；top-64 的 Jaccard = 0.547。
- 逐位校验：30/30（5 层 × 3 投影 × 基座/补丁专家）；1016 张量类型分布见 `results/e_g8_tcqc_verify.json`。

## 目录

```
docs/       PROTOCOL.md  PREREG.md（D1–D21 偏离）  PROGRESS.md（逐日执行记录）
results/    e_g8_*.json、e1_sens_gpqa.json、三臂逐题 jsonl、runner/server 日志、smoke.txt
scripts/    审计/路由/打包校验/评测/配对/敏感度/巡检 脚本
code/llama-inkling/   00_tcmoe_full.patch（相对 42fd370 全量）、01_e_g8_incremental.patch、NOTES.md
code/tcmoe-packer/    打包器 pack_tcmoe.py + archs/inkling2.py
artifacts/  ARTIFACTS.json（源模型与派生工件的路径、字节、SHA256）
```

## 复现路径

1. **代码**：`git clone llama.cpp` 检出 `42fd370`（含 PR #32694/#32704），应用
   `code/llama-inkling/00_tcmoe_full.patch`；`01_e_g8_incremental.patch` 已在 00 内，单独保留以便审阅。
   构建选项：VS2022 x64 Release，`GGML_CUDA=OFF`、`GGML_NATIVE=OFF`、`LLAMA_CURL=OFF`。
2. **源模型**：按 `artifacts/ARTIFACTS.json` 下载 Unsloth UD-Q2/Q4/Q8_K_XL 并核对 SHA256。
3. **校准**：`scripts/route_stats.py`（路由统计）→ `llama-imatrix`（imatrix）；产物见 ARTIFACTS。
4. **打包**：`code/tcmoe-packer/pack_tcmoe.py --arch inkling2 --source-format gguf ...`（参数见 `--help`），
   得到 2.125 bpw 基座 + 64/128 专家 Q4 补丁的容器。
5. **校验**：`scripts/verify_tcqc.py`（逐位）、`scripts/tcqc_bounds.py`（字节/SHA/bound set）。
6. **评测**：`scripts/run_battery.py` 三臂；`scripts/paired_compare.py` 出配对统计；
   `scripts/e1_sens.py` 出敏感度矩阵（需 `build-inkling2` 的 `ffn_moe_inp` 导出）。

## 环境

Windows 10/11，VS2022，CPU AVX2，64 GB 内存；两臂各绑 16 线程（NUMA0/NUMA1）并行。
单臂速率约 4.3 tok/s（Q2，16 线程），三臂合计约 3 天墙钟。

## 注意

- `ffn_moe_inp` 导出仅存在于本包对应的 `build-inkling2` 构建（用于 E-G8f），**不在**三臂评测二进制中，
  已发布评测数值不受影响（D19）。
- 模型权重与派生 GGUF 的许可以上游 Unsloth / Thinking Machines 仓库为准，本包只提供校验清单。

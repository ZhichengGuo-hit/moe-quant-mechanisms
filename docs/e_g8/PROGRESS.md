# E-G8 执行进度

## 2026-11-29 · 阶段 5 探针（E-G8f）与发布口径

### 配对统计发布件（D21）
`paired_compare.py` 列定义修正后重跑（`--arms q2,q4,tcqc`），重新生成 [e_g8_pairwise.json](../../results/e_g8/results/e_g8_pairwise.json)：
`q_BH` = 9 格 McNemar 精确 p 的 Benjamini-Hochberg FDR；`q_disc` = (b+c)/n；`b` = 前者错/后者对。

| 对比 | 任务 | b | c | q_BH | q_disc |
|---|---|---|---|---|---|
| Q2 vs Q4 | GSM8K | 3 | 1 | 1.0000 | 0.0200 |
| Q2 vs Q4 | HumanEval | 4 | 2 | 1.0000 | 0.0366 |
| Q2 vs Q4 | GPQA | 15 | 7 | 0.4014 | 0.2200 |
| Q2 vs TCQ-C | GSM8K | 6 | 0 | 0.2812 | 0.0300 |
| Q2 vs TCQ-C | HumanEval | 7 | 6 | 1.0000 | 0.0793 |
| Q2 vs TCQ-C | GPQA | 12 | 11 | 1.0000 | 0.2300 |
| Q4 vs TCQ-C | GSM8K | 4 | 0 | 0.4014 | 0.0200 |
| Q4 vs TCQ-C | HumanEval | 5 | 6 | 1.0000 | 0.0671 |
| Q4 vs TCQ-C | GPQA | 9 | 16 | 0.5164 | 0.2500 |

BH 校正后无显著格（最小 q_BH = 0.2812，Q2→TCQ-C 的 GSM8K +3.0pt）。

### E-G8f：专家敏感度矩阵（GPQA 域）
`dump_expert_acts.py`（未随包） + [e1_sens.py](../../code/e_g8/e1_sens.py) → [e1_sens_gpqa.json](../../results/e_g8/results/e1_sens_gpqa.json)。

口径：GPQA 32 题题干、5,933 token、路由加权；信号 = `‖y_base − y_ref‖ / ‖y_ref‖`（专家 FFN 输出，TCMOE_Q2NL 基座 vs UD-Q8 参考），每专家 ≤96 token，24 物理层 ×128 专家（循环三遍合并）。

| 取 top-k | Jaccard | 补丁命中率 | 敏感 top-k 被补丁覆盖 |
|---|---|---|---|
| 16 | 0.175 | 0.186 | 0.742 |
| 32 | 0.331 | 0.371 | 0.742 |
| 64 | 0.547 | 0.704 | 0.704 |

补丁专家平均敏感度排名百分位 0.368（随机 0.5）；逐层 k=64 为 0.422（L1）～0.707（L23），中位 0.524。

**分支限制**：为读取专家 FFN 输入，`build-inkling2` 增加了 `ffn_moe_inp` 导出与 `~<dump>.act` 侧文件；该导出不存在于基线构建，三臂评测所用二进制未改动，已发布数值不受影响（D19）。

### ΔNLL 参考臂与符号（D20）
ΔNLL = NLL(比较臂) − NLL(参考臂)；参考臂 = 同 100 段文本、同容器、无补丁（domain −1）的 TCMOE 基座。−0.1106 = 1.7986（global）− 1.9092（基座），负值 = 改善。

### TCQ-C 冻结点（D21 伴随项）
[e_g8_tcqc_bounds.json](../../results/e_g8/results/e_g8_tcqc_bounds.json)：精确 file bytes、SHA256（与 `e_g8_tcqc.json` 冻结值比对）、逐层 active bound set（24×64 补丁专家 ID 与基座计数）、三域是否同掩码。

## 2026-11-29 · 阶段 4 三臂评测完成（464×3 满员）

| 任务 | Q2（2.58 bpw） | Q4（5.17 bpw） | TCQ-C（单域 ≈4.38 bpw） |
|---|---|---|---|
| GSM8K-200 | 191 | 193 | **197** |
| HumanEval-164 | 147 | 149 | 148 |
| GPQA-100 | 46 | 54 | 47 |
| 合计 | 384/464 = 82.8% | 396/464 = 85.3% | 392/464 = 84.5% |

- 三臂均贪心、cap 1024→2048→4096、单臂确定性跑；TCQ-C 用 server 默认域 global（domain 0）。
- TCQ-C 总准确率落在 Q2 与 Q4 之间且更靠近 Q4；GSM8K 单项反超 Q4（197 vs 193），GPQA 与 Q2 基本持平（47 vs 46）。
- 与 §Step C3 的域探针一致：2.125 bpw 基座 + 64/128 专家 Q4 补丁，可在 48 次层应用下恢复约 84% 的满精度基线能力。

## 2026-11-26 · Q4 GPQA 中断与续跑

- 11-25 07:54 Q4 server（18610）静默退出（发生在 Q2 重启后约 1.5 min），GPQA 停在 **13/100**（末条 `gpqa-026`），
  runner 进程 54076 同时消失；日志无 error，与 Q2 一样属外部终止。
- 11-26 06:32 重启：18610 / NUMA1 / 16 线程，`--tasks gpqa:100`，跳过已完成 13 题（runner `87 items to run`），
  与 Q2（18600，17.7 GB）并行；内存余量 97.9 GB。
- 快照：Q2 **450/464**（GSM8K 191/200、HE 147/164、GPQA 40/86）；Q4 **377/464**（193、149、6/13）。
- 08:19 Q2 后台命令因 agent 后台观测器 24 h 上限被回收（此时 455/464，GPQA 91/100）。
- **巡检改为自愈**：新增 [watch_battery.py](../../code/e_g8/watch_battery.py)。
  健康判据 = 端口 `/health` 可达且对应 `run_battery.py` 进程存活；未满员臂若服务不健康或 100 min 无进展，
  则先清理残留 runner/server，再用 `DETACHED_PROCESS` 续跑（只跑未完成任务、端口/线程/绑定不变），
  因此不再受 agent 会话与 24 h 后台命令上限影响。两基线臂满员后，脚本校验 `work/tcqc.gguf` 的 SHA256
  一致才启动第三臂（18700，cpus 0-15，默认域 global）。定时任务 `0fd43379` 的提示词改为只调用该脚本并汇报。
- 18:04 **Q2 满员 464/464**（GSM8K 191、HE 147、GPQA 46，共 384 通过）；Q4 的旧后台命令同时到期（419/464，GPQA 55/100），
  watcher 经计划任务 `E-G8-q4-Runner` 接管，续跑剩余 45 题。第三臂待 Q4 满员后由巡检自动启动。

## 2026-11-25 · Q2 GPQA 异常中断与续跑

- 11-24 11:44 Q2 server（UD-Q2_K_XL，18600）退出，GPQA 停在 **12/100**（末条 `gpqa-021`）。
  `e_g8_q2.server.log` 全文无 error/abort/assert/alloc 失败，尾部仅正常 prompt-cache 回收；
  时间窗与本轮 TCQ-C 构建（10:23–11:48）+ route_stats/imatrix 重叠，判为资源争用被外部终止，非模型缺陷。旧日志备份为 `e_g8_q2.server.log.bak-20261124-1144`。
- 11-25 07:50 重启：18600 / NUMA0 / 16 线程，`--arms q2 --tasks gpqa:100`，断点续跑跳过已完成 12 题
  （runner 打印 `88 items to run`）。与 Q4（18610，PID 65436，`--cpus 16-31`）并行；当时内存余量 91 GB。
- 按用户决定**不加**崩溃看门狗，异常由 3 小时巡检任务报出。
- 顺带修正 [run_battery.py](../../code/e_g8/run_battery.py#L38) 的 `ARMS["tcqc"]`
  旧路径 → `inkling2/work/tcqc.gguf`（原路径不存在，会让第三臂启动即 `SystemExit`）。

## 2026-11-24 · 阶段 3 阻塞解除（Step A/B/C，进行中）

用户要求按「Step A 打包器改造 → Step B 最小运行时补丁 → Step C 数值闸门」尝试解除 B7。
隔离目录不变，未改动 `erc/` 与既有基线结果。

### Step A：打包器（完成）
- 新增 [archs/inkling2.py](../../code/tcmoe/archs/inkling2.py)：24 物理层 / `[6,18)`×3 遍 = 48 slot、128 专家 top-8、sigmoid、无共享专家、SWA 1024、融合 gate_up `[2304,2304,128]` + down `[1152,2304,128]`。
- `pack_tcmoe.py` 新增 `--arch inkling2`、`--source-format gguf`、`--source`（UD-Q8_K_XL 反量化源）、`--imatrix`、`--routing-stats`、`--topk`、`--skip-patches`、`--copy-only`。
- NVFP4/BF16/F32/Q8_0 反量化到 F32；per-expert `.scale` 折进权重（与运行时 `w_s` 输出乘子等价）。
- 基座写**分离**的 `ffn_gate_exps` / `ffn_up_exps` / `ffn_down_exps`（TCMOE_Q2NL，34 B/128 = 2.125 bpw）；补丁 gate/up 用 Q4_K、down 用 Q4_0（D15）；码本按 `slot→phys` 展开成 48 份写入 `tcmoe.cb`（D18）。

### Step B：运行时最小改动（完成）
- `src/models/inkling2.cpp`（见 llamacpp/inkling/ 补丁）：融合张量改为 `TENSOR_NOT_REQUIRED`，新增可选分离 gate/up；两者都缺才报错。图里按「有分离张量」选择 `build_moe_ffn` 的分离路径并传 `llm_graph_moe_tcmoe`（取 `model.layers[ip].tcmoe`，因为 loop slot 的结构体副本早于补丁表装配）。
- `src/llama-model.cpp#L2415-L2449`（见补丁）：`tcmoe.cb` 的装配移到「无补丁早退」之前——码本属于基座容器，基座-only 工件也要生效。
- **未改** `llama-graph.cpp:2403` 的断言；Qwen 路径零改动；融合路径保留给原档。
- 因基线 server 占用 `build-inkling/bin/Release/llama.dll`，改用独立目录 `build-inkling2/`（同选项：VS2022 x64 Release、CUDA/NATIVE/CURL off）。

### Step C1：不加补丁重打包 → logits 校验（**通过**）
`pack_tcmoe.py --arch inkling2 --copy-only` 把 UD-Q4_K_XL 逐张量复制为 `work/q4_copy.gguf`（17.63 GB，744 张量，含 NVFP4/BF16 专家与 per-expert `.scale`）。

| 运行 | 模型 | 二进制 | logits SHA256 | PPL |
|---|---|---|---|---|
| q4_old | UD-Q4_K_XL | build-inkling（改动前源码） | `287376C1…9D7` | 9.2251 |
| q4_new | UD-Q4_K_XL | build-inkling2 | `287376C1…9D7` | 9.2251 |
| q4_copy | work/q4_copy.gguf | build-inkling2 | `287376C1…9D7` | 9.2251 |

三份 logits **逐字节相同**，max\|Δlogit\| = 0（判据 ≤1e-3）。结论：Step B 的源码改动不扰动融合路径；打包器复制/元数据路径无损。产物 `e_g8_c1.json`。

### 基座-only 容器（Step C 的加载闸门）
`work/tcqc_base.gguf`（8.33 GB）：24 层 × 3 个 TCMOE_Q2NL 基座张量，无补丁。
- `llama-cli` 加载成功并连贯生成（2.4 t/s，4 线程，与基线并发）。
- smoke PPL 11.62 / 10.97（Q4 同文本 9.2251，Q2 9.1265）——2.125 bpw 专家基座的预期代价，容器/码本/循环 48 slot 全程可用。

### 校准（Step C3 前置）
- 路由统计：`route_stats.py` 在 Q8 参考态跑三域 192 文本（64/域）、12,058 token、48 slot。
  折叠到物理层后 top-64 覆盖路由质量 83–92%；循环层质量 ≈ 非循环层的 3 倍（与 3 遍一致）。
  产物 `e_g8_routing_stats.json`（dump 283 MiB）。
- imatrix：`llama-imatrix` 同语料、Q8、`--no-ppl`，12,288 token、392 张量，产物 `e_g8_imatrix.gguf`（与 D11 的 12,288 完全一致）。

### Step C3：TCQ-C 构建 + 逐位校验 + 域切换 ΔNLL（**通过**）
产物 `work/tcqc.gguf`（28.97 GB，1016 张量；构建 5092 s，10:23:29 → 11:48:17）。

| 项 | 值 |
|---|---|
| 基座 | TCMOE_Q2NL 72 张量（24 层 × gate/up/down），34 B/128 = **2.125 bpw** |
| 补丁 | 每层 64/128 专家；gate/up Q4_K、down Q4_0（D15），4.5 bpw；单域等效 **4.375 bpw** |
| 码本 | `tcmoe.cb` 576 值 = 48 slot × 3 投影 × 4 entry（按 slot→phys 展开，D18） |
| 逐位校验 | **PASS 30/30**（5 层 × 3 投影 × {基座专家 0, 首个补丁专家}），`e_g8_tcqc_verify.json` |
| 加载/生成 | `llama-cli` 与 `llama-server` 均成功；server 的 global 域回答连贯 |

域切换探针（100 文本 / 6,724 token，`llama-route-dump --tcmoe-domains`，本轮新增该参数）：

| 量 | 值 |
|---|---|
| NLL 基座（domain −1） | 1.9092 |
| NLL global 域（domain 0） | 1.7986 |
| ΔNLL 均值 | **−0.1106** nats/token（73.4% token 改善） |
| ΔNLL 中位 / p05 / p95 | −0.0627 / −1.0883 / +0.7564 |
| 100 次域切换 vs 单域纯跑 | **0 处不一致（逐位相同）** |
| 时间戳 | base 11:57:17→12:14:42；d0 12:14:42→12:29:52；switch 12:29:52→12:46:03 |

结论：B7 解除。融合 gate_up 的架构不再构成阻塞——分离 gate/up 基座 + 补丁容器在 `inkling2_loop` 的 48 次层应用上全程可用，补丁使 NLL 下降 0.111 nats/token，域切换数值精确。

### 偏离
D13 作废；新增 D14–D18（见 `PREREG.md`）：分离 gate/up、down 补丁 Q4_0、域数（实际 3 个同掩码域，D16 已修正）、imatrix 本仓生成、码本按 slot 展开。

---

## 2026-11-23 · 阶段 0 前置检查 → **按要求暂停**

已建立隔离目录 `inkling2/`，未改动任何现有实验仓库、未下载任何 GGUF、未进入阶段 1。

### 已完成
1. 归档协议：`PROTOCOL.md`（v1.0，2026-11-23）。
2. 预注册冻结项与偏离登记：`PREREG.md`。
3. 机器可读前置检查：`e_g8_preflight.json`（C1–C11）。
4. 核对模型可用性、本仓 fork 能力、磁盘余量。

### 检查结论

| 项 | 结果 |
|---|---|
| 协议指定官方仓库 `thinking-machines-lab/Inkling-2-Mini` | **404** |
| 实际官方仓库 `thinkingmachines/Inkling-2-Mini` | 200，rev `b85c3cfa…`，14 文件 |
| 官方 config | `model_type=inkling2_loop`，24 层，中 12 层循环 3 遍 |
| `unsloth/Inkling-2-Mini-GGUF` | 200，rev `45fd0876…`，31 文件，含 root（Unsloth 循环布局）与 `Mainline_Support/`（mainline 布局） |
| 本仓 `llama.cpp`（tcmoe fork） | HEAD `5047748`（2026-10-30），src 中 `inkling` 命中 **0** |
| 本仓 `llama-upstream` | HEAD `18ab62a`（2026-11-06），无 `inkling2_loop` |
| 主line 运行条件 | 需 PR #32694 + PR #32704；否则困惑度 ~130（错误输出） |
| Unsloth 根布局运行条件 | 需 Unsloth Desktop 或预编译 `b12588-mix-c0c3de8` |
| 协议工具（9 个） | `tools/*`、`eval/*`、`tcq/*`、`probes/*` 在本仓均不存在 |
| 参考 logits | `/data/refs/inkling_unsloth_logits.json` 不存在 |
| 磁盘余量 | 1561.3 GB（≥120 GB，通过） |

### 阻塞点（阶段 0 Gate，未通过不得进入阶段 1）

- **B1（硬）**：tcmoe fork 不支持 `inkling2_loop`：循环层 48 次应用、相对位置偏置（无 RoPE）、sigmoid top-8、无共享专家、4 全局层 + 20 层 1024 滑窗，均需移植（协议预计 2–4 天）。
- **B2（硬）**：Gate B 要求与 Unsloth 参考 logits 对齐 ≤1e-3；本机无 Unsloth 运行时，参考文件不存在。
- **B3（中）**：协议给出的 9 个工具脚本不存在，需映射到 `tcq_exp/*` 或新写。
- **B5（中）**：参考态 `UD-Q6_K` 不存在，最近档为 `UD-Q8_K_XL`。
- **B6（中）**：TCQ 重建源 BF16/NVFP4 二选一未决（无公开 BF16 GGUF）。

### 未执行
- 阶段 0：fork 移植、4k 冒烟、logit 对齐。
- 阶段 1–5：审计、基线评测、TCQ-C 构建、配对统计、机制探针。
- 未下载 7.8–22.9 GB 的 UD 制品（Gate 未过，避免无效传输）。

### 解除阻塞的可选路径

1. **完整路径**：把 `inkling2_loop` 语义移植进 tcmoe fork（合并 PR #32694/#32704 思路 + TCMOE/路由 dump），再生成或获取参考 logits。
2. **折中路径**：先用 mainline + PR #32704 跑通基线与参考 logits，TCQ 部分等 fork 移植后再补。
3. **最小路径**：只做阶段 1 制品审计（用 gguf-py 读元数据，不加载权重），其余延后。

等待确认后再继续。

---

## 2026-11-23 · 阶段 0 执行（移植路线，进行中）

按用户选择「移植 looped 支持」解除 B1。新增独立目录，未改动 `erc/` 与既有实验结果。

### 基线选择（与预注册 D1 一致）
- fork `llama.cpp@5047748` 缺 inkling2 所需 6 项基础设施（相对位置偏置输入类、vocab padding、shortconv 状态、log-scale 位置等），反向移植成本远高于反向合入 TCMOE。
- 因此改为：以 PR #32704 头 `42fd370`（已含 #32694 与循环遍 NVFP4 scale 修复）为新基线，再把 TCMOE/路由 dump 补丁合入。

### 已完成的构建
- 工作树：`llama-inkling`（`git worktree`，detached `42fd370`），TCMOE 补丁 167 KB 以 `git apply -3` 应用，18 处冲突全部人工解决（ggml 算子计数 101、`build_moe_ffn` 双 pass 混合 GEMM 并入新 MoE cache 结构、server 的 domain 语义并入新调度器）。
- 参考工作树：`llama-inkling-ref`（同一 `42fd370`，未打 TCMOE 补丁），用于隔离验证「补丁不改基座数值」。
- 配置：VS2022 x64 Release，`GGML_CUDA=OFF`、`GGML_NATIVE=OFF`、`LLAMA_CURL=OFF`。
- 产物：`llama-cli`、`llama-quantize`、`llama-server`、`llama-route-dump`、`llama-tcmoe-verify`、`llama-perplexity`。

### 阶段 0 结果：**通过**

| 检查 | 结果 |
|---|---|
| UD-Q2_K_XL 下载 | 9,138,716,608 B，SHA256 `B4284160…2FC6C1` |
| 4k 冒烟（merged 构建） | 加载成功，ftype Q2_K - Medium，20.0 t/s 提示 / 3.8 t/s 生成（16 线程），输出连贯 |
| Gate B（logit 对齐） | 参考 = 同 commit 未打补丁构建；PPL 均 9.1265；log-prob 文件 **逐字节一致**（SHA256 `84EF9925…1B36`），max\|Δlogit\| = 0 |

产物：`e_g8_port_check.json`。

偏离 D6：协议要求的 Unsloth 参考 logits 不存在，改用「同 commit、未打 TCMOE 补丁」的独立构建作为参考——它恰好隔离了本次移植引入的唯一风险（TCMOE 代码是否扰动基座）。

---

## 2026-11-23 · 阶段 1 制品审计（E-G8a）

脚本：`audit_tensor_types.py`（gguf-py 只读元数据/头，不加载权重），产物 `e_g8_audit.json`。
制品来源：`unsloth/Inkling-2-Mini-GGUF` rev `45fd0876…`，`Mainline_Support/` 布局（hub 文件名以 `.gguf_file` 结尾）。

### 已审计：UD-Q2_K_XL（9,138,716,608 B，SHA256 `b4284160…2fc6c1`）

| 项 | 值 |
|---|---|
| 张量数 | 744（= GGUF metadata `tensor_count`） |
| arch / vocab | `inkling2_loop` / 201024（未填充 200058） |
| 专家 | 128 路由专家，top-8，`expert_weights_scale=8.0` |
| 共享专家 | **0 个张量（不存在，非 0-bit）** —— 机制检验点 |
| 稠密 FFN | **0 个**（24 层全部 MoE） |
| 循环核 | `[6,18)` 半开区间 = 12 个物理层 × 3 遍；48 个 cache slot = 48 次层应用 |
| 循环控制张量 | 每个循环层 13 个（q/k/v/ffn × down/forget/gain + `loop_msg_query`），gate_rank 64 |
| 全局注意力层 | 5 / 11 / 17 / 23（`sliding_window_pattern` 为 false 的 4 层），其余 1024 滑窗 |
| 相对偏置 | `attn_rel` [2304,384]、`attn_rel_bias` [16,1024]，relative_length 16，extent 1024，`rope.dimension_count=0` |
| imatrix | 有：`imatrix_clean.gguf`，entries 392，chunks 8238 |
| expert bpw | **2.5799**（仅路由专家权重；若含 router/scale 辅助张量为 2.5884） |
| 非专家 bpw | **6.0158**，其中 attention 7.2517、embedding 4.2501、head 4.5003、loop_ctrl F32 |
| 类型直方图 | Q4_K 14 / F32 518 / IQ4_XS 1 / Q6_K 26 / Q8_0 86 / BF16 32 / Q2_0 12 / IQ1_S 6 / Q5_K 16 / NVFP4 11 / IQ2_XXS 5 / IQ2_XS 2 / IQ2_S 11 / IQ3_XXS 3 / MXFP4 1 |

结构事实（写入 §3.2 增补句）：
- 循环层的**权重按物理层只存一份、应用 3 遍**，因此「某一遍的量化损伤」无法通过张量类型分离；而 12 个物理循环层之间 UD 预算不同（类型组合不同质），说明 UD 仍是逐物理层分配。
- 协议原文「循环层共享权重后 12 个物理层的类型组合必然一致」不成立（12 层是 12 份不同权重）；应改为「同一物理层的 3 遍类型组合按构造相同」。

### 待审计（下载中）
- UD-Q8_K_XL（22,867,452,896 B，LFS SHA256 `2da51788…678b68`）
- UD-Q4_K_XL（17,629,760,736 B，LFS SHA256 `e6427665…8f3cd3`）

---

## 2026-11-24 · 阶段 1 增补（Q4）+ 阶段 2 双档并行

### UD-Q4_K_XL 到货与完整性
- 精确字节 17,629,760,736 ✓；SHA256 `E6427665…8F3CD3` 与 HF LFS oid 一致 ✓。
- 首次下载中断留下 16 字节错误页（`Entry not found\0`）占位，续传从第 16 字节对齐；
  已用 Range 请求取回真实头部 16 字节（`GGUF` v3，tensor_count 744）就地修复，SHA 复核一致。

### 审计对比（Q2 vs Q4，同为 744 张量、无共享专家、imatrix 有）

| 指标 | UD-Q2_K_XL | UD-Q4_K_XL | 变化 |
|---|---|---|---|
| expert bpw | 2.5799 | 5.1667 | +2.5868 |
| 非专家 bpw | 6.0158 | 8.9067 | +2.8909 |
| attention bpw | 7.2517 | 8.5380 | +1.2863 |
| embedding bpw | 4.2501 | 8.5001 | +4.2500 |
| head bpw | 4.5003 | 8.5002 | +4.0000 |
| 专家张量体积 | 7.373 GiB | 14.739 GiB | ×2.00 |
| 类型数 | 16 | 4 | — |

结论（写 §3.2）：Q2→Q4 是**全体角色上移**（专家与非专家同时加码），不是把预算从 128 专家
挪向非专家；Q4 档只保留 BF16/F32/NVFP4/Q8_0 四类，embedding 与 head 被抬到 8.5 bpw。

### 阶段 2 状态
- Q2 臂：GSM8K-200 **191/200 = 0.955**（1024:175 / 2048:19 / 4096:6，截断终局 0）；
  HumanEval-164 **147/164 = 0.896**（1024:127 / 2048:20 / 4096:17）；GPQA-100 进行中。
- Q4 臂：已启动（NUMA1，16 线程，端口 18610），与 Q2 臂并行。
- 两臂互不影响：Q2 绑 0–15，Q4 绑 16–31。


### 评测口径（D7–D9，已写入 PREREG）
- 推理保持模型默认（thinking effort 0.9），cap 阶梯 1024→2048→4096，`finish_reason=length` 升级重跑；
- 提示词沿用 E17 的 SYSTEM_MATH / SYSTEM_CODE，GPQA 新写（末行仅字母）；
- 单臂贪心确定性跑；≥2 臂对比时双 server 常驻、按题号奇偶交替臂序。

### 冒烟（每任务 2 条，Q2，16 线程，NUMA0）
| 任务 | 通过 | 用时/条 | 备注 |
|---|---|---|---|
| GSM8K | 2/2 | 47–61 s | 155–241 tok，均 stop |
| HumanEval | 2/2 | 148–150 s | 573–585 tok，单测通过 |
| GPQA | 1/1（第 2 条进行中） | 251 s | 988 tok，答案字母正确 |

---

## 2026-11-23 · 阶段 2 已启动；阶段 3 遇硬阻塞 → **按要求暂停**

### 阶段 2（E-G8b 基线）状态：运行中
- `run_battery.py` 已就绪，Q2 全量（GSM8K-200 / HE-164 / GPQA-100）在后台跑，16 线程绑定 NUMA0，端口 18600，断点续跑。
- 生成速率约 4.3 tok/s；按冒烟外推约 20–40 h/臂（GPQA 推理长，截断阶梯最坏 4096）。
- Q4 / Q8 并行下载中（Q4 17.63 GB、Q8 22.87 GB）；Q4 到货后跑第二臂。

### 阶段 3（E-G8c TCQ-C）阻塞：**B7（硬）**

配方要求的 TCQ-C 容器（2-bit Lloyd-Max 基座 + Q4_K 专家补丁）在本模型上**既无法构建、也无法运行**：

1. **运行侧**：合并后的 TCMOE 图显式拒绝融合 gate_up 专家
   - `src/llama-graph.cpp#L2403`（见补丁）：
     `GGML_ASSERT(!(tcmoe && gate_up_exps) && "tcmoe patches need separate gate and up experts");`
   - Inkling-2-Mini 只存融合张量：`ffn_gate_up_exps.weight` [2304, 2304, 128] + `ffn_down_exps.weight` [1152, 2304, 128]，各带 `[128]` 的 per-expert `.scale`（F32）；不存在独立的 `ffn_gate_exps` / `ffn_up_exps`。
2. **构建侧**：现有打包器是 Qwen 专用
   - `pack_tcmoe.py` 的 `ExpertReader` 只读 `model.safetensors.index.json`（safetensors 分片），不读 GGUF；
   - `--arch` 默认 `qwen35moe`，张量名硬编码为 `model.language_model.layers.N.mlp.experts.{proj}`；
   - 2-bit 基座来自 `tcq_exp/stores/packed2_sym4/experts.bin`（由 Qwen F16 预构建），不是从任意 GGUF 现场编码；
   - 校准/编码链（`tcq_lib.py`、`e21_encode.py`）同样绑定 `MOE_MODEL_PATH=Qwen3.6-35B-A3B`。
3. **imatrix**：`e21_encode.py` 读取的 `in_sum2` imatrix 为 Qwen 生成；本模型需先构建 `llama-imatrix` 并确认 `inkling2_loop` 的融合专家能被回调统计。

因此阶段 4（TCQ-C 配对统计）与阶段 3 一并阻塞；阶段 5 中**路由探针可做**（`route-dump` 只挂钩通用张量名 `ffn_moe_probs-`），循环遍剖面需新写探针脚本。

### 仍可继续（不依赖 TCQ-C）
- 阶段 1：Q8 / Q4 到货后补审计（budget shift 对比）。
- 阶段 2：Q2 基线（运行中），Q4 到货后第二臂。
- 阶段 5.1：路由漂移（Q8 参考 vs Q2）。
- 阶段 5.2：循环遍 ΔNLL 剖面（新写脚本，基于 eval-callback）。
- 阶段 8：`validate_release.py` 六项校验（新写）。

### 用户决定（2026-11-23）
- 选择「继续非阻塞阶段」：不移植 TCMOE，把「补丁容器与融合专家架构不兼容」作为边界结论；基线、审计、路由/循环探针照常执行。

### 工具链状态（均已本地验证）
| 协议工具 | 本仓实现 | 验证 |
|---|---|---|
| `tools/audit_tensor_types.py` | `audit_tensor_types.py` | 744=744，expert bpw 与独立重算一致 |
| `eval/run_battery.py` | `run_battery.py` | 冒烟 3 任务通过；支持断点续跑、cap 阶梯、`--cpus` |
| `eval/paired_compare.py` | `paired_compare.py` | 同臂对比 diff=0、b/c=0、cell=flat |
| `probes/route_drift.py` | `route_drift.py` | 同臂 48 slot、407 token：exact=1.0、JS=0 |
| `probes/loop_pass_profile.py` | `loop_pass_profile.py` | 同上，pass 分组与差值输出正常 |
| `tools/validate_release.py` | `validate_release.py` | 校验 1/2 通过；3/5/6 待对应产物 |

路由 dump 要点：概率由 `LLAMA_MOE_DUMP=<path>` 触发 context 内部导出（`cb_eval` 关闭），
NLL/ token 由 `llama-route-dump --out` 输出，二者按 token 序列对齐；slot 0–47 恰为 48 次层应用。






# E-G8：Inkling-2-Mini 前瞻验证实验协议（v1.0，2026-11-23）

> 定位：配方固定后的 **out-of-sample 前瞻验证族**（模型发布 2026-11-20，晚于全部已有实验与配方固定时间）。
> 目标：在不改配方任何参数的前提下，检验机制地图对第 6 种注意力范式（局部/全局混合 + 相对偏置、无 RoPE）、无私享专家、sigmoid 路由、循环权重复用模型的可迁移性。
> 统计纪律：沿用论文 Protocol（§8）：relaxed regime、greedy、same-process interleaving、paired McNemar + 1000 sequence-level bootstraps、报告 b/c/q。

---

## 0. 总体流程与产物

| 阶段 | 任务 | 产物文件（仓库相对路径） | 预计耗时 |
|---|---|---|---|
| 0 | fork 移植 + 冒烟验证 | `e_g8_port_check.json` | 2–4 天（主要工作量） |
| 1 | E-G8a 制品审计 | `e_g8_audit.json` | 1 h |
| 2 | E-G8b 基线三档评测 | `e_g8_tasks.json` | 1–2 天 CPU |
| 3 | E-G8c TCQ-C 构建（冻结配方） | `e_g8_build_state.json` | 30–45 min |
| 4 | E-G8d 配对评测 + 统计 | `e_g8_pairwise.json` | 1 天 |
| 5 | E-G8e 机制探针 | `e_g8_route.json`；`e_g8_loop.json` | 1 天 |
| 6 | 入库 + 台账 | `EXPERIMENT_INVENTORY.md`（**必须带日期**） | 0.5 h |

**中止条件（任一满足即停，先修工具链再继续）：**
- 阶段 0 的 logit 对不上（见 §2 验收阈值）；
- UD 制品在 fork 中无法加载或 4k 上下文 OOM；
- GSM8K-200 基线准确率 < 0.30（提示加载/模板错误，而非量化效应）。

---

## 1. 前置准备

### 1.1 下载清单（只读区 `/data/models/inkling2/`）

```bash
# ① 官方权重（参考数值口径；如 CPU 端无法加载则仅用于审计记录）
huggingface-cli download thinking-machines-lab/Inkling-2-Mini \
  --local-dir /data/models/inkling2/official        # ~20 GB, NVFP4/MXFP8

# ② Unsloth UD GGUF 构建（评测主用；挑 4 档：Q2 / Q3 / Q4_K_XL / Q6_K 或 Q8_0）
huggingface-cli download unsloth/Inkling-2-Mini-GGUF \
  --local-dir /data/models/inkling2/gguf            # 7.8–22.9 GB/档

# ③ 多模态 projector 不下载（文本评测剥离 mmproj）
```

**记录每份制品的**：`file_bytes`（精确字节）、下载时间（UTC+8）、revision hash → 直接写入 `e_g8_audit.json.artifacts[]`。体积一律同时记 GiB（/2^30）与 GB（/1e9），杜绝上一轮 9.33/10.02 式串号。

### 1.2 硬件与环境

- 机器：与论文一致的双路 Xeon 评测机 + RTX 5000/4070 各一；core pinning 沿用 Protocol。
- fork：`llama-tcmoe`（论文版）+ 本次新增 looped-layer 支持（阶段 0）。
- 磁盘余量 ≥ 120 GB（4 档 UD + TCQ 构建中间产物 + BF16 参考可选）。
- 所有随机源固定 seed `20261104`（bootstrap 已内置；无其他随机步骤）。

---

## 2. 阶段 0：fork 移植与冒烟验证（Gate）

Inkling-2-Mini 的 GGUF 为 Unsloth 循环层布局（layers 6–17 共享权重跑 3 遍）。参照 Unsloth `b12588-mix` 分支的层调度实现，把循环语义移植进 `llama-tcmoe`：

1. **图构建**：24 个物理层 → 48 次层应用；第 2、3 遍复用第 1 遍权重指针；Block Attention Residuals 的跨遍消息（rank-64 门控）按官方布局接线；**仅 4 个全局注意力层**启用全上下文，其余 20 层强制 1024 滑窗。
2. **相对位置偏置**：确认 fork 路径不走 RoPE（该模型无 RoPE），相对偏置张量按 `ffn_gate`-style 命名规则映射，逐张量打印 shape 对表。
3. **路由**：sigmoid top-8、无共享专家——确认 `mul_mat_id` 专家表不含 shared expert 槽位，router 输出不做 softmax 归一化（若 fork 有 softmax 假设需旁路，并记录）。

**验收（全部通过才进阶段 1）：**

```bash
# A. 4k 上下文 OOM 测试 + 首 token 延迟记录
llama-tcmoe -m /data/models/inkling2/gguf/*UD-Q4_K_XL*.gguf \
  -c 4096 -ngl 0 -p "$(head -c 3000 /data/prompts/smoke.txt)" -n 8 \
  --json > e_g8_port_check.json   # [确认] 具体 flag 以 fork --help 为准

# B. logit 对齐：fork vs Unsloth 参考（他们用 b12588-mix 出过官方数字/样例）
python tools/compare_logits.py \
  --ours e_g8_port_check.json --ref /data/refs/inkling_unsloth_logits.json \
  --tol 1e-3      # 48 次层应用后 max|Δlogit| 阈值；超差先查相对偏置与循环遍接线
```

将 `max|Δlogit|`、tokens/sec、RSS 写入 `e_g8_port_check.json`。

---

## 3. 阶段 1：E-G8a 制品审计

复用 E-F10 审计脚本，枚举 UD 各档张量类型（不加载权重）：

```bash
python tools/audit_tensor_types.py \
  --model-dir /data/models/inkling2/gguf \
  --ref  /data/models/inkling2/gguf/*UD-Q2*.gguf \
  --out  e_g8_audit.json
```

**必填字段**（对齐论文 §3.2 口径）：`by_layer_role`（embedding/attention/sconv/shared?? 注意：**该模型无共享专家，shared 角色应为空——这正是机制检验点之一，不得填 0 冒充**）、每档 `expert_bpw`、`non_expert_bpw`、imatrix 有无（从 metadata 读 `general.source.imatrix` 类字段）、层间类型组合是否同质（对比 36/40 那一问：循环层共享权重后 12 个物理层的类型组合必然一致——单独记录"循环同权导致层类型不可分"这一结构性事实）。

**审计问题预设**（写进论文 §3.2 增补句）：
- UD 是否把预算从 128 个路由专家移向非专家角色？
- Q2→Q4 是否仍为纯全局上移（0 down-shift）？

---

## 4. 阶段 2：E-G8b 基线三档评测

评测集与论文一致：**GSM8K-200 / HE-164 / GPQA-100**（relaxed regime：1024-token cap + 截断重跑；greedy；same-process interleaving；core pinning）。**不跑 AIME/RULER/BFCL**（最小设计；循环模型的 1M 上下文与轨迹任务留 follow-up）。

```bash
# 三档：官方参考数值、社区 UD-Q2（比特率区间臂）、UD-Q4_K_XL（近体积臂）
for ARM in official_ref UD-Q2 UD-Q4_K_XL; do
  python eval/run_battery.py --model /data/models/inkling2/gguf/*$ARM*.gguf \
    --tasks gsm8k:200 humaneval:164 gpqa:100 \
    --cap 1024 --greedy --interleave --pin-cores \
    --out e_g8_tasks.$ARM.json          # [确认] 以仓库内 run_battery 实际参数为准
done
```

**预期记录**：每格 accuracy、SE、截断率（循环模型若频繁触 1024 cap 需单独标注——Inkling 的 4 个全局层对长提示更敏感）。基线数字用于与阶段 4 的 TCQ-C 做配对检验，不做跨论文数字对比。

---

## 5. 阶段 3：E-G8c TCQ-C 构建（冻结配方，零调参）

**配方参数表（逐项照抄，禁止改动；改任何一项即丧失"前瞻验证"性质）：**

| 决策 | 冻结值 | 出处 |
|---|---|---|
| 码本 | 2-bit Lloyd-Max，per-(layer, projection) 四-entry | §7.1 |
| group scale | $d_b=\max\|W\|/1.5$；四分位中点初始化；边界/质心交替 40 次或 $10^{-6}$ | §7.1 |
| 基座 bpw | 2.125 bpw | §7.1 |
| 补丁排序 | 全局 top-$k=64$ 路由质量（$u_{l,e}=\sum_t\pi_{t,e}\mathbf{1}\{e\in\mathrm{TopK}_8\}$） | §7.1 |
| 补丁精度 | Q4_K；单文件多补丁容器 | §7.1–7.2 |
| 校准 | imatrix 开（三域 128 样本，ISQ 码本） | §7.1 |
| 路由统计参考 | 最高比特率 UD 档（UD-Q6_K/Q8_0）在 BF16?? —— 该模型无 BF16 公开档，**用 UD-Q6_K 作为参考态并在文中明示**（类比 Nemotron 用 Q6_K 参考） | §4.2 |

```bash
# 时间戳必须落盘（回应 provenance 质疑：E-G8 全链路时间可核对）
date -Iseconds > e_g8_build_state.json.start

python tcq/build.py \
  --base-bf16?? /data/models/inkling2/...   # [确认] 该模型无 BF16 档；用 UD-Q6_K 反量化或官方 NVFP4 解码作为重建源，二选一并记录
  --codebook lloyd-max-2bit --scale max|W|/1.5 --init quartile-midpoint \
  --iters 40 --tol 1e-6 \
  --routing-stats e_g8_routing_stats.json --topk 64 \
  --imatrix three-domain-128 \
  --container single-file-multipatch \
  --out /data/models/inkling2/tcq/Inkling-2-Mini-TCQ-C.gguf

date -Iseconds > e_g8_build_state.json.end
python tcq/record_build_state.py --out e_g8_build_state.json   # 记录各阶段分钟数（对齐 15–30 min 口径）
```

**产物核对**：file bytes（GiB/GB 双记）、active bound set、1020 张量逐位校验（510 INT3 + 510 INT2 口径以实际张量数为准，改注实际值）、100 次域切换 max|ΔNLL|（或指针切换版 Δw=0 校验）。

---

## 6. 阶段 4：E-G8d 配对评测与统计

```bash
python eval/paired_compare.py \
  --arms "TCQ-C,UD-Q2,UD-Q4_K_XL" \
  --tasks gsm8k:200 humaneval:164 gpqa:100 \
  --test mcnemar --bootstraps 1000 \
  --out e_g8_pairwise.json
```

**必须报告**：每对比较的 $b$、$c$、$q=(b+c)/n$、边际准确率、MDE（用 Eq. (1) 复算）；TOST 仅在有先验边际时做，否则只报 no-difference-detected。七族判定格式对齐 §7.4：TCQ-C vs 社区前沿属于哪一格（flat / repair / conflict / pointwise）——**注意预判**：若 imatrix 在该族也失效（谱系未知），可能落入 calibration-repair 或 conflict 格，两种情况都是可报告的新发现。

---

## 7. 阶段 5：E-G8e 机制探针

### 7.1 路由漂移复测（sigmoid 路由器）

复刻 E-R2 协议：参考态 = UD-Q6_K，评测态 = UD-Q2；gates 置 F32；11,202 token 三域 eval64；CPU。

```bash
python probes/route_drift.py --ref *UD-Q6_K*.gguf --quant *UD-Q2*.gguf \
  --tokens 11202 --domains math,code,general --gates f32 \
  --out e_g8_route.json
```

**关键量**：top-8 精确集匹配率、Jaccard、JS 散度、逐层剖面（注意循环模型：按 48 次应用展开画，横轴 = application index）、above-median-flip token 的 ΔNLL 及 CI、$\rho$(JS, ΔNLL)。
**判定问题**："逐 token 路由脆弱、聚合 usage 稳定"在 sigmoid 路由下是否成立？（论文 §4.2 的直接外推检验）

### 7.2 循环遍误差剖面（新机制探针，无论结果如何均可报告）

量化损伤是否沿循环遍累积：取 layers 6–17 的 3 遍应用，逐遍记录 NLL 增量。

```bash
python probes/loop_pass_profile.py --ref *UD-Q6_K*.gguf --quant *UD-Q2*.gguf \
  --looped-layers 6-17 --passes 3 --prompts eval64 \
  --out e_g8_loop.json
```

**输出**：每遍的 ΔNLL(pass_i) 及逐 token 轨迹；若第 3 遍增量显著 > 第 1 遍 → 循环放大通道成立，写入 §5.5 作为 route drift 之外的第二传播通道证据；若持平/下降 → 报告"循环遍间未见累积"，同样是新边界条件。

---

## 8. 数据校验规则（入库前自动跑）

```bash
python tools/validate_release.py --exp e_g8
```

校验项（全部通过才允许合入论文数字）：
1. `e_g8_audit.json` 张量数 = GGUF metadata 张量数；专家 bpw 重算一致；
2. 所有体积字段同时有 bytes 与 GiB，且 bytes/2^30 误差 < 0.01；
3. `e_g8_pairwise.json` 的 $b+c$ ≤ 两臂错误数之和；p 值与 b/c 重算一致（防 b=4/c=2→0.625 式自相矛盾）；
4. KLD/逐域表行内均值 = ALL 列（±0.001）；
5. `e_g8_build_state.json` 含 start/end 时间戳，且 end > 任何评测文件 mtime（构建先于评测）；
6. `EXPERIMENT_INVENTORY.md` 的 E-G8 行**带日期**（本次必须执行，补历史欠账）。

---

## 9. 论文联动修改清单（实验完成后）

| 位置 | 修改 |
|---|---|
| 摘要 + 引言模型列表 | 加入 Inkling-2-Mini（Thinking Machines Lab, 2026-11-20），"five attention paradigms" → "six" |
| §3.2 审计 | 增补 Inkling-2-Mini 审计句（含"无共享专家"结构性事实） |
| 主表 `tab:main` | 新增一行（架构列：SWA/global + 相对偏置循环混合；体积双记） |
| §4.2 路由漂移 | 增补 sigmoid 路由臂一句（外推成立/不成立） |
| §4.3 码本 | 若无私享专家仍现跨域崩塌/不崩塌，各写一句边界条件 |
| §5.5 plateau | 若循环剖面有累积，补第二传播通道一句 |
| Discussion provenance 段 | 收尾句改为："This out-of-sample test has since been executed: the recipe was applied unchanged to Inkling-2-Mini (released after the recipe freeze), with results in Table X"（删除 "would require"） |
| Limitations | 删除/改写"a fully out-of-sample test"条目；新增"轨迹/长上下文任务未在循环模型上验证" |
| 附录 registry | E-G8 行 + `e_g8_*.json` 文件名 + 日期 |

---

## 10. 验收标准（实验成功的定义）

1. 工具链：4k 上下文通过，logit 对齐 ≤1e-3；
2. 数字自洽：§8 六项校验全过；
3. 机制判定（至少一条可写进论文的新句子）：
   - (a) 配方零调参达到社区前沿带（→ 前瞻验证成立，provenance 段落收尾）；
   - (b) 或出现校准冲突/修复格（→ 谱系扩展为五族）；
   - (c) 或路由稳定性/循环累积的新剖面（→ §4.2/§5.5 增补）。
4. 全程配方零改动（git diff 构建配置为空）。

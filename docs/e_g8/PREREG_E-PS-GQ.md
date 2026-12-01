# E-PS 预注册（Qwen3.6-35B-A3B · Pre-SINQ + GGUF 校准自由线）

## 1. 臂定义

| 臂 | 构成 | 对照 | 检验的声明 |
|---|---|---|---|
| PS-1 | pre-SINQ → llama.cpp RTN + imatrix，**逐张量类型表复刻 UD-Q2**（G4 公差带 11.45±0.30 GiB） | UD-Q2 | 「校准可省」在本生态是否更强 |
| PS-1b（参照，不进主对照） | 同上但 uniform 类型表（同 bpw 均匀分配） | PS-1 | 分离「预处理」与「类型分配」两个变量 |
| PS-2 | 同字节目标、Lloyd-Max 码本（TCQ 拟合器跑在 pre-SINQ 权重上，公差带同 PS-1） | PS-1、TCQ-C | 码本失配与函数保持预处理是否互补 |
| PS-3（可选） | pre-SINQ → 对齐 TCQ-C 预算（23.01±0.30 GiB） | TCQ-C | 分钟级流程的总质量对比 |

## 2. 闸门（按序，任一失败即停）

| 闸 | 判据 |
|---|---|
| G1 代码 | 官方 `presinq_models_generation` 不支持 `qwen3_5_moe` → 自研适配（D-PS3） |
| G2 单层 | fp32 精确算术下 MLP 输出 max\|Δ\| ≤ 1e-5；bf16 全模型 64-token logits 记录 max\|Δ\| 与 router top-8 一致率（不作硬门槛，见 D-PS5） |
| G3 全量 | 40 层变换后同上 G2 口径；bf16 路由一致率落盘 |
| G4 体积 | **realized volume ∈ 11.45 ± 0.30 GiB**（PS-1/PS-1b）；PS-2 同 PS-1；PS-3 ∈ 23.01 ± 0.30 GiB。精确字节落盘 `e_ps1_volume.json`；超出公差带用张量级阶梯调整重试，不视为失败 |
| G5 评测 | GSM8K-200 / HE-164 / GPQA-100 + 三域 KLD + 配对 BH |

## 3. 冻结参数

`group_size=64`、`n_iter=4`、专家分块 `chunk=64`；只变换 MoE（256 专家 gate/up/down + shared expert），
attention / router 之外的算子 / vision tower / MTP 不变换。

## 4. PS-1 类型表（归因隔离）

- 直接从 `model/ud/Qwen3.6-35B-A3B-UD-Q2_K_XL.gguf` 读 733 个张量的实际类型，生成
  `llama-quantize --tensor-type name=type` 覆盖列表（`ps_exp/e_ps1_type_table.json`）。
- `tcq_exp/results/e_f10a_tensor_types.json` 仅含 role 汇总与 top-upgrades，用作交叉校验，不直接驱动分配。
- imatrix：与 UD-Q2 同一份（来源、SHA256 落盘；若官方 imatrix 不可得则用本仓 Q8 参考态同语料生成，登记偏离）。
- PS-1b：uniform 类型表（按角色 bpw 均匀化），仅作机制参照。

## 5. κ̂ 测量协议（尺度不变口径）

- 估计器与 §5.2 selection rule 相同：`κ̂ = median(|W|) / quantile(|W|, p)`，在**同一组 (layer, projection)** 上分别测变换前、变换后。
- 报告：均值 + p05/p50/p95 分布；分组 = 3 类投影 × 40 层（gate/up/down，专家权重按物理张量）。
- 变换引起的幅值 `a`（amax/median）单独记录在 `e_ps_kappa.json` 的 `a_before/a_after`，**不进入 κ̂ 统计**。

## 6. 预登记决策表（防事后解释）

| 观测 | 结论 |
|---|---|
| κ̂ 下降 且 PS-2−PS-1 增益 ≪ E21 修复幅度 | 压尾机制确认，式 (2) 获外部前瞻验证 |
| κ̂ 下降 但 PS-2−PS-1 增益不变 | pre-SINQ 在本模型不通过尾部压平起效，§5.2 机制在该路径上被证伪 |
| κ̂ 不降 但 PS-1 涨 | pre-SINQ 走别的机制（如离群点抑制），如实报告为机制边界 |

## 7. 统计与产物（三行登记）

1. 主电池 9 格：PS-1 vs UD-Q2、PS-2 vs PS-1、PS-3 vs TCQ-C × {GSM8K, HumanEval, GPQA}；
   配对 McDonald/McNemar + 联合 BH-FDR，沿用 E-G8 的 `q_BH` / `q_disc` 双列口径（`q_disc=(b+c)/n`，b=前者错/后者对）。
2. 对照臂一律复用仓库已存的 UD-Q2 / TCQ-C per-item 结果，不重新跑。
3. 产物命名：`e_ps1_tasks.json`、`e_ps1_kld.json`、`e_ps_kappa.json`；体积 `e_ps1_volume.json`；偏差表沿用 D-PS 序列。

## 8. 偏离登记

| ID | 项 | 原因 | 处理 |
|---|---|---|---|
| D-PS1 | t_gu 的分组合并 | 256 专家拼接一次做 Sinkhorn 需 ~10 GB 显存 | 每 64 专家一块算列尺度，块间几何平均；任意正尺度严格函数保持，仅影响压缩收益 |
| D-PS2 | 只变换 MoE 专家与共享专家 | 分期策略；GatedDeltaNet 的 conv/SSM 引入非线性 | 第一版跳过 attention/视觉/MTP，后续单独评估 |
| D-PS3 | 自研适配替代官方脚本 | 官方只覆盖 dense Qwen3 与 DeepSeek-Lite（硬编码 64 专家） | 复用 `sinq.sinkhorn.sinkhorn_log`，按融合 3D 参数实现 |
| D-PS4 | 共享专家与 256 专家共用 t_gu | 输出经同一 post_attention_layernorm | gate/up 一律用层内统一 t_gu（含 shared 与 router），down 按专家独立 |
| D-PS5 | bf16 下全模型 logits 不可控 | bf16 尾数 8 位，缩放后舍入导致部分 token 的 top-8 集合翻转（首测 48 token 中 3 个） | G2/G3 以 fp32 层内 ≤1e-5 为硬门槛，bf16 全模型 logits 差值 + 路由一致率作为记录项；与 2-bit 量化的路由漂移相比量级更小 |
| D-PS6 | G4 体积公差带 | K-quant 体积按张量离散，无法先验精确等于 12,290,628,576 B | 11.45±0.30 GiB（PS-3 23.01±0.30），精确字节落盘 |
| D-PS7 | 逐张量类型表来源 | `e_f10a_tensor_types.json` 无完整逐张量表 | 直接从 UD-Q2 GGUF 读 733 张量类型生成覆盖；e_f10a 仅交叉校验 |

## 9. 资产

| 项 | 路径 |
|---|---|
| BF16 基座 | `E:\CUDA11.8\model\Qwen3.6-35B-A3B`（26 shards） |
| SINQ 官方代码 | `E:\CUDA11.8\train\ps_exp\SINQ`（huawei-csl/SINQ） |
| 适配脚本 | `E:\CUDA11.8\train\ps_exp\ps_qwen36.py` |
| 对照 UD-Q2 | `E:\CUDA11.8\model\ud\Qwen3.6-35B-A3B-UD-Q2_K_XL.gguf`（12,290,628,576 B = 11.45 GiB） |
| 对照 TCQ-C | `E:\CUDA11.8\train\tcmoe\out\model-tcmoe-q2nl-im.gguf`（24,711,991,680 B = 23.01 GiB） |
| 环境 | `kt_env` torch 2.4.1+cu124 / transformers 5.5.4；RTX 5000 16 GB；127.7 GB RAM |

## 10. 已知首测（2026-11-30，单层）

`--layers 0`：layer0 MLP 输出 max\|Δ\| = 2.14e-3（bf16），router top-8 一致率 93.75%（48 token），
全模型 logits max\|Δ\| = 1.19。归因：bf16 存储舍入 → 3 个 token 路由集合翻转 → 上层放大；非公式错误（D-PS5）。

## 11. 最终结果（2026-11-30，E-PS 线关闭）

探针统一：`inkling2/smoke.txt`，711 token，ctx 256，CPU 16 线程。

| 臂 | 构成 | 体积 GiB | PPL |
|---|---|---|---|
| UD-Q2（官方） | 大 imatrix | 11.447 | 11.8765 |
| PS-0（控制） | 原始权重，小 imatrix，UD-Q2 类型表 | 11.733 | 11.9390 |
| PS-1 | pre-SINQ，同 imatrix + 同类型表 | 11.447 | **14.2542** |
| PS-0′（控制） | 原始权重，Q4 预算表（Q4_K→Q5_K） | 23.771 † | 10.9297 |
| PS-3 | pre-SINQ，同 Q4 预算表 | 23.262 | **12.6118** |

> † 体积为磁盘文件实测字节：PS-0′ `ps0_q4.gguf` 25,524,406,016 B（23.771 GiB）、
> PS-3 `ps3_q4.gguf` 24,977,701,120 B（23.262 GiB）、TCQ-C 对照 24,711,991,680 B（23.013 GiB）。
> PS-0′ 是控制臂、不作体积闸，且含 `blk.40` 的 20 个 MTP 张量（D-PS10，约 +0.29 GiB），扣除后 ≈23.48 GiB；
> PS-3 实测 23.262 GiB ∈ 23.01 ± 0.30 公差带。两臂体积本就不同（差 0.509 GiB）。
> 该列此前误填为 G4 公差带下界（23.01 − 0.30 = 22.71），已按实测字节更正；PPL 与回退百分比不受影响。

- 回退：Q2 带 **+2.315（+19.4%）**，Q4 带 **+1.682（+15.4%）** —— 随位宽减弱但不消失。
- κ̂（组内 p99，40 层）：专家 gate −0.6%、up −0.4%、down +0.5%；shared +2.0%~+5.2%。**压尾假说不成立**。
- PS-2A（行 RMS 条件化，非函数保持）：fp 侧 PPL 9.7845 → **5,265,830**，Gate 0′ 失败，未进入量化；原因是 gate（SiLU）与 down（直入残差）的行尺度无相邻算子可吸收。
- 结论：pre-SINQ 的收益依赖量化器提供逐行/逐列尺度（SINQ 在量化前除以行尺度）；stock GGUF 的 32 值块 scale 不提供该能力，只剩列重分布的损害。支持 §5.2「机制移植需要量化器家族匹配」。
- 产物：`results/ps2a_gate0.json`、`results/e_ps_kappa.json`、`results/e_ps1_volume.json`、`results/e_ps3_probe.json`、`results/e_ps1_type_table.json`、`results/e_ps3_type_table.json`。

新增偏离：D-PS8（imatrix 仅 2,048 token、专家覆盖 80.47%–99.61%）；D-PS9（κ̂ 用组内 p99，64 值组）；
D-PS10（原始模型转换含 `blk.40` 的 20 个 MTP 张量，变换后保存不含；MTP 不入普通前向，PPL 对比不受影响，PS-0/PS-0′ 体积因此高 0.29 GiB）。

---

## §12 GQ 线关闭（2026-12-01）

结论：**OneComp GPTQ 在本机不可行，GQ-1 / GQ-2 / GQ-3 一并关闭**，未产出任何量化模型。

| 阻塞 | 事实 |
|---|---|
| 显存 | Qwen3.6-35B-A3B fp16 70 GB，单卡 16 GB；MoE 解融合后 31,030 个 `Linear` |
| `device_map="auto"` | CPU offload 层以 meta tensor 占位，chunked 量化读 `module.weight` 时报 `Tensor.item() cannot be called on meta tensors` |
| 纯 CPU 实体 | 可运行但 Hessian 与前向全在 CPU：实测 0.85 h/组 × 324 组 ≈ **274 h** |
| 原生 hook 模式 | 128×2048 单次前向需 32 GiB（SDPA），OOM |
| chunked 组放大 | XᵀX FP64 33.5 MB/Linear，整层 768 个 = 25.7 GB > 16 GB；组小则每组重跑全模型前向（8 组实测外推 375 h） |
| 校准 | C4 不可达（DNS 失败），改用本地 alpaca 46,437 条，已偏离论文 128×2048 C4 口径 |
| 改造空间 | 「逐层搬 GPU + XᵀX 落 CPU」需改 onecomp 内部且未验证，预估 4–21 h，收益不确定 |

实测耗时：128×2048/8 组 → 6h22m 完成 65 组（外推 375 h）；128×2048/96 组 → 7h 完成 34/324（外推 67 h）；32×1024/96 组 + `auto` → 2h27m 完成 49/324（外推 16 h）后崩 meta；32×1024/96 组 + CPU → 4h14m 完成 5/324（外推 274 h）。

偏离：D-GQ1（校准降为 alpaca/32×1024）；D-GQ2（无模型产出，导出与行为电池未执行）。
留档：`gptq_baseline/calib_alpaca.jsonl`（18 MB）、`gq1_run.py`、`gq2_run.py`；`site-packages` 的实验性改动已全部回滚。


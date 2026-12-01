# moe-quant-mechanisms

> **Where Low-Bit Quantization Damages MoE Models: A Seven-Family Mechanism Study with an Operability Demonstration**
> Manuscript under review at *Neurocomputing*, 2026.

Low-bit quantization of Mixture-of-Experts models is supplied through two tracks — vendor "official" checkpoints and the community GGUF ecosystem — yet **where** and **when** quantization damages quality remains unmapped. This repository is the code, data ledger, and llama.cpp integration behind a seven-family mechanism study that answers those questions, plus **TCQ**, a pipeline derived mechanically from the resulting mechanism map.

---

## 三大主张

论文在七个 2026 年 MoE 家族、五种注意力范式上，用配对协议加实测统计功效，给出三个结论：

### (i) 归因：任务条件性就是路由暴露

把专家敏感度分解为 `s = usage × q`（`q` 为内在可量化性）。跨域方差 **103.6% 来自路由用量、0.3% 来自内在可量化性**（份额超过 100% 是负协方差项）。

- 「哪些专家怕量化」是权重的属性（跨域 Pearson 0.92–0.96）；
- 「哪些专家重要」是路由的属性。
- 预算匹配消融把社区前沿拆解成组件阶梯：**只有 type-budget 重分配在任务级可检测**，per-layer / per-tensor 增量停留在似然分辨率。随机列表与反向列表对照在任务级均未检出信号，但论文 v7 明确这不构成「问题已关闭」的结论（**not closed**）——它是本协议统计功效下的分辨率陈述。

### (ii) 四层损伤图

| 层 | 损伤载体 | 关键测量 |
|---|---|---|
| **Token** | 码本失配承载跨域损伤 | 均匀码本下 math 补丁在 HumanEval 崩到 0.579；**Lloyd-Max 修复 +30~36 pt**（0.579→0.939、0.567→0.902） |
| **Route** | 逐 token 专家集漂移大、聚合排序稳 | top-8 精确匹配仅 **18.7%**（Jaccard 0.71），但逐层 top-64 重叠 **91.2%** → 逐 token 路由脆弱，usage 矩阵稳定 |
| **Task** | 饱和带 + 五个边界 | 校准缺失（Xing −12 pt）、多跳链（RULER-mh: base2 0.10）、竞赛难度（AIME 丢终止）、比特率敏感任务（GLM GPQA）、行为分级退化 |
| **Behavior** | 分级退化 + 校准冲突异常 | **Nemotron** 四档 Q2_K→Q6_K 准确率极差 3.0 pp；**Qwen3.6** 六个社区制品间波动约 10 pp；**Nemotron 上 imatrix 反而有害**（GSM8K 0.305 vs imatrix-off 0.715） |

外加一个**四家族校准谱**：Qwen3.6 有效 / MiniCPM 弱（方向性）/ Gemma-4 无效 / Xing 必需。校准是否有效是一阶问题，用哪套语料是二阶。

### (iii) 可操作性演示：TCQ

一条**每个设计决策都是机制图直读结果**的流水线，在 **15–30 CPU 分钟**内达到与社区前沿构建在任务级无法区分的质量。论文明确声明这是**存在性演示，不是最优性主张**——同体积下其分布保真度落后 near-volume 社区版约 5×，这一点论文直接报告。

## 七个家族与判定

| 模型 | 架构 | 对照基线 | 判定 |
|---|---|---|---|
| Qwen3.6-35B-A3B | GDN (Gated-DeltaNet) | iq2xxs, UD-Q2 | **GSM8K-1319 TOST 等价**（+0.23 pt，CI [−0.61, +1.06] ⊂ ±1.5 pt） |
| Gemma-4-26B-A4B | GQA | QAT, UD-Q4 | 平坦，且体积 −20% |
| MiniCPM-V 4.7 35B-A3B | GDN | Q4_K_M, mix | 不劣于 |
| Xing4.0-29B-A4B | MLA | iq4_xs, community | **校准修复**（缺校准 −12 pt，自采 imatrix +14 pt） |
| GLM-4.7-Flash 30B-A3B | MLA | UD-Q2, UD-Q3 | 任务×组件交互（GPQA +9 pt/档） |
| Nemotron-Cascade-2 30B-A3B | Mamba2 | i1-Q2_K, i1-Q3_K_M | **校准冲突**：imatrix 有害（−22 pt），imatrix-off 稳定 0.970 |
| Raon-1-mini-preview 28.8B-A4B | RDA+MLA | iq4_xs | 逐点 ≥ |

统计功效口径：配对 McNemar + 1000 次序列级 bootstrap，GSM8K-200 的 MDE 为 **±5.6 pt**、HE-164 为 **±4.2–6.5 pt**。全文的「无差异」「平坦」都是**分辨率陈述，不是等价性主张**，唯一的 TOST 等价在 GSM8K-1319 上。

## E-G8：Inkling-2-Mini 前瞻验证（预注册，已纳入论文）

七家族之外的**预注册前瞻验证**：把 TCQ 的冻结配方（零调参）直接搬到当时新发布、未参与任何机制研究的 **Inkling-2-Mini**（24 层 × 128 专家，sigmoid 路由），检验机制图能否外推。协议与 21 项偏离登记见 [`docs/e_g8/`](docs/e_g8/)。

三臂贪心评测（GSM8K-200 / HumanEval-164 / GPQA-100，cap 1024→2048→4096）：

| 任务 | Q2（2.58 bpw） | Q4（5.17 bpw） | TCQ-C（≈4.38 bpw） |
|---|---|---|---|
| GSM8K | 191 | 193 | **197** |
| HumanEval | 147 | 149 | 148 |
| GPQA | 46 | 54 | 47 |
| 合计 | 384 (82.8%) | 396 (85.3%) | 392 (84.5%) |

配对检验（9 格 McNemar + Benjamini-Hochberg）：**无显著格**，最小 `q_BH = 0.2812`。即在该模型上 TCQ-C 与社区基线落在同一条饱和带内——与七家族的结论方向一致，但同样只是分辨率陈述。

机制探针：域切换（100 段 / 6,724 token）ΔNLL = **−0.1106 nats/token**，100 次切换与单域纯跑**逐位相同**；专家敏感度（GPQA 32 题）敏感 top-16 中 **74.2%** 已在补丁内，top-64 Jaccard 0.547；容器逐位校验 **30/30**（5 层 × 3 投影 × 基座/补丁）。

### E-G8 之后的三条延伸（2026-11-29）

| 线 | 问题 | 结论 |
|---|---|---|
| **E-PS** | pre-SINQ 预处理能否迁移到 stock GGUF 量化？ | **不能**（已关闭）。Q2 带 PPL +19.4%、Q4 带 +15.4%，随位宽减弱但不消失；组内 p99 κ̂ 显示「压尾」假说不成立 → 机制移植需要量化器家族匹配 |
| **E-GQ** | OneComp GPTQ 能否在单卡 16 GB 上跑完？ | **阻塞**（无模型产出）。128×2048 / 8 层一组外推 ≈375 h；32×1024 / 96 组在 `device_map="auto"` 下因 meta tensor 崩溃 |
| **E-G8g** | κ̂ 选择规则正向跑一遍，会改变码本选型吗？ | **不会**。72/72 决策全部落入 LM 灰带（0.213 ≤ ρ̂ < 0.275），0 条进 uniform 段，与 E-G8c 冻结配方完全一致；最近边界余量仅 0.0163 / 0.0235，规则在该模型上无区分力 |

E-G8g 附带一个口径结论：Inkling-2-Mini 原生 NVFP4/MXFP8，`UD-Q8_K_XL` 的分层逐层镜像厂商原生分层，账本因此跑在模型原生离散权重分布的**精确表示**上——72 条中有 14 条 ρ̂ 恰为 0.250000，那是格点比值而非估计误差。

> 本节已纳入论文正文；补丁、脚本、结果与大工件校验清单均在库内。

## TCQ：设计决策与机制依据

| 设计决策 | 机制依据 | 验证 |
|---|---|---|
| 2-bit Lloyd-Max 底座（2.125 bpw） | token 层码本失配 | E21 wMSE / NLL、C2 KLD |
| 按路由质量 top-64 选补丁专家 | 路由暴露归因 | H1 组件阶梯、C1.2 随机列表、E-F3 |
| imatrix 默认开（ISQ 码本） | 校准谱 | C1.3 on/off 矩阵 |
| 单文件多补丁 + 指针切换 | 饱和带的部署价值 | E-H4b bound set |
| 跨模型可移植 | 饱和带的普适性 | G5–G7 配对 |

系统实现要点：base 与全部域补丁装在**一个文件**里（23.01 GiB 全载 / 14.57 GiB 单补丁 bound set）；请求级 `domain` 字段只改写逐层**索引表指针**（不动权重字节），微秒级，端到端切换秒级；`mul_mat_id` 混合类型节点（base+patch 同节点，100 轮交替 `max|dNLL| = 0`）+ 2-bit AVX2 LUT 内核（`vpermps`），补丁专家按原生 Q4_K 速度跑。冷加载 **69.6 s**（23 GiB 全文件，附录 A 口径），decode 7.11 t/s（较 iq2xxs **+17%**），prefill 是最弱轴。

## 仓库结构

| 路径 | 内容 |
|---|---|
| `code/tcq_exp/` | 主体实验脚本（112 个，含 vendored `moe_lib.py`），`a*` 换装与运行时、`b*` 路由分离度、`c*` 统计与配对、`d*` 残差谱与换装代价、`e*` 端到端评测 |
| `code/tcmoe/` | 单文件多补丁容器打包与逐位一致性校验 |
| `code/reverse/` | 由容器反解类型表、配对评测 |
| `code/route_consistency/` | 路由一致性复测 |
| `code/nemotron_ext/` | Nemotron 外延实验（含 `route/`） |
| `code/gptq_baseline/` | GPTQ 基线量化与评测 |
| `code/e_g8/` | E-G8（Inkling-2-Mini）评测工具：打包校验、逐位验证、三臂评测、配对统计、路由/敏感度探针、巡检 |
| `code/tcmoe/archs/` | 打包器的架构定义（`inkling2.py` 等），配合 `--arch` 使用 |
| `docs/` | 各组实验的**预注册 PREREG** 与**执行记录 PROGRESS**（`docs/e_g8/` 另含 PROTOCOL 与偏离表 D1–D21） |
| `llamacpp/` | 上游与 TCQ 两套补丁 + `llama-tcmoe.{h,cpp}`、`tcmoe-verify`；`llamacpp/inkling/` 为 Inkling 分支补丁 |
| `results/` | 各模块原始结果，按 `results/<module>/results/` 组织 |
| `artifacts/e_g8/` | E-G8 大工件清单（源模型/派生 GGUF 的字节数与 SHA256）与校验和 |
| `REPRODUCIBILITY.md` | 复现信息：硬件、工具链、依赖版本、GGUF 制品清单、已知缺口 |
| `requirements.txt` | L1（核验/分析）与 L3（INT4/路由）依赖及实测版本 |
| `repro_check.ps1` | 环境自检：解释器、依赖、llama.cpp 补丁、结果表 |

## 关键文档

| 文档 | 说明 |
|---|---|
| [`C5_method_framework.md`](C5_method_framework.md) | §5 方法框架：符号表、数学定义、算法与代码锚点 |
| [`CODE_INDEX.md`](CODE_INDEX.md) | 逐文件说明（取每个文件首段 docstring） |
| [`EXPERIMENT_INVENTORY.md`](EXPERIMENT_INVENTORY.md) | 实验总台账，含状态与逐项结果 |
| [`DATA_TABLE.md`](DATA_TABLE.md) · [`DATA_TABLE.csv`](DATA_TABLE.csv) | 按实验编号排列的数据表，附代码位置与结果文件路径 |
| `docs/<track>/PREREG.md` | 各组实验的先验假设与判定标准（跑之前写） |
| `docs/<track>/PROGRESS.md` | 执行过程与偏差记录 |

## 快速上手

```bash
# 环境自检（解释器 / 依赖 / 补丁 / 结果表；只读）
powershell -ExecutionPolicy Bypass -File .\repro_check.ps1

# 数据表路径校验（逐条核对结果文件是否在库）
python check_data_table.py

# 容器逐位一致性校验
cd llamacpp/new-files/llama.cpp/tools/tcmoe-verify && cmake -B build && cmake --build build

# 打补丁到 llama.cpp
git -C /path/to/llama.cpp apply llamacpp/llama.cpp-tcmoe.patch
```

复现依赖：Python 3（`numpy` / `torch`，部分脚本需 `llama-cpp-python` 或直接驱动 `llama-server`）、量化后的 GGUF 权重（路径参数传入，不入库）、以及 GSM8K / HumanEval / GPQA / AIME / RULER 评测数据（按各脚本 docstring 的格式准备）。每个脚本首段 docstring 说明了输入输出与运行方式。

## 边界与已知局限

- **Nemotron 的校准冲突**是机制图里最极端的校准单元，其路由漂移是 Qwen 的 8× 却不产生任务代价——递归状态架构上二者为何解耦仍是开放问题。
- 无校准基线（HQQ/SINQ）与误差补偿量化器（GPTQ/AWQ 类）在 **llama.cpp/GGUF 量化器族内没有原生类型**（`llama-quantize` 仅支持 Q8_0/F16/BF16/F32/COPY），相关比较停留在文献层面；**全部结论限于 RTN + imatrix**。
- 任务条件化配额分配在所研究的模型、码本、预算与任务下**失败**，向此外的迁移未验证。
- 轨迹级单元格为 n=20；math 补丁的点估计偏移（−7.5 pt）方向一致但不显著，属探索性观察。
- 硬件限于两台单机（双路 Xeon；RTX 5000/4070），不做跨硬件主张。

## 路径约定与结果文件

仓库根的 `code/` 对应原工作目录。文档中出现的不带前缀的脚本路径（如 `tcq_exp/e_f2_gsm8k.py`）**均相对于 `code/`**（实际位置 `code/tcq_exp/e_f2_gsm8k.py`）。

各模块的原始结果（JSON / JSONL / CSV / SVG）随仓库提供，共 **201 个文件**，位于仓库根的 `results/`：

| 目录 | 文件数 | 内容 |
|---|---|---|
| `results/tcq_exp/results/` | 152 | 组件阶梯、KLD、配对检验、码本拟合、换装代价、逐题输出、跨模型汇总 |
| `results/e_g8/results/` | 40 | E-G8 三臂逐题 JSONL、配对统计、路由与敏感度探针、逐位校验、runner/server 日志 |
| `results/nemotron_ext/results/` · `route/results/` | 4 | Nemotron 位宽曲线与路由统计 |
| `results/reverse/results/` | 3 | 容器反解元数据与配对评测 |
| `results/route_consistency/results/` | 2 | 逐层路由一致性 |

`DATA_TABLE.md` 中每一行的结果路径可直接对照定位。ERC（残差补偿）实验按导出约定不含在内；`_tmp_*`、`*smoke*` 等调试产物亦未纳入。

## 引用

```bibtex
@article{moe_quant_mechanisms_2026,
  title  = {Where Low-Bit Quantization Damages MoE Models:
            A Seven-Family Mechanism Study with an Operability Demonstration},
  note   = {Manuscript under review at Neurocomputing},
  year   = {2026}
}
```

## License

[Apache-2.0](LICENSE)

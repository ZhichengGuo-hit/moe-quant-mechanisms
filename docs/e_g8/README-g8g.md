# 增量补丁包 · E-PS / E-GQ / E-G8g（相对 `e_g8_bundle.zip`，2026-11-29 21:32）

本包只含**上一补丁包之后**的新增内容：文档、实验脚本、结果数据。E-G8 主线
（三臂评测、配对统计、E-G8f 敏感度、TCQ-C bounds、代码补丁）已在 `e_g8_bundle.zip` 中，
此处不重复；模型权重、派生 GGUF、pre-SINQ 输出、校准语料均不打包（见 §5 外部资产）。

## 1. 三条线的结论

### E-PS：pre-SINQ → stock GGUF 量化（已关闭）

探针 `inkling2/smoke.txt`（711 token，ctx 256，CPU 16 线程）：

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

- 回退：Q2 带 **+2.315（+19.4%）**、Q4 带 **+1.682（+15.4%）**，随位宽减弱但不消失。
- κ̂（组内 p99，40 层）：专家 gate −0.6%、up −0.4%、down +0.5%；shared +2.0%~+5.2% → **压尾假说不成立**。
- PS-2A（行 RMS 条件化，非函数保持）：fp 侧 9.7845 → **5,265,830**，Gate 0′ 失败，未进入量化。
- 结论：pre-SINQ 的收益依赖量化器提供逐行/逐列尺度；stock GGUF 的 32 值块 scale 不提供该能力，
  只剩列重分布的损害。支持「机制移植需要量化器家族匹配」。

### E-GQ：OneComp GPTQ（已关闭，无模型产出）

| 配置 | 实测 | 外推 |
|---|---|---|
| 128×2048 / 8 层一组 | 6 h 22 m 完成 65 组 | ≈375 h |
| 128×2048 / 96 层一组 | 7 h 完成 34/324 | ≈67 h |
| 32×1024 / 96 组 + `device_map="auto"` | 2 h 27 m 完成 49/324 后崩 | — |
| 32×1024 / 96 组 + 纯 CPU | 4 h 14 m 完成 5/324 | ≈274 h |

阻塞：16 GB 单卡 vs 70 GB fp16 + 31,030 个解融合 `Linear`；`auto` 的 CPU offload 层是 meta tensor，
chunked 量化读 `module.weight` 报 `Tensor.item() cannot be called on meta tensors`；纯 CPU 全流程不可行。
校准也从论文的 128×2048 C4 降级为本地 alpaca（D-GQ1）。`site-packages` 的实验性改动已全部回滚。

### E-G8g：κ̂ 选择规则的正向运行（零实验成本）

估计器 `ρ̂ = median(|W|) / quantile(|W|, 0.99)`，**张量池化**（该张量 128 专家合并算分位数），
粒度 = 每个存储张量 `(physical layer, projection)`，共 72 条决策，1446 s（纯 CPU）。

| 投影 | ρ̂ min | 中位 | max | 单专家 ρ̂ 范围 |
|---|---|---|---|---|
| gate | 0.245794 | 0.249895 | 0.251512 | 0.2037 – 0.2778 |
| up | 0.245877 | 0.249854 | 0.251460 | 0.2273 – 0.2727 |
| down | 0.229253 | 0.249911 | 0.251113 | 0.1786 – 0.2727 |

- **72/72 → LM（灰带 0.213 ≤ ρ̂ < 0.275），0 条落入 uniform 段**。即把规则正向跑一遍，
  得到的码本选型与 E-G8c 冻结配方（per-(layer, projection) 四 entry Lloyd-Max）完全一致。
- 规则在本模型上无区分力：没有张量进入前两段（<0.213）或 uniform 段（≥0.275）；
  最近边界余量 0.0163（L17 down 0.2293 vs 0.213）与 0.0235（全局 max 0.2515 vs 0.275）。
- 规则只决定码本选型，不决定是否量化；72 个张量全部仍进 Q2NL 基座。

#### 格点即 ground truth（重要口径）

厂商公告与 NeMo 文档（A 级源）确认该模型从预训练到部署**全程原生 NVFP4/MXFP8**
（20 层 NVFP4 + 4 层 MXFP8，"no conversion loss from quantization"），不存在更高精度的母本；
外部若流传 52.2 GB 的 "BF16" 文件，只能是同一格点的无损上投，本实验未使用、也不需要。

审计同时发现，发布档 `UD-Q8_K_XL` 的分层（blk 0–19 NVFP4、blk 20–23 BF16）**逐层镜像厂商原生分层**：
NVFP4 张量按位还原，MXFP8 的值可被 BF16 无损容纳。因此 E-G8g 的账本跑在模型原生离散权重分布的
**精确表示**上——格点是 ground truth，不是测量噪声。账本中 14/72 个张量的 ρ̂ 恰好为 0.250000，
这是原生权重分布的性质（格点比值），不是估计误差。

## 2. 目录

```
docs/     PREREG_E-PS-GQ.md      E-PS 预注册 D-PS1–D-PS10、§11 最终结果、§12 GQ 关闭
scripts/  select_rule.py         E-G8g 估计器与选择规则（可直接重跑）
          ps_qwen36.py           pre-SINQ 适配（GatedDeltaNet 以外的 MoE 专家 + shared）
          ps1_type_table.py      从 UD-Q2 GGUF 读 733 张量类型生成 --tensor-type 覆盖表
          ps_kappa.py            变换前/后的 κ̂ 测量（组内 p99 口径）
          ps_rowcond.py          PS-2A 行 RMS 条件化探针
          gq1_run.py / gq2_run.py  OneComp GPTQ 留档（32×1024、96 层一组、CPU），未再运行
results/  e_g8g_select_rule.json 72 条决策账本（含 rho_hat、kappa_hat、r_band、decision、per-expert 参考）
          e_ps_kappa.json        κ̂ before/after（40 层 × 3 投影 + shared）
          e_ps1_volume.json      精确字节
          e_ps1_type_table.json  UD-Q2 逐张量类型表（733 条）
          e_ps3_probe.json       PS-3 探针结果
          e_ps3_type_table.json  PS-3 类型表摘要
          ps2a_gate0.json        PS-2A 层内 G5 结果
          ps1_logit_check.json   G2 单层 logit 校验
code/     tcmoe-packer/archs/inkling2.py  与 e_g8_bundle 中同名字节一致（select_rule.py 的依赖）
```

## 3. 复现

```bash
# E-G8g（纯 CPU；约 24 min；需 gguf-py，见下）
python scripts/select_rule.py
#   -> results/e_g8g_select_rule.json
```

- 依赖：`numpy` + llama.cpp 的 `gguf-py`。**注意**：工作目录下若存在名为 `gguf` 的目录
  （例如存放 .gguf 模型的文件夹），Python 会把它解析成空命名空间包从而遮蔽真包；
  `select_rule.py` 已显式把 `llama.cpp/gguf-py` 插到 `sys.path[0]`。
- 脚本顶部为**本机绝对路径**（`ROOT`、`SRC`、`OUT` 与两个 `sys.path.insert`），移植到别的目录时
  需按实际布局改这 5 处；`SRC` 指向 UD-Q8_K_XL，`OUT` 指向 `inkling2/results/e_g8g_select_rule.json`。
- 源模型：`E:\CUDA11.8\model\inkling2\Inkling-2-Mini-UD-Q8_K_XL.gguf`（21.3 GB），
  路径写在脚本顶部 `SRC`。
- arch 描述符：`scripts/select_rule.py` 从 `OPENSOURCE/code/tcmoe` 导入 `archs.inkling2`，
  包内 `code/tcmoe-packer/archs/inkling2.py` 为同一文件的冻结副本。

E-PS 复现需 bf16 母本与 SINQ 官方代码（见外部资产），步骤与偏离见 `docs/PREREG_E-PS-GQ.md`。

## 4. 与上一包的关系

| 项 | e_g8_bundle.zip | 本包 |
|---|---|---|
| E-G8 三臂评测 / 配对 / 敏感度 / bounds | 全部 | 不重复 |
| llama.cpp 代码补丁 | 全部 | 不重复 |
| E-PS / E-GQ / E-G8g | 无 | **本包全部内容** |

## 5. 外部资产（未打包）

| 项 | 路径 | 字节 |
|---|---|---|
| Inkling-2-Mini UD-Q8_K_XL | `E:\CUDA11.8\model\inkling2\Inkling-2-Mini-UD-Q8_K_XL.gguf` | 21.3 GB |
| Qwen3.6-35B-A3B BF16 母本 | `E:\CUDA11.8\model\Qwen3.6-35B-A3B`（26 shards） | — |
| pre-SINQ 输出 | `ps_exp\qwen36_presinq`（16 shards） | ≈70 GB |
| 校准语料 | `ps_exp\gptq_baseline\calib_alpaca.jsonl` | 18,888,339 |
| 参考 logits | `ps_exp\results\ps1_ref_logits.pt` | 47,678,655 |
| UD-Q2 / TCQ-C 对照臂 | 见 `e_g8_bundle/artifacts/ARTIFACTS.json` | — |

## 6. 注意

- E-G8g 的 `kappa_hat` 列与 `rho_hat` 同值（同式、p=0.99、张量池化）；若 §5.2 的 κ̂ 采用别的 p，
  按该 p 重跑同一脚本即可。
- 账本的 `rows` 哈希为 `312804a8b6f59742c2809d9f71278c91dc6ea4800cbcc1d1b79f435dfac8b156`
  （元数据字段在最后一次写盘后就地更新，数值未变）。
- 权重许可归属上游 Thinking Machines / Unsloth，本包只提供校验清单与脚本。

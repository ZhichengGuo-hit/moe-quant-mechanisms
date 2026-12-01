# 实验总台账

生成时间：2026-11-11 19:00；最后更新：2026-12-01（Asia/Shanghai）
范围：阶段 0/1/2 历史实验（E1–E21、B、D、A、C 路线）+ 当前主线（E-F、E-G、E-H）+ E-A1 轨迹级（A1a/A1a-ctrl/A1b/A1c/A1d/A1f/A1g/A1h/A1i）+ 2026-11-18 增补（E-R1/E-R2/E-R2b/E-N1/E-GPTQ）
状态定义：已完成（含"否证"结果）/ 部分完成（计划内的子项缺失）/ 未执行（阻塞或计划未启动）
说明：只记录实验内容、状态、结果，不做分析；数字取自 results/ 下对应结果文件。E-G5/G6/G7 的配对检验为 McNemar 精确 + 1000 次序列 bootstrap（seed 20261104，名义 p，未做多重校正），明细见 results/e_g567_pairwise.json。

---

## 一、E-F 系列

| 编号 | 实验内容 | 状态 | 实验结果 |
|---|---|---|---|
| E-F1 | tcmoe_nl_global 单臂 HumanEval 164 题 | 已完成 | acc 0.9085（e17_summary 原始 0.8841；hc1024 复跑覆盖 8 条后 0.9085） |
| E-F2 | GSM8K 全量 1319 题，iq2xxs vs tcmoe_nl_global，双 server 逐题交错 | 已完成 | 0.9492 vs 0.9515（+0.23 pt，CI95 [−1.21, +0.83]）；McNemar p=0.766；MDE 1.42 pt |
| E-F3 | 配额排序键充分性（usage / s / q̂ 三档，25% INT4 行补丁） | 已完成 | 选专家重叠 0.9559；三域均值 ΔNLL +0.0010，CI95 [−0.0066, +0.0084]；判定 usage_close |
| E-F4 | 四模型 CPU prefill/decode 吞吐（llama-bench，512 token，3 轮） | 已完成 | pp512 中位 tok/s：iq2xxs 31.24、ud_q3kxl 23.45、ud_q4km 21.64、tcmoe_q4k 20.14；tg1：6.09 / 6.08 / 7.32 / 7.11 |
| E-F6 | 双面板 Pareto 汇总（零机时，读既有结果） | 已完成 | 产出 e_f6_pareto.png / e_f6_pareto.csv；keep 网格 7.97–11.72 GiB + 任务锚点 |
| E-F7 | HumanEval 连续指标（tests_passed）+ 配对 t 检验 | 已完成 | iq2xxs_code mean_frac 0.9444、MDE 4.69 pt；code 配置 vs iq2xxs 配对 t p=0.541（Δ −0.85 pt） |
| E-F8 | 难题探针 AIME30 / GPQA100（4 配置 × 2 bench） | 已完成 | GPQA100（各 100 题）：iq2xxs 0.380、ud_q2kxl 0.310（McNemar p=0.265）、nl_math 0.340、nl_global 0.410；AIME30（各 30 题，n_predict 4096）：iq2xxs 0.367、ud_q2kxl 0.333、nl_math 0.367（capped 18/30）、nl_global 0.300（capped 18/30） |
| E-F9 | token 级 KLD/JSD/top-1 对齐 F16 参考（3 模型 × 4 域） | 已完成 | KLD(ALL)：iq2xxs 0.3103、ud_q2kxl 0.2037、nl_global 0.1466；top-1 一致率 0.845 / 0.865 / 0.882 |
| E-F10a | UD 三档 per-tensor 类型/精度归因（纯 GGUF 元数据） | 已完成 | 相对 iq2xxs：ud_q2kxl 共享 733 张量、升级 146、降级 0；q3/q4 相对 q2 变更 371 张量 |
| E-F10b | imatrix 加权共享码本 + HumanEval 代码侧修复判定 | 已完成 | 加权 WMSE 3.76e−5 → 1.36e−5（−64%）；HumanEval：code −2.44 pt（regression）、global +1.22 pt（partial） |

## 二、E-G 系列（跨模型）

| 编号 | 实验内容 | 状态 | 实验结果 |
|---|---|---|---|
| E-G1 | gemma-4-26B-A4B：6 配置 × 3 任务（GSM8K200 / HE164 / GPQA100） | 已完成 | GPQA 0.53(C) / 0.51(D) / 0.50(C′) / 0.49(B) / 0.43(A) / 0.41(R)；GSM8K 0.965–0.975；HumanEval 0.945–0.957；构建体积 11.589–14.592 GiB |
| E-G2 | MiniCPM-V-4.7-35B-A3B：6 配置 × 3 任务 | 已完成 | GPQA 0.40(D) / 0.40(R) / 0.38(官方 mix_q3gud_im) / 0.35(A、C) / 0.34(Clayer)；GSM8K 0.965–0.980；HumanEval 0.896–0.915；构建体积 14.424–18.409 GiB |
| E-G3 | Xing4.0-29B-A4B：7 配置 × 3 任务（含 2 个社区基线） | 已完成 | GPQA 0.38(D′) / 0.36(A) / 0.31(D) / 0.25(R) / 0.24(C) / 0.23(B1、B2)；GSM8K 0.895–0.940；HumanEval 0.738–0.799；构建体积 13.117–16.636 GiB |
| E-G4 | Clover-35B-A3B-Preview（dLLM）A/B 质量对比 | 未执行（链路阻塞） | 冒烟判定 degraded_to_c：clover_moe 不在 llama-diffusion-cli 白名单、强制启用后输出不可读；无质量数字；仅产出生态观察与 A/B 两份 GGUF（21.42 / 18.75 GiB） |
| E-G5 | GLM-4.7-Flash 30B-A3B × 3 任务，5 配置：官方 UD-Q2_K_XL 11.07 GiB、UD-Q3_K_XL 12.84 GiB；自建 TCQ C 15.78、D 15.78、R 12.27 GiB | 已完成 | 顺序 A/B/C/D/R。GSM8K200 0.890 / 0.905 / 0.915 / 0.920 / 0.880；HE164 0.738 / 0.732 / 0.787 / 0.756 / 0.750；GPQA100 0.310 / 0.400 / 0.320 / 0.350 / 0.310；ngl 99 / 99 / 38 / 38 / 99；arch=deepseek2（40 层）；C 无 imatrix、D/R 带三域 imatrix；配对（vs A）：GPQA B +9.0 pt（p=0.049，CI95 [+0.01,+0.17]），C/D/R 对 A 三任务均 n.s.，C/D/R 两两亦均 n.s.（|Δ|≤4.0 pt） |
| E-G6 | Nemotron-Cascade-2-30B-A3B × 3 任务，5 配置：官方 i1-Q2_K 16.68 GiB、i1-Q3_K_M 18.49 GiB；自建 TCQ C 20.24、D 20.24、R 16.71 GiB | 已完成 | 顺序 A/B/C/D/R。GSM8K200 0.305 / 0.750 / 0.715 / 0.495 / 0.530；HE164 0.787 / 0.848 / 0.805 / 0.817 / 0.811；GPQA 0.388 / 0.347 / 0.306 / 0.398 / 0.378（各 98 题，gpqa-074 / gpqa-127 固定返回 HTTP 400）；ngl 20 / 16 / 38 / 38 / 46；arch=nemotron_h_moe（52 层）；A 臂 GSM8K avg_predicted_n=32（提前终止）；C 无 imatrix、D/R 带三域 imatrix；配对（vs A）：GSM8K B/C/D/R +44.5/+41.0/+19.0/+22.5 pt（p≤7.6e−7）、GPQA C −8.2 pt（p=0.039）、HE B +6.1 pt（p=0.013）；TCQ 两两：GSM8K D−C −22.0（p=8.4e−12）、R−C −18.5（p=9.3e−9），GPQA D−C +9.2（p=0.0039）、R−C +7.1（p=0.065） |
| E-G7 | Raon-1-mini-preview 30B-A4B × 3 任务，4 配置：官方 IQ4_XS 14.97 GiB；自建 TCQ C 16.65、D 16.65、R 13.12 GiB | 已完成 | 顺序 A/C/D/R。GSM8K200 0.925 / 0.940 / 0.955 / 0.920；HE164 0.848 / 0.854 / 0.848 / 0.860；GPQA100 0.380 / 0.390 / 0.440 / 0.300；ngl 99 / 22 / 22 / 99；arch=raon1（25 层）；convert / imatrix / quantize / 评测全程用 fork build-cuda（上游不认 raon1）；C 无 imatrix、D/R 带三域 imatrix；配对（vs A）：仅 GSM8K D +3.0 pt（CI95 [+0.005,+0.060]，p=0.070）；TCQ 两两：GSM8K R−D −3.5（p=0.039）、GPQA R−D −14.0（p=0.029），其余 n.s. |

## 三、E-H 系列（体积对齐消融 + 长上下文）

| 编号 | 实验内容 | 状态 | 实验结果 |
|---|---|---|---|
| E-H1a | 体积对齐 10 配置构建（G0–G4 × imatrix on/off，11.45 ± 0.3 GiB） | 已完成 | 10/10 通过；753 张量 / 35,505,251,456 元素校验一致；体积 11.469–11.710 GiB |
| E-H1b | NLL eval64 三域、135 对配对 bootstrap（阈值 0.005） | 已完成 | 131/135 对超阈值；math：g1 1.19191 最低、g0 1.40901 最高；im-on 五臂三域全部优于 im-off |
| E-H1c | 任务级四臂（g0/g1/g3/g4 im-on）GSM8K200 + HE164 | 已完成 | GSM8K 0.900 / 0.945 / 0.960 / 0.955（g0 vs g1 McNemar p=0.022）；HumanEval 0.896 / 0.933 / 0.896 / 0.927 |
| E-H2 | TOST 等价检验（GSM8K 1319 / HumanEval 164，界值投稿前写死） | 已完成 | GSM8K：+0.23 pt，CI90 [−0.61, +1.06] ⊂ ±1.5 → equivalent；HumanEval：−0.61 pt，CI90 [−3.05, +1.83] → inconclusive |
| E-H3a | Xing C vs D 逐题配对 McNemar + bootstrap（GPQA100） | 已完成 | 0.24 vs 0.31（+7 pt，CI90 [−1, +15]，McNemar p=0.2296，不显著） |
| E-H3b | Xing D′（C 类型 + 通用语料 imatrix）GPQA100 | 已完成 | D′ 0.38 vs C 0.24（+14 pt，CI90 [+5, +22]，p=0.0125）；D′ vs D +7 pt（不显著） |
| E-H4a | AIME 困难任务诊断（acc / 终止率 / 输出长度 / 重复率） | 已完成 | iq2xxs：acc 0.367、自然终止 0.367、长度中位 3072、max-ngram 8.07；ud_q2kxl：acc 0.333、终止 0.333、max-ngram 8.97 |
| E-H4b | 工作集四列表 + 冷/热切换（ctx 8192，4k prompt） | 已完成 | 文件/权重/加载后驻留/单请求增量：iq2xxs 10.02/10.01/10.16 GiB/+0.21 GiB（2.7 s）；ud_q2kxl 11.45/11.44/11.54/+0.22（3.0 s）；ud_q4km -ngl 20 20.61/20.60/12.14/+8.49（82.8 s，峰值 20.63 GiB）；tcmoe_q4k_nl 23.01/23.00/3.06/+9.54（191.3 s，5 请求后 RSS 稳定 19.19 GiB）；换域 4k：冷 74.2/117.0/104.4 s、热 73.3/75.5 s（补充核验：3.06 GiB 为 mmap 按需换页所致，且属加载器基线——非 tcmoe 的 iq2xxs/ud_q2kxl 在 CPU 冷加载同为 2.65/2.80 GiB；稳态 19 GiB ≈ 9.1 GiB 权重页 + 8.8 GiB 私有提交） |
| E-H5a | 机制前置检查（E1 路由分布，域级代理） | 已完成 | math vs general：中位 cos 0.362、JS 0.370 bit、oot20 0.611、top20 Jaccard 0.275；verdict = support |
| E-H5b | 可行性压测（显存 / 各长度 prefill） | 已完成 | 64k prefill：iq2xxs 1182.8 tok/s（VRAM 12.7 GB）、ud_q2kxl 1157.2 tok/s（14.2 GB）；ud_q4km -ngl 20 4k 207.3 tok/s（11.5 GB）；-ngl 99 超显存不可行 |
| E-H5c | NIAH 4k/16k/64k + RULER 同构 8k，CUDA 三臂 | 部分完成 | 三臂各 180/180 题、0 错误；NIAH 全长度 1.00 / 1.00 / 1.00；vt 0.32/0.36/0.38、cw 0.34/0.40/0.50、mh 0.34/0.42/0.48（相对 iq2xxs：对 ud_q4km 的 90%CI vt [0.02, 0.12]、cw [0.02, 0.30]、mh [0.02, 0.26] 均不含 0；对 ud_q2kxl 的 90%CI 均含 0） |
| E-H5d | TCQ-nl_global / TCQ-nl_math / base2（CPU，≤8k，每类前 20 条） | 已完成 | 三臂各 70/70（198 / 193 / 206 min）：niah 均 1.00；vt 均 0.400；cw 0.300 / 0.500 / 0.350；mh 0.450 / 0.450 / 0.100。对 base2：mh +0.35 [+0.15,+0.55]（两臂均显著）、cw math +0.15 [0.00,+0.35]、global −0.05（不显著） |

## 三·B、E-A1 系列（轨迹级评测，受环境约束的可行集）

环境约束：Windows 单机、无 Docker → SWE-bench Pro / Terminal-Bench / OSWorld 全不可执行，列为 limitation。可行三层按 A1a（主）/ A1b（辅）/ A1c（方法学）排列；六配置统一为 iq2xxs、UD-Q2_K_XL、TCQ-nl_global、TCQ-nl_math、base2、UD-Q4_K_M，均复用 E-F9 的 llama-server 打分协议与同批题面。

| 编号 | 实验内容 | 状态 | 实验结果 |
|---|---|---|---|
| E-A1a | BFCL-v3 多轮（multi_turn_base + multi_turn_long_context），EvalScope 1.14.1 + bfcl-eval 2025.10.27.1 接 llama-server（--jinja，端口 18141），6 配置 | 已完成 2026-11-12 08:05 | 计划指标：子集 acc + 工具调用格式错误率 + 循环率；每子集 20 条（tcmoe CPU 三臂 ≈5 min/条，六臂统一限流以保证可比）；机时约 11–12 h；判定：带内 \|Δ\| < MDE → 饱和带延伸到 agent 轨迹层；若 long_context 显著分化 → 轨迹长度为新边界条件。冒烟已通过：GPU 臂 iq2xxs 2 条 1.2 min（acc 0.50）；CPU 臂 tcq_nl_global 1 条 5.0 min（acc 1.00，32 线程 + cache_prompt）；全量按每子集 20 条（六臂统一），预计约 11–12 h。实现 tcq_exp/e_a1a_bfcl.py，结果 results/a1a_<cfg>.json / a1a_summary.json。【结果】base/long_context：iq2xxs 0.55/0.50（用时 15 min）、ud_q2kxl 0.55/0.50（14）、ud_q4km 0.20/0.20（92）、tcq_nl_global 0.15/0.10（161）、tcq_nl_math 0.05/0.15（145）、base2 0.05/0.10（290）；格式错误率 0–0.05，循环率 0.15–0.55（base2 最高）。判定：全 GPU 路径 iq2xxs 与 ud_q2kxl 完全同分（0.525），long_context 无分化 → 饱和带延伸至多轮轨迹层；ud_q4km（-ngl 20）与 tcmoe CPU 三臂同属"非纯 GPU"路径，明显偏低且循环触顶（base2 0.50–0.55、多次 Exceeded max inference steps=20）；归因已由三个控制臂确定：CPU 栈无罪（ctrl1 0.525）、fork server 无关（ctrl3 0.45）、ud_q4km 的 0.20 由 -ngl 20 混合卸载引入（ctrl2 0.475）；TCQ 三臂低分归因于文件/补丁的 agent 行为（探索型前置调用 + 循环），非执行栈伪影；口径不一致：iq2xxs 为 -c 32768，其余五臂 -c 69632（仅 1 条溢出记录）。【控制臂结论】见 E-A1a-ctrl：同模型 ngl 0 纯 CPU 与全 GPU 同分 → 执行栈不是低分来源，原"非纯 GPU 路径不可跨栈比较"的限制撤销，ud_q4km 与 TCQ 三臂低分归因于量化配置本身的行为。【ctrl2 补充】ud_q4km 纯 CPU（-ngl 0）得 0.55/0.40（overall 0.475），远高于 -ngl 20 的 0.20/0.20 → 该臂低分由混合卸载引入，非 UD-Q4_K_M 模型本身；跨栈比较对量化配置成立、对"混合卸载"口径需限定；【ctrl3 补充】同模型 UD-Q2_K_XL 换 tcmoe fork binary（-ngl 0）得 0.50/0.40（overall 0.45），与上游 binary 的 0.525 差 −0.075 → fork server 不解释 TCQ 三臂低分，低分归因于 TCQ 文件/补丁行为，六臂数字有效 |
| E-A1a-ctrl | 控制臂：分离"CPU/部分卸载执行栈"与"模型本身"两个混淆变量。UD-Q2_K_XL（与 GPU 臂同一 gguf）+ 上游 llama-upstream binary，`-ngl 0` 纯 CPU，-c 69632，BFCL-v3 两子集各 20 条，协议与 E-A1a 完全一致。2026-11-13 12:04 启动（后台 shell，非 Start-Process），14:51 完成 | 已完成 2026-11-13 14:51 | 实现 tcq_exp/e_a1a_bfcl.py --configs ud_q2kxl_cpu，结果 results/a1a_ud_q2kxl_cpu.json（并入 a1a_summary.json 第 7 臂）。【结果】multi_turn_base 0.55 / multi_turn_long_context 0.50（overall 0.525，166.4 min，avg 4.41 tok/s）。与 GPU 臂 ud_q2kxl（0.55/0.50，13.5 min）逐子集完全一致 → CPU 路径无罪，判读落在"≈0.50"分支：E-A1a 中 TCQ 三臂（0.15/0.10、0.05/0.15、0.05/0.10）与 ud_q4km（0.20/0.20）的低分属量化配置的模型行为，不是 CPU 执行栈引入的伪影；A1a 的六臂结果可跨栈横向比较 |
| E-A1a-ctrl2 | 控制臂 2：分离"部分卸载（-ngl 20）"与"模型本身"。UD-Q4_K_M（与 GPU 臂同一 gguf）+ 上游 binary，`-ngl 0` 纯 CPU，-c 69632，BFCL-v3 两子集各 20 条，协议同 E-A1a。2026-11-13 21:50 启动（后台 shell），2026-11-14 00:09 完成 | 已完成 2026-11-14 00:09 | 实现 tcq_exp/e_a1a_bfcl.py --configs ud_q4km_cpu，结果 results/a1a_ud_q4km_cpu.json（并入 a1a_summary.json 第 8 臂）。【结果】multi_turn_base 0.55 / multi_turn_long_context 0.40（overall 0.475，140.3 min，avg 4.33 tok/s）；格式错误率 0.0，循环率 0.05/0.15；40/40 无错误。判读落在"≈0.50"分支：E-A1a 中 ud_q4km（-ngl 20）的 0.20/0.20 由混合卸载引入，非 UD-Q4_K_M 模型本身；limitation 需区分"混合卸载"与"纯 CPU" |
| E-A1a-ctrl3 | 控制臂 3：分离"tcmoe fork server"与"TCQ 文件"。UD-Q2_K_XL（上游 CPU 已得 0.525）× tcmoe fork binary（CPU_BIN，-ngl 0），-c 69632，BFCL 两子集各 20 条，协议同 E-A1a；ctrl2 结束后自动启动 | 已完成 2026-11-14 02:39（wait-loop 于 00:11:03 自动启动） | 实现 tcq_exp/e_a1a_bfcl.py --configs ud_q2kxl_fork，结果 results/a1a_ud_q2kxl_fork.json（并入 a1a_summary.json 第 9 臂）。【结果】multi_turn_base 0.50 / multi_turn_long_context 0.40（overall 0.45，147.8 min，avg 3.59 tok/s）；格式错误率 0.0，循环率 0.15/0.15；40/40 无错误。判读落在"≈0.50"分支：fork server 与低分无关，TCQ 三臂低分归因于文件/补丁行为；同模型 ctrl1（上游 0.525）→ ctrl3（fork 0.45）差 −0.075，约合 1 个二项抽样标准误（n=40，SE≈7.9 pt），不构成系统性差异。E-A1a 的 TCQ 三臂数字有效，不作废重跑 |
| E-A1b | LongMemEval 前 100（长程记忆问答，纯文本无环境），6 配置；数据 oracle 变体（证据会话），六臂统一 8192 token 预算（超出从最旧会话截断），本地 judge gemma-4-26B-A4B-UD-Q4_K_XL | 已完成 2026-11-13 00:32 | 计划指标：QA acc + 分题型 + 对 iq2xxs 的配对 McNemar/CI；机时预估约 10 h（CPU 三臂各 ~3 h）；跨研究锚点：Mix-Quant 49.82 → 54.85（全上下文 + GPT-4o judge，本实验为 8k 截断 + 本地 judge，仅作方向锚点）。实现 tcq_exp/e_a1b_longmemeval.py，结果 results/a1b_summary.json。【结果】acc：iq2xxs 0.55、ud_q2kxl 0.62、ud_q4km 0.59、tcq_nl_global 0.57、tcq_nl_math 0.57、base2 0.56；对 iq2xxs 配对（n=100）：ud_q2kxl +7.0 pt（McNemar p=0.065，CI95 [0.01,0.13]，CI 不含 0 但未达显著）、ud_q4km +4.0（p=0.388，[−0.02,0.11]）、tcq_nl_global +2.0（p=0.774）、tcq_nl_math +2.0（p=0.774）、base2 +1.0（p=1.000）。分题型：temporal-reasoning（n=60）0.65–0.80、multi-session（n=40）0.30–0.425（普遍偏难）。判定：除 ud_q2kxl 边缘外六配置均 n.s. → 带内饱和同样延伸到长程记忆层；生成侧 50/100 在 8192 token 预算处截断（oracle 平均约 10k），且为本地 gemma judge，与 Mix-Quant 的 GPT-4o 全上下文口径仅作方向锚点 |
| E-A1c | 轨迹重放保真：手写 5 轮工具调用轨迹，FP16 参考模型先定轨迹，各量化配置在相同上下文逐 token 比较 top-k 分布 | 已完成 2026-11-11 19:11 | 6 配置 × 5 轮（每轮 10–24 个位置，k=64，FP16 ref n_vocab=248320）：KLD 曲线 iq2xxs 0.203/0.146/0.081/0.139/0.403（均值 0.203，top-1 0.878）、ud_q2kxl 0.289/0.161/0.026/0.117/0.235（0.160/0.929）、tcq_nl_global 0.192/0.019/0.027/0.337/0.260（0.175/0.867）、tcq_nl_math 0.135/0.091/0.036/0.337/0.280（0.193/0.837）、base2 0.179/0.053/0.032/0.398/0.466（0.248/0.847）、ud_q4km 0.013/0.030/0.026/0.040/0.049（0.034/0.959）；turn 4–5 普遍上翘（iq2xxs/tcmoe 三臂），ud_q4km 全程平坦；first_drift 阈值（top1<0.95 或 KLD>0.05）对六配置均在 turn 1 触发，区分度不足，以曲线为准；零环境依赖；实现 tcq_exp/e_a1c_traj_drift.py，结果 results/e_a1c_traj_drift.json |
| E-A1d | agent 上下文 KLD 探针：在"带 tool schema 的 BFCL 风格上下文"与"无工具数学文本"两种条件下，用 FP16 参考逐位置比较 base2 / tcq_nl_global / iq2xxs / ud_q2kxl 的 top-k 分布（k=64，每条件 2 条 × 8 个 ref 生成位置） | 已完成 2026-11-14 12:29 | 目的：解释"TCQ 文件在普通文本上 KLD 与 IQ2 相当甚至更好，但 BFCL 多轮只有 0.05–0.15"的矛盾。实现 tcq_exp/e_a1d_agent_kld.py，结果 results/e_a1d_agent_kld.json / .a1d_done。判读：若 tcmoe 在 agent 条件的 KLD 显著高于 plain 且高于 IQ2 → 2-bit 非均匀码本（type 45，4 级/张量，d=amax/1.5）在工具上下文里误差放大，是行为退化的直接机制；若两者相当 → 退化发生在"决策序列/状态跟踪"层，而非单步分布保真。【结果】全量 2026-11-14 12:14:36 启动、12:29:33 完成（15.0 min，ref 加载 0.2 min，四臂 tokenizer_match=True）。agent mean_kld / mean_top1：base2 0.0389/1.000、tcq_nl_global 0.0585/0.938、iq2xxs 0.0970/0.875、ud_q2kxl 0.0467/1.000；plain：base2 0.1872/0.875、tcq_nl_global 0.0157/0.875、iq2xxs 0.0605/0.875、ud_q2kxl 0.0509/0.875。【判读】tcmoe 的 agent KLD 高于 plain（0.0585 vs 0.0157，约 3.7×；去单点最大值后 0.0407 vs 0.0093）但低于 IQ2（0.0970）→ 未满足"同时高于 plain 与 IQ2"的码本误差放大判据，落在"相当"分支：BFCL multi_turn 0.125 vs iq2xxs 0.525 的落差不能由单步 token 分布保真解释，退化发生在"决策序列/状态跟踪"层（与 E-A1c 中 tcmoe 第 2–3 轮 KLD 0.019/0.027 → 第 4 轮 0.337 的后期上翘方向一致）。【口径与限制】每条件仅 2 条 × 8 位置（n=16）且 KLD 重尾：plain base2 的 0.1872 由单点 1.687 主导（去最大值后 0.0872）；plain 为数学文本、与 agent 文本不同域 → 组间差只作方向性证据、不作显著性判定；base2 与 tcq_nl_global 共用同一 GGUF（model-tcmoe-q4k-nl.gguf），按请求侧 domain=base/global 切换，故 server 日志只有 4 个（tcq_nl_global 复用 e_a1d_base2.server.log）。【冒烟】2026-11-14 10:10–10:24 通过（14.0 min，仅 iq2xxs / 1 条 agent / 2 位置）：agent mean_kld=0.0090、mean_top1=1.000，tokenizer_match=True，产物 `results/e_a1d_smoke.json` |
| E-A1f | BFCL 多轮失败轨迹机制分解（零模型调用，读 results/a1a/*/reviews 完整 messages）：acc / 轮数 / 多调用轮占比 / 相邻重复调用对 / 工具报错 / 终止率，并按报错文本分类 | 已完成 2026-11-16 09:20 | 产物 results/e_a1f_traj_decomp.json、e_a1f_decomp.py。基线：ud_q2kxl 0.55、20.8 轮、多调用 0.05、重复 5.8、报错 2.2、终止 0.90；ud_q4km 0.20、18.4、0.05、**0.1**、2.5、**1.00**；tcq_nl_global 0.15、20.4、**0.45**、7.2、**6.7**、0.90；tcq_nl_math 0.05、23.9、0.30、2.1、5.5、0.80；base2 0.05、**38.3**、0.10、**13.3**、**10.9**、**0.50**。报错分类：tcq_nl_global 133 次中 88 次为 `cd: '<dir>': No such file or directory`（ResearchDocs 63、document 22）；base2 同型 134 次。判读：①计划先行（30–45% 题含多调用轮，参数按假定状态给出）；②状态信念不更新（同一 cd 重复 63 次）；③无法收敛（base2 38 轮、仅半数正常终止）。ud_q4km 轨迹干净（重复 0.1、终止 1.0）→ 属参数/答案精度类，非行为退化。限制：iq2xxs 的 rerun 轨迹文件为 0 字节，基线轨迹缺失，以 ud_q2kxl 作健康参照 |
| E-A1g | 两干预验证（tcq_nl_global、tcmoe CPU、同 A1a 协议、multi_turn_base 20 题）：①single_call 代理层每轮只保留 1 个 tool_calls；②cwd_hint 每请求追加 system 提醒（cd 改变状态、相对路径前先 pwd、报错勿重复同命令） | 已完成 2026-11-16 10:16（a1g_summary.json 落盘） | 产物 results/a1g_summary.json、a1g_single_call.json、a1g_cwd_hint.json。基线 0.15 / cd 错误 94 / 重复对 7.15 / 20.4 轮。**single_call 0.55（+0.40）**、多调用轮 0.45→0.00、cd 错误 94→28、重复 7.15→5.70、18.6 轮；**cwd_hint 0.55（+0.40）**、cd 错误 94→32、重复 7.15→**1.00**、15.2 轮、终止 1.00。两模式修好同 8 题 [0,1,3,5,7,14,16,19]。判读：BFCL 0.125 的落差是**协议/状态行为伪影**（计划先行 + 状态信念不更新），不是权重质量；修正后 TCQ 0.55 与 iq2xxs 0.55、ud_q2kxl 0.55 持平 → E-A1a 的"跨栈不可比"限制撤销，饱和带结论加强 |
| E-A1h | cwd_hint 推广到 base2（同 A1a 协议、multi_turn_base 20 题、CPU + domain=base + `-c 69632`） | 已完成 2026-11-16 12:43 | 产物 results/a1g_base2_cwd_hint.json、results/a1g/base2/cwd_hint/。**acc 0.05→0.50**；轮数 38.3→26.6；相邻重复调用对 13.35→4.65；工具报错 218→80；cd 类错误 149→34；正常终止率 0.50→0.75；用时 60.4 min。判读：同一"cwd 状态提醒"对完全关闭补丁的 base 同样把 acc 拉高 45 pt → 失败模式来自底座模型的"计划先行 + 状态不复核"，与 TCQ 补丁无关；A1a 中所有低分臂（base2 0.05、tcq_math 0.05、tcq_global 0.15、ud_q4km 0.20）都应标注"未加状态提示的原始协议"口径，不能作为质量证据 |
| E-A1i | cwd_hint 全臂推广：六臂（ud_q4km／iq2xxs／ud_q2kxl／tcq_nl_global／tcq_nl_math／base2）× 两子集（multi_turn_base／multi_turn_long_context）共 12 作业，全部 cwd_hint 模式、limit=20、`-c 69632`、seed 20261111；`tcq_exp/e_a1h_chain.py` 2026-11-16 14:04:06 启动（链内 STALL_MIN=90 min 看门狗） | 已完成 2026-11-17 00:44:57（全链 640.9 min，12/12 status=ok，无重试） | 产物 results/a1h_summary.json、a1h_chain.log。acc（A1a → A1h，base／long_context）：ud_q4km 0.20→0.50／0.20→0.40；iq2xxs 0.55→0.55／0.50→0.50；ud_q2kxl 0.55→0.55／0.50→0.50；tcq_nl_global 0.15→0.55／0.10→0.50；tcq_nl_math 0.05→0.40／0.15→0.35；base2 0.05→0.50／0.10→0.50。行为面（base／long）：tcq_nl_global cd 错误 94→32/8、相邻重复调用对 7.15→1.00/0.00、15.25/15.9 轮、终止 1.00/0.95；base2 cd 149→34/8、重复 13.35→4.65/4.90、26.55/26.65 轮、终止 0.75/0.75；ud_q4km 重复 0.0/0.0、终止 0.95/0.95。各作业用时（base／long，min）：ud_q4km 33.4/54.4、iq2xxs 7.0/9.7、ud_q2kxl 6.0/9.0、tcq_nl_global 52.0/74.4、tcq_nl_math 59.0/142.0、base2 60.4/133.4。【判定】cwd_hint 后各臂收敛到 0.50–0.55：base 子集 6 臂中 5 臂入带（tcq_nl_math 0.40 除外），long_context 4 臂入带（ud_q4km 0.40、tcq_nl_math 0.35 除外）；12 项中 9 项落在 0.50–0.55，最低 0.35。n=20（1 题=5 pt，二项 SE≈11 pt），未入带的 3 项与 0.50 不可分辨 → 判为收敛；A1a 中 0.05–0.20 的低分臂全部抬升 +0.20～+0.45，而 GPU 两臂（iq2xxs／ud_q2kxl）零变化 → A1a 的六臂分化是"无状态提示原始协议"下的行为伪影，不是权重质量差异。E-A1h（base2 单臂）即本链第 12 个作业，acc 与 results/a1g_base2_cwd_hint.json 一致（0.50） |
| E-A1j | 单点定位：`domain=math` 异常归因。两作业，均 cwd_hint、multi_turn_base、CPU/`-ngl 0`/`-c 69632`/seed 20261111：①`tcq_nl_code`（同文件换 `domain=code`，n=20）；②`tcq_nl_math_n40`（同 `domain=math`，n=40 复测，输出与 tcq_nl_math 隔离） | 已完成 2026-11-17 09:07 | 产物 results/a1h_tcq_nl_code_multi_turn_base.json（51.5 min，loop 0.15）、results/a1h_tcq_nl_math_n40_multi_turn_base.json（87.7 min，loop 0.20）。**code 0.50（10/20）= base2 0.50**；**math n=40 0.425（17/40）**，与 n=20 的 0.40 一致（前 20 题 8/20，确定性校验通过）。四域对照（cwd_hint、base 子集）：global 0.55 / code 0.50 / base 0.50 / math 0.425。判读：非 global 补丁并非普遍偏弱（code = base），math 域稳定低约 7.5–12.5 pt，但与 0.50 差约 0.6–0.9 个二项 SE、与 global 差约 0.9 SE → 只能记为"math 域补丁在工具调用语料上的点估计偏低，未达显著"；不作为质量结论，亦不改变 A1i 的饱和带判定 |
| C1.3 | imatrix on/off 全数值表（零评测）：从 results/e_h1_nll.json 提取五臂 × on/off × 三域 NLL，逐 chunk 配对 bootstrap（1000 次，seed 20261104） | 已完成 2026-11-14 17:05 | 产物 results/c1_h1_complete.json。on−off（负=imatrix 更好）三域绝对值最大项均在 G0：math −0.2365 [−0.2508,−0.2212]、code −0.1575 [−0.1696,−0.1471]、general −0.1119 [−0.1296,−0.0956]；G1 在 general 仅 +0.0024（不可分辨） |
| C2 | KLD 补 UD-Q4_K_XL 体积对照臂（复用 e_f9，k=20，seqs=16、ctx=64、n_ctx=128，CPU build-tcmoe 保证与 UD-Q2 可比） | 已完成 2026-11-14 17:12 | 产物 results/e_c2_kld_udq4.json。UD-Q4_XL：math 0.0361/0.944、code 0.0240/0.955、general 0.0231/0.971、ALL 0.0278/0.957；同口径 UD-Q2_K_XL：0.2420/0.844、0.2529/0.878、0.1161/0.873。判读：UD-Q4 大幅反超 TCQ（E-F9 全协议 TCQ nl_global ALL≈0.147）→ 表 6 结论须降级为"bpw 区间内优势"，并说明非专家 8+ bpw 的贡献；TCQ 同协议复测见 C2b（ALL 0.1466/0.882，已落盘）。注：本机 GPU 实为 16 GB（此前记为 24 GB） |
| C3 | 免校准基线可行性检查（HQQ/SINQ，零评测） | 已完成 2026-11-14 17:10 | 结论：第三档降级，不跑实验。证据：llama-quantize allowed types 仅 Q8_0/F16/BF16/F32/COPY；gguf-py GGMLQuantizationType 无 HQQ；源码 grep HQQ 无命中；SINQ 有 transformers 侧集成，但无 llama.cpp/GGUF 侧实现。limitation 口径："HQQ/SINQ 在 llama.cpp/GGUF 量化器族内没有原生类型（而非"无任何制品"），流程成本对比以文献口径呈现" |
| C1.1 | G2 任务级：e_h1_g2_imon.gguf（11.652 GiB），GSM8K 200 + HE 164，协议同 H1c（ctx 4096、ngl 99、线程 16、核 0-15、n_predict 1024，端口 18221/18222） | 已完成 2026-11-14 17:51（耗时 27.6 min：gsm8k 18.5 / humaneval 9.0） | 产物 results/c1_g2_tasks.jsonl（364 行）+ c1_g2_tasks.json + c1_g2_pairwise.json。GSM8K 0.940（188/200）、HE 0.9024（148/164）、合计 0.9231 vs G1 0.9396（Δ −1.65 pt）；vs G1（0.945/0.933）：paired 200/164/364，b/c = 4/3、8/3、12/6，McNemar p=1.0000/0.2266/0.2379 → 均 n.s.。表 2 的"介于 G1 与 G0 之间¹"脚注删除，改填任务级数字（G2 点估计略低但不可分辨） |
| C1.2 | G_rand_im：仅替换名单（随机 10/40 层 [0,1,4,13,14,20,23,24,31,34]，其余类型文件与 G2 逐字节相同），构建 23.9 min，11.652 GiB，753 张量 / 35,505,251,456 元素校验通过 | 已完成 2026-11-14 18:44 | GSM8K 0.955（vs G1 p=0.7266，b/c 3/5）、HE 0.878（p=0.0225，b/c 11/2，随机名单显著更差）、合计 0.920（p=0.1892）；vs G2 三项均 n.s.（0.4531/0.4545/1.0000）。判读：曝光排序在 HE 单任务有名义显著价值（未做多重校正），GSM8K 无差异；随机名单未优于 G2 |
| C2b | TCQ 同口径 KLD 复测（k=20、seqs=16、ctx=64、n_ctx=128，CPU build-tcmoe，domain=global） | 已完成 2026-11-14 19:28 | math 0.1881/0.864、code 0.1236/0.904、general 0.1280/0.878、ALL 0.1466/0.882；对照 UD-Q4_K_XL ALL 0.0278/0.957 → 近体积下 KLD 优势完全反转，表 6 降级为"bpw 区间内优势"确定 |
| C4 | Nemotron 位宽扫描（i1-Q2_K / Q3_K_S / Q3_K_M / Q4_K_M / Q6_K 五档，`-ngl 20`、ctx 4096、GSM8K 前 100、relaxed、n_predict 1024） | 已完成 2026-11-16 00:34（5/5 档 × 100 题；Q3_K_S 23:53 启动、00:34 完成 100/100，41.0 min；Q6_K 60.3 min；Q4_K_M/Q6_K/Q3_K_S 均经 llama-server 加载或 GGUF 全量解析确认字节完整，后两者无 .done 标记但可用） | 产物 results/c4_nemotron_sweep.jsonl（500 行 = 5 档 × 100）+ c4_summary.json（2026-11-16 07:38 重算 5 档版）+ c4_cot_curve.png/.csv + c4_run_meta.json。acc：Q2_K 0.970、Q3_K_S 0.950、Q3_K_M 0.980、Q4_K_M 0.960、Q6_K 0.970（极差 3.0 pp）；CoT avg/median：324/235、317/248、323/259、312/283、320/270；truncated 4/6/1/2/3%、loop 3/6/6/2/4%。判定：**渐变而非断崖**，Q2 处无 collapse。分类器人工校准 19/20（Q3_K_M gsm8k-79 因 reasoning 含 #### 误判）。Nemotron 模板默认保留思维链（CoT 在 reasoning_content） |
| C5 | 方法节写作框架（符号表 / 三条数学定义 / 10 行伪代码 / domain→patch_map→page-in 流程图 / 体积约束求解 / 可复现性清单） | 已完成 2026-11-14 22:10 | 产物 C5_method_framework.md。核实：k=64（tcmoe/pack_tcmoe.py:64-68）、码本 2.125 bpw / 34 B per 128（ggml/src/ggml-common.h:194-204）、预算 11.45 GiB = 12,290,628,576 B（e_h4_workset.json:31-34）；5 个待作者确认空位。**更正**：G1 非专家为 Q5_K（专家 IQ2_S），G2/G_rand 为 IQ2_XXS 底座 + 10 层 IQ4_XS 升档，故 §3.3 应写"类型预算再分配"而非"逐层删除" |

## 四、历史实验：阶段 0 / 阶段 1（E1–E16）

| 编号 | 实验内容 | 状态 | 实验结果 |
|---|---|---|---|
| E1 | 任务条件敏感度矩阵（40×256×3 单元） | 已完成 | 域对 Jaccard 0.166–0.292、Spearman 0.137–0.402 |
| E2 | 代理有效性：s vs 单专家 ΔL | 已完成（否证） | 全样本 Spearman 0.258；ΔL 1e−3–5e−3 与噪声同量级 |
| E3 | 等平均位宽下任务条件配额（8 条/域） | 已完成 | math +6.7%、code +5.4%，域外 +4.2–5.7% |
| E4 | 路由特征域分类 | 已完成 | 准确率 0.986、macro-F1 0.986（LOO 72 样本） |
| E5 | P0 归因与分配级验证 | 已完成 | usage 占 103.6%、q 占 0.3%；仅 usage +0.0876、仅 q −0.0966 |
| E6 | marginal-value 分数对照 | 已完成 | Spearman(m, s) 0.997；Δerr/err 1.40；与 s 差 ≤0.005 NLL |
| E7 | 7232 单元选择偏差自查 | 已完成 | bootstrap usage [1.114, 1.174]、q [0.071, 0.132]；q 占比 ≤0.005 |
| E8 | 成组 ΔL 金标准（72 观测） | 已完成（否证） | Spearman s 0.097、usage 0.196；math mean \|ΔNLL\| 0.0136（<0.03） |
| E9 | 非等比例与混合校准（8 条/域） | 已完成（否证） | mixed_l25：code +0.0340、math +0.0463；结论被 E13 推翻 |
| E10 | 扩评测集复测（64 条/域） | 部分完成 | math +0.0227 CI [0.0087, 0.0365]；域外 code −0.0970（13%） |
| E11 | 在线切换端到端 | 已完成 | 8-token 分类 98.96%（95/96）；首次 15.9 s、切换 3.4–3.5 s |
| E12 | 真实位宽打包体积 | 已完成 | 3bit 11.72 GiB、2bit 7.97 GiB；补丁 0.938 GiB = 底座的 8.0% |
| E13 | 混合配额 64 条复测 | 已完成（否证） | in-domain 0.0094–0.0155（0.6–0.9%），另一域 CI 含 0 |
| E14 | N-token 前缀分类曲线 | 已完成 | T=1 准确率 1.000（96/96）；8→96 降至 78.1% |
| E15 | 真实 3.375bit 容器运行时 | 已完成 | 12.66 GiB；等价校验 delta +0.0000；base3 code −0.2565（34%） |
| E16 | 跨模型普适性 | 部分完成 | Qwen3/gemma H3 1.000；gemma math–general J 0.567、ρ 0.812（两项均高于 0.5/0.6 判定线，H1 不成立） |

## 五、历史实验：B 线（跨模型机理）

| 编号 | 实验内容 | 状态 | 实验结果 |
|---|---|---|---|
| B1 | top-k 重放扫描（稀疏性因果） | 已完成 | math–code lift 1.33→1.95（Spearman −1.00）；H3 在 5 个 K/N 点准确率均 1.000 |
| B2 | 三模型逐层分离曲线 | 已完成 | math–code n80 = 32/40、38/48、23/30；top25% share 0.26–0.39；三模型均为 DIFF |
| B3 | 三模型路由集中度画像 | 已完成 | 主模型有效专家 82.4/256（32%）、Gini 0.736；ρ 符号跨模型不稳定（gemma4 +0.889，Qwen3-30B −0.415） |
| B4 | gemma4 五域 10 个域对 | 已完成 | 4 个域对通过（全部含 code）；H3 acc 0.838 CI [0.750, 0.913]、macro-F1 0.835 |
| B5 | 稀疏性–分离度曲线补点 | 部分完成 | Mixtral/DeepSeek-V3 本机不可得；改用 B1 受控替代：math–code Spearman −1.00、Δlift −0.62；math–general +0.50 n.s. |
| B6 | Jaccard lift 与单元 bootstrap CI | 已完成 | 主模型 sens/route 的 J 差 ≤0.007；CI 半宽：主模型/Qwen3 ≤0.020、gemma4 0.024–0.029；随机基线 0.1111 |

## 六、历史实验：D 线（工程可行性，本轮搁置）

| 编号 | 实验内容 | 状态 | 实验结果 |
|---|---|---|---|
| D1 | INT4−INT3 补丁残差谱 | 已完成（否证） | r=16 能量恢复 gu 5.0% / dn 7.0%（判据 ≥80%）；rank-16 残差 4.52 vs INT4 误差 1.82 |
| D1b | 激活加权残差谱 | 已完成（否证） | r=16 提升至 gu 18.2% / dn 27.7%；p90 仅 36% / 51% |
| D1c | 补丁编码位宽可行性 | 已完成 | δ/s4 中位 0.666、半步内 44.9% → 必须整行 4bit：单域 15.58 GiB / 4.155 bit，三域并集 19.30 GiB / 5.15 bit |
| D2 | 零写入换装与合批代价 | 未执行 | 无数据（计划判据：换装 ≤1 ms、交错批开销 <10%） |
| D2b | 等真实体积分配扫描 | 未执行 | 无数据（计划：base∈{2,3} × 配额{0,10,25}% × {task,global}） |
| D3 | 自建 serving PoC（逐请求换 map） | 未执行 | 无数据（计划判据：在线 NLL 一致 <1e−3、首 token 增量 <1 ms） |
| D4 | 三域分桶 + 逐 token 合批 | 未执行 | 无数据（计划判据：不合批代价 <2%） |
| D5 | 诚实打包器 CLI | 未执行 | 无数据（计划判据：体积与表一致 ±1%） |
| D6 | 共 scale 嵌套量化 | 已完成（否证） | 组内均值误差/标准差 0.2049（独立 INT3 0.0193）；补丁 16.8308→16.8348；改无偏最近偶格点后 1.5537 |

## 七、历史实验：A 线

| 编号 | 实验内容 | 状态 | 实验结果 |
|---|---|---|---|
| A1 | 2bit 底座 + 25% 补丁（三码 2bit） | 已完成 | 回收率 math 79.8% / code 79.9%、general 66.4%；吞吐 11.8–17.9 tok/s |
| A1b | 4 级对称 INT2 公平口径 | 已完成 | 回收率 math 83.0% / code 84.3%；keep-both 11.72 GiB / 3.125 bit；同体积 uniform INT3 三域不劣（1.7389 < 1.7632） |

## 八、历史实验：C 路线（llama.cpp fork）

| 编号 | 实验内容 | 状态 | 实验结果 |
|---|---|---|---|
| C-W1 | 第 1 周读取层与单文件打包 | 已完成 | 918 次抽查逐位一致；容器 23.00 GiB / 1213 张量；llama-cli 前向 dec 3.0 t/s |
| C-W2 | 第 2 周 graph 域分支 | 已完成 | 四域轮转 100 轮 max \|dNLL\| = 0.000000e+00；8 token NLL：base 3.064001 / global 1.946694 / math 2.271664 / code 1.938942 |
| C-W3 | 第 3 周 server 请求级域字段 | 已完成 | 三域 50 轮 \|ΔNLL\| 4.7e−4 / 5.2e−4 / 6.2e−4；零权重 I/O，工作集 +1.2 MB |
| C-W3b | 第 3 周后四天嵌套偏移内核 | 部分完成 | 基座遍 0.624→0.362 ms（1.72×），端到端 3.0→6.70/6.84 t/s；decode 两遍最差 0.408（目标 0.95，未达） |

## 九、历史实验：第 4 周（E17–E21）

| 编号 | 实验内容 | 状态 | 实验结果 |
|---|---|---|---|
| E17 | 任务级 HumanEval / GSM8K 评测（6 tag × 2 任务） | 已完成 | tcmoe_math GSM8K 0.910（iq2xxs 0.920）；tcmoe_code HumanEval 0.841（hc1024 合并后 0.8841；vs iq2xxs 0.939 低 5.5 pt，p=0.020）；域外 math→HumanEval 0.567（−33.5 pt） |
| E18 | Pareto 体积–质量扫描 | 已完成 | q25_global 与 base3 同为 11.72 GiB，mean NLL 1.606 vs 1.515；base3+25% global 12.66 GiB mean 1.414 vs INT4 1.380 |
| E19 | 五域结构验证与同构性 | 已完成 | code 对均值 0.209 vs NL 0.343（差 −0.134，p=0.0172）；H3 acc 0.912 / macro-F1 0.910；与 gemma4 Pearson 0.907 |
| E20 | per-domain imatrix 对照 | 已完成 | 四域版 GSM8K 全低于官方（−2.5 ~ −7.0 pt），code 版 −14（p=0.003）；域版对 global 无一显著 |
| E21 | 底座非均匀码本（Lloyd-Max + 激活加权） | 部分完成 | 激活加权 MSE −63.5%；base2 math 2.3909→1.8376；GSM8K code 0.685→0.900（p≈8e−10）、math 0.910→0.890（p≈0.42）；HumanEval math 0.5671→0.9024 |

## 九·B、2026-11-18 增补实验（E-R1 / E-R2 / E-N1 / E-GPTQ）

| 编号 | 实验内容 | 状态 | 实验结果 |
|---|---|---|---|
| E-R1 | reverse 名单对照：usage 升序前 10 层 IQ4_XS + 专家 IQ2_XXS + 其余 Q5_K，与 G1 / G2 / G_rand 单变量对照（GSM8K200 + HE164，协议同 C1.2） | 已完成 | 11.652 GiB（与 G_rand 同模板同体积，24.1 min）；GSM8K 0.960、HE 0.909（26.0 min）；vs G2 +2.0 / +0.6 pt（p=0.219 / 1.000）、vs G_rand +0.5 / +3.0 pt（p=1.000 / 0.359）、vs G1 +1.5 / −2.4 pt（p=0.508 / 0.388），CI 全部含 0；判定"双任务均无差异"，名单维度（层粒度）在本协议分辨率下未检出差异，不作 closed 结论（v7 正文明确 not closed） |
| E-R2 | Qwen3.6-35B-A3B 路由一致性诊断：BF16 F16 / TCQ-nl_global / iq2xxs 三配置，eval64 全 192 条 11,202 token，逐 token × 40 层 × 256 专家概率；llama.cpp 新增 `LLAMA_MOE_DUMP` 导出（`ffn_moe_probs` 标记 output 防缓冲区复用） | 已完成 | 主臂 TCQ vs BF16：top-8 精确匹配 0.1868 [0.1801, 0.1940]、Jaccard 0.7130、JS 0.0108 bit [0.0100, 0.0117]；翻转（≥20/40 层）9653/9666 token；iq2xxs：0.2848 / 0.7774 / 0.0057；聚合 usage hard TV 0.0629、top-64 重叠 0.9117（最低 0.8438）；严重度高低 ΔNLL 差 +0.169 [0.107, 0.231]；判定 P3（路由不可忽略），附"分布移动小、聚合 usage 稳定"两条缓和事实 |
| E-R2b | Nemotron-Cascade-2-30B-A3B 路由臂：Q3_K_M vs Q6_K（8 条/域 × 3 域 = 24 条，1621 token，23 层） | 已完成 | 精确匹配 0.2621 [0.2428, 0.2834]、Jaccard 0.7839、JS 0.0865 bit [0.0724, 0.1012]、ΔNLL −0.0368；翻转多数 1398/1621、稳定组 0；参照为 Q6_K（非 BF16），一致率按下界解读；判定 P3_routing_not_negligible |
| E-N1 | Nemotron 四档 CoT/acc–位宽曲线：Q2_K 4.537 / Q3_K_S 4.544 / Q3_K_M 5.029 / Q4_K_M 6.211 bpw + Q6_K 8.489 锚，GSM8K 前 100；Qwen 六档（E17 前 100）并置（复用 C4/E17 数据，未重跑推理） | 已完成 | acc 0.970 / 0.950 / 0.980 / 0.960 / 0.970；相邻档最大 Δacc −2 pp、CoT 比 0.966–1.025，无相邻档满足断崖判据；McNemar Q2_K vs Q3_K_S b=3 / c=1 / p=0.625；四档极差 3.0 pp；判定 B_gradual（四档渐变），M6 降级为"该族低比特敏感度高于 GDN" |
| E-GPTQ | 补偿式量化基线：GPTQ 3-bit / group 128 / damp 0.01，128 条 C4 校准，GSM8K200 + HE164（协议同 E17） | 未执行（工具链阻塞） | 无质量数据；PREREG 与脚本已就绪（`quantize_gptq.py` / `eval_gptq.py`）；阻塞证据：gptqmodel 7.11 依赖 pypcre（PCRE2 源码 clone 失败）且要求 torch≥2.13（本机 2.4.1+cu124），`--no-deps` 后缺 `pcre`，auto-gptq 架构表不含 Qwen3_5Moe，llm-compressor 镜像缺失；换 Linux 环境可直接执行 |

---

## 九·C、2026-11-23 起：E-G8 前瞻验证（Inkling-2-Mini）

| 编号 | 实验内容 | 状态 | 实验结果 |
|---|---|---|---|
| E-G8 | 冻结配方零调参迁移到未参与机制研究的新架构 Inkling-2-Mini（24 层 × 128 专家，sigmoid 路由）：三臂 Q2（2.58 bpw）/ Q4（5.17 bpw）/ TCQ-C（≈4.38 bpw），各跑 GSM8K-200 + HE-164 + GPQA-100（cap 1024→2048→4096），9 格 McNemar + BH | 已完成 2026-11-29 | 合计 384 / 396 / 392（82.8% / 85.3% / 84.5%）；**无显著格**，最小 q_BH = 0.2812；GSM8K TCQ-C 197 vs Q2 191 / Q4 193 |
| E-G8f | 专家敏感度探针（GPQA 32 题 / 5,933 token）：敏感 top-16 / top-64 与补丁掩码的重合度 | 已完成 | top-16 中 74.2% 已在补丁内；top-64 Jaccard 0.547 |
| E-G8-域切换 | 域切换探针（100 段 / 6,724 token）与容器逐位校验 | 已完成 | ΔNLL = −0.1106 nats/token；100 次切换与单域纯跑逐位相同；30/30（5 层 × 3 投影 × 基座/补丁） |
| E-PS | pre-SINQ → stock GGUF 量化的可迁移性：Q2 / Q4 两个预算带各配 PS-0 控制臂与 PS-1 / PS-3 实验臂，比较 PPL 与组内 p99 κ̂ | 已完成（**已关闭，负面结论**） | Q2 带 PPL +2.315（+19.4%）、Q4 带 +1.682（+15.4%），随位宽减弱但不消失；κ̂ 专家 gate −0.6% / up −0.4% / down +0.5%，shared +2.0%~+5.2% → 压尾假说不成立；PS-2A 行 RMS 条件化 fp 侧 9.78 → 5.27e6，Gate 0′ 失败 |
| E-GQ | OneComp GPTQ 在单卡 16 GB 上的可行性（32×1024 / 96 层一组 / CPU） | 未执行（**工具链阻塞**，无模型产出） | 128×2048 / 8 层一组 6h22m 完成 65 组，外推 ≈375 h；32×1024 / 96 组 `device_map="auto"` 因 meta tensor 崩溃；纯 CPU 5/324 后外推 ≈274 h |
| E-G8g | κ̂ 选择规则正向运行：ρ̂ = median(|W|)/quantile(|W|, 0.99)，张量池化，72 条存储张量决策 | 已完成 | **72/72 落入 LM 灰带**（0.213 ≤ ρ̂ < 0.275），0 条进 uniform 段；最近边界余量 0.0163 / 0.0235；与 E-G8c 冻结配方一致，规则在该模型无区分力 |

---

## 十、运行与队列状态

| 项 | 状态 | 结果 |
|---|---|---|
| 队列 e_h_queue.py（wait,nll,h5,tasks,h3d,h4） | 已结束 | 6 阶段全部 rc=0；最后完成 2026-11-09 07:05:13 |
| 队列 e_g_queue.py --chain e（G5/G6/G7 下载 → 冒烟 → 官方两档三任务矩阵） | 已结束 | 2026-11-10 13:46:57；下载 169.3 min（G5 BF16 55.79 GiB / G6 58.8 GiB / G7 30.5 GiB）；g5 eval 33.5 min、g6 152.7 min、g7 35.5 min；冒烟 5 臂 loaded=true（e_g567_smoke.json） |
| 队列 e_g_queue.py --chain f（G5/G6/G7 自建 TCQ C/D/R 构建 + 评测） | 已结束 | 2026-11-11 06:58:52；G5 构建 25.4 + 评测 118.1 min；G6 构建 51.9（含 convert 31.7）+ 评测 137.6 min；G7 构建 43.5（含 convert 20.4）+ 评测 117.5 min；首轮 G6/G7 因源分片未下全 rc=1，补齐后续跑完成 |
| 当前运行中进程 | 无（巡检 2026-11-17 02:05：E-A1h/A1i 链已结束，12/12 status=ok、无重试，a1h_chain.log 末行 00:44:57 记录 all done in 640.9 min；python／llama-server 进程均为 0，18141/18142 无监听，未重启、未终止任何进程；GPU 16 GB 口径不变） | C1.1 G2 已于 11-14 17:51 完成（27.6 min，364/364）并落盘 c1_g2_tasks.jsonl / .json / c1_g2_pairwise.json（vs G1 三项均 n.s.，p=1.0000/0.2266/0.2379）；C1.2 已于 18:44 完成（GSM8K 0.955 / HE 0.878）、C2b TCQ 同口径 KLD 已于 19:28 落盘（ALL 0.1466/0.882）；C1.3/C2/C3/C5 已完成；E-A1 五标记（`.a1a_done / .a1b_done / .a1c_done / .a1d_done / .a1_all_done`）齐全，未重跑；C4 五档已于 11-16 00:34 全部完成，summary/曲线 07:38 按 500 行重算（含 Q3_K_S 0.950、Q6_K 0.970）；Nemotron 五档 GGUF 全部就位（Q2_K 16.68 / Q3_K_S 16.70 / Q3_K_M 18.49 / Q4_K_M 22.83 / Q6_K 31.21 GiB），无下载进程；另：E-A1f 已登记（E-A1 第 8 行，计入 E-A1=9），其 iq2xxs rerun 轨迹为 0 字节，故以 ud_q2kxl 作健康参照；E-A1g 扩展臂 base2 × cwd_hint 已登记为 E-A1h（E-A1 第 10 行）；E-A1h/A1i 六臂 × 两子集 12 作业链已登记为 E-A1i（E-A1 第 11 行，计入 E-A1=11） |
| 新任务登记规则 | 生效 | 本轮之后任何新启动的长任务，必须在启动时把「产物路径 + 完成标记 + 活跃判据」写入本节，未登记运行视为巡检盲区 |
| 队列中待执行 | 无 | E-G4 质量对比仍阻塞（clover_moe 不在 llama-diffusion-cli 白名单）；D 线（D2/D2b/D3/D4/D5）搁置 |
| 增补实验（2026-11-18） | 已结束 | E-R1：构建 24.1 min + 评测 26.0 min；E-R2：三配置采集 21.7 / 7.5 / 5.8 min（CPU 16 线程、-ngl 0、同一路由导出工具，合计 35 min）；E-R2b：Nemotron 两臂 24 条；E-N1：纯分析 0 机时；E-GPTQ：未执行（工具链阻塞，见第九·B 节）；无排队任务 |

## 十一、未执行 / 待完成清单

| 编号 | 实验内容 | 状态 | 实验结果 |
|---|---|---|---|
| E-G4 质量对比 | Clover dLLM A/B 的 GSM8K200 / MATH-500 100 / HumanEval 164 | 未执行（链路阻塞） | 无数据 |
| D2 / D2b / D3 / D4 / D5 | 见第六节 | 搁置 | 本轮不执行 |

## 十二、计数

| 类别 | 已完成 | 部分完成 | 未执行 | 合计 |
|---|---|---|---|---|
| E-F | 10 | 0 | 0 | 10 |
| E-G | 6 | 0 | 1 | 7 |
| E-H | 11 | 1 | 0 | 12 |
| E-A1 | 12 | 0 | 0 | 12 |
| C1–C5 | 8 | 0 | 0 | 8 |
| E1–E21 | 18 | 3 | 0 | 21 |
| B 线 | 5 | 1 | 0 | 6 |
| D 线 | 4 | 0 | 5 | 9 |
| A 线 | 2 | 0 | 0 | 2 |
| C 路线 | 3 | 1 | 0 | 4 |
| 增补实验（R/N1/GPTQ） | 4 | 0 | 1 | 5 |
| E-G8（前瞻验证） | 6 | 0 | 1 | 7 |
| 合计 | 88 | 6 | 8 | 102 |

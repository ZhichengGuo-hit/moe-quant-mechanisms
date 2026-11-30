# E-G8 预注册（Inkling-2-Mini 前瞻验证）

建立时间：2026-11-23（Asia/Shanghai）。协议全文见同目录 `PROTOCOL.md`（v1.0，2026-11-23）。
本文件只登记**冻结项、决策与偏离**，不记录结果；结果写入 `e_g8_*.json` 与 `PROGRESS.md`。

## 1. 冻结配方（零调参；改任一项即丧失前瞻验证性质）

| 决策 | 冻结值 |
|---|---|
| 码本 | 2-bit Lloyd-Max，per-(layer, projection) 四 entry |
| group scale | `d_b = max|W| / 1.5`；四分位中点初始化；边界/质心交替 40 次或 1e-6 |
| 基座 bpw | 2.125 |
| 补丁排序 | 全局 top-k=64 路由质量 `u_{l,e}=Σ_t π_{t,e}·1{e∈TopK_8}` |
| 补丁精度 | Q4_K；单文件多补丁容器 |
| 校准 | imatrix 开，三域 128 样本，ISQ 码本 |
| 随机源 | seed 20261104（bootstrap 内置） |
| 评测 | GSM8K-200 / HumanEval-164 / GPQA-100；relaxed（1024 cap + 截断重跑）；greedy；same-process interleaving；core pinning |
| 统计 | paired McNemar + 1000 sequence-level bootstrap；报告 b/c/q/MDE |

## 2. 预注册判定（在拿到任何结果前写死）

- 主判定：TCQ-C 与社区前沿（UD-Q2 / UD-Q4_K_XL）逐任务配对；格位归入 flat / repair / conflict / pointwise。
- 路由探针：参考态 = 最高比特率 UD 档；检验“逐 token 脆弱、聚合 usage 稳定”是否在 sigmoid 路由下成立。
- 循环探针：第 3 遍 ΔNLL 增量是否显著大于第 1 遍（循环放大通道）。
- 中止线（来自协议 §0）：logit 对齐超 1e-3、UD 无法加载或 4k OOM、GSM8K-200 基线 < 0.30。

## 3. 决策与偏离（阻塞前已确定）

| 编号 | 协议原文 | 实际 | 处理 |
|---|---|---|---|
| D1 | 官方仓库 `thinking-machines-lab/Inkling-2-Mini` | 实际为 `thinkingmachines/Inkling-2-Mini`（sha `b85c3cfa…`，2026-11-21） | 采用实际仓库，记录于 preflight |
| D2 | 参考态 UD-Q6_K | 该仓库无 Q6_K；档位为 IQ1_S…Q8_K_XL | **已定（2026-11-23）**：采用 UD-Q8_K_XL，与官方 README 报告 PPL 7.653 的档位一致 |
| D3 | 路径 `/data/models/inkling2/` | 本机 Windows，`E:\CUDA11.8\model\inkling2\` | 路径映射，不影响统计 |
| D4 | 重建源 BF16/NVFP4 | 无公开 BF16 GGUF（`dspark` 仅 0.65 GB 草稿） | **已定（2026-11-23）**：反量化 UD-Q8_K_XL 作为重建源，链路可复现 |
| D5 | 工具 `tools/*`、`eval/*`、`tcq/*`、`probes/*` | 仓库内不存在这些路径 | 需映射到现有 `tcq_exp/*` 或新写，**阻塞项** |
| D6 | 参考 logits `/data/refs/inkling_unsloth_logits.json` | 不存在，本机无 Unsloth 运行时 | 改用「同 commit 42fd370、未打 TCMOE 补丁」的独立构建作为参考；阶段 0 结果：PPL 均 9.1265、log-prob 逐字节一致、max\|Δlogit\|=0 |
| D7 | relaxed regime「1024 cap + 截断重跑」未给重跑上限；未指定推理开关 | 模型为推理原生（默认 thinking effort 0.9） | **已定（2026-11-23）**：保持模型默认推理行为（不关闭）；cap 阶梯 1024 → 2048 → 4096，`finish_reason=length` 即升级重跑；提示词沿用 E17 的 SYSTEM_MATH / SYSTEM_CODE，GPQA 新写（末行只输出选项字母）；所有臂一致 |
| D8 | same-process interleaving | 贪心解码，单题输出确定 | 单臂基线按贪心确定性逐题跑（交错不改变输出）；两臂以上对比时按「双 server 常驻、每 NUMA 节点一个、按题号奇偶交替臂序」执行 |
| D9 | 参考态 UD-Q6_K 不存在（见 D2），路由探针参考态 | 已定 UD-Q8_K_XL | 阶段 5 路由/循环探针的参考态 = UD-Q8_K_XL，评测态 = UD-Q2_K_XL；文中明示 |
| D10 | 循环层范围按协议「layers 6–17」 | 元数据 `loop.start=6, loop.end=18`，源码为半开区间 `[6,18)` | 实际循环核 = 物理层 6–17（12 层），48 个 cache slot = 48 次层应用；与协议描述一致，仅记边界语义 |
| D11 | 路由探针 11,202 token 三域 eval64 | 本地三域 eval64 共 64×64×3 = 12,288 token | 全量使用并记录实际 token 数，不删文本凑数 |
| D12 | 循环探针「逐遍 ΔNLL 增量」 | route-dump 不暴露中间 logits，无法得到每遍 NLL | 改为路由空间剖面（逐遍 JS / top-8 漂移，跨 token 配对 bootstrap 1000）+ 按最大漂移遍分组报告 token ΔNLL；逐遍 logits 列为后续工作 |
| D13 | 阶段 3/4 TCQ-C 臂 | TCMOE 图断言拒绝融合 gate_up；打包器仅支持 Qwen safetensors | 曾缩小范围（2026-11-23）。**2026-11-24 用户要求按 Step A/B/C 解除阻塞，D13 作废**，改按 D14–D17 执行 |
| D14 | 基座专家张量布局 | 官方 GGUF 融合 `ffn_gate_up_exps`，TCMOE 混合 GEMM 要求 gate/up 分离 | 容器写分离的 `ffn_gate_exps` / `ffn_up_exps` / `ffn_down_exps`；数值等价（融合张量按行切半），运行时保留融合路径供原档使用（回归已过，见 `e_g8_c1.json`） |
| D15 | 补丁精度 Q4_K | `ffn_down_exps` 行宽 1152 不是 256 的整数倍，无法用 Q4_K 超块 | gate/up 仍 Q4_K（2304 = 9×256），down 用 Q4_0（1152 = 36×32）；两者均 4.5 bpw，均为容器原生支持类型 |
| D16 | 补丁域数 | 协议容器支持多域；冻结配方只给「全局 top-k=64 路由质量」一个排序 | 构建**单域 `global`**（top-64/层）；`tcmoe.default_domain=global` 使 server 默认命中该域。**实际结果**：`--domains` 沿用 Qwen 默认值，容器落了 `global,math,code` 三个**同掩码**域（张量数 1016，与协议「1020 张量」同量级）；评测只走 domain 0，三个域输出逐位相同（已验证），不影响结论，仅多占约 13.7 GB |
| D17 | 码本校准 imatrix | 冻结配方要求 imatrix 开、三域 128 样本；HF 侧 `imatrix_clean.gguf` 当前不可达 | 用本仓 `llama-imatrix` 在 Q8 参考态 + 同一三域校准文本上现场生成；若工具失败则退化为未加权 Lloyd-Max 并在结果 JSON 标注 `cb_weight=none` |
| D18 | 汇编码本的层索引 | 循环模型 `hparams.n_layer()=48` 个 cache slot，代码本按 slot 索引 | 打包时把 24 张物理层码本按 `slot→phys` 展开成 48 份写入 `tcmoe.cb`；补丁表按物理层名命名，图里按 `model.layers[ip].tcmoe` 取用 |
| D19 | 阶段 5 新增诊断探针（专家敏感度矩阵） | 协议未涵盖；需逐专家比较基座 `TCMOE_Q2NL` 与 UD-Q8 参考的专家 FFN 输出误差 | 登记为 **E-G8f**：`e1_sens.py` → `results/e1_sens_gpqa.json`（GPQA 32 题题干、5,933 token、路由加权、每专家 ≤96 token，信号 = 相对输出误差）。为取得专家 FFN 输入，在 `build-inkling2` 增加 `ffn_moe_inp` 导出与 `~<dump>.act` 侧文件；该导出**不存在于基线构建**，三臂评测所用二进制未改动，已发布数值不受影响（评测完整性不受影响） |
| D20 | ΔNLL 的参考臂与符号约定 | 阶段 5 域切换探针报告 ΔNLL = −0.1106，初版未写明基准 | 参考臂 = 同一 100 段文本、同一容器、**无补丁（domain −1）的 TCMOE 基座**；比较臂 = domain 0（global）。约定 **ΔNLL = NLL(比较臂) − NLL(参考臂)**，负值 = 改善；−0.1106 = 1.7986 − 1.9092，中位数与 p05/p95 同此符号 |
| D21 | 发布件统计列定义 | 初版 `paired_compare.py` 的 `q` 实际是 (b+c)/n，且 b/c 方向与表头相反 | 发布件改为：`q_BH` = 9 格 McNemar 精确 p 的 Benjamini-Hochberg FDR；`q_disc` = (b+c)/n（不一致率）；`b` = 前者错/后者对，`c` = 前者对/后者错。已重跑并重新生成 `e_g8_pairwise.json` |



## 4. 明确不做

- 不跑 AIME / RULER / BFCL（协议 §4 的最小设计）。
- 不改配方任何参数；构建配置 `git diff` 必须为空（协议 §10.4）。

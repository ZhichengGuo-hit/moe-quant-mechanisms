# 代码补丁说明

基线：`llama.cpp` commit `42fd370`（PR #32704 头，含 #32694 与循环遍 NVFP4 scale 修复）。

## 应用顺序

```bash
git clone https://github.com/ggml-org/llama.cpp
cd llama.cpp && git checkout 42fd370
git apply --3way 00_tcmoe_full.patch
```

`00_tcmoe_full.patch`（35 文件，178 KB）已包含 TCMOE 容器/算子/服务端/图改动与全部 E-G8 改动，
应用后工作树即本实验所用源码。

`01_e_g8_incremental.patch`（4 文件，12 KB）是 E-G8 期间的增量，仅用于审阅：
- `examples/eval-callback/route-dump.cpp`：`--tcmoe-domains` 逐文本切换域并记录时间戳。
- `src/models/inkling2.cpp`：融合 `ffn_gate_up_exps` 改为可选；新增分离 `ffn_gate_exps`/`ffn_up_exps`；
  图中按分离张量走 `build_moe_ffn` 并传 `llm_graph_moe_tcmoe`（取自 `model.layers[ip].tcmoe`）。
- `tools/server/server-slot-sched.{cpp,h}`：域选择随调度传递。

## 其他 E-G8 改动（落在 00 内，因这些文件在 TCMOE 补丁应用时一并解决冲突）

- `src/llama-model.cpp`：`tcmoe.cb` 的读取与码本挂载移到「无补丁早退」之前——码本属于基座容器。
- `src/llama-graph.cpp` / `src/llama-context.cpp`：新增 `ffn_moe_inp` 节点导出（E-G8f 敏感度探针用），
  通过环境变量与 `~<dump>.act` 侧文件写出专家 FFN 输入。**该导出仅存在于本实验的 `build-inkling2`**，
  三臂评测所用二进制未含此路径改动之外的差异，评测数值不受影响（见 PREREG D19）。

## 构建

```powershell
cmake -B build-inkling2 -G "Visual Studio 17 2022" -A x64 `
  -DGGML_CUDA=OFF -DGGML_NATIVE=OFF -DLLAMA_CURL=OFF
cmake --build build-inkling2 --config Release -j
```

产物：`llama-cli`、`llama-server`、`llama-quantize`、`llama-route-dump`、`llama-tcmoe-verify`、`llama-perplexity`。

## 打包器

`../tcmoe-packer/` 为独立 Python 工具（不属 llama.cpp 仓库）：
`pack_tcmoe.py` + `archs/inkling2.py`（24 物理层、`[6,18)`×3 遍 = 48 slot、128 专家 top-8、
融合 gate_up 拆分、NVFP4/BF16/F32/Q8_0 反量化、Lloyd-Max 码本、top-64 补丁）。

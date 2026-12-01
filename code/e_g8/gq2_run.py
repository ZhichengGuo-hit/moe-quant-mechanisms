"""E-GQ2: OneComp GPTQ(wbits=3, groupsize=128) on Qwen3.6-35B-A3B.

与 GQ-1 同口径：alpaca 本地语料，32x1024, concat_chunk_align,
batch_size=4, num_layers_per_group=96, device_map=auto。
"""
import os
import json
import time

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

from onecomp import ModelConfig, Runner, GPTQ, CalibrationConfig, setup_logger  # noqa: E402

setup_logger()

SRC = r"E:\CUDA11.8\model\Qwen3.6-35B-A3B"
BASE = r"E:\CUDA11.8\train\ps_exp\gptq_baseline"
OUT = os.path.join(BASE, "qwen36-gptq3")

mc = ModelConfig(model_id=SRC, dtype="float16", device="auto")
cal = CalibrationConfig(
    calibration_dataset=os.path.join(BASE, "calib_alpaca.jsonl"),
    max_length=1024,
    num_calibration_samples=32,
    strategy="concat_chunk_align",
    max_documents=6000,
    batch_size=4,
    num_layers_per_group=96,
)
q = GPTQ(wbits=3, groupsize=128)
runner = Runner(
    model_config=mc,
    quantizer=q,
    calibration_config=cal,
    qep=False,
    moe_quant_experts=True,
)

t0 = time.time()
runner.run()
runner.save_quantized_model(OUT)
elapsed = time.time() - t0
json.dump(
    {"elapsed_s": round(elapsed, 1), "out": OUT, "wbits": 3, "groupsize": 128,
     "calib": "alpaca 46437 docs, 32x1024, concat_chunk_align", "device_map": "auto"},
    open(os.path.join(BASE, "gq2_run.json"), "w", encoding="utf-8"),
    indent=1,
)
print("DONE", round(elapsed, 1))

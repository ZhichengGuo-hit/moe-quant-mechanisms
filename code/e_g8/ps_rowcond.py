#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""PS-2A: per-row RMS conditioning (row-only, not function-preserving). Gate 0' checks fp-model PPL."""
import argparse
import json
import os
import time

import torch
from transformers import AutoModelForImageTextToText, AutoTokenizer


def ppl(model, ids):
    with torch.no_grad():
        out = model(input_ids=ids)
    lg = out.logits.float()[:, :-1, :]
    tgt = ids[:, 1:]
    nll = torch.nn.functional.cross_entropy(lg.reshape(-1, lg.shape[-1]), tgt.reshape(-1))
    return float(torch.exp(nll))


@torch.no_grad()
def row_norm(w):
    t = w.float().pow(2).mean(dim=1).sqrt().clamp_min(1e-8)
    w.div_(t.to(w.dtype).unsqueeze(1))


@torch.no_grad()
def cond_layer(layer):
    mlp = layer.mlp
    exp = mlp.experts
    gu, dn = exp.gate_up_proj, exp.down_proj
    for e in range(gu.shape[0]):
        row_norm(gu[e])
        row_norm(dn[e])
    sh = mlp.shared_expert
    for m in (sh.gate_proj.weight, sh.up_proj.weight, sh.down_proj.weight):
        row_norm(m)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=r"E:\CUDA11.8\model\Qwen3.6-35B-A3B")
    ap.add_argument("--out", default=r"E:\CUDA11.8\train\ps_exp\qwen36_rowcond")
    ap.add_argument("--text", default=r"E:\CUDA11.8\train\inkling2\smoke.txt")
    ap.add_argument("--max-len", type=int, default=512)
    ap.add_argument("--save", action="store_true")
    ap.add_argument("--result", default=r"E:\CUDA11.8\train\ps_exp\results\ps2a_gate0.json")
    args = ap.parse_args()

    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForImageTextToText.from_pretrained(
        args.model, dtype=torch.bfloat16, device_map={"": "cpu"}, low_cpu_mem_usage=True)
    model.eval()
    layers = model.model.language_model.layers
    print("loaded %d layers %.1fs" % (len(layers), time.time() - t0), flush=True)

    text = open(args.text, encoding="utf-8", errors="ignore").read()
    ids = tok(text, return_tensors="pt", truncation=True, max_length=args.max_len).input_ids
    b = ppl(model, ids)
    print("baseline PPL %.4f (n=%d)" % (b, ids.shape[1]), flush=True)

    for i, L in enumerate(layers):
        cond_layer(L)
        if (i + 1) % 10 == 0:
            print("cond %d" % (i + 1), flush=True)
    c = ppl(model, ids)
    res = {
        "baseline_ppl": b, "cond_ppl": c, "delta": c - b, "n_tokens": int(ids.shape[1]),
        "gate0_threshold": 0.5, "gate0_pass": bool((c - b) <= 0.5),
        "elapsed_s": round(time.time() - t0, 1),
    }
    print(json.dumps(res), flush=True)
    os.makedirs(os.path.dirname(args.result), exist_ok=True)
    with open(args.result, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)

    if args.save and res["gate0_pass"]:
        print("saving to", args.out, flush=True)
        model.save_pretrained(args.out)
        tok.save_pretrained(args.out)
        print("saved %.1fs" % (time.time() - t0), flush=True)


if __name__ == "__main__":
    main()

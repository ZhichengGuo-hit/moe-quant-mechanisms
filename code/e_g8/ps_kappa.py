#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""E-PS kappa probe (D-PS9): median-to-quantile ratio, within-group p99, before/after pre-SINQ."""
import json
import os
import sys

import torch
from safetensors import safe_open

ORIG = r"E:\CUDA11.8\model\Qwen3.6-35B-A3B"
NEW = r"E:\CUDA11.8\train\ps_exp\qwen36_presinq"
OUT = r"E:\CUDA11.8\train\ps_exp\results\e_ps_kappa.json"
GROUP = 64
P = 0.99
N_LAYER = 40


def index(d):
    with open(os.path.join(d, "model.safetensors.index.json"), encoding="utf-8") as f:
        return json.load(f)["weight_map"]


def load(d, wm, name):
    with safe_open(os.path.join(d, wm[name]), "pt") as f:
        return f.get_tensor(name).float()


def kappa_groups(w, group=GROUP, p=P):
    a = w.reshape(-1, group).abs()
    med = a.median(dim=1).values
    q = torch.quantile(a, p, dim=1)
    ok = q > 0
    if not bool(ok.any()):
        return None
    r = med[ok] / q[ok]
    return {
        "mean": float(r.mean()), "p05": float(r.quantile(0.05)), "p50": float(r.median()),
        "p95": float(r.quantile(0.95)), "n": int(r.numel()),
        "a_mean": float(a[ok].max(dim=1).values.mean()),
    }


def main():
    wo, wn = index(ORIG), index(NEW)
    rows = []
    for l in range(N_LAYER):
        names = {
            "gate_exps": f"model.language_model.layers.{l}.mlp.experts.gate_up_proj",
            "down_exps": f"model.language_model.layers.{l}.mlp.experts.down_proj",
            "gate_shexp": f"model.language_model.layers.{l}.mlp.shared_expert.gate_proj.weight",
            "up_shexp": f"model.language_model.layers.{l}.mlp.shared_expert.up_proj.weight",
            "down_shexp": f"model.language_model.layers.{l}.mlp.shared_expert.down_proj.weight",
        }
        for proj, nm in names.items():
            if nm not in wo:
                print("missing", nm, flush=True)
                continue
            x = load(ORIG, wo, nm)
            y = load(NEW, wn, nm)
            if proj == "gate_exps":
                i = x.shape[1] // 2
                parts = [("gate", x[:, :i], y[:, :i]), ("up", x[:, i:], y[:, i:])]
            else:
                parts = [(proj, x, y)]
            for pn, xa, ya in parts:
                kb, ka = kappa_groups(xa), kappa_groups(ya)
                rows.append({"layer": l, "proj": pn, "before": kb, "after": ka})
            del x, y
        print("layer", l, flush=True)

    by = {}
    for r in rows:
        if not r["before"] or not r["after"]:
            continue
        d = by.setdefault(r["proj"], {"before": [], "after": [], "a_before": [], "a_after": []})
        d["before"].append(r["before"]["mean"])
        d["after"].append(r["after"]["mean"])
        d["a_before"].append(r["before"]["a_mean"])
        d["a_after"].append(r["after"]["a_mean"])
    summary = {}
    for k, v in by.items():
        bt, af = torch.tensor(v["before"]), torch.tensor(v["after"])
        summary[k] = {
            "kappa_before_mean": float(bt.mean()), "kappa_after_mean": float(af.mean()),
            "delta": float((af - bt).mean()),
            "kappa_before_p05_p50_p95": [float(bt.quantile(0.05)), float(bt.median()), float(bt.quantile(0.95))],
            "kappa_after_p05_p50_p95": [float(af.quantile(0.05)), float(af.median()), float(af.quantile(0.95))],
            "a_before_mean": float(torch.tensor(v["a_before"]).mean()),
            "a_after_mean": float(torch.tensor(v["a_after"]).mean()),
            "n_layer": len(v["before"]),
        }
    out = {"p": P, "group": GROUP, "estimator": "median(|W|)/p99(|W|) within 64-value groups",
           "summary": summary, "rows": rows}
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print(json.dumps(summary, ensure_ascii=False, indent=1), flush=True)
    print("saved", OUT)


if __name__ == "__main__":
    main()

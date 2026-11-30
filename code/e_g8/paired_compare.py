#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""E-G8 stage 4: paired comparison (McNemar exact + paired bootstrap + MDE).

Inputs are the resumable per-arm task files written by run_battery.py:
  results/e_g8_tasks_<arm>_<task>.jsonl
Only task ids present in both arms are paired. Bootstrap seed is 20261104 (D-frozen).

Usage:
  python paired_compare.py --arms q2,q4 --tasks gsm8k,humaneval,gpqa
"""
import argparse
import json
import math
import os
import random
import time

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
N_BOOT = 1000
SEED = 20261104
Z = 1.959964 + 0.841621  # 95% two-sided + 80% power


def load_arm_task(arm, task):
    path = os.path.join(RES, f"e_g8_tasks_{arm}_{task}.jsonl")
    if not os.path.exists(path):
        return {}
    latest = {}
    for line in open(path, encoding="utf-8"):
        if not line.strip():
            continue
        r = json.loads(line)
        latest[r["task_id"]] = bool(r["passed"])
    return latest


def mcnemar_exact(b, c):
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2.0 * sum(math.comb(n, i) * 0.5 ** n for i in range(k + 1)))


def boot_ci(diffs, n=N_BOOT, seed=SEED):
    rng = random.Random(seed)
    m = len(diffs)
    vals = []
    for _ in range(n):
        acc = 0
        for _ in range(m):
            acc += diffs[rng.randrange(m)]
        vals.append(acc / m)
    vals.sort()
    return 100.0 * vals[int(0.05 * n)], 100.0 * vals[int(0.95 * n) - 1]


def compare(arm_a, arm_b, task):
    a = load_arm_task(arm_a, task)
    b = load_arm_task(arm_b, task)
    ids = sorted(set(a) & set(b))
    if not ids:
        return None
    n = len(ids)
    acc_a = sum(a[i] for i in ids) / n
    acc_b = sum(b[i] for i in ids) / n
    b_only = sum(1 for i in ids if not a[i] and b[i])   # b: A wrong, B right
    c_only = sum(1 for i in ids if a[i] and not b[i])   # c: A right, B wrong
    q = (b_only + c_only) / n
    diffs = [int(b[i]) - int(a[i]) for i in ids]
    lo, hi = boot_ci(diffs)
    mde = Z * math.sqrt(q / n) * 100 if q > 0 else None
    return {
        "pair": f"{arm_a} vs {arm_b}", "task": task, "n": n,
        "acc_a": round(acc_a, 4), "acc_b": round(acc_b, 4),
        "diff_pt": round(100 * (acc_b - acc_a), 2),
        "ci90_pt": [round(lo, 2), round(hi, 2)],
        "b": b_only, "c": c_only, "q_disc": round(q, 4),
        "mcnemar_p": round(mcnemar_exact(b_only, c_only), 6),
        "mde_pt_80pct": round(mde, 2) if mde else None,
        "agreement_frac": round((n - b_only - c_only) / n, 4),
        "grid": grid(dict(a=a, b=b), ids, arm_a, arm_b),
    }


def grid(recs, ids, arm_a, arm_b):
    """flat / repair / conflict / pointwise classification cell."""
    both = sum(1 for i in ids if recs["a"][i] and recs["b"][i])
    only_a = sum(1 for i in ids if recs["a"][i] and not recs["b"][i])
    only_b = sum(1 for i in ids if recs["b"][i] and not recs["a"][i])
    neither = sum(1 for i in ids if not recs["a"][i] and not recs["b"][i])
    if only_a == 0 and only_b == 0:
        cell = "flat"
    elif only_a > 0 and only_b == 0:
        cell = "repair" if arm_b == "tcqc" else "pointwise"
    elif only_b > 0 and only_a == 0:
        cell = "repair" if arm_a == "tcqc" else "pointwise"
    else:
        cell = "conflict"
    return {"both_pass": both, "only_a": only_a, "only_b": only_b, "neither": neither, "cell": cell}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", default="q2,q4")
    ap.add_argument("--tasks", default="gsm8k,humaneval,gpqa")
    ap.add_argument("--out", default=os.path.join(HERE, "e_g8_pairwise.json"))
    args = ap.parse_args()
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]
    comps = []
    for i in range(len(arms)):
        for j in range(i + 1, len(arms)):
            for task in tasks:
                c = compare(arms[i], arms[j], task)
                if c:
                    comps.append(c)
    # BH-FDR over the whole comparison family (publishable q_BH)
    m = len(comps)
    order = sorted(range(m), key=lambda i: comps[i]["mcnemar_p"])
    qbh = [1.0] * m
    prev = 1.0
    for rank in range(m - 1, -1, -1):
        i = order[rank]
        prev = min(prev, comps[i]["mcnemar_p"] * m / (rank + 1))
        qbh[i] = prev
    for i, c in enumerate(comps):
        c["q_BH"] = round(min(1.0, qbh[i]), 4)

    out = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "experiment": "E-G8", "stage": 4,
        "bootstrap": {"n": N_BOOT, "seed": SEED, "unit": "question", "ci": "90%"},
        "statistics": {
            "q_BH": "Benjamini-Hochberg FDR over all %d cells (mcnemar_p family)" % m,
            "q_disc": "(b + c) / n, discordance rate",
            "b": "A wrong, B right", "c": "A right, B wrong",
        },
        "comparisons": comps,
    }
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    for c in comps:
        print(f"{c['pair']:16s} {c['task']:9s} n={c['n']:4d} "
              f"diff={c['diff_pt']:+6.2f}pt CI90=[{c['ci90_pt'][0]:+6.2f},{c['ci90_pt'][1]:+6.2f}] "
              f"b/c={c['b']}/{c['c']} p={c['mcnemar_p']:.4g} q_BH={c['q_BH']:.4f} "
              f"q_disc={c['q_disc']:.4f} MDE={c['mde_pt_80pct']} cell={c['grid']['cell']}")
    print("saved", args.out)


if __name__ == "__main__":
    main()

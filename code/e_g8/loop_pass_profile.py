#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""E-G8 stage 5.2: loop-pass error profile.

Reuses the route dumps produced by route_drift.py (same texts, same two arms).
The looped model applies physical layers 6..17 three times; route-dump records the
cache slot index (0..47), so pass membership is exact:
  pass1 = slots 6..17, pass2 = 24..35, pass3 = 36..47 (prelude 0..5, postlude 18..23).

Deviation D12: the protocol asks for per-pass dNLL increments, which need intermediate
logits (logit lens) that route-dump does not expose. This probe reports the routing-space
analog (per-pass JS / top-8 drift, paired across tokens with 1000-sample bootstrap) plus
token-level dNLL grouped by which pass drifts most. Per-pass logits remain a follow-up.
"""
import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from route_drift import (merge_dumps, parse_tool_dump, parse_moe_dump,  # noqa: E402
                         topk_sets, jaccard, js_div, bootstrap_ci)

PASSES = {
    "prelude": list(range(0, 6)),
    "pass1": list(range(6, 18)),
    "postlude": list(range(18, 24)),
    "pass2": list(range(24, 36)),
    "pass3": list(range(36, 48)),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workdir", default=os.path.join(HERE, "work_route"))
    ap.add_argument("--out", default=os.path.join(HERE, "e_g8_loop.json"))
    args = ap.parse_args()

    ref = merge_dumps(parse_tool_dump(os.path.join(args.workdir, "ref.bin.tool")),
                      parse_moe_dump(os.path.join(args.workdir, "ref.bin")))
    quant = merge_dumps(parse_tool_dump(os.path.join(args.workdir, "quant.bin.tool")),
                        parse_moe_dump(os.path.join(args.workdir, "quant.bin")))
    slots = sorted(ref[0]["layers"].keys())

    per_token_pass = {p: [] for p in PASSES if p.startswith("pass")}
    per_token_dnll = []
    slot_stats = {il: {"js": [], "exact": [], "jac": []} for il in slots}

    for a, b in zip(ref, quant):
        if not np.array_equal(a["tokens"], b["tokens"]):
            raise SystemExit("token mismatch between arms")
        n = len(a["tokens"])
        js_rows = np.zeros((n, len(slots)))
        for j, il in enumerate(slots):
            pa, pb = a["layers"][il], b["layers"][il]
            sa, sb = topk_sets(pa), topk_sets(pb)
            slot_stats[il]["exact"].extend([x == y for x, y in zip(sa, sb)])
            slot_stats[il]["jac"].extend([jaccard(x, y) for x, y in zip(sa, sb)])
            for i in range(n):
                d = js_div(pa[i], pb[i])
                js_rows[i, j] = d
            slot_stats[il]["js"].extend(js_rows[:, j].tolist())
        for p, ids in PASSES.items():
            if p.startswith("pass"):
                cols = [slots.index(i) for i in ids if i in slots]
                per_token_pass[p].extend(js_rows[:, cols].mean(axis=1).tolist())
        dnll = (b["nll"] - a["nll"]).astype(np.float64)
        dnll[-1] = 0.0
        per_token_dnll.extend(dnll.tolist())

    slot_out = {str(il): {"exact_top8": round(float(np.mean(v["exact"])), 6),
                          "jaccard": round(float(np.mean(v["jac"])), 6),
                          "js_mean": round(float(np.mean(v["js"])), 6)}
                for il, v in slot_stats.items()}
    pass_out = {}
    for p, ids in PASSES.items():
        vals = [slot_out[str(i)] for i in ids if str(i) in slot_out]
        pass_out[p] = {"slots": ids,
                       "exact_top8": round(float(np.mean([v["exact_top8"] for v in vals])), 6),
                       "jaccard": round(float(np.mean([v["jaccard"] for v in vals])), 6),
                       "js_mean": round(float(np.mean([v["js_mean"] for v in vals])), 6)}

    dnll = np.asarray(per_token_dnll)
    diffs = {}
    if per_token_pass["pass1"]:
        p1 = np.asarray(per_token_pass["pass1"])
        p2 = np.asarray(per_token_pass["pass2"])
        p3 = np.asarray(per_token_pass["pass3"])
        diffs = {
            "pass2_minus_pass1_js": {"mean": round(float((p2 - p1).mean()), 8),
                                     "ci95": bootstrap_ci(p2 - p1)},
            "pass3_minus_pass1_js": {"mean": round(float((p3 - p1).mean()), 8),
                                     "ci95": bootstrap_ci(p3 - p1)},
            "pass3_minus_pass2_js": {"mean": round(float((p3 - p2).mean()), 8),
                                     "ci95": bootstrap_ci(p3 - p2)},
        }
        # dNLL grouped by which pass drifts most for that token
        stack = np.stack([p1, p2, p3], axis=1)
        argmax = stack.argmax(axis=1)
        by_pass = {}
        for k, name in enumerate(("pass1", "pass2", "pass3")):
            m = argmax == k
            if m.any():
                by_pass[name] = {"n_tokens": int(m.sum()),
                                 "dnll_mean": round(float(dnll[m].mean()), 6),
                                 "dnll_ci95": bootstrap_ci(dnll[m])}
        diffs["dnll_by_max_drift_pass"] = by_pass
        # above-median pass-3 drift vs the rest
        med = float(np.median(p3)) if p3.size else None
        if med is not None:
            hi = p3 > med
            diffs["pass3_above_median"] = {
                "threshold": round(med, 8), "n_tokens": int(hi.sum()),
                "dnll_mean": round(float(dnll[hi].mean()), 6) if hi.any() else None,
                "dnll_ci95": bootstrap_ci(dnll[hi]) if hi.any() else None,
                "dnll_mean_rest": round(float(dnll[~hi].mean()), 6) if (~hi).any() else None,
            }

    out = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "experiment": "E-G8",
        "stage": "5.2 loop pass profile",
        "n_tokens": int(len(dnll)),
        "n_slots": len(slots),
        "by_pass": pass_out,
        "by_slot": slot_out,
        "pass_deltas": diffs,
        "dnll_mean_all": round(float(dnll.mean()), 6),
        "deviation": "D12: per-pass dNLL needs intermediate logits; routing-space analog reported instead",
    }
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(json.dumps({k: out[k] for k in ("n_tokens", "by_pass", "pass_deltas")}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()

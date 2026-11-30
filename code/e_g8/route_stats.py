#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""E-G8 stage 3 helper: routing-quality ranking for the expert patches.

Frozen recipe (PREREG section 1): the patch order is the global top-k=64 routing
quality u_{l,e} = sum_t pi_{t,e} * 1{e in TopK_8}, measured on the reference tier
(UD-Q8_K_XL). The reference is run over the three-domain calibration texts, the
router probabilities are dumped per cache slot, and the 48 slots are folded back
onto the 24 physical layers (the loop applies layers 6..17 three times).

Output JSON (consumed by pack_tcmoe.py --arch inkling2 --routing-stats):
  {"u": {"<physical layer>": [128 floats]}, "meta": {...}}

Usage:
  python route_stats.py --ref ...UD-Q8_K_XL.gguf --threads 4
"""
import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import route_drift as RD  # noqa: E402

N_PHYS = 24
N_EXPERT = 128
LOOP_START, LOOP_END, LOOP_PASSES = 6, 18, 3
TOPK = 8


def slot_phys(slot):
    if slot < N_PHYS:
        return slot
    return LOOP_START + (slot - N_PHYS) % (LOOP_END - LOOP_START)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", required=True, help="reference tier GGUF (UD-Q8_K_XL)")
    ap.add_argument("--workdir", default=os.path.join(HERE, "work_route_q8"))
    ap.add_argument("--out", default=os.path.join(HERE, "e_g8_routing_stats.json"))
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--ctx", type=int, default=4096)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--limit-per-domain", type=int, default=0)
    args = ap.parse_args()

    os.makedirs(args.workdir, exist_ok=True)
    texts = os.path.join(args.workdir, "texts.txt")
    doms = RD.build_texts(texts, args.limit_per_domain)
    print(f"[stats] {len(doms)} texts: " + ", ".join(
        f"{d}={doms.count(d)}" for d in ("math", "code", "general")), flush=True)

    dump = os.path.join(args.workdir, "ref.bin")
    RD.run_dump(args.ref, texts, dump, "ref", threads=args.threads, ctx=args.ctx, batch=args.batch)

    t0 = time.time()
    recs = RD.parse_moe_dump(dump)
    u = np.zeros((N_PHYS, N_EXPERT), dtype=np.float64)
    n_tok = 0
    for r in recs:
        n_tok += len(r["tokens"])
        for slot, probs in r["layers"].items():
            if probs.shape[1] != N_EXPERT:
                raise SystemExit(f"slot {slot}: {probs.shape[1]} experts, expected {N_EXPERT}")
            top = np.argpartition(-probs, kth=TOPK - 1, axis=1)[:, :TOPK]
            sel = np.zeros_like(probs)
            sel[np.arange(probs.shape[0])[:, None], top] = 1.0
            u[slot_phys(int(slot))] += (probs * sel).sum(axis=0)

    out = {
        "u": {str(l): u[l].tolist() for l in range(N_PHYS)},
        "meta": {
            "reference": args.ref,
            "texts": len(doms),
            "tokens": int(n_tok),
            "topk_membership": TOPK,
            "slots": sorted({int(s) for r in recs for s in r["layers"].keys()}),
            "slot_to_phys": [slot_phys(s) for s in range(N_PHYS + (LOOP_END - LOOP_START) * (LOOP_PASSES - 1))],
            "note": "u_{l,e} = sum_t pi_{t,e} * 1{e in TopK_8}; slots folded onto physical layers",
        },
    }
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print(f"[stats] wrote {args.out}: {n_tok} tokens, {time.time()-t0:.0f}s "
          f"({os.path.getsize(dump)/2**20:.0f} MiB dump)", flush=True)


if __name__ == "__main__":
    main()

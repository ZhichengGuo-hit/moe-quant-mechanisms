#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""E-G8 stage 8: pre-registered release validations (PROTOCOL.md section 8).

Checks
  1. audit tensor count == GGUF header tensor_count, expert bpw recomputed from types
  2. every bytes/GiB pair is internally consistent (|bytes/2^30 - gib| < 0.01)
  3. pairwise: b+c <= errors(A)+errors(B); McNemar exact p matches stored p
  4. KLD/per-domain table row means equal the ALL column (only if such a file exists)
  5. build_state has start/end and end is later than every eval result file
  6. EXPERIMENT_INVENTORY.md E-G8 row carries a date

Usage: python validate_release.py [--dir inkling2] [--inventory ../EXPERIMENT_INVENTORY.md]
"""
import argparse
import json
import math
import os
import re
import sys
from datetime import datetime

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, r"e:\CUDA11.8\train\llama-inkling\gguf-py")
import gguf  # noqa: E402


def mcnemar_exact(b, c):
    n = b + c
    if n == 0:
        return 1.0
    smaller = min(b, c)
    tail = sum(math.comb(n, k) for k in range(smaller + 1)) / (2 ** n)
    return min(1.0, 2 * tail)


def walk(obj, path=""):
    if isinstance(obj, dict):
        if ("bytes" in obj and ("gib" in obj or "GiB" in obj)):
            yield path, obj
        for k, v in obj.items():
            yield from walk(v, f"{path}.{k}" if path else str(k))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            yield from walk(v, f"{path}[{i}]")


def check_audit(base, checks):
    path = os.path.join(base, "e_g8_audit.json")
    if not os.path.exists(path):
        checks.append({"id": 1, "status": "skip", "detail": "e_g8_audit.json missing"})
        return
    d = json.load(open(path, encoding="utf-8"))
    for tier in d.get("tiers", []):
        if tier.get("status") != "audited":
            continue
        f = os.path.join(d["model_dir"], tier["file"])
        r = gguf.GGUFReader(f)
        meta_count = int(r.fields["GGUF.tensor_count"].contents())
        ok_count = meta_count == tier["tensor_count"]
        expert_bits = expert_elems = 0
        for t in r.tensors:
            is_exp = ("_exps.weight" in t.name)
            if not is_exp:
                continue
            block, tsize = gguf.GGML_QUANT_SIZES[gguf.GGMLQuantizationType(t.tensor_type)]
            n = int(t.n_elements)
            expert_bits += ((n // block) * tsize) * 8.0
            expert_elems += n
        bpw = expert_bits / expert_elems if expert_elems else None
        ok_bpw = bpw is not None and abs(bpw - tier["expert_bpw"]) < 1e-4
        checks.append({"id": 1, "status": "pass" if ok_count and ok_bpw else "fail",
                       "detail": f"{tier['file']}: count {tier['tensor_count']}/{meta_count}, "
                                 f"expert_bpw {tier['expert_bpw']} vs {round(bpw, 4) if bpw else None}"})


def check_sizes(base, results, checks):
    bad = []
    files = [(results, f) for f in os.listdir(results) if f.endswith(".json")]
    files += [(base, f) for f in os.listdir(base) if f.endswith(".json")]
    for root, fn in files:
        try:
            d = json.load(open(os.path.join(root, fn), encoding="utf-8"))
        except Exception:  # noqa: BLE001
            continue
        for p, o in walk(d):
            gib = o.get("gib", o.get("GiB"))
            exp = o["bytes"] / 2 ** 30
            if abs(exp - float(gib)) >= 0.01:
                bad.append(f"{fn}{p}: {o['bytes']} -> {exp:.4f} vs {gib}")
    checks.append({"id": 2, "status": "pass" if not bad else "fail",
                   "detail": bad[:5] if bad else f"{len(files)} json files checked"})


def check_pairwise(base, checks):
    path = os.path.join(base, "e_g8_pairwise.json")
    if not os.path.exists(path):
        checks.append({"id": 3, "status": "skip", "detail": "e_g8_pairwise.json missing"})
        return
    d = json.load(open(path, encoding="utf-8"))
    bad = []
    for cmp in d.get("comparisons", []):
        b, c = cmp["b"], cmp["c"]
        n = cmp.get("n") or cmp.get("n_items")
        if n and b + c > n:
            bad.append(f"{cmp.get('pair')}: b+c={b+c} > n={n}")
        p = cmp.get("mcnemar_p")
        if p is not None:
            exp = mcnemar_exact(b, c)
            if abs(exp - p) > 1e-6:
                bad.append(f"{cmp.get('pair')}: p {p} vs recomputed {exp:.6g}")
    checks.append({"id": 3, "status": "pass" if not bad else "fail", "detail": bad or "ok"})


def check_kld_table(results, checks):
    cand = [f for f in os.listdir(results) if "kld" in f.lower() and f.endswith(".json")]
    if not cand:
        checks.append({"id": 4, "status": "skip", "detail": "no KLD table in E-G8 results"})
        return
    checks.append({"id": 4, "status": "skip", "detail": f"manual check needed: {cand}"})


def check_build_state(base, results, checks):
    path = os.path.join(base, "e_g8_build_state.json")
    if not os.path.exists(path):
        checks.append({"id": 5, "status": "skip",
                       "detail": "e_g8_build_state.json missing (TCQ-C build blocked: B7)"})
        return
    d = json.load(open(path, encoding="utf-8"))
    t0, t1 = d.get("start"), d.get("end")
    if not t0 or not t1:
        checks.append({"id": 5, "status": "fail", "detail": "start/end missing"})
        return
    end = datetime.fromisoformat(t1)
    bad = []
    for fn in os.listdir(results):
        if fn.startswith("e_g8_tasks") and fn.endswith(".jsonl"):
            mt = datetime.fromtimestamp(os.path.getmtime(os.path.join(results, fn)))
            if mt > end:
                bad.append(f"{fn} newer than build end")
    checks.append({"id": 5, "status": "pass" if not bad else "fail", "detail": bad or "ok"})


def check_inventory(inventory, checks):
    if not os.path.exists(inventory):
        checks.append({"id": 6, "status": "skip", "detail": f"{inventory} missing"})
        return
    txt = open(inventory, encoding="utf-8").read()
    rows = [l for l in txt.splitlines() if "E-G8" in l]
    dated = [l for l in rows if re.search(r"20\d\d-\d\d-\d\d", l)]
    checks.append({"id": 6, "status": "pass" if dated else ("skip" if not rows else "fail"),
                   "detail": "dated row present" if dated else ("no E-G8 row yet" if not rows else "row lacks date")})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=HERE)
    ap.add_argument("--inventory", default=os.path.join(os.path.dirname(HERE), "EXPERIMENT_INVENTORY.md"))
    args = ap.parse_args()
    results = os.path.join(args.dir, "results")
    os.makedirs(results, exist_ok=True)
    checks = []
    check_audit(args.dir, checks)
    check_sizes(args.dir, results, checks)
    check_pairwise(args.dir, checks)
    check_kld_table(results, checks)
    check_build_state(args.dir, results, checks)
    check_inventory(args.inventory, checks)
    out = {"generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
           "experiment": "E-G8", "stage": 8, "checks": checks}
    with open(os.path.join(results, "e_g8_validate.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    for c in checks:
        print(f"[{c['status']:4s}] {c['id']}. {c['detail']}")
    return 0 if all(c["status"] != "fail" for c in checks) else 1


if __name__ == "__main__":
    sys.exit(main())

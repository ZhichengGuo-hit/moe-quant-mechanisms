#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""E-G8 stage 5.1: routing drift under a sigmoid router (ref = UD-Q8_K_XL, quant = UD-Q2_K_XL).

Protocol section 7.1 adaptation:
  - llama-route-dump dumps ffn_moe_probs for every cache slot (0..47 for the looped model,
    so the horizontal axis is the layer application index, not the physical layer index);
  - top-8 exact-set match, Jaccard, JS divergence per slot;
  - above-median-JS tokens' dNLL with 1000-sample bootstrap CI; Spearman rho(JS, |dNLL|).

Deviation D11: protocol asked 11,202 tokens over three eval64 domains; the local sets hold
64 texts x 64 tokens x 3 domains = 12,288 tokens. All are used and the actual count is recorded.

Usage:
  python route_drift.py --ref ...Q8... --quant ...Q2...            # builds texts + dumps + analysis
  python route_drift.py --analyze-only --workdir work_route
"""
import argparse
import json
import os
import struct
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
BIN = r"E:\CUDA11.8\train\llama-inkling\build-inkling\bin\Release"
DATA = r"e:\CUDA11.8\train\tcq_exp\data"
VC = r"C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Tools\MSVC\14.44.35207\bin\Hostx64\x64"
SEP = "%%__TEXT_BOUNDARY__%%"
DOMAINS = ("math", "code", "general")
MAGIC = 0x52544431


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def build_texts(path, limit_per_domain=0):
    texts = []
    for dom in DOMAINS:
        rows = [json.loads(l) for l in open(os.path.join(DATA, f"{dom}_eval64.jsonl"), encoding="utf-8") if l.strip()]
        if limit_per_domain:
            rows = rows[:limit_per_domain]
        texts.extend((dom, r["text"]) for r in rows)
    with open(path, "w", encoding="utf-8") as f:
        f.write(f"\n{SEP}\n".join(t for _, t in texts))
    return [d for d, _ in texts]


def run_dump(model, texts, out, tag, threads=16, ctx=4096, batch=512):
    if os.path.exists(out) and os.path.getsize(out) > 0:
        log(f"{tag}: dump exists, skip")
        return
    env = dict(os.environ)
    env["PATH"] = VC + ";" + env.get("PATH", "")
    # route probabilities are written by llama_context::moe_dump_flush when LLAMA_MOE_DUMP is set
    env["LLAMA_MOE_DUMP"] = out
    cmd = [os.path.join(BIN, "llama-route-dump.exe"), "-m", model, "-c", str(ctx),
           "-b", str(batch), "-ngl", "0", "-t", str(threads),
           "--texts", texts, "--out", out + ".tool", "--tag", tag]
    log("run: " + " ".join(cmd))
    t0 = time.time()
    with open(out + ".log", "w", encoding="utf-8") as lf:
        p = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, env=env)
        rc = p.wait()
    if rc != 0:
        raise SystemExit(f"{tag}: route-dump failed rc={rc}, see {out}.log")
    log(f"{tag}: done in {(time.time()-t0)/60:.1f} min, {os.path.getsize(out)/2**20:.1f} MiB")


def parse_tool_dump(path):
    """Parse llama-route-dump --out records: magic, text_idx, n_tok, n_vocab, n_layers, tokens, nll, [layers]."""
    with open(path, "rb") as f:
        buf = f.read()
    recs = []
    off = 0
    n = len(buf)
    while off < n:
        magic, tidx, ntok, nvocab, nlayers = struct.unpack_from("<5i", buf, off)
        off += 20
        if magic != MAGIC:
            raise SystemExit(f"bad magic at {off-20}: {magic:#x}")
        tokens = np.frombuffer(buf, dtype="<i4", count=ntok, offset=off).copy()
        off += 4 * ntok
        nll = np.frombuffer(buf, dtype="<f4", count=ntok, offset=off).copy()
        off += 4 * ntok
        # header carries n_layers, but cb_eval is disabled so no layer records follow
        recs.append({"text_idx": tidx, "tokens": tokens, "nll": nll})
    return recs


def parse_moe_dump(path):
    """Parse llama_context::moe_dump_flush records: magic, n_tok, tokens, n_ent, entries."""
    with open(path, "rb") as f:
        buf = f.read()
    recs = []
    off = 0
    n = len(buf)
    while off < n:
        magic, ntok = struct.unpack_from("<2i", buf, off)
        off += 8
        if magic != MAGIC:
            raise SystemExit(f"bad magic at {off-8}: {magic:#x}")
        tokens = np.frombuffer(buf, dtype="<i4", count=ntok, offset=off).copy()
        off += 4 * ntok
        (n_ent,) = struct.unpack_from("<i", buf, off)
        off += 4
        layers = {}
        for _ in range(n_ent):
            il, ne0, ne1 = struct.unpack_from("<3i", buf, off)
            off += 12
            probs = np.frombuffer(buf, dtype="<f4", count=ne0 * ne1, offset=off).copy()
            off += 4 * ne0 * ne1
            layers[il] = probs.reshape(ne1, ne0)
        recs.append({"tokens": tokens, "layers": layers})
    return recs


def merge_dumps(tool_recs, moe_recs):
    """Join per-text NLL with per-ubatch routing probs by token sequence."""
    flat_tok = []
    flat_layers = []  # one dict {il: 1-D prob row} per token
    for r in moe_recs:
        for j, tok in enumerate(r["tokens"]):
            flat_tok.append(tok)
            flat_layers.append({il: probs[j] for il, probs in r["layers"].items()})
    flat_tok = np.asarray(flat_tok, dtype=np.int32)
    out = []
    pos = 0
    for tr in tool_recs:
        n = len(tr["tokens"])
        if pos + n > len(flat_tok) or not np.array_equal(flat_tok[pos:pos + n], tr["tokens"]):
            raise SystemExit("tool/moe dump token mismatch")
        merged = {}
        for il in flat_layers[pos]:
            merged[il] = np.stack([flat_layers[pos + i][il] for i in range(n)], axis=0)
        out.append({"text_idx": tr["text_idx"], "tokens": tr["tokens"], "nll": tr["nll"], "layers": merged})
        pos += n
    return out


def topk_sets(probs, k=8):
    idx = np.argpartition(-probs, kth=k - 1, axis=1)[:, :k]
    return [set(row.tolist()) for row in idx]


def jaccard(a, b):
    u = len(a | b)
    return len(a & b) / u if u else 1.0


def js_div(p, q):
    p = np.asarray(p, dtype=np.float64)
    q = np.asarray(q, dtype=np.float64)
    p = p / max(p.sum(), 1e-30)
    q = q / max(q.sum(), 1e-30)
    m = 0.5 * (p + q)
    eps = 1e-12
    return float(0.5 * np.sum(p * np.log((p + eps) / (m + eps))) +
                 0.5 * np.sum(q * np.log((q + eps) / (m + eps))))


def bootstrap_ci(x, n=1000, seed=20261104, alpha=0.05):
    x = np.asarray(x, dtype=np.float64)
    if x.size == 0:
        return [None, None]
    rng = np.random.default_rng(seed)
    means = np.array([rng.choice(x, size=x.size, replace=True).mean() for _ in range(n)])
    return [float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))]


def spearman(a, b):
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if a.size < 3 or np.all(a == a[0]) or np.all(b == b[0]):
        return None
    ra = np.argsort(np.argsort(a))
    rb = np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


def analyze(ref_bin, quant_bin, out_path, layer_roles=None):
    ref = merge_dumps(parse_tool_dump(ref_bin + ".tool"), parse_moe_dump(ref_bin))
    quant = merge_dumps(parse_tool_dump(quant_bin + ".tool"), parse_moe_dump(quant_bin))
    if len(ref) != len(quant):
        raise SystemExit(f"text count mismatch {len(ref)} vs {len(quant)}")
    slots = sorted(ref[0]["layers"].keys())
    ref_top = {il: [] for il in slots}
    quant_top = {il: [] for il in slots}
    slot_js = {il: [] for il in slots}
    per_token_js = []
    per_token_dnll = []
    n_tokens = 0
    for a, b in zip(ref, quant):
        if not np.array_equal(a["tokens"], b["tokens"]):
            raise SystemExit("token sequence mismatch between arms")
        n_tokens += len(a["tokens"])
        tok_js = {il: [] for il in slots}
        for il in slots:
            pa, pb = a["layers"][il], b["layers"][il]
            sa, sb = topk_sets(pa), topk_sets(pb)
            ref_top[il].extend(sa)
            quant_top[il].extend(sb)
            for i in range(pa.shape[0]):
                d = js_div(pa[i], pb[i])
                slot_js[il].append(d)
                tok_js[il].append(d)
        dnll = (b["nll"] - a["nll"]).astype(np.float64)
        dnll[-1] = 0.0
        per_token_dnll.extend(dnll.tolist())
        per_token_js.extend(np.mean([tok_js[il] for il in slots], axis=0).tolist())

    per_slot = {}
    for il in slots:
        exact = float(np.mean([a == b for a, b in zip(ref_top[il], quant_top[il])]))
        jac = float(np.mean([jaccard(a, b) for a, b in zip(ref_top[il], quant_top[il])]))
        per_slot[str(il)] = {"exact_top8": round(exact, 6), "jaccard": round(jac, 6),
                             "js_mean": round(float(np.mean(slot_js[il])), 6)}

    js_tok = np.asarray(per_token_js)
    dnll_tok = np.asarray(per_token_dnll)
    med = float(np.median(js_tok)) if js_tok.size else None
    flip = js_tok > med if med is not None else np.zeros_like(js_tok, dtype=bool)
    res = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "experiment": "E-G8",
        "stage": "5.1 route drift",
        "ref_dump": ref_bin,
        "quant_dump": quant_bin,
        "n_texts": len(ref),
        "n_tokens": n_tokens,
        "n_slots": len(slots),
        "per_slot": per_slot,
        "aggregate": {
            "exact_top8_mean": round(float(np.mean([v["exact_top8"] for v in per_slot.values()])), 6),
            "jaccard_mean": round(float(np.mean([v["jaccard"] for v in per_slot.values()])), 6),
            "js_mean": round(float(np.mean([v["js_mean"] for v in per_slot.values()])), 6),
        },
        "above_median_flip": {
            "threshold_median_js": round(med, 8) if med is not None else None,
            "n_tokens_above": int(flip.sum()),
            "dnll_mean": round(float(dnll_tok[flip].mean()), 6) if flip.any() else None,
            "dnll_ci95": bootstrap_ci(dnll_tok[flip]) if flip.any() else None,
            "dnll_mean_below": round(float(dnll_tok[~flip].mean()), 6) if (~flip).any() else None,
        },
        "rho_js_vs_abs_dnll": spearman(js_tok, np.abs(dnll_tok)),
        "dnll_mean_all_tokens": round(float(dnll_tok.mean()), 6),
        "tokens": int(n_tokens),
    }
    if layer_roles:
        groups = {}
        for group, ids in layer_roles.items():
            vals = [per_slot[str(i)] for i in ids if str(i) in per_slot]
            if vals:
                groups[group] = {
                    "slots": ids,
                    "exact_top8": round(float(np.mean([v["exact_top8"] for v in vals])), 6),
                    "jaccard": round(float(np.mean([v["jaccard"] for v in vals])), 6),
                    "js_mean": round(float(np.mean([v["js_mean"] for v in vals])), 6),
                }
        res["by_pass"] = groups
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)
    log(f"wrote {out_path}")
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", default=r"E:\CUDA11.8\model\inkling2\Inkling-2-Mini-UD-Q8_K_XL.gguf")
    ap.add_argument("--quant", default=r"E:\CUDA11.8\model\inkling2\Inkling-2-Mini-UD-Q2_K_XL.gguf")
    ap.add_argument("--workdir", default=os.path.join(HERE, "work_route"))
    ap.add_argument("--out", default=os.path.join(HERE, "e_g8_route.json"))
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--limit-per-domain", type=int, default=0)
    ap.add_argument("--analyze-only", action="store_true")
    args = ap.parse_args()
    os.makedirs(args.workdir, exist_ok=True)
    texts = os.path.join(args.workdir, "texts.txt")
    ref_bin = os.path.join(args.workdir, "ref.bin")
    quant_bin = os.path.join(args.workdir, "quant.bin")
    if not args.analyze_only:
        roles = build_texts(texts, args.limit_per_domain)
        with open(os.path.join(args.workdir, "text_roles.json"), "w") as f:
            json.dump(roles, f)
        run_dump(args.ref, texts, ref_bin, "q8ref", args.threads)
        run_dump(args.quant, texts, quant_bin, "q2", args.threads)
    # looped model: slots 0-5 prelude, 6-17 core pass1, 18-23 postlude, 24-35 pass2, 36-47 pass3
    roles = {"prelude": list(range(0, 6)), "core_pass1": list(range(6, 18)),
             "postlude": list(range(18, 24)), "core_pass2": list(range(24, 36)),
             "core_pass3": list(range(36, 48))}
    res = analyze(ref_bin, quant_bin, args.out, roles)
    print(json.dumps(res["aggregate"], ensure_ascii=False))
    print(json.dumps(res.get("by_pass", {}), ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()

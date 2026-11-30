#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""E1 式单专家敏感度矩阵（GPQA 域），并与 top-64 补丁集合比较。

信号沿用 tcq_exp/exp1_sens.py 的定义（路由权重加权的专家输出相对误差）：
    s[slot][e] = sum_t w_{t,e} * ||y_base(x_t) - y_ref(x_t)|| / ||y_ref(x_t)||
其中 x_t 为 GPQA 题干中被路由到专家 e 的专家 FFN 输入，w 为 sigmoid 路由权重；
y_ref 由 UD-Q8_K_XL 专家反量化计算，y_base 由 TCQ-C 的 TCMOE_Q2NL 基座解码计算。

用法:
    python e1_sens.py --dump 32    # 生成 GPQA 文本 + 导出路由/激活（一次性）
    python e1_sens.py --calc       # 计算 24x128 矩阵、Jaccard、覆盖率
"""
import argparse
import json
import os
import struct
import subprocess
import sys
import time

import numpy as np

sys.path.insert(0, r"e:\CUDA11.8\train\llama-inkling\gguf-py")
from gguf import GGUFReader

HERE = os.path.dirname(os.path.abspath(__file__))
WORK = os.path.join(HERE, "work")
RES = os.path.join(HERE, "results")
BIN = r"E:\CUDA11.8\train\llama-inkling\build-inkling2\bin\Release"
VC = r"C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Tools\MSVC\14.44.35207\bin\Hostx64\x64"
DATA = r"e:\CUDA11.8\train\tcq_exp\data"
SEP = "%%__TEXT_BOUNDARY__%%"

MODEL = os.path.join(WORK, "tcqc.gguf")
REF = r"E:\CUDA11.8\model\inkling2\Inkling-2-Mini-UD-Q8_K_XL.gguf"
MOE = os.path.join(WORK, "e1_gpqa.moe")
ACT = MOE + ".act"
TEXTS = os.path.join(WORK, "e1_gpqa_texts.txt")
OUT = os.path.join(RES, "e1_sens_gpqa.json")

N_PHYS, N_EXPERT, TOP_K = 24, 128, 8
N_EMBD, N_FF = 2304, 1152
GROUP = 128
LOOP_START, LOOP_END = 6, 18
N_LEVEL = 4
KVALUES = np.array([0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12], np.float32)


def log(msg):
    print("[%s] %s" % (time.strftime("%H:%M:%S"), msg), flush=True)


def phys(slot):
    return slot if slot < N_PHYS else LOOP_START + (slot - N_PHYS) % (LOOP_END - LOOP_START)


def ue4m3(x):
    xi = x.astype(np.int32)
    exp = (xi >> 3) & 0xF
    man = (xi & 0x7).astype(np.float32)
    raw = np.where(exp == 0, np.ldexp(man, -9), np.ldexp(1.0 + man / 8.0, exp - 7))
    return np.where((xi == 0) | (xi == 0x7F), np.float32(0.0), raw * np.float32(0.5)).astype(np.float32)


def dequant(buf, rows, cols, ttype):
    buf = np.ascontiguousarray(buf)
    if ttype in ("F32", "FLOAT32"):
        return buf.view(np.float32).reshape(rows, cols).astype(np.float32)
    if ttype == "BF16":
        u = buf.view(np.uint16).astype(np.uint32) << 16
        return u.view(np.float32).reshape(rows, cols)
    if ttype == "Q8_0":
        b = buf.reshape(rows, cols // 32, 34)
        d = np.ascontiguousarray(b[..., :2]).view(np.float16).reshape(rows, cols // 32).astype(np.float32)
        q = np.ascontiguousarray(b[..., 2:]).view(np.int8).reshape(rows, cols // 32, 32).astype(np.float32)
        return (q * d[..., None]).reshape(rows, cols)
    if ttype == "NVFP4":
        nb = cols // 64
        b = buf.reshape(rows, nb, 36)
        d = ue4m3(b[..., :4])
        q = b[..., 4:].reshape(rows, nb, 4, 8)
        lo = KVALUES[q & 0x0F]
        hi = KVALUES[q >> 4]
        out = np.empty((rows, nb, 4, 16), np.float32)
        out[..., :8] = lo * d[..., None]
        out[..., 8:] = hi * d[..., None]
        return out.reshape(rows, cols)
    raise ValueError("unsupported ref type %s" % ttype)


def decode_q2nl(buf, cols, cb):
    buf = np.ascontiguousarray(buf)
    rows = buf.shape[0]
    nb = cols // GROUP
    b = buf.reshape(rows, nb, 34)
    d = np.ascontiguousarray(b[..., :2]).view("<f2").reshape(rows, nb).astype(np.float32)
    pk = b[..., 2:]
    q = np.empty((rows, nb, 32, 4), np.uint8)
    for s in range(4):
        q[..., s] = (pk >> (2 * s)) & 3
    vals = cb.astype(np.float32)[q.reshape(rows, cols)]
    return vals * np.repeat(d, GROUP, axis=1)


def gen_texts(n):
    rows = [json.loads(l) for l in open(os.path.join(DATA, "gpqa100.jsonl"), encoding="utf-8") if l.strip()][:n]
    parts = []
    for r in rows:
        opts = "\n".join("%s. %s" % (chr(65 + i), o) for i, o in enumerate(r["options"]))
        parts.append(r["question"].strip() + "\n\n" + opts)
    with open(TEXTS, "w", encoding="utf-8") as f:
        f.write(("\n%s\n" % SEP).join(parts))
    log("texts: %d items -> %s" % (len(parts), TEXTS))


def run_dump(ctx=4096, batch=512, threads=16):
    env = dict(os.environ)
    env["PATH"] = VC + ";" + env.get("PATH", "") + ";" + BIN
    env["LLAMA_MOE_DUMP"] = MOE
    cmd = [os.path.join(BIN, "llama-route-dump.exe"), "-m", MODEL, "-c", str(ctx),
           "-b", str(batch), "-ngl", "0", "-t", str(threads),
           "--texts", TEXTS, "--out", MOE + ".tool", "--tag", "e1"]
    log("run: " + " ".join(cmd))
    t0 = time.time()
    with open(MOE + ".log", "w", encoding="utf-8") as lf:
        rc = subprocess.call(cmd, stdout=lf, stderr=subprocess.STDOUT, env=env)
    if rc != 0:
        raise SystemExit("route-dump rc=%d, see %s" % (rc, MOE + ".log"))
    log("dump done in %.1f min, probs %.1f MiB, act %.1f MiB"
        % ((time.time() - t0) / 60, os.path.getsize(MOE) / 2 ** 20, os.path.getsize(ACT) / 2 ** 20))


def parse_probs(path):
    blocks = []
    with open(path, "rb") as f:
        while True:
            h = f.read(4)
            if not h:
                break
            magic, = struct.unpack("<i", h)
            assert magic == 0x52544431, hex(magic)
            n_tok, = struct.unpack("<i", f.read(4))
            toks = np.frombuffer(f.read(4 * n_tok), "<i4").copy()
            n_ent, = struct.unpack("<i", f.read(4))
            layers = {}
            for _ in range(n_ent):
                il, ne0, ne1 = struct.unpack("<iii", f.read(12))
                layers[il] = np.frombuffer(f.read(4 * ne0 * ne1), "<f4").reshape(ne1, ne0).copy()
            blocks.append((toks, layers))
    return blocks


def parse_act(path):
    blocks = []
    with open(path, "rb") as f:
        while True:
            h = f.read(4)
            if not h:
                break
            magic, = struct.unpack("<i", h)
            assert magic == 0x52544131, hex(magic)
            n_tok, = struct.unpack("<i", f.read(4))
            toks = np.frombuffer(f.read(4 * n_tok), "<i4").copy()
            n_a, = struct.unpack("<i", f.read(4))
            layers = {}
            for _ in range(n_a):
                il, ne0, ne1 = struct.unpack("<iii", f.read(12))
                layers[il] = np.frombuffer(f.read(4 * ne0 * ne1), "<f4").reshape(ne1, ne0).copy()
            blocks.append((toks, layers))
    return blocks


def calc(max_tok=96):
    r = GGUFReader(REF, "r")
    rt = {t.name: t for t in r.tensors}
    c = GGUFReader(MODEL, "r")
    ct = {t.name: t for t in c.tensors}
    cb_flat = np.asarray(c.fields["tcmoe.cb"].contents(), dtype=np.float32).reshape(-1)
    assert cb_flat.size == 48 * 3 * N_LEVEL, cb_flat.size
    cb = cb_flat.reshape(48, 3, N_LEVEL)

    patch = {}
    for l in range(N_PHYS):
        patch[l] = np.sort(np.asarray(ct["blk.%d.tcmoe.idx.0" % l].data).astype(np.int64).reshape(-1))

    def ref_w(l, e):
        gu = rt["blk.%d.ffn_gate_up_exps.weight" % l]
        w = dequant(gu.data[e], N_EMBD, N_EMBD, gu.tensor_type.name)
        sc = rt.get("blk.%d.ffn_gate_up_exps.scale" % l)
        if sc is not None:
            w = w * float(np.asarray(sc.data)[e])
        dn = rt["blk.%d.ffn_down_exps.weight" % l]
        wd = dequant(dn.data[e], N_EMBD, N_FF, dn.tensor_type.name)
        sc2 = rt.get("blk.%d.ffn_down_exps.scale" % l)
        if sc2 is not None:
            wd = wd * float(np.asarray(sc2.data)[e])
        return w[:N_FF], w[N_FF:], wd

    def base_w(l, e):
        g = decode_q2nl(ct["blk.%d.ffn_gate_exps.weight" % l].data[e], N_EMBD, cb[l][0])
        u = decode_q2nl(ct["blk.%d.ffn_up_exps.weight" % l].data[e], N_EMBD, cb[l][1])
        d = decode_q2nl(ct["blk.%d.ffn_down_exps.weight" % l].data[e], N_FF, cb[l][2])
        return g, u, d

    def ffn(x, gate, up, dn):
        g = x @ gate.T
        h = (g / (1.0 + np.exp(-g))) * (x @ up.T)
        return h @ dn.T

    pb, ab = parse_probs(MOE), parse_act(ACT)
    log("blocks: probs=%d act=%d" % (len(pb), len(ab)))
    assert len(pb) == len(ab)
    store = {}
    n_tok_total = 0
    for (tp, lp), (ta, la) in zip(pb, ab):
        if not np.array_equal(tp, ta):
            raise SystemExit("token stream mismatch between probs and act dumps")
        n_tok_total += len(tp)
        for il, P in lp.items():
            X = la.get(il)
            if X is None:
                continue
            idx = np.argpartition(-P, TOP_K, axis=1)[:, :TOP_K]
            w = np.take_along_axis(P, idx, axis=1)
            rep = np.repeat(X, TOP_K, axis=0)
            ee = idx.reshape(-1)
            ww = w.reshape(-1)
            order = np.argsort(ee, kind="stable")
            ee_s, ww_s, rr_s = ee[order], ww[order], rep[order]
            bounds = np.searchsorted(ee_s, np.arange(N_EXPERT + 1))
            for e in range(N_EXPERT):
                a, b = int(bounds[e]), int(bounds[e + 1])
                if a >= b:
                    continue
                xs, ws = rr_s[a:b], ww_s[a:b]
                if xs.shape[0] > max_tok:
                    sel = np.linspace(0, xs.shape[0] - 1, max_tok).astype(np.int64)
                    xs, ws = xs[sel], ws[sel]
                store.setdefault((il, e), []).append((xs.astype(np.float16), ws.astype(np.float16)))
    log("tokens=%d, layer-expert pairs=%d" % (n_tok_total, len(store)))

    s = np.zeros((48, N_EXPERT))
    by_phys = {}
    for (slot, e), chunks in store.items():
        by_phys.setdefault((phys(slot), e), []).append((slot, chunks))
    del store
    t0 = time.time()
    done = 0
    for (l, e), items in sorted(by_phys.items()):
        gr, ur, dr = ref_w(l, e)
        gb, ub, db = base_w(l, e)
        for slot, chunks in items:
            X = np.concatenate([x for x, _ in chunks]).astype(np.float32)
            Wt = np.concatenate([w for _, w in chunks]).astype(np.float32)
            if X.shape[0] > max_tok:
                sel = np.linspace(0, X.shape[0] - 1, max_tok).astype(np.int64)
                X, Wt = X[sel], Wt[sel]
            yr = ffn(X, gr, ur, dr)
            yb = ffn(X, gb, ub, db)
            rel = np.linalg.norm(yb - yr, axis=1) / (np.linalg.norm(yr, axis=1) + 1e-6)
            s[slot, e] = float((Wt * rel).sum())
        done += 1
        if done % 128 == 0:
            log("sens %d/%d pairs (%.0fs)" % (done, len(by_phys), time.time() - t0))

    s_phys = np.zeros((N_PHYS, N_EXPERT))
    for slot in range(48):
        s_phys[phys(slot)] += s[slot]

    per_layer = []
    layer_stats = []
    for l in range(N_PHYS):
        order = np.argsort(-s_phys[l])
        rank = {int(e): i for i, e in enumerate(order)}
        P = set(int(x) for x in patch[l])
        layer_stats.append({"layer": l,
                            "patch_mean_rank_pct": float(np.mean([rank[e] / N_EXPERT for e in P]))})
        for k in (16, 32, 64):
            S = set(int(x) for x in order[:k])
            inter = len(P & S)
            per_layer.append({"layer": l, "k": k, "jaccard": inter / len(P | S),
                              "cov_patch": inter / len(P), "cov_sens": inter / len(S)})

    out = {
        "model": MODEL, "ref": REF, "n_tokens": n_tok_total, "n_texts": len(pb),
        "signal": "route-weighted relative expert FFN output error (TCMOE_Q2NL base vs UD-Q8 reference)",
        "s_slot": s.tolist(), "s_phys": s_phys.tolist(),
        "per_layer": per_layer, "layer_stats": layer_stats,
        "elapsed_s": round(time.time() - t0, 1),
    }
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False)
    log("saved %s" % OUT)

    for k in (16, 32, 64):
        rows = [r for r in per_layer if r["k"] == k]
        log("k=%2d  jaccard=%.3f  cov_patch=%.3f  cov_sens=%.3f"
            % (k, np.mean([r["jaccard"] for r in rows]),
               np.mean([r["cov_patch"] for r in rows]), np.mean([r["cov_sens"] for r in rows])))
    log("patch experts mean rank pct: %.3f"
        % np.mean([r["patch_mean_rank_pct"] for r in layer_stats]))

    out = {
        "model": MODEL, "ref": REF, "n_tokens": n_tok_total, "n_texts": len(pb),
        "signal": "route-weighted relative expert FFN output error (TCMOE_Q2NL base vs UD-Q8 reference)",
        "s_slot": s.tolist(), "s_phys": s_phys.tolist(),
        "per_layer": per_layer,
        "elapsed_s": round(time.time() - t0, 1),
    }
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False)
    log("saved %s" % OUT)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump", type=int, default=0, help="generate N GPQA texts and export dumps")
    ap.add_argument("--calc", action="store_true")
    args = ap.parse_args()
    if args.dump:
        gen_texts(args.dump)
        run_dump()
    if args.calc:
        calc()


if __name__ == "__main__":
    main()

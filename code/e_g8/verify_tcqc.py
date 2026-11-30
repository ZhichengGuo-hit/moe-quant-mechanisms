#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""E-G8 stage 3: container integrity / bit-exact round-trip check for the TCQ-C gguf.

Re-derives one expert per sampled layer/projection straight from the Q8 source and
compares it byte-for-byte with what the packer wrote (the "逐位校验" of the recipe).

Usage:
  python verify_tcqc.py --model work/tcqc.gguf --source ...UD-Q8_K_XL.gguf [--layers 0,6,12,17,23]
"""
import argparse
import json
import os
import sys
from collections import Counter

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "OPENSOURCE", "code", "tcmoe"))

import pack_tcmoe as P  # noqa: E402
from archs import inkling2 as A  # noqa: E402
from gguf import GGUFReader  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--source", required=True)
    ap.add_argument("--layers", default="0,6,12,17,23")
    ap.add_argument("--out", default=os.path.join(HERE, "e_g8_tcqc_verify.json"))
    args = ap.parse_args()
    layers = [int(x) for x in args.layers.split(",") if x]

    r = GGUFReader(args.model)
    d = {t.name: t for t in r.tensors}
    src = {t.name: t for t in GGUFReader(args.source).tensors}

    rep = {"model": args.model, "source": args.source, "layers_checked": layers,
           "n_tensors": len(r.tensors), "types": dict(Counter(t.tensor_type.name for t in r.tensors)),
           "meta": {}, "checks": [], "ok": True}

    for key in ("tcmoe.version", "tcmoe.base_mode", "tcmoe.patch_type", "tcmoe.domains",
                "tcmoe.default_domain", "tcmoe.n_layer", "tcmoe.n_expert", "tcmoe.cb"):
        if key in r.fields:
            val = r.fields[key].contents()
            rep["meta"][key] = val if len(str(val)) < 200 else f"<{len(val)} entries>"
        else:
            rep["ok"] = False
            rep["meta"][key] = None

    cb = np.asarray(r.fields["tcmoe.cb"].contents(), dtype=np.float32)
    rep["cb_len"] = int(cb.size)
    if cb.size != A.n_slots() * 3 * 4:
        rep["ok"] = False

    def fail(msg):
        rep["ok"] = False
        rep["checks"].append({"status": "fail", "detail": msg})

    ggml = P.load_ggml_dll(str(P.DEFAULT_GGML_DLL))

    for l in layers:
        cb_l = cb.reshape(A.n_slots(), 3, 4)[A.layer_phys(l)] if l < A.N_PHYS else None
        for pi, proj in enumerate(A.PROJECTIONS):
            name = {"gate": A.dst_gate(l), "up": A.dst_up(l), "down": A.dst_down(l)}[proj]
            t = d.get(name)
            if t is None or t.tensor_type.name != "TCMOE_Q2NL":
                fail(f"{name} missing or not TCMOE_Q2NL"); continue
            want = {"gate": (A.N_EMBD, A.N_FF_EXP, A.N_EXPERT),
                    "up":   (A.N_EMBD, A.N_FF_EXP, A.N_EXPERT),
                    "down": (A.N_FF_EXP, A.N_EMBD, A.N_EXPERT)}[proj]
            got = tuple(int(x) for x in t.shape)
            if got != want:
                fail(f"{name} ne {got} != {want}")

            # rebuild expert 0 from the source and compare bytes
            e = 0
            gu_s = src.get(A.src_gate_up_scale(l))
            dn_s = src.get(A.src_down_scale(l))
            if proj in ("gate", "up"):
                gu = A.dequant_rows(src[A.src_gate_up(l)].data[e], A.N_EMBD, src[A.src_gate_up(l)].tensor_type.name)
                w = gu[:A.N_FF_EXP] if proj == "gate" else gu[A.N_FF_EXP:]
                if gu_s is not None:
                    w = w * np.asarray(gu_s.data)[e]
            else:
                w = A.dequant_rows(src[A.src_down(l)].data[e], A.N_FF_EXP, src[A.src_down(l)].tensor_type.name)
                if dn_s is not None:
                    w = w * np.asarray(dn_s.data)[e]
            mine = A.encode_q2nl(w, cb_l[pi])
            theirs = np.ascontiguousarray(t.data[e])
            same = mine.shape == theirs.shape and np.array_equal(mine, theirs)
            rep["checks"].append({"layer": l, "proj": proj, "expert": e,
                                 "kind": "base_bitexact", "ok": bool(same),
                                 "max_abs_byte_diff": int(np.abs(mine.astype(np.int16) - theirs.astype(np.int16)).max()) if mine.shape == theirs.shape else -1})
            if not same:
                rep["ok"] = False

            # patch tensors
            pn = f"blk.{l}.tcmoe.{proj}.0"
            pt = d.get(pn)
            if pt is None:
                fail(f"{pn} missing"); continue
            pwant = {"gate": (A.N_EMBD, A.N_FF_EXP, 64), "up": (A.N_EMBD, A.N_FF_EXP, 64),
                     "down": (A.N_FF_EXP, A.N_EMBD, 64)}[proj]
            pgot = tuple(int(x) for x in pt.shape)
            if pgot != pwant:
                fail(f"{pn} ne {pgot} != {pwant}")
            if (proj == "down") != (pt.tensor_type.name == "Q4_0"):
                fail(f"{pn} type {pt.tensor_type.name} unexpected")

            idx = np.asarray(d[f"blk.{l}.tcmoe.idx.0"].data, dtype=np.int32)
            if idx.size != 64 or len(set(idx.tolist())) != 64 or idx.min() < 0 or idx.max() >= A.N_EXPERT:
                fail(f"blk.{l}.tcmoe.idx.0 invalid")

            # rebuild the first patched expert
            ep = int(idx[0])
            if proj in ("gate", "up"):
                gu = A.dequant_rows(src[A.src_gate_up(l)].data[ep], A.N_EMBD, src[A.src_gate_up(l)].tensor_type.name)
                wp = gu[:A.N_FF_EXP] if proj == "gate" else gu[A.N_FF_EXP:]
                if gu_s is not None:
                    wp = wp * np.asarray(gu_s.data)[ep]
                minep = P.to_q4_k_rows(wp, ggml)
            else:
                wp = A.dequant_rows(src[A.src_down(l)].data[ep], A.N_FF_EXP, src[A.src_down(l)].tensor_type.name)
                if dn_s is not None:
                    wp = wp * np.asarray(dn_s.data)[ep]
                minep = P.to_q4_0_rows_ggml(wp, ggml)
            theirsp = np.ascontiguousarray(pt.data[0])
            samep = minep.shape == theirsp.shape and np.array_equal(minep, theirsp)
            rep["checks"].append({"layer": l, "proj": proj, "expert": ep,
                                 "kind": "patch_bitexact", "ok": bool(samep)})
            if not samep:
                rep["ok"] = False

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(rep, f, ensure_ascii=False, indent=1)
    n_ok = sum(1 for c in rep["checks"] if c["ok"])
    print(f"[verify] {'PASS' if rep['ok'] else 'FAIL'}: {n_ok}/{len(rep['checks'])} bitexact checks, "
          f"{rep['n_tensors']} tensors, types={rep['types']}")
    print(f"[verify] wrote {args.out}")


if __name__ == "__main__":
    main()

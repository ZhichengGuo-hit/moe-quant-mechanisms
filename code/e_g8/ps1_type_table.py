#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Export the per-tensor type table of UD-Q2 for PS-1 attribution isolation (D-PS7)."""
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "llama-inkling", "gguf-py"))
from gguf import GGUFReader

SRC = r"E:\CUDA11.8\model\ud\Qwen3.6-35B-A3B-UD-Q2_K_XL.gguf"
OUT = os.path.join(HERE, "results", "e_ps1_type_table.json")


def main():
    r = GGUFReader(SRC, "r")
    rows = []
    hist = {}
    for t in r.tensors:
        ty = str(t.tensor_type.name)
        rows.append({"name": t.name, "type": ty, "ne": [int(x) for x in t.shape]})
        hist[ty] = hist.get(ty, 0) + 1
    out = {
        "source": SRC, "n_tensors": len(rows), "type_hist": hist,
        "note": "PS-1 must reproduce this exact per-tensor type assignment; "
                "pass as llama-quantize --tensor-type name=TYPE.",
        "tensors": rows,
    }
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    txt = os.path.join(HERE, "work", "ps1_types.txt")
    os.makedirs(os.path.dirname(txt), exist_ok=True)
    with open(txt, "w", encoding="utf-8") as f:
        for r in rows:
            f.write("^%s$=%s\n" % (re.escape(r["name"]), r["type"]))
    print(json.dumps({"n_tensors": len(rows), "type_hist": hist}, ensure_ascii=False))
    print("saved", OUT)
    print("saved", txt)


if __name__ == "__main__":
    main()

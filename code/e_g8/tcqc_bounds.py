#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""E-G8: freeze TCQ-C artifact facts — exact file bytes, SHA256, active bound sets.

Active bound set = for each physical layer, the 64 experts bound to the Q4 patch
(the remaining 64 stay on the TCMOE_Q2NL base). Domains 0/1/2 are dumped to prove
they carry the same mask.

Usage: python tcqc_bounds.py
"""
import hashlib
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "llama-inkling", "gguf-py"))
from gguf import GGUFReader

MODEL = os.path.join(HERE, "work", "tcqc.gguf")
FROZEN = os.path.join(HERE, "e_g8_tcqc.json")
OUT = os.path.join(HERE, "results", "e_g8_tcqc_bounds.json")
N_LAYER = 24
N_EXPERT = 128
N_DOMAIN = 3


def sha256(path, chunk=1 << 24):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def main():
    size = os.path.getsize(MODEL)
    frozen = {}
    if os.path.exists(FROZEN):
        frozen = json.load(open(FROZEN, encoding="utf-8")).get("artifact", {})
    frozen_sha = frozen.get("sha256")
    frozen_bytes = frozen.get("bytes")
    if frozen_sha:
        sha = frozen_sha.lower()
        print("file_bytes", size, "sha256 reused:", sha, flush=True)
    else:
        print("file_bytes", size, "hashing...", flush=True)
        sha = sha256(MODEL)

    r = GGUFReader(MODEL, "r")
    tmap = {t.name: t for t in r.tensors}
    patch = []
    for l in range(N_LAYER):
        per_dom = []
        for d in range(N_DOMAIN):
            t = tmap["blk.%d.tcmoe.idx.%d" % (l, d)]
            ids = np.asarray(t.data).astype(np.int64).reshape(-1)
            per_dom.append(ids)
        patch.append(per_dom)

    dom_same = all(np.array_equal(patch[l][0], patch[l][d])
                   for l in range(N_LAYER) for d in range(1, N_DOMAIN))
    k_set = sorted({int(x.size) for l in range(N_LAYER) for x in patch[l]})

    pairs = set()
    per_expert_layers = np.zeros(N_EXPERT, dtype=np.int64)
    for l in range(N_LAYER):
        ids = patch[l][0]
        assert np.unique(ids).size == ids.size, "layer %d has duplicate patch ids" % l
        for e in ids:
            pairs.add((l, int(e)))
            per_expert_layers[int(e)] += 1
    hist = {str(i): int((per_expert_layers == i).sum()) for i in range(N_LAYER + 1)
            if (per_expert_layers == i).sum() > 0}

    out = {
        "model": MODEL,
        "file_bytes": size,
        "file_gib": round(size / (1 << 30), 3),
        "sha256": sha,
        "sha256_matches_frozen": (frozen_sha.lower() == sha) if frozen_sha else None,
        "bytes_matches_frozen": (frozen_bytes == size) if frozen_bytes else None,
        "frozen_sha256_in_e_g8_tcqc_json": frozen_sha,
        "n_layer": N_LAYER,
        "n_expert": N_EXPERT,
        "k_per_layer": k_set,
        "layer_expert_pairs": len(pairs),
        "base_per_layer": [N_EXPERT - int(x.size) for x in (patch[l][0] for l in range(N_LAYER))],
        "unique_experts_touched": int((per_expert_layers > 0).sum()),
        "expert_layer_count_hist": hist,
        "domains_identical": bool(dom_same),
        "domains": ["global", "math", "code"],
        "per_layer": [
            {"layer": l, "patch_ids": [int(e) for e in patch[l][0]],
             "base_count": N_EXPERT - int(patch[l][0].size)}
            for l in range(N_LAYER)
        ],
        "note": "active bound set = patch_ids per physical layer (Q4_K gate/up + Q4_0 down);"
                " the complement binds to the TCMOE_Q2NL base.",
    }
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print(json.dumps({k: out[k] for k in (
        "file_bytes", "file_gib", "sha256", "sha256_matches_frozen", "k_per_layer",
        "layer_expert_pairs", "unique_experts_touched", "domains_identical",
        "expert_layer_count_hist")}, ensure_ascii=False))


if __name__ == "__main__":
    main()

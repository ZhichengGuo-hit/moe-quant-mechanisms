#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""E-G8 stage 1: artifact audit (metadata + tensor type table, no weights).

Reads GGUF headers only; never mmaps tensor data beyond the header.
Produces e_g8_audit.json aligned with PROTOCOL.md section 3.
"""
import argparse
import glob
import hashlib
import json
import os
import re
import sys
from collections import OrderedDict, defaultdict

sys.path.insert(0, r"e:\CUDA11.8\train\llama-inkling\gguf-py")
import gguf  # noqa: E402

LAYER_RE = re.compile(r"^blk\.(\d+)\.")


def classify(name):
    """Map tensor name -> (role, subrole)."""
    base = name.split(".", 2)[-1] if name.startswith("blk.") else name
    base = re.sub(r"\.(weight|bias)$", "", base)
    if name.startswith("token_embd"):
        return "embedding", base
    if name.startswith("output"):
        return "head", base
    if base.startswith("loop_"):
        return "loop_ctrl", base
    if "_shexp" in base:
        return "shared_expert", base
    if base.startswith("ffn_") and ("_exps" in base or base.startswith("ffn_gate_inp")):
        return "expert", base
    if base.startswith("exp_probs"):
        return "expert", base
    if "_conv" in base:
        return "sconv", base
    if base.startswith("attn_"):
        return "attention", base
    if base.endswith("_norm") or base.endswith("res_query"):
        return "norm", base
    if base.startswith("ffn_"):
        return "ffn_dense", base
    return "other", base


def tensor_bpw(t):
    block, tsize = gguf.GGML_QUANT_SIZES[gguf.GGMLQuantizationType(t.tensor_type)]
    n = int(t.n_elements)
    packed = (n // block) * tsize
    return packed * 8.0 / n, packed


def field_scalar(reader, key):
    f = reader.fields.get(key)
    if f is None:
        return None
    try:
        v = f.contents()
        if isinstance(v, (bytes, bytearray)):
            return v.decode("utf-8", "replace")
        if hasattr(v, "item"):
            return v.item()
        return v
    except Exception:
        return None


def audit_one(path):
    reader = gguf.GGUFReader(path)
    meta = {k: field_scalar(reader, k) for k in reader.fields if not k.startswith(("GGUF.", "tokenizer."))}
    tensors = list(reader.tensors)

    role_bits = defaultdict(float)
    role_bytes = defaultdict(int)
    role_count = defaultdict(int)
    expert_bits = expert_bytes = 0
    nonexpert_bits = nonexpert_bytes = 0
    per_layer = OrderedDict()
    type_hist = defaultdict(int)
    loop_tensors = []
    shared_tensors = []

    for t in tensors:
        role, sub = classify(t.name)
        bpw, packed = tensor_bpw(t)
        role_bits[role] += bpw * int(t.n_elements)
        role_bytes[role] += packed
        role_count[role] += 1
        type_hist[t.tensor_type] += 1
        if role == "expert" and "_exps.weight" in t.name:
            expert_bits += bpw * int(t.n_elements)
            expert_bytes += packed
        elif role != "expert":
            nonexpert_bits += bpw * int(t.n_elements)
            nonexpert_bytes += packed
        if role == "shared_expert":
            shared_tensors.append(t.name)
        if role == "loop_ctrl":
            loop_tensors.append(t.name)

        m = LAYER_RE.match(t.name)
        if m:
            li = int(m.group(1))
            layer = per_layer.setdefault(li, {"roles": defaultdict(lambda: {"sigma_bpw": 0.0, "bytes": 0, "count": 0}),
                                              "types": defaultdict(int), "tensor_count": 0})
            layer["roles"][role]["sigma_bpw"] += bpw * int(t.n_elements)
            layer["roles"][role]["bytes"] += packed
            layer["roles"][role]["count"] += 1
            layer["types"][t.tensor_type] += 1
            layer["tensor_count"] += 1

    # normalize per-layer role bpw to arithmetic mean weighted by element count
    layer_signatures = {}
    for li, layer in per_layer.items():
        total_elems = sum(v["bytes"] for v in layer["roles"].values())
        for role, v in layer["roles"].items():
            # recompute mean bpw from bits stored
            pass
        sig = tuple(sorted((k.name, v) for k, v in layer["types"].items()))
        layer_signatures[li] = str(sig)
    # homogeneity among looped physical layers
    loop_start = meta.get("inkling2_loop.loop.start")
    loop_end = meta.get("inkling2_loop.loop.end")
    loop_count = meta.get("inkling2_loop.loop.count")
    # loop.end is exclusive in llama-model-inkling2-loop.cpp ([start, end))
    looped = list(range(loop_start, loop_end)) if isinstance(loop_start, int) and isinstance(loop_end, int) else []
    looped_sigs = {li: layer_signatures.get(li) for li in looped}
    sigs_unique = set(looped_sigs.values())
    uncontrolled = [li for li in looped if not any(
        n.startswith("blk.%d.loop_" % li) for n in loop_tensors)]
    ctrl_per_layer = defaultdict(int)
    for n in loop_tensors:
        ctrl_per_layer[int(n.split(".")[1])] += 1

    imatrix = {k: v for k, v in meta.items() if k.startswith("quantize.imatrix")}
    return {
        "file": os.path.basename(path),
        "bytes": os.path.getsize(path),
        "gib": round(os.path.getsize(path) / 2**30, 3),
        "gb": round(os.path.getsize(path) / 1e9, 3),
        "tensor_count": len(tensors),
        "gguf_tensor_count_field": field_scalar(reader, "GGUF.tensor_count"),
        "arch": meta.get("general.architecture"),
        "name": meta.get("general.name"),
        "size_label": meta.get("general.size_label"),
        "file_type": meta.get("general.file_type"),
        "quantization_version": meta.get("general.quantization_version"),
        "meta_loop": {
            "block_count": meta.get("inkling2_loop.block_count"),
            "loop_count": loop_count,
            "loop_start": loop_start,
            "loop_end": loop_end,
            "gate_rank": meta.get("inkling2_loop.loop.gate_rank"),
            "attn_res_block_size": meta.get("inkling2_loop.attn_res.block_size"),
            "sliding_window": meta.get("inkling2_loop.attention.sliding_window"),
            "sliding_window_pattern": meta.get("inkling2_loop.attention.sliding_window_pattern"),
            "vocab_size": meta.get("inkling2_loop.vocab_size"),
            "vocab_size_unpadded": meta.get("inkling2_loop.vocab_size_unpadded"),
            "expert_count": meta.get("inkling2_loop.expert_count"),
            "expert_used_count": meta.get("inkling2_loop.expert_used_count"),
            "expert_weights_scale": meta.get("inkling2_loop.expert_weights_scale"),
            "rope_dimension_count": meta.get("inkling2_loop.rope.dimension_count"),
            "relative_length": meta.get("inkling2_loop.attention.relative_length"),
            "relative_extent": meta.get("inkling2_loop.attention.relative_extent"),
            "shortconv_l_cache": meta.get("inkling2_loop.shortconv.l_cache"),
            "situ_beta": meta.get("inkling2_loop.activation.situ_beta"),
            "situ_linear_beta": meta.get("inkling2_loop.activation.situ_linear_beta"),
            "final_logit_softcapping": meta.get("inkling2_loop.final_logit_softcapping"),
        },
        "type_histogram": {k.name: v for k, v in sorted(type_hist.items(), key=lambda x: x[0].name)},
        "by_role": {
            role: {
                "tensor_count": role_count[role],
                "bytes": role_bytes[role],
                "gib": round(role_bytes[role] / 2**30, 3),
                "mean_bpw": round(role_bits[role] / max(1, sum(
                    int(t.n_elements) for t in tensors if classify(t.name)[0] == role)), 4),
            }
            for role in sorted(role_count)
        },
        "shared_expert": {
            "tensor_count": len(shared_tensors),
            "tensor_names": shared_tensors,
            "note": "Structural fact: model has no shared expert. Empty means absent, not zero-bit.",
        },
        "expert_bpw": round(expert_bits / max(1, sum(int(t.n_elements) for t in tensors
                                                    if "_exps.weight" in t.name)), 4)
        if expert_bits else None,
        "non_expert_bpw": round(nonexpert_bits / max(1, sum(int(t.n_elements) for t in tensors
                                                           if not ("_exps.weight" in t.name))), 4)
        if nonexpert_bits else None,
        "expert_scale_coverage": {
            "expert_weight_tensors": sum(1 for t in tensors if classify(t.name)[0] == "expert" and t.name.endswith(".weight")),
            "expert_scale_tensors": sum(1 for t in tensors if t.name.endswith(".scale")),
            "layers_with_scale": sorted({int(n.split(".")[1]) for n in (t.name for t in tensors) if n.endswith(".scale")}),
        },
        "loop": {
            "physical_layers": looped,
            "loop_range_semantics": "metadata loop.start/loop.end is the half-open core [start, end) in llama-model-inkling2-loop.cpp",
            "applied_passes": loop_count,
            "cache_slots_total": (len(looped) * loop_count + (meta.get("inkling2_loop.block_count") or 0) - len(looped)) if looped and loop_count else None,
            "effective_layer_applications": (meta.get("inkling2_loop.block_count") or 0) + (len(looped) * (loop_count - 1)) if looped and loop_count else None,
            "gate_rank": meta.get("inkling2_loop.loop.gate_rank"),
            "tensor_count": len(loop_tensors),
            "ctrl_tensors_per_layer": {str(k): v for k, v in sorted(ctrl_per_layer.items())},
            "looped_layers_missing_ctrl": uncontrolled,
            "layer_type_signature_identical_across_looped": len(sigs_unique) == 1,
            "structural_fact": "Each looped physical layer stores one weight set applied n_passes times; its type tuple is shared across passes, so per-pass quant damage is not separable by tensor type. The physical looped layers themselves are NOT type-homogeneous under UD (per-layer budget differs).",
        },
        "layer_type_signatures": {str(k): v for k, v in layer_signatures.items()},
        "per_layer_types": {
            str(li): {k.name: v for k, v in sorted(layer["types"].items(), key=lambda x: x[0].name)}
            for li, layer in per_layer.items()
        },
        "imatrix": {
            "present": bool(imatrix),
            "file": imatrix.get("quantize.imatrix.file"),
            "dataset": imatrix.get("quantize.imatrix.dataset"),
            "entries_count": imatrix.get("quantize.imatrix.entries_count"),
            "chunks_count": imatrix.get("quantize.imatrix.chunks_count"),
        },
    }


def sha256(path, chunk=1 << 22):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default=r"E:\CUDA11.8\model\inkling2")
    ap.add_argument("--ref", default=None, help="reference tier glob (default: *UD-Q2*)")
    ap.add_argument("--out", default=r"e:\CUDA11.8\train\inkling2\e_g8_audit.json")
    ap.add_argument("--sha", action="store_true", help="also compute sha256 (slow on 20GB)")
    args = ap.parse_args()

    files = sorted(glob.glob(os.path.join(args.model_dir, "*.gguf")))
    tiers = []
    for p in files:
        if os.path.getsize(p) < 1024 * 1024:
            tiers.append({"file": os.path.basename(p), "bytes": os.path.getsize(p),
                          "status": "incomplete_or_placeholder", "sha256": None})
            continue
        try:
            info = audit_one(p)
        except ValueError as e:
            tiers.append({"file": os.path.basename(p), "bytes": os.path.getsize(p),
                          "status": "incomplete_or_placeholder", "reason": str(e), "sha256": None})
            continue
        info["status"] = "audited"
        info["sha256"] = sha256(p) if args.sha else None
        tiers.append(info)

    ref_glob = args.ref or "*UD-Q2*"
    ref_matches = glob.glob(os.path.join(args.model_dir, ref_glob))
    ref = os.path.basename(ref_matches[0]) if ref_matches else None

    out = {
        "generated_at": __import__("datetime").datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "experiment": "E-G8",
        "stage": 1,
        "protocol": "PROTOCOL.md section 3",
        "model_dir": args.model_dir,
        "reference_tier": ref,
        "provenance": {
            "repo": "unsloth/Inkling-2-Mini-GGUF",
            "revision": "45fd08764f2b0bf16b03a5483a80e5c7aaec8772",
            "layout": "Mainline_Support (inkling2_loop, upstream PR #32694+#32704 compatible)",
            "files_are_lfs_pointers_named": "*.gguf_file on the hub; downloaded and stored locally as *.gguf",
            "sha256_source": "HF LFS oid (equals sha256 of file bytes)",
            "tiers": {
                "UD-Q2_K_XL": {"bytes": 9138716608,
                               "sha256": "b42841608ea380ddde5a3f1125081357128a3c71b80d006246de4e31292fc6c1"},
                "UD-Q4_K_XL": {"bytes": 17629760736,
                               "sha256": "e64276656f072e9b2197a61723667cbdb71da66a716ffd966e572c21088f3cd3"},
                "UD-Q8_K_XL": {"bytes": 22867452896,
                               "sha256": "2da51788d43a17e1f033bec420fa83ba9cb87ac1f0130dc9135a4d2ed2678b68"},
            },
        },
        "tiers": tiers,
    }
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print("wrote", args.out, "tiers:", len(tiers))
    for t in tiers:
        if t.get("status") == "audited":
            print(t["file"], "tensors", t["tensor_count"], "expert_bpw", t["expert_bpw"],
                  "non_expert_bpw", t["non_expert_bpw"], "shared", t["shared_expert"]["tensor_count"],
                  "imatrix", t["imatrix"]["present"])


if __name__ == "__main__":
    main()

#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Pre-SINQ adaptation for Qwen3.5-MoE (Qwen3.6-35B-A3B), MoE-only stage.

Applies SINQhorn column/row scaling to:
  - MoE gate/up (all experts fused in gate_up_proj + shared_expert gate/up)
  - per-expert up -> down pairs (down_proj is fused [E, H, I])
Attention (GatedDeltaNet / full attn), router, vision tower and MTP are untouched.

Function preservation (any positive t is exact):
  h = LN(x) * t_gu             ; gate/up weight columns /= t_gu
  up_out = up(h) * t_d         ; up rows *= t_d ; down columns /= t_d

Because the post_attention_layernorm output feeds both the 256 experts and the
shared expert, a single t_gu per layer is used (batch-wise sinkhorn over expert
chunks, merged by geometric mean; deviation D-PS1).

Usage:
  python ps_qwen36.py --layers 0 --no-save          # smoke: one layer, logit check
  python ps_qwen36.py --layers all --out DIR        # full transform + save
"""
import argparse
import json
import os
import sys
import time

import torch

SINQ_ROOT = r"E:\CUDA11.8\train\ps_exp\SINQ"
sys.path.insert(0, SINQ_ROOT)
from sinq.sinkhorn import sinkhorn_log  # noqa: E402


def find_block(H, W, block):
    for i in range(W):
        if W % (block + i) == 0:
            return block + i
        if W % (block - i) == 0:
            return block - i
    return block


def _sink_cols(W, block, n_iter):
    """Return column scales (len = W.shape[1]) for a 2D float32 CUDA matrix."""
    H, Wid = W.shape
    if block <= 0:
        _, mu1, _ = sinkhorn_log(W, n_iter)
        return mu1.view(-1)
    if Wid % block != 0:
        block = find_block(H, Wid, block)
    n_w = Wid // block
    Wb = W.view(H, n_w, block).permute(1, 0, 2).contiguous().view(n_w, H, block)
    _, mu1, _ = torch.vmap(lambda m: sinkhorn_log(m, n_iter))(Wb)
    return mu1.view(-1)


def sink_scale(mats, block=64, n_iter=4):
    W = torch.cat(mats, dim=0).cuda().float()
    mu1 = _sink_cols(W, block, n_iter)
    return (mu1 / mu1.median()).float().cpu()


@torch.no_grad()
def transform_layer(layer, group_size, n_iter, chunk=64, log=print):
    mlp = layer.mlp
    exp = mlp.experts
    gu = exp.gate_up_proj           # [E, 2I, H] fused gate/up (first I: gate)
    dn = exp.down_proj              # [E, H, I]
    E, two_i, H = gu.shape
    I = two_i // 2
    assert E == dn.shape[0] and dn.shape[1] == H and dn.shape[2] == I
    sh = mlp.shared_expert
    ln = layer.post_attention_layernorm.weight

    # ---- gate/up: one t_gu per layer (chunked sinkhorn, geometric merge) ----
    parts = [gu[e].detach() for e in range(E)]
    parts += [sh.gate_proj.weight.detach(), sh.up_proj.weight.detach()]
    logs, n = None, 0
    for s in range(0, len(parts), chunk):
        blk = parts[s:s + chunk]
        t = sink_scale(blk, block=group_size, n_iter=n_iter)
        logs = torch.log(t) if logs is None else logs + torch.log(t)
        n += 1
    t_gu = torch.exp(logs / n).to(device=gu.device, dtype=gu.dtype)   # len H
    inv_gu = (1.0 / t_gu.float()).to(gu.dtype)

    for e in range(E):
        gu[e].mul_(inv_gu.unsqueeze(0))
    sh.gate_proj.weight.mul_(inv_gu.unsqueeze(0))
    sh.up_proj.weight.mul_(inv_gu.unsqueeze(0))
    # router and shared-expert gate also consume the same layernorm output
    mlp.gate.weight.mul_(inv_gu.to(mlp.gate.weight.dtype).unsqueeze(0))
    mlp.shared_expert_gate.weight.mul_(inv_gu.to(mlp.shared_expert_gate.weight.dtype).unsqueeze(0))
    ln.mul_(t_gu.to(ln.dtype))

    # ---- down: per-expert t_d over input dim I; up rows *= t_d ----
    dn_f = dn.float().cuda()
    for e in range(E):
        mu = _sink_cols(dn_f[e], group_size, n_iter)
        t_d = (mu / mu.median()).float().cpu().to(device=dn.device, dtype=dn.dtype)
        dn[e].mul_((1.0 / t_d.float()).to(dn.dtype).unsqueeze(0))
        gu[e, I:].mul_(t_d.unsqueeze(1))
    del dn_f

    # ---- shared down/up pair ----
    t_ds = sink_scale([sh.down_proj.weight.detach()], block=group_size, n_iter=n_iter).to(
        device=sh.down_proj.weight.device, dtype=sh.down_proj.weight.dtype)
    sh.down_proj.weight.mul_((1.0 / t_ds.float()).to(t_ds.dtype).unsqueeze(0))
    sh.up_proj.weight.mul_(t_ds.unsqueeze(1))
    log("  t_gu[%.3f..%.3f] t_ds[%.3f..%.3f]" % (t_gu.min(), t_gu.max(), t_ds.min(), t_ds.max()))
    return {"t_gu": t_gu.float().cpu(), "t_ds": t_ds.float().cpu()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=r"E:\CUDA11.8\model\Qwen3.6-35B-A3B")
    ap.add_argument("--out", default=r"E:\CUDA11.8\train\ps_exp\ps_qwen36_bf16")
    ap.add_argument("--layers", default="0", help='e.g. "0", "0,1", "all"')
    ap.add_argument("--group-size", type=int, default=64)
    ap.add_argument("--n-iter", type=int, default=4)
    ap.add_argument("--chunk", type=int, default=64)
    ap.add_argument("--no-save", action="store_true")
    ap.add_argument("--diag", action="store_true", help="layer-0 MLP/router diagnostic")
    ap.add_argument("--f32", action="store_true", help="float32 layer-0 exactness proof")
    ap.add_argument("--result", default=r"E:\CUDA11.8\train\ps_exp\results\ps1_logit_check.json")
    args = ap.parse_args()

    from transformers import AutoModelForImageTextToText, AutoTokenizer

    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForImageTextToText.from_pretrained(
        args.model, dtype=torch.bfloat16, device_map={"": "cpu"},
        low_cpu_mem_usage=True)
    model.eval()
    layers = model.model.language_model.layers
    print("loaded %d layers in %.1fs; layer0 mlp=%s" %
          (len(layers), time.time() - t0, type(layers[0].mlp).__name__), flush=True)

    text = ("The Riemann zeta function satisfies the functional equation which relates "
            "its values at s and 1-s. Prove that the nontrivial zeros lie in the critical "
            "strip, and explain why the first few zeros have real part one half.")
    ids = tok(text, return_tensors="pt").input_ids[:, :64]
    print("tokens", ids.shape, flush=True)

    def logits():
        with torch.no_grad():
            out = model(input_ids=ids, use_cache=False)
        return out.logits.float()

    ref_path = os.path.join(os.path.dirname(args.result), "ps1_ref_logits.pt")
    os.makedirs(os.path.dirname(ref_path), exist_ok=True)

    cap = {}
    mlp0 = layers[0].mlp
    hooks = []
    if args.diag:
        def _pre(mod, a):
            cap["h"] = a[0].detach().clone()

        def _post(mod, a, out):
            cap["y"] = (out if torch.is_tensor(out) else out[0]).detach().clone()

        def _gate(mod, a, out):
            cap["sel"] = out[2].detach().clone()

        hooks = [mlp0.register_forward_pre_hook(_pre),
                 mlp0.register_forward_hook(_post),
                 mlp0.gate.register_forward_hook(_gate)]

    if os.path.exists(ref_path) and not args.diag:
        ref = torch.load(ref_path, weights_only=True)
        print("ref logits cached", tuple(ref.shape), flush=True)
    else:
        ref = logits()
        if not args.diag:
            torch.save(ref, ref_path)
        print("ref logits", tuple(ref.shape), "%.1fs" % (time.time() - t0), flush=True)
    for _h in hooks:
        _h.remove()

    if args.layers.strip().lower() == "all":
        sel = list(range(len(layers)))
    else:
        sel = [int(x) for x in args.layers.split(",") if x.strip()]
    info = {}
    for li in sel:
        print("transform layer", li, flush=True)
        info = transform_layer(layers[li], args.group_size, args.n_iter, args.chunk)

    new = logits()
    d = (new - ref).abs()
    res = {
        "model": args.model, "layers": sel, "n_tokens": int(ids.shape[1]),
        "max_abs": float(d.max()), "mean_abs": float(d.mean()),
        "bit_identical": bool(torch.equal(new, ref)),
        "group_size": args.group_size, "n_iter": args.n_iter, "chunk": args.chunk,
        "elapsed_s": round(time.time() - t0, 1),
    }
    if args.diag and info:
        h = cap["h"]
        t_gu = info["t_gu"].view(1, 1, -1).to(h.dtype)
        with torch.no_grad():
            y1 = mlp0(h * t_gu)
            _, _, sel1 = mlp0.gate((h * t_gu).reshape(-1, h.shape[-1]))
        md = (y1 - cap["y"]).abs()
        same = (cap["sel"].sort(-1).values == sel1.sort(-1).values).all(-1)
        res["diag"] = {
            "mlp_max_abs": float(md.max()), "mlp_mean_abs": float(md.mean()),
            "router_topk_same_frac": float(same.float().mean()),
            "n_router_tokens": int(same.numel()),
        }
    if args.f32 and cap:
        import copy
        import types as _types
        dev = "cuda"
        mlp32 = copy.deepcopy(mlp0).float().to(dev)
        h32 = cap["h"].float().to(dev)
        with torch.no_grad():
            y0 = mlp32(h32)
        ln32 = torch.nn.Parameter(torch.ones(h32.shape[-1], dtype=torch.float32, device=dev))
        stub = _types.SimpleNamespace(
            mlp=mlp32,
            post_attention_layernorm=_types.SimpleNamespace(weight=ln32))
        i32 = transform_layer(stub, args.group_size, args.n_iter, args.chunk)
        with torch.no_grad():
            y1 = mlp32(h32 * i32["t_gu"].view(1, 1, -1).float().to(dev))
        dd = (y1 - y0).abs()
        res["f32"] = {"max_abs": float(dd.max()), "mean_abs": float(dd.mean())}
        del mlp32
        torch.cuda.empty_cache()
    print(json.dumps(res, ensure_ascii=False), flush=True)
    os.makedirs(os.path.dirname(args.result), exist_ok=True)
    with open(args.result, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)

    if not args.no_save:
        print("saving to", args.out, flush=True)
        model.save_pretrained(args.out, safe_serialization=True, max_shard_size="5GB")
        tok.save_pretrained(args.out)
        print("saved %.1fs" % (time.time() - t0), flush=True)


if __name__ == "__main__":
    main()

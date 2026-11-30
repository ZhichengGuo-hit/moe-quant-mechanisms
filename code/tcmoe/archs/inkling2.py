"""Inkling-2-Mini (inkling2_loop) architecture descriptor and GGUF packer.

The tcmoe container needs separate gate/up expert tensors, while the published
Inkling GGUF stores them fused as ``ffn_gate_up_exps``. This module

  * reads the reconstruction source (UD-Q8_K_XL: NVFP4 / BF16 experts) and
    dequantizes it to F32, folding the per-expert ``.scale``,
  * fits one 4-entry Lloyd-Max codebook per (physical layer, projection) as
    required by the frozen E-G8 recipe,
  * encodes the 2-bit base as TCMOE_Q2NL (34 B / 128, fixed container layout),
  * writes separate ``ffn_gate_exps`` / ``ffn_up_exps`` / ``ffn_down_exps``
    base tensors plus per-domain Q4_K / Q4_0 patch tensors.

Physical layer layout (from the GGUF metadata of the published tiers):

  block_count 24, loop [6, 18) applied 3 passes -> 48 cache slots
  128 routed experts, top-8, sigmoid router, no shared experts
  gate_up_exps [2304, 2304, 128] (gate rows first), down_exps [1152, 2304, 128]
"""

from __future__ import annotations

import json
import os
import sys
import time

import numpy as np

GROUP = 128
N_LEVEL = 4
PROJECTIONS = ("gate", "up", "down")

ARCH = "inkling2_loop"

N_PHYS = 24
N_EXPERT = 128
TOP_K = 8
LOOP_START = 6
LOOP_END = 18
LOOP_PASSES = 3
GLOBAL_LAYERS = (5, 11, 17, 23)
SWA_WINDOW = 1024

N_EMBD = 2304
N_FF_EXP = 1152

# e2m1 values as used by ggml's dequantize_row_nvfp4 (table is "doubled",
# the ue4m3 scale is halved by ggml_ue4m3_to_fp32, so the product is exact)
KVALUES_FP4 = np.array([0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12], dtype=np.float32)


def n_slots() -> int:
    return N_PHYS + (LOOP_END - LOOP_START) * (LOOP_PASSES - 1)


def layer_phys(slot: int) -> int:
    """cache slot -> physical layer index (mirrors llama_model_inkling2_loop)"""
    if slot < N_PHYS:
        return slot
    return LOOP_START + (slot - N_PHYS) % (LOOP_END - LOOP_START)


def slot_layers() -> list[int]:
    return [layer_phys(s) for s in range(n_slots())]


def src_gate_up(layer: int) -> str:
    return f"blk.{layer}.ffn_gate_up_exps.weight"


def src_gate_up_scale(layer: int) -> str:
    return f"blk.{layer}.ffn_gate_up_exps.scale"


def src_down(layer: int) -> str:
    return f"blk.{layer}.ffn_down_exps.weight"


def src_down_scale(layer: int) -> str:
    return f"blk.{layer}.ffn_down_exps.scale"


def dst_gate(layer: int) -> str:
    return f"blk.{layer}.ffn_gate_exps.weight"


def dst_up(layer: int) -> str:
    return f"blk.{layer}.ffn_up_exps.weight"


def dst_down(layer: int) -> str:
    return f"blk.{layer}.ffn_down_exps.weight"


def expert_source_names() -> set[str]:
    out: set[str] = set()
    for l in range(N_PHYS):
        out |= {src_gate_up(l), src_gate_up_scale(l), src_down(l), src_down_scale(l)}
    return out


# ---------------------------------------------------------------- dequantize

def _ue4m3_to_f32(x: np.ndarray) -> np.ndarray:
    """numpy port of ggml_ue4m3_to_fp32 (includes the *0.5 of the doubled table)"""
    xi = x.astype(np.int32)
    exp = (xi >> 3) & 0xF
    man = (xi & 0x7).astype(np.float32)
    raw = np.where(exp == 0,
                   np.ldexp(man, -9),
                   np.ldexp(1.0 + man / 8.0, exp - 7))
    return np.where((xi == 0) | (xi == 0x7F), np.float32(0.0), raw * np.float32(0.5)).astype(np.float32)


def dequant_rows(buf: np.ndarray, cols: int, ttype: str) -> np.ndarray:
    """[rows, row_bytes] raw bytes -> [rows, cols] float32"""
    buf = np.ascontiguousarray(buf)
    rows = buf.shape[0]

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
        d = _ue4m3_to_f32(b[..., :4])                       # [rows, nb, 4]
        q = b[..., 4:].reshape(rows, nb, 4, 8)
        lo = KVALUES_FP4[q & 0x0F]
        hi = KVALUES_FP4[q >> 4]
        out = np.empty((rows, nb, 4, 16), dtype=np.float32)
        out[..., :8] = lo * d[..., None]
        out[..., 8:] = hi * d[..., None]
        return out.reshape(rows, cols)

    raise ValueError(f"unsupported source tensor type {ttype}")


# ---------------------------------------------------------------- encoding

def group_scale(w: np.ndarray) -> np.ndarray:
    """[rows, cols] -> [rows, cols//128] fp16 d = amax / 1.5 (frozen recipe)"""
    rows, cols = w.shape
    g = w.reshape(rows, cols // GROUP, GROUP)
    return (np.abs(g).max(axis=-1) / 1.5).astype(np.float16)


def boundaries(cb: np.ndarray) -> np.ndarray:
    return (cb[1:] + cb[:-1]) * 0.5


def assign(z: np.ndarray, cb: np.ndarray) -> np.ndarray:
    return (z[..., None] > boundaries(cb.astype(np.float32))).sum(axis=-1).astype(np.uint8)


def pack_codes(q: np.ndarray) -> np.ndarray:
    """[rows, cols] codes -> [rows, cols//4] packed 2-bit bytes (byte j/4, shift (j%4)*2)"""
    rows, cols = q.shape
    q = q.reshape(rows, cols // 4, 4).astype(np.uint8)
    return (q[..., 0] | (q[..., 1] << 2) | (q[..., 2] << 4) | (q[..., 3] << 6)).astype(np.uint8)


def encode_q2nl(w: np.ndarray, cb: np.ndarray) -> np.ndarray:
    """F32 [rows, cols] -> tcmoe_q2nl container bytes [rows, cols//128*34]"""
    rows, cols = w.shape
    assert cols % GROUP == 0
    d = group_scale(w)
    d32 = np.maximum(np.repeat(d.astype(np.float32), GROUP, axis=1), 1e-12)
    codes = pack_codes(assign(w / d32, cb))

    nb = cols // GROUP
    dt = np.dtype([("d", "<f2"), ("qs", "u1", GROUP // 4)])
    out = np.empty((rows, nb), dtype=dt)
    out["d"] = d
    out["qs"] = codes.reshape(rows, nb, GROUP // 4)
    return np.ascontiguousarray(out.view(np.uint8).reshape(rows, nb * 34))


def fit_cb(zs: list[np.ndarray], ws: list[np.ndarray], k: int = N_LEVEL,
           iters: int = 40, tol: float = 1e-6) -> np.ndarray:
    """Activation-weighted 1D Lloyd-Max on the pooled normalized values (E21 fit_cb)."""
    z = np.concatenate(zs)
    w = np.concatenate(ws)
    qs = (np.arange(k) + 0.5) / k
    lv = np.quantile(z, qs).astype(np.float64)
    lv.sort()
    for _ in range(iters):
        code = (z[:, None] > ((lv[1:] + lv[:-1]) * 0.5)).sum(axis=1)
        new = lv.copy()
        for c in range(k):
            m = code == c
            ww = w[m]
            if ww.sum() > 1e-12:
                new[c] = (ww * z[m]).sum() / ww.sum()
        new.sort()
        if np.abs(new - lv).max() < tol:
            lv = new
            break
        lv = new
    return lv


def round_cb_int8(cb_all: np.ndarray) -> np.ndarray:
    """make every level exactly representable by the AVX2 int8 LUT (cf. pack_tcmoe.py)"""
    flat = cb_all.reshape(-1, 4).astype(np.float32)
    amax = np.abs(flat).max(axis=1)
    scale = np.where(amax > 0.0, amax / 127.0, 1.0).astype(np.float32)
    c8 = np.clip(np.round(flat / scale[:, None]), -127, 127)
    return (c8 * scale[:, None]).reshape(cb_all.shape).astype(np.float32)


# ---------------------------------------------------------------- imatrix

def read_imatrix(path: str) -> dict[str, np.ndarray]:
    """{tensor base name: [n_expert, n_col] normalized channel importance}"""
    from gguf import GGUFReader
    r = GGUFReader(path)
    out: dict[str, np.ndarray] = {}
    for t in r.tensors:
        if not t.name.endswith(".in_sum2"):
            continue
        base = t.name[:-len(".in_sum2")]
        if "ffn_gate_up_exps" not in base and "ffn_gate_exps" not in base and \
           "ffn_up_exps" not in base and "ffn_down_exps" not in base:
            continue
        arr = np.maximum(np.asarray(t.data, dtype=np.float64), 0.0)
        arr /= np.maximum(arr.mean(axis=1, keepdims=True), 1e-30)
        out[base] = arr.astype(np.float32)
    return out


def imatrix_for(im: dict[str, np.ndarray], layer: int, proj: str) -> np.ndarray | None:
    if not im:
        return None
    if proj in ("gate", "up"):
        for key in (f"blk.{layer}.ffn_gate_up_exps", f"blk.{layer}.ffn_{proj}_exps"):
            if key in im:
                return im[key]
        return None
    key = f"blk.{layer}.ffn_down_exps"
    return im.get(key)


# ---------------------------------------------------------------- routing stats

def load_patch_masks(path: str, topk: int, n_layers: int, n_expert: int) -> dict[int, list[int]]:
    """routing-quality ranking -> top-k experts per layer.

    Accepts either {"u": {"<layer>": [n_expert floats]}} or {"u": [[...], ...]}
    or {"experts": {"<layer>": [ids]}}.
    """
    d = json.load(open(path, encoding="utf-8"))

    if "experts" in d:
        out = {}
        for k, v in d["experts"].items():
            out[int(k)] = sorted(int(x) for x in v)[:topk]
        return out

    u = d["u"]
    if isinstance(u, dict):
        rows = [u[str(l)] for l in range(n_layers)]
    else:
        rows = u
    out = {}
    for l in range(n_layers):
        score = np.asarray(rows[l], dtype=np.float64)
        if score.shape[0] != n_expert:
            raise SystemExit(f"routing stats layer {l}: {score.shape[0]} experts, expected {n_expert}")
        k = min(topk, n_expert)
        out[l] = sorted(int(x) for x in np.argsort(-score)[:k])
    return out


# ---------------------------------------------------------------- packer

def build(args) -> None:
    from gguf import GGUFWriter, GGUFReader, GGMLQuantizationType
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    import pack_tcmoe as P

    t0 = time.time()
    dst_type = GGMLQuantizationType.TCMOE_Q2NL
    domains = ["global"] if args.domains is None else [d.strip() for d in args.domains.split(",") if d.strip()]

    skeleton = GGUFReader(args.skeleton)
    w = GGUFWriter(args.out, ARCH, use_temp_file=True)
    P.copy_metadata(w, skeleton)

    if args.copy_only:
        # pure copy: proves the non-expert/metadata path is lossless (C1 gate)
        P.copy_tensors(w, skeleton, set())
        w.write_header_to_file()
        w.write_kv_data_to_file()
        w.write_tensors_to_file()
        w.close()
        print(f"[pack] copy-only wrote {args.out} ({time.time()-t0:.0f}s)", flush=True)
        return

    if not args.source:
        raise SystemExit("--source <UD-Q8_K_XL.gguf> is required for a full build")
    src = GGUFReader(args.source)
    by_name = {t.name: t for t in src.tensors}

    skip = expert_source_names()
    P.copy_tensors(w, skeleton, skip)

    # codebooks: one 4-entry Lloyd-Max table per (physical layer, projection)
    im = read_imatrix(args.imatrix) if args.imatrix else {}
    if im:
        print(f"[cb] imatrix: {len(im)} tensors", flush=True)

    cb_all = np.zeros((N_PHYS, len(PROJECTIONS), N_LEVEL), dtype=np.float32)
    fit_experts = [int(x) for x in args.fit_experts.split(",")] if args.fit_experts else [0, 32, 64, 96]
    stride = max(1, int(args.fit_row_stride))

    def src_rows(layer: int, name: str, cols: int, expert: int) -> np.ndarray:
        if name not in by_name:
            raise SystemExit(f"source is missing {name}")
        t = by_name[name]
        return dequant_rows(t.data[expert], cols, t.tensor_type.name)

    def scale_of(name: str) -> np.ndarray | None:
        t = by_name.get(name)
        return np.asarray(t.data, dtype=np.float32) if t is not None else None

    for l in range(N_PHYS):
        gu_s = scale_of(src_gate_up_scale(l))
        dn_s = scale_of(src_down_scale(l))
        for pi, proj in enumerate(PROJECTIONS):
            zs, ws = [], []
            imp = imatrix_for(im, l, proj)
            for e in fit_experts:
                if proj in ("gate", "up"):
                    gu = src_rows(l, src_gate_up(l), N_EMBD, e)
                    w_e = gu[:N_FF_EXP] if proj == "gate" else gu[N_FF_EXP:]
                    if gu_s is not None:
                        w_e = w_e * gu_s[e]
                else:
                    w_e = src_rows(l, src_down(l), N_FF_EXP, e)
                    if dn_s is not None:
                        w_e = w_e * dn_s[e]
                d32 = np.maximum(np.repeat(group_scale(w_e).astype(np.float32), GROUP, axis=1), 1e-12)
                z = (w_e / d32).astype(np.float64)
                if imp is not None:
                    a = np.tile(imp[e].astype(np.float64), (w_e.shape[0], 1)) * d32 ** 2
                else:
                    a = d32.astype(np.float64) ** 2
                sel = np.arange(0, w_e.shape[0], stride)
                zs.append(z[sel].reshape(-1))
                ws.append(a[sel].reshape(-1))
            cb_all[l, pi] = fit_cb(zs, ws).astype(np.float32)
        print(f"[cb] l{l} " + " ".join(
            f"{p}={np.round(cb_all[l, i], 3).tolist()}" for i, p in enumerate(PROJECTIONS))
            + f" ({time.time()-t0:.0f}s)", flush=True)

    cb_all = round_cb_int8(cb_all)

    masks = None
    if args.routing_stats:
        topk = args.topk if args.topk > 0 else 64
        masks = load_patch_masks(args.routing_stats, topk, N_PHYS, N_EXPERT)
    elif not args.skip_patches:
        raise SystemExit("a full TCQ-C build needs --routing-stats (or --skip-patches for the base only)")

    patch_dtype_k = GGMLQuantizationType.Q4_K
    patch_dtype_0 = GGMLQuantizationType.Q4_0
    ggml = P.load_ggml_dll(args.ggml_dll)

    w.add_uint32("tcmoe.version", 1)
    w.add_bool("tcmoe.enabled", True)
    w.add_string("tcmoe.base_mode", "tcmoe_q2nl")
    w.add_string("tcmoe.patch_type", "q4_k_rows")
    w.add_uint32("tcmoe.group", 256)
    w.add_float32("tcmoe.patch_frac", (args.topk or 64) / float(N_EXPERT))
    w.add_string("tcmoe.sensor", "inkling2_route_u")
    w.add_string("tcmoe.default_domain", domains[0])
    w.add_array("tcmoe.domains", domains)
    w.add_uint32("tcmoe.n_layer", n_slots())
    w.add_uint32("tcmoe.n_expert", N_EXPERT)
    # the loader indexes the codebook by cache slot, so repeat the physical tables per slot
    w.add_array("tcmoe.cb", cb_all[slot_layers()].reshape(-1).tolist())

    for l in range(N_PHYS):
        gu_s = scale_of(src_gate_up_scale(l))
        dn_s = scale_of(src_down_scale(l))
        patch_ids = masks.get(l, []) if masks is not None else []
        patch_set = set(patch_ids)

        gate_b = np.empty((N_EXPERT, N_FF_EXP, N_EMBD // GROUP * 34), dtype=np.uint8)
        up_b = np.empty_like(gate_b)
        down_b = np.empty((N_EXPERT, N_EMBD, N_FF_EXP // GROUP * 34), dtype=np.uint8)

        p_gate, p_up, p_down = [], [], []
        for e in range(N_EXPERT):
            gu = src_rows(l, src_gate_up(l), N_EMBD, e)
            gate = gu[:N_FF_EXP]
            up = gu[N_FF_EXP:]
            dn = src_rows(l, src_down(l), N_FF_EXP, e)
            if gu_s is not None:
                gate = gate * gu_s[e]
                up = up * gu_s[e]
            if dn_s is not None:
                dn = dn * dn_s[e]

            gate_b[e] = encode_q2nl(gate, cb_all[l, 0])
            up_b[e] = encode_q2nl(up, cb_all[l, 1])
            down_b[e] = encode_q2nl(dn, cb_all[l, 2])

            if e in patch_set:
                p_gate.append(P.to_q4_k_rows(gate, ggml))
                p_up.append(P.to_q4_k_rows(up, ggml))
                p_down.append(P.to_q4_0_rows_ggml(dn, ggml))

        w.add_tensor(dst_gate(l), gate_b, raw_dtype=dst_type)
        w.add_tensor(dst_up(l), up_b, raw_dtype=dst_type)
        w.add_tensor(dst_down(l), down_b, raw_dtype=dst_type)

        for d, _dom in enumerate(domains):
            if not patch_ids:
                continue
            idx = np.asarray(sorted(patch_ids), dtype=np.int32)
            w.add_tensor(f"blk.{l}.tcmoe.idx.{d}", idx)
            w.add_tensor(f"blk.{l}.tcmoe.gate.{d}", np.stack(p_gate), raw_dtype=patch_dtype_k)
            w.add_tensor(f"blk.{l}.tcmoe.up.{d}", np.stack(p_up), raw_dtype=patch_dtype_k)
            w.add_tensor(f"blk.{l}.tcmoe.down.{d}", np.stack(p_down), raw_dtype=patch_dtype_0)

        print(f"[pack] l{l}: base 3x{N_EXPERT} + patch {len(patch_ids)} ({time.time()-t0:.0f}s)", flush=True)

    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    print(f"[pack] wrote {args.out} ({time.time()-t0:.0f}s)", flush=True)
    print(f"[pack] slots: {n_slots()} -> {slot_layers()}", flush=True)

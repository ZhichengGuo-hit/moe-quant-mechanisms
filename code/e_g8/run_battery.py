#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""E-G8 stage 2/4 launcher: GSM8K-200 / HumanEval-164 / GPQA-100.

Protocol discipline (PROTOCOL.md sections 4 and 6):
  greedy, 1024-token cap with truncated-item rerun, core pinning,
  same-process interleaving across arms when more than one arm is selected.

Scoring reuses tcq_exp/e17_task_eval.py helpers (HumanEval unit tests, GSM8K number)
so E-G8 numbers are directly comparable with the earlier E17/E-F runs.

Outputs (append-only, resumable):
  inkling2/results/e_g8_tasks_<arm>_<task>.jsonl
  inkling2/results/e_g8_tasks_<arm>.json          (summary, written by --score-only)
"""
import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import shutil
import time
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = r"e:\CUDA11.8\train\tcq_exp\data"
RES = os.path.join(HERE, "results")
BIN = r"E:\CUDA11.8\train\llama-inkling\build-inkling\bin\Release"
# tcmoe containers store separate gate/up experts; build-inkling2 is the post-change
# build that accepts them (build-inkling only knows the fused ffn_gate_up_exps).
BIN_TCQC = r"E:\CUDA11.8\train\llama-inkling\build-inkling2\bin\Release"
ARM_BIN = {"tcqc": BIN_TCQC}
sys.path.insert(0, r"e:\CUDA11.8\train\tcq_exp")
from e17_task_eval import extract_code, extract_number, FENCE  # noqa: E402

ARMS = {
    "q2":  r"E:\CUDA11.8\model\inkling2\Inkling-2-Mini-UD-Q2_K_XL.gguf",
    "q4":  r"E:\CUDA11.8\model\inkling2\Inkling-2-Mini-UD-Q4_K_XL.gguf",
    "q8":  r"E:\CUDA11.8\model\inkling2\Inkling-2-Mini-UD-Q8_K_XL.gguf",
    "tcqc": r"E:\CUDA11.8\train\inkling2\work\tcqc.gguf",
}

SYSTEM_MATH = ("You are a math problem solver. Think step by step, then output the final "
               "numeric answer on a new line as: #### <number>")
SYSTEM_CODE = ("You are an expert Python programmer. Complete the function. "
               "Output only code, without explanations or tests.")
SYSTEM_GPQA = ("You are an expert scientist. Answer the multiple-choice question. "
               "On the final line output only the option letter.")

TASK_FILES = {
    "gsm8k": "gsm8k_200.jsonl",
    "humaneval": "humaneval_164.jsonl",
    "gpqa": "gpqa100.jsonl",
}


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def load_tasks(task, limit=0, only=None):
    rows = [json.loads(l) for l in open(os.path.join(DATA, TASK_FILES[task]), encoding="utf-8") if l.strip()]
    if only:
        want = {s.strip() for s in only.split(",") if s.strip()}
        rows = [r for r in rows if r["task_id"] in want]
    if limit:
        rows = rows[:limit]
    return rows


def build_messages(task, row):
    if task == "gsm8k":
        return [{"role": "system", "content": SYSTEM_MATH},
                {"role": "user", "content": row["question"].strip()}]
    if task == "humaneval":
        return [{"role": "system", "content": SYSTEM_CODE},
                {"role": "user", "content": row["prompt"].strip()}]
    opts = "\n".join(f"{chr(65+i)}. {o}" for i, o in enumerate(row["options"]))
    return [{"role": "system", "content": SYSTEM_GPQA},
            {"role": "user", "content": f"{row['question'].strip()}\n\n{opts}\n\nAnswer with a single letter A, B, C or D."}]


def post_json(url, payload, timeout=1800):
    req = urllib.request.Request(url, data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def wait_health(port, proc, timeout=300):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if proc.poll() is not None:
            raise SystemExit(f"llama-server on {port} exited, code={proc.returncode}")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=3) as r:
                if r.status == 200:
                    return
        except Exception:
            pass
        time.sleep(2)
    raise SystemExit(f"llama-server on {port} startup timeout")


def start_server(model, port, threads, ctx, log_path, cpus=None, bin_dir=BIN):
    cmd = [os.path.join(bin_dir, "llama-server.exe"), "-m", model,
           "--host", "127.0.0.1", "--port", str(port), "-c", str(ctx), "-np", "1",
           "-t", str(threads), "--no-webui", "-lv", "2"]
    vc = r"C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Tools\MSVC\14.44.35207\bin\Hostx64\x64"
    env = dict(os.environ)
    env["PATH"] = vc + ";" + env.get("PATH", "")
    logf = open(log_path, "w", encoding="utf-8")
    logf.write(" ".join(cmd) + "\n")
    logf.flush()
    proc = subprocess.Popen(cmd, stdout=logf, stderr=subprocess.STDOUT, env=env)
    if cpus:
        try:
            import psutil
            psutil.Process(proc.pid).cpu_affinity(cpus)
        except Exception as e:  # noqa: BLE001
            log(f"warn: affinity {cpus} failed: {e}")
    wait_health(port, proc)
    return proc, logf


def gen(port, messages, n_predict, seed=1234):
    body = {"messages": messages, "temperature": 0.0, "top_k": 1, "n_predict": n_predict,
            "stream": False, "cache_prompt": False, "seed": seed}
    r = post_json(f"http://127.0.0.1:{port}/v1/chat/completions", body)
    ch = r["choices"][0]
    msg = ch.get("message", {})
    return {
        "content": msg.get("content") or "",
        "reasoning": msg.get("reasoning_content") or "",
        "finish_reason": ch.get("finish_reason"),
        "n_completion": (r.get("usage") or {}).get("completion_tokens"),
        "timings": r.get("timings") or {},
    }


def gen_with_ladder(port, messages, caps):
    """Rerun truncated items with a larger cap (relaxed regime)."""
    history = []
    out = None
    for cap in caps:
        t = time.time()
        try:
            out = gen(port, messages, cap)
        except Exception as e:  # noqa: BLE001  request timeout / server error
            out = {"content": "", "reasoning": "", "finish_reason": "error",
                   "n_completion": None, "timings": {}, "error": repr(e)}
        out["cap"] = cap
        out["elapsed_s"] = round(time.time() - t, 2)
        history.append({"cap": cap, "finish_reason": out["finish_reason"],
                        "n_completion": out["n_completion"], "elapsed_s": out["elapsed_s"]})
        if out["finish_reason"] in ("stop", "error"):
            break
    out["cap_history"] = history
    out["truncated_final"] = out["finish_reason"] == "length"
    return out


def score_humaneval(row, content, timeout=8):
    code = extract_code(row, content)
    prog = code + "\n\n" + row["test"] + f"\n\ncheck({row['entry_point']})\n"
    td = tempfile.mkdtemp(prefix="he_")
    ok, err = False, ""
    try:
        p = os.path.join(td, "sol.py")
        with open(p, "w", encoding="utf-8") as f:
            f.write(prog)
        try:
            r = subprocess.run([sys.executable, "-I", p], cwd=td, timeout=timeout,
                               capture_output=True, text=True)
            ok = r.returncode == 0
            if not ok:
                lines = (r.stderr or "").strip().splitlines()
                err = lines[-1][:200] if lines else "fail"
        except subprocess.TimeoutExpired:
            err = "timeout"
        except Exception as e:  # noqa: BLE001
            err = f"run-fail: {e}"
    finally:
        shutil.rmtree(td, ignore_errors=True)
    return code, ok, err


LETTER = re.compile(r"\b([ABCD])\b")


def score_gpqa(row, content, reasoning):
    text = content.strip()
    if not text:
        text = reasoning.strip()
    # prefer the last standalone letter in the final lines
    lines = [l.strip() for l in text.splitlines() if l.strip()]
    for line in reversed(lines[-4:]):
        m = LETTER.findall(line.upper())
        if m:
            return m[-1]
    m = LETTER.findall(text.upper())
    return m[-1] if m else None


def score_item(task, row, out):
    if task == "gsm8k":
        pred = extract_number(out["content"]) or extract_number(out["reasoning"])
        gold = float(row["gold"])
        ok = pred is not None and abs(pred - gold) < 1e-4
        return ok, {"pred": pred, "gold": row["gold"]}
    if task == "humaneval":
        code, ok, err = score_humaneval(row, out["content"])
        return ok, {"error": err, "code": code}
    pred = score_gpqa(row, out["content"], out["reasoning"])
    ok = pred == row["answer_letter"]
    return ok, {"pred": pred, "gold": row["answer_letter"]}


def done_ids(path):
    s = set()
    if os.path.exists(path):
        for l in open(path, encoding="utf-8"):
            try:
                s.add(json.loads(l)["task_id"])
            except Exception:  # noqa: BLE001
                pass
    return s


def arm_task_path(arm, task):
    return os.path.join(RES, f"e_g8_tasks_{arm}_{task}.jsonl")


def run_arm_task(arm, task, port, rows, caps, args):
    path = arm_task_path(arm, task)
    done = done_ids(path)
    todo = [r for r in rows if r["task_id"] not in done]
    if not todo:
        log(f"{arm}/{task}: all {len(done)} items already done")
        return
    log(f"{arm}/{task}: {len(todo)} items to run (port {port})")
    n_ok = 0
    with open(path, "a", encoding="utf-8") as f:
        for i, row in enumerate(todo):
            try:
                out = gen_with_ladder(port, build_messages(task, row), caps)
                ok, extra = score_item(task, row, out)
            except Exception as e:  # noqa: BLE001
                log(f"  [skip] {arm}/{task}/{row['task_id']}: {e!r}")
                continue
            rec = {"task_id": row["task_id"], "arm": arm, "task": task, "passed": bool(ok)}
            rec.update(extra)
            rec.update({k: out[k] for k in ("finish_reason", "n_completion", "cap", "elapsed_s",
                                            "cap_history", "truncated_final")})
            rec["content"] = out["content"]
            if out.get("error"):
                rec["error"] = out["error"]
            if out["reasoning"]:
                rec["reasoning_tokens_chars"] = len(out["reasoning"])
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            n_ok += int(ok)
            if i < 3 or (i + 1) % 10 == 0 or i + 1 == len(todo):
                log(f"  {arm}/{task} {i+1}/{len(todo)} {row['task_id']} pass={ok} "
                    f"acc={n_ok/(i+1):.3f} cap={out['cap']} {out['elapsed_s']}s")


def summarize(arms, tasks):
    out = {}
    for arm in arms:
        arm_rec = {}
        for task in tasks:
            path = arm_task_path(arm, task)
            if not os.path.exists(path):
                continue
            rows = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
            # keep the latest attempt per task_id
            latest = {}
            for r in rows:
                latest[r["task_id"]] = r
            vals = list(latest.values())
            n = len(vals)
            ok = sum(int(r["passed"]) for r in vals)
            p = ok / n if n else 0.0
            se = (p * (1 - p) / n) ** 0.5 if n else 0.0
            trunc = sum(int(bool(r.get("truncated_final"))) for r in vals)
            times = [r.get("elapsed_s", 0) for r in vals]
            arm_rec[task] = {"n": n, "acc": round(p, 4), "se": round(se, 4),
                             "n_pass": ok, "truncated_final": trunc,
                             "truncated_items": [r["task_id"] for r in vals if r.get("truncated_final")],
                             "rerun_items": sum(1 for r in vals if len(r.get("cap_history") or []) > 1),
                             "mean_s": round(sum(times) / n, 1) if n else None}
        if arm_rec:
            out[arm] = arm_rec
            with open(os.path.join(RES, f"e_g8_tasks_{arm}.json"), "w", encoding="utf-8") as f:
                json.dump({"arm": arm, "model": ARMS.get(arm), "tasks": arm_rec,
                           "generated_at": time.strftime("%Y-%m-%d %H:%M:%S")},
                          f, ensure_ascii=False, indent=2)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", default="q2")
    ap.add_argument("--tasks", default="gsm8k:200,humaneval:164,gpqa:100")
    ap.add_argument("--cap", type=int, default=1024)
    ap.add_argument("--ctx", type=int, default=8192)
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--port-base", type=int, default=18600)
    ap.add_argument("--cpus", default="0-15", help="CPU list for the single-arm server, e.g. 0-15 or 16-31")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--only", default=None)
    ap.add_argument("--interleave", action="store_true",
                    help="keep one server per arm resident and alternate questions")
    ap.add_argument("--score-only", action="store_true")
    args = ap.parse_args()

    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    tasks = []
    for spec in args.tasks.split(","):
        name, _, lim = spec.partition(":")
        tasks.append((name.strip(), int(lim) if lim else 0))

    os.makedirs(RES, exist_ok=True)
    if args.score_only:
        print(json.dumps(summarize(arms, [t for t, _ in tasks]), ensure_ascii=False, indent=2))
        return

    for arm in arms:
        if not os.path.exists(ARMS[arm]):
            raise SystemExit(f"arm '{arm}' model missing: {ARMS[arm]}")

    caps = [args.cap, args.cap * 2]
    if args.cap * 4 + 512 < args.ctx:
        caps.append(args.cap * 4)

    if args.interleave and len(arms) > 1:
        # one server per arm, one NUMA node each
        servers = []
        try:
            for i, arm in enumerate(arms):
                port = args.port_base + i
                cpus = list(range(i * 16, i * 16 + 16))
                proc, lf = start_server(ARMS[arm], port, args.threads, args.ctx,
                                        os.path.join(RES, f"e_g8_{arm}.server.log"), cpus,
                                        ARM_BIN.get(arm, BIN))
                servers.append((proc, lf, port))
                log(f"{arm}: server up on {port} (cpus {cpus[0]}-{cpus[-1]})")
            by_arm_task = {}
            for task, lim in tasks:
                rows = load_tasks(task, lim, args.only)
                for i, arm in enumerate(arms):
                    by_arm_task[(arm, task)] = [r for r in rows if r["task_id"] not in done_ids(arm_task_path(arm, task))]
            # question-major, arm order alternates by parity
            all_ids = {}
            for task, lim in tasks:
                all_ids[task] = [r["task_id"] for r in load_tasks(task, lim, args.only)]
            for task, lim in tasks:
                rows = {r["task_id"]: r for r in load_tasks(task, lim, args.only)}
                pending = {a: set(done_ids(arm_task_path(a, task))) for a in arms}
                n_ok = {a: 0 for a in arms}
                n_seen = {a: 0 for a in arms}
                files = {a: open(arm_task_path(a, task), "a", encoding="utf-8") for a in arms}
                try:
                    for qi, tid in enumerate(all_ids[task]):
                        order = arms if qi % 2 == 0 else arms[::-1]
                        for arm in order:
                            if tid in pending[arm]:
                                continue
                            port = args.port_base + arms.index(arm)
                            row = rows[tid]
                            try:
                                out = gen_with_ladder(port, build_messages(task, row), caps)
                                ok, extra = score_item(task, row, out)
                            except Exception as e:  # noqa: BLE001
                                log(f"  [skip] {arm}/{task}/{tid}: {e!r}")
                                continue
                            rec = {"task_id": tid, "arm": arm, "task": task, "passed": bool(ok)}
                            rec.update(extra)
                            rec.update({k: out[k] for k in ("finish_reason", "n_completion", "cap",
                                                            "elapsed_s", "cap_history", "truncated_final")})
                            rec["content"] = out["content"]
                            if out.get("error"):
                                rec["error"] = out["error"]
                            if out["reasoning"]:
                                rec["reasoning_tokens_chars"] = len(out["reasoning"])
                            files[arm].write(json.dumps(rec, ensure_ascii=False) + "\n")
                            files[arm].flush()
                            n_ok[arm] += int(ok)
                            n_seen[arm] += 1
                            log(f"  {arm}/{task} q{qi+1} {tid} pass={ok} "
                                f"acc={n_ok[arm]/n_seen[arm]:.3f} cap={out['cap']} {out['elapsed_s']}s")
                finally:
                    for f in files.values():
                        f.close()
        finally:
            for proc, lf, _ in servers:
                proc.terminate()
                try:
                    proc.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    proc.kill()
                lf.close()
    else:
        sys.path.insert(0, r"e:\CUDA11.8\train\tcq_exp")
        from pin import parse_cpus
        cpus = parse_cpus(args.cpus)
        for arm in arms:
            proc, lf = start_server(ARMS[arm], args.port_base, args.threads, args.ctx,
                                    os.path.join(RES, f"e_g8_{arm}.server.log"), cpus,
                                    ARM_BIN.get(arm, BIN))
            try:
                for task, lim in tasks:
                    run_arm_task(arm, task, args.port_base,
                                 load_tasks(task, lim, args.only), caps, args)
            finally:
                proc.terminate()
                try:
                    proc.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    proc.kill()
                lf.close()

    print(json.dumps(summarize(arms, [t for t, _ in tasks]), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

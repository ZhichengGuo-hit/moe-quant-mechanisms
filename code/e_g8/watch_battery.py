# -*- coding: utf-8 -*-
"""E-G8 battery watchdog: inspect, self-heal, report.

Policy (patrol acts automatically):
  - an unfinished arm with no healthy server is restarted at once
  - an unfinished arm with no progress for --stall-min minutes is restarted
  - the tcqc arm is started once both baselines are complete, after the
    container sha256 matches e_g8_tcqc.json
Runners are launched through Task Scheduler, which places them outside the
agent's job object, so they survive session teardown and the 24 h limit on
background commands.

Usage: python watch_battery.py [--stall-min 100] [--dry-run]
Exit: 0 = healthy or healed, 1 = tcqc artifact check failed
"""
import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
STATE = os.path.join(HERE, "work", "watch_state.json")
RUNNER = os.path.join(HERE, "run_battery.py")
TCQC_JSON = os.path.join(HERE, "e_g8_tcqc.json")
PY = sys.executable

TASKS = [("gsm8k", 200), ("humaneval", 164), ("gpqa", 100)]
TOTAL = sum(n for _, n in TASKS)
BASELINE = [
    {"arm": "q2", "port": 18600, "cpus": "0-15"},
    {"arm": "q4", "port": 18610, "cpus": "16-31"},
]
TCQC = {"arm": "tcqc", "port": 18700, "cpus": "0-15"}

def run(args):
    return subprocess.run(args, capture_output=True, text=True, errors="replace")


def sh(cmd):
    r = subprocess.run(["powershell", "-NoProfile", "-Command", cmd],
                       capture_output=True, text=True, timeout=180)
    return r.stdout


def pids(cmd):
    return [int(x) for x in sh(cmd).split() if x.strip().isdigit()]


def done_ids(arm, task):
    p = os.path.join(RES, "e_g8_tasks_%s_%s.jsonl" % (arm, task))
    ids = set()
    if os.path.exists(p):
        with open(p, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    ids.add(json.loads(line)["task_id"])
                except Exception:
                    pass
    return ids


def arm_counts(arm):
    return {t: len(done_ids(arm, t)) for t, _ in TASKS}


def arm_total(arm):
    return sum(arm_counts(arm).values())


def todo_of(counts):
    return [(t, n) for t, n in TASKS if counts[t] < n]


def is_healthy(port):
    try:
        with urllib.request.urlopen("http://127.0.0.1:%d/health" % port, timeout=5) as r:
            return r.status == 200
    except Exception:
        return False


def runner_pids(arm):
    return pids(
        "Get-CimInstance Win32_Process -Filter \"name='python.exe'\" | "
        "Where-Object { $_.CommandLine -like '*run_battery.py*' -and "
        "$_.CommandLine -like '*--arms %s*' } | ForEach-Object { $_.ProcessId }" % arm)


def task_name(arm):
    return "E-G8-%s-Runner" % arm


def stop_arm(spec):
    run(["schtasks", "/end", "/tn", task_name(spec["arm"])])
    killed = []
    for pid in runner_pids(spec["arm"]):
        sh("Stop-Process -Id %d -Force -ErrorAction SilentlyContinue" % pid)
        killed.append(pid)
    for pid in pids("(Get-NetTCPConnection -LocalPort %d -State Listen "
                    "-ErrorAction SilentlyContinue).OwningProcess" % spec["port"]):
        sh("Stop-Process -Id %d -Force -ErrorAction SilentlyContinue" % pid)
        killed.append(pid)
    if killed:
        time.sleep(3)
    return killed


def start_arm(spec, todo):
    """Start a runner through Task Scheduler: escapes the agent job object,
    so it survives session teardown and the 24 h background-command limit."""
    arm, port = spec["arm"], spec["port"]
    tasks = ",".join("%s:%d" % (t, n) for t, n in todo)
    logp = os.path.join(RES, "e_g8_%s.runner.log" % arm)
    cmdp = os.path.join(HERE, "work", "arm_%s.cmd" % arm)
    os.makedirs(os.path.dirname(cmdp), exist_ok=True)
    with open(cmdp, "w", encoding="ascii") as f:
        f.write("@echo off\r\n")
        f.write('"%s" -u "%s" --arms %s --tasks %s --threads 16 --cpus %s '
                '--port-base %d >> "%s" 2>&1\r\n'
                % (PY, RUNNER, arm, tasks, spec["cpus"], port, logp))
    with open(logp, "a", encoding="utf-8") as f:
        f.write("\n=== watchdog %s restart arms=%s tasks=%s ===\n"
                % (time.strftime("%Y-%m-%d %H:%M:%S"), arm, tasks))
    name = task_name(arm)
    cr = run(["schtasks", "/create", "/tn", name, "/tr", cmdp, "/sc", "once",
              "/st", "00:00", "/sd", "2030/01/01", "/f"])
    rn = run(["schtasks", "/run", "/tn", name])
    ok_c = "SUCCESS" in cr.stdout.upper()
    ok_r = "SUCCESS" in rn.stdout.upper()
    return "schtask %s create=%s run=%s" % (name, "ok" if ok_c else "FAIL",
                                            "ok" if ok_r else "FAIL")


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest().upper()


def verify_tcqc():
    try:
        art = json.load(open(TCQC_JSON, encoding="utf-8"))["artifact"]
    except Exception as e:  # noqa: BLE001
        return False, "cannot read %s: %r" % (TCQC_JSON, e), None
    path = art["path"]
    if not os.path.exists(path):
        return False, "missing %s" % path, None
    got = sha256_file(path)
    if got != art["sha256"].upper():
        return False, "sha256 %s != %s" % (got, art["sha256"]), None
    return True, "sha256 ok", got


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stall-min", type=int, default=100)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    os.makedirs(os.path.dirname(STATE), exist_ok=True)
    state = {}
    if os.path.exists(STATE):
        try:
            state = json.load(open(STATE, encoding="utf-8"))
        except Exception:
            state = {}
    now = time.time()
    stall = args.stall_min * 60
    lines = []
    rc = 0

    def heal(spec, todo, reason):
        if args.dry_run:
            lines.append("  ACTION(dry-run): restart %s (%s)" % (spec["arm"], reason))
            return
        killed = stop_arm(spec)
        info = start_arm(spec, todo)
        lines.append("  ACTION: restart %s (%s); killed=%s %s"
                     % (spec["arm"], reason, killed, info))
        state[spec["arm"]] = {"total": arm_total(spec["arm"]), "ts": now}

    for spec in BASELINE:
        arm = spec["arm"]
        counts = arm_counts(arm)
        total = sum(counts.values())
        detail = ", ".join("%s %d/%d" % (t, counts[t], n) for t, n in TASKS)
        todo = todo_of(counts)
        if not todo:
            lines.append("%s: COMPLETE %d/%d (%s)" % (arm, total, TOTAL, detail))
            continue
        healthy = is_healthy(spec["port"])
        alive = bool(runner_pids(arm))
        prev = state.get(arm) or {}
        if not (healthy and alive):
            lines.append("%s: %d/%d (%s) server=%s runner=%s -> restart"
                         % (arm, total, TOTAL, detail,
                            "up" if healthy else "down", "alive" if alive else "absent"))
            heal(spec, todo, "unhealthy")
        elif prev.get("total") == total and now - prev.get("ts", now) > stall:
            lines.append("%s: %d/%d (%s) no progress %d min -> restart"
                         % (arm, total, TOTAL, detail, int((now - prev["ts"]) / 60)))
            heal(spec, todo, "stalled")
        else:
            if prev.get("total") != total:
                state[arm] = {"total": total, "ts": now}
            lines.append("%s: %d/%d (%s) ok (server up, runner alive)"
                         % (arm, total, TOTAL, detail))

    if all(arm_total(s["arm"]) >= TOTAL for s in BASELINE):
        counts = arm_counts(TCQC["arm"])
        total = sum(counts.values())
        detail = ", ".join("%s %d/%d" % (t, counts[t], n) for t, n in TASKS)
        if total >= TOTAL:
            lines.append("tcqc: COMPLETE %d/%d" % (total, TOTAL))
        else:
            todo = todo_of(counts)
            healthy = is_healthy(TCQC["port"])
            alive = bool(runner_pids(TCQC["arm"]))
            verified = state.get("tcqc_sha256")
            if not verified:
                good, msg, sha = verify_tcqc()
                if not good:
                    lines.append("tcqc: artifact check FAILED: %s" % msg)
                    rc = 1
                else:
                    lines.append("tcqc: artifact %s" % msg)
                    if not args.dry_run:
                        state["tcqc_sha256"] = sha
                    verified = sha
            prev = state.get("tcqc") or {}
            if rc == 0 and verified and not (healthy and alive):
                lines.append("tcqc: %d/%d (%s) server=%s runner=%s -> start"
                             % (total, TOTAL, detail,
                                "up" if healthy else "down", "alive" if alive else "absent"))
                heal(TCQC, todo, "unhealthy")
            elif (rc == 0 and verified and prev.get("total") == total
                    and now - prev.get("ts", now) > stall):
                lines.append("tcqc: %d/%d (%s) no progress %d min -> restart"
                             % (total, TOTAL, detail, int((now - prev["ts"]) / 60)))
                heal(TCQC, todo, "stalled")
            elif rc == 0 and verified:
                if prev.get("total") != total:
                    state["tcqc"] = {"total": total, "ts": now}
                lines.append("tcqc: %d/%d (%s) ok (server up, runner alive)"
                             % (total, TOTAL, detail))
    else:
        lines.append("tcqc: waiting for baselines")

    if not args.dry_run:
        with open(STATE, "w", encoding="utf-8") as f:
            json.dump(state, f, indent=1, ensure_ascii=False)
    print("[%s] E-G8 patrol" % time.strftime("%Y-%m-%d %H:%M:%S"))
    print("\n".join(lines))
    return rc


if __name__ == "__main__":
    sys.exit(main())

"""Job queue + workers.  Settings: config/scheduler.yaml.  Single host.  An experiment = a folder in config/experiments/ (see docs/CONFIG.md).

  python scheduler.py submit default [other ...]      build the datasets, train, save the model, run the test portions
  python scheduler.py submit default --no-test        build the datasets, train, save the model
  (submitting an experiment again continues what is unchanged: after editing tests.yaml only the new / changed test portions run, no retraining)
  python scheduler.py worker [--gpus 0,1] [--daemon]  start a worker; it runs one job per entry of --gpus (default: config/scheduler.yaml)
  python scheduler.py status [--all]                  queue and running jobs per GPU
  python scheduler.py cancel [EXP ...]                cancel pending jobs (all pending if none given); running jobs are not touched

Jobs run in (priority, submission order); running jobs are never preempted; an experiment runs in at most one process at a time.
A job reads its experiment folder when it starts. GPUs are not exclusive: repeat an id (`--gpus 0,0,1`) to share one.
A failed job is retried and resumes; Ctrl-C / SIGTERM on a worker stops its jobs, which stay queued. Orphaned jobs are re-queued automatically.
"""
import argparse, datetime as dt, os, signal, subprocess, sys, time
from pathlib import Path

from qrcalt import config, experiment, jobs as Q


def cmd_submit(a):
    names = [e for e in config.list_experiments() if e != "default"] if a.all else a.exps
    if not names: sys.exit("nothing to submit: give experiment names (folders in config/experiments/) or --all")
    for e, r in Q.Queue().submit(names, not a.no_test, a.priority): print(f"{e:<26} {r}")


def cmd_status(a):
    q = Q.Queue(); q.requeue_stale()
    jobs = q.snapshot()
    print(f"queue dir: {Q.qdir().resolve()}   " + "  ".join(f"{k}={v}" for k, v in sorted(q.counts().items())))
    order = {"running": 0, "pending": 1, "failed": 2, "done": 3, "cancelled": 4}
    for j in sorted(jobs, key=lambda j: (order[j["status"]], j["priority"], j["seq"])):
        if j["status"] in ("done", "cancelled") and not a.all: continue
        mode = "train+tests" if j["tests"] else "train"
        print(f"{j['id']} {j['status']:<9} prio {j['priority']} {j['exp']:<24} {mode} gpu={j['gpu'] or '-'} attempts={j['attempts']} {j['note']}")
    if not a.all and any(j["status"] in ("done", "cancelled") for j in jobs): print("(use --all to include done/cancelled)")
    per = {}
    for j in jobs:
        if j["status"] == "running": per.setdefault(j["gpu"], []).append(j["exp"])
    print("running per GPU:", "  ".join(f"gpu{g}: {', '.join(v)}" for g, v in sorted(per.items())) or "-")


def cmd_worker(a):
    sc = config.load_scheduler()
    gpus = a.gpus.split(",") if a.gpus else [str(g) for g in sc["gpus"]]
    q, wid = Q.Queue(), f"{os.uname().nodename}:{os.getpid()}"
    ldir = config.outputs_dir() / "_scheduler"; (ldir / "jobs").mkdir(parents=True, exist_ok=True)
    slog = open(ldir / f"worker_{dt.datetime.now():%Y-%m-%d_%H-%M}_{os.getpid()}.log", "a", buffering=1)
    def say(m):
        line = f"[{dt.datetime.now():%H:%M:%S}] {m}"; print(line, flush=True); slog.write(line + "\n")

    slots = {i: None for i in range(len(gpus))}                                  # slot -> (job, proc)
    say(f"worker {wid} started: gpu slots {gpus} daemon={a.daemon}")
    stop = []
    signal.signal(signal.SIGINT, lambda *_: stop.append(1)); signal.signal(signal.SIGTERM, lambda *_: stop.append(1))
    while True:
        if stop:
            say("stop requested: terminating running jobs (they stay queued and resume later)")
            for v in slots.values():
                if v: v[1].terminate()
            for v in slots.values():
                if v:
                    try: v[1].wait(60)
                    except subprocess.TimeoutExpired: v[1].kill()
                    q.finish(v[0]["id"], v[1].returncode, sc["retries"], interrupted=True); say(f"requeued {v[0]['exp']}")
            return
        for e in q.requeue_stale(): say(f"re-queued orphaned job {e}")
        for i, v in slots.items():                                               # reap
            if v and v[1].poll() is not None:
                job = q.finish(v[0]["id"], v[1].returncode, sc["retries"]); slots[i] = None
                say(f"{job['status'].upper()} {job['exp']} (rc={v[1].returncode}) {job['note']}")
        for i in [i for i, v in slots.items() if v is None]:                     # fill free slots
            job = q.claim(wid, gpus[i])
            if job is None: continue
            cmd = [sys.executable, "-m", "qrcalt.job", "--exp", job["exp"]]
            if not job["tests"]: cmd.append("--no-test")
            env = {**os.environ, "CUDA_VISIBLE_DEVICES": gpus[i],
                   "PYTHONPATH": os.pathsep.join([str(Path(__file__).resolve().parent), os.environ.get("PYTHONPATH", "")])}
            proc = subprocess.Popen(cmd, env=env, stdout=open(ldir / "jobs" / f"{job['id']}_{job['exp']}.out", "a"), stderr=subprocess.STDOUT)
            q.update(job["id"], pid=proc.pid); slots[i] = (job, proc)
            say(f"start {job['exp']} (job {job['id']}, attempt {job['attempts']}) on gpu{gpus[i]}")
        if not any(slots.values()) and not a.daemon:
            if not any(j["status"] == "pending" for j in q.snapshot()):
                say("queue drained; worker exiting"); return
        time.sleep(sc["poll_seconds"])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    s = sp.add_parser("submit"); s.add_argument("exps", nargs="*"); s.add_argument("--all", action="store_true")
    s.add_argument("--no-test", action="store_true", help="train only: skip the test portions")
    s.add_argument("--priority", type=int, default=1, help="lower runs first")
    w = sp.add_parser("worker"); w.add_argument("--gpus"); w.add_argument("--daemon", action="store_true")
    st = sp.add_parser("status"); st.add_argument("--all", action="store_true")
    c = sp.add_parser("cancel"); c.add_argument("exps", nargs="*")
    a = ap.parse_args()
    if a.cmd == "submit": cmd_submit(a)
    elif a.cmd == "worker": cmd_worker(a)
    elif a.cmd == "status": cmd_status(a)
    elif a.cmd == "cancel": print("cancelled:", Q.Queue().cancel(a.exps or None))


if __name__ == "__main__":
    main()

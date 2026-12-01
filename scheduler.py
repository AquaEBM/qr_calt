"""Job queue + workers (one model per GPU).  Settings: config/scheduler.yaml.  Single host.

  python scheduler.py submit --all                 add every experiment to the queue (skips complete / already queued ones)
  python scheduler.py submit base_v3_m0 sens_L     add specific experiments  [--force-new] [--priority N]
  python scheduler.py worker [--gpus 0,1] [--daemon]    start a worker that runs queued jobs on the GPUs it can lease
  python scheduler.py run --all                    submit + worker in one go (what you usually want)
  python scheduler.py status                       queue, GPU leases
  python scheduler.py cancel [EXP ...]             cancel pending jobs (all pending if none given); running jobs are not touched

Queue semantics
- Jobs run in (priority, submission order). Submitting while workers are busy appends behind the jobs already queued; running jobs are never preempted.
- A running worker picks up jobs submitted after it started. Without --daemon it exits once nothing is pending or running; with --daemon it waits for new submissions.
- Several workers may run side by side: each GPU is leased exclusively (a second worker asking for a busy GPU skips it), and an experiment can only run once at a time.
- A failed job is retried (scheduler.yaml: retries) and resumes its unfinished run directory. Ctrl-C / SIGTERM on a worker stops its jobs; they stay queued and resume next time.
- If a worker is killed, `status`/the next worker re-queues its orphaned jobs automatically (after a 30 s grace period).
"""
import argparse, datetime as dt, os, signal, subprocess, sys, time
from pathlib import Path

from qrcalt import config, jobs as Q, runs


def cmd_submit(a, say=print):
    names = list(config.experiments()) if a.all else a.exps
    if not names: sys.exit("nothing to submit: give experiment names or --all")
    for e, r in Q.Queue().submit(names, a.force_new, a.priority):
        if r != "queued" or not a.quiet: say(f"{e:<26} {r}")


def cmd_status(a):
    q = Q.Queue(); q.requeue_stale()
    jobs = q.snapshot()
    print(f"queue dir: {Q.qdir().resolve()}   " + "  ".join(f"{k}={v}" for k, v in sorted(q.counts().items())))
    order = {"running": 0, "pending": 1, "failed": 2, "done": 3, "cancelled": 4}
    for j in sorted(jobs, key=lambda j: (order[j["status"]], j["priority"], j["seq"])):
        if j["status"] in ("done", "cancelled") and not a.all: continue
        print(f"{j['id']} {j['status']:<9} prio {j['priority']} {j['exp']:<24} gpu={j['gpu'] or '-'} attempts={j['attempts']} {j['note']}")
    if not a.all and any(j["status"] in ("done", "cancelled") for j in jobs): print("(use --all to include done/cancelled)")
    gpus = [str(g) for g in config.load("scheduler")["gpus"]]
    print("GPU leases:", "  ".join(f"{g}:{('worker pid ' + str(Q.gpu_holder(g))) if Q.gpu_holder(g) else 'free'}" for g in gpus))


def cmd_worker(a):
    sc = config.load("scheduler")
    gpus = a.gpus.split(",") if a.gpus else [str(g) for g in sc["gpus"]]
    cpu_n = sc["cpu_jobs"] if a.cpu_jobs is None else a.cpu_jobs
    q, wid = Q.Queue(), f"{os.uname().nodename}:{os.getpid()}"
    ts = dt.datetime.now().strftime("%Y-%m-%d_%H-%M")
    ldir = runs.tree("logs") / "_scheduler"; (ldir / "jobs").mkdir(parents=True, exist_ok=True)
    slog = open(ldir / f"worker_{ts}_{os.getpid()}.log", "a", buffering=1)
    def say(m):
        line = f"[{dt.datetime.now():%H:%M:%S}] {m}"; print(line, flush=True); slog.write(line + "\n")

    leases = {}
    for g in gpus:
        f = Q.lease_gpu(g)
        if f is None: say(f"GPU {g} is leased by another worker (pid {Q.gpu_holder(g)}); skipping it")
        else: leases[g] = f
    if not leases and cpu_n == 0: sys.exit("no GPU available to this worker")
    say(f"worker {wid} started: gpus {list(leases)} cpu slots {cpu_n} daemon={a.daemon}")

    slots = {("gpu", g): None for g in leases} | {("cpu", i): None for i in range(cpu_n)}   # slot -> (job, proc)
    stop = []
    signal.signal(signal.SIGINT, lambda *_: stop.append(1)); signal.signal(signal.SIGTERM, lambda *_: stop.append(1))
    while True:
        if stop:
            say("stop requested: terminating running jobs (they stay queued and resume later)")
            for slot, v in slots.items():
                if v: v[1].terminate()
            for slot, v in slots.items():
                if v:
                    try: v[1].wait(60)
                    except subprocess.TimeoutExpired: v[1].kill()
                    q.finish(v[0]["id"], v[1].returncode, sc["retries"], interrupted=True); say(f"requeued {v[0]['exp']}")
            return
        for e in q.requeue_stale(): say(f"re-queued orphaned job {e}")
        for slot, v in slots.items():                                           # reap
            if v and v[1].poll() is not None:
                job = q.finish(v[0]["id"], v[1].returncode, sc["retries"]); slots[slot] = None
                say(f"{job['status'].upper()} {job['exp']} (rc={v[1].returncode}) {job['note']}")
        for slot in [s for s, v in slots.items() if v is None]:                 # fill free slots
            res, ident = slot
            job = q.claim(res, wid, ident if res == "gpu" else None)
            if job is None: continue
            cmd = [sys.executable, str(Path(__file__).parent / "run.py"), "--exp", job["exp"]]
            if job["force_new"] and not job["force_launched"]:                       # only the very first launch forces a new run;
                cmd.append("--force-new"); q.update(job["id"], force_launched=True)  # retries / restarts resume that run instead
            env = {**os.environ, "CUDA_VISIBLE_DEVICES": ident if res == "gpu" else ""}
            proc = subprocess.Popen(cmd, env=env, stdout=open(ldir / "jobs" / f"{job['id']}_{job['exp']}.out", "a"), stderr=subprocess.STDOUT)
            q.update(job["id"], pid=proc.pid); slots[slot] = (job, proc)
            say(f"start {job['exp']} (job {job['id']}, attempt {job['attempts']}) on {'gpu' + ident if res == 'gpu' else 'cpu'}")
        busy = any(v for v in slots.values())
        if not busy and not a.daemon:             # nothing running here and nothing left that this worker could take
            mine = {s[0] for s in slots}
            if not any(j["status"] == "pending" and j["resource"] in mine for j in q.snapshot()):
                say("queue drained; worker exiting"); return
        time.sleep(sc["poll_seconds"])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    def sub_args(p):
        p.add_argument("exps", nargs="*"); p.add_argument("--all", action="store_true"); p.add_argument("--force-new", action="store_true")
        p.add_argument("--priority", type=int, help="override the experiment's priority (lower runs first)"); p.add_argument("--quiet", action="store_true")
    s = sp.add_parser("submit"); sub_args(s)
    w = sp.add_parser("worker"); w.add_argument("--gpus"); w.add_argument("--cpu-jobs", type=int); w.add_argument("--daemon", action="store_true")
    r = sp.add_parser("run"); sub_args(r); r.add_argument("--gpus"); r.add_argument("--cpu-jobs", type=int); r.add_argument("--daemon", action="store_true")
    st = sp.add_parser("status"); st.add_argument("--all", action="store_true")
    c = sp.add_parser("cancel"); c.add_argument("exps", nargs="*")
    a = ap.parse_args()
    if a.cmd == "submit": cmd_submit(a)
    elif a.cmd == "worker": cmd_worker(a)
    elif a.cmd == "run": cmd_submit(a); cmd_worker(a)
    elif a.cmd == "status": cmd_status(a)
    elif a.cmd == "cancel": print("cancelled:", Q.Queue().cancel(a.exps or None))


if __name__ == "__main__":
    main()

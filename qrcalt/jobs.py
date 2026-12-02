"""Persistent, multi-process job queue (single host).  State: queue/queue.json guarded by an flock'ed lock file.

 job: {id, exp, force_new, priority, seq, resource(gpu|cpu), status, attempts, gpu, worker, pid, submitted, started, finished, rc, note}
 status: pending -> running -> done | failed | cancelled
Order of execution: (priority, seq) -> jobs submitted later wait behind earlier ones with the same priority; running jobs are never preempted.
GPUs are leased per worker with flock (queue/gpu_<id>.lock), so two workers can never use the same GPU.
"""
from __future__ import annotations

import contextlib, datetime as dt, fcntl, json, os
from pathlib import Path

from . import config, runs


def now(): return dt.datetime.now().isoformat(timespec="seconds")
def qdir() -> Path: return Path(os.environ.get("QR_QUEUE_DIR", "queue"))


def pid_alive(pid) -> bool:
    try: os.kill(int(pid), 0); return True
    except (OSError, TypeError, ValueError): return False


class Queue:
    def __init__(self):
        self.dir = qdir(); self.dir.mkdir(parents=True, exist_ok=True)
        self.file, self.lockfile = self.dir / "queue.json", self.dir / ".queue.lock"

    @contextlib.contextmanager
    def locked(self):
        with open(self.lockfile, "a+") as lf:
            fcntl.flock(lf, fcntl.LOCK_EX)
            st = json.load(open(self.file)) if self.file.exists() else {"next_seq": 1, "jobs": []}
            yield st
            tmp = str(self.file) + ".tmp"
            json.dump(st, open(tmp, "w"), indent=1); os.replace(tmp, self.file)

    def snapshot(self) -> list:
        with self.locked() as st: return list(st["jobs"])

    # -------------------------------------------------------------- submit
    def submit(self, exps, force_new=False, priority=None, check_data=True) -> list[tuple[str, str]]:
        """Queue experiments. Skips ones that are already pending/running, or complete (unless force_new)."""
        all_exps, out = config.experiments(), []
        todo = []
        for e in exps:
            if e not in all_exps: out.append((e, "unknown experiment")); continue
            cfg = config.resolve(e)
            if check_data:
                from . import data
                if not data.dataset_is_current(cfg["experiment"]["dataset"]):
                    out.append((e, f"skipped: dataset '{cfg['experiment']['dataset']}' missing or built with another split "
                                   f"(python -m qrcalt.data build {cfg['experiment']['dataset']} --rebuild)")); continue
            if runs.peek(e, config.config_hash(cfg), config.eval_hash(cfg), force_new) == "skip":
                out.append((e, "skipped: already complete (use --force-new)")); continue
            todo.append(e)
        with self.locked() as st:
            active = {j["exp"] for j in st["jobs"] if j["status"] in ("pending", "running")}
            for e in todo:
                if e in active: out.append((e, "skipped: already queued or running")); continue
                seq = st["next_seq"]; st["next_seq"] += 1
                st["jobs"].append({"id": f"j{seq:05d}", "exp": e, "force_new": bool(force_new),
                                   "priority": all_exps[e]["priority"] if priority is None else priority, "seq": seq,
                                   "resource": "gpu" if all_exps[e]["kind"] == "model" else "cpu", "status": "pending",
                                   "attempts": 0, "force_launched": False, "gpu": None, "worker": None, "pid": None, "submitted": now(),
                                   "started": None, "finished": None, "rc": None, "note": ""})
                active.add(e); out.append((e, "queued"))
        return out

    # --------------------------------------------------------------- claim
    def claim(self, resource, worker, gpu=None):
        with self.locked() as st:
            busy = {j["exp"] for j in st["jobs"] if j["status"] == "running"}
            c = [j for j in st["jobs"] if j["status"] == "pending" and j["resource"] == resource and j["exp"] not in busy]
            if not c: return None
            j = min(c, key=lambda j: (j["priority"], j["seq"]))
            j.update(status="running", worker=worker, gpu=gpu, started=now(), finished=None, rc=None, pid=None)
            j["attempts"] += 1
            return dict(j)

    def update(self, job_id, **kw):
        with self.locked() as st:
            for j in st["jobs"]:
                if j["id"] == job_id: j.update(kw)

    def finish(self, job_id, rc, retries, interrupted=False):
        with self.locked() as st:
            for j in st["jobs"]:
                if j["id"] != job_id: continue
                j.update(rc=rc, pid=None, worker=None, gpu=None)
                if interrupted:
                    j.update(status="pending", attempts=max(0, j["attempts"] - 1), note="interrupted; will resume")
                elif rc == 0:
                    j.update(status="done", finished=now(), note="")
                elif rc == 3:
                    j.update(status="done", finished=now(), note="already running elsewhere")
                elif j["attempts"] < 1 + retries:
                    j.update(status="pending", note=f"failed rc={rc}; retry {j['attempts']}/{retries} (resumes the unfinished run)")
                else:
                    j.update(status="failed", finished=now(), note=f"failed rc={rc} after {j['attempts']} attempts")
                return dict(j)

    # ---------------------------------------------------- housekeeping/CLI
    def requeue_stale(self, grace=30) -> list[str]:
        """running jobs whose worker died and whose run is not actually running anymore go back to pending."""
        fixed = []
        with self.locked() as st:
            for j in st["jobs"]:
                if j["status"] != "running": continue
                wpid = int(str(j["worker"]).rsplit(":", 1)[-1]) if j["worker"] else None
                age = (dt.datetime.now() - dt.datetime.fromisoformat(j["started"])).total_seconds()
                if age > grace and not pid_alive(wpid) and not runs.is_running(j["exp"]):
                    j.update(status="pending", worker=None, pid=None, gpu=None, note="worker died; requeued (will resume)")
                    fixed.append(j["exp"])
        return fixed

    def cancel(self, exps=None) -> list[str]:
        out = []
        with self.locked() as st:
            for j in st["jobs"]:
                if j["status"] == "pending" and (exps is None or j["exp"] in exps):
                    j.update(status="cancelled", finished=now()); out.append(j["exp"])
        return out

    def counts(self):
        with self.locked() as st:
            c = {}
            for j in st["jobs"]: c[j["status"]] = c.get(j["status"], 0) + 1
            return c


# ------------------------------------------------------------------- GPU leases
def lease_gpu(gpu):
    """Exclusive lease on a GPU id for this process (released when the process exits). None if held by another worker."""
    qdir().mkdir(parents=True, exist_ok=True)
    f = open(qdir() / f"gpu_{gpu}.lock", "a+")
    try: fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError: f.close(); return None
    f.seek(0); f.truncate(); f.write(str(os.getpid())); f.flush()
    return f


def gpu_holder(gpu):
    p = qdir() / f"gpu_{gpu}.lock"
    if not p.exists(): return None
    f = open(p, "a+")
    try: fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB); fcntl.flock(f, fcntl.LOCK_UN); return None
    except BlockingIOError: f.seek(0); return f.read().strip() or "?"
    finally: f.close()

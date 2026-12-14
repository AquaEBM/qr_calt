"""Persistent, multi-process job queue (single host).  State: queue/queue.json guarded by an flock'ed lock file.

 job: {id, exp, tests, priority, seq, status, attempts, gpu, worker, pid, submitted, started, finished, rc, note}
 status: pending -> running -> done | failed | cancelled
Order of execution: (priority, seq).  Running jobs are never preempted; an experiment runs in at most one process at a time.
A job reads its experiment folder when it starts, so edits made while it waits in the queue apply.
"""
from __future__ import annotations

import contextlib, datetime as dt, fcntl, json, os
from pathlib import Path

from . import config, experiment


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

    def submit(self, exps, tests=True, priority=1) -> list[tuple[str, str]]:
        out, ok = [], []
        for e in exps:
            try: config.load(e)                                   # validate now: errors surface at submit time
            except config.ConfigError as err: out.append((e, f"skipped: {err}")); continue
            ok.append(e)
        with self.locked() as st:
            key = lambda j: (j["exp"], j["tests"])
            active = {key(j) for j in st["jobs"] if j["status"] in ("pending", "running")}
            for e in ok:
                job = {"exp": e, "tests": bool(tests)}
                if key(job) in active: out.append((e, "skipped: already queued or running")); continue
                seq = st["next_seq"]; st["next_seq"] += 1
                st["jobs"].append({"id": f"j{seq:05d}", **job, "priority": priority, "seq": seq, "status": "pending",
                                   "attempts": 0, "gpu": None, "worker": None, "pid": None, "submitted": now(), "started": None,
                                   "finished": None, "rc": None, "note": ""})
                active.add(key(job)); out.append((e, "queued"))
        return out

    def claim(self, worker, gpu=None):
        with self.locked() as st:
            busy = {j["exp"] for j in st["jobs"] if j["status"] == "running"}
            c = [j for j in st["jobs"] if j["status"] == "pending" and j["exp"] not in busy]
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
                    j.update(status="pending", note=f"failed rc={rc}; retry {j['attempts']}/{retries} (resumes)")
                else:
                    j.update(status="failed", finished=now(), note=f"failed rc={rc} after {j['attempts']} attempts")
                return dict(j)

    def requeue_stale(self, grace=30) -> list[str]:
        """running jobs whose worker died and whose experiment is not actually running anymore go back to pending."""
        fixed = []
        with self.locked() as st:
            for j in st["jobs"]:
                if j["status"] != "running": continue
                wpid = int(str(j["worker"]).rsplit(":", 1)[-1]) if j["worker"] else None
                age = (dt.datetime.now() - dt.datetime.fromisoformat(j["started"])).total_seconds()
                if age > grace and not pid_alive(wpid) and not experiment.is_running(j["exp"]):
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

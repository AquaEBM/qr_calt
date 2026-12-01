"""Run registry: one timestamped directory per run under runs/, results/, logs/ and reports/.

  <dir>/<experiment>/<YYYY-MM-DD_HH-MM>/            (same timestamp in all four trees)
  runs/<experiment>/index.json                       [{timestamp, config_hash, created}]
  runs/<experiment>/<ts>/status.json                 {train_done, eval_done, eval_hash, ...}

resolve_run(): same config hash + finished -> skip; same hash + unfinished -> resume that directory; otherwise new run.
"""
from __future__ import annotations

import contextlib, datetime as dt, fcntl, json, os, sys
from dataclasses import dataclass
from pathlib import Path

TREES = ("runs", "results", "logs", "reports")


def tree(kind: str) -> Path:
    return Path(os.environ.get(f"QR_{kind.upper()}_DIR", kind))


def run_dir(kind: str, exp: str, ts: str) -> Path:
    return tree(kind) / exp / ts


@dataclass
class Run:
    exp: str
    ts: str
    action: str            # new | resume | skip
    config_hash: str

    def dir(self, kind): return run_dir(kind, self.exp, self.ts)
    @property
    def status(self): return read_status(self.exp, self.ts)


def _index_path(exp): return tree("runs") / exp / "index.json"
def _status_path(exp, ts): return run_dir("runs", exp, ts) / "status.json"


def load_index(exp) -> list:
    p = _index_path(exp)
    return json.load(open(p)) if p.exists() else []


def read_status(exp, ts) -> dict:
    p = _status_path(exp, ts)
    return json.load(open(p)) if p.exists() else {}


def update_status(exp, ts, **kw):
    st = read_status(exp, ts); st.update(kw)
    tmp = str(_status_path(exp, ts)) + ".tmp"
    json.dump(st, open(tmp, "w"), indent=1); os.replace(tmp, _status_path(exp, ts))


def is_complete(st: dict, eval_h: str | None = None) -> bool:
    ok = bool(st.get("train_done") and st.get("eval_done"))
    return ok and (eval_h is None or st.get("eval_hash") == eval_h)


@contextlib.contextmanager
def _lock(exp):
    d = tree("runs") / exp; d.mkdir(parents=True, exist_ok=True)
    with open(d / ".lock", "w") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        try: yield
        finally: fcntl.flock(f, fcntl.LOCK_UN)


def acquire_run_lock(exp):
    """Exclusive, non-blocking lock held for the whole duration of a run (released automatically if the process dies).
    Returns the open file (keep a reference!) or None when another process is already running this experiment."""
    d = tree("runs") / exp; d.mkdir(parents=True, exist_ok=True)
    f = open(d / ".run.lock", "a+")
    try:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        f.close(); return None
    f.seek(0); f.truncate(); f.write(str(os.getpid())); f.flush()
    return f


def is_running(exp) -> bool:
    f = acquire_run_lock(exp)
    if f is None: return True
    f.close(); return False


def _match(exp, cfg_hash):
    """Latest index entry with this config hash (or None)."""
    for ent in reversed(load_index(exp)):
        if ent["config_hash"] == cfg_hash:
            return ent
    return None


def peek(exp, cfg_hash, eval_h, force_new=False) -> str:
    """What resolve_run would do, without touching anything: new | resume | skip."""
    ent = None if force_new else _match(exp, cfg_hash)
    if ent is None: return "new"
    return "skip" if is_complete(read_status(exp, ent["timestamp"]), eval_h) else "resume"


def resolve_run(exp, cfg_hash, eval_h, force_new=False) -> Run:
    with _lock(exp):
        ent = None if force_new else _match(exp, cfg_hash)
        if ent is not None:
            ts = ent["timestamp"]
            act = "skip" if is_complete(read_status(exp, ts), eval_h) else "resume"
            return Run(exp, ts, act, cfg_hash)
        base = dt.datetime.now().strftime("%Y-%m-%d_%H-%M")
        ts, n = base, 1
        while run_dir("runs", exp, ts).exists():
            n += 1; ts = f"{base}_{n}"
        for k in ("runs", "results", "logs"):
            run_dir(k, exp, ts).mkdir(parents=True, exist_ok=True)
        idx = load_index(exp)
        idx.append({"timestamp": ts, "config_hash": cfg_hash, "created": dt.datetime.now().isoformat(timespec="seconds")})
        json.dump(idx, open(_index_path(exp), "w"), indent=1)
        update_status(exp, ts, config_hash=cfg_hash, train_done=False, eval_done=False, eval_hash=None,
                      started=dt.datetime.now().isoformat(timespec="seconds"), finished=None)
        return Run(exp, ts, "new", cfg_hash)


def list_runs(exp) -> list[dict]:
    out = []
    for ent in load_index(exp):
        st = read_status(exp, ent["timestamp"])
        out.append({**ent, "train_done": st.get("train_done"), "eval_done": st.get("eval_done"),
                    "complete": is_complete(st), "finished": st.get("finished")})
    return out


def latest_complete(exp, ts: str | None = None) -> str | None:
    """Timestamp of a completed run (the given one, else the most recent)."""
    for ent in reversed(load_index(exp)):
        if ts in (None, ent["timestamp"]) and is_complete(read_status(exp, ent["timestamp"])):
            return ent["timestamp"]
    return None


class _Tee:
    def __init__(self, a, b): self.a, self.b = a, b
    def write(self, s): self.a.write(s); self.b.write(s); self.b.flush(); return len(s)
    def flush(self): self.a.flush(); self.b.flush()
    def isatty(self): return False
    def __getattr__(self, k): return getattr(self.a, k)


def start_logging(run: Run, name="run.log"):
    f = open(run.dir("logs") / name, "a", buffering=1)
    f.write(f"\n===== {dt.datetime.now().isoformat(timespec='seconds')}  {run.exp}/{run.ts}  action={run.action} =====\n")
    sys.stdout, sys.stderr = _Tee(sys.__stdout__, f), _Tee(sys.__stderr__, f)

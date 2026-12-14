"""Running one experiment: state/hash handling, locking, logging, build -> train -> (tests)."""
from __future__ import annotations

import contextlib, fcntl, json, os, shutil, sys, datetime as dt
from pathlib import Path

from . import builder, config, storage


def out_dir(name: str) -> Path: return config.outputs_dir() / name
def _status_path(name): return out_dir(name) / "status.json"


def read_status(name: str) -> dict:
    p = _status_path(name)
    return json.loads(p.read_text()) if p.exists() else {}


def update_status(name: str, **kw):
    st = read_status(name); st.update(kw)
    out_dir(name).mkdir(parents=True, exist_ok=True)
    tmp = str(_status_path(name)) + ".tmp"
    Path(tmp).write_text(json.dumps(st, indent=1)); os.replace(tmp, _status_path(name))


def acquire_lock(name: str):
    """Exclusive non-blocking lock for the whole run (released when the process dies). None if the experiment is running elsewhere."""
    out_dir(name).mkdir(parents=True, exist_ok=True)
    f = open(out_dir(name) / ".run.lock", "a+")
    try: fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError: f.close(); return None
    f.seek(0); f.truncate(); f.write(str(os.getpid())); f.flush()
    return f


def is_running(name: str) -> bool:
    f = acquire_lock(name)
    if f is None: return True
    f.close(); return False


class _Tee:
    def __init__(self, a, b): self.a, self.b = a, b
    def write(self, s): self.a.write(s); self.b.write(s); self.b.flush(); return len(s)
    def flush(self): self.a.flush(); self.b.flush()
    def isatty(self): return False
    def __getattr__(self, k): return getattr(self.a, k)


def start_logging(name: str):
    (out_dir(name) / "logs").mkdir(parents=True, exist_ok=True)
    f = open(out_dir(name) / "logs" / "run.log", "a", buffering=1)
    f.write(f"\n===== {dt.datetime.now().isoformat(timespec='seconds')}  {name} =====\n")
    sys.stdout, sys.stderr = _Tee(sys.__stdout__, f), _Tee(sys.__stderr__, f)


def _wipe(name: str, *subdirs):
    for s in subdirs: shutil.rmtree(out_dir(name) / s, ignore_errors=True)
    if "results" in subdirs: shutil.rmtree(config.results_dir() / name, ignore_errors=True)


def sync_state(cfg: dict) -> dict:
    """Continue what is unchanged, restart what changed (data hash -> everything, training hash -> training + results)."""
    name, h, st = cfg["name"], cfg["hashes"], read_status(cfg["name"])
    if st.get("data_hash") != h["data"]:
        if st: print("data configuration changed: rebuilding the datasets and retraining", flush=True)
        _wipe(name, "data", "tokenized", "train", "results")
        update_status(name, data_hash=h["data"], train_hash=h["train"], train_done=False)
    elif st.get("train_hash") != h["train"]:
        print("model/training configuration changed: retraining", flush=True)
        _wipe(name, "tokenized", "train", "results")
        update_status(name, train_hash=h["train"], train_done=False)
    return read_status(name)


def ensure_portion(cfg: dict, portion: str, chunks: list, expect_hash: str, pools=None):
    d = builder.portion_dir(cfg["name"], portion)
    if storage.exists(d) and storage.read_meta(d)["hash"] == expect_hash: return
    shutil.rmtree(d, ignore_errors=True)
    builder.build_portion(cfg, portion, chunks, (cfg["train"].get("build_procs") or None), pools)


def build_train_eval(cfg: dict):
    from .sources import Pools
    pools = Pools(cfg)
    for p in ("train", "eval"):
        ensure_portion(cfg, p, cfg["portions"][p], cfg["hashes"]["data"], pools)


def run(name: str, tests=True) -> int:
    """Build the data, train, (unless tests=False) run the test portions. Whatever is unchanged / already done is not repeated."""
    cfg = config.load(name)
    lock = acquire_lock(name)
    if lock is None:
        print(f"{name} is already running in another process"); return 3
    start_logging(name)
    (out_dir(name) / "resolved.json").write_text(json.dumps(cfg, indent=1))
    print(f"{name}: data {cfg['hashes']['data']} train {cfg['hashes']['train']}", flush=True)
    st = sync_state(cfg)
    build_train_eval(cfg)
    if not st.get("train_done"):
        from .training import train
        train(cfg)
        update_status(name, train_done=True)
    if tests:
        from .testing import run_tests
        run_tests(cfg)
    print("done:", name, flush=True)
    return 0

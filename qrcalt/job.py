"""Internal: executes ONE queued job (train -> evaluate) with config-hash based run management.

Not meant to be called by hand - workers start it as `python -m qrcalt.job --exp NAME [--force-new]`
(`scheduler.py submit` -> `scheduler.py worker` is the interface). Exit code 3 = the experiment is already running elsewhere.

  same config hash, completed   -> skipped          same hash, unfinished -> that run directory is resumed (checkpoint, same W&B run)
  anything else                 -> new run in a timestamped directory
"""
import argparse, datetime as dt, json, sys

from . import config, runs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True); ap.add_argument("--force-new", action="store_true")
    a = ap.parse_args()
    cfg = config.resolve(a.exp)
    h, eh = config.config_hash(cfg), config.eval_hash(cfg)
    from . import data
    data.check_dataset(cfg["experiment"]["dataset"])     # refuse stale/missing data before any run directory is created
    lock = runs.acquire_run_lock(a.exp)                  # one process per experiment at a time
    if lock is None:
        print(f"{a.exp} is already running in another process; not starting a second one"); sys.exit(3)
    run = runs.resolve_run(a.exp, h, eh, a.force_new)
    runs.start_logging(run)
    print(f"{run.exp}/{run.ts}: {run.action} (config hash {h})")
    if run.action == "skip":
        print("same configuration already completed; use --force-new to train again"); return
    json.dump(cfg, open(run.dir("runs") / "config.json", "w"), indent=1)      # resolved config next to the run and its results
    json.dump(cfg, open(run.dir("results") / "config.json", "w"), indent=1)
    if cfg["kind"] == "baseline":
        from .evaluation import baseline; baseline(cfg, run)
    else:
        if not run.status.get("train_done"):
            from .training import train; train(cfg, run)
        from .evaluation import evaluate; evaluate(cfg, run)
    runs.update_status(run.exp, run.ts, finished=dt.datetime.now().isoformat(timespec="seconds"))
    print("run complete:", run.exp, run.ts)


if __name__ == "__main__":
    main()

"""Run one experiment (train -> evaluate), with config-hash based run management.

  python run.py --exp base_v3_m0                # new run, or resume the unfinished run with the same config, or skip if finished
  python run.py --exp base_v3_m0 --force-new    # always start a fresh timestamped run
  python run.py --exp base_v3_m0 --status       # what would happen, without doing it
  python run.py --list [--exp NAME]             # all runs and their status
Use CUDA_VISIBLE_DEVICES=<id> to pick the GPU (the scheduler does this). Exit code 3 = already running elsewhere.
"""
import argparse, datetime as dt, json, sys

from qrcalt import config, runs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp"); ap.add_argument("--force-new", action="store_true")
    ap.add_argument("--status", action="store_true"); ap.add_argument("--list", action="store_true")
    a = ap.parse_args()
    if a.list:
        for e in ([a.exp] if a.exp else list(config.experiments())):
            for r in runs.list_runs(e):
                print(f"{e:<24} {r['timestamp']:<18} hash={r['config_hash']} train={r['train_done']} eval={r['eval_done']} complete={r['complete']}")
        return
    cfg = config.resolve(a.exp)
    h, eh = config.config_hash(cfg), config.eval_hash(cfg)
    if a.status:
        print(a.exp, "->", runs.peek(a.exp, h, eh, a.force_new), f"(config hash {h})"); return
    from qrcalt import data
    data.check_dataset(cfg["experiment"]["dataset"])     # refuse stale/missing data before any run directory is created
    lock = runs.acquire_run_lock(a.exp)            # one process per experiment at a time (scheduler or manual)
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
        from qrcalt.evaluation import baseline; baseline(cfg, run)
    else:
        if not run.status.get("train_done"):
            from qrcalt.training import train; train(cfg, run)
        from qrcalt.evaluation import evaluate; evaluate(cfg, run)
    runs.update_status(run.exp, run.ts, finished=dt.datetime.now().isoformat(timespec="seconds"))
    print("run complete:", run.exp, run.ts)


if __name__ == "__main__":
    main()

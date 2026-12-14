import datetime as dt, signal, stat, sys
sys.path.insert(0, ".")
import pytest
from conftest import SMALL, write_exp
import scheduler
from qrcalt import config, experiment, jobs


@pytest.fixture
def q(env):
    for n in ("a", "b", "c"): write_exp(env, n, **SMALL)
    return jobs.Queue()


def test_submit_dedupe_validate_and_order(q, env):
    write_exp(env, "broken", **{**SMALL, "experiment": {"qr": {"version": 99}}})
    out = dict(q.submit(["b", "a", "nope", "broken"]))
    assert out["b"] == "queued" and out["nope"].startswith("skipped") and "1-40" in out["broken"]
    assert q.submit(["a"])[0][1].startswith("skipped: already queued")
    assert q.submit(["a"], tests=False)[0][1] == "queued"                      # a train-only job is a different job
    assert q.claim("w:1", "0")["exp"] == "b"
    q.submit(["c"], priority=0)
    assert q.claim("w:1", "1")["exp"] == "c"
    assert q.claim("w:1", "2")["exp"] == "a" and q.claim("w:1", "3") is None   # the second job of 'a' waits: one process per experiment


def test_finish_retry_and_giveup(q):
    q.submit(["a"])
    for attempt in (1, 2, 3):
        j = q.claim("w:1", "0"); assert j["attempts"] == attempt
        assert q.finish(j["id"], 1, retries=2)["status"] == ("pending" if attempt < 3 else "failed")
    q.submit(["b", "c"]); j = q.claim("w:1", "0")
    assert q.finish(j["id"], 0, 2)["status"] == "done"
    j = q.claim("w:1", "0"); r = q.finish(j["id"], -15, 2, interrupted=True)
    assert r["status"] == "pending" and r["attempts"] == 0


def test_stale_requeue_and_cancel(q):
    q.submit(["a", "b"])
    j = q.claim("w:999999", "0")
    with q.locked() as st:
        for x in st["jobs"]: x["started"] = (dt.datetime.now() - dt.timedelta(minutes=5)).isoformat(timespec="seconds")
    lock = experiment.acquire_lock(j["exp"])
    assert q.requeue_stale() == []
    lock.close()
    assert q.requeue_stale() == [j["exp"]]
    assert q.cancel(["b"]) == ["b"] and q.counts()["cancelled"] == 1


def cli(monkeypatch, *argv):
    monkeypatch.setattr(sys, "argv", ["scheduler.py", *argv]); scheduler.main()


def test_cli_submit_status_cancel(q, capsys, monkeypatch):
    cli(monkeypatch, "submit", "a", "b", "--priority", "0"); out = capsys.readouterr().out
    assert out.count("queued") == 2
    cli(monkeypatch, "submit", "nope", "a"); out = capsys.readouterr().out
    assert "unknown experiment" in out and "already queued" in out
    cli(monkeypatch, "submit", "c", "--no-test"); capsys.readouterr()
    cli(monkeypatch, "status"); out = capsys.readouterr().out
    assert "train+tests" in out and " train gpu=" in out and "pending=3" in out
    assert sorted(j["tests"] for j in jobs.Queue().snapshot()) == [False, True, True]
    cli(monkeypatch, "cancel", "a"); assert "cancelled: ['a']" in capsys.readouterr().out
    cli(monkeypatch, "cancel"); assert "cancelled: ['b', 'c']" in capsys.readouterr().out
    with pytest.raises(SystemExit): cli(monkeypatch, "submit")


def test_worker_runs_jobs_concurrently_and_retries(q, tmp_path, monkeypatch):
    """The real worker loop, with a stub standing in for `python -m qrcalt.job` (sleeps, logs, fails for experiment c)."""
    log = tmp_path / "log.txt"
    stub = tmp_path / "py"
    stub.write_text(f"""#!/bin/sh
exp=""; while [ $# -gt 0 ]; do if [ "$1" = "--exp" ]; then exp=$2; fi; shift; done
echo "$exp start $(date +%s.%N)" >> {log}; sleep 0.6; echo "$exp end $(date +%s.%N)" >> {log}
if [ "$exp" = "c" ]; then exit 1; fi; exit 0
""")
    stub.chmod(stub.stat().st_mode | stat.S_IEXEC)
    monkeypatch.setattr(sys, "executable", str(stub))
    monkeypatch.setattr(config, "load_scheduler", lambda: {"gpus": [0], "retries": 2, "poll_seconds": 0.05})
    old = [signal.getsignal(s) for s in (signal.SIGINT, signal.SIGTERM)]
    q.submit(["a", "b", "c"])
    try: cli(monkeypatch, "worker", "--gpus", "0,0")
    finally:
        for s, h in zip((signal.SIGINT, signal.SIGTERM), old): signal.signal(s, h)
    jobs_ = {j["exp"]: j for j in q.snapshot()}
    assert jobs_["a"]["status"] == jobs_["b"]["status"] == "done" and jobs_["a"]["attempts"] == 1
    assert jobs_["c"]["status"] == "failed" and jobs_["c"]["attempts"] == 3                 # failed jobs are retried, then given up
    ev = {}
    for line in log.read_text().splitlines():
        e, what, t = line.split(); ev.setdefault(e, {}).setdefault(what, []).append(float(t))
    assert ev["a"]["start"][0] < ev["b"]["end"][0] and ev["b"]["start"][0] < ev["a"]["end"][0]    # a and b shared the two slots
    assert len(ev["c"]["start"]) == 3

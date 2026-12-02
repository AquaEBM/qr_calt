import datetime as dt, os, sys
sys.path.insert(0, ".")
import pytest
from qrcalt import jobs, runs


@pytest.fixture
def q(tmp_path, monkeypatch):
    monkeypatch.setenv("QR_QUEUE_DIR", str(tmp_path / "queue"))
    monkeypatch.setenv("QR_RUNS_DIR", str(tmp_path / "runs"))
    monkeypatch.delenv("QR_CONFIG_DIR", raising=False)
    return jobs.Queue()


def test_submit_dedupe_and_order(q):
    out = dict(q.submit(["sens_M", "base_v3_m0", "auto_v3", "nope"], check_data=False))
    assert out["nope"].startswith("unknown") and out["base_v3_m0"] == "queued"
    assert q.submit(["base_v3_m0"], check_data=False)[0][1].startswith("skipped: already queued")
    first = q.claim("gpu", "w:1", "0")
    assert first["exp"] == "base_v3_m0" or first["exp"] == "sens_M"      # priority 1 before auto_v3 (priority 2)
    q.submit(["da_flip_v3_m0"], priority=0, check_data=False)                               # urgent job jumps ahead of pending ones
    assert q.claim("gpu", "w:1", "1")["exp"] == "da_flip_v3_m0"


def test_resources_and_single_run_per_experiment(q):
    q.submit(["baseline_v3_L_m0", "base_v3_m0"], check_data=False)
    assert q.claim("cpu", "w:1")["exp"] == "baseline_v3_L_m0"
    assert q.claim("cpu", "w:1") is None                                  # nothing else for cpu
    assert q.claim("gpu", "w:1", "0")["exp"] == "base_v3_m0"
    assert q.claim("gpu", "w:1", "1") is None


def test_finish_retry_and_giveup(q):
    q.submit(["base_v3_m0"], check_data=False)
    for attempt in (1, 2, 3):
        j = q.claim("gpu", "w:1", "0"); assert j["attempts"] == attempt
        r = q.finish(j["id"], 1, retries=2)
        assert r["status"] == ("pending" if attempt < 3 else "failed")
    q.submit(["sens_L"], check_data=False); j = q.claim("gpu", "w:1", "0")
    assert q.finish(j["id"], 0, 2)["status"] == "done"
    q.submit(["maskcls_v3"], check_data=False); j = q.claim("gpu", "w:1", "0")
    r = q.finish(j["id"], -15, 2, interrupted=True)
    assert r["status"] == "pending" and r["attempts"] == 0


def test_stale_requeue_and_cancel(q):
    q.submit(["base_v3_m0", "sens_L"], check_data=False)
    j = q.claim("gpu", "w:999999", "0")                                   # worker pid that does not exist
    with q.locked() as st:                                                # pretend the claim is old
        for x in st["jobs"]:
            x["started"] = (dt.datetime.now() - dt.timedelta(minutes=5)).isoformat(timespec="seconds")
    lock = runs.acquire_run_lock(j["exp"])                                # run still alive -> NOT stale
    assert q.requeue_stale() == []
    lock.close()                                                          # run gone -> requeued
    assert q.requeue_stale() == [j["exp"]]
    assert q.cancel(["sens_L"]) == ["sens_L"] and q.counts()["cancelled"] == 1


def test_gpu_lease_is_exclusive(q):
    a = jobs.lease_gpu("0"); assert a is not None
    assert jobs.lease_gpu("0") is None and jobs.gpu_holder("0") == str(os.getpid())
    a.close(); b = jobs.lease_gpu("0"); assert b is not None; b.close()

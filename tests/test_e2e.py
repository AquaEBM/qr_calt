"""Training and inference end to end on a tiny model (CPU is enough). Needs torch, transformers and calt."""
import copy, json, sys
sys.path.insert(0, ".")
import pytest
pytest.importorskip("torch"); pytest.importorskip("transformers"); pytest.importorskip("calt")
from conftest import SMALL, write_exp
from qrcalt import config, experiment

MODEL = dict(num_encoder_layers=1, num_encoder_heads=2, num_decoder_layers=1, num_decoder_heads=2, d_model=32, encoder_ffn_dim=64, decoder_ffn_dim=64)
TRAIN = dict(learning_rate=1e-3, lr_scheduler_type="linear", warmup_ratio=0.0, optimizer="adamw_torch", batch_size=8, num_train_epochs=1, bf16=False,
             num_workers=0, eval_steps=10, save_steps=10, logging_steps=5, eval_batch_size=16, build_procs=1, wandb={"enabled": False})


def tiny(env, name="e2e", task="decode"):
    s = copy.deepcopy(SMALL); s["model"], s["train"] = dict(MODEL), dict(TRAIN)
    s["experiment"]["task"] = task
    if task == "classify_mask": s["data"]["aliases"]["input"]["m0"] = {"mask": "uniform"}
    write_exp(env, name, **s); return s


def log_of(name): return (experiment.out_dir(name) / "logs" / "run.log").read_text()
def results(name): return config.results_dir() / name
def result(name, portion): return json.loads((results(name) / f"{portion}.json").read_text())


def test_decode_train_test_resume_and_rerun(env, streams):
    spec = tiny(env)
    assert experiment.run("e2e", tests=False) == 0                                 # train only
    final = experiment.out_dir("e2e") / "train" / "final"
    assert final.is_dir() and any(final.iterdir()) and not results("e2e").exists()
    stamp = {f.name: f.stat().st_mtime_ns for f in final.iterdir()}

    assert experiment.run("e2e") == 0                                              # submitted again in full: only the tests run, no retraining
    assert {f.name: f.stat().st_mtime_ns for f in final.iterdir()} == stamp
    r = result("e2e", "clean")
    assert r["metric"] == "exact_match" and r["n"] == 30 and 0 <= r["success"] <= 1 and r["chunks"][0]["name"] == "clean"
    clean_stamp = (results("e2e") / "clean.json").stat().st_mtime_ns
    assert experiment.run("e2e") == 0                                              # nothing changed: nothing is retrained or re-tested
    assert {f.name: f.stat().st_mtime_ns for f in final.iterdir()} == stamp
    assert (results("e2e") / "clean.json").stat().st_mtime_ns == clean_stamp
    assert "up to date" in log_of("e2e")

    spec["tests"]["portions"]["extra"] = [{"name": "extra", "input": "m0", "target": "tr", "count": 12}]
    write_exp(env, "e2e", **spec)                                                  # a new test portion: only it runs, training is untouched
    assert experiment.run("e2e") == 0
    assert result("e2e", "extra")["n"] == 12
    assert (results("e2e") / "clean.json").stat().st_mtime_ns == clean_stamp
    assert {f.name: f.stat().st_mtime_ns for f in final.iterdir()} == stamp

    import shutil
    shutil.rmtree(final); experiment.update_status("e2e", train_done=False)        # an interrupted training resumes from its checkpoint
    assert experiment.run("e2e", tests=False) == 0 and final.is_dir()
    assert not [l for l in log_of("e2e").splitlines() if l.startswith("resuming from")][-1].endswith("scratch")


def test_runs_are_exclusive(env, streams):
    tiny(env)
    lock = experiment.acquire_lock("e2e")
    try: assert experiment.run("e2e") == 3
    finally: lock.close()


def test_config_change_retrains(env, streams):
    spec = tiny(env); assert experiment.run("e2e") == 0
    first = (experiment.out_dir("e2e") / "train" / "final").stat().st_mtime_ns
    spec["train"]["learning_rate"] = 5e-4; write_exp(env, "e2e", **spec)
    assert experiment.run("e2e") == 0 and "training configuration changed" in log_of("e2e")
    assert (experiment.out_dir("e2e") / "train" / "final").stat().st_mtime_ns != first


def test_classify_mask_task(env, streams):
    tiny(env, "cls", "classify_mask")
    assert experiment.run("cls", tests=True) == 0
    from qrcalt.tokens import MaskClassifier
    m = MaskClassifier.from_pretrained(str(experiment.out_dir("cls") / "train" / "final"))
    assert m.head.out_features == 8
    r = result("cls", "clean")
    assert r["metric"] == "accuracy" and r["n"] == 30 and 0 <= r["success"] <= 1


def test_wandb_syncs_online_by_default(env, monkeypatch):
    import types
    from qrcalt import training
    monkeypatch.setitem(sys.modules, "wandb", types.ModuleType("wandb"))
    cfg = config.load(tiny_name(env))
    out = experiment.out_dir("e2e") / "train"; out.mkdir(parents=True)
    for key in ("WANDB_MODE", "WANDB_RUN_ID", "WANDB_DIR"): monkeypatch.delenv(key, raising=False)
    assert training._wandb(cfg, {"wandb": {"enabled": True, "project": "p"}}, out) is True
    assert __import__("os").environ["WANDB_MODE"] == "online" and __import__("os").environ["WANDB_PROJECT"] == "p"
    assert training._wandb(cfg, {"wandb": {"enabled": False}}, out) is False
    training._wandb(cfg, {"wandb": {"enabled": True, "mode": "offline"}}, out)
    assert __import__("os").environ["WANDB_MODE"] == "offline"


def tiny_name(env): tiny(env); return "e2e"

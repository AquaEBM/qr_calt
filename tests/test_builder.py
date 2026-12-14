import hashlib, sys
sys.path.insert(0, ".")
import numpy as np, pytest
from conftest import make_cfg, qr_bits
from qrcalt import builder, config, experiment, layout as L, sources, storage
from qrcalt.tokenization import TokenIds, tokenize_inputs, tokenize_targets


def test_build_storage_roundtrip_and_disjointness(env):
    cfg = make_cfg(env)
    experiment.build_train_eval(cfg)
    tr, ev = (storage.Portion(builder.portion_dir("x", p)) for p in ("train", "eval"))
    assert len(tr) == 200 and len(ev) == 20 and tr.inputs.shape == (200, -(-25 * 25 // 8))
    assert [len(p) for p in (tr, ev)] == [sum(c["count"] for c in cfg["portions"][k]) for k in ("train", "eval")]
    for p in (tr, ev):
        assert not p.meta["shortage"] and sum(c["n"] for c in p.meta["chunks"]) == len(p)
    tt, et = tr.texts(), ev.texts()
    assert not set(tt) & set(et) and len(set(tt)) == 200
    assert max(map(len, tt + et)) <= cfg["cap"] and set("".join(tt + et)) <= set(cfg["charset"])
    for i in (0, 77, 199):
        assert (np.unpackbits(tr.inputs[i])[:625] == qr_bits(tt[i])).all() and tr.masks[i] == 0
    experiment.ensure_portion(cfg, "test_clean", cfg["portions"]["test"]["clean"], cfg["hashes"]["test"]["clean"])
    te = storage.Portion(builder.portion_dir("x", "test_clean")).texts()
    assert len(te) == 30 and not set(te) & (set(tt) | set(et))                 # test never overlaps what the other portions used
    assert (builder.portion_dir("x", "train") / "targets.npz").stat().st_size < 200 * 20      # compressed


def test_build_is_idempotent_and_deterministic(env, monkeypatch, tmp_path):
    cfg = make_cfg(env)
    experiment.build_train_eval(cfg)
    meta = builder.portion_dir("x", "train") / "meta.json"; stamp = meta.stat().st_mtime_ns
    experiment.build_train_eval(cfg)
    assert meta.stat().st_mtime_ns == stamp                                    # nothing is rebuilt
    first = {k: storage.Portion(builder.portion_dir("x", k)) for k in ("train", "eval")}
    monkeypatch.setenv("QR_OUTPUTS_DIR", str(tmp_path / "other"))
    experiment.build_train_eval(cfg)                                           # fresh build elsewhere
    for k, p in first.items():
        q = storage.Portion(builder.portion_dir("x", k))
        digest = lambda x: hashlib.sha256(np.ascontiguousarray(x.inputs).tobytes() + x.masks.tobytes()).hexdigest()
        assert digest(q) == digest(p) and q.texts() == p.texts()


def test_target_and_input_corruption(env):
    same = lambda g: [{"sample": {"source": "tranco", "max_length": 14, "group_id": g, "seed": 2}}]          # one group per chunk: the same targets
    def mut(s):
        s["data"]["aliases"]["target_corruption"] = {"typo": [{"type": "change", "count": 1, "per": "string", "protect": ".", "alphabet": "xyz"}]}
        s["tests"]["portions"] = {"p": [
            {"name": "clean", "input": "m0", "target": same(5), "count": 20},
            {"name": "flip5", "input": "m0", "target": same(6), "count": 20, "input_corruption": [{"type": "flip", "count": 5}]},
            {"name": "typo", "input": "m0", "target": same(7), "count": 20, "target_corruption": "typo"}]}
    cfg = make_cfg(env, mut=mut)
    experiment.build_train_eval(cfg)
    experiment.ensure_portion(cfg, "test_p", cfg["portions"]["test"]["p"], cfg["hashes"]["test"]["p"])
    p = storage.Portion(builder.portion_dir("x", "test_p")); tx = p.texts()
    assert tx[0:20] == tx[20:40]                                                # same seed -> same targets, label unchanged by input corruption
    bits = lambda i: np.unpackbits(p.inputs[i])[:625]
    assert all((bits(i) != bits(20 + i)).sum() == 5 for i in range(20))
    assert all((bits(i) == qr_bits(tx[i])).all() for i in range(20))
    for i in range(40, 60):                                                    # target corruption: label and encoded text are the corrupted one
        assert (bits(i) == qr_bits(tx[i])).all() and sum(a != b for a, b in zip(tx[i], tx[i - 40])) == 1


def test_mask_modes_and_classify_task(env):
    def mut(s):
        s["experiment"]["task"] = "classify_mask"; s["data"]["aliases"]["input"]["u"] = {"mask": "uniform"}
        s["data"]["aliases"]["input"]["pen"] = {"mask": "penalty"}
        s["data"]["train"] = [{"input": "u", "target": "tr", "count": 80}, {"input": "pen", "target": "tr", "count": 80}]
    cfg = make_cfg(env, mut=mut); experiment.build_train_eval(cfg)
    d = builder.portion_dir("x", "train"); p = storage.Portion(d)
    assert not (d / "targets.npz").exists() and p.texts() is None
    assert set(p.masks[:80].tolist()) == set(range(8)) and len(p.meta["chunks"]) == 2


def test_shortage_is_recorded(env):
    cfg = make_cfg(env, mut=lambda s: s["data"].__setitem__("train", [{"input": "m0", "target": "tr", "count": 10 ** 6}]))
    m = builder.build_portion(cfg, "train", cfg["portions"]["train"], 1, sources.Pools(cfg))
    assert m["n"] < 10 ** 6 and m["shortage"]["train/0"] == 10 ** 6 - m["n"]


# QR version / error correction / mask mode / reading order / token grouping combinations
VARIANTS = [dict(version=1, ec="L"), dict(version=3, ec="H", mask="uniform"), dict(version=7, ec="L", mask="penalty"),
            dict(version=10, ec="H", mask={0: 3, 5: 1}), dict(version=25, ec="L", order=0, group=8),
            dict(version=5, ec="M", mask=[1, 2], order=3, group=3), dict(version=40, ec="L", order=5, count=12)]


@pytest.mark.parametrize("c", VARIANTS, ids=lambda c: f"v{c['version']}{c['ec']}")
def test_qr_variants_build_and_tokenize(env, c):
    v, ec, order, group, mask = c["version"], c["ec"], c.get("order", 7), c.get("group", 4), c.get("mask", 0)
    count = c.get("count", 60)
    def mut(s):
        s["experiment"].update(qr={"version": v, "ec": ec}, reading_order=order, input_group_bits=group)
        s["data"]["aliases"]["input"]["m0"] = {"mask": mask}
        s["data"]["train"][0]["count"], s["data"]["eval"][0]["count"] = count, 4
    cfg = make_cfg(env, mut=mut); experiment.build_train_eval(cfg)
    p, n = storage.Portion(builder.portion_dir("x", "train")), L.size_of(v); tx = p.texts()
    assert all((np.unpackbits(p.inputs[j])[:n * n] == qr_bits(tx[j], v, ec, p.masks[j])).all() for j in range(len(p)))
    allowed = {"uniform": set(range(8)), "penalty": set(range(8))}.get(mask) if isinstance(mask, str) else set(mask if isinstance(mask, (list, dict)) else [mask])
    assert set(p.masks.tolist()) <= allowed and (mask != "uniform" or len(set(p.masks.tolist())) > 4)
    ids = TokenIds(np.arange(2 ** group) + 100, {ch: 5 + k for k, ch in enumerate(cfg["charset"])}, 1, 2, 0, 100 + 2 ** group)
    t = tokenize_inputs(p.inputs, v, order, group, ids)
    back = np.array([int(b) for x in t[0, 1:-1].astype(int) - 100 for b in format(x, f"0{group}b")])[:n * n]
    assert t.shape[1] == -(-n * n // group) + 2 <= cfg["max_sequence_length"]
    assert (back == L.change_order(qr_bits(tx[0], v, ec, p.masks[0]), n, order)).all()
    assert (t.dtype == np.uint16) == (ids.vocab_size > 256) and t[0, 0] == 1 and t[0, -1] == 2


def test_tokenize_targets():
    ids = TokenIds(np.arange(16) + 100, {c: 10 + i for i, c in enumerate("abcdefghijklmnopqrstuvwxyz0123456789.-_")}, 1, 2, 0, 300)
    a, n = tokenize_targets(["ab.c", "z"], ids)
    assert n.tolist() == [6, 3] and a[0].tolist() == [1, 10, 11, 10 + 36, 12, 2] and a[1].tolist() == [1, 35, 2, 0, 0, 0]


def test_state_sync_restarts_what_changed(env):
    cfg = make_cfg(env); experiment.update_status("x", train_done=True)
    experiment.sync_state(cfg); experiment.update_status("x", train_done=True)
    experiment.build_train_eval(cfg)
    assert experiment.sync_state(cfg)["train_done"] is True                       # unchanged: continue
    cfg2 = make_cfg(env, "x", lambda s: s["train"].__setitem__("learning_rate", 0.5))
    st = experiment.sync_state(cfg2)                                              # training config changed: retrain, keep the data
    assert st["train_done"] is False and storage.exists(builder.portion_dir("x", "train"))
    cfg3 = make_cfg(env, "x", lambda s: s["data"]["train"][0].__setitem__("count", 150))
    experiment.sync_state(cfg3)                                                   # data changed: everything restarts
    assert not storage.exists(builder.portion_dir("x", "train"))
